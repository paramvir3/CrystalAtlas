"""Opt-in parallel, deterministic and resumable evaluation of dataset rows.

:meth:`crystalatlas.dataset_builder.DatasetCompiler.compile` has a per-row part
(:class:`~crystalatlas.dataset_builder.DatasetRowCompiler`: strict parsing,
certified preprocessing, canonical identity, or a rejection) and a global part
(deduplication, splits, ordering, manifests).  :class:`ParallelRowExecutor`
evaluates the per-row part in ``spawn`` worker processes and returns one outcome
per row in input order; the compiler then runs its unchanged global part.

Determinism.  A row's outcome is a function of that row's reference and payload
and of the row compiler, whose fingerprints (target builder, catalogue,
identity policy) every worker reproduces and checks before its first row.
Outcomes are reassembled by input position, never by completion order, so
neither the worker count nor the scheduling can change the compiled dataset.

Transport.  Outcomes cross processes, and are stored, as pickle protocol 5
whose catalogue objects (the catalogue, its settings and Wyckoff rows) are
references resolved against the receiving process's own catalogue, so records
stay small and share one catalogue.  Decoding admits only package classes and a
short list of standard constructors.  The certified catalogue is built once, in
the parent, and shipped to each worker, which re-authenticates its complete
content before use; building it costs about 110 s per process.

Resumption.  With a work directory, each finished chunk of rows is written
atomically under ``<work_directory>/<key>/``, where the key fingerprints the
ordered input rows, the row compiler, the chunk size, the package sources and
the interpreter and numerical dependencies.  A restart reuses a chunk only
under the same key and after checking its rows, digest and outcome bindings; a
chunk that fails these checks stops the compile rather than being trusted.
The work directory is trusted local state, like the virtual environment; the
restricted decoder is a second line of defence, not a sandbox.
"""

from __future__ import annotations

import copyreg
import importlib
import io
import json
import os
import pickle
import platform
import re
import tempfile
import time
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import FIRST_COMPLETED, Future, ProcessPoolExecutor, wait
from contextlib import suppress
from dataclasses import dataclass
from hashlib import sha256
from importlib import metadata
from multiprocessing import get_context
from pathlib import Path
from types import MappingProxyType
from typing import Any, Protocol, TypeAlias, cast

from .catalogue import CertifiedCatalogue
from .config import DomainConfig
from .dataset_builder import (
    CatalogueDatasetTargetBuilder,
    DatasetCandidate,
    DatasetCompiler,
    DatasetRowCompiler,
    DatasetRowOutcome,
    DatasetTargetBuilder,
    require_row_outcomes,
)
from .dataset_identity import IdentityPolicy
from .errors import DomainError, InvariantViolation
from .ingestion import CatalogueTargetAssigner
from .standardization import SpglibPolicy, SpglibStandardizer

DEFAULT_CHUNK_SIZE = 16
START_METHOD = "spawn"

_WORK_SCHEMA = "crystalatlas.parallel-compile-work-key.v1"
_CHUNK_SCHEMA = "crystalatlas.parallel-compile-chunk.v1"
_ROW_PROTOCOL = "crystalatlas.dataset-row-outcome.pickle5-catalogue-references.v1"
_PICKLE_PROTOCOL = 5
_KEY_NAME = "work-key.json"
_LOCK_NAME = ".lock"
_TEMPORARY_PREFIX = ".partial-"
_CHUNK_NAME = re.compile(r"chunk-([0-9]{6})\.rows\Z")
_Chunk: TypeAlias = tuple[int, int, tuple[DatasetCandidate, ...]]


def _canonical_json(value: object) -> str:
    return json.dumps(
        value, allow_nan=False, ensure_ascii=True, separators=(",", ":"), sort_keys=True
    )


def _strict_json(payload: bytes, *, name: str) -> object:
    def unique(pairs: list[tuple[str, object]]) -> dict[str, object]:
        result: dict[str, object] = {}
        for key, value in pairs:
            if key in result:
                raise DomainError(f"{name} repeats JSON key {key!r}")
            result[key] = value
        return result

    def finite(token: str) -> object:
        raise DomainError(f"{name} contains non-standard JSON number {token!r}")

    try:
        text = payload.decode("ascii")
        return json.loads(text, object_pairs_hook=unique, parse_constant=finite)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise DomainError(f"{name} is not strict ASCII JSON") from exc


# --------------------------------------------------------------------------------------
# Worker recipes
# --------------------------------------------------------------------------------------


class RowCompilerRecipe(Protocol):
    """Picklable instructions that rebuild a row compiler inside a worker.

    ``build`` receives the authenticated catalogue shipped by the parent.  The
    records its row compiler produces may reference catalogue objects only of
    that row compiler's own ``catalogue``; anything else cannot be encoded.
    """

    def build(self, catalogue: CertifiedCatalogue) -> DatasetRowCompiler: ...


@dataclass(frozen=True, slots=True)
class CatalogueRowCompilerRecipe:
    """Recipe for the production :class:`CatalogueDatasetTargetBuilder` row compiler.

    Every field is copied from the parent's builder, so a worker rebuilds the
    same configuration rather than one with merely equal fingerprints; the
    fingerprints are compared anyway, in the parent and in every worker.
    """

    standardizer_policy: SpglibPolicy
    pinned_hall_numbers: tuple[tuple[int, int], ...]
    rational_decimals: int
    roundtrip_tolerance: float
    merge_quantization_equivalent_orbits: bool
    domain: DomainConfig
    cover_label_policy: str
    identity_policy: IdentityPolicy

    @classmethod
    def from_compiler(cls, compiler: DatasetCompiler) -> CatalogueRowCompilerRecipe:
        builder: object = compiler.target_builder
        # Exact types: a subclass could change what a row computes.
        if type(builder) is not CatalogueDatasetTargetBuilder:
            raise DomainError(
                "no worker recipe is known for this target builder; pass an explicit recipe"
            )
        assert isinstance(builder, CatalogueDatasetTargetBuilder)
        standardizer = builder.standardizer
        assigner = builder.target_assigner
        if type(standardizer) is not SpglibStandardizer:
            raise DomainError("the worker recipe needs the pinned SpglibStandardizer")
        if type(assigner) is not CatalogueTargetAssigner:
            raise DomainError("the worker recipe needs the exact CatalogueTargetAssigner")
        if assigner.catalogue.fingerprint != compiler.catalogue.fingerprint:
            raise DomainError("target assigner and compiler use different catalogues")
        return cls(
            standardizer_policy=standardizer.policy,
            pinned_hall_numbers=tuple(sorted(standardizer.pinned_hall_numbers.items())),
            rational_decimals=assigner.rational_decimals,
            roundtrip_tolerance=assigner.roundtrip_tolerance,
            merge_quantization_equivalent_orbits=assigner.merge_quantization_equivalent_orbits,
            domain=builder.domain,
            cover_label_policy=builder.cover_label_policy,
            identity_policy=compiler.identity_policy,
        )

    def build(self, catalogue: CertifiedCatalogue) -> DatasetRowCompiler:
        builder = CatalogueDatasetTargetBuilder(
            SpglibStandardizer(dict(self.pinned_hall_numbers), self.standardizer_policy),
            CatalogueTargetAssigner(
                catalogue,
                rational_decimals=self.rational_decimals,
                roundtrip_tolerance=self.roundtrip_tolerance,
                merge_quantization_equivalent_orbits=self.merge_quantization_equivalent_orbits,
            ),
            self.domain,
            cover_label_policy=self.cover_label_policy,
        )
        return DatasetRowCompiler(
            cast(DatasetTargetBuilder, builder), catalogue, self.identity_policy
        )


def _recipe_for(
    compiler: DatasetCompiler, recipe: RowCompilerRecipe | None
) -> RowCompilerRecipe:
    selected = CatalogueRowCompilerRecipe.from_compiler(compiler) if recipe is None else recipe
    rebuilt = selected.build(compiler.catalogue)
    if not isinstance(rebuilt, DatasetRowCompiler):
        raise TypeError("a row-compiler recipe must build a DatasetRowCompiler")
    if rebuilt.fingerprints != compiler.row_compiler.fingerprints:
        raise DomainError("the worker recipe does not reproduce the compiler's row compiler")
    return selected


# --------------------------------------------------------------------------------------
# Encoding: catalogue references and a restricted decoder
# --------------------------------------------------------------------------------------


class _CatalogueReferences:
    """Catalogue objects that cross processes by reference, never by copy."""

    __slots__ = ("_by_identity", "_by_token")

    def __init__(self, catalogue: CertifiedCatalogue) -> None:
        by_identity: dict[int, tuple[object, tuple[str, ...]]] = {}
        by_token: dict[tuple[str, ...], object] = {}

        def add(value: object, token: tuple[str, ...]) -> None:
            by_identity.setdefault(id(value), (value, token))
            by_token[token] = value

        add(catalogue, ("catalogue", catalogue.fingerprint))
        for key, setting in catalogue.settings.items():
            add(setting, ("setting", key))
            for label, position in setting.wyckoff_positions.items():
                add(position, ("wyckoff", key, label))
        self._by_identity = by_identity
        self._by_token = by_token

    def token(self, value: object) -> tuple[str, ...] | None:
        entry = self._by_identity.get(id(value))
        return entry[1] if entry is not None and entry[0] is value else None

    def resolve(self, token: object) -> object:
        if not isinstance(token, tuple) or token not in self._by_token:
            raise pickle.UnpicklingError(f"unknown catalogue reference {token!r}")
        return self._by_token[token]


def _mapping_proxy(mapping: dict[Any, Any]) -> Mapping[Any, Any]:
    """Rebuild a read-only mapping (catalogue transfer only)."""

    return MappingProxyType(mapping)


def _reduce_mapping_proxy(proxy: Any) -> tuple[Callable[..., Any], tuple[Any, ...]]:
    return _mapping_proxy, (dict(proxy),)


_STANDARD_GLOBALS = frozenset(
    {
        ("builtins", "complex"),
        ("builtins", "frozenset"),
        ("builtins", "set"),
        ("builtins", "slice"),
        ("crystalatlas.dataset_parallel", "_mapping_proxy"),
        ("fractions", "Fraction"),
        ("numpy", "dtype"),
        ("numpy", "ndarray"),
        ("numpy._core.multiarray", "_reconstruct"),
        ("numpy._core.multiarray", "scalar"),
        ("numpy._core.numeric", "_frombuffer"),
        ("numpy.core.multiarray", "_reconstruct"),
        ("numpy.core.multiarray", "scalar"),
        ("numpy.core.numeric", "_frombuffer"),
    }
)


def _allowed_global(module: str, name: str) -> Any:
    try:
        if (module, name) in _STANDARD_GLOBALS:
            return getattr(importlib.import_module(module), name)
        package = module == "crystalatlas" or module.startswith("crystalatlas.")
        if package and name.isidentifier():
            value = getattr(importlib.import_module(module), name)
            if (
                isinstance(value, type)
                and value.__module__ == module
                and not issubclass(value, BaseException)
            ):
                return value
    except (ImportError, AttributeError) as exc:
        raise pickle.UnpicklingError(f"cannot resolve {module}.{name}") from exc
    raise pickle.UnpicklingError(f"work data references a disallowed global {module}.{name}")


class _RestrictedUnpickler(pickle.Unpickler):
    def __init__(self, payload: bytes, references: _CatalogueReferences | None) -> None:
        super().__init__(io.BytesIO(payload))
        self._references = references

    def find_class(self, module: str, name: str) -> Any:
        return _allowed_global(module, name)

    def persistent_load(self, pid: Any) -> Any:
        if self._references is None:
            raise pickle.UnpicklingError("unexpected catalogue reference")
        return self._references.resolve(pid)


class _ReferencingPickler(pickle.Pickler):
    def __init__(self, stream: io.BytesIO, references: _CatalogueReferences) -> None:
        super().__init__(stream, protocol=_PICKLE_PROTOCOL)
        self._references = references

    def persistent_id(self, obj: Any) -> Any:
        return self._references.token(obj)


def _dump_outcomes(
    outcomes: tuple[DatasetRowOutcome, ...], references: _CatalogueReferences
) -> bytes:
    stream = io.BytesIO()
    try:
        _ReferencingPickler(stream, references).dump(outcomes)
    except (pickle.PicklingError, TypeError) as exc:
        raise DomainError(
            f"cannot encode row outcomes ({exc}); outcomes may reference catalogue "
            "objects only of their row compiler's catalogue"
        ) from exc
    return stream.getvalue()


def _load_outcomes(
    payload: bytes, references: _CatalogueReferences, *, name: str
) -> tuple[DatasetRowOutcome, ...]:
    try:
        value = _RestrictedUnpickler(payload, references).load()
    except Exception as exc:  # any decoder failure is a refusal, never a partial result
        raise DomainError(f"{name} cannot be decoded: {type(exc).__name__}: {exc}") from exc
    if not isinstance(value, tuple):
        raise DomainError(f"{name} does not hold a tuple of row outcomes")
    return value


def _catalogue_content_sha256(catalogue: CertifiedCatalogue) -> str:
    """Digest of the complete exact catalogue description, independent of memos."""

    return sha256(_canonical_json(catalogue.to_dict()).encode("ascii")).hexdigest()


def _dump_catalogue(catalogue: CertifiedCatalogue) -> bytes:
    stream = io.BytesIO()
    pickler = pickle.Pickler(stream, protocol=_PICKLE_PROTOCOL)
    table = copyreg.dispatch_table.copy()
    table[MappingProxyType] = _reduce_mapping_proxy
    pickler.dispatch_table = table
    pickler.dump(catalogue)
    return stream.getvalue()


def _load_catalogue(
    payload: bytes, *, fingerprint: str, content_sha256: str
) -> CertifiedCatalogue:
    try:
        catalogue = _RestrictedUnpickler(payload, None).load()
    except Exception as exc:  # any decoder failure is a refusal
        raise DomainError(f"shipped catalogue cannot be decoded: {exc}") from exc
    if type(catalogue) is not CertifiedCatalogue:
        raise DomainError("shipped catalogue has the wrong type")
    # Recompute, rather than inherit, both digests of the received content.
    vars(catalogue).pop("_fingerprint_memo", None)
    if (
        _catalogue_content_sha256(catalogue) != content_sha256
        or catalogue.fingerprint != fingerprint
    ):
        raise DomainError("shipped catalogue content disagrees with the parent's catalogue")
    return catalogue


# --------------------------------------------------------------------------------------
# Worker processes
# --------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class _WorkerSetup:
    catalogue_payload: bytes
    catalogue_fingerprint: str
    catalogue_content_sha256: str
    recipe: RowCompilerRecipe
    expected_fingerprints: tuple[tuple[str, str], ...]


@dataclass(frozen=True, slots=True)
class _WorkerContext:
    row_compiler: DatasetRowCompiler
    references: _CatalogueReferences
    setup_seconds: float


@dataclass(frozen=True, slots=True)
class _ChunkResult:
    index: int
    payload: bytes
    row_seconds: tuple[float, ...]
    process_id: int
    setup_seconds: float


_WORKER_CONTEXT: _WorkerContext | None = None
_WORKER_FAILURE: BaseException | None = None


def _initialize_worker(setup: _WorkerSetup) -> None:
    """Build the row compiler once per worker; failures surface on its first chunk.

    ``ProcessPoolExecutor`` only logs an initializer exception, so it is kept
    and re-raised by :func:`_compile_chunk` with its original message.
    """

    global _WORKER_CONTEXT, _WORKER_FAILURE
    started = time.perf_counter()
    try:
        catalogue = _load_catalogue(
            setup.catalogue_payload,
            fingerprint=setup.catalogue_fingerprint,
            content_sha256=setup.catalogue_content_sha256,
        )
        row_compiler = setup.recipe.build(catalogue)
        if not isinstance(row_compiler, DatasetRowCompiler):
            raise TypeError("a row-compiler recipe must build a DatasetRowCompiler")
        if tuple(sorted(row_compiler.fingerprints.items())) != setup.expected_fingerprints:
            raise DomainError("worker row compiler differs from the parent's row compiler")
        _WORKER_CONTEXT = _WorkerContext(
            row_compiler,
            _CatalogueReferences(row_compiler.catalogue),
            time.perf_counter() - started,
        )
    except BaseException as exc:  # deferred to the first chunk, see the docstring
        _WORKER_FAILURE = exc


def _compile_chunk(index: int, candidates: tuple[DatasetCandidate, ...]) -> _ChunkResult:
    if _WORKER_FAILURE is not None:
        raise DomainError(
            f"worker setup failed: {type(_WORKER_FAILURE).__name__}: {_WORKER_FAILURE}"
        ) from _WORKER_FAILURE
    context = _WORKER_CONTEXT
    if context is None:
        raise InvariantViolation("dataset worker was not initialized")
    outcomes: list[DatasetRowOutcome] = []
    seconds: list[float] = []
    for candidate in candidates:
        started = time.perf_counter()
        outcomes.append(context.row_compiler(candidate))
        seconds.append(time.perf_counter() - started)
    return _ChunkResult(
        index,
        _dump_outcomes(tuple(outcomes), context.references),
        tuple(seconds),
        os.getpid(),
        context.setup_seconds,
    )


# --------------------------------------------------------------------------------------
# Work directory
# --------------------------------------------------------------------------------------


def _row_binding(candidate: DatasetCandidate) -> list[str]:
    reference = candidate.reference
    return [
        reference.source_id,
        reference.snapshot_id,
        reference.source_record_id,
        candidate.payload_sha256,
    ]


def _package_sources() -> dict[str, str]:
    root = Path(__file__).resolve().parent
    return {
        path.relative_to(root).as_posix(): sha256(path.read_bytes()).hexdigest()
        for path in sorted(root.rglob("*.py"))
    }


def _distribution_version(name: str) -> str | None:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


@dataclass(frozen=True, slots=True)
class ParallelWorkKey:
    """Canonical description of everything a row outcome may depend on."""

    payload: bytes
    digest: str

    @classmethod
    def for_rows(
        cls,
        row_compiler: DatasetRowCompiler,
        candidates: Sequence[DatasetCandidate],
        *,
        chunk_size: int,
    ) -> ParallelWorkKey:
        bindings = [_row_binding(candidate) for candidate in candidates]
        description = {
            "schema": _WORK_SCHEMA,
            "row_protocol": _ROW_PROTOCOL,
            "row_compiler": row_compiler.fingerprints,
            "rows": {
                "count": len(bindings),
                "ordered_bindings_sha256": sha256(
                    _canonical_json(bindings).encode("ascii")
                ).hexdigest(),
            },
            "chunk_size": chunk_size,
            "code": {
                "crystalatlas_sources": _package_sources(),
                "python": {
                    "implementation": platform.python_implementation(),
                    "version": platform.python_version(),
                    "build": list(platform.python_build()),
                    "compiler": platform.python_compiler(),
                    "system": platform.system(),
                    "machine": platform.machine(),
                },
                "dependencies": {
                    name: _distribution_version(name) for name in ("numpy", "spglib")
                },
            },
        }
        payload = (_canonical_json(description) + "\n").encode("ascii")
        return cls(payload, sha256(payload).hexdigest())


def _fsync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _write_atomically(directory: Path, name: str, payload: bytes) -> None:
    descriptor, temporary = tempfile.mkstemp(dir=directory, prefix=_TEMPORARY_PREFIX)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, directory / name)
    except BaseException:
        with suppress(FileNotFoundError):
            os.unlink(temporary)
        raise
    _fsync_directory(directory)


def _chunk_name(index: int) -> str:
    return f"chunk-{index:06d}.rows"


def _chunk_header(
    key: ParallelWorkKey,
    index: int,
    start: int,
    candidates: Sequence[DatasetCandidate],
    payload: bytes,
) -> dict[str, object]:
    return {
        "schema": _CHUNK_SCHEMA,
        "work_key": key.digest,
        "chunk_index": index,
        "row_start": start,
        "row_stop": start + len(candidates),
        "rows": [_row_binding(candidate) for candidate in candidates],
        "payload_byte_count": len(payload),
        "payload_sha256": sha256(payload).hexdigest(),
    }


class _WorkDirectory:
    """One key's chunk store, exclusively locked for the life of a compile."""

    def __init__(self, path: Path, key: ParallelWorkKey, lock: int, cached: frozenset[int]):
        self.path = path
        self.key = key
        self._lock = lock
        self.cached = cached

    @classmethod
    def open(cls, root: Path, key: ParallelWorkKey, *, chunk_count: int) -> _WorkDirectory:
        import fcntl  # POSIX only; imported here so the module loads everywhere

        root.mkdir(parents=True, exist_ok=True)
        path = root / key.digest
        path.mkdir(exist_ok=True)
        if path.is_symlink() or not path.is_dir():
            raise DomainError(f"work directory {path} is not a plain directory")
        lock = os.open(path / _LOCK_NAME, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o644)
        try:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                message = f"work directory {path} is in use by another compile"
                raise DomainError(message) from exc
            except OSError as exc:
                raise DomainError(f"cannot lock work directory {path}: {exc}") from exc
            key_path = path / _KEY_NAME
            if key_path.exists():
                if key_path.is_symlink() or key_path.read_bytes() != key.payload:
                    raise DomainError(f"{key_path} does not describe this compile's work key")
            else:
                _write_atomically(path, _KEY_NAME, key.payload)
            cached: set[int] = set()
            for entry in sorted(path.iterdir()):
                name = entry.name
                if name in (_KEY_NAME, _LOCK_NAME):
                    continue
                if name.startswith(_TEMPORARY_PREFIX) and entry.is_file():
                    entry.unlink()  # this compile's own interrupted write
                    continue
                match = _CHUNK_NAME.fullmatch(name)
                if (
                    match is None
                    or entry.is_symlink()
                    or not entry.is_file()
                    or int(match.group(1)) >= chunk_count
                ):
                    raise DomainError(f"unexpected entry {name!r} in work directory {path}")
                cached.add(int(match.group(1)))
        except BaseException:
            os.close(lock)
            raise
        return cls(path, key, lock, frozenset(cached))

    def read_chunk(
        self,
        index: int,
        start: int,
        candidates: Sequence[DatasetCandidate],
        references: _CatalogueReferences,
        row_compiler: DatasetRowCompiler,
    ) -> tuple[DatasetRowOutcome, ...]:
        path = self.path / _chunk_name(index)
        name = f"work chunk {path}"
        raw = path.read_bytes()
        newline = raw.find(b"\n")
        if newline < 0:
            raise DomainError(f"{name} has no header; remove it to recompute that chunk")
        payload = raw[newline + 1 :]
        header = _strict_json(raw[:newline], name=name)
        if header != _chunk_header(self.key, index, start, candidates, payload):
            raise DomainError(
                f"{name} disagrees with its rows or digest; remove it to recompute that chunk"
            )
        outcomes = _load_outcomes(payload, references, name=name)
        return require_row_outcomes(candidates, outcomes, row_compiler=row_compiler)

    def write_chunk(
        self, index: int, start: int, candidates: Sequence[DatasetCandidate], payload: bytes
    ) -> None:
        header = _chunk_header(self.key, index, start, candidates, payload)
        _write_atomically(
            self.path,
            _chunk_name(index),
            _canonical_json(header).encode("ascii") + b"\n" + payload,
        )

    def close(self) -> None:
        os.close(self._lock)


# --------------------------------------------------------------------------------------
# Parent process
# --------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ParallelCompileProgress:
    """One finished chunk, reported in the parent as soon as it is integrated."""

    chunk_index: int
    row_start: int
    row_stop: int
    reused: bool
    chunks_done: int
    chunk_count: int
    rows_done: int
    row_count: int
    elapsed_seconds: float


@dataclass(frozen=True, slots=True)
class ParallelCompileSummary:
    """Operational record of one parallel row stage; never part of a fingerprint."""

    workers: int
    start_method: str
    chunk_size: int
    chunk_count: int
    row_count: int
    work_key: str | None
    reused_chunks: int
    computed_chunks: int
    catalogue_transfer_bytes: int
    worker_setup_seconds: tuple[float, ...]
    row_seconds: tuple[float | None, ...]
    wall_seconds: float

    def to_dict(self) -> dict[str, object]:
        computed = [value for value in self.row_seconds if value is not None]
        return {
            "workers": self.workers,
            "start_method": self.start_method,
            "chunk_size": self.chunk_size,
            "chunk_count": self.chunk_count,
            "row_count": self.row_count,
            "work_key": self.work_key,
            "reused_chunks": self.reused_chunks,
            "computed_chunks": self.computed_chunks,
            "catalogue_transfer_bytes": self.catalogue_transfer_bytes,
            "worker_setup_seconds": list(self.worker_setup_seconds),
            "computed_rows": len(computed),
            "row_seconds_total": sum(computed),
            "row_seconds_max": max(computed, default=0.0),
            "wall_seconds": self.wall_seconds,
        }


@dataclass(frozen=True, slots=True)
class ParallelRowRun:
    outcomes: tuple[DatasetRowOutcome, ...]
    summary: ParallelCompileSummary


def _require_positive(value: object, *, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise DomainError(f"{name} must be a positive integer")
    return value


def _abandon(pool: ProcessPoolExecutor) -> None:
    """Stop a pool at once: drop queued chunks and end running workers."""

    terminate = getattr(pool, "terminate_workers", None)  # Python >= 3.14
    if callable(terminate):
        terminate()
        return
    processes = list((getattr(pool, "_processes", None) or {}).values())
    pool.shutdown(wait=False, cancel_futures=True)
    for process in processes:
        if process.is_alive():
            process.terminate()
    for process in processes:
        process.join(timeout=30)


def run_parallel_rows(
    compiler: DatasetCompiler,
    candidates: Sequence[DatasetCandidate],
    *,
    workers: int,
    work_directory: str | Path | None = None,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    recipe: RowCompilerRecipe | None = None,
    progress: Callable[[ParallelCompileProgress], None] | None = None,
) -> ParallelRowRun:
    """Evaluate ``compiler.row_compiler`` on ``candidates`` in worker processes.

    Outcomes are returned in input order.  A non-rejection error in a row is
    raised for the earliest failing chunk in input order, as the in-process
    loop would; finished earlier chunks stay in the work directory.
    """

    if not isinstance(compiler, DatasetCompiler):
        raise TypeError("compiler must be DatasetCompiler")
    workers = _require_positive(workers, name="workers")
    chunk_size = _require_positive(chunk_size, name="chunk_size")
    rows = tuple(candidates)
    if not rows or any(not isinstance(item, DatasetCandidate) for item in rows):
        raise DomainError("parallel row compilation needs dataset candidates")
    started = time.perf_counter()
    selected = _recipe_for(compiler, recipe)
    row_compiler = compiler.row_compiler
    references = _CatalogueReferences(compiler.catalogue)
    chunks: tuple[_Chunk, ...] = tuple(
        (index, start, rows[start : start + chunk_size])
        for index, start in enumerate(range(0, len(rows), chunk_size))
    )
    results: dict[int, tuple[DatasetRowOutcome, ...]] = {}
    row_seconds: list[float | None] = [None] * len(rows)
    setup_seconds: dict[int, float] = {}
    transfer_bytes = 0
    key = (
        None
        if work_directory is None
        else ParallelWorkKey.for_rows(row_compiler, rows, chunk_size=chunk_size)
    )

    done_rows = [0]

    def integrate(
        index: int, start: int, outcomes: tuple[DatasetRowOutcome, ...], reused: bool
    ) -> None:
        results[index] = outcomes
        done_rows[0] += len(outcomes)
        if progress is not None:
            progress(
                ParallelCompileProgress(
                    chunk_index=index,
                    row_start=start,
                    row_stop=start + len(outcomes),
                    reused=reused,
                    chunks_done=len(results),
                    chunk_count=len(chunks),
                    rows_done=done_rows[0],
                    row_count=len(rows),
                    elapsed_seconds=time.perf_counter() - started,
                )
            )

    work = (
        None
        if key is None or work_directory is None
        else _WorkDirectory.open(Path(work_directory), key, chunk_count=len(chunks))
    )
    try:
        if work is not None:
            for index, start, members in chunks:
                if index in work.cached:
                    outcomes = work.read_chunk(index, start, members, references, row_compiler)
                    integrate(index, start, outcomes, True)
        pending = tuple(chunk for chunk in chunks if chunk[0] not in results)
        if pending:
            catalogue_payload = _dump_catalogue(compiler.catalogue)
            transfer_bytes = len(catalogue_payload)
            setup = _WorkerSetup(
                catalogue_payload,
                compiler.catalogue.fingerprint,
                _catalogue_content_sha256(compiler.catalogue),
                selected,
                tuple(sorted(row_compiler.fingerprints.items())),
            )
            pool = ProcessPoolExecutor(
                max_workers=min(workers, len(pending)),
                mp_context=get_context(START_METHOD),
                initializer=_initialize_worker,
                initargs=(setup,),
            )
            try:
                futures: dict[Future[_ChunkResult], _Chunk] = {
                    pool.submit(_compile_chunk, index, members): (index, start, members)
                    for index, start, members in pending
                }
                failure: tuple[int, BaseException] | None = None
                waiting = set(futures)
                while waiting:
                    done, waiting = wait(waiting, return_when=FIRST_COMPLETED)
                    for future in sorted(done, key=lambda item: futures[item][0]):
                        index, start, members = futures[future]
                        if future.cancelled() or (failure is not None and index > failure[0]):
                            continue
                        error = future.exception()
                        if error is not None:
                            failure = (index, error)
                            for other in waiting:
                                if futures[other][0] > index:
                                    other.cancel()
                            waiting = {item for item in waiting if futures[item][0] < index}
                            continue
                        result = future.result()
                        if result.index != index or len(result.row_seconds) != len(members):
                            raise InvariantViolation("worker answered a different chunk")
                        outcomes = require_row_outcomes(
                            members,
                            _load_outcomes(result.payload, references, name=f"chunk {index}"),
                            row_compiler=row_compiler,
                        )
                        if work is not None:
                            work.write_chunk(index, start, members, result.payload)
                        row_seconds[start : start + len(members)] = result.row_seconds
                        setup_seconds[result.process_id] = result.setup_seconds
                        integrate(index, start, outcomes, False)
                if failure is not None:
                    raise failure[1]
            except BaseException:
                _abandon(pool)
                raise
            pool.shutdown(wait=True)
    finally:
        if work is not None:
            work.close()
    ordered = tuple(outcome for index, _, _ in chunks for outcome in results[index])
    if len(ordered) != len(rows):
        raise InvariantViolation("parallel row stage lost or duplicated rows")
    reused = sum(1 for index, _, _ in chunks if work is not None and index in work.cached)
    return ParallelRowRun(
        ordered,
        ParallelCompileSummary(
            workers=workers,
            start_method=START_METHOD,
            chunk_size=chunk_size,
            chunk_count=len(chunks),
            row_count=len(rows),
            work_key=None if key is None else key.digest,
            reused_chunks=reused,
            computed_chunks=len(chunks) - reused,
            catalogue_transfer_bytes=transfer_bytes,
            worker_setup_seconds=tuple(setup_seconds[pid] for pid in sorted(setup_seconds)),
            row_seconds=tuple(row_seconds),
            wall_seconds=time.perf_counter() - started,
        ),
    )


@dataclass(frozen=True, slots=True)
class ParallelRowExecutor:
    """Opt-in :class:`~crystalatlas.dataset_builder.DatasetRowExecutor`.

    Pass it as ``row_executor`` to :meth:`DatasetCompiler.compile` or
    :func:`crystalatlas.dataset_orchestration.compile_local_cif_dataset`.
    ``work_directory`` makes the row stage resumable; ``report`` receives the
    :class:`ParallelCompileSummary` of each call.
    """

    workers: int
    work_directory: Path | None = None
    chunk_size: int = DEFAULT_CHUNK_SIZE
    recipe: RowCompilerRecipe | None = None
    progress: Callable[[ParallelCompileProgress], None] | None = None
    report: Callable[[ParallelCompileSummary], None] | None = None

    def __post_init__(self) -> None:
        _require_positive(self.workers, name="workers")
        _require_positive(self.chunk_size, name="chunk_size")
        if self.work_directory is not None:
            if not isinstance(self.work_directory, (str, Path)):
                raise TypeError("work_directory must be a path")
            object.__setattr__(self, "work_directory", Path(self.work_directory))

    def __call__(
        self, compiler: DatasetCompiler, candidates: tuple[DatasetCandidate, ...]
    ) -> tuple[DatasetRowOutcome, ...]:
        run = run_parallel_rows(
            compiler,
            candidates,
            workers=self.workers,
            work_directory=self.work_directory,
            chunk_size=self.chunk_size,
            recipe=self.recipe,
            progress=self.progress,
        )
        if self.report is not None:
            self.report(run.summary)
        return run.outcomes


__all__ = [
    "CatalogueRowCompilerRecipe",
    "DEFAULT_CHUNK_SIZE",
    "ParallelCompileProgress",
    "ParallelCompileSummary",
    "ParallelRowExecutor",
    "ParallelRowRun",
    "ParallelWorkKey",
    "RowCompilerRecipe",
    "START_METHOD",
    "run_parallel_rows",
]
