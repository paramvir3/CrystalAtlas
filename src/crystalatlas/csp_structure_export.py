"""Opt-in export of CSP attempt structures for external benchmark scoring.

The CSP harness (``scripts/csp_evaluation_v7.py``) scores attempts with the
certified matcher of :mod:`crystalatlas.physical_matching`.  Published CSP
numbers (CDVAE, DiffCSP, FlowMM) are computed with pymatgen, which the core never
imports.  This module defines the file that separates the two environments:
the PyTorch side writes it case by case, and the pymatgen side
(``scripts/score_benchmark_pymatgen_v7.py``) reads it.  Only Python, NumPy and
the matcher's payload validator are used, so both interpreters import it.

Format ``crystalatlas.csp-structures.v1``
------------------------------------------
UTF-8 JSON Lines: one JSON object per LF-terminated line, keys sorted, written
with ``allow_nan=False``.

*Numbers.*  Every coordinate is an IEEE-754 binary64 value written as its
shortest round-trip decimal (Python ``repr``), so parsing it with ``float``
restores the identical bits.  NaN and infinities are refused on writing and on
reading.

*Structures.*  ``lattice`` is a 3x3 row-vector matrix: row ``i`` is lattice
vector ``a_i`` in Cartesian angstrom, and ``det(lattice) > 0``.
``fractional_positions`` is ``N x 3`` with ``N >= 1``: row ``s`` holds site ``s``
in the lattice basis, so its Cartesian position is
``fractional_positions[s] @ lattice``.  ``atomic_numbers`` holds ``N`` integers
in ``1..118`` in site order.  Attempt positions are written exactly as the
generator produced them, not wrapped into ``[0, 1)``.

*Line 1* is the header ``{"schema", "conventions", "run"}``: ``conventions``
is :data:`CONVENTIONS` and ``run`` is the run header of the progress file.

*Every other line* is one finished case ``(record_id, track)``:

``kind``  ``"csp-case"``.
``record_id``, ``track``, ``seed``, ``attempts``, ``cover_protocol``, ``space_group``
    copied from the case (``attempts`` is the attempt count ``K``).
``case_sha256``
    :func:`case_digest` of the case: SHA-256 of its JSON (``sort_keys``,
    ``allow_nan=False``) without the wall-clock field ``seconds``.  Every
    deterministic recomputation of the case has the same digest, which links a
    structure record to the case of a result or progress file.
``target``
    the target's certified matcher payload (``payload``, the canonical ASCII
    record) and the primitive cell it encodes (LLL-reduced lattice, coordinates
    wrapped into ``[0, 1)``, sites sorted by atomic number and coordinates).
    This is the structure the certified matcher compared every attempt with.
``sources``
    the source records of the target (``source_id``, ``snapshot_id``,
    ``source_record_id``; for MP-20 the last is the Materials Project id), or
    ``[]`` when the writer was given none.
``structures``
    ``K`` entries, entry ``j`` describing attempt ``j``:

    ``attempt`` the 0-based attempt index ``j``;
    ``decoded`` the attempt produced a structure (its trace succeeded);
    ``failure`` ``null``, or the first failure: the generator's failed stage of
    an undecoded attempt (``"request"`` when the cover sampler refused the whole
    request) or the evaluation label of a decoded attempt that has no matcher
    payload (``evaluation/coincident-atoms``, ``evaluation/encode``,
    ``evaluation/encode-invariant``);
    ``valid`` decoded and encodable by the certified matcher (the harness's
    *valid*; equal to ``decoded and failure is null``);
    ``certified_match`` the harness's certified-matcher decision against the
    target payload; ``certified_rms`` its RMS in units of the cube root of the
    volume per atom when matched, else ``null``;
    ``shortest_distance`` the harness's shortest distance between two distinct
    atoms in angstrom, periodic images of one site included (``null`` when not
    decoded);
    ``lattice``, ``fractional_positions``, ``atomic_numbers`` the attempt's
    decoded primitive cell (``trace.sample.physical_primitive``), or ``null``
    when not decoded.

Resumed runs
------------
The harness hands a case's record to the writer before the case reaches the
progress file.  An interruption between the two writes leaves a structure
record whose case is computed again on resume and written a second time; a
deterministic recomputation has the same digest and content.  A torn line (an
interrupted write) is ignored by the reader, like a torn progress line.  On
resume the writer requires a record for every finished case, matched by
digest, so a finished case can never lack its structures.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final, Protocol

import numpy as np
import numpy.typing as npt

from .errors import DomainError
from .physical_matching import validate_physical_payload

STRUCTURE_EXPORT_SCHEMA: Final = "crystalatlas.csp-structures.v1"
CASE_KIND: Final = "csp-case"

CONVENTIONS: Final[Mapping[str, str]] = {
    "encoding": "UTF-8 JSON Lines; one object per LF-terminated line; sorted keys",
    "float": "IEEE-754 binary64 written as the shortest round-trip decimal (Python "
    "repr) and parsed back bit-exactly; NaN and infinities are refused",
    "lattice": "3x3 row-vector matrix; row i is lattice vector a_i in Cartesian "
    "angstrom; det(lattice) > 0",
    "fractional_positions": "N x 3, N >= 1; Cartesian position = fractional @ lattice; "
    "attempt positions as produced, not wrapped",
    "atomic_numbers": "N integers in 1..118 in site order",
    "attempt": "0-based attempt index; structures[j] is attempt j",
    "valid": "decoded and encodable by the certified matcher (the harness's valid)",
    "certified_rms": "unit: cube root of the volume per atom; null unless certified_match",
    "shortest_distance": "angstrom, distinct atoms of the infinite crystal, periodic "
    "images of one site included; null unless decoded",
    "target": "primitive cell of the target's certified matcher payload (LLL-reduced, "
    "coordinates wrapped into [0, 1), sites sorted) and the payload text",
    "case_sha256": "sha256 of the case JSON (sort_keys, allow_nan=False) without "
    "'seconds'",
}

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]

_DIGEST = re.compile(r"[0-9a-f]{64}\Z")
_ATTEMPT_KEYS: Final = frozenset(
    {
        "attempt",
        "decoded",
        "failure",
        "valid",
        "certified_match",
        "certified_rms",
        "shortest_distance",
        "lattice",
        "fractional_positions",
        "atomic_numbers",
    }
)
_CASE_KEYS: Final = frozenset(
    {
        "kind",
        "record_id",
        "track",
        "seed",
        "attempts",
        "cover_protocol",
        "space_group",
        "case_sha256",
        "target",
        "sources",
        "structures",
    }
)
_SOURCE_KEYS: Final = frozenset({"source_id", "snapshot_id", "source_record_id"})


class PrimitiveCell(Protocol):
    """Any periodic structure with a row-vector lattice (the generator's primitive cell)."""

    @property
    def lattice(self) -> npt.ArrayLike: ...

    @property
    def fractional_positions(self) -> npt.ArrayLike: ...

    @property
    def atomic_numbers(self) -> npt.ArrayLike: ...


def _finite_float(value: object, *, name: str) -> float:
    # The writer emits every float field with a decimal point or exponent, so a
    # JSON integer in a float field is a foreign or corrupted record.
    if not isinstance(value, float) or not math.isfinite(value):
        raise DomainError(f"{name} must be a finite JSON float")
    return float(value)


def _integer(value: object, *, name: str, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise DomainError(f"{name} must be an integer >= {minimum}")
    return value


def _text(value: object, *, name: str) -> str:
    if not isinstance(value, str) or not value:
        raise DomainError(f"{name} must be nonempty text")
    return value


def _boolean(value: object, *, name: str) -> bool:
    if not isinstance(value, bool):
        raise DomainError(f"{name} must be a boolean")
    return value


def _optional_float(value: object, *, name: str) -> float | None:
    return None if value is None else _finite_float(value, name=name)


def _matrix(value: object, *, name: str, columns: int) -> FloatArray:
    if not isinstance(value, list) or not value:
        raise DomainError(f"{name} must be a nonempty list of rows")
    rows = []
    for row in value:
        if not isinstance(row, list) or len(row) != columns:
            raise DomainError(f"every row of {name} must hold {columns} numbers")
        rows.append([_finite_float(entry, name=name) for entry in row])
    return np.array(rows, dtype=np.float64)


@dataclass(frozen=True, slots=True, eq=False)
class ExportedStructure:
    """One periodic structure of the export, validated and read-only."""

    lattice: FloatArray
    fractional_positions: FloatArray
    atomic_numbers: IntArray

    def __post_init__(self) -> None:
        lattice = np.array(self.lattice, dtype=np.float64)
        positions = np.array(self.fractional_positions, dtype=np.float64)
        raw_numbers = np.asarray(self.atomic_numbers)
        if raw_numbers.dtype.kind not in "iu" or raw_numbers.ndim != 1:
            raise DomainError("atomic numbers must be a one-dimensional integer array")
        numbers = raw_numbers.astype(np.int64)
        if lattice.shape != (3, 3) or not np.all(np.isfinite(lattice)):
            raise DomainError("the lattice must be a finite 3x3 matrix")
        if not float(np.linalg.det(lattice)) > 0.0:
            raise DomainError("the lattice must be right handed (det > 0)")
        if (
            positions.ndim != 2
            or positions.shape[1] != 3
            or len(positions) < 1
            or not np.all(np.isfinite(positions))
        ):
            raise DomainError("fractional positions must be a finite N x 3 array, N >= 1")
        if numbers.shape != (len(positions),) or np.any(numbers < 1) or np.any(numbers > 118):
            raise DomainError("atomic numbers must be N integers in 1..118")
        for array in (lattice, positions, numbers):
            array.setflags(write=False)
        object.__setattr__(self, "lattice", lattice)
        object.__setattr__(self, "fractional_positions", positions)
        object.__setattr__(self, "atomic_numbers", numbers)

    @classmethod
    def from_cell(cls, cell: PrimitiveCell) -> ExportedStructure:
        return cls(
            np.asarray(cell.lattice, dtype=np.float64),
            np.asarray(cell.fractional_positions, dtype=np.float64),
            np.asarray(cell.atomic_numbers),
        )

    def to_json(self) -> dict[str, object]:
        """JSON-ready fields; ``tolist`` yields Python floats, written by ``repr``."""

        return {
            "lattice": self.lattice.tolist(),
            "fractional_positions": self.fractional_positions.tolist(),
            "atomic_numbers": self.atomic_numbers.tolist(),
        }

    @classmethod
    def from_json(cls, value: Mapping[str, object]) -> ExportedStructure:
        numbers = value.get("atomic_numbers")
        if not isinstance(numbers, list) or not numbers:
            raise DomainError("atomic_numbers must be a nonempty list")
        return cls(
            _matrix(value.get("lattice"), name="lattice", columns=3),
            _matrix(value.get("fractional_positions"), name="fractional_positions", columns=3),
            np.array(
                [_integer(item, name="atomic number", minimum=1) for item in numbers],
                dtype=np.int64,
            ),
        )

    def same_as(self, other: ExportedStructure) -> bool:
        """Bitwise equality of all three arrays."""

        return (
            self.lattice.tobytes() == other.lattice.tobytes()
            and self.fractional_positions.shape == other.fractional_positions.shape
            and self.fractional_positions.tobytes() == other.fractional_positions.tobytes()
            and self.atomic_numbers.tobytes() == other.atomic_numbers.tobytes()
        )


def structure_from_payload(payload: bytes) -> ExportedStructure:
    """The primitive cell a canonical certified-matcher payload encodes, bit-exactly.

    The payload is validated by the matcher's own validator first; its lattice
    line holds the nine row-major entries and every site line ``Z x y z``.
    """

    validate_physical_payload(payload)
    lines = payload.decode("ascii").split("\n")[1:-1]
    lattice = [float(entry) for entry in lines[0].split(" ")[1:]]
    numbers = []
    positions = []
    for line in lines[1:]:
        fields = line.split(" ")
        numbers.append(int(fields[1]))
        positions.append([float(fields[2]), float(fields[3]), float(fields[4])])
    return ExportedStructure(
        np.array(lattice, dtype=np.float64).reshape(3, 3),
        np.array(positions, dtype=np.float64),
        np.array(numbers, dtype=np.int64),
    )


def case_digest(case: Mapping[str, object]) -> str:
    """SHA-256 of the case's canonical JSON without its wall-clock ``seconds`` field."""

    stable = {key: value for key, value in case.items() if key != "seconds"}
    text = json.dumps(stable, sort_keys=True, allow_nan=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@dataclass(frozen=True, slots=True, eq=False)
class ExportedAttempt:
    """One attempt of one case; ``structure`` is ``None`` exactly when not decoded."""

    attempt: int
    decoded: bool
    failure: str | None
    valid: bool
    certified_match: bool
    certified_rms: float | None
    shortest_distance: float | None
    structure: ExportedStructure | None

    def __post_init__(self) -> None:
        if self.decoded != (self.structure is not None):
            raise DomainError("an attempt has a structure exactly when it decoded")
        if self.valid != (self.decoded and self.failure is None):
            raise DomainError("an attempt is valid exactly when it decoded without failure")
        if not self.decoded and self.failure is None:
            raise DomainError("an undecoded attempt must name its failed stage")
        if self.certified_match and not self.valid:
            raise DomainError("only a valid attempt can match the target")
        if self.certified_match != (self.certified_rms is not None):
            raise DomainError("certified_rms is given exactly for a matched attempt")
        if self.certified_rms is not None and self.certified_rms < 0.0:
            raise DomainError("certified_rms must be nonnegative")
        if self.decoded != (self.shortest_distance is not None):
            raise DomainError("shortest_distance is given exactly for a decoded attempt")
        if self.shortest_distance is not None and self.shortest_distance < 0.0:
            raise DomainError("shortest_distance must be nonnegative")

    @classmethod
    def from_json(cls, value: object, *, index: int) -> ExportedAttempt:
        if not isinstance(value, Mapping) or set(value) != _ATTEMPT_KEYS:
            raise DomainError(
                f"attempt {index} must have exactly the fields {sorted(_ATTEMPT_KEYS)}"
            )
        if _integer(value["attempt"], name="attempt", minimum=0) != index:
            raise DomainError("attempt entries must be in attempt order")
        decoded = _boolean(value["decoded"], name="decoded")
        failure = value["failure"]
        if failure is not None:
            failure = _text(failure, name="failure")
        has_cell = [value[key] is not None for key in ("lattice", "fractional_positions",
                                                       "atomic_numbers")]
        if any(has_cell) and not all(has_cell):
            raise DomainError("an attempt's structure fields are all present or all null")
        return cls(
            attempt=index,
            decoded=decoded,
            failure=failure,
            valid=_boolean(value["valid"], name="valid"),
            certified_match=_boolean(value["certified_match"], name="certified_match"),
            certified_rms=_optional_float(value["certified_rms"], name="certified_rms"),
            shortest_distance=_optional_float(
                value["shortest_distance"], name="shortest_distance"
            ),
            structure=ExportedStructure.from_json(value) if all(has_cell) else None,
        )


@dataclass(frozen=True, slots=True, eq=False)
class ExportedCase:
    """One finished case of the export."""

    record_id: str
    track: str
    seed: int
    cover_protocol: str
    space_group: str
    case_sha256: str
    target: ExportedStructure
    target_payload: bytes
    sources: tuple[Mapping[str, str], ...]
    structures: tuple[ExportedAttempt, ...]

    @property
    def key(self) -> tuple[str, str]:
        return self.record_id, self.track

    @property
    def attempts(self) -> int:
        return len(self.structures)

    @classmethod
    def from_json(cls, value: object) -> ExportedCase:
        """Validate one case line completely; any defect is a :class:`DomainError`."""

        if not isinstance(value, Mapping) or set(value) != _CASE_KEYS:
            raise DomainError(
                f"a case record must have exactly the fields {sorted(_CASE_KEYS)}"
            )
        if value["kind"] != CASE_KIND:
            raise DomainError(f"a case record must have kind {CASE_KIND!r}")
        attempts = _integer(value["attempts"], name="attempts", minimum=1)
        entries = value["structures"]
        if not isinstance(entries, list) or len(entries) != attempts:
            raise DomainError("a case record must describe every one of its attempts")
        digest = _text(value["case_sha256"], name="case_sha256")
        if not _DIGEST.fullmatch(digest):
            raise DomainError("case_sha256 must be a lowercase SHA-256 digest")
        target = value["target"]
        if not isinstance(target, Mapping) or set(target) != {
            "lattice",
            "fractional_positions",
            "atomic_numbers",
            "payload",
        }:
            raise DomainError("the target must hold its cell and its payload")
        payload_text = _text(target["payload"], name="target payload")
        try:
            payload = payload_text.encode("ascii")
        except UnicodeEncodeError as exc:
            raise DomainError("the target payload must be ASCII") from exc
        structure = ExportedStructure.from_json(target)
        if not structure.same_as(structure_from_payload(payload)):
            raise DomainError("the target cell differs from the cell of its payload")
        sources = value["sources"]
        if not isinstance(sources, list):
            raise DomainError("sources must be a list")
        parsed_sources = []
        for item in sources:
            if not isinstance(item, Mapping) or set(item) != _SOURCE_KEYS:
                raise DomainError(
                    f"every source must have exactly the fields {sorted(_SOURCE_KEYS)}"
                )
            parsed_sources.append({key: _text(item[key], name=key) for key in sorted(item)})
        return cls(
            record_id=_text(value["record_id"], name="record_id"),
            track=_text(value["track"], name="track"),
            seed=_integer(value["seed"], name="seed", minimum=0),
            cover_protocol=_text(value["cover_protocol"], name="cover_protocol"),
            space_group=_text(value["space_group"], name="space_group"),
            case_sha256=digest,
            target=structure,
            target_payload=payload,
            sources=tuple(parsed_sources),
            structures=tuple(
                ExportedAttempt.from_json(entry, index=index)
                for index, entry in enumerate(entries)
            ),
        )


def csp_case_record(
    case: Mapping[str, object],
    *,
    target_payload: bytes,
    cells: Sequence[PrimitiveCell | None],
    failures: Sequence[str | None],
    certified_match: Sequence[bool],
    certified_rms: Mapping[int, float],
) -> dict[str, object]:
    """JSON-ready record of one finished harness case (without ``sources``).

    ``cells[j]`` is the decoded primitive cell of attempt ``j`` or ``None``;
    ``failures[j]`` its failure label; ``certified_match`` and ``certified_rms``
    are the harness's matcher decisions and witness RMS values.  The case must
    be complete, since its digest is part of the record.
    """

    count = case.get("attempts")
    if isinstance(count, bool) or not isinstance(count, int) or count < 1:
        raise DomainError("the case must carry its positive attempt count")
    shortest = case.get("shortest_distances")
    if not isinstance(shortest, list) or len(shortest) != count:
        raise DomainError("the case must carry one shortest distance per attempt")
    if not len(cells) == len(failures) == len(certified_match) == count:
        raise DomainError("cells, failures and decisions must cover every attempt")
    structures: list[dict[str, object]] = []
    for index, cell in enumerate(cells):
        entry: dict[str, object] = {
            "attempt": index,
            "decoded": cell is not None,
            "failure": failures[index],
            "valid": cell is not None and failures[index] is None,
            "certified_match": bool(certified_match[index]),
            "certified_rms": certified_rms.get(index),
            "shortest_distance": shortest[index],
            "lattice": None,
            "fractional_positions": None,
            "atomic_numbers": None,
        }
        if cell is not None:
            entry.update(ExportedStructure.from_cell(cell).to_json())
        structures.append(entry)
    target = structure_from_payload(target_payload)
    return {
        "kind": CASE_KIND,
        "record_id": case["record_id"],
        "track": case["track"],
        "seed": case["seed"],
        "attempts": count,
        "cover_protocol": case["cover_protocol"],
        "space_group": case["space_group"],
        "case_sha256": case_digest(case),
        "target": {**target.to_json(), "payload": target_payload.decode("ascii")},
        "structures": structures,
    }


def export_header(run_header: Mapping[str, object]) -> dict[str, object]:
    """First line of an export: schema, conventions and the run's progress header."""

    return {
        "schema": STRUCTURE_EXPORT_SCHEMA,
        "conventions": dict(CONVENTIONS),
        "run": json.loads(json.dumps(run_header, sort_keys=True, allow_nan=False)),
    }


def _line(value: Mapping[str, object]) -> str:
    return json.dumps(value, sort_keys=True, allow_nan=False) + "\n"


def _ends_with_newline(path: Path) -> bool:
    with path.open("rb") as handle:
        handle.seek(0, os.SEEK_END)
        if handle.tell() == 0:
            return False
        handle.seek(-1, os.SEEK_END)
        return handle.read(1) == b"\n"


class _Lines:
    """Header and case objects of an export, read lazily line by line.

    A line that is not JSON is a write torn by an interruption: it is counted in
    ``ignored`` and skipped, exactly as the harness skips a torn progress line.
    """

    def __init__(self, path: Path) -> None:
        self._path = path
        self.ignored = 0
        try:
            with path.open(encoding="utf-8", newline="\n") as handle:
                first = handle.readline()
        except OSError as exc:
            raise DomainError(f"cannot read the structure export {path}: {exc}") from exc
        try:
            header = json.loads(first)
        except json.JSONDecodeError as exc:
            raise DomainError("the structure export has no readable header") from exc
        if not isinstance(header, dict) or header.get("schema") != STRUCTURE_EXPORT_SCHEMA:
            raise DomainError(f"the structure export is not {STRUCTURE_EXPORT_SCHEMA}")
        if header.get("conventions") != dict(CONVENTIONS):
            raise DomainError("the structure export declares other conventions")
        self.header: dict[str, object] = header

    def __iter__(self) -> Iterator[tuple[str, dict[str, object]]]:
        """Yield ``(line text, object)`` for every readable case line."""

        self.ignored = 0
        with self._path.open(encoding="utf-8", newline="\n") as handle:
            handle.readline()
            for raw in handle:
                text = raw[:-1] if raw.endswith("\n") else raw
                if not text:
                    continue
                try:
                    value = json.loads(text)
                except json.JSONDecodeError:
                    self.ignored += 1
                    continue
                if not isinstance(value, dict):
                    raise DomainError("every structure-export line must be a JSON object")
                yield text, value


@dataclass(frozen=True, slots=True)
class StructureExport:
    """A read export: its header and one resolved record per ``(record_id, track)``."""

    header: Mapping[str, object]
    cases: Mapping[tuple[str, str], ExportedCase]
    ignored_lines: int
    """Torn (undecodable) lines."""
    unused_records: int
    """Readable records not returned: superseded or extra copies, or other cases."""


def read_structure_export(
    path: str | Path, *, cases: Iterable[Mapping[str, object]] | None = None
) -> StructureExport:
    """Read and validate an export, resolving records written twice by a resume.

    Every readable line is validated completely.  Without ``cases`` all records
    of one ``(record_id, track)`` must be identical.  With ``cases`` (the cases
    of the result, or of the progress file) exactly those cases are returned,
    each the record whose ``case_sha256`` is the case's digest; a case without
    such a record is an error.  Records are canonical JSON lines, so identical
    content means identical text.
    """

    lines = _Lines(Path(path))
    grouped: dict[tuple[str, str], list[tuple[str, ExportedCase]]] = {}
    total = 0
    for text, value in lines:
        parsed = ExportedCase.from_json(value)
        grouped.setdefault(parsed.key, []).append((text, parsed))
        total += 1
    resolved: dict[tuple[str, str], ExportedCase] = {}
    if cases is None:
        for key, entries in grouped.items():
            if any(text != entries[0][0] for text, _ in entries[1:]):
                raise DomainError(f"conflicting structure records for {key}")
            resolved[key] = entries[0][1]
    else:
        for case in cases:
            key = (str(case["record_id"]), str(case["track"]))
            if key in resolved:
                raise DomainError(f"case {key} is given twice")
            digest = case_digest(case)
            chosen = [entry for entry in grouped.get(key, []) if entry[1].case_sha256 == digest]
            if not chosen:
                raise DomainError(f"the structure export has no record of case {key}")
            if any(text != chosen[0][0] for text, _ in chosen[1:]):
                raise DomainError(f"conflicting structure records for {key}")
            resolved[key] = chosen[0][1]
    return StructureExport(lines.header, resolved, lines.ignored, total - len(resolved))


class StructureExportWriter:
    """Append-only writer of an export; one line per finished case, flushed per case."""

    def __init__(
        self,
        path: Path,
        *,
        sources: Mapping[str, Sequence[Mapping[str, str]]] | None,
        required: int,
    ) -> None:
        self._path = path
        self._sources = sources
        self._required = required
        self._written = 0

    @classmethod
    def create(
        cls,
        path: str | Path,
        run_header: Mapping[str, object],
        *,
        sources: Mapping[str, Sequence[Mapping[str, str]]] | None = None,
    ) -> StructureExportWriter:
        """Start a new export; an existing file is never overwritten."""

        target = Path(path)
        with target.open("x", encoding="utf-8") as handle:
            handle.write(_line(export_header(run_header)))
        return cls(target, sources=sources, required=0)

    @classmethod
    def resume(
        cls,
        path: str | Path,
        run_header: Mapping[str, object],
        done: Iterable[Mapping[str, object]],
        *,
        sources: Mapping[str, Sequence[Mapping[str, str]]] | None = None,
    ) -> StructureExportWriter:
        """Continue an export whose run resumes with the finished cases ``done``."""

        target = Path(path)
        lines = _Lines(target)
        if lines.header != export_header(run_header):
            raise DomainError("the structure export was written under another run header")
        present = {
            tuple(str(value.get(name)) for name in ("record_id", "track", "case_sha256"))
            for _, value in lines
        }
        finished = list(done)
        missing = [
            case
            for case in finished
            if (str(case["record_id"]), str(case["track"]), case_digest(case)) not in present
        ]
        if missing:
            raise DomainError(
                f"the structure export lacks {len(missing)} finished cases; it cannot be "
                "completed without recomputing them"
            )
        if not _ends_with_newline(target):
            with target.open("a", encoding="utf-8") as handle:
                handle.write("\n")
        return cls(target, sources=sources, required=len(finished))

    @property
    def path(self) -> Path:
        return self._path

    def write(self, record: Mapping[str, object]) -> None:
        """Validate a harness record (adding its ``sources``) and append it."""

        complete = dict(record)
        record_id = str(complete.get("record_id"))
        complete["sources"] = (
            []
            if self._sources is None
            else [dict(item) for item in self._sources.get(record_id, ())]
        )
        ExportedCase.from_json(complete)
        line = _line(complete)
        with self._path.open("a", encoding="utf-8") as handle:
            handle.write(line)
        self._written += 1

    def manifest(self) -> dict[str, object]:
        """What this invocation wrote, for the result file."""

        return {
            "schema": STRUCTURE_EXPORT_SCHEMA,
            "file": self._path.name,
            "records_written": self._written,
            "finished_cases_verified": self._required,
        }


__all__ = [
    "CASE_KIND",
    "CONVENTIONS",
    "STRUCTURE_EXPORT_SCHEMA",
    "ExportedAttempt",
    "ExportedCase",
    "ExportedStructure",
    "PrimitiveCell",
    "StructureExport",
    "StructureExportWriter",
    "case_digest",
    "csp_case_record",
    "export_header",
    "read_structure_export",
    "structure_from_payload",
]
