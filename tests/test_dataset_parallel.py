"""Opt-in parallel, resumable row compilation on a fast synthetic P1 corpus.

Every pool here uses real ``spawn`` worker processes; ``_FixtureRecipe`` is a
module-level class so that workers can import it.  The production v7 pipeline
on real pilot rows is exercised in ``test_dataset_parallel_pilot.py``.
"""

from __future__ import annotations

import importlib
import json
import os
import pickle
import subprocess
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from fractions import Fraction
from hashlib import sha256
from pathlib import Path

import pytest
from test_dataset_builder import (
    _canonical_record,
    _cod_scope,
    _compiler,
    _FixtureTargetBuilder,
    _manifest,
)

from crystalatlas.catalogue import MINIMAL_CATALOGUE, CertifiedCatalogue
from crystalatlas.dataset_builder import (
    AcceptedDatasetRow,
    CompiledDataset,
    DatasetCandidate,
    DatasetCompiler,
    DatasetRejection,
    DatasetRowCompiler,
    DatasetRowExecutor,
    DatasetRowOutcome,
    RejectionStage,
    SourceRecordReference,
)
from crystalatlas.dataset_identity import DeduplicationLevel, IdentityPolicy
from crystalatlas.dataset_parallel import (
    ParallelCompileProgress,
    ParallelCompileSummary,
    ParallelRowExecutor,
    ParallelWorkKey,
    _catalogue_content_sha256,
    _dump_catalogue,
    _load_catalogue,
)
from crystalatlas.dataset_splits import SplitFractions, SplitMode
from crystalatlas.dataset_storage import write_compiled_dataset
from crystalatlas.errors import AmbiguousPreprocessingError, DomainError, InvariantViolation
from crystalatlas.ingestion import CanonicalTrainingRecord, RawPeriodicStructure
from crystalatlas.training_targets import ExactFixtureTrainingTarget

# Identity bins are centred on k / 10**7, so this shift puts nitrogen exactly on
# a torus-cell wall, x = (5 000 000 + 1/2) / 10**7: an identity-stage rejection.
_BOUNDARY_SHIFT = Fraction(10**7 + 1, 2 * 10**7) - Fraction(1, 7)
_KNOWN_SHIFTS = (
    Fraction(0),
    Fraction(1, 17),
    Fraction(2, 17),
    Fraction(3, 17),
    Fraction(4, 17),
    _BOUNDARY_SHIFT,
)
_UNKNOWN_SHIFT = Fraction(1, 5)  # a structure the builder refuses: preprocessing stage
_NOT_CIF = "this is not a CIF data block"  # strict-parse stage
_ROWS: tuple[tuple[str, Fraction | None], ...] = (
    ("row-00", Fraction(0)),
    ("row-01", Fraction(1, 17)),
    ("row-02", Fraction(0)),  # alias of row-00
    ("row-03", None),
    ("row-04", Fraction(2, 17)),
    ("row-05", _BOUNDARY_SHIFT),
    ("row-06", _UNKNOWN_SHIFT),
    ("row-07", Fraction(3, 17)),
    ("row-08", Fraction(4, 17)),
    ("row-09", Fraction(1, 17)),  # alias of row-01
    ("row-10", Fraction(2, 17)),  # alias of row-04
)
_SPLITS = SplitFractions.from_values("1/2", "1/4", "1/4")


def _template(shift: Fraction) -> CanonicalTrainingRecord[ExactFixtureTrainingTarget]:
    return _canonical_record(shift=shift, source_id="parallel-fixture")


def _bind(
    template: CanonicalTrainingRecord[ExactFixtureTrainingTarget], raw: RawPeriodicStructure
) -> CanonicalTrainingRecord[ExactFixtureTrainingTarget]:
    receipt = replace(template.canonicalized.receipt, source_fingerprint=raw.fingerprint)
    return replace(
        template,
        raw_structure=raw,
        canonicalized=replace(template.canonicalized, receipt=receipt),
    )


@dataclass(frozen=True)
class _FixtureRecipe:
    """Worker recipe for the P1 fixture builder, importable by spawned workers."""

    builder_fingerprint: str = "f" * 64
    abort_shifts: tuple[Fraction, ...] = ()
    worker_builder_fingerprint: str | None = None
    parent_process: int = field(default_factory=os.getpid)

    def build(self, catalogue: CertifiedCatalogue) -> DatasetRowCompiler:
        # The fixture lifts with this process's MINIMAL_CATALOGUE, so its row
        # compiler declares that object (equal content to the shipped copy).
        if catalogue.fingerprint != MINIMAL_CATALOGUE.fingerprint:
            raise DomainError("the P1 fixture needs the minimal catalogue")
        known = {_template(shift).raw_structure.fingerprint: shift for shift in _KNOWN_SHIFTS}
        abort = frozenset(self.abort_shifts)

        def target(
            raw: RawPeriodicStructure,
        ) -> CanonicalTrainingRecord[ExactFixtureTrainingTarget]:
            shift = known.get(raw.fingerprint)
            if shift is None:
                raise AmbiguousPreprocessingError("structure is not a fixture template")
            if shift in abort:
                raise TypeError(f"fixture programming error at shift {shift}")
            return _bind(_template(shift), raw)

        fingerprint = self.builder_fingerprint
        if self.worker_builder_fingerprint is not None and os.getpid() != self.parent_process:
            fingerprint = self.worker_builder_fingerprint
        return DatasetRowCompiler(
            _FixtureTargetBuilder(target, builder_fingerprint=fingerprint),
            MINIMAL_CATALOGUE,
            IdentityPolicy(require_all_230=False),
        )


@dataclass(frozen=True)
class _Corpus:
    compiler: DatasetCompiler
    candidates: tuple[DatasetCandidate, ...]
    roots: dict[tuple[str, str], Path]
    recipe: _FixtureRecipe


@dataclass(frozen=True)
class _Built:
    build_manifest_fingerprint: str
    storage_fingerprint: str
    files: dict[str, bytes]
    rejections: tuple[DatasetRejection, ...]
    aliases: tuple[int, ...]


def _corpus(tmp_path: Path, recipe: _FixtureRecipe | None = None) -> _Corpus:
    selected = _FixtureRecipe() if recipe is None else recipe
    candidates = tuple(
        DatasetCandidate(
            SourceRecordReference("cod", "fixture-release-1", record_id),
            _NOT_CIF if shift is None else _template(shift).raw_structure,
            _cod_scope(record_id),
        )
        for record_id, shift in _ROWS
    )
    manifest, roots = _manifest(
        tmp_path / "source",
        tuple((item.reference.source_record_id, item.payload_sha256) for item in candidates),
    )
    compiler = _compiler(
        manifest,
        selected.build(MINIMAL_CATALOGUE).target_builder,  # type: ignore[arg-type]
        deduplication_level=DeduplicationLevel.POLYMORPH,
    )
    return _Corpus(compiler, candidates, roots, selected)


def _compile(corpus: _Corpus, executor: DatasetRowExecutor | None) -> CompiledDataset:
    return corpus.compiler.compile(
        corpus.candidates,
        artifact_roots=corpus.roots,
        split_modes=tuple(SplitMode),
        split_fractions=_SPLITS,
        require_nonempty_splits=False,
        row_executor=executor,
    )


def _tree(root: Path) -> dict[str, bytes]:
    return {
        path.relative_to(root).as_posix(): path.read_bytes()
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


def _build(corpus: _Corpus, destination: Path, executor: DatasetRowExecutor | None) -> _Built:
    dataset = _compile(corpus, executor)
    storage = write_compiled_dataset(dataset, destination, records_per_shard=2)
    return _Built(
        dataset.manifest.fingerprint,
        storage.fingerprint,
        _tree(destination),
        dataset.rejections,
        tuple(sorted(len(record.aliases) for record in dataset.records)),
    )


def _executor(corpus: _Corpus, **options: object) -> ParallelRowExecutor:
    return ParallelRowExecutor(recipe=corpus.recipe, **options)  # type: ignore[arg-type]


def test_worker_counts_one_two_and_three_reproduce_the_serial_store(tmp_path: Path) -> None:
    corpus = _corpus(tmp_path)
    serial = _build(corpus, tmp_path / "serial", None)
    assert serial.aliases == (1, 1, 2, 2, 2)  # rows 00/02, 01/09 and 04/10 are aliases
    for workers in (1, 2, 3):
        summaries: list[ParallelCompileSummary] = []
        parallel = _build(
            corpus,
            tmp_path / f"workers-{workers}",
            _executor(corpus, workers=workers, chunk_size=2, report=summaries.append),
        )
        assert parallel == serial
        (summary,) = summaries
        counts = (summary.chunk_count, summary.computed_chunks, summary.reused_chunks)
        assert counts == (6, 6, 0)
        assert 1 <= len(summary.worker_setup_seconds) <= workers
        assert summary.work_key is None and summary.start_method == "spawn"
        assert all(value is not None and value >= 0.0 for value in summary.row_seconds)


def test_rejections_keep_their_stage_exception_and_message(tmp_path: Path) -> None:
    corpus = _corpus(tmp_path)
    serial = _compile(corpus, None)
    parallel = _compile(corpus, _executor(corpus, workers=3, chunk_size=1))
    assert parallel.rejections == serial.rejections
    assert parallel.manifest.fingerprint == serial.manifest.fingerprint
    assert {
        item.reference.source_record_id: (item.stage, item.exception_type)
        for item in serial.rejections
    } == {
        "row-03": (RejectionStage.PARSE, "DomainError"),
        "row-05": (RejectionStage.IDENTITY, "AmbiguousIdentityError"),
        "row-06": (RejectionStage.CRYSTALLOGRAPHY, "AmbiguousPreprocessingError"),
    }


def test_in_process_executor_matches_the_default_loop(tmp_path: Path) -> None:
    corpus = _corpus(tmp_path)

    def in_process(
        compiler: DatasetCompiler, candidates: tuple[DatasetCandidate, ...]
    ) -> tuple[DatasetRowOutcome, ...]:
        return tuple(compiler.row_compiler(candidate) for candidate in candidates)

    assert _build(corpus, tmp_path / "a", in_process) == _build(corpus, tmp_path / "b", None)


def test_compile_refuses_misaligned_executor_outcomes(tmp_path: Path) -> None:
    corpus = _corpus(tmp_path)

    def executor_from(
        arrange: Callable[[list[DatasetRowOutcome]], Sequence[DatasetRowOutcome]],
    ) -> DatasetRowExecutor:
        def run(
            compiler: DatasetCompiler, candidates: tuple[DatasetCandidate, ...]
        ) -> Sequence[DatasetRowOutcome]:
            return arrange([compiler.row_compiler(candidate) for candidate in candidates])

        return run

    with pytest.raises(InvariantViolation, match="different input row"):
        _compile(corpus, executor_from(lambda rows: rows[::-1]))
    with pytest.raises(InvariantViolation, match="wrong number"):
        _compile(corpus, executor_from(lambda rows: rows[:-1]))
    with pytest.raises(TypeError, match="wrong type"):
        _compile(corpus, executor_from(lambda rows: [object()] * len(rows)))  # type: ignore[list-item]


def _key_directory(work: Path) -> Path:
    (directory,) = tuple(work.iterdir())
    return directory


def test_interrupted_compile_resumes_to_a_byte_identical_store(tmp_path: Path) -> None:
    corpus = _corpus(tmp_path)
    serial = _build(corpus, tmp_path / "serial", None)
    work = tmp_path / "work"
    events: list[ParallelCompileProgress] = []

    def interrupt_after_two_chunks(event: ParallelCompileProgress) -> None:
        events.append(event)
        if sum(not item.reused for item in events) == 2:
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        _build(
            corpus,
            tmp_path / "interrupted",
            _executor(
                corpus,
                workers=2,
                chunk_size=2,
                work_directory=work,
                progress=interrupt_after_two_chunks,
            ),
        )
    assert not (tmp_path / "interrupted").exists()
    directory = _key_directory(work)
    finished = sorted(path.name for path in directory.glob("chunk-*.rows"))
    assert len(finished) == 2
    (directory / ".partial-left-by-a-crash").write_bytes(b"torn")

    summaries: list[ParallelCompileSummary] = []
    resumed = _build(
        corpus,
        tmp_path / "resumed",
        _executor(
            corpus, workers=2, chunk_size=2, work_directory=work, report=summaries.append
        ),
    )
    assert resumed == serial
    assert (summaries[-1].reused_chunks, summaries[-1].computed_chunks) == (2, 4)
    assert not (directory / ".partial-left-by-a-crash").exists()
    assert json.loads((directory / "work-key.json").read_bytes())["chunk_size"] == 2

    again = _build(
        corpus,
        tmp_path / "again",
        _executor(
            corpus, workers=3, chunk_size=2, work_directory=work, report=summaries.append
        ),
    )
    assert again == serial
    assert (summaries[-1].reused_chunks, summaries[-1].computed_chunks) == (6, 0)
    assert summaries[-1].catalogue_transfer_bytes == 0  # no worker was started


def test_resume_refuses_tampered_or_unexpected_work(tmp_path: Path) -> None:
    corpus = _corpus(tmp_path)
    work = tmp_path / "work"
    executor = _executor(corpus, workers=1, chunk_size=4, work_directory=work)
    _compile(corpus, executor)
    directory = _key_directory(work)
    chunk = directory / "chunk-000001.rows"
    original = chunk.read_bytes()

    chunk.write_bytes(original[:-1] + bytes([original[-1] ^ 1]))
    with pytest.raises(DomainError, match="disagrees with its rows or digest"):
        _compile(corpus, executor)

    header, _ = original.split(b"\n", 1)
    hostile = pickle.dumps(os.getcwd, protocol=5)
    fields = json.loads(header)
    fields["payload_byte_count"] = len(hostile)
    fields["payload_sha256"] = sha256(hostile).hexdigest()
    chunk.write_bytes(
        json.dumps(fields, sort_keys=True, separators=(",", ":")).encode() + b"\n" + hostile
    )
    with pytest.raises(DomainError, match="disallowed global"):
        _compile(corpus, executor)

    chunk.write_bytes(original)
    (directory / "notes.txt").write_text("not work data")
    with pytest.raises(DomainError, match="unexpected entry"):
        _compile(corpus, executor)
    (directory / "notes.txt").unlink()

    key = directory / "work-key.json"
    key.write_bytes(key.read_bytes().replace(b'"chunk_size":4', b'"chunk_size":5'))
    with pytest.raises(DomainError, match="does not describe this compile"):
        _compile(corpus, executor)


def test_work_key_binds_rows_order_chunking_and_row_compiler(tmp_path: Path) -> None:
    corpus = _corpus(tmp_path)
    rows, row_compiler = corpus.candidates, corpus.compiler.row_compiler
    key = ParallelWorkKey.for_rows(row_compiler, rows, chunk_size=2)
    assert key == ParallelWorkKey.for_rows(row_compiler, rows, chunk_size=2)
    other_builder = replace(
        row_compiler,
        target_builder=_FixtureTargetBuilder(lambda raw: raw, builder_fingerprint="e" * 64),  # type: ignore[arg-type, return-value]
    )
    variants = (
        ParallelWorkKey.for_rows(row_compiler, rows, chunk_size=3),
        ParallelWorkKey.for_rows(row_compiler, rows[:-1], chunk_size=2),
        ParallelWorkKey.for_rows(row_compiler, rows[::-1], chunk_size=2),
        ParallelWorkKey.for_rows(other_builder, rows, chunk_size=2),
    )
    assert len({key.digest, *(item.digest for item in variants)}) == 5
    description = json.loads(key.payload)
    assert "dataset_parallel.py" in description["code"]["crystalatlas_sources"]
    assert description["rows"]["count"] == len(rows)


def test_recipe_must_reproduce_the_parent_row_compiler(tmp_path: Path) -> None:
    corpus = _corpus(tmp_path)
    with pytest.raises(DomainError, match="does not reproduce"):
        _compile(
            corpus,
            ParallelRowExecutor(workers=1, recipe=_FixtureRecipe(builder_fingerprint="e" * 64)),
        )
    with pytest.raises(DomainError, match="no worker recipe is known"):
        _compile(corpus, ParallelRowExecutor(workers=1))


def test_worker_that_builds_another_row_compiler_fails_closed(tmp_path: Path) -> None:
    corpus = _corpus(tmp_path)
    recipe = _FixtureRecipe(worker_builder_fingerprint="e" * 64)
    with pytest.raises(DomainError, match="worker setup failed.*differs from the parent"):
        _compile(corpus, ParallelRowExecutor(workers=2, chunk_size=3, recipe=recipe))


def test_non_rejection_error_aborts_with_the_first_failing_row(tmp_path: Path) -> None:
    recipe = _FixtureRecipe(abort_shifts=(Fraction(2, 17), Fraction(4, 17)))
    corpus = _corpus(tmp_path, recipe)
    with pytest.raises(TypeError) as serial:
        _compile(corpus, None)
    with pytest.raises(TypeError) as parallel:
        _compile(corpus, _executor(corpus, workers=3, chunk_size=1))
    assert str(serial.value) == str(parallel.value) == "fixture programming error at shift 2/17"


def test_catalogue_ships_by_value_and_outcomes_share_it_by_reference(tmp_path: Path) -> None:
    payload = _dump_catalogue(MINIMAL_CATALOGUE)
    shipped = _load_catalogue(
        payload,
        fingerprint=MINIMAL_CATALOGUE.fingerprint,
        content_sha256=_catalogue_content_sha256(MINIMAL_CATALOGUE),
    )
    assert shipped is not MINIMAL_CATALOGUE
    assert shipped.fingerprint == MINIMAL_CATALOGUE.fingerprint
    with pytest.raises(DomainError, match="disagrees with the parent"):
        _load_catalogue(
            payload, fingerprint=MINIMAL_CATALOGUE.fingerprint, content_sha256="0" * 64
        )

    corpus = _corpus(tmp_path)
    outcomes = _executor(corpus, workers=1, chunk_size=11)(corpus.compiler, corpus.candidates)
    accepted = [item for item in outcomes if isinstance(item, AcceptedDatasetRow)]
    assert accepted and all(
        item.record.target.layout.catalogue is MINIMAL_CATALOGUE for item in accepted
    )


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"workers": 0}, "workers must be a positive integer"),
        ({"workers": True}, "workers must be a positive integer"),
        ({"workers": 2, "chunk_size": 0}, "chunk_size must be a positive integer"),
    ],
)
def test_executor_options_are_validated(options: dict[str, object], message: str) -> None:
    with pytest.raises(DomainError, match=message):
        ParallelRowExecutor(**options)  # type: ignore[arg-type]


@pytest.fixture
def v7_runner(monkeypatch: pytest.MonkeyPatch) -> object:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    return importlib.import_module("compile_mp20_research_v7")


def test_v7_cli_declares_the_opt_in_options(v7_runner: object) -> None:
    completed = subprocess.run(
        [sys.executable, v7_runner.__file__, "--help"],  # type: ignore[attr-defined]
        capture_output=True,
        text=True,
        check=True,
    )
    for option in ("--workers", "--work-directory", "--chunk-size"):
        assert option in completed.stdout


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"workers": 0}, "workers must be a positive integer"),
        ({"chunk_size": 4}, "chunk size applies only"),
    ],
)
def test_v7_parallel_options_fail_before_any_work(
    v7_runner: object, tmp_path: Path, options: dict[str, object], message: str
) -> None:
    arguments: dict[str, object] = {
        name: tmp_path / name
        for name in ("bundle", "source_manifest", "certification", "destination", "receipt")
    }
    arguments.update(
        {
            name: "0" * 64
            for name in (
                "expected_source_sha256",
                "expected_source_fingerprint",
                "expected_certification_sha256",
                "expected_certification_fingerprint",
            )
        }
    )
    with pytest.raises(DomainError, match=message):
        v7_runner.compile_v7(**arguments, **options)  # type: ignore[attr-defined]
