"""Opt-in parallel compile of real MP20 pilot rows under the deployed v7 policy.

Skipped on hosts without the frozen pilot bundle.  The module builds the
certified all-230 catalogue once in the parent (about 110 s on this Mac); the
workers receive it already certified.  Ten pilot rows: six accepted and four
that v7 rejects, two at each rejection stage.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import pytest
from mp20_pilot_subset import (
    CERTIFICATION,
    CERTIFICATION_SHA256,
    V7_REJECTED_RANKS,
    PilotSubset,
    build_pilot_subset,
    pilot_bundle,
)

from crystalatlas import dataset_builder, dataset_orchestration
from crystalatlas.certification import CrystallographyCertification
from crystalatlas.config import DomainConfig
from crystalatlas.dataset_builder import CatalogueDatasetTargetBuilder, DatasetCompiler
from crystalatlas.dataset_identity import DeduplicationLevel
from crystalatlas.dataset_orchestration import (
    LocalDatasetBuildReceipt,
    compile_local_cif_dataset,
)
from crystalatlas.dataset_parallel import (
    ParallelCompileProgress,
    ParallelCompileSummary,
    ParallelRowExecutor,
)
from crystalatlas.dataset_provenance import DatasetUseRequest
from crystalatlas.dataset_splits import SplitMode
from crystalatlas.dataset_storage import DatasetStore
from crystalatlas.full_catalogue import build_full_catalogue, pinned_hall_numbers
from crystalatlas.ingestion import CatalogueTargetAssigner
from crystalatlas.standardization import SpglibPolicy, SpglibStandardizer

BUNDLE = pilot_bundle()
pytestmark = pytest.mark.skipif(
    BUNDLE is None, reason="frozen MP20 pilot bundle not on this host"
)

V7_BUILDER_FINGERPRINT = "f1f9d1ee6888293c093aca3fcaeaa3be08172d95596d3326c2f649f541ca6e5c"
RANKS = (0, 1, 2, 3, 4, 5, 96, 263, 299, 495)


@dataclass(frozen=True)
class _Stored:
    receipt: LocalDatasetBuildReceipt
    files: dict[str, bytes]
    rejections: tuple[tuple[str, str, str, str], ...]


@dataclass(frozen=True)
class _V7:
    subset: PilotSubset
    compiler: DatasetCompiler
    crystallography_fingerprint: str
    serial: _Stored


def _tree(root: Path) -> dict[str, bytes]:
    return {
        path.relative_to(root).as_posix(): path.read_bytes()
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


def _store(
    subset: PilotSubset,
    compiler: DatasetCompiler,
    crystallography_fingerprint: str,
    destination: Path,
    executor: ParallelRowExecutor | None,
) -> _Stored:
    receipt = compile_local_cif_dataset(
        compiler,
        expected_source_manifest_fingerprint=subset.manifest.fingerprint,
        expected_crystallography_receipt_fingerprint=crystallography_fingerprint,
        artifact_roots=subset.artifact_roots,
        destination=destination,
        split_modes=tuple(SplitMode),
        split_seed=20261012,
        require_nonempty_splits=False,
        records_per_shard=4,
        row_executor=executor,
    )
    with DatasetStore.open(
        destination,
        expected_build_manifest_fingerprint=receipt.build_manifest_fingerprint,
        expected_source_manifest_fingerprint=receipt.source_manifest_fingerprint,
        expected_storage_fingerprint=receipt.storage_manifest_fingerprint,
    ) as store:
        rejections = tuple(
            (
                item.reference.source_record_id,
                item.stage.value,
                item.exception_type,
                item.reason,
            )
            for item in store.build_manifest.rejections
        )
    return _Stored(receipt, _tree(destination), rejections)


@pytest.fixture(scope="module")
def v7(tmp_path_factory: pytest.TempPathFactory) -> Iterator[_V7]:
    assert BUNDLE is not None
    root = tmp_path_factory.mktemp("pilot-subset")
    subset = build_pilot_subset(BUNDLE, root / "bundle", RANKS)
    raw = CERTIFICATION.read_bytes()
    assert sha256(raw).hexdigest() == CERTIFICATION_SHA256
    proof = CrystallographyCertification.from_dict(json.loads(raw))
    catalogue = build_full_catalogue()
    proof.require_for(catalogue)
    builder = CatalogueDatasetTargetBuilder(
        SpglibStandardizer(
            pinned_hall_numbers(),
            SpglibPolicy(
                symprec=1.0e-4,
                idealization_tolerance_angstrom=1.0e-4,
                relative_metric_quantum=1.0e-9,
            ),
        ),
        CatalogueTargetAssigner(catalogue, merge_quantization_equivalent_orbits=True),
        DomainConfig(max_primitive_atoms=20, max_raw_atoms=80),
    )
    assert builder.builder_fingerprint == V7_BUILDER_FINGERPRINT
    compiler = DatasetCompiler(
        catalogue=catalogue,
        crystallography_certification=proof,
        source_manifest=subset.manifest,
        use_request=DatasetUseRequest(train_model=True),
        target_builder=builder,  # type: ignore[arg-type]
        deduplication_level=DeduplicationLevel.STRUCTURE,
    )
    with pytest.MonkeyPatch.context() as patch:
        # The frozen 512-row ordered-binding check, applied row by row to the subset.
        patch.setattr(dataset_builder, "require_historical_mp20_archive", subset.archive_check)
        patch.setattr(
            dataset_orchestration, "require_historical_mp20_archive", subset.archive_check
        )
        serial = _store(
            subset, compiler, proof.receipt_fingerprint, root / "serial-store", None
        )
        yield _V7(subset, compiler, proof.receipt_fingerprint, serial)


def test_pilot_rows_give_one_store_for_one_two_and_three_workers(
    v7: _V7, tmp_path: Path
) -> None:
    assert v7.serial.receipt.input_count == len(RANKS)
    for workers in (1, 2, 3):
        summaries: list[ParallelCompileSummary] = []
        parallel = _store(
            v7.subset,
            v7.compiler,
            v7.crystallography_fingerprint,
            tmp_path / f"workers-{workers}",
            ParallelRowExecutor(workers=workers, chunk_size=2, report=summaries.append),
        )
        assert parallel.receipt == v7.serial.receipt
        assert parallel.receipt.fingerprint == v7.serial.receipt.fingerprint
        assert parallel.files == v7.serial.files
        assert summaries[0].computed_chunks == 5
        assert all(seconds < 30.0 for seconds in summaries[0].worker_setup_seconds)


def test_pilot_rejections_keep_stage_exception_and_message(v7: _V7, tmp_path: Path) -> None:
    receipt = v7.serial.receipt
    assert (receipt.accepted_pre_dedup_count, receipt.rejection_count) == (6, 4)
    ids = {rank: v7.subset.ranks.index(rank) for rank in V7_REJECTED_RANKS if rank in RANKS}
    record_ids = [
        binding.source_record_id for binding in receipt.local_input_manifest.bindings
    ]
    expected = {
        record_ids[position]: V7_REJECTED_RANKS[rank] for rank, position in ids.items()
    }
    observed = {row[0]: row for row in v7.serial.rejections}
    assert set(observed) == set(expected)
    for record_id, (stage, reason) in expected.items():
        assert observed[record_id][1] == stage
        assert reason in observed[record_id][3]
    parallel = _store(
        v7.subset,
        v7.compiler,
        v7.crystallography_fingerprint,
        tmp_path / "parallel",
        ParallelRowExecutor(workers=3, chunk_size=1),
    )
    assert parallel.rejections == v7.serial.rejections


def test_pilot_compile_interrupted_then_resumed_is_byte_identical(
    v7: _V7, tmp_path: Path
) -> None:
    work = tmp_path / "work"
    events: list[ParallelCompileProgress] = []

    def interrupt(event: ParallelCompileProgress) -> None:
        events.append(event)
        if sum(not item.reused for item in events) == 2:
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        _store(
            v7.subset,
            v7.compiler,
            v7.crystallography_fingerprint,
            tmp_path / "interrupted",
            ParallelRowExecutor(
                workers=2, chunk_size=2, work_directory=work, progress=interrupt
            ),
        )
    assert not (tmp_path / "interrupted").exists()
    summaries: list[ParallelCompileSummary] = []
    resumed = _store(
        v7.subset,
        v7.compiler,
        v7.crystallography_fingerprint,
        tmp_path / "resumed",
        ParallelRowExecutor(
            workers=2, chunk_size=2, work_directory=work, report=summaries.append
        ),
    )
    assert (summaries[0].reused_chunks, summaries[0].computed_chunks) == (2, 3)
    assert resumed.receipt == v7.serial.receipt
    assert resumed.files == v7.serial.files
