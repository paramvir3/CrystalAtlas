"""Compile the full CDVAE MP-20 corpus under the deployed v7 preprocessing policy.

The target builder, deduplication, accounting and authenticated store of
``compile_mp20_research_v7.py`` (tau = 1e-4 A, scale-relative ranking quantum
1e-9, quantization-equivalent orbit merging, primitive atom bound 20/80, the
default ``loewner-v2`` chart, ``--cover-label-policy``), applied to the reviewed
full-corpus snapshot ``cdvae-f857f598-full-v1`` (45,229 rows) instead of the
512-row pilot.  The snapshot is checked by identity and by replaying every row
against its archived containers, not against the pilot's freeze.

It writes the four leakage-free split views and the upstream view
``upstream-v1``: the published train/val/test assignment verbatim, where a
record that STRUCTURE deduplication merges across partitions goes to test if
any of its rows is a test row, else to validation, else to train.  Per published
partition, the receipt counts the rows lost to preprocessing rejections and to
merges, so that a benchmark number can say "evaluated on N of 9,046".

This CPU-only runner grants no data-use permission, changes no tolerance beyond
the declared v7 values, retains every input in accepted/duplicate/rejected
accounting, and never reuses or removes a destination.
"""

from __future__ import annotations

import argparse
import platform
import sys
import time
from collections import Counter
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compile_mp20_research_pilot import _source_hashes, _validate_paths  # noqa: E402
from compile_mp20_research_v7 import (  # noqa: E402
    V7_MAX_PRIMITIVE_ATOMS,
    V7_RELATIVE_METRIC_QUANTUM,
    V7_TAU,
    _print_progress,
    _validate_work_directory,
)
from prepare_mp20_full_bundle import MANIFEST_LIMIT_BYTES, full_snapshot_identity  # noqa: E402
from prepare_mp20_pilot import (  # noqa: E402
    _canonical_bytes,
    _plain_path,
    _strict_json,
    _write_exclusive,
)
from prepare_mp20_source_bundle import _pinned  # noqa: E402

from crystalatlas.catalogue import CertifiedCatalogue  # noqa: E402
from crystalatlas.certification import CrystallographyCertification  # noqa: E402
from crystalatlas.config import DomainConfig  # noqa: E402
from crystalatlas.cover_labels import (  # noqa: E402
    COVER_LABEL_POLICIES,
    DEFAULT_COVER_LABEL_POLICY,
)
from crystalatlas.dataset_builder import (  # noqa: E402
    CatalogueDatasetTargetBuilder,
    DatasetBuildManifest,
    DatasetCompiler,
)
from crystalatlas.dataset_identity import DeduplicationLevel  # noqa: E402
from crystalatlas.dataset_orchestration import (  # noqa: E402
    compile_local_cif_dataset,
    load_local_cif_candidates,
)
from crystalatlas.dataset_parallel import (  # noqa: E402
    DEFAULT_CHUNK_SIZE,
    ParallelCompileSummary,
    ParallelRowExecutor,
)
from crystalatlas.dataset_provenance import (  # noqa: E402
    DatasetSourceManifest,
    DatasetUseRequest,
    RecordScopePolicy,
    declared_source_partition,
    evaluate_dataset_use,
    full_cdvae_mp20_containers,
)
from crystalatlas.dataset_splits import (  # noqa: E402
    AnySplitMode,
    DatasetSplitManifest,
    SourceSplitMode,
    SplitMode,
    account_source_split,
)
from crystalatlas.dataset_storage import DatasetStore  # noqa: E402
from crystalatlas.errors import DomainError  # noqa: E402
from crystalatlas.full_catalogue import build_full_catalogue, pinned_hall_numbers  # noqa: E402
from crystalatlas.ingestion import CatalogueTargetAssigner  # noqa: E402
from crystalatlas.standardization import SpglibPolicy, SpglibStandardizer  # noqa: E402

FULL_SPLIT_MODES: tuple[AnySplitMode, ...] = (*SplitMode, SourceSplitMode.UPSTREAM)
DEFAULT_RECORDS_PER_SHARD = 1024
_PUBLISHED_NAMES = {"train": "train", "validation": "val", "test": "test"}


def v7_target_builder(
    catalogue: CertifiedCatalogue,
    *,
    tau: float = V7_TAU,
    relative_metric_quantum: float = V7_RELATIVE_METRIC_QUANTUM,
    max_primitive_atoms: int = V7_MAX_PRIMITIVE_ATOMS,
    cover_label_policy: str = DEFAULT_COVER_LABEL_POLICY,
) -> CatalogueDatasetTargetBuilder:
    """The target builder of ``compile_mp20_research_v7.compile_v7``, argument for argument."""
    policy = SpglibPolicy(
        symprec=tau,
        idealization_tolerance_angstrom=tau,
        relative_metric_quantum=relative_metric_quantum,
    )
    domain = DomainConfig(
        max_primitive_atoms=max_primitive_atoms, max_raw_atoms=4 * max_primitive_atoms
    )
    return CatalogueDatasetTargetBuilder(
        SpglibStandardizer(pinned_hall_numbers(), policy),
        CatalogueTargetAssigner(catalogue, merge_quantization_equivalent_orbits=True),
        domain,
        cover_label_policy=cover_label_policy,
    )


def full_reviewed_manifest(
    path: Path, expected_sha256: str, expected_fingerprint: str
) -> DatasetSourceManifest:
    """Read the externally pinned reviewed manifest and require the full-corpus snapshot."""
    manifest = DatasetSourceManifest.from_json(
        _pinned(path, expected_sha256, limit=MANIFEST_LIMIT_BYTES).decode("utf-8")
    )
    if manifest.fingerprint != expected_fingerprint:
        raise DomainError("reviewed source manifest disagrees with external fingerprint")
    if len(manifest.receipts) != 1:
        raise DomainError("the full corpus requires exactly one source snapshot")
    receipt = manifest.receipts[0]
    if receipt.source.record_scope_policy is not RecordScopePolicy.CDVAE_MP20_FULL:
        raise DomainError("the full corpus requires the full MP20 scope policy")
    identity = full_snapshot_identity()
    if any(getattr(receipt.snapshot, key) != value for key, value in identity.items()):
        raise DomainError("reviewed manifest does not describe the full-corpus snapshot")
    evaluate_dataset_use(manifest, DatasetUseRequest(train_model=True)).require_authorized()
    return manifest


def upstream_report(
    build: DatasetBuildManifest,
    upstream: DatasetSplitManifest,
    row_partitions: dict[str, str],
) -> dict[str, Any]:
    """Exact per-partition fate of every published row, and the view's overlap with train."""
    accounts = account_source_split(
        upstream,
        row_partitions=row_partitions,
        record_rows={
            record.record_id: tuple(alias.source_record_id for alias in record.aliases)
            for record in build.records
        },
        rejected_rows=tuple(item.reference.source_record_id for item in build.rejections),
    )
    rejected_by_stage = Counter(
        (row_partitions[item.reference.source_record_id], item.stage.value)
        for item in build.rejections
    )
    summaries = {record.record_id: record for record in build.records}
    members = {
        partition: [
            summaries[record_id]
            for record_id, split in upstream.record_assignments
            if split == partition
        ]
        for partition in ("train", "validation", "test")
    }
    compositions = {record.composition_key for record in members["train"]}
    polymorphs = {record.polymorph_key for record in members["train"]}
    overlap = {
        partition: {
            "records": len(members[partition]),
            "composition_in_train": sum(
                record.composition_key in compositions for record in members[partition]
            ),
            "polymorph_in_train": sum(
                record.polymorph_key in polymorphs for record in members[partition]
            ),
        }
        for partition in ("validation", "test")
    }
    return {
        "rule": "test if any row is a test row, else validation, else train",
        "partitions": {
            account.partition: {
                **account.to_dict(),
                "published_name": _PUBLISHED_NAMES[account.partition],
                "rejected_by_stage": {
                    stage: count
                    for (partition, stage), count in sorted(rejected_by_stage.items())
                    if partition == account.partition
                },
            }
            for account in accounts
        },
        "overlap_with_train": overlap,
    }


def compile_full_v7(
    *,
    bundle: Path,
    source_manifest: Path,
    expected_source_sha256: str,
    expected_source_fingerprint: str,
    certification: Path,
    expected_certification_sha256: str,
    expected_certification_fingerprint: str,
    destination: Path,
    receipt: Path,
    split_seed: int = 20261012,
    tau: float = V7_TAU,
    relative_metric_quantum: float = V7_RELATIVE_METRIC_QUANTUM,
    max_primitive_atoms: int = V7_MAX_PRIMITIVE_ATOMS,
    cover_label_policy: str = DEFAULT_COVER_LABEL_POLICY,
    records_per_shard: int = DEFAULT_RECORDS_PER_SHARD,
    workers: int = 1,
    work_directory: Path | None = None,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
) -> dict[str, Any]:
    if type(split_seed) is not int or split_seed < 0:
        raise DomainError("split seed must be a nonnegative integer")
    if type(records_per_shard) is not int or records_per_shard < 1:
        raise DomainError("records per shard must be a positive integer")
    # The opt-in parallel row stage of phase D2, exactly as in compile_mp20_research_v7.
    if type(workers) is not int or workers < 1:
        raise DomainError("workers must be a positive integer")
    parallel = workers > 1 or work_directory is not None
    if chunk_size != DEFAULT_CHUNK_SIZE and not parallel:
        raise DomainError("the chunk size applies only with --workers > 1 or --work-directory")
    bundle, source_manifest, certification, destination, receipt = _validate_paths(
        bundle, source_manifest, certification, destination, receipt
    )
    if work_directory is not None:
        work_directory = _validate_work_directory(
            work_directory,
            inputs=(bundle, source_manifest, certification),
            outputs=(destination, receipt),
        )
    manifest = full_reviewed_manifest(
        source_manifest, expected_source_sha256, expected_source_fingerprint
    )
    proof = CrystallographyCertification.from_dict(
        _strict_json(_pinned(certification, expected_certification_sha256, limit=1024 * 1024))
    )
    if proof.receipt_fingerprint != expected_certification_fingerprint:
        raise DomainError("crystallographic proof disagrees with external fingerprint")
    import numpy as np
    import spglib

    before = _source_hashes()
    started = time.perf_counter()
    source = manifest.receipts[0]
    roots = {(source.source.source_id, source.snapshot.snapshot_id): bundle}
    # Replays every row against the archived containers before any physics runs,
    # and reads each row's published partition from its authenticated scope.
    print("Replaying all published rows against the archived containers", flush=True)
    loaded = load_local_cif_candidates(
        manifest,
        expected_source_manifest_fingerprint=expected_source_fingerprint,
        artifact_roots=roots,
    )
    row_partitions: dict[str, str] = {}
    for candidate in loaded.candidates:
        partition = declared_source_partition(candidate.scope_evidence)
        if partition is None:
            raise DomainError("a full-corpus row declares no published partition")
        row_partitions[candidate.reference.source_record_id] = partition
    published = Counter(_PUBLISHED_NAMES[p] for p in row_partitions.values())
    if published != {name: count for name, _, count in full_cdvae_mp20_containers()}:
        raise DomainError("published partition sizes disagree with the pinned containers")
    del loaded
    print("Binding all-230 catalogue and the v7 target builder", flush=True)
    catalogue = build_full_catalogue()
    proof.require_for(catalogue)
    builder = v7_target_builder(
        catalogue,
        tau=tau,
        relative_metric_quantum=relative_metric_quantum,
        max_primitive_atoms=max_primitive_atoms,
        cover_label_policy=cover_label_policy,
    )
    print(f"target builder fingerprint {builder.builder_fingerprint}", flush=True)
    compiler = DatasetCompiler(
        catalogue=catalogue,
        crystallography_certification=proof,
        source_manifest=manifest,
        use_request=DatasetUseRequest(train_model=True),
        target_builder=builder,
        deduplication_level=DeduplicationLevel.STRUCTURE,
    )
    summaries: list[ParallelCompileSummary] = []
    row_executor = None
    if parallel:
        row_executor = ParallelRowExecutor(
            workers=workers,
            work_directory=work_directory,
            chunk_size=chunk_size,
            progress=_print_progress,
            report=summaries.append,
        )
        print(
            f"Per-row stage: {workers} spawn workers, chunks of {chunk_size} rows"
            + ("" if work_directory is None else f", resumable work in {work_directory}"),
            flush=True,
        )
    count = source.snapshot.record_count
    print(f"Compiling all {count} inputs; rejects will not be replaced", flush=True)
    built = compile_local_cif_dataset(
        compiler,
        expected_source_manifest_fingerprint=expected_source_fingerprint,
        expected_crystallography_receipt_fingerprint=expected_certification_fingerprint,
        artifact_roots=roots,
        destination=destination,
        split_modes=FULL_SPLIT_MODES,
        split_seed=split_seed,
        require_nonempty_splits=True,
        records_per_shard=records_per_shard,
        row_executor=row_executor,
    )
    if built.input_count != count:
        raise DomainError("compiler lost the full-corpus input denominator")
    with DatasetStore.open(
        destination,
        expected_build_manifest_fingerprint=built.build_manifest_fingerprint,
        expected_source_manifest_fingerprint=expected_source_fingerprint,
        expected_storage_fingerprint=built.storage_manifest_fingerprint,
    ) as store:
        splits = {
            mode.value: {
                "fingerprint": store.split_manifest_for(mode).manifest_fingerprint,
                "record_counts": dict(store.split_manifest_for(mode).record_counts),
                "group_counts": dict(store.split_manifest_for(mode).group_counts),
            }
            for mode in FULL_SPLIT_MODES
        }
        upstream = upstream_report(
            store.build_manifest,
            store.split_manifest_for(SourceSplitMode.UPSTREAM),
            row_partitions,
        )
        rejection_counts = Counter(
            (item.stage.value, item.exception_type, item.reason)
            for item in store.build_manifest.rejections
        )
    if _source_hashes() != before:
        raise DomainError("package source changed during compilation; not certified")
    report = {
        "schema": "crystalatlas.mp20-full-v7-compilation.v1",
        "snapshot_id": source.snapshot.snapshot_id,
        "build_receipt": built.to_dict(),
        "source_manifest_sha256": expected_source_sha256,
        "crystallography_receipt_sha256": expected_certification_sha256,
        "runner_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
        "package_sources": before,
        "source_tree_unchanged": True,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "spglib": spglib.__version__,
        "domain": asdict(builder.domain),
        "standardizer_policy": asdict(builder.standardizer.policy),
        "merge_quantization_equivalent_orbits": True,
        "cover_label_policy": cover_label_policy,
        "target_builder_fingerprint": builder.builder_fingerprint,
        "split_seed": split_seed,
        "splits": splits,
        "upstream": upstream,
        "rejections": [
            {"stage": stage, "exception": exception, "reason": reason, "count": count}
            for (stage, exception, reason), count in sorted(rejection_counts.items())
        ],
        "deduplicated_alias_count": built.accepted_pre_dedup_count - built.output_count,
        # Phase D2: operational record of the opt-in parallel row stage only.
        **(
            {"parallel_compile": [summary.to_dict() for summary in summaries]}
            if parallel
            else {}
        ),
        "total_seconds": time.perf_counter() - started,
        "scope": "controlled research corpus under the v7 policy; benchmark denominators "
        "per published partition; no learning or generation-quality claim",
    }
    receipt.parent.mkdir(parents=True, exist_ok=True)
    _plain_path(receipt.parent, must_exist=True)
    _write_exclusive(receipt, _canonical_bytes(report) + b"\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("bundle", "source-manifest", "certification", "destination", "receipt"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in (
        "source-sha256",
        "source-fingerprint",
        "certification-sha256",
        "certification-fingerprint",
    ):
        parser.add_argument(f"--expected-{name}", required=True)
    parser.add_argument("--split-seed", type=int, default=20261012)
    parser.add_argument("--tau", type=float, default=V7_TAU)
    parser.add_argument(
        "--relative-metric-quantum", type=float, default=V7_RELATIVE_METRIC_QUANTUM
    )
    parser.add_argument("--max-primitive-atoms", type=int, default=V7_MAX_PRIMITIVE_ATOMS)
    parser.add_argument(
        "--cover-label-policy",
        choices=COVER_LABEL_POLICIES,
        default=DEFAULT_COVER_LABEL_POLICY,
        help="opt-in class-canonical cover labels (review 2026-11-20, C1)",
    )
    parser.add_argument("--records-per-shard", type=int, default=DEFAULT_RECORDS_PER_SHARD)
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="opt-in: spawn worker processes for the per-row stage (1 keeps today's path)",
    )
    parser.add_argument(
        "--work-directory",
        type=Path,
        default=None,
        help="opt-in: resumable per-chunk work on a local disk (flock), kept after success",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=DEFAULT_CHUNK_SIZE,
        help="rows per work chunk of the parallel stage",
    )
    report = compile_full_v7(**vars(parser.parse_args()))
    test = report["upstream"]["partitions"]["test"]
    print(
        _canonical_bytes(
            {
                "receipt_sha256": sha256(_canonical_bytes(report) + b"\n").hexdigest(),
                "input_count": report["build_receipt"]["input_count"],
                "output_count": report["build_receipt"]["output_count"],
                "rejection_count": report["build_receipt"]["rejection_count"],
                "upstream_test_records": test["records"],
                "upstream_test_rows": test["source_rows"],
                "total_seconds": round(report["total_seconds"], 1),
            }
        ).decode("utf-8"),
        flush=True,
    )


if __name__ == "__main__":
    main()
