"""Temporary row subsets of the frozen 512-row MP20 pilot bundle, for compile tests.

A subset keeps the reviewed historical declaration (training use as reviewed on
2026-10-12) and every row's reviewed scope evidence, CIF and metadata bytes.
Only the archive's ordered-binding check is specific to the frozen 512-row
selection; :func:`subset_archive_check` performs the same row checks against
that selection's bindings at each row's original rank, and tests install it in
place of :func:`crystalatlas.historical_mp20.require_historical_mp20_archive`.

Nothing here downloads data or writes outside the given destination.  The pilot
bundle is read from ``$CRYSTALATLAS_MP20_PILOT_BUNDLE`` or from
``data/source-bundles/mp20-512-historical-unresolved-v1`` in the repository.
"""

from __future__ import annotations

import json
import os
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

from crystalatlas.dataset_builder import DatasetCandidate
from crystalatlas.dataset_orchestration import load_local_cif_candidates
from crystalatlas.dataset_provenance import (
    ArtifactChecksum,
    ArtifactRole,
    DatasetSnapshot,
    DatasetSourceManifest,
    DatasetSourceReceipt,
    RecordScopePolicy,
    SourceRecordScopeEvidence,
    canonical_record_index_bytes,
    canonical_record_payload_index_bytes,
    canonical_record_scope_index_bytes,
    ordered_record_ids_sha256,
    ordered_record_payloads_sha256,
    ordered_record_scopes_sha256,
)
from crystalatlas.errors import DomainError
from crystalatlas.historical_mp20 import _read_bound

PILOT_BUNDLE_ENVIRONMENT = "CRYSTALATLAS_MP20_PILOT_BUNDLE"
REPOSITORY = Path(__file__).resolve().parents[1]
REVIEWED_MANIFEST = (
    REPOSITORY / "artifacts" / "research_pilot_2026-10-12" / "reviewed-source-manifest.json"
)
CERTIFICATION = REPOSITORY / "artifacts" / "verification" / "crystallography-receipt.json"
CERTIFICATION_SHA256 = "12bb3879a81116cd8020db51400d346285f685edc6764aa283370f99cb79142d"

# Pilot ranks of the eight rows the v7 policy rejects (four at each stage family).
V7_REJECTED_RANKS = {
    96: ("certified-crystallographic-preprocessing", "symmetry/Wyckoff classification"),
    130: ("certified-crystallographic-preprocessing", "symmetry/Wyckoff classification"),
    263: ("canonical-identity", "torus-cell boundary"),
    299: ("certified-crystallographic-preprocessing", "primitive canonical vector set"),
    323: ("certified-crystallographic-preprocessing", "primitive canonical vector set"),
    336: ("certified-crystallographic-preprocessing", "symmetry/Wyckoff classification"),
    359: ("certified-crystallographic-preprocessing", "symmetry/Wyckoff classification"),
    495: ("canonical-identity", "identity-cell boundary"),
}


def pilot_bundle() -> Path | None:
    """The local pilot bundle, or ``None`` when this host does not have it."""

    configured = os.environ.get(PILOT_BUNDLE_ENVIRONMENT)
    candidates = [Path(configured)] if configured else []
    candidates.append(
        REPOSITORY / "data" / "source-bundles" / "mp20-512-historical-unresolved-v1"
    )
    for candidate in candidates:
        if (candidate / "record-index.json").is_file() and REVIEWED_MANIFEST.is_file():
            return candidate
    return None


@dataclass(frozen=True, slots=True)
class PilotSubset:
    manifest: DatasetSourceManifest
    root: Path
    ranks: tuple[int, ...]
    archive_check: Callable[..., None]

    @property
    def artifact_roots(self) -> dict[tuple[str, str], Path]:
        receipt = self.manifest.receipts[0]
        return {(receipt.source.source_id, receipt.snapshot.snapshot_id): self.root}


def _copy(bundle: Path, destination: Path, artifact: ArtifactChecksum) -> None:
    raw = _read_bound(bundle, artifact, 64 * 1024 * 1024)
    target = destination / artifact.relative_path
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("xb") as stream:
        stream.write(raw)


def subset_archive_check(
    bindings: Sequence[dict[str, object]], ranks: dict[str, int]
) -> Callable[..., None]:
    """Per-row archive checks of a pilot subset against the frozen 512 bindings."""

    def check(
        receipt: DatasetSourceReceipt,
        root: str | Path,
        rows: tuple[tuple[str, str, SourceRecordScopeEvidence], ...],
    ) -> None:
        if receipt.source.record_scope_policy is not RecordScopePolicy.CDVAE_MP20_HISTORICAL:
            return
        base = Path(root).resolve(strict=True)
        by_digest = {
            (artifact.role, artifact.sha256): artifact
            for artifact in receipt.snapshot.artifacts
        }
        for record_id, payload_sha256, scope in rows:
            scope.require_for(receipt.source)
            binding = bindings[ranks[record_id]]
            if (
                binding["source_record_id"] != record_id
                or binding["payload_sha256"] != payload_sha256
                or binding["source_metadata_sha256"] != scope.source_metadata_sha256
            ):
                raise DomainError("subset row disagrees with its frozen pilot binding")
            _read_bound(
                base, by_digest[(ArtifactRole.DATA, payload_sha256)], 16 * 1024 * 1024
            )
            _read_bound(
                base,
                by_digest[(ArtifactRole.AUXILIARY, scope.source_metadata_sha256)],
                2 * 1024 * 1024,
            )

    return check


def build_pilot_subset(bundle: Path, destination: Path, ranks: Sequence[int]) -> PilotSubset:
    """Copy the selected pilot rows, in pilot order, into a new snapshot directory."""

    selected = tuple(sorted(set(ranks)))
    reviewed = DatasetSourceManifest.from_json(REVIEWED_MANIFEST.read_text(encoding="utf-8"))
    receipt = reviewed.receipts[0]
    source, parent = receipt.source, receipt.snapshot
    loaded = load_local_cif_candidates(
        reviewed,
        expected_source_manifest_fingerprint=reviewed.fingerprint,
        artifact_roots={(source.source_id, parent.snapshot_id): bundle},
    )
    rows: tuple[DatasetCandidate, ...] = tuple(loaded.candidates[rank] for rank in selected)
    by_digest = {(artifact.role, artifact.sha256): artifact for artifact in parent.artifacts}
    by_path = {artifact.relative_path: artifact for artifact in parent.artifacts}
    claims = dict(rows[0].scope_evidence.claims)
    legal_code = by_path["CC-BY-4.0-legalcode.txt"]
    destination.mkdir(parents=True)
    copied: list[ArtifactChecksum] = []
    for role, digest in (
        (ArtifactRole.TERMS, source.license.terms_evidence_sha256),
        (ArtifactRole.AUXILIARY, claims["review_artifact_sha256"]),
        (ArtifactRole.AUXILIARY, claims["source_container_sha256"]),
        (ArtifactRole.AUXILIARY, claims["selected_bindings_sha256"]),
        (legal_code.role, legal_code.sha256),
        *(
            item
            for row in rows
            for item in (
                (ArtifactRole.DATA, row.payload_sha256),
                (ArtifactRole.AUXILIARY, row.scope_evidence.source_metadata_sha256),
            )
        ),
    ):
        artifact = by_digest[(role, digest)]
        _copy(bundle, destination, artifact)
        copied.append(artifact)
    record_ids = tuple(row.reference.source_record_id for row in rows)
    payload_rows = tuple((row.reference.source_record_id, row.payload_sha256) for row in rows)
    scope_rows = tuple((row.reference.source_record_id, row.scope_evidence) for row in rows)
    selection = (
        json.dumps(
            {
                "schema": "crystalatlas.test-mp20-pilot-subset.v1",
                "parent_snapshot_id": parent.snapshot_id,
                "parent_ordered_record_ids_sha256": parent.ordered_record_ids_sha256,
                "selected_ranks": list(selected),
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        + "\n"
    ).encode("ascii")
    generated = {
        "record-index.json": (
            ArtifactRole.RECORD_INDEX,
            canonical_record_index_bytes(record_ids),
        ),
        "record-payload-index.json": (
            ArtifactRole.PAYLOAD_INDEX,
            canonical_record_payload_index_bytes(payload_rows),
        ),
        "record-scope-index.json": (
            ArtifactRole.SCOPE_INDEX,
            canonical_record_scope_index_bytes(scope_rows),
        ),
        "selection.json": (ArtifactRole.SELECTION_SPEC, selection),
    }
    for name, (role, payload) in generated.items():
        (destination / name).write_bytes(payload)
        copied.append(ArtifactChecksum(role, name, sha256(payload).hexdigest(), len(payload)))
    snapshot = DatasetSnapshot(
        source_id=source.source_id,
        snapshot_id=f"{parent.snapshot_id}-subset-{sha256(selection).hexdigest()[:12]}",
        retrieved_utc=parent.retrieved_utc,
        retrieval_uri=parent.retrieval_uri,
        selection_spec_sha256=sha256(selection).hexdigest(),
        ordered_record_ids_sha256=ordered_record_ids_sha256(record_ids),
        ordered_record_payloads_sha256=ordered_record_payloads_sha256(payload_rows),
        ordered_record_scopes_sha256=ordered_record_scopes_sha256(scope_rows),
        record_count=len(rows),
        artifacts=tuple(copied),
    )
    bindings_artifact = by_digest[(ArtifactRole.AUXILIARY, claims["selected_bindings_sha256"])]
    bindings = json.loads(
        (destination / bindings_artifact.relative_path).read_text(encoding="utf-8")
    )["bindings"]
    rank_of = {
        row.reference.source_record_id: rank for row, rank in zip(rows, selected, strict=True)
    }
    return PilotSubset(
        manifest=DatasetSourceManifest((DatasetSourceReceipt(source, snapshot),)),
        root=destination,
        ranks=selected,
        archive_check=subset_archive_check(bindings, rank_of),
    )
