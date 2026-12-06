"""Assemble, or audit, the pinned offline source bundle of the full CDVAE MP-20 corpus.

Every row of the three published containers at CDVAE revision f857f598 (train,
val and test) becomes one record of snapshot ``cdvae-f857f598-full-v1``, in file
order (train, then val, then test), under the full-corpus scope policy.  Each
record's scope evidence carries its published partition and the digest of its
row metadata (partition, row index, material ID, CIF digest and every property
field); its record ID is the material ID.  The archive validator replays every
record against the archived containers, so the snapshot holds exactly the
published rows in exactly this order.

The bundle authorizes nothing: as for the 512-row pilot bundle, its declaration
leaves every use UNRESOLVED, and a separately reviewed manifest records the
owner's training approval.  The acquisition receipt is verified by the pilot's
own code against the pilot's byte pins.  The external trust pin is written
before the source manifest, which is the sole completion marker.  Existing or
partial destinations are never reused or deleted, and inputs are never
modified.  No network or GPU is used.
"""

from __future__ import annotations

import argparse
import sys
from hashlib import sha256
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prepare_mp20_pilot as pilot  # noqa: E402
from prepare_mp20_source_bundle import ACQUISITION_SHA, EVIDENCE, _pinned  # noqa: E402

from crystalatlas.dataset_orchestration import load_local_cif_candidates  # noqa: E402
from crystalatlas.dataset_provenance import (  # noqa: E402
    CDVAE_MP20_PARTITIONS,
    ArtifactChecksum,
    ArtifactRole,
    DatasetSnapshot,
    DatasetSourceManifest,
    DatasetSourceReceipt,
    DatasetUseRequest,
    Permission,
    RecordScopePolicy,
    canonical_record_index_bytes,
    canonical_record_payload_index_bytes,
    canonical_record_scope_index_bytes,
    evaluate_dataset_use,
    full_cdvae_mp20_container_uri,
    full_cdvae_mp20_containers,
    full_cdvae_mp20_scope,
    full_cdvae_mp20_selection_spec_bytes,
    full_cdvae_mp20_source,
    ordered_record_ids_sha256,
    ordered_record_payloads_sha256,
    ordered_record_scopes_sha256,
)
from crystalatlas.errors import DomainError  # noqa: E402
from crystalatlas.historical_mp20 import read_full_mp20_rows  # noqa: E402

SNAPSHOT_ID = "cdvae-f857f598-full-v1"
# The unresolved declaration dates the licence evidence it cites: the source
# review of 2026-09-14, the same date the pilot bundle's declaration carries.
EVIDENCE_REVIEWED_ON = "2026-09-14"
PIN_SCHEMA = "crystalatlas.mp20-source-bundle-pin.v1"
# The full source manifest lists one DATA artifact per distinct CIF (about
# 45 thousand), several megabytes of JSON; the pilot's 4 MiB bound is too small.
MANIFEST_LIMIT_BYTES = 256 * 1024 * 1024
_PIN_FIELDS = frozenset(
    {
        "schema",
        "source_manifest_fingerprint",
        "manifest_sha256",
        "input_manifest_fingerprint",
        "record_count",
        "artifact_count",
        "training_authorized",
        "permission",
        "assembler_sha256",
    }
)


def require_acquisition_pins() -> None:
    """The full-corpus policy must pin exactly the bytes the acquisition receipt pins."""
    expected = tuple(
        (partition, pilot.FROZEN_FILES[f"{partition}.csv"][2], pilot.SPLIT_COUNTS[partition])
        for partition in CDVAE_MP20_PARTITIONS
    )
    if full_cdvae_mp20_containers() != expected or set(pilot.SPLIT_COUNTS) != set(
        CDVAE_MP20_PARTITIONS
    ):
        raise DomainError("full-corpus policy pins disagree with the acquisition pins")
    if any(
        full_cdvae_mp20_container_uri(partition) != f"{pilot.BASE_URI}/{partition}.csv"
        for partition in CDVAE_MP20_PARTITIONS
    ):
        raise DomainError("full-corpus policy names another source revision or location")


def full_snapshot_identity() -> dict[str, object]:
    """Snapshot fields that identify the full corpus, derived from the pins alone.

    The ordered record, payload and scope digests are not listed: the archive
    validator re-derives every record from the archived containers instead.
    """
    return {
        "source_id": full_cdvae_mp20_source(reviewed_on=EVIDENCE_REVIEWED_ON).source_id,
        "snapshot_id": SNAPSHOT_ID,
        "record_count": sum(count for _, _, count in full_cdvae_mp20_containers()),
        "selection_spec_sha256": sha256(full_cdvae_mp20_selection_spec_bytes()).hexdigest(),
    }


def _check_paths(
    source: Path, evidence: Path, destination: Path, trust_pin: Path
) -> tuple[Path, Path, Path, Path]:
    source, evidence = (pilot._plain_path(path, must_exist=True) for path in (source, evidence))
    destination = pilot._plain_path(destination, must_exist=False)
    trust_pin = pilot._plain_path(trust_pin, must_exist=False)
    if destination.exists() or trust_pin.exists():
        raise DomainError("bundle destination and external pin must both be new")
    if trust_pin == destination or destination in trust_pin.parents:
        raise DomainError("trust pin must be stored outside the source bundle")
    if any(trust_pin == path or path in trust_pin.parents for path in (source, evidence)):
        raise DomainError("trust pin must not modify an input tree")
    if any(
        destination == path or destination in path.parents or path in destination.parents
        for path in (source, evidence)
    ):
        raise DomainError("bundle output must not overlap any input tree")
    return source, evidence, destination, trust_pin


def assemble(
    source: Path,
    evidence: Path,
    destination: Path,
    trust_pin: Path,
    *,
    expected_acquisition_sha256: str = ACQUISITION_SHA,
) -> dict[str, Any]:
    """Verify the acquisition, derive every record, publish the bundle, return its pin."""
    source, evidence, destination, trust_pin = _check_paths(
        source, evidence, destination, trust_pin
    )
    require_acquisition_pins()
    pilot._verify_acquisition(source, expected_acquisition_sha256)
    acquisition = pilot._strict_json(
        _pinned(source / "acquisition.json", expected_acquisition_sha256)
    )
    rows = read_full_mp20_rows(
        {partition: source / f"{partition}.csv" for partition in CDVAE_MP20_PARTITIONS}
    )
    record_ids = tuple(row.material_id for row in rows)
    payload_rows = tuple((row.material_id, row.cif_sha256) for row in rows)
    scopes = tuple(
        (
            row.material_id,
            full_cdvae_mp20_scope(
                source_metadata_sha256=row.metadata_sha256, source_partition=row.split
            ),
        )
        for row in rows
    )
    # Generated artifacts. Distinct rows may share CIF bytes: one content-addressed
    # DATA file then serves every row that cites its digest; no row is dropped.
    generated: dict[str, tuple[ArtifactRole, bytes]] = {
        "selection.json": (
            ArtifactRole.SELECTION_SPEC,
            full_cdvae_mp20_selection_spec_bytes(),
        ),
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
            canonical_record_scope_index_bytes(scopes),
        ),
    }
    for row in rows:
        generated.setdefault(
            f"cifs/{row.cif_sha256}.cif", (ArtifactRole.DATA, row.cif.encode("utf-8"))
        )
    # Copied artifacts: one linear plan, no traversal, glob or copied symlink.
    copies: list[tuple[Path, ArtifactChecksum]] = []

    def plan(path: Path, name: str, digest: str, role: ArtifactRole) -> None:
        copies.append((path, ArtifactChecksum(role, name, digest, len(_pinned(path, digest)))))

    for name, (_, _, digest) in pilot.FROZEN_FILES.items():
        output_name = "upstream-README.md" if name == "README.md" else name
        plan(source / name, output_name, digest, ArtifactRole.AUXILIARY)
    plan(
        source / "acquisition.json",
        "acquisition.json",
        expected_acquisition_sha256,
        ArtifactRole.AUXILIARY,
    )
    for name, digest in EVIDENCE.items():
        role = ArtifactRole.TERMS if name.startswith("mp-provider-") else ArtifactRole.AUXILIARY
        plan(evidence / name, name, digest, role)
    artifacts = tuple(
        ArtifactChecksum(role, name, sha256(raw).hexdigest(), len(raw))
        for name, (role, raw) in generated.items()
    ) + tuple(artifact for _, artifact in copies)
    declaration = full_cdvae_mp20_source(reviewed_on=EVIDENCE_REVIEWED_ON)
    snapshot = DatasetSnapshot(
        source_id=declaration.source_id,
        snapshot_id=SNAPSHOT_ID,
        retrieved_utc=acquisition["retrieved_utc"],
        retrieval_uri=f"https://github.com/txie-93/cdvae/tree/{pilot.REVISION}/data/mp_20",
        selection_spec_sha256=sha256(generated["selection.json"][1]).hexdigest(),
        ordered_record_ids_sha256=ordered_record_ids_sha256(record_ids),
        ordered_record_payloads_sha256=ordered_record_payloads_sha256(payload_rows),
        ordered_record_scopes_sha256=ordered_record_scopes_sha256(scopes),
        record_count=len(rows),
        artifacts=artifacts,
    )
    manifest = DatasetSourceManifest((DatasetSourceReceipt(declaration, snapshot),))
    if evaluate_dataset_use(manifest, DatasetUseRequest(train_model=True)).authorized:
        raise DomainError("inspection bundle must not authorize training")
    destination.parent.mkdir(parents=True, exist_ok=True)
    pilot._plain_path(destination.parent, must_exist=True)
    destination.mkdir(exist_ok=False)
    (destination / "cifs").mkdir()
    for name, (_, raw) in generated.items():
        pilot._write_exclusive(destination / name, raw)
    for path, artifact in copies:
        pilot._write_exclusive(
            destination / artifact.relative_path, _pinned(path, artifact.sha256)
        )
    loaded = load_local_cif_candidates(
        manifest,
        expected_source_manifest_fingerprint=manifest.fingerprint,
        artifact_roots={(declaration.source_id, SNAPSHOT_ID): destination},
    )
    if tuple(item.reference.source_record_id for item in loaded.candidates) != record_ids:
        raise DomainError("assembled candidate order changed")
    result = {
        "schema": PIN_SCHEMA,
        "source_manifest_fingerprint": manifest.fingerprint,
        "manifest_sha256": sha256(manifest.to_json().encode()).hexdigest(),
        "input_manifest_fingerprint": loaded.manifest.fingerprint,
        "record_count": len(loaded.candidates),
        "artifact_count": len(artifacts),
        "training_authorized": False,
        "permission": "unresolved",
        "assembler_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    trust_pin.parent.mkdir(parents=True, exist_ok=True)
    pilot._plain_path(trust_pin.parent, must_exist=True)
    pilot._write_exclusive(trust_pin, pilot._canonical_bytes(result) + b"\n")
    # Sole completion marker. Failed/partial directories remain available for inspection.
    pilot._write_exclusive(destination / "source-manifest.json", manifest.to_json().encode())
    return result


def read_pinned_manifest(
    bundle: Path, trust_pin: Path, expected_pin_sha256: str
) -> tuple[dict[str, Any], bytes]:
    """Return a checked external pin and the exact source-manifest bytes it pins."""
    bundle = pilot._plain_path(bundle, must_exist=True)
    trust_pin = pilot._plain_path(trust_pin, must_exist=True)
    if bundle == trust_pin or bundle in trust_pin.parents:
        raise DomainError("trust pin must be outside the bundle")
    pin = pilot._strict_json(_pinned(trust_pin, expected_pin_sha256, limit=16384))
    if not isinstance(pin, dict) or set(pin) != _PIN_FIELDS:
        raise DomainError("unexpected source-bundle pin fields")
    if (
        pin["schema"] != PIN_SCHEMA
        or pin["training_authorized"] is not False
        or pin["permission"] != "unresolved"
        or any(
            type(pin[key]) is not int or pin[key] <= 0
            for key in ("record_count", "artifact_count")
        )
    ):
        raise DomainError("source-bundle pin does not describe an unresolved archive")
    for key in ("source_manifest_fingerprint", "manifest_sha256", "input_manifest_fingerprint"):
        value = pin[key]
        if (
            not isinstance(value, str)
            or len(value) != 64
            or any(c not in "0123456789abcdef" for c in value)
        ):
            raise DomainError("pin digest must be lowercase SHA-256")
    raw = _pinned(bundle / "source-manifest.json", pin["manifest_sha256"], MANIFEST_LIMIT_BYTES)
    return pin, raw


def audit(bundle: Path, trust_pin: Path, expected_pin_sha256: str) -> dict[str, Any]:
    """Read-only audit of an unresolved full bundle against its external pin.

    The pin SHA must come from a trusted location, not from the bundle under
    audit.  This checks archive integrity, the row-by-row replay and the
    permission status, not canonical targets.
    """
    pin, raw = read_pinned_manifest(bundle, trust_pin, expected_pin_sha256)
    bundle = pilot._plain_path(bundle, must_exist=True)
    manifest = DatasetSourceManifest.from_json(raw.decode("utf-8"))
    if len(manifest.receipts) != 1:
        raise DomainError("expected one full-corpus source receipt")
    receipt = manifest.receipts[0]
    if (
        receipt.source.record_scope_policy is not RecordScopePolicy.CDVAE_MP20_FULL
        or receipt.source.license.training_use is not Permission.UNRESOLVED
        or len(receipt.snapshot.artifacts) != pin["artifact_count"]
    ):
        raise DomainError("source declaration or artifact count disagrees with pin")
    identity = full_snapshot_identity()
    if any(getattr(receipt.snapshot, key) != value for key, value in identity.items()):
        raise DomainError("bundle snapshot is not the full-corpus snapshot")
    loaded = load_local_cif_candidates(
        manifest,
        expected_source_manifest_fingerprint=pin["source_manifest_fingerprint"],
        artifact_roots={(receipt.source.source_id, receipt.snapshot.snapshot_id): bundle},
    )
    if (
        len(loaded.candidates) != pin["record_count"]
        or loaded.manifest.fingerprint != pin["input_manifest_fingerprint"]
    ):
        raise DomainError("loaded records disagree with external pin")
    if evaluate_dataset_use(manifest, DatasetUseRequest(train_model=True)).authorized:
        raise DomainError("unresolved inspection bundle unexpectedly authorizes training")
    return {
        "schema": "crystalatlas.mp20-source-bundle-audit.v1",
        "external_pin_sha256": expected_pin_sha256,
        "source_manifest_fingerprint": manifest.fingerprint,
        "input_manifest_fingerprint": loaded.manifest.fingerprint,
        "record_count": len(loaded.candidates),
        "artifact_count": len(receipt.snapshot.artifacts),
        "training_authorized": False,
        "canonical_targets_checked": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("assemble", help="build a new bundle and its external pin")
    for name in ("source", "evidence", "destination", "trust-pin"):
        build.add_argument(f"--{name}", type=Path, required=True)
    check = commands.add_parser("audit", help="audit a bundle against its external pin")
    check.add_argument("--bundle", type=Path, required=True)
    check.add_argument("--trust-pin", type=Path, required=True)
    check.add_argument("--expected-pin-sha256", required=True)
    args = parser.parse_args()
    if args.command == "assemble":
        result = assemble(args.source, args.evidence, args.destination, args.trust_pin)
    else:
        result = audit(args.bundle, args.trust_pin, args.expected_pin_sha256)
    print(pilot._canonical_bytes(result).decode())


if __name__ == "__main__":
    main()
