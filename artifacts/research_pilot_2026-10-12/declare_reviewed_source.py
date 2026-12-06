"""Materialize the explicit accompanying bounded research-use review once."""

import json
import sys
from hashlib import sha256
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

from audit_mp20_source_bundle import audit  # noqa: E402
from prepare_mp20_pilot import _write_exclusive  # noqa: E402

from crystalatlas.dataset_orchestration import load_local_cif_candidates  # noqa: E402
from crystalatlas.dataset_provenance import (  # noqa: E402
    DatasetSourceManifest,
    DatasetSourceReceipt,
    DatasetUseRequest,
    Permission,
    evaluate_dataset_use,
    historical_cdvae_mp20_source,
)


def main():
    bundle = ROOT / "data/source-bundles/mp20-512-historical-unresolved-v1"
    pin = ROOT / "artifacts/provenance_2026-09-30/source-bundle-pin.json"
    prior = audit(
        bundle, pin, "32772d33cf230ea0d82a119907055fed08bfd998d0a306a4fd1a4cd60789b003"
    )
    original_bytes = (bundle / "source-manifest.json").read_bytes()
    old = DatasetSourceManifest.from_json(original_bytes.decode()).receipts[0]
    source = historical_cdvae_mp20_source(
        reviewed_on="2026-10-12", training_use=Permission.ALLOWED
    )
    reviewed = DatasetSourceManifest((DatasetSourceReceipt(source, old.snapshot),))
    decision = evaluate_dataset_use(reviewed, DatasetUseRequest(train_model=True))
    decision.require_authorized()
    loaded = load_local_cif_candidates(
        reviewed,
        expected_source_manifest_fingerprint=reviewed.fingerprint,
        artifact_roots={(source.source_id, old.snapshot.snapshot_id): bundle},
    )
    assert len(loaded.candidates) == 512
    for field in ("raw_redistribution", "derived_redistribution", "commercial_use"):
        assert getattr(source.license, field) is Permission.UNRESOLVED
    review = Path(__file__).with_name("RESEARCH_USE_REVIEW.md")
    raw = reviewed.to_json().encode()
    receipt = {
        "schema": "crystalatlas.bounded-research-source-decision.v1",
        "reviewed_on": "2026-10-12",
        "reviewer": "Codex engineering review; not provider-signed or legal opinion",
        "review_sha256": sha256(review.read_bytes()).hexdigest(),
        "original_source_manifest_fingerprint": prior["source_manifest_fingerprint"],
        "source_manifest_fingerprint": reviewed.fingerprint,
        "source_manifest_sha256": sha256(raw).hexdigest(),
        "input_manifest_fingerprint": loaded.manifest.fingerprint,
        "policy_decision_fingerprint": decision.fingerprint,
        "record_count": 512,
        "training_use": "allowed",
        "other_uses": "unresolved",
    }
    assert (bundle / "source-manifest.json").read_bytes() == original_bytes
    _write_exclusive(review.with_name("reviewed-source-manifest.json"), raw)
    _write_exclusive(
        review.with_name("source-decision-receipt.json"),
        (json.dumps(receipt, sort_keys=True, indent=2) + "\n").encode(),
    )
    print(json.dumps(receipt, sort_keys=True))


if __name__ == "__main__":
    main()
