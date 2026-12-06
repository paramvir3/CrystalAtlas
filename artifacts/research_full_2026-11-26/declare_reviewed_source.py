"""Materialize the reviewed full-corpus MP20 source manifest once (owner approval, 2026-11-26).

The same steps as ``artifacts/research_pilot_2026-10-12/declare_reviewed_source.py`` for
the pilot: audit the unresolved bundle against its external pin; declare the same
snapshot again with model-training use ALLOWED, reviewed on 2026-11-26; require the use
policy to authorize training and every other use to stay UNRESOLVED; load every record
through the archive validator under the reviewed manifest; then write the reviewed
manifest and a decision receipt, each exactly once.  The bundle is not modified.

Run on the host that holds the bundle, after ``prepare_mp20_full_bundle.py assemble``.
"""

from __future__ import annotations

import argparse
import json
import sys
from hashlib import sha256
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

from prepare_mp20_full_bundle import audit, read_pinned_manifest  # noqa: E402
from prepare_mp20_pilot import _plain_path, _write_exclusive  # noqa: E402

from crystalatlas.dataset_orchestration import load_local_cif_candidates  # noqa: E402
from crystalatlas.dataset_provenance import (  # noqa: E402
    DatasetSourceManifest,
    DatasetSourceReceipt,
    DatasetUseRequest,
    Permission,
    evaluate_dataset_use,
    full_cdvae_mp20_source,
)
from crystalatlas.errors import DomainError  # noqa: E402

REVIEWED_ON = "2026-11-26"
REVIEW = Path(__file__).with_name("RESEARCH_USE_REVIEW.md")
OUTPUT_NAMES = ("reviewed-source-manifest.json", "source-decision-receipt.json")


def declare(
    bundle: Path, trust_pin: Path, expected_pin_sha256: str, output_dir: Path
) -> dict[str, Any]:
    bundle = _plain_path(bundle, must_exist=True)
    output_dir = _plain_path(output_dir, must_exist=True)
    if not output_dir.is_dir() or output_dir == bundle or bundle in output_dir.parents:
        raise DomainError("reviewed outputs need an existing directory outside the bundle")
    outputs = tuple(output_dir / name for name in OUTPUT_NAMES)
    if any(path.exists() for path in outputs):
        raise DomainError("reviewed manifest and decision receipt must both be new")
    prior = audit(bundle, trust_pin, expected_pin_sha256)
    _, original_bytes = read_pinned_manifest(bundle, trust_pin, expected_pin_sha256)
    old = DatasetSourceManifest.from_json(original_bytes.decode("utf-8")).receipts[0]
    source = full_cdvae_mp20_source(reviewed_on=REVIEWED_ON, training_use=Permission.ALLOWED)
    reviewed = DatasetSourceManifest((DatasetSourceReceipt(source, old.snapshot),))
    decision = evaluate_dataset_use(reviewed, DatasetUseRequest(train_model=True))
    decision.require_authorized()
    for field in ("raw_redistribution", "derived_redistribution", "commercial_use"):
        if getattr(source.license, field) is not Permission.UNRESOLVED:
            raise DomainError(f"the reviewed declaration must leave {field} unresolved")
    loaded = load_local_cif_candidates(
        reviewed,
        expected_source_manifest_fingerprint=reviewed.fingerprint,
        artifact_roots={(source.source_id, old.snapshot.snapshot_id): bundle},
    )
    if len(loaded.candidates) != old.snapshot.record_count:
        raise DomainError("the reviewed manifest does not load every record")
    raw = reviewed.to_json().encode()
    receipt = {
        "schema": "crystalatlas.bounded-research-source-decision.v1",
        "reviewed_on": REVIEWED_ON,
        "reviewer": (
            "owner decision of 2026-11-26 (artifacts/research_2026-10-30/R1_LOG.md), "
            "recorded by a Claude engineering agent; not provider-signed or legal opinion"
        ),
        "review_sha256": sha256(REVIEW.read_bytes()).hexdigest(),
        "original_source_manifest_fingerprint": prior["source_manifest_fingerprint"],
        "source_manifest_fingerprint": reviewed.fingerprint,
        "source_manifest_sha256": sha256(raw).hexdigest(),
        "input_manifest_fingerprint": loaded.manifest.fingerprint,
        "policy_decision_fingerprint": decision.fingerprint,
        "record_count": len(loaded.candidates),
        "training_use": "allowed",
        "other_uses": "unresolved",
    }
    if (bundle / "source-manifest.json").read_bytes() != original_bytes:
        raise DomainError("the bundle manifest changed during the declaration")
    _write_exclusive(outputs[0], raw)
    _write_exclusive(
        outputs[1], (json.dumps(receipt, sort_keys=True, indent=2) + "\n").encode()
    )
    return receipt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--trust-pin", type=Path, required=True)
    parser.add_argument("--expected-pin-sha256", required=True)
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    receipt = declare(args.bundle, args.trust_pin, args.expected_pin_sha256, args.output_dir)
    print(json.dumps(receipt, sort_keys=True))


if __name__ == "__main__":
    main()
