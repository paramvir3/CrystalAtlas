"""Full-corpus bundle, reviewed declaration, archive replay and upstream view, end to end.

The containers are synthetic transport fixtures (no third-party content and no data
rights asserted).  The byte pins are replaced inside the test process only, as
``tests/test_mp20_pilot.py`` does; the real pins are checked unpatched.
"""

from __future__ import annotations

import csv
import importlib
import importlib.util
import io
import json
import shutil
from dataclasses import replace
from fractions import Fraction
from hashlib import sha1, sha256
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
from test_dataset_builder import _canonical_record, _compiler, _FixtureTargetBuilder

import crystalatlas.dataset_provenance as provenance
from crystalatlas.benchmark_data import read_benchmark_cif_csv
from crystalatlas.dataset_identity import DeduplicationLevel
from crystalatlas.dataset_orchestration import (
    compile_local_cif_dataset,
    load_local_cif_candidates,
)
from crystalatlas.dataset_provenance import (
    ArtifactChecksum,
    ArtifactRole,
    DatasetSourceManifest,
    DatasetSourceReceipt,
    DatasetUseRequest,
    Permission,
    RecordScopePolicy,
    canonical_record_index_bytes,
    canonical_record_payload_index_bytes,
    canonical_record_scope_index_bytes,
    declared_source_partition,
    evaluate_dataset_use,
    full_cdvae_mp20_scope,
    full_cdvae_mp20_selection_spec_bytes,
    full_cdvae_mp20_source,
    historical_cdvae_mp20_scope,
    historical_cdvae_mp20_source,
    ordered_record_ids_sha256,
    ordered_record_payloads_sha256,
    ordered_record_scopes_sha256,
    source_split_partitions,
)
from crystalatlas.dataset_splits import SourceSplitMode, SplitFractions, SplitMode
from crystalatlas.dataset_storage import DatasetStore
from crystalatlas.errors import DomainError
from crystalatlas.ingestion import RawPeriodicStructure, parse_cif_structure
from crystalatlas.training_data import split_partition_record_ids

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "artifacts/mp20_pilot_2026-09-14"
DECLARATION = ROOT / "artifacts/research_full_2026-11-26/declare_reviewed_source.py"
# The canonical every-row selection of the real corpus. A change of this digest
# changes the identity of snapshot cdvae-f857f598-full-v1.
FULL_SELECTION_SHA256 = "ea1663b733c61ac01942b7ab6c7c088cddfc9f5d38a06cb00ac3f8cfcab147e8"


def _cif(token: str) -> str:
    """A strict P1 C/N/O fixture; ``token`` sets one coordinate (no third-party content)."""
    return (
        f"data_crystalatlas_full_fixture_{token.replace('.', '_')}\n"
        "_cell_length_a 4\n_cell_length_b 5\n_cell_length_c 6\n"
        "_cell_angle_alpha 90\n_cell_angle_beta 90\n_cell_angle_gamma 90\n"
        "_space_group_name_Hall 'P 1'\n"
        "loop_\n_atom_site_label\n_atom_site_type_symbol\n_atom_site_fract_x\n"
        "_atom_site_fract_y\n_atom_site_fract_z\n_atom_site_occupancy\n"
        "C1 C 0 0 0 1\n"
        f"N1 N {token} 0.2222222222222222 0.2727272727272727 1\n"
        "O1 O 0.4 0.375 0.3076923076923077 1\n"
    )


@pytest.fixture
def builder(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    return importlib.import_module("prepare_mp20_full_bundle")


@pytest.fixture
def declaration(builder: ModuleType) -> ModuleType:
    spec = importlib.util.spec_from_file_location("full_corpus_declaration", DECLARATION)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _tree(path: Path) -> dict[str, bytes]:
    return {
        item.relative_to(path).as_posix(): item.read_bytes()
        for item in sorted(path.rglob("*"))
        if item.is_file()
    }


def _source(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    builder: ModuleType,
    rows: dict[str, list[tuple[str, str]]],
) -> tuple[Path, str]:
    """Write CDVAE-layout containers and a byte receipt; pin them for this test only."""
    source = tmp_path / "source"
    source.mkdir()
    (source / "README.md").write_bytes(b"Synthetic fixture, no third-party content.\n")
    for split, items in rows.items():
        buffer = io.StringIO(newline="")
        writer = csv.writer(buffer)
        writer.writerow(["", "material_id", "formation_energy_per_atom", "cif", "elements"])
        for index, (material_id, cif) in enumerate(items):
            writer.writerow([str(index + 10), material_id, "=do_not_evaluate()", cif, "['C']"])
        (source / f"{split}.csv").write_bytes(buffer.getvalue().encode())
    frozen = {}
    artifacts = []
    for name in ("README.md", "train.csv", "val.csv", "test.csv"):
        raw = (source / name).read_bytes()
        blob = sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest()
        digest = sha256(raw).hexdigest()
        frozen[name] = (len(raw), blob, digest)
        artifacts.append(
            {
                "path": name,
                "uri": f"{builder.pilot.BASE_URI}/{name}",
                "byte_count": len(raw),
                "git_blob_sha1": blob,
                "sha256": digest,
            }
        )
    monkeypatch.setattr(builder.pilot, "FROZEN_FILES", frozen)
    monkeypatch.setattr(
        builder.pilot, "SPLIT_COUNTS", {split: len(items) for split, items in rows.items()}
    )
    monkeypatch.setattr(
        provenance,
        "_CDVAE_MP20_FULL_CONTAINERS",
        {split: (frozen[f"{split}.csv"][2], len(items)) for split, items in rows.items()},
    )
    receipt = {
        "schema": "crystalatlas.mp20-byte-acquisition.v1",
        "revision": builder.pilot.REVISION,
        "retrieved_utc": "2026-09-13T17:03:32Z",
        "artifacts": artifacts,
        "training_authorized_by_this_receipt": False,
        "notice": "Synthetic test transport; no source licence grant.",
    }
    raw = json.dumps(receipt, sort_keys=True, separators=(",", ":")).encode()
    (source / "acquisition.json").write_bytes(raw)
    return source, sha256(raw).hexdigest()


_SHARED = _cif("0.555")
_ROWS = {
    "train": [("syn-t0", _cif("0.101")), ("syn-t1", _cif("0.102")), ("syn-t2", _SHARED)],
    "val": [("syn-v0", _cif("0.201")), ("syn-v1", _cif("0.202"))],
    "test": [("syn-s0", _SHARED), ("syn-s1", _cif("0.301")), ("syn-s2", _cif("0.302"))],
}


def _assemble(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    builder: ModuleType,
    rows: dict[str, list[tuple[str, str]]] = _ROWS,
    name: str = "bundle",
) -> tuple[Path, Path, dict[str, Any], str]:
    if not (tmp_path / "source").exists():
        _source(tmp_path, monkeypatch, builder, rows)
    source = tmp_path / "source"
    acquisition = sha256((source / "acquisition.json").read_bytes()).hexdigest()
    bundle, pin = tmp_path / name, tmp_path / f"{name}-pin.json"
    result = builder.assemble(
        source, EVIDENCE, bundle, pin, expected_acquisition_sha256=acquisition
    )
    return bundle, pin, result, sha256(pin.read_bytes()).hexdigest()


def _manifest(bundle: Path) -> DatasetSourceManifest:
    return DatasetSourceManifest.from_json((bundle / "source-manifest.json").read_text())


def test_real_pins_agree_with_the_acquisition_pins(builder: ModuleType) -> None:
    builder.require_acquisition_pins()
    identity = builder.full_snapshot_identity()
    assert identity == {
        "source_id": "cdvae-mp20-historical-full",
        "snapshot_id": "cdvae-f857f598-full-v1",
        "record_count": sum(builder.pilot.SPLIT_COUNTS.values()),
        "selection_spec_sha256": FULL_SELECTION_SHA256,
    }
    assert identity["record_count"] == 27136 + 9047 + 9046 == 45229
    spec = json.loads(full_cdvae_mp20_selection_spec_bytes())
    assert [item["container_sha256"] for item in spec["partitions"]] == [
        builder.pilot.FROZEN_FILES[f"{name}.csv"][2] for name in ("train", "val", "test")
    ]
    assert spec["selection_rule"] == "every-row"
    assert spec["refill_after_preprocessing_rejection"] is False


def test_bundle_round_trip_is_deterministic_and_exact(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, builder: ModuleType
) -> None:
    source, _ = _source(tmp_path, monkeypatch, builder, _ROWS)
    before = _tree(source)
    first, first_pin, result, pin_sha = _assemble(tmp_path, monkeypatch, builder)
    second, _, replay, _ = _assemble(tmp_path, monkeypatch, builder, name="replay")
    assert result == replay
    assert _tree(first) == _tree(second)
    assert _tree(source) == before
    # Every published row, train then val then test, file order within each.
    published = [
        row
        for split in ("train", "val", "test")
        for row in read_benchmark_cif_csv(
            source / f"{split}.csv",
            split=split,
            expected_sha256=builder.pilot.FROZEN_FILES[f"{split}.csv"][2],
            expected_count=len(_ROWS[split]),
        )
    ]
    ids = [row.material_id for row in published]
    assert ids == [name for split in ("train", "val", "test") for name, _ in _ROWS[split]]
    assert json.loads((first / "record-index.json").read_bytes())["record_ids"] == ids
    assert json.loads((first / "record-payload-index.json").read_bytes())["records"] == [
        [row.material_id, row.cif_sha256] for row in published
    ]
    scopes = json.loads((first / "record-scope-index.json").read_bytes())["records"]
    for entry, row in zip(scopes, published, strict=True):
        assert entry["record_id"] == row.material_id
        assert entry["scope"]["policy"] == "cdvae-mp20-full-f857f598-v1"
        assert entry["scope"]["claims"]["source_partition"] == row.split
        assert (
            entry["scope"]["claims"]["source_container_sha256"]
            == builder.pilot.FROZEN_FILES[f"{row.split}.csv"][2]
        )
        assert entry["scope"]["source_metadata_sha256"] == row.metadata_sha256
        assert entry["scope"]["evidence_uri"].endswith(f"/data/mp_20/{row.split}.csv")
    # One content-addressed CIF per distinct payload; both rows still bound to it.
    assert len(list((first / "cifs").iterdir())) == 7
    assert (first / f"cifs/{sha256(_SHARED.encode()).hexdigest()}.cif").read_text() == _SHARED
    for name in ("train.csv", "val.csv", "test.csv", "acquisition.json"):
        assert (first / name).read_bytes() == (source / name).read_bytes()
    assert (first / "upstream-README.md").read_bytes() == (source / "README.md").read_bytes()
    assert (first / "selection.json").read_bytes() == full_cdvae_mp20_selection_spec_bytes()
    # The manifest is the completion marker; the external pin binds it.
    manifest_bytes = (first / "source-manifest.json").read_bytes()
    manifest = _manifest(first)
    receipt = manifest.receipts[0]
    assert result["manifest_sha256"] == sha256(manifest_bytes).hexdigest()
    assert result["source_manifest_fingerprint"] == manifest.fingerprint
    assert result["record_count"] == 8 and result["permission"] == "unresolved"
    assert result["training_authorized"] is False
    assert receipt.snapshot.snapshot_id == "cdvae-f857f598-full-v1"
    assert receipt.snapshot.record_count == 8
    assert receipt.source == full_cdvae_mp20_source(reviewed_on="2026-09-14")
    assert receipt.source.license.training_use is Permission.UNRESOLVED
    assert not evaluate_dataset_use(manifest, DatasetUseRequest(train_model=True)).authorized
    roles = [artifact.role for artifact in receipt.snapshot.artifacts]
    assert roles.count(ArtifactRole.DATA) == 7 and roles.count(ArtifactRole.TERMS) == 1
    assert set(_tree(first)) == {a.relative_path for a in receipt.snapshot.artifacts} | {
        "source-manifest.json"
    }
    # The bundle audits against its external pin and loads with every partition.
    audit = builder.audit(first, first_pin, pin_sha)
    assert audit["record_count"] == 8
    assert audit["input_manifest_fingerprint"] == result["input_manifest_fingerprint"]
    loaded = load_local_cif_candidates(
        manifest,
        expected_source_manifest_fingerprint=manifest.fingerprint,
        artifact_roots={(receipt.source.source_id, receipt.snapshot.snapshot_id): first},
    )
    assert [declared_source_partition(item.scope_evidence) for item in loaded.candidates] == [
        "train", "train", "train", "validation", "validation", "test", "test", "test",
    ]
    with pytest.raises(DomainError, match="changed during its verified read"):
        builder.audit(first, first_pin, "0" * 64)


def test_existing_outputs_overlaps_and_duplicate_ids_fail_before_any_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, builder: ModuleType
) -> None:
    source, acquisition = _source(tmp_path, monkeypatch, builder, _ROWS)
    existing = tmp_path / "existing"
    existing.mkdir()
    with pytest.raises(DomainError, match="must both be new"):
        builder.assemble(
            source, EVIDENCE, existing, tmp_path / "pin.json",
            expected_acquisition_sha256=acquisition,
        )
    with pytest.raises(DomainError, match="trust pin"):
        builder.assemble(
            source, EVIDENCE, tmp_path / "new", tmp_path / "new" / "pin.json",
            expected_acquisition_sha256=acquisition,
        )
    with pytest.raises(DomainError, match="overlap"):
        builder.assemble(
            source, EVIDENCE, source / "bundle", tmp_path / "pin.json",
            expected_acquisition_sha256=acquisition,
        )
    assert not (tmp_path / "new").exists() and not (source / "bundle").exists()


def test_a_material_id_published_in_two_partitions_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, builder: ModuleType
) -> None:
    rows = {**_ROWS, "val": [("syn-t0", _cif("0.201")), ("syn-v1", _cif("0.202"))]}
    _source(tmp_path, monkeypatch, builder, rows)
    with pytest.raises(DomainError, match="overlap across published splits"):
        _assemble(tmp_path, monkeypatch, builder, rows)
    assert not (tmp_path / "bundle").exists()


def test_scope_claims_are_exact_per_partition() -> None:
    digest = sha256(b"row metadata").hexdigest()
    source = full_cdvae_mp20_source(reviewed_on="2026-09-14")
    scope = full_cdvae_mp20_scope(source_metadata_sha256=digest, source_partition="val")
    scope.require_for(source)
    assert declared_source_partition(scope) == "validation"
    assert source_split_partitions((scope, scope)) == ("validation",)
    claims = dict(scope.claims)
    for changed, message in (
        ({**claims, "source_container_sha256": "0" * 64}, "outside the declared legal scope"),
        ({**claims, "selected_bindings_sha256": "0" * 64}, "exactly the reviewed claim set"),
        ({**claims, "source_partition": "validation"}, "published partition"),
    ):
        with pytest.raises(DomainError, match=message):
            replace(scope, claims=tuple(changed.items())).require_for(source)
    with pytest.raises(DomainError, match="published partition"):
        full_cdvae_mp20_scope(source_metadata_sha256=digest, source_partition="validation")
    # The pilot's train-only claim is a scope requirement, not a declared partition.
    pilot_scope = historical_cdvae_mp20_scope(source_metadata_sha256=digest)
    pilot_scope.require_for(historical_cdvae_mp20_source(reviewed_on="2026-09-14"))
    assert declared_source_partition(pilot_scope) is None
    assert source_split_partitions((pilot_scope,)) == ()
    full = full_cdvae_mp20_source(reviewed_on="2026-09-14", training_use=Permission.ALLOWED)
    pilot = historical_cdvae_mp20_source(
        reviewed_on="2026-09-14", training_use=Permission.ALLOWED
    )
    assert full.license == pilot.license and full.citations == pilot.citations
    assert full.record_scope_policy is RecordScopePolicy.CDVAE_MP20_FULL
    assert full.source_id != pilot.source_id


def test_declaration_records_the_owner_approval_once(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    builder: ModuleType,
    declaration: ModuleType,
) -> None:
    bundle, pin, result, pin_sha = _assemble(tmp_path, monkeypatch, builder)
    original = (bundle / "source-manifest.json").read_bytes()
    output = tmp_path / "reviewed"
    output.mkdir()
    receipt = declaration.declare(bundle, pin, pin_sha, output)
    assert (bundle / "source-manifest.json").read_bytes() == original
    raw = (output / "reviewed-source-manifest.json").read_bytes()
    reviewed = DatasetSourceManifest.from_json(raw.decode())
    assert receipt == json.loads((output / "source-decision-receipt.json").read_text())
    assert receipt["schema"] == "crystalatlas.bounded-research-source-decision.v1"
    assert receipt["reviewed_on"] == "2026-11-26"
    assert receipt["training_use"] == "allowed" and receipt["other_uses"] == "unresolved"
    assert receipt["record_count"] == 8
    unresolved = result["source_manifest_fingerprint"]
    assert receipt["original_source_manifest_fingerprint"] == unresolved
    assert receipt["source_manifest_fingerprint"] == reviewed.fingerprint
    assert receipt["source_manifest_sha256"] == sha256(raw).hexdigest()
    assert receipt["review_sha256"] == sha256(
        DECLARATION.with_name("RESEARCH_USE_REVIEW.md").read_bytes()
    ).hexdigest()
    source = reviewed.receipts[0].source
    assert source == full_cdvae_mp20_source(
        reviewed_on="2026-11-26", training_use=Permission.ALLOWED
    )
    for field in ("raw_redistribution", "derived_redistribution", "commercial_use"):
        assert getattr(source.license, field) is Permission.UNRESOLVED
    assert reviewed.receipts[0].snapshot == _manifest(bundle).receipts[0].snapshot
    decision = evaluate_dataset_use(reviewed, DatasetUseRequest(train_model=True))
    assert decision.authorized
    assert decision.fingerprint == receipt["policy_decision_fingerprint"]
    with pytest.raises(DomainError, match="must both be new"):
        declaration.declare(bundle, pin, pin_sha, output)


def _variant(
    tmp_path: Path,
    bundle: Path,
    name: str,
    rows: list[tuple[str, str, provenance.SourceRecordScopeEvidence]],
    *,
    declaration: provenance.DatasetSourceDeclaration | None = None,
    selection: bytes | None = None,
    drop: str | None = None,
) -> tuple[DatasetSourceManifest, dict[tuple[str, str], Path]]:
    """A self-consistent snapshot over a copy of ``bundle`` that the replay must refuse."""
    root = tmp_path / name
    shutil.copytree(bundle, root)
    old = _manifest(bundle).receipts[0]
    ids = tuple(record_id for record_id, _, _ in rows)
    payloads = tuple((record_id, digest) for record_id, digest, _ in rows)
    scopes = tuple((record_id, scope) for record_id, _, scope in rows)
    files = {
        "record-index.json": (ArtifactRole.RECORD_INDEX, canonical_record_index_bytes(ids)),
        "record-payload-index.json": (
            ArtifactRole.PAYLOAD_INDEX,
            canonical_record_payload_index_bytes(payloads),
        ),
        "record-scope-index.json": (
            ArtifactRole.SCOPE_INDEX,
            canonical_record_scope_index_bytes(scopes),
        ),
        "selection.json": (
            ArtifactRole.SELECTION_SPEC,
            selection or (bundle / "selection.json").read_bytes(),
        ),
    }
    for path, (_, raw) in files.items():
        (root / path).write_bytes(raw)
    kept = tuple(
        artifact
        for artifact in old.snapshot.artifacts
        if artifact.relative_path not in files and artifact.relative_path != drop
    )
    snapshot = replace(
        old.snapshot,
        selection_spec_sha256=sha256(files["selection.json"][1]).hexdigest(),
        ordered_record_ids_sha256=ordered_record_ids_sha256(ids),
        ordered_record_payloads_sha256=ordered_record_payloads_sha256(payloads),
        ordered_record_scopes_sha256=ordered_record_scopes_sha256(scopes),
        record_count=len(rows),
        artifacts=kept
        + tuple(
            ArtifactChecksum(role, path, sha256(raw).hexdigest(), len(raw))
            for path, (role, raw) in files.items()
        ),
    )
    source = declaration or old.source
    manifest = DatasetSourceManifest((DatasetSourceReceipt(source, snapshot),))
    return manifest, {(source.source_id, snapshot.snapshot_id): root}


def test_the_archive_replay_refuses_any_other_selection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, builder: ModuleType
) -> None:
    bundle, _, _, _ = _assemble(tmp_path, monkeypatch, builder)
    old = _manifest(bundle).receipts[0]
    loaded = load_local_cif_candidates(
        _manifest(bundle),
        expected_source_manifest_fingerprint=_manifest(bundle).fingerprint,
        artifact_roots={(old.source.source_id, old.snapshot.snapshot_id): bundle},
    )
    rows = [
        (item.reference.source_record_id, item.payload_sha256, item.scope_evidence)
        for item in loaded.candidates
    ]
    swapped = [rows[3], *rows[:3], *rows[4:]]
    mislabelled = list(rows)
    record_id, digest, scope = rows[3]
    mislabelled[3] = (
        record_id,
        digest,
        full_cdvae_mp20_scope(
            source_metadata_sha256=scope.source_metadata_sha256, source_partition="train"
        ),
    )
    cases = (
        ("reordered", swapped, {}, "ordered record disagrees"),
        ("partial", rows[:-1], {}, "every published row exactly once"),
        ("mislabelled", mislabelled, {}, "ordered record disagrees"),
        (
            "rescoped",
            rows,
            {"declaration": replace(old.source, data_scope="A different reviewed scope")},
            "reviewed declaration",
        ),
        ("reselected", rows, {"selection": b'{"selection_rule":"first-rows"}'}, "every-row"),
        ("container", rows, {"drop": "val.csv"}, "exactly one artifact of the cited role"),
    )
    for name, variant_rows, options, message in cases:
        manifest, roots = _variant(tmp_path, bundle, name, variant_rows, **options)
        with pytest.raises(DomainError, match=message):
            load_local_cif_candidates(
                manifest,
                expected_source_manifest_fingerprint=manifest.fingerprint,
                artifact_roots=roots,
            )


def test_the_upstream_view_survives_compile_store_and_training_reader(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    builder: ModuleType,
    declaration: ModuleType,
) -> None:
    """Cross-partition STRUCTURE merges, a rejection and the exact accounting."""
    rows = {
        # syn-t1 and syn-t3 share bytes (within train); syn-t2 equals test syn-s0;
        # val syn-v1 equals test syn-s1; syn-s3 is not a CIF and is rejected.
        "train": [
            ("syn-t0", _cif("0.101")),
            ("syn-t1", _cif("0.102")),
            ("syn-t2", _cif("0.555")),
            ("syn-t3", _cif("0.102")),
        ],
        "val": [("syn-v0", _cif("0.201")), ("syn-v1", _cif("0.666"))],
        "test": [
            ("syn-s0", _cif("0.555")),
            ("syn-s1", _cif("0.666")),
            ("syn-s2", _cif("0.302")),
            ("syn-s3", "this is not a CIF data block\n"),
        ],
    }
    _source(tmp_path, monkeypatch, builder, rows)
    bundle, pin, _, pin_sha = _assemble(tmp_path, monkeypatch, builder, rows)
    output = tmp_path / "reviewed"
    output.mkdir()
    receipt = declaration.declare(bundle, pin, pin_sha, output)
    reviewed = DatasetSourceManifest.from_json(
        (output / "reviewed-source-manifest.json").read_text()
    )
    templates = {}
    for index, token in enumerate(("0.101", "0.102", "0.555", "0.201", "0.666", "0.302")):
        raw = parse_cif_structure(_cif(token))
        templates[raw.fingerprint] = _canonical_record(
            shift=Fraction(index + 1, 97), source_id=f"template-{index}"
        )
    def bind(raw: RawPeriodicStructure) -> Any:
        # The fixture target keeps its exact canonical structure; only the source
        # binding changes, as in tests/test_dataset_orchestration.py.
        template = templates[raw.fingerprint]
        receipt = replace(template.canonicalized.receipt, source_fingerprint=raw.fingerprint)
        return replace(
            template,
            raw_structure=raw,
            canonicalized=replace(template.canonicalized, receipt=receipt),
        )

    compiler = _compiler(
        reviewed,
        _FixtureTargetBuilder(bind),
        deduplication_level=DeduplicationLevel.STRUCTURE,
    )
    roots = {(reviewed.receipts[0].source.source_id, "cdvae-f857f598-full-v1"): bundle}
    built = compile_local_cif_dataset(
        compiler,
        expected_source_manifest_fingerprint=receipt["source_manifest_fingerprint"],
        expected_crystallography_receipt_fingerprint=(
            compiler.crystallography_certification.receipt_fingerprint
        ),
        artifact_roots=roots,
        destination=tmp_path / "store",
        split_modes=(SplitMode.COMPOSITION, SourceSplitMode.UPSTREAM),
        split_fractions=SplitFractions.from_values("1", "0", "0"),
        records_per_shard=2,
    )
    assert (built.input_count, built.accepted_pre_dedup_count, built.output_count) == (10, 9, 6)
    assert dict(built.split_manifest_fingerprints).keys() == {"composition", "upstream-v1"}
    loaded = load_local_cif_candidates(
        reviewed,
        expected_source_manifest_fingerprint=reviewed.fingerprint,
        artifact_roots=roots,
    )
    row_partitions = {
        item.reference.source_record_id: declared_source_partition(item.scope_evidence)
        for item in loaded.candidates
    }
    runner = importlib.import_module("compile_mp20_full_v7")
    with DatasetStore.open(
        tmp_path / "store",
        expected_build_manifest_fingerprint=built.build_manifest_fingerprint,
        expected_source_manifest_fingerprint=built.source_manifest_fingerprint,
        expected_storage_fingerprint=built.storage_manifest_fingerprint,
    ) as store:
        aliases = {
            record.record_id: sorted(alias.source_record_id for alias in record.aliases)
            for record in store.build_manifest.records
        }
        views = {
            partition: sorted(
                aliases[record_id]
                for record_id in split_partition_record_ids(
                    store, SourceSplitMode.UPSTREAM, partition
                )
            )
            for partition in ("train", "validation", "test")
        }
        assert views == {
            "train": [["syn-t0"], ["syn-t1", "syn-t3"]],
            "validation": [["syn-v0"]],
            "test": [["syn-s0", "syn-t2"], ["syn-s1", "syn-v1"], ["syn-s2"]],
        }
        assert len(split_partition_record_ids(store, SplitMode.COMPOSITION, "train")) == 6
        report = runner.upstream_report(
            store.build_manifest,
            store.split_manifest_for(SourceSplitMode.UPSTREAM),
            row_partitions,
        )
    partitions = report["partitions"]
    assert partitions["train"] == {
        "partition": "train",
        "published_name": "train",
        "source_rows": 4,
        "rejected_rows": 0,
        "records": 2,
        "rows_in_records": 3,
        "merged_rows": 1,
        "moved_rows": {"test": 1},
        "rows_lost_to_merges": 2,
        "rejected_by_stage": {},
    }
    assert partitions["validation"]["moved_rows"] == {"test": 1}
    assert partitions["validation"]["records"] == 1
    # "Evaluated on 3 of 4": one test row rejected, none merged into another.
    assert {key: partitions["test"][key] for key in ("source_rows", "records")} == {
        "source_rows": 4,
        "records": 3,
    }
    assert partitions["test"]["rejected_by_stage"] == {"strict-parse": 1}
    assert partitions["test"]["rows_lost_to_merges"] == 0
    assert report["overlap_with_train"] == {
        "validation": {"records": 1, "composition_in_train": 1, "polymorph_in_train": 0},
        "test": {"records": 3, "composition_in_train": 3, "polymorph_in_train": 0},
    }
