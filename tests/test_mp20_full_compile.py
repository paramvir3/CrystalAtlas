"""Full-corpus compile runner: its manifest gate, split views and v7 builder identity."""

from __future__ import annotations

import importlib
import importlib.util
import json
import subprocess
import sys
from hashlib import sha256
from pathlib import Path
from types import ModuleType

import pytest
from test_mp20_full_bundle import _assemble, _manifest

from crystalatlas.dataset_splits import SourceSplitMode, SplitMode
from crystalatlas.errors import DomainError

ROOT = Path(__file__).resolve().parents[1]
PHASE_B = ROOT / "artifacts/peer_review_2026-11-20/phase_b/results"
DECLARATION = ROOT / "artifacts/research_full_2026-11-26/declare_reviewed_source.py"


@pytest.fixture
def runner(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    return importlib.import_module("compile_mp20_full_v7")


@pytest.fixture
def builder(runner: ModuleType) -> ModuleType:
    return importlib.import_module("prepare_mp20_full_bundle")


def test_the_runner_writes_the_four_grouped_views_and_the_upstream_view(
    runner: ModuleType,
) -> None:
    assert runner.FULL_SPLIT_MODES == (*SplitMode, SourceSplitMode.UPSTREAM)
    assert len(runner.FULL_SPLIT_MODES) == 5


def test_cli_exposes_the_external_pins_and_the_v7_options(runner: ModuleType) -> None:
    completed = subprocess.run(
        [sys.executable, runner.__file__, "--help"],
        capture_output=True,
        text=True,
        check=True,
    )
    for option in (
        "--expected-source-sha256",
        "--expected-source-fingerprint",
        "--expected-certification-sha256",
        "--expected-certification-fingerprint",
        "--cover-label-policy",
        "--records-per-shard",
        "--split-seed",
    ):
        assert option in completed.stdout


@pytest.mark.parametrize(
    ("options", "message"),
    (({"split_seed": -1}, "split seed"), ({"records_per_shard": 0}, "records per shard")),
)
def test_invalid_options_fail_before_any_path_is_touched(
    runner: ModuleType, tmp_path: Path, options: dict[str, int], message: str
) -> None:
    paths = {
        name: tmp_path / name
        for name in ("bundle", "source_manifest", "certification", "destination", "receipt")
    }
    with pytest.raises(DomainError, match=message):
        runner.compile_full_v7(
            **paths,
            expected_source_sha256="0" * 64,
            expected_source_fingerprint="0" * 64,
            expected_certification_sha256="0" * 64,
            expected_certification_fingerprint="0" * 64,
            **options,
        )
    assert not any(path.exists() for path in paths.values())


def test_the_manifest_gate_requires_the_reviewed_full_snapshot(
    runner: ModuleType,
    builder: ModuleType,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bundle, pin, _, pin_sha = _assemble(tmp_path, monkeypatch, builder)
    spec = importlib.util.spec_from_file_location("full_corpus_declaration", DECLARATION)
    assert spec is not None and spec.loader is not None
    declaration = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(declaration)
    output = tmp_path / "reviewed"
    output.mkdir()
    receipt = declaration.declare(bundle, pin, pin_sha, output)
    reviewed = output / "reviewed-source-manifest.json"
    manifest = runner.full_reviewed_manifest(
        reviewed, receipt["source_manifest_sha256"], receipt["source_manifest_fingerprint"]
    )
    assert manifest.fingerprint == receipt["source_manifest_fingerprint"]
    with pytest.raises(DomainError, match="external fingerprint"):
        runner.full_reviewed_manifest(reviewed, receipt["source_manifest_sha256"], "0" * 64)
    # The unresolved inspection manifest describes the same snapshot but denies training.
    unresolved = bundle / "source-manifest.json"
    with pytest.raises(DomainError, match="dataset use denied"):
        runner.full_reviewed_manifest(
            unresolved,
            sha256(unresolved.read_bytes()).hexdigest(),
            _manifest(bundle).fingerprint,
        )
    # Under the real pins the 8-row synthetic snapshot is not the full corpus.
    monkeypatch.undo()
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    with pytest.raises(DomainError, match="does not describe the full-corpus snapshot"):
        runner.full_reviewed_manifest(
            reviewed, receipt["source_manifest_sha256"], receipt["source_manifest_fingerprint"]
        )


def test_the_pilot_manifest_is_not_a_full_corpus_manifest(runner: ModuleType) -> None:
    pilot = ROOT / "artifacts/research_pilot_2026-10-12/reviewed-source-manifest.json"
    decision = json.loads(pilot.with_name("source-decision-receipt.json").read_text())
    assert sha256(pilot.read_bytes()).hexdigest() == decision["source_manifest_sha256"]
    with pytest.raises(DomainError, match="full MP20 scope policy"):
        runner.full_reviewed_manifest(
            pilot, decision["source_manifest_sha256"], decision["source_manifest_fingerprint"]
        )


@pytest.mark.parametrize(
    ("policy", "receipt_name"),
    (
        ("origin-rule-v1", "default-recompile-compilation.json"),
        ("class-canonical-v1", "classcanon-compilation.json"),
    ),
)
def test_the_runner_builds_the_deployed_v7_target_builder(
    runner: ModuleType, policy: str, receipt_name: str
) -> None:
    """Same builder fingerprint as the 2026-11-26 v7 compiles of the pilot (slow: catalogue)."""
    recorded = json.loads((PHASE_B / receipt_name).read_text())
    assert recorded["build_receipt"]["input_count"] == 512
    builder = runner.v7_target_builder(runner.build_full_catalogue(), cover_label_policy=policy)
    assert builder.builder_fingerprint == recorded["target_builder_fingerprint"]
    assert builder.standardizer.policy.symprec == runner.V7_TAU == 1.0e-4
