"""The paired production-loss script's opt-in breakdown and record restriction.

R1_LOG 2026-11-29, Phase C sections B and C.  Run through the script's CPU self-test (two
random tiny fields: the numbers mean nothing, the bookkeeping must be exact):

* without the options the output has neither new key, and the options leave every existing
  statistic unchanged bit for bit (the breakdown's extra objective call cannot move them);
* the bins add up: the counts to the draws, each quantity's shares to its overall mean, the
  blocks to the total, and the excess and the sampled noise to the existing excess and
  irreducible loss;
* ``--records 1`` is recorded and changes the law.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("torch")

REPOSITORY = Path(__file__).resolve().parents[1]
SCRIPT = REPOSITORY / "artifacts/peer_review_2026-11-20/phase_c/paired_cfm_loss.py"
EXISTING = (
    "irreducible_loss_of_v_star",
    "per_field",
    "paired_loss_difference",
    "consistency_max_relative",
)


def _run(directory: Path, name: str, *options: str) -> dict:  # type: ignore[type-arg]
    output = directory / f"{name}.json"
    environment = {**os.environ, "PYTHONPATH": "src:tests:artifacts/f10_flow_oracle_2026-10-19"}
    subprocess.run(
        [sys.executable, str(SCRIPT), "E1", "--self-test", "--output", str(output), *options],
        cwd=REPOSITORY, env=environment, check=True, capture_output=True,
    )
    return json.loads(output.read_text())  # type: ignore[no-any-return]


@pytest.fixture(scope="module")
def runs(tmp_path_factory):  # type: ignore[no-untyped-def]
    directory = tmp_path_factory.mktemp("paired")
    return {
        "default": _run(directory, "default"),
        "breakdown": _run(directory, "breakdown", "--breakdown"),
        "one": _run(directory, "one", "--breakdown", "--records", "1"),
    }


def test_the_options_are_opt_in_and_move_no_existing_statistic(runs) -> None:  # type: ignore[no-untyped-def]
    default, breakdown = runs["default"], runs["breakdown"]
    assert "breakdown" not in default and "records" not in default
    assert "records" not in breakdown
    for key in EXISTING:
        assert breakdown[key] == default[key]


def test_the_bins_add_up_to_the_existing_statistics(runs) -> None:  # type: ignore[no-untyped-def]
    report = runs["breakdown"]
    table = report["breakdown"]
    assert len(table["counts"]) == len(table["time_bins"]) == 10
    assert sum(table["counts"]) == report["batches"] * report["batch"]
    quantities = table["quantities"]
    assert set(quantities) == {
        "signal", "noise_sampled", "noise_rao_blackwell", "excess_first", "excess_second",
    }
    for blocks in quantities.values():
        for block in blocks.values():
            assert sum(block["share"]) == pytest.approx(block["overall"], rel=1e-12, abs=1e-300)
            assert len(block["mean"]) == len(block["se"]) == 10
        assert blocks["lattice"]["overall"] + blocks["torus"]["overall"] == pytest.approx(
            blocks["total"]["overall"], rel=1e-12
        )
    for name in ("first", "second"):
        assert quantities[f"excess_{name}"]["total"]["overall"] == pytest.approx(
            report["per_field"][name]["excess"]["mean"], rel=1e-12
        )
    assert quantities["noise_sampled"]["total"]["overall"] == pytest.approx(
        report["irreducible_loss_of_v_star"]["mean"], rel=1e-12
    )
    # Every quantity is a squared norm in positive metrics, so no bin mean can be negative.
    for blocks in quantities.values():
        for block in blocks.values():
            assert min(block["mean"]) >= 0.0 and block["overall"] > 0.0


def test_the_record_restriction_is_recorded_and_changes_the_law(runs) -> None:  # type: ignore[no-untyped-def]
    one = runs["one"]
    assert one["records"] == [1]
    assert one["irreducible_loss_of_v_star"] != runs["breakdown"]["irreducible_loss_of_v_star"]
