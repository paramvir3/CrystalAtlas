"""Phase C section D (R1_LOG, registered 2026-11-29): the runner's kernel-width and scaled z-TV
options, and the registered D1 and D2 rules.

* ``scaled_z_tv`` with W = 1.25 is the protocol's z-TV bit for bit at E1's sigma_z = 0.2 (the
  protocol's bin of 0.25 is 1.25 sigma_z, and 1.25 * 0.2 rounds to 0.25 exactly), and at the
  production lattice width it keeps the protocol's resolution in units of sigma_z: draws of the
  exact one-record target sit near the Monte Carlo floor, a half-sigma shift does not;
* ``kernel_toy`` overrides both widths and nothing else, and the oracle follows it;
* D1 and D2 are decided exactly as registered, edges included.
"""

from __future__ import annotations

import importlib.util
import json
import math
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

REPOSITORY = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY / "artifacts/f10_flow_oracle_2026-10-19"))
import evaluate_heldout_f10 as heldout  # noqa: E402

from crystalatlas.flow_oracle_learned import toy_oracle  # noqa: E402


def _load(name: str, relative: str):  # type: ignore[no-untyped-def]
    spec = importlib.util.spec_from_file_location(name, REPOSITORY / relative)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def runner():  # type: ignore[no-untyped-def]
    return _load("c4_runner", "artifacts/peer_review_2026-11-20/phase_bc/c4_e1_lattice_gain.py")


@pytest.fixture(scope="module")
def report():  # type: ignore[no-untyped-def]
    return _load("phase_c_report_d",
                 "artifacts/peer_review_2026-11-20/phase_c/phase_c_report.py")


@pytest.fixture(scope="module")
def model():  # type: ignore[no-untyped-def]
    return heldout.subject_model(0, device="cpu", dtype=torch.float64, tiny=True)


def test_scaled_z_tv_is_the_protocol_statistic_at_e1s_width(runner, model) -> None:  # type: ignore[no-untyped-def]
    oracle = toy_oracle(model, heldout.build_toy(model, "E1"), layout_gauge=True)
    generator = torch.Generator().manual_seed(20261129)
    records = torch.randint(3, (4096,), generator=generator)
    noise = torch.randn(4096, generator=generator, dtype=torch.float64)
    z = oracle.z_data[records, 0] + 0.23 * noise
    a = torch.rand(4096, 1, generator=generator, dtype=torch.float64)
    protocol = heldout.measure(z, a, oracle)["z_marginal_total_variation"]
    assert runner.scaled_z_tv(z, oracle, 1.25) == protocol  # bit for bit


def test_scaled_z_tv_keeps_its_resolution_at_the_production_width(runner, model) -> None:  # type: ignore[no-untyped-def]
    toy = runner.kernel_toy(heldout.build_toy(model, "E1").restricted((1,)), 0.05, 0.12)
    oracle = toy_oracle(model, toy, layout_gauge=True)
    assert oracle.sigma_z == 0.05 and oracle.sigma_eta == 0.12
    generator = torch.Generator().manual_seed(7)
    exact = 0.3 + 0.05 * torch.randn(32768, generator=generator, dtype=torch.float64)
    floor = runner.scaled_z_tv(exact, oracle, 1.25)
    shifted = runner.scaled_z_tv(exact + 0.025, oracle, 1.25)
    assert floor < 0.01 < 0.1 < shifted
    # The protocol's fixed 0.25 bins barely see the same half-sigma shift.
    a = torch.rand(32768, 1, generator=generator, dtype=torch.float64)
    coarse = heldout.measure(exact + 0.025, a, oracle)["z_marginal_total_variation"]
    assert coarse < shifted / 2
    with pytest.raises(ValueError):
        runner.scaled_z_tv(exact, oracle, 0.0)


def test_kernel_toy_overrides_both_widths_and_nothing_else(runner, model) -> None:  # type: ignore[no-untyped-def]
    one = heldout.build_toy(model, "E1").restricted((1,))
    wide = runner.kernel_toy(one, None, None)
    assert wide is one
    narrow = runner.kernel_toy(one, 0.05, None)
    assert (narrow.sigma_z, narrow.sigma_eta) == (0.05, one.sigma_eta)
    assert narrow.scaffolds == one.scaffolds and narrow.metrics == one.metrics


def _arm(path: Path, z_tv: float, control: float, *, target: str, seed: int,
         override: dict | None = None, scaled: tuple[float, float] | None = None) -> None:  # type: ignore[type-arg]
    run = {
        "seed": seed,
        "learned": {"z_marginal_total_variation": z_tv},
        "oracle_control": {"z_marginal_total_variation": control},
        "per_time_rho_v": {"0.9": {"lattice_relative_velocity_error": 1e-3,
                                   "torus_relative_velocity_error": 2e-2}},
        "verdict": {"passed": True},
    }
    if scaled is not None:
        run["z_tv_scaled"] = {"bin_sigmas": 1.25, "learned": scaled[0], "control": scaled[1]}
    payload = {"self_test": False, "target": target, "records": [1], "seeds": [run]}
    if override is not None:
        payload["kernel_override"] = override
    path.write_text(json.dumps(payload))


def test_the_d1_seed_rule(report, tmp_path: Path) -> None:  # type: ignore[no-untyped-def]
    control = 2.0**-8
    names = report.SECTION_D1

    def reading(first: float, second: float) -> dict:  # type: ignore[type-arg]
        _arm(tmp_path / names[1], first * control, control, target="sampled", seed=1)
        _arm(tmp_path / names[2], second * control, control, target="sampled", seed=2)
        return report.seeds_reading(tmp_path)

    holds = reading(0.5, 2.0)  # exactly 2 is within (A)
    assert holds["reading"] == "A" and holds["prediction_holds"]
    assert holds["ratios"] == {"1": 0.5, "2": 2.0}
    assert reading(1.0, 5.0)["reading"] == "B"  # exactly 5 on one seed
    assert reading(3.0, 1.0)["reading"] == "partial"
    (tmp_path / names[2]).unlink()
    assert report.seeds_reading(tmp_path)["evaluated"] is False


def test_the_d2_width_rule(report, tmp_path: Path) -> None:  # type: ignore[no-untyped-def]
    names = report.SECTION_D2
    override = {"sigma_z": 0.05, "sigma_eta": 0.12}

    def reading(sampled: float, oracle: float, control: float) -> dict:  # type: ignore[type-arg]
        _arm(tmp_path / names["sampled"], 0.1, 0.1, target="sampled", seed=0,
             override=override, scaled=(sampled, control))
        _arm(tmp_path / names["oracle"], 0.1, 0.1, target="oracle", seed=0,
             override=override, scaled=(oracle, control))
        return report.width_reading(tmp_path)

    unit = 2.0**-7
    a = reading(1.5 * unit, unit, unit)
    assert a["valid"] and a["reading"] == "A" and math.isclose(a["ratio"], 1.5)
    assert reading(5 * unit, unit, unit)["reading"] == "B"
    assert reading(3 * unit, unit, unit)["reading"] == "partial"
    void = reading(unit, 2.5 * unit, unit)
    assert void["valid"] is False and void["reading"] == "void"
    _arm(tmp_path / names["oracle"], 0.1, 0.1, target="oracle", seed=0, scaled=(unit, unit))
    with pytest.raises(SystemExit, match="kernel"):
        report.width_reading(tmp_path)
