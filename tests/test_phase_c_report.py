"""Phase C report (R1_LOG 2026-11-28): the registered rules on synthetic results."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

SCRIPT = (
    Path(__file__).resolve().parents[1]
    / "artifacts/peer_review_2026-11-20/phase_c/phase_c_report.py"
)


@pytest.fixture(scope="module")
def script():  # type: ignore[no-untyped-def]
    spec = importlib.util.spec_from_file_location("phase_c_report", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _arm(z_tv: float, rho: float, *, ratio: float = 2.0, r: float = 1.1, s: float = 2.0,
         fraction: float = 1e-6, loss: float = 9.5, target: str = "sampled") -> dict:  # type: ignore[type-arg]
    quantile = lambda value: {"median": value, "p90": value, "max": value, "finite": 4}  # noqa: E731
    return {
        "self_test": False,
        "target": target,
        "time_features": "dyadic-v1",
        "seeds": [{
            "seed": 0,
            "learned": {"z_marginal_total_variation": z_tv},
            "verdict": {"passed": z_tv <= 0.08, "checks": {}},
            "per_time_rho_v": {"0.9": {"lattice_relative_velocity_error": rho}},
            "mean_loss_last_1000": loss,
            "train_seconds": 1.0,
            "oracle_control": {"z_marginal_total_variation": 0.005},
            "diagnostics": {
                "step_counts": {
                    "phase_flip": {
                        "ratio_D_64_over_D_256": quantile(ratio),
                        "D_64_steps": quantile(1.0),
                        "D_256_steps": quantile(1.0 / ratio),
                    },
                    "ratio_64_65_over_65_66": quantile(r),
                    "ratio_63_65_over_64_65": quantile(s),
                },
                "time_spectrum": {
                    time: {"fraction_near_64_cycles": fraction,
                           "fraction_near_128_cycles": fraction}
                    for time in ("0.5", "0.9")
                },
                "stiffness": {"max_negative_real_lambda_h": 0.5,
                              "steps_beyond_rk4_real_axis_limit": 0},
            },
        }],
    }


def _reference(tmp_path: Path, loss: float, z_tv: float) -> Path:
    path = tmp_path / "reference.json"
    path.write_text(json.dumps({"seeds": [{
        "mean_loss_last_1000": loss, "learned": {"z_marginal_total_variation": z_tv},
    }]}))
    return path


def _write(directory: Path, arms: dict) -> None:  # type: ignore[type-arg]
    from_names = {
        "M3": "E1_baseline_band-limited-v1_seed0.json",
        "C4 (i)": "E1_gain-48_dyadic-v1_seed0.json",
        "C4 (ii)": "E1_exact-bound_dyadic-v1_seed0.json",
        "M2 D": "E1_baseline_dyadic-v1_oracle_seed0.json",
        "control": "E1_baseline_dyadic-v1_seed0.json",
    }
    for name, payload in arms.items():
        (directory / from_names[name]).write_text(json.dumps(payload))


def test_the_cap_reading_and_a_bitwise_control(script, tmp_path: Path) -> None:  # type: ignore[no-untyped-def]
    _write(tmp_path, {
        "M3": _arm(0.09, 0.11),
        "C4 (i)": _arm(0.07, 0.04),
        "C4 (ii)": _arm(0.085, 0.09),
        "M2 D": _arm(0.095, 0.10, target="oracle"),
        "control": _arm(0.0946818, 0.1115, loss=9.490149622917174),
    })
    report = script.build_report(tmp_path, None, _reference(tmp_path, 9.490149622917174,
                                                             0.0946818))
    assert report["control"]["reproduces_a_f10l_seed_0"] is True
    assert report["H-C4"]["prediction_holds"] and report["H-C4"]["passing_arms"] == ["C4 (i)"]
    assert report["H-C4"]["secondary_lattice_rho_v_below_0.05"] == {"C4 (i)": True}
    assert report["H-M2"]["prediction_holds"] and not report["H-M2"]["falsified"]
    assert report["H-M3-E1"]["prediction_holds"]
    assert report["joint_reading"] == "the cap (C4 passes, D fails)"
    assert report["run2"]["evaluated"] is False


def test_the_estimator_reading_and_a_drifting_control(script, tmp_path: Path) -> None:  # type: ignore[no-untyped-def]
    _write(tmp_path, {
        "M3": _arm(0.09, 0.11, ratio=20.0, fraction=1e-3, s=0.5),
        "C4 (i)": _arm(0.09, 0.11),
        "C4 (ii)": _arm(0.08, 0.11),
        "M2 D": _arm(0.06, 0.05, target="oracle"),
        "control": _arm(0.0950, 0.1115, loss=9.4901),
    })
    report = script.build_report(tmp_path, None, _reference(tmp_path, 9.490149622917174,
                                                             0.0946818))
    assert report["control"]["reproduces_a_f10l_seed_0"] is False
    assert report["control"]["base"] == "the control run"
    assert report["H-C4"]["falsified"]  # 0.08 is not below 0.08
    assert report["H-M2"]["falsified"]
    checks = report["H-M3-E1"]["checks"]
    assert not any(checks.values()) and report["H-M3-E1"]["falsified"]
    assert report["joint_reading"] == "the estimator (C4 fails, D passes)"


def test_missing_arms_and_the_run2_reading(script, tmp_path: Path) -> None:  # type: ignore[no-untyped-def]
    _write(tmp_path, {"M2 D": _arm(0.095, 0.10, target="oracle")})
    run2 = tmp_path / "run2.json"
    run2.write_text(json.dumps({
        "replay_gate": {"passed": True, "max_relative_difference": 0.0},
        "summary": {"decision": "aliasing", "phase_flip_ratio_D64_over_D256": {"median": 15.0},
                    "spike_S_63_65_over_64_65": {"median": 0.4},
                    "rho_64_65_over_65_66": {"median": 3.1}, "measured": 190, "attempts": 200},
    }))
    report = script.build_report(tmp_path, run2, _reference(tmp_path, 9.49, 0.0947))
    assert report["arms"]["C4 (i)"] is None and report["H-C4"]["evaluated"] is False
    assert report["control"]["available"] is False
    assert report["joint_reading"] == "not evaluated"
    assert report["run2"]["prediction_holds"] and not report["run2"]["falsified"]
    failed = tmp_path / "run2_failed.json"
    failed.write_text(json.dumps({"replay_gate": {"passed": False}, "summary": None}))
    assert script.build_report(tmp_path, failed, _reference(tmp_path, 9.49, 0.0947))[
        "run2"]["evaluated"] is False
    self_test = _arm(0.1, 0.1)
    self_test["self_test"] = True
    (tmp_path / "E1_gain-48_dyadic-v1_seed0.json").write_text(json.dumps(self_test))
    with pytest.raises(SystemExit, match="self-test"):
        script.build_report(tmp_path, None, _reference(tmp_path, 9.49, 0.0947))


def test_the_seed_rao_blackwell_and_batch_rules(script, tmp_path: Path) -> None:  # type: ignore[no-untyped-def]
    seeds = _arm(0.0123, 0.0012, target="oracle")
    second = json.loads(json.dumps(seeds["seeds"][0]))
    second["seed"] = 2
    second["learned"]["z_marginal_total_variation"] = 0.03
    seeds["seeds"][0]["seed"] = 1
    seeds["seeds"].append(second)
    (tmp_path / script.ORACLE_SEEDS).write_text(json.dumps(seeds))
    rao = _arm(0.07, 0.04, target="rao-blackwell")
    dose = _arm(0.07, 0.10)
    dose["batch"] = 1024
    (tmp_path / script.ARMS["R"]).write_text(json.dumps(rao))
    (tmp_path / script.ARMS["B4"]).write_text(json.dumps(dose))
    report = script.build_report(tmp_path, None, _reference(tmp_path, 9.49, 0.0947))
    oracle = report["oracle_seeds_1_2"]
    assert oracle["confirmed"] and not oracle["at_the_floor"] and not oracle["falsified"]
    assert report["R"]["prediction_holds"] and not report["R"]["falsified"]
    assert report["B4"]["reading"] == "partial" and report["B4"]["batch"] == 1024
    seeds["seeds"] = seeds["seeds"][:1]
    (tmp_path / script.ORACLE_SEEDS).write_text(json.dumps(seeds))
    partial = script.build_report(tmp_path, None, _reference(tmp_path, 9.49, 0.0947))
    assert partial["oracle_seeds_1_2"]["pending_seeds"] == [2]
    assert not partial["oracle_seeds_1_2"]["evaluated"]


def _paired(path: Path, d: float, d_se: float, cross: dict, *, pair: str = "oracle - sampled",
            self_test: bool = False) -> Path:  # type: ignore[type-arg]
    moments = lambda mean, se: {"mean": mean, "se": se, "count": 512000}  # noqa: E731
    path.write_text(json.dumps({
        "self_test": self_test,
        "batches": 2000, "batch": 256, "consistency_max_relative": 2e-7,
        "irreducible_loss_of_v_star": moments(9.47, 0.01),
        "per_field": {name: {"loss": moments(9.47 + excess, 0.01),
                             "excess": moments(excess, excess / 100),
                             "cross_term": moments(c_mean, c_se)}
                      for name, (excess, c_mean, c_se) in cross.items()},
        "paired_loss_difference": {pair: moments(d, d_se)},
    }))
    return path


def test_the_paired_rule(script, tmp_path: Path) -> None:  # type: ignore[no-untyped-def]
    clean = {"oracle": (2e-5, 1e-6, 2e-6), "sampled": (0.02, -4e-4, 3e-4)}
    report = script.paired_reading(_paired(tmp_path / "a.json", -0.02, 4e-4, clean))
    assert report["reading"] == "a" and report["prediction_holds"] and not report["falsified"]
    assert report["D_z"] == pytest.approx(-50.0)
    assert report["cross_terms"]["sampled"]["z"] == pytest.approx(-4.0 / 3.0)
    assert report["samples"] == 512000
    # The pair may be stored in the other order: D is always oracle minus sampled.
    flipped = script.paired_reading(
        _paired(tmp_path / "f.json", 0.02, 4e-4, clean, pair="sampled - oracle"))
    assert flipped["D"] == pytest.approx(-0.02) and flipped["reading"] == "a"
    # (b) through D > 3 SE, and through a cross term more than 3 SE from zero.
    assert script.paired_reading(_paired(tmp_path / "b1.json", 0.004, 1e-3, clean))[
        "reading"] == "b"
    biased = {"oracle": (2e-5, 1e-6, 2e-6), "sampled": (0.02, 1.3e-3, 3e-4)}
    late = script.paired_reading(_paired(tmp_path / "b2.json", -0.02, 4e-4, biased))
    assert late["reading"] == "b" and late["falsified"]
    # Exactly 3 SE is "within 3 SE", and |D| <= 3 SE is inconclusive.
    edge = {"oracle": (2e-5, 3.0 * 2.0**-20, 2.0**-20), "sampled": (0.02, 0.0, 3e-4)}
    assert script.paired_reading(_paired(tmp_path / "e.json", -0.02, 4e-4, edge))[
        "reading"] == "a"
    assert script.paired_reading(_paired(tmp_path / "i.json", -1e-3, 1e-3, clean))[
        "reading"] == "inconclusive"
    assert script.paired_reading(tmp_path / "missing.json")["evaluated"] is False
    with pytest.raises(SystemExit, match="self-test"):
        script.paired_reading(_paired(tmp_path / "s.json", -0.02, 4e-4, clean, self_test=True))
    report = script.build_report(tmp_path, None, _reference(tmp_path, 9.49, 0.0947),
                                 paired=tmp_path / "a.json")
    assert report["paired"]["reading"] == "a"


def _breakdown(path: Path, late_excess: float, rao_late: float, *, base: dict) -> Path:  # type: ignore[type-arg]
    """A breakdown JSON whose existing statistics are ``base``'s; shares are uniform except
    the sampled excess (``late_excess`` of it at t >= 0.6) and the late noises."""

    def block(shares: list[float]) -> dict:  # type: ignore[type-arg]
        return {"overall": sum(shares), "share": shares, "mean": shares, "se": shares}

    excess = [(1 - late_excess) / 6] * 6 + [late_excess / 4] * 4
    sampled_noise = [1.0] * 10
    rao_noise = [0.5] * 8 + [rao_late] * 2
    quantities = {
        "excess_sampled": {"total": block(excess)},
        "noise_sampled": {"total": block(sampled_noise)},
        "noise_rao_blackwell": {"total": block(rao_noise)},
    }
    path.write_text(json.dumps({**base, "breakdown": {"quantities": quantities}}))
    return path


def test_the_breakdown_rules(script, tmp_path: Path) -> None:  # type: ignore[no-untyped-def]
    clean = {"oracle": (2e-5, 1e-6, 2e-6), "sampled": (0.02, -4e-4, 3e-4)}
    reference = _paired(tmp_path / "paired.json", -0.02, 4e-4, clean)
    base = json.loads(reference.read_text())
    report = script.breakdown_reading(
        _breakdown(tmp_path / "b.json", 0.7, 0.1, base=base), reference)
    assert report["B1_totals_reproduce"] is True
    assert report["B2_late_share"] == pytest.approx(0.7) and report["B2_holds"] is True
    assert report["B3_late_ratio"] == pytest.approx(0.1) and report["B3"] == "holds"
    assert script.breakdown_reading(
        _breakdown(tmp_path / "p.json", 0.4, 0.3, base=base), reference)["B3"] == "partial"
    failed = script.breakdown_reading(
        _breakdown(tmp_path / "f.json", 0.4, 0.6, base=base), reference)
    assert failed["B2_holds"] is False and failed["B3"] == "falsified"
    drifted = dict(base)
    drifted["irreducible_loss_of_v_star"] = {"mean": 9.4701, "se": 0.01, "count": 512000}
    voided = script.breakdown_reading(
        _breakdown(tmp_path / "d.json", 0.7, 0.1, base=drifted), reference)
    assert voided["B1_totals_reproduce"] is False
    assert voided["B2_holds"] is None and voided["B3"] == "waits for B1"


def _single(path: Path, z_tv: float, control: float, lattice: float, torus: float,
            target: str) -> None:
    arm = _arm(z_tv, lattice, target=target)
    arm["records"] = [1]
    run = arm["seeds"][0]
    run["oracle_control"]["z_marginal_total_variation"] = control
    run["per_time_rho_v"]["0.9"]["torus_relative_velocity_error"] = torus
    path.write_text(json.dumps(arm))


def test_the_single_record_rule(script, tmp_path: Path) -> None:  # type: ignore[no-untyped-def]
    def reading(sampled: float, oracle: float, control: float = 0.005) -> dict:  # type: ignore[type-arg]
        _single(tmp_path / script.SINGLE_RECORD["sampled"], sampled, control, 0.01, 0.5,
                "sampled")
        _single(tmp_path / script.SINGLE_RECORD["oracle"], oracle, control, 1e-4, 1e-4,
                "oracle")
        return script.single_record_reading(tmp_path)

    a = reading(0.009, 0.0055)
    assert a["valid"] and a["ratio"] == pytest.approx(0.009 / 0.0055) and a["reading"] == "A"
    assert a["prediction_holds"] and a["sampled_lattice_rho_v_0.9"] == 0.01
    assert a["sampled_torus_rho_v_0.9"] == 0.5
    unit = 2.0**-8  # binary-exact edges: exactly 5x and exactly 2x
    assert reading(5 * unit, unit, control=unit)["reading"] == "B"
    assert reading(2 * unit, unit, control=unit)["reading"] == "A"
    assert reading(0.02, 0.0055)["reading"] == "partial"
    void = reading(0.02, 0.012, control=0.005)
    assert void["valid"] is False and void["reading"] == "void"
    (tmp_path / script.SINGLE_RECORD["oracle"]).unlink()
    assert script.single_record_reading(tmp_path)["evaluated"] is False
    _single(tmp_path / script.SINGLE_RECORD["oracle"], 0.0055, 0.005, 1e-4, 1e-4, "sampled")
    with pytest.raises(SystemExit, match="target"):
        script.single_record_reading(tmp_path)
