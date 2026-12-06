"""Phase C report (R1_LOG, registered 2026-11-28): the registered rules, applied mechanically.

    python artifacts/peer_review_2026-11-20/phase_c/phase_c_report.py --e1 E1_DIR \\
        [--run2 m3_run2_phase_flip.json] [--paired paired_E1.json] \\
        [--breakdown paired_E1_breakdown.json] [--e1r1 E1R1_DIR] [--section-d DIR] \\
        [--output report.json]

Reads the E1 screens written by ``phase_bc/c4_e1_lattice_gain.py`` and the run-2 phase flip
written by ``m3_run2_phase_flip.py``, and reports, without changing any threshold:

* the control against A-F10L seed 0 (``heldout_a_f10l/heldout_E1.json``), bit for bit; when it
  differs, the arms are compared with the control instead of the stored references;
* H-C4: z-TV < 0.08 in at least one of C4 (i) and C4 (ii); falsified when both are >= 0.08;
  secondary, lattice ``rho_v(0.9)`` < 0.05 in an arm that passes;
* H-M2: D fails (z-TV > 0.08) with lattice ``rho_v(0.9)`` >= 0.08; falsified when D's
  z-TV <= 0.08;
* H-M3 on E1: (a) the median per-draw ``D_64 / D_256`` <= 3, (b) the energy fractions near 64
  and near 128 cycles <= 1e-4 at both state times, (c) median ``r`` <= 1.5 and median
  ``S`` >= 1.5; falsified when any fails;
* run 2: the replay gate, then "aliasing" (median ``D_64 / D_256`` >= 10), "no aliasing"
  (<= 3) or "inconclusive"; the prediction is "aliasing";
* the oracle arm's seeds 1 and 2 (registered 2026-11-28): per seed (a) the A-F10L verdict,
  (b) z-TV <= 0.02, (c) lattice ``rho_v(0.9)`` <= 0.01; confirmed if (a) holds on both, at the
  floor if (b) and (c) also hold on both, falsified if z-TV > 0.08 on either;
* R (Rao-Blackwell target): z-TV <= 0.08 and lattice ``rho_v(0.9)`` <= 0.05; falsified when
  z-TV > 0.08;
* B4 (batch 1024): prediction z-TV <= 0.06; falsified when z-TV >= 0.078; partial between;
* the paired diagnostic (registered 2026-11-29), from ``paired_cfm_loss.py``: with
  ``D = E[l(v_oracle) - l(v_sampled)]``, (a) "the sampled training stops short of its optimum"
  when D < 0 by more than 3 SE and both cross terms are within 3 SE of zero; (b) "the
  objective's optimum on E1 is not v*" when D > 0 by more than 3 SE or either cross term is
  more than 3 SE from zero; otherwise inconclusive.  The prediction is (a);
* section B, the excess breakdown (registered 2026-11-29): (B1) the totals reproduce the paired
  run bit for bit, else B2 and B3 wait; (B2) at least half of the sampled field's excess lies at
  t >= 0.6; (B3) at t >= 0.8 the Rao-Blackwell target's residual noise is at most 20 % of the
  sampled target's, falsified above 50 %, partial between;
* section C, the one-record toy E1-r1 (registered 2026-11-29): with r = z-TV(C-s) / z-TV(C-o),
  (A) "the plateau needs record ambiguity" when r <= 2, (B) "the noise acts globally" when
  r >= 5, partial between; void unless C-o reaches the floor (z-TV at most twice its oracle
  control's).  The prediction is (A);
* section D (registered 2026-11-29): D1, the sampled E1-r1 arm at seeds 1 and 2, with
  r_s = z-TV / the restricted oracle control's: (A) when r_s <= 2 on both seeds, (B) when
  r_s >= 5 on either, partial otherwise; D2, E1-r1 at the production lattice width
  (sigma_z 0.05, sigma_eta 0.12) with the z-TV on bins of 1.25 sigma_z: void unless the oracle
  arm is at most twice the control's, else (A) when sampled / oracle <= 2, (B) when >= 5,
  partial between.
  Both predictions are (A).

Missing arms are reported as missing; a rule that needs them is not evaluated.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

REPOSITORY = Path(__file__).resolve().parents[3]
REFERENCE = REPOSITORY / "artifacts/f10_flow_oracle_2026-10-19/heldout_a_f10l/heldout_E1.json"
ARMS = {
    "M3": "E1_baseline_band-limited-v1_seed0.json",
    "C4 (i)": "E1_gain-48_dyadic-v1_seed0.json",
    "C4 (ii)": "E1_exact-bound_dyadic-v1_seed0.json",
    "M2 D": "E1_baseline_dyadic-v1_oracle_seed0.json",
    "control": "E1_baseline_dyadic-v1_seed0.json",
    "R": "E1_baseline_dyadic-v1_rao-blackwell_seed0.json",
    "B4": "E1_baseline_dyadic-v1_batch1024_seed0.json",
}
ORACLE_SEEDS = "E1_baseline_dyadic-v1_oracle_seeds1-2.json"
SINGLE_RECORD = {
    "sampled": "E1r1_baseline_dyadic-v1_sampled_seed0.json",
    "oracle": "E1r1_baseline_dyadic-v1_oracle_seed0.json",
}
SECTION_D1 = {
    1: "E1r1_baseline_dyadic-v1_sampled_seed1.json",
    2: "E1r1_baseline_dyadic-v1_sampled_seed2.json",
}
SECTION_D2 = {
    "sampled": "E1r1z05_baseline_dyadic-v1_sampled_seed0.json",
    "oracle": "E1r1z05_baseline_dyadic-v1_oracle_seed0.json",
}
D2_KERNEL = {"sigma_z": 0.05, "sigma_eta": 0.12}
PAIRED_TOTALS = (
    "irreducible_loss_of_v_star",
    "per_field",
    "paired_loss_difference",
    "consistency_max_relative",
)
Z_TV = 0.08


def _median(block: dict | None) -> float | None:  # type: ignore[type-arg]
    return None if not block or "median" not in block else float(block["median"])


def arm_summary(path: Path) -> dict[str, object] | None:
    summaries = seed_summaries(path)
    return None if summaries is None else summaries[0]


def seed_summaries(path: Path) -> list[dict[str, object]] | None:
    if not path.exists():
        return None
    report = json.loads(path.read_text())
    if report.get("self_test") or not report.get("seeds"):
        raise SystemExit(f"{path} is a self-test or has no finished seed")
    return [_run_summary(report, run, path) for run in report["seeds"]]


def _run_summary(report: dict, run: dict, path: Path) -> dict[str, object]:  # type: ignore[type-arg]
    diagnostics = run["diagnostics"]
    steps = diagnostics["step_counts"]
    flip = steps["phase_flip"]
    spectrum = diagnostics["time_spectrum"]
    return {
        "file": path.name,
        "seed": run.get("seed"),
        "batch": report.get("batch"),
        "target": report.get("target", "sampled"),
        "time_features": report["time_features"],
        "z_tv": run["learned"]["z_marginal_total_variation"],
        "a_f10l_passed": run["verdict"]["passed"],
        "a_f10l_checks": run["verdict"]["checks"],
        "lattice_rho_v_0.9": run["per_time_rho_v"]["0.9"]["lattice_relative_velocity_error"],
        "mean_loss_last_1000": run.get("mean_loss_last_1000"),
        "train_seconds": run["train_seconds"],
        "oracle_control_z_tv": run["oracle_control"]["z_marginal_total_variation"],
        "phase_flip_ratio_median": _median(flip.get("ratio_D_64_over_D_256")),
        "D_64_median": _median(flip.get("D_64_steps")),
        "D_256_median": _median(flip.get("D_256_steps")),
        "r_median": _median(steps.get("ratio_64_65_over_65_66")),
        "S_median": _median(steps.get("ratio_63_65_over_64_65")),
        "spectrum": {
            time: {
                "near_64": spectrum[time]["fraction_near_64_cycles"],
                "near_128": spectrum[time]["fraction_near_128_cycles"],
            }
            for time in ("0.5", "0.9")
        },
        "stiffness_max_negative_real_lambda_h": diagnostics["stiffness"][
            "max_negative_real_lambda_h"
        ],
        "stiffness_steps_beyond_limit": diagnostics["stiffness"][
            "steps_beyond_rk4_real_axis_limit"
        ],
    }


def control_check(control: dict | None, reference: dict) -> dict[str, object]:  # type: ignore[type-arg]
    if control is None:
        return {"available": False, "base": "stored A-F10L references (control missing)"}
    seed = reference["seeds"][0]
    stored_loss = float(seed["mean_loss_last_1000"]).hex()
    loss_equal = (
        control["mean_loss_last_1000"] is not None
        and float(control["mean_loss_last_1000"]).hex() == stored_loss
    )
    z_equal = float(control["z_tv"]).hex() == float(
        seed["learned"]["z_marginal_total_variation"]
    ).hex()
    bitwise = loss_equal and z_equal
    return {
        "available": True,
        "mean_loss_last_1000_equal": loss_equal,
        "z_tv_equal": z_equal,
        "reproduces_a_f10l_seed_0": bitwise,
        "control_z_tv": control["z_tv"],
        "reference_z_tv": seed["learned"]["z_marginal_total_variation"],
        "base": "stored A-F10L references" if bitwise else "the control run",
    }


def h_c4(arms: dict) -> dict[str, object]:  # type: ignore[type-arg]
    first, second = arms.get("C4 (i)"), arms.get("C4 (ii)")
    if first is None or second is None:
        return {"evaluated": False, "reason": "a C4 arm is missing"}
    passing = [name for name in ("C4 (i)", "C4 (ii)") if arms[name]["z_tv"] < Z_TV]
    return {
        "evaluated": True,
        "z_tv": {"C4 (i)": first["z_tv"], "C4 (ii)": second["z_tv"]},
        "prediction_holds": bool(passing),
        "falsified": not passing,
        "passing_arms": passing,
        "secondary_lattice_rho_v_below_0.05": {
            name: arms[name]["lattice_rho_v_0.9"] < 0.05 for name in passing
        },
    }


def h_m2(arms: dict) -> dict[str, object]:  # type: ignore[type-arg]
    arm = arms.get("M2 D")
    if arm is None:
        return {"evaluated": False, "reason": "the D arm is missing"}
    fails = arm["z_tv"] > Z_TV
    return {
        "evaluated": True,
        "z_tv": arm["z_tv"],
        "lattice_rho_v_0.9": arm["lattice_rho_v_0.9"],
        "prediction_holds": fails and arm["lattice_rho_v_0.9"] >= Z_TV,
        "falsified": not fails,
        "note": "seed 0 only: a failure is consistent with C4 but does not confirm it",
    }


def h_m3_e1(arms: dict) -> dict[str, object]:  # type: ignore[type-arg]
    arm = arms.get("M3")
    if arm is None:
        return {"evaluated": False, "reason": "the M3 arm is missing"}
    ratio = arm["phase_flip_ratio_median"]
    fractions = [value for item in arm["spectrum"].values() for value in item.values()]
    checks = {
        "a_phase_flip_ratio_at_most_3": ratio is not None and ratio <= 3.0,
        "b_energy_near_64_and_128_at_most_1e-4": all(value <= 1e-4 for value in fractions),
        "c_r_at_most_1.5_and_S_at_least_1.5": (
            arm["r_median"] is not None
            and arm["S_median"] is not None
            and arm["r_median"] <= 1.5
            and arm["S_median"] >= 1.5
        ),
    }
    return {
        "evaluated": True,
        "checks": checks,
        "prediction_holds": all(checks.values()),
        "falsified": not all(checks.values()),
        "z_tv_reported": arm["z_tv"],
    }


def oracle_seeds(summaries: list[dict] | None) -> dict[str, object]:  # type: ignore[type-arg]
    if not summaries:
        return {"evaluated": False, "reason": "seeds 1 and 2 are missing"}
    rows = {
        int(item["seed"]): {
            "z_tv": item["z_tv"],
            "lattice_rho_v_0.9": item["lattice_rho_v_0.9"],
            "a_verdict": bool(item["a_f10l_passed"]),
            "b_z_tv_at_most_0.02": item["z_tv"] <= 0.02,
            "c_lattice_at_most_0.01": item["lattice_rho_v_0.9"] <= 0.01,
        }
        for item in summaries
    }
    complete = set(rows) == {1, 2}
    falsified = any(row["z_tv"] > Z_TV for row in rows.values())
    return {
        "evaluated": complete or falsified,
        "seeds": rows,
        "confirmed": complete and all(row["a_verdict"] for row in rows.values()),
        "at_the_floor": complete and all(
            row["b_z_tv_at_most_0.02"] and row["c_lattice_at_most_0.01"]
            for row in rows.values()
        ),
        "falsified": falsified,
        "pending_seeds": sorted({1, 2} - set(rows)),
    }


def rao_blackwell(arm: dict | None) -> dict[str, object]:  # type: ignore[type-arg]
    if arm is None:
        return {"evaluated": False, "reason": "the R arm is missing"}
    return {
        "evaluated": True,
        "z_tv": arm["z_tv"],
        "lattice_rho_v_0.9": arm["lattice_rho_v_0.9"],
        "prediction_holds": arm["z_tv"] <= Z_TV and arm["lattice_rho_v_0.9"] <= 0.05,
        "falsified": arm["z_tv"] > Z_TV,
    }


def batch_dose(arm: dict | None) -> dict[str, object]:  # type: ignore[type-arg]
    if arm is None:
        return {"evaluated": False, "reason": "the B4 arm is missing"}
    value = arm["z_tv"]
    return {
        "evaluated": True,
        "z_tv": value,
        "batch": arm["batch"],
        "reading": "prediction holds" if value <= 0.06 else (
            "falsified" if value >= 0.078 else "partial"
        ),
    }


def _z(moments: dict) -> float:  # type: ignore[type-arg]
    mean, se = float(moments["mean"]), float(moments["se"])
    if se > 0.0:
        return mean / se
    return 0.0 if mean == 0.0 else math.copysign(math.inf, mean)


def paired_reading(path: Path | None) -> dict[str, object]:
    """The registered rule of the paired diagnostic; D is always oracle minus sampled."""

    if path is None or not path.exists():
        return {"evaluated": False, "reason": "no paired result"}
    report = json.loads(path.read_text())
    if report.get("self_test"):
        raise SystemExit(f"{path} is a self-test; its numbers mean nothing")
    fields = report["per_field"]
    if set(fields) != {"oracle", "sampled"}:
        return {"evaluated": False, "reason": f"fields {sorted(fields)}: not oracle, sampled"}
    pairs = report["paired_loss_difference"]
    if "oracle - sampled" in pairs:
        difference = dict(pairs["oracle - sampled"])
    else:
        difference = dict(pairs["sampled - oracle"])
        difference["mean"] = -float(difference["mean"])
    d_z = _z(difference)
    cross = {name: {"mean": fields[name]["cross_term"]["mean"],
                    "se": fields[name]["cross_term"]["se"],
                    "z": _z(fields[name]["cross_term"])} for name in ("oracle", "sampled")}
    within = all(abs(entry["z"]) <= 3.0 for entry in cross.values())
    if d_z < -3.0 and within:
        reading = "a"
    elif d_z > 3.0 or not within:
        reading = "b"
    else:
        reading = "inconclusive"
    return {
        "evaluated": True,
        "samples": int(report["batches"]) * int(report["batch"]),
        "D": float(difference["mean"]),
        "D_se": float(difference["se"]),
        "D_z": d_z,
        "cross_terms": cross,
        "excess": {name: {key: fields[name]["excess"][key] for key in ("mean", "se")}
                   for name in ("oracle", "sampled")},
        "loss": {name: {key: fields[name]["loss"][key] for key in ("mean", "se")}
                 for name in ("oracle", "sampled")},
        "irreducible_loss_of_v_star": {key: report["irreducible_loss_of_v_star"][key]
                                       for key in ("mean", "se")},
        "consistency_max_relative": report["consistency_max_relative"],
        "reading": reading,
        "prediction_holds": reading == "a",
        "falsified": reading == "b",
    }


def breakdown_reading(path: Path | None, reference: Path | None) -> dict[str, object]:
    """Section B; ``reference`` is the paired run the breakdown must reproduce."""

    if path is None or not path.exists() or reference is None or not reference.exists():
        return {"evaluated": False, "reason": "the breakdown or the paired run is missing"}
    report = json.loads(path.read_text())
    if report.get("self_test"):
        raise SystemExit(f"{path} is a self-test; its numbers mean nothing")
    base = json.loads(reference.read_text())
    reproduces = all(report.get(key) == base.get(key) for key in PAIRED_TOTALS)
    quantities = report["breakdown"]["quantities"]
    excess = quantities["excess_sampled"]["total"]
    late_share = sum(excess["share"][6:]) / excess["overall"]
    residual = sum(quantities["noise_rao_blackwell"]["total"]["share"][8:])
    ratio = residual / sum(quantities["noise_sampled"]["total"]["share"][8:])
    b3 = "holds" if ratio <= 0.2 else ("falsified" if ratio > 0.5 else "partial")
    return {
        "evaluated": True,
        "B1_totals_reproduce": reproduces,
        "B2_late_share": late_share,
        "B2_holds": (late_share >= 0.5) if reproduces else None,
        "B3_late_ratio": ratio,
        "B3": b3 if reproduces else "waits for B1",
    }


def single_record_reading(directory: Path | None) -> dict[str, object]:
    """Section C: the sampled (C-s) and oracle (C-o) arms on E1 restricted to record 1."""

    if directory is None:
        return {"evaluated": False, "reason": "no E1-r1 directory"}
    runs = {}
    for arm, name in SINGLE_RECORD.items():
        path = directory / name
        if not path.exists():
            return {"evaluated": False, "reason": f"{name} is missing"}
        report = json.loads(path.read_text())
        if report.get("self_test"):
            raise SystemExit(f"{path} is a self-test; its numbers mean nothing")
        if report.get("target") != arm or report.get("records") != [1]:
            raise SystemExit(
                f"{path} is not the {arm} arm on record 1: target {report.get('target')!r}, "
                f"records {report.get('records')!r}"
            )
        runs[arm] = report["seeds"][0]
    sampled = float(runs["sampled"]["learned"]["z_marginal_total_variation"])
    oracle = float(runs["oracle"]["learned"]["z_marginal_total_variation"])
    control = float(runs["oracle"]["oracle_control"]["z_marginal_total_variation"])
    valid = oracle <= 2.0 * control
    ratio = sampled / oracle
    if not valid:
        reading = "void"
    else:
        reading = "A" if ratio <= 2.0 else ("B" if ratio >= 5.0 else "partial")
    rho = runs["sampled"]["per_time_rho_v"]["0.9"]
    return {
        "evaluated": True,
        "valid": valid,
        "z_tv_sampled": sampled,
        "z_tv_oracle": oracle,
        "oracle_control_z_tv": control,
        "ratio": ratio,
        "reading": reading,
        "prediction_holds": reading == "A",
        "falsified": reading == "B",
        "sampled_lattice_rho_v_0.9": rho["lattice_relative_velocity_error"],
        "sampled_torus_rho_v_0.9": rho["torus_relative_velocity_error"],
    }


def _single_run(path: Path, *, target: str, seed: int) -> tuple[dict, dict]:  # type: ignore[type-arg]
    report = json.loads(path.read_text())
    if report.get("self_test"):
        raise SystemExit(f"{path} is a self-test; its numbers mean nothing")
    run = report["seeds"][0]
    if report.get("target") != target or report.get("records") != [1] or run["seed"] != seed:
        raise SystemExit(f"{path} is not the {target} arm on record 1 at seed {seed}")
    return report, run


def seeds_reading(directory: Path | None) -> dict[str, object]:
    """Section D1: the sampled E1-r1 arm at seeds 1 and 2 against the oracle control."""

    if directory is None:
        return {"evaluated": False, "reason": "no section D directory"}
    ratios, controls = {}, {}
    for seed, name in SECTION_D1.items():
        if not (directory / name).exists():
            return {"evaluated": False, "reason": f"{name} is missing"}
        _, run = _single_run(directory / name, target="sampled", seed=seed)
        control = float(run["oracle_control"]["z_marginal_total_variation"])
        ratios[str(seed)] = float(run["learned"]["z_marginal_total_variation"]) / control
        controls[str(seed)] = control
    if all(value <= 2.0 for value in ratios.values()):
        reading = "A"
    elif any(value >= 5.0 for value in ratios.values()):
        reading = "B"
    else:
        reading = "partial"
    return {"evaluated": True, "ratios": ratios, "controls": controls, "reading": reading,
            "prediction_holds": reading == "A", "falsified": reading == "B"}


def width_reading(directory: Path | None) -> dict[str, object]:
    """Section D2: E1-r1 at the production lattice width, on the sigma-scaled z-TV."""

    if directory is None:
        return {"evaluated": False, "reason": "no section D directory"}
    scaled = {}
    for target, name in SECTION_D2.items():
        if not (directory / name).exists():
            return {"evaluated": False, "reason": f"{name} is missing"}
        report, run = _single_run(directory / name, target=target, seed=0)
        if report.get("kernel_override") != D2_KERNEL:
            raise SystemExit(f"{name} was not run at the kernel {D2_KERNEL}")
        if run.get("z_tv_scaled", {}).get("bin_sigmas") != 1.25:
            raise SystemExit(f"{name} has no z-TV on bins of 1.25 sigma_z")
        scaled[target] = run["z_tv_scaled"]
    valid = scaled["oracle"]["learned"] <= 2.0 * scaled["oracle"]["control"]
    ratio = scaled["sampled"]["learned"] / scaled["oracle"]["learned"]
    if not valid:
        reading = "void"
    else:
        reading = "A" if ratio <= 2.0 else ("B" if ratio >= 5.0 else "partial")
    return {"evaluated": True, "valid": valid, "ratio": ratio, "scaled_z_tv": scaled,
            "reading": reading, "prediction_holds": reading == "A", "falsified": reading == "B"}


def joint_reading(c4: dict, m2: dict) -> str:  # type: ignore[type-arg]
    if not (c4.get("evaluated") and m2.get("evaluated")):
        return "not evaluated"
    c4_pass, d_pass = c4["prediction_holds"], m2["falsified"]
    return {
        (True, False): "the cap (C4 passes, D fails)",
        (False, True): "the estimator (C4 fails, D passes)",
        (True, True): "either change alone suffices on seed 0",
        (False, False): "neither the cap nor the target noise alone",
    }[(c4_pass, d_pass)]


def run2_reading(path: Path | None) -> dict[str, object]:
    if path is None or not path.exists():
        return {"evaluated": False, "reason": "no run-2 result"}
    report = json.loads(path.read_text())
    gate = report["replay_gate"]
    if not gate.get("passed"):
        return {"evaluated": False, "replay_gate": gate, "reason": "the replay gate failed"}
    summary = report["summary"]
    decision = summary["decision"]
    return {
        "evaluated": True,
        "replay_gate": {key: gate[key] for key in ("passed", "max_relative_difference")},
        "decision": decision,
        "prediction_holds": decision == "aliasing",
        "falsified": decision == "no aliasing",
        "phase_flip_ratio": summary["phase_flip_ratio_D64_over_D256"],
        "spike_S": summary["spike_S_63_65_over_64_65"],
        "rho": summary["rho_64_65_over_65_66"],
        "measured": summary["measured"],
        "attempts": summary["attempts"],
    }


def build_report(e1: Path, run2: Path | None, reference: Path = REFERENCE, *,
                 paired: Path | None = None, breakdown: Path | None = None,
                 e1r1: Path | None = None, section_d: Path | None = None) -> dict[str, object]:
    arms = {name: arm_summary(e1 / file) for name, file in ARMS.items()}
    present = {name: arm for name, arm in arms.items() if arm is not None}
    c4, m2 = h_c4(present), h_m2(present)
    return {
        "schema": "crystalatlas.review-2026-11-20.phase-c-report.v1",
        "arms": arms,
        "control": control_check(present.get("control"), json.loads(reference.read_text())),
        "H-C4": c4,
        "H-M2": m2,
        "H-M3-E1": h_m3_e1(present),
        "joint_reading": joint_reading(c4, m2),
        "oracle_seeds_1_2": oracle_seeds(seed_summaries(e1 / ORACLE_SEEDS)),
        "R": rao_blackwell(present.get("R")),
        "B4": batch_dose(present.get("B4")),
        "run2": run2_reading(run2),
        "paired": paired_reading(paired),
        "breakdown": breakdown_reading(breakdown, paired),
        "single_record": single_record_reading(e1r1),
        "section_d1_seeds": seeds_reading(section_d),
        "section_d2_width": width_reading(section_d),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--e1", type=Path, required=True)
    parser.add_argument("--run2", type=Path, default=None)
    parser.add_argument("--reference", type=Path, default=REFERENCE)
    parser.add_argument("--paired", type=Path, default=None)
    parser.add_argument("--breakdown", type=Path, default=None)
    parser.add_argument("--e1r1", type=Path, default=None)
    parser.add_argument("--section-d", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    report = build_report(args.e1, args.run2, args.reference, paired=args.paired,
                          breakdown=args.breakdown, e1r1=args.e1r1, section_d=args.section_d)
    text = json.dumps(report, indent=1, sort_keys=True)
    if args.output is not None:
        with args.output.open("x") as handle:
            handle.write(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
