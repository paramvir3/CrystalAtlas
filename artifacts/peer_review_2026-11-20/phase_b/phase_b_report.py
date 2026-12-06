"""Phase B report (review 2026-11-20): gate, stops and the registered factorial verdicts.

Registered in ``artifacts/research_2026-10-30/R1_LOG.md`` ("Phase B: selector factorial of
class-canonical labels and group-first factorization").  Standard library only.

    python phase_b_report.py gate --run OUT/A00_s20261030 --stored STORED_CONTROL_RUN
    python phase_b_report.py report --out OUT [--stored-root STORED_ROOT] [--output R.json]

Arms ``A<labels><order>``: labels 0 = origin rule (default store), 1 = class-canonical
store; order 0 = nu-first, 1 = group-first.  Seeds 20261030, 20261031, 20261032.  Every arm
is scored by ``class_nll.py`` on the default store's records.  Per record r, with
m_A(r) = the class NLL -log pi([alpha*] | c) averaged over the three seeds:

    C1 effect   e1(r) = (m_00 + m_01 - m_10 - m_11) / 2   (> 0: canonical labels help)
    C2 effect   e2(r) = (m_00 + m_10 - m_01 - m_11) / 2   (> 0: group-first helps)
    interaction  i(r) = (m_00 - m_01 - m_10 + m_11) / 2

Each is summarized by its mean over the 50 test records and the standard error over records.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from pathlib import Path

SEEDS = (20261030, 20261031, 20261032)
ARMS = ("A00", "A01", "A10", "A11")
SIZE = {"C1": 0.05, "C2": 0.10}
"""Registered minimum sizes (nats per record) of a supported main effect."""
SCORER_TOLERANCE = 1e-3


def history(run: Path) -> list[tuple[int, str, float]]:
    """``(phase_epoch, weights, cover_nll)`` of each validation evaluation, cover phase."""

    document = json.loads((run / "selection-cover.json").read_text())
    return [(int(item["phase_epoch"]), str(item["weights"]), float(item["cover_nll"]))
            for item in document["history"]]


def gate(run: Path, stored: Path) -> tuple[bool, str]:
    """Stop SB0: the rerun control reproduces the stored control's history bit for bit."""

    new, old = history(run), history(stored)
    if len(new) != len(old):
        return False, f"history lengths differ: {len(new)} against {len(old)}"
    for index, (a, b) in enumerate(zip(new, old, strict=True)):
        if a != b:
            return False, f"first difference at evaluation {index}: {a} against {b}"
    return True, f"all {len(new)} validation evaluations are bit-identical"


def paired(values: list[float]) -> dict[str, float]:
    mean = statistics.fmean(values)
    se = statistics.stdev(values) / math.sqrt(len(values))
    return {"mean": mean, "se": se, "ratio": mean / se if se > 0 else math.nan,
            "n": len(values)}


def verdict(effect: dict[str, float], size: float) -> str:
    """(S) mean >= size and > 2 SE; (W) > 2 SE but below size; (H) < -2 SE; (N) otherwise."""

    if effect["mean"] > 2 * effect["se"]:
        return "S" if effect["mean"] >= size else "W"
    if effect["mean"] < -2 * effect["se"]:
        return "H"
    return "N"


def load_scores(out: Path) -> dict[tuple[str, int], dict[str, dict[str, object]]]:
    scores = {}
    for arm in ARMS:
        for seed in SEEDS:
            document = json.loads((out / f"{arm}_s{seed}_class_nll.json").read_text())
            scores[(arm, seed)] = {entry["record_id"]: entry for entry in document["entries"]}
    return scores


def effects(scores, partition: str, quantity: str) -> dict[str, object]:  # type: ignore[no-untyped-def]
    """Main effects and interaction of ``-quantity`` (a log-probability) on one partition."""

    reference = scores[("A00", SEEDS[0])]
    records = sorted(rid for rid, entry in reference.items() if entry["partition"] == partition)
    for key, table in scores.items():
        if sorted(rid for rid, e in table.items() if e["partition"] == partition) != records:
            raise SystemExit(f"{key} was scored on other {partition} records")
    mean = {arm: [statistics.fmean(-float(scores[(arm, seed)][rid][quantity]) for seed in SEEDS)
                  for rid in records] for arm in ARMS}
    m00, m01, m10, m11 = (mean[arm] for arm in ARMS)
    out: dict[str, object] = {"records": len(records),
                              "arm_means": {arm: statistics.fmean(mean[arm]) for arm in ARMS}}
    out["C1"] = paired([(a + b - c - d) / 2 for a, b, c, d in zip(m00, m01, m10, m11,
                                                                     strict=True)])
    out["C2"] = paired([(a + c - b - d) / 2 for a, b, c, d in zip(m00, m01, m10, m11,
                                                                     strict=True)])
    out["interaction"] = paired([(a - b - c + d) / 2 for a, b, c, d in zip(m00, m01, m10, m11,
                                                                            strict=True)])
    return out


def report(out: Path, stored_root: Path | None) -> dict[str, object]:
    scores = load_scores(out)
    result: dict[str, object] = {}
    # Stop SB0 for every control seed (seed 20261030 already stopped the queue if it failed).
    if stored_root is not None:
        result["SB0_controls_bit_identical"] = {
            seed: gate(out / f"A00_s{seed}", stored_root / f"control_s{seed}")[1]
            for seed in SEEDS
        }
    # Stop SB2: on the default store the scorer's mean validation table NLL reproduces the
    # run's own validation cover NLL (the arms trained on the default store only).
    checks = {}
    for arm in ("A00", "A01"):
        for seed in SEEDS:
            own = json.loads((out / f"{arm}_s{seed}" / "after-cover-evaluation.json"
                              ).read_text())["validation"]["cover_nll"]
            scored = statistics.fmean(
                -float(entry["table_log_probability"])
                for entry in scores[(arm, seed)].values() if entry["partition"] == "validation"
            )
            checks[f"{arm}_s{seed}"] = {"run": own, "scorer": scored,
                                        "ok": abs(own - scored) <= SCORER_TOLERANCE}
    result["SB2_scorer"] = checks
    result["test"] = {name: effects(scores, "test", name)
                      for name in ("class_log_mass", "head", "rows_class")}
    result["validation"] = {name: effects(scores, "validation", name)
                            for name in ("class_log_mass", "head", "rows_class")}
    primary = result["test"]["class_log_mass"]  # type: ignore[index]
    result["P_B1_C1"] = {**primary["C1"], "size": SIZE["C1"],
                         "verdict": verdict(primary["C1"], SIZE["C1"])}
    result["P_B2_C2"] = {**primary["C2"], "size": SIZE["C2"],
                         "verdict": verdict(primary["C2"], SIZE["C2"])}
    result["selected_validation_table_nll"] = {
        f"{arm}_s{seed}": json.loads((out / f"{arm}_s{seed}" / "selection-cover.json"
                                      ).read_text())["selected"]
        for arm in ARMS for seed in SEEDS
    }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    stages = parser.add_subparsers(dest="stage", required=True)
    g = stages.add_parser("gate")
    g.add_argument("--run", type=Path, required=True)
    g.add_argument("--stored", type=Path, required=True)
    r = stages.add_parser("report")
    r.add_argument("--out", type=Path, required=True)
    r.add_argument("--stored-root", type=Path, default=None)
    r.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    if args.stage == "gate":
        ok, message = gate(args.run, args.stored)
        print(("passed: " if ok else "FAILED: ") + message)
        sys.exit(0 if ok else 1)
    result = report(args.out, args.stored_root)
    print(json.dumps(result, indent=1, sort_keys=True))
    if args.output is not None:
        with args.output.open("x") as handle:
            json.dump(result, handle, indent=1, sort_keys=True)


if __name__ == "__main__":
    main()
