"""Temperature fit and registered verdict of Phase A (review 2026-11-20).

    python phase_a_report.py fit --unit UNIT_SHARD.json ... --output temperatures.json
    python phase_a_report.py report --unit UNIT_SHARD.json ... \
        --calibrated CAL_SHARD.json ... --evaluation after-cover-evaluation.json \
        --csp-reduced REDUCED.json --csp-primitive PRIMITIVE.json --output summary.json

Every rule below is the one registered in ``artifacts/research_2026-10-30/R1_LOG.md``
("Phase A of the 2026-11-20 review").  Standard library only.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path

K = 20
GRID = [math.exp(math.log(0.1) + index * (math.log(100.0) / 400)) for index in range(401)]


def _log_softmax(item: dict, temperature: float) -> float:  # type: ignore[type-arg]
    logits = [-math.inf if value is None else value / temperature for value in item["logits"]]
    top = max(logits)
    total = top + math.log(math.fsum(math.exp(value - top) for value in logits))
    return min(logits[item["index"]] - total, 0.0)


def _rows(member: dict, temperature: float) -> float:  # type: ignore[type-arg]
    return math.fsum(_log_softmax(item, temperature) for item in member["rows"])


def _lse(values: list[float]) -> float:
    top = max(values)
    return top + math.log(math.fsum(math.exp(value - top) for value in values))


def class_log_mass(entry: dict, nu: float, group: float, rows: float) -> float:  # type: ignore[type-arg]
    members = entry["member_decisions"]
    shared = _log_softmax(members[0]["nu"], nu) + _log_softmax(members[0]["group"], group)
    return shared + _lse([_rows(member, rows) for member in members])


def load_entries(paths: list[Path]) -> list[dict]:  # type: ignore[type-arg]
    entries: list[dict] = []  # type: ignore[type-arg]
    checkpoints = set()
    for path in paths:
        payload = json.loads(path.read_text())
        checkpoints.add(payload["checkpoint_sha256"])
        entries.extend(payload["entries"])
    if len(checkpoints) != 1:
        raise SystemExit(f"shards disagree on the checkpoint: {sorted(checkpoints)}")
    keys = [(entry["partition"], entry["record_id"]) for entry in entries]
    if len(keys) != len(set(keys)):
        raise SystemExit("a record appears in two shards")
    return entries


def fit(entries: list[dict]) -> dict[str, object]:  # type: ignore[type-arg]
    validation = [entry for entry in entries if entry["partition"] == "validation"]
    if not validation:
        raise SystemExit("the temperature fit needs the validation records")

    def nll(factor: str, temperature: float) -> float:
        total = 0.0
        for entry in validation:
            members = entry["member_decisions"]
            if factor == "rows":
                total -= _lse([_rows(member, temperature) for member in members])
            else:
                total -= _log_softmax(members[0][factor], temperature)
        return total / len(validation)

    result: dict[str, object] = {}
    report = {}
    for factor in ("nu", "group", "rows"):
        values = [nll(factor, temperature) for temperature in GRID]
        best = min(range(len(GRID)), key=lambda index: (values[index], index))
        result[factor] = GRID[best]
        report[factor] = {"fitted": GRID[best], "nll_fitted": values[best],
                          "nll_unit": nll(factor, 1.0)}
    return {"temperatures": result, "validation_class_nll_per_factor": report,
            "records": len(validation)}


def _poisson_binomial(probabilities: list[float]) -> list[float]:
    pmf = [1.0]
    for p in probabilities:
        nxt = [0.0] * (len(pmf) + 1)
        for count, mass in enumerate(pmf):
            nxt[count] += mass * (1.0 - p)
            nxt[count + 1] += mass * p
        pmf = nxt
    return pmf


def _consistency(probabilities: list[float], observed: int) -> dict[str, object]:
    pmf = _poisson_binomial(probabilities)
    lower = math.fsum(pmf[: observed + 1])
    upper = math.fsum(pmf[observed:])
    cdf, low, high = 0.0, None, None
    for count, mass in enumerate(pmf):
        cdf += mass
        if low is None and cdf >= 0.025:
            low = count
        if high is None and cdf >= 0.975:
            high = count
    return {"expected": math.fsum(probabilities), "observed": observed,
            "central_95": [low, high], "two_sided_p": min(1.0, 2.0 * min(lower, upper))}


def _mean_se(values: list[float]) -> dict[str, float]:
    mean = statistics.fmean(values)
    se = statistics.stdev(values) / math.sqrt(len(values)) if len(values) > 1 else math.nan
    return {"mean": mean, "se": se, "n": len(values)}


def recall(entries: list[dict], name: str) -> dict[str, object]:  # type: ignore[type-arg]
    out: dict[str, object] = {}
    for k in (1, 5, 10, 20):
        top = [1.0 if (entry[f"top_{name}"]["certified"]
                       and entry[f"top_{name}"]["target_rank"] is not None
                       and entry[f"top_{name}"]["target_rank"] <= k) else 0.0
               for entry in entries]
        iid = [1.0 - (1.0 - math.exp(entry[f"top_{name}"]["class_log_mass"])) ** k
               for entry in entries]
        table = [1.0 - (1.0 - math.exp(entry["stored"]["total"])) ** k for entry in entries]
        out[f"K={k}"] = {"top_k_class": statistics.fmean(top),
                         "iid_class": statistics.fmean(iid),
                         "iid_table_unit_temperature": statistics.fmean(table)}
    return out


def report(args: argparse.Namespace) -> dict[str, object]:
    unit = load_entries(args.unit)
    calibrated = {(e["partition"], e["record_id"]): e for e in load_entries(args.calibrated)}
    evaluation = json.loads(args.evaluation.read_text())
    reduced = json.loads(args.csp_reduced.read_text())["cases"]
    primitive = json.loads(args.csp_primitive.read_text())["cases"]
    for entry in unit:
        entry["top_calibrated"] = calibrated[(entry["partition"], entry["record_id"])][
            "top_calibrated"]
    by = {name: [e for e in unit if e["partition"] == name] for name in ("validation", "test")}
    stops: dict[str, object] = {}

    # S1: the teacher-forced stored NLL reproduces the runner's validation cover NLL.
    validation_nll = -statistics.fmean(e["stored"]["total"] for e in by["validation"])
    runner = evaluation["validation"]["cover_nll"]
    stops["S1_validation_cover_nll"] = {"computed": validation_nll, "runner": runner,
                                       "pass": abs(validation_nll - runner) <= 1e-3}
    # S2: every search certified.
    uncertified = [(e["partition"], e["record_id"], name) for e in unit
                   for name in ("unit", "calibrated") if not e[f"top_{name}"]["certified"]]
    stops["S2_all_certified"] = {"uncertified": uncertified, "pass": not uncertified}
    # S3: the stored CSP runs' target-table counts against the exact selector law.
    # Shards interleave records; align the test entries to the CSP results by record id.
    test_by_id = {e["record_id"]: e for e in by["test"]}
    order = [case["record_id"] for case in reduced]
    if set(order) != set(test_by_id) or len(order) != len(test_by_id) or [
            case["record_id"] for case in primitive] != order:
        raise SystemExit("the CSP results list other test records")
    test = [test_by_id[record_id] for record_id in order]
    by["test"] = test
    s3 = {}
    for track, cases, field in (("reduced", reduced, "total"),
                                ("primitive", primitive, "primitive")):
        probabilities = [
            1.0 - (1.0 - math.exp(e["stored"]["total"] if field == "total"
                                  else e["stored_primitive_track"])) ** K
            for e in test
        ]
        observed = sum(case["target_table_valid"] > 0 for case in cases)
        s3[track] = _consistency(probabilities, observed)
        s3[track]["pass"] = s3[track]["two_sided_p"] >= 0.05
    stops["S3_csp_consistency"] = s3

    predictions: dict[str, object] = {}
    # P-A1: share of the target class's mass on non-stored members.
    for name in ("validation", "test"):
        multi = [e for e in by[name] if e["class_size"] > 1]
        shares = [1.0 - math.exp(e["stored"]["total"] - e["class_log_mass"]) for e in multi]
        penalties = [e["class_log_mass"] - e["stored"]["total"] for e in multi]
        predictions[f"P-A1_{name}"] = {
            "records_with_alternatives": len(multi), "records": len(by[name]),
            "mean_nonstored_share": statistics.fmean(shares) if shares else None,
            "median_nonstored_share": statistics.median(shares) if shares else None,
            "mean_label_penalty_nats": statistics.fmean(penalties) if penalties else None,
        }
    share = predictions["P-A1_test"]["mean_nonstored_share"]  # type: ignore[index]
    predictions["P-A1_decision"] = (
        "substantial" if share is not None and share >= 0.20
        else "minor" if share is not None and share < 0.05 else "moderate")
    # P-A2: exact top-20 class recall against i.i.d. class recall, unit temperature, test.
    differences = [
        (1.0 if e["top_unit"]["certified"] and e["top_unit"]["target_rank"] is not None
         else 0.0) - (1.0 - (1.0 - math.exp(e["class_log_mass"])) ** K)
        for e in test
    ]
    a2 = _mean_se(differences)
    a2["pass"] = a2["mean"] >= 0.05 and a2["mean"] > 2.0 * a2["se"]
    predictions["P-A2_top20_minus_iid_test"] = a2
    # P-A3: calibrated class NLL below the unit one on test (paired).
    deltas = [e["class_log_mass"] - e["top_calibrated"]["class_log_mass"] for e in test]
    a3 = _mean_se(deltas)
    a3["pass"] = a3["mean"] < 0.0 and -a3["mean"] > 2.0 * a3["se"]
    predictions["P-A3_calibrated_minus_unit_class_nll_test"] = a3

    reported: dict[str, object] = {}
    for name in ("validation", "test"):
        for temperature in ("unit", "calibrated"):
            entries = by[name]
            reported[f"recall_{name}_{temperature}"] = recall(entries, temperature)
            s = json.loads(args.unit[0].read_text())["oracle_success"]
            alloc = [1.0 - (1.0 - s) ** e[f"top_{temperature}"]["target_attempts"]
                     if e[f"top_{temperature}"]["certified"] else 0.0 for e in entries]
            iid = [1.0 - (1.0 - s * math.exp(e[f"top_{temperature}"]["class_log_mass"])) ** K
                   for e in entries]
            reported[f"match_proxy_{name}_{temperature}"] = {
                "greedy_allocation": statistics.fmean(alloc), "iid": statistics.fmean(iid),
                "success_rate": s}
            reported[f"covers_examined_{name}_{temperature}"] = {
                "median": statistics.median(e[f"top_{temperature}"]["covers_examined"]
                                            for e in entries),
                "max": max(e[f"top_{temperature}"]["covers_examined"] for e in entries)}
    reported["class_size_distribution"] = {
        name: {str(size): sum(e["class_size"] == size for e in by[name])
               for size in sorted({e["class_size"] for e in by[name]})}
        for name in ("validation", "test")}
    return {"stops": stops, "predictions": predictions, "reported": reported}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    fit_parser = sub.add_parser("fit")
    fit_parser.add_argument("--unit", type=Path, nargs="+", required=True)
    fit_parser.add_argument("--output", type=Path, required=True)
    report_parser = sub.add_parser("report")
    report_parser.add_argument("--unit", type=Path, nargs="+", required=True)
    report_parser.add_argument("--calibrated", type=Path, nargs="+", required=True)
    report_parser.add_argument("--evaluation", type=Path, required=True)
    report_parser.add_argument("--csp-reduced", type=Path, required=True)
    report_parser.add_argument("--csp-primitive", type=Path, required=True)
    report_parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit(f"{args.output} exists; results are never overwritten")
    if args.command == "fit":
        result = fit(load_entries(args.unit))
        payload: object = result["temperatures"]
        print(json.dumps(result, indent=1))
    else:
        payload = report(args)
        print(json.dumps(payload, indent=1))
    with args.output.open("x") as handle:
        json.dump(payload, handle, indent=1, sort_keys=True)


if __name__ == "__main__":
    main()
