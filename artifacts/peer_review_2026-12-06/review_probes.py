"""Probes for the 2026-12-06 review (CPU, seconds; no model is loaded).

Usage:
    PYTHONPATH=src .venv/bin/python artifacts/peer_review_2026-12-06/review_probes.py \
        --scores DIR --mp20 data/benchmarks/mp20-cdvae-f857f598

DIR holds the stage-1 files of crystalatlas-mp20eval-20261129/scores:
stage1_arm-G.json (merged harness result) and stage1_arm-G.pymatgen-mac.json.

P1  miss decomposition (certified matcher): selector miss / geometry miss / match
P2  the same by primitive atom count and by number of elements
P3  selector calibration: predicted mass of the tried classes against the observed
    rate at which the target table was tried
P4  target space group against the benchmark's own label (spglib 2.7 symbols)
P5  pymatgen RMS of matched attempts by primitive atom count
P6  template retrieval baselines from train.csv: anonymous-formula space-group prior and
    nearest-chemistry retrieval (2 000 test rows, seed 0)
"""

from __future__ import annotations

import argparse
import collections
import csv
import itertools
import json
import math
import random
import re
import statistics
from pathlib import Path

csv.field_size_limit(10**9)
SIZE_BINS = ("1-4", "5-8", "9-12", "13-16", "17-20")


def size_bin(n: int) -> str:
    return "1-4" if n <= 4 else "5-8" if n <= 8 else "9-12" if n <= 12 else "13-16" if n <= 16 else "17-20"


def outcome(case: dict) -> str:
    tried = (case.get("target_table_valid") or 0) > 0
    return "match" if case["match_count"] > 0 else ("geometry" if tried else "selector")


def p1_p2(cases: list[dict]) -> None:
    total = collections.Counter(outcome(c) for c in cases)
    n = len(cases)
    print("P1", {k: round(v / n, 4) for k, v in total.items()}, "cases", n)
    attempts = sum(c.get("target_table_valid") or 0 for c in cases)
    ok = sum(c.get("target_table_matches") or 0 for c in cases)
    print("P1 per-attempt match on the target table", round(ok / attempts, 4))
    off = sum(1 for c in cases if c["match_count"] > 0 and not (c.get("target_table_matches") or 0))
    print("P1 matched only on other tables", off)
    for name, key in (("primitive atoms", lambda c: size_bin(c["primitive_atom_count"])),
                      ("elements", lambda c: len(c["composition"]))):
        table = collections.defaultdict(collections.Counter)
        for c in cases:
            table[key(c)][outcome(c)] += 1
        for k in sorted(table, key=str):
            v = table[k]
            m = sum(v.values())
            print(f"P2 {name} {k}: n={m} " + " ".join(f"{o}={v[o] / m:.3f}" for o in ("match", "selector", "geometry")))


def p3(cases: list[dict]) -> None:
    bins = collections.defaultdict(lambda: [0, 0, 0.0])
    for c in cases:
        a = c["allocation"]
        mass = sum(math.exp(lm) for lm, k in zip(a["class_log_masses"], a["attempts_per_class"]) if k > 0)
        b = bins[min(int(mass * 10), 9)]
        b[0] += 1
        b[1] += (c.get("target_table_valid") or 0) > 0
        b[2] += mass
    for k in sorted(bins):
        n, t, s = bins[k]
        print(f"P3 bin {k / 10:.1f}: n={n} predicted={s / n:.3f} observed={t / n:.3f}")
    tops = [math.exp(c["allocation"]["class_log_masses"][0]) for c in cases]
    print("P3 median top-class mass", round(statistics.median(tops), 4))


def p4_p5(rows: list[dict], cases: dict[str, dict], reference: dict[str, int]) -> None:
    import spglib

    number = {}
    for hall in range(1, 531):
        t = spglib.get_spacegroup_type(hall)
        number.setdefault(t.international_short, t.number)
    labels = collections.defaultdict(lambda: [0, 0])
    rms = collections.defaultdict(list)
    for r in rows:
        if not r["present"]:
            continue
        col = r["columns"]
        values = [x for x, ok in zip(col["pymatgen"], col["cdvae_valid"]) if x is not None and ok]
        ours, theirs = number[r["space_group"]], reference[r["label"]]
        key = "same" if ours == theirs else ("lower" if ours < theirs else "higher")
        labels[key][0] += 1
        labels[key][1] += bool(values)
        rms[size_bin(cases[r["record_id"]]["primitive_atom_count"])].extend(values)
    print("P4", {k: (v[0], round(v[1] / v[0], 3)) for k, v in labels.items()})
    for b in SIZE_BINS:
        v = sorted(rms[b])
        print(f"P5 {b}: matched attempts {len(v)} median {statistics.median(v):.4f} "
              f"P90 {v[int(0.9 * len(v))]:.4f}")


def p6(mp20: Path) -> None:
    from crystalatlas.elements import atomic_number, periodic_coordinates

    train = list(csv.DictReader(open(mp20 / "train.csv")))
    test = list(csv.DictReader(open(mp20 / "test.csv")))

    def composition(formula: str) -> dict[str, int]:
        counts = collections.Counter()
        for element, k in re.findall(r"([A-Z][a-z]?)(\d*)", formula):
            counts[element] += int(k or 1)
        g = 0
        for v in counts.values():
            g = math.gcd(g, v)
        return {e: v // g for e, v in counts.items()}

    def pattern(c: dict[str, int]) -> tuple[int, ...]:
        return tuple(sorted(c.values()))

    prior = collections.defaultdict(collections.Counter)
    index = collections.defaultdict(list)
    for r in train:
        c = composition(r["pretty_formula"])
        prior[pattern(c)][int(r["spacegroup.number"])] += 1
        index[pattern(c)].append((c, int(r["spacegroup.number"])))
    top1 = top5 = 0
    for r in test:
        counts = prior.get(pattern(composition(r["pretty_formula"])))
        if counts:
            ranked = [s for s, _ in counts.most_common(5)]
            top1 += ranked[0] == int(r["spacegroup.number"])
            top5 += int(r["spacegroup.number"]) in ranked
    print(f"P6 anonymous-formula prior: top1 {top1 / len(test):.4f} top5 {top5 / len(test):.4f}")

    coords: dict[str, tuple[int, int]] = {}

    def distance(a: str, b: str) -> float:
        for e in (a, b):
            if e not in coords:
                p = periodic_coordinates(atomic_number(e))
                coords[e] = (p.period, p.column)
        (p1, c1), (p2, c2) = coords[a], coords[b]
        return abs(c1 - c2) + 0.5 * abs(p1 - p2)

    def chemical_distance(a: dict[str, int], b: dict[str, int]) -> float:
        left = sorted(a.items(), key=lambda x: x[1])
        best = math.inf
        for perm in itertools.permutations(b.items()):
            if all(x[1] == y[1] for x, y in zip(left, perm)):
                best = min(best, sum(distance(x[0], y[0]) for x, y in zip(left, perm)))
        return best

    random.seed(0)
    sample = random.sample(test, 2000)
    top1 = top5 = 0
    for r in sample:
        c = composition(r["pretty_formula"])
        ranked: list[int] = []
        for _, s in sorted((chemical_distance(c, c2), s) for c2, s in index.get(pattern(c), [])):
            if s not in ranked:
                ranked.append(s)
        top1 += bool(ranked) and ranked[0] == int(r["spacegroup.number"])
        top5 += int(r["spacegroup.number"]) in ranked[:5]
    print(f"P6 nearest-chemistry retrieval (2000 rows): top1 {top1 / 2000:.4f} top5 {top5 / 2000:.4f}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scores", type=Path, required=True)
    parser.add_argument("--mp20", type=Path, required=True)
    args = parser.parse_args()
    cases = json.loads((args.scores / "stage1_arm-G.json").read_text())["cases"]
    p1_p2(cases)
    p3(cases)
    rows = json.loads((args.scores / "stage1_arm-G.pymatgen-mac.json").read_text())["rows"]["primitive-count"]
    reference = {r["material_id"]: int(r["spacegroup.number"]) for r in csv.DictReader(open(args.mp20 / "test.csv"))}
    p4_p5(rows, {c["record_id"]: c for c in cases}, reference)
    p6(args.mp20)


if __name__ == "__main__":
    main()
