"""Analogue cover-class coverage (review 2026-12-06, section 5.2; CPU, no model).

For every validation and test record of a run, the nearest training records with the
same reduced-count pattern (for example 1:1:2) and the same number of formula units per
primitive cell ``m = nu / I_g`` propose cover classes: each analogue's Wyckoff table
with its species substituted onto the query's species (the bijection of least chemical
distance that preserves counts), canonicalized under the proper normalizer exactly as
the selector's classes are (``cover_classes.canonical_table``).  The target is covered
at ``k`` when its class key ``(nu, group, canonical table)`` is among the first ``k``
distinct proposals.

Two orders of the proposals, both fixed before any result was read:
  nearest  distinct keys in order of the nearest analogue that proposes them
  vote     keys by kernel vote sum_j exp(-d_j / h), h = 1 (ties: nearest first)

Chemical distance between elements: |column difference| + 0.5 |period difference| in
the 32-column periodic table (``elements.periodic_coordinates``), summed over the
bijection; the record distance is its minimum over count-preserving bijections.

On the test partition, with ``--stage1`` (the merged arm-G stage-1 result), the union
with the selector is also reported: covered by the analogues at k, or the target table
tried in stage 1 (``target_table_valid > 0``).  Test numbers are descriptive: every
choice here is fixed in advance and nothing is fitted.
"""

from __future__ import annotations

import argparse
import collections
import itertools
import json
import math
import time
from pathlib import Path

CENTRING = {"P": 1, "A": 2, "B": 2, "C": 2, "I": 2, "F": 4, "R": 3}
KS = (1, 5, 10, 20)


def centring_index(symbol: str) -> int:
    return CENTRING[symbol[0]]


def main() -> None:
    from crystalatlas.cover_classes import row_permutations, table_from_orbits, table_image
    from crystalatlas.dataset_storage import DatasetStore
    from crystalatlas.elements import periodic_coordinates
    from crystalatlas.full_catalogue import build_full_catalogue

    parser = argparse.ArgumentParser()
    parser.add_argument("--store", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True, help="training run (partitions)")
    parser.add_argument("--stage1", type=Path, default=None)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=None, help="records per partition")
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit(f"{args.output} exists; results are never overwritten")
    started = time.perf_counter()
    partitions = json.loads((args.run / "training-contract.json").read_text())["partitions"]
    catalogue = build_full_catalogue()
    print(f"[{time.perf_counter() - started:7.1f} s] catalogue built", flush=True)
    store = DatasetStore.open(args.store)

    permutations: dict[str, object] = {}
    canonical_cache: dict[tuple[object, ...], object] = {}

    def canonical(group: str, table):  # type: ignore[no-untyped-def]
        """``cover_classes.canonical_table`` with the row permutations cached per group:
        the smallest member of the proper-normalizer class in tuple order."""

        key = (group, table)
        if key not in canonical_cache:
            if group not in permutations:
                permutations[group] = row_permutations(catalogue.get(group))
            canonical_cache[key] = min(table_image(p, table) for p in permutations[group])
        return canonical_cache[key]

    coordinates: dict[int, tuple[int, int]] = {}

    def element_distance(a: int, b: int) -> float:
        for z in (a, b):
            if z not in coordinates:
                p = periodic_coordinates(z)
                coordinates[z] = (p.period, p.column)
        (p1, c1), (p2, c2) = coordinates[a], coordinates[b]
        return abs(c1 - c2) + 0.5 * abs(p1 - p2)

    def entry(record_id: str, with_key: bool = True) -> dict[str, object]:
        record = store[record_id]
        setting = catalogue.get(record.space_group)
        counts = tuple(int(c) for c in record.composition_coefficients)
        species = tuple(int(z) for z in record.atomic_numbers)
        table = table_from_orbits(
            setting, ((orbit.wyckoff_label, orbit.atomic_number) for orbit in record.orbits)
        )
        index = centring_index(setting.key if hasattr(setting, "key") else record.space_group)
        return {
            "id": record_id,
            "group": record.space_group,
            "nu": int(record.nu),
            "nu_divisible": int(record.nu) % index == 0,
            "m": int(record.nu) / index,
            "species": species,
            "counts": counts,
            "pattern": tuple(sorted(counts)),
            "table": table,
            "key": (int(record.nu), record.space_group, canonical(record.space_group, table))
            if with_key else None,
        }

    def load(partition: str, with_key: bool = True) -> list[dict[str, object]]:
        ids = sorted(partitions[partition])[: args.limit]
        values = [entry(record_id, with_key) for record_id in ids]
        print(f"[{time.perf_counter() - started:7.1f} s] {partition}: {len(values)} records",
              flush=True)
        return values

    from crystalatlas.cover_classes import canonical_table

    check = load("validation")[:20]
    for item in check:  # the cached class key equals the library's, record by record
        setting = catalogue.get(item["group"])
        if item["key"][2] != canonical_table(setting, item["table"]):
            raise SystemExit(f"cached canonical table differs on {item['id']}")
    print(f"cached class keys equal canonical_table on {len(check)} records", flush=True)
    train = load("train", with_key=False)
    divisible = sum(item["nu_divisible"] for item in train) / len(train)
    print(f"nu divisible by the centring index on train: {divisible:.4f}", flush=True)
    index: dict[tuple[object, ...], list[dict[str, object]]] = collections.defaultdict(list)
    for item in train:
        index[(item["pattern"], item["m"])].append(item)

    def substituted_key(analogue: dict[str, object], mapping: dict[int, int]) -> tuple[object, ...]:
        table = tuple(sorted((row, mapping[z], count) for row, z, count in analogue["table"]))
        return (analogue["nu"], analogue["group"], canonical(analogue["group"], table))

    def best_mapping(query: dict[str, object], analogue: dict[str, object]):  # type: ignore[no-untyped-def]
        best, best_map = math.inf, None
        pairs = list(zip(analogue["species"], analogue["counts"], strict=True))
        for permutation in itertools.permutations(zip(query["species"], query["counts"], strict=True)):
            if any(a[1] != q[1] for a, q in zip(pairs, permutation, strict=True)):
                continue
            distance = sum(element_distance(a[0], q[0]) for a, q in zip(pairs, permutation, strict=True))
            if distance < best:
                best, best_map = distance, {a[0]: q[0] for a, q in zip(pairs, permutation, strict=True)}
        return best, best_map

    def proposals(query: dict[str, object]) -> dict[str, list[tuple[object, ...]]]:
        scored = []
        for analogue in index.get((query["pattern"], query["m"]), ()):
            distance, mapping = best_mapping(query, analogue)
            if mapping is not None:
                scored.append((distance, analogue["id"], substituted_key(analogue, mapping)))
        scored.sort(key=lambda item: (item[0], item[1]))
        nearest: list[tuple[object, ...]] = []
        votes: dict[tuple[object, ...], float] = {}
        first: dict[tuple[object, ...], int] = {}
        for rank, (distance, _, key) in enumerate(scored):
            if key not in first:
                first[key] = rank
                nearest.append(key)
            votes[key] = votes.get(key, 0.0) + math.exp(-distance)
        vote = sorted(votes, key=lambda key: (-votes[key], first[key]))
        return {"nearest": nearest[: max(KS)], "vote": vote[: max(KS)], "analogues": len(scored)}

    stage1 = {}
    if args.stage1 is not None:
        for case in json.loads(args.stage1.read_text())["cases"]:
            stage1[case["record_id"]] = (case.get("target_table_valid") or 0) > 0

    summary: dict[str, object] = {}
    for partition in ("validation", "test"):
        records = load(partition)
        hits = {order: collections.Counter() for order in ("nearest", "vote")}
        union = collections.Counter()
        no_analogue = 0
        for item in records:
            result = proposals(item)
            no_analogue += result["analogues"] == 0
            for order in ("nearest", "vote"):
                keys = result[order]
                for k in KS:
                    hits[order][k] += item["key"] in keys[:k]
            if partition == "test" and stage1:
                tried = stage1.get(item["id"], False)
                union["selector"] += tried
                for k in KS:
                    union[k] += tried or item["key"] in result["vote"][:k]
        n = len(records)
        summary[partition] = {
            "records": n,
            "no_analogue": no_analogue,
            **{order: {str(k): hits[order][k] / n for k in KS} for order in hits},
            **({"union_with_stage1_vote": {"selector_alone": union["selector"] / n,
                                           **{str(k): union[k] / n for k in KS}}}
               if partition == "test" and stage1 else {}),
        }
        print(json.dumps({partition: summary[partition]}), flush=True)
    summary["nu_divisible_train"] = divisible
    summary["seconds"] = round(time.perf_counter() - started, 1)
    with args.output.open("x") as handle:
        json.dump(summary, handle, indent=2)
        handle.write("\n")


if __name__ == "__main__":
    main()
