"""Phase A follow-up (review 2026-11-20, M6): CSP of exact top-20 class allocation vs i.i.d.

Registered in ``artifacts/research_2026-10-30/R1_LOG.md`` ("Phase A: CSP of the top-20 class
allocation") before any of its numbers on the validation records was computed.

Stage ``classes`` (CPU, sharded, no random number).  For every record of the partition, the
exact top-20 proper-normalizer classes of the run-2 selector (``top_cover_classes``,
certified), every member with its exact log-probability, and the greedy allocation of 20
attempts at the oracle-cover rate s = 0.443.  Each record is checked against the selector
part's stored ``top_unit`` (same 20 class masses within 1e-9, same allocation, same target
rank)::

    PYTHONPATH=src python csp_allocation.py classes --run RUN --store STORE \
        --selector-results unit_shard0.json unit_shard1.json unit_shard2.json \
        --output classes_shard0.json --shard 0 --shards 3

Stage ``csp`` (GPU, one job).  Replicates r = 0, 1, 2 with protocol seeds 20261530 + r.  For
every record and replicate, two arms of 20 attempts share the request seed
``case_seed(20261530 + r, record_id)``:

* ``iid``: the standard protocol, covers drawn i.i.d. from the selector (``evaluate_case``);
* ``top20``: attempt j is spent on class ``plan[j]`` of the greedy allocation (classes in
  rank order, class i repeated k_i times); its member is drawn from
  pi(member | class) = pi(member) / pi(class) with the attempt's own cover stream
  (``SeedSequence(seed).spawn(20)[j].generate_state(4)[2]`` seeds a PCG64 generator), and
  its geometry comes from the attempt's own geometry stream (``sample_given_covers``).

The within-class law is the i.i.d. arm's, so the arms differ only in how attempts are spread
over classes.  MAP is skipped in both arms (``select_map=False``); consensus is kept.  The
i.i.d. covers are replayed from their streams to label every attempt by class.  Cases are
appended to ``OUTPUT.jsonl`` (``--resume`` continues it); a file ``STOP`` next to the output
stops the job between cases::

    CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONPATH=src python csp_allocation.py csp \
        --run RUN --store STORE --source-fingerprint ... --build-fingerprint ... \
        --storage-fingerprint ... --certification-fingerprint ... --certification RECEIPT \
        --classes classes_shard0.json classes_shard1.json classes_shard2.json \
        --output csp_allocation.json

Stage ``report`` (standard library only): the stops, the registered predictions and the
reported numbers::

    python csp_allocation.py report --input csp_allocation.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
import sys
import time
from collections.abc import Sequence
from pathlib import Path

REPOSITORY = Path(__file__).resolve().parents[3]
K = 20
ORACLE_SUCCESS = 0.443
CLASS_SIZE_BOUND = 24
PROTOCOL_SEED = 20261530
REPLICATES = 3
MASS_TOLERANCE = 1e-9
SCHEMA = "crystalatlas.review-2026-11-20.csp-allocation.v1"
STARTED = time.perf_counter()


def progress(message: str) -> None:
    print(f"[{time.perf_counter() - STARTED:8.1f} s] {message}", file=sys.stderr, flush=True)


def attempt_plan(allocation: Sequence[int]) -> tuple[int, ...]:
    """Class index of every attempt: classes in rank order, class i repeated k_i times."""

    if any(isinstance(k, bool) or not isinstance(k, int) or k < 0 for k in allocation):
        raise ValueError("an allocation holds nonnegative integers")
    return tuple(index for index, count in enumerate(allocation) for _ in range(count))


def member_probabilities(log_probabilities: Sequence[float]) -> list[float]:
    """pi(member | class) = exp(lp_i - max) / sum_j exp(lp_j - max)."""

    top = max(log_probabilities)
    weights = [math.exp(value - top) for value in log_probabilities]
    total = math.fsum(weights)
    return [weight / total for weight in weights]


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _key_json(key) -> list[object]:  # type: ignore[no-untyped-def]
    nu, space_group, table = key
    return [int(nu), str(space_group), [[int(r), int(z), int(n)] for r, z, n in table]]


# ---------------------------------------------------------------------------------------
# Stage ``classes``
# ---------------------------------------------------------------------------------------


def class_entry(sampler, composition, target) -> dict[str, object]:  # type: ignore[no-untyped-def]
    """Exact top-K classes, every member, the allocation and the target's rank (JSON-ready)."""

    from crystalatlas.nn.cover_search import allocate_attempts, class_key, top_cover_classes

    result = top_cover_classes(sampler, composition, K, class_size_bound=CLASS_SIZE_BOUND)
    keys = [class_key(sampler, item.canonical) for item in result.classes]
    target_key = class_key(sampler, target)
    rank = keys.index(target_key) + 1 if target_key in keys else None
    allocation = list(allocate_attempts([item.log_mass for item in result.classes],
                                        ORACLE_SUCCESS, K))
    return {
        "composition": [[int(z), int(c)] for z, c in composition.counts],
        "target_class_key": _key_json(target_key),
        "target_rank": rank,
        "certified": result.certified,
        "covers_examined": result.covers_examined,
        "allocation": allocation,
        "classes": [
            {
                "key": _key_json(key),
                "log_mass": item.log_mass,
                "attempts": attempts,
                "members": [
                    {
                        "nu": int(member.nu),
                        "space_group": str(member.space_group),
                        "orbits": [[orbit.wyckoff_label, int(orbit.atomic_number)]
                                   for orbit in member.orbits],
                        "log_probability": value,
                    }
                    for member, value in zip(
                        item.members, item.member_log_probabilities, strict=True
                    )
                ],
            }
            for key, item, attempts in zip(keys, result.classes, allocation, strict=True)
        ],
    }


def consistency(entry: dict[str, object], reference: dict[str, object]) -> dict[str, object]:
    """Stop SC1 for one record: the selector part's masses, allocation and rank, again."""

    masses = [item["log_mass"] for item in entry["classes"]]  # type: ignore[union-attr,index]
    stored = reference["log_masses"]
    same_length = len(stored) == len(masses)  # type: ignore[arg-type]
    difference = max(abs(a - b) for a, b in zip(masses, stored, strict=True)) if (  # type: ignore[call-overload]
        same_length) else None
    check: dict[str, object] = {
        "stored": True,
        "max_abs_log_mass_difference": difference,
        "allocation_equal": reference["allocation"] == entry["allocation"],
        "rank_equal": reference["target_rank"] == entry["target_rank"],
    }
    check["consistent"] = bool(
        difference is not None and difference <= MASS_TOLERANCE
        and check["allocation_equal"] and check["rank_equal"]
    )
    return check


def stage_classes(args: argparse.Namespace) -> None:
    sys.path.insert(0, str(REPOSITORY / "scripts"))
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import torch
    from selector_phase_a import load, target_cover

    from crystalatlas.dataset_storage import DatasetStore

    if args.output.exists():
        raise SystemExit(f"{args.output} exists; results are never overwritten")
    if not 0 <= args.shard < args.shards:
        raise SystemExit("need 0 <= shard < shards")
    torch.set_num_threads(1)
    torch.set_grad_enabled(False)
    stored: dict[str, dict[str, object]] = {}
    for path in args.selector_results or ():
        for entry in json.loads(path.read_text())["entries"]:
            stored[entry["record_id"]] = entry["top_unit"]
    contract, sampler, checkpoint = load(args.run, args.label)
    store = DatasetStore.open(args.store)
    records = sorted(contract["partitions"][args.partition])[: args.limit]  # as the csp stage
    mine = records[args.shard :: args.shards]
    entries = []
    for index, record_id in enumerate(mine):
        composition, target = target_cover(store[record_id])
        started = time.perf_counter()
        entry = {"record_id": record_id, **class_entry(sampler, composition, target)}
        entry["check"] = (consistency(entry, stored[record_id]) if record_id in stored
                          else {"stored": False})
        entry["seconds"] = round(time.perf_counter() - started, 3)
        entries.append(entry)
        progress(f"{args.partition} {index + 1}/{len(mine)} certified={entry['certified']} "
                 f"consistent={entry['check'].get('consistent')}")
    output = {
        "schema": SCHEMA + ".classes",
        "partition": args.partition,
        "checkpoint_label": args.label,
        "checkpoint_sha256": checkpoint,
        "k": K, "oracle_success": ORACLE_SUCCESS, "class_size_bound": CLASS_SIZE_BOUND,
        "shard": args.shard, "shards": args.shards,
        "entries": entries,
    }
    with args.output.open("x") as handle:
        json.dump(output, handle, indent=1, sort_keys=True)
    progress(f"wrote {args.output}")


# ---------------------------------------------------------------------------------------
# Stage ``csp``
# ---------------------------------------------------------------------------------------


def _allocated_covers(sampler, composition, entry, seed: int, device):  # type: ignore[no-untyped-def]
    """Cover records of the ``top20`` arm, with each attempt's class rank and member index."""

    import numpy as np

    from crystalatlas.geometry import ContinuousCover, OrbitType

    plan = attempt_plan(entry["allocation"])
    if len(plan) != K:
        raise SystemExit(f"{entry['record_id']}: the allocation does not spend {K} attempts")
    samples, ranks, members = [], [], []
    for child, index in zip(np.random.SeedSequence(seed).spawn(K), plan, strict=True):
        stream = int(child.generate_state(4, dtype=np.uint64)[2])
        listed = entry["classes"][index]["members"]
        weights = member_probabilities([item["log_probability"] for item in listed])
        chosen = int(np.random.Generator(np.random.PCG64(stream)).choice(len(listed),
                                                                          p=weights))
        item = listed[chosen]
        cover = ContinuousCover(
            int(item["nu"]), item["space_group"], composition,
            tuple(OrbitType(label, int(z)) for label, z in item["orbits"]),
        )
        samples.append(sampler.cover_sample(composition, cover, device=device))
        ranks.append(index + 1)
        members.append(chosen)
    return samples, ranks, members


def _replayed_classes(generator, composition, seed: int, device, key_rank, target_key):  # type: ignore[no-untyped-def]
    """Class rank (0 outside the top 20) and target-class flag of every i.i.d. attempt."""

    import numpy as np
    from csp_evaluation_v7 import table_key

    from crystalatlas.nn.cover_search import class_key

    sampler = generator._cover_sampler
    tables, ranks, in_target = [], [], []
    for child in np.random.SeedSequence(seed).spawn(K):
        stream = int(child.generate_state(4, dtype=np.uint64)[2])
        cover = sampler.sample(
            composition, generator=generator._torch_generator(stream, device), device=device
        ).cover
        key = json.dumps(_key_json(class_key(sampler, cover)))
        tables.append(table_key(cover))
        ranks.append(key_rank.get(key, 0))
        in_target.append(key == target_key)
    return tables, ranks, in_target


def stage_csp(args: argparse.Namespace) -> None:
    sys.path.insert(0, str(REPOSITORY / "scripts"))
    import torch
    import train_research_v7 as runner
    from csp_evaluation_v7 import case_seed, collect_targets, evaluate_case, table_key
    from evaluate_csp_research_v7 import (
        code_fingerprint,
        configure_torch,
        load_run,
        open_research_store,
        partition_record_ids,
    )

    from crystalatlas.composition import Composition
    from crystalatlas.trainer import TrainingPhase
    from crystalatlas.training_data import StoredTrainingDataset

    if args.output.exists():
        raise SystemExit(f"{args.output} exists; results are never overwritten")
    classes: dict[str, dict[str, object]] = {}
    for path in args.classes:
        document = json.loads(path.read_text())
        if document["partition"] != args.partition:
            raise SystemExit(f"{path} lists another partition")
        for entry in document["entries"]:
            classes[entry["record_id"]] = entry
    device = configure_torch(args.device, args.cpu_threads, PROTOCOL_SEED)
    loaded = load_run(
        args.run, args.checkpoint_label, certification=args.certification,
        certification_fingerprint=args.certification_fingerprint, device=device,
        geometry_sampler="mixed-v1",
    )
    generator, model = loaded.generator, loaded.model
    with open_research_store(args) as store:
        selected = tuple(sorted(partition_record_ids(loaded, store, args.partition)))
        selected = selected[: args.limit]
        dataset = StoredTrainingDataset(
            store, model.composition_codec, loaded.catalogue,
            domain=model.scientific_config.domain, record_ids=selected,
        )
        targets = collect_targets(model, runner._sampler(
            dataset, TrainingPhase.GEOMETRY, int(loaded.arguments["seed"]),
            int(loaded.arguments["batch_size"]),
        ))
    if tuple(target.record_id for target in targets) != selected:
        raise SystemExit("the targets are not the selected records")
    for target in targets:
        entry = classes.get(target.record_id)
        if entry is None:
            raise SystemExit(f"no classes for {target.record_id}")
        # Stop SC1.  Smoke tests on training records have no stored reference to check.
        checked = args.partition == "train" or entry["check"].get("consistent") is True
        if not entry["certified"] or not checked:
            raise SystemExit(f"stop SC1: {target.record_id} is uncertified or inconsistent")
        if Composition(tuple(tuple(pair) for pair in entry["composition"])) != (
                target.composition):
            raise SystemExit(f"{target.record_id}: the classes list another composition")
    header = {
        "schema": SCHEMA,
        "run": str(args.run.absolute()),
        "checkpoint_label": loaded.label,
        "checkpoint_sha256": loaded.checkpoint_sha256,
        "partition": args.partition,
        "record_ids": list(selected),
        "replicates": args.replicates,
        "protocol_seeds": [PROTOCOL_SEED + r for r in range(args.replicates)],
        "k": K, "oracle_success": ORACLE_SUCCESS,
        "arms": ["iid", "top20"],
        "classes_sha256": {path.name: _sha256(path) for path in args.classes},
        "code": code_fingerprint(),
        "script_sha256": {
            name: _sha256(Path(__file__).resolve().parent / name)
            for name in ("csp_allocation.py", "selector_phase_a.py")
        },
        "geometry_sampler": generator.geometry_sampler,
        "device": str(device),
        "torch": torch.__version__,
    }
    journal = args.output.with_suffix(".jsonl")
    done: dict[tuple[int, str, str], dict[str, object]] = {}
    if args.resume:
        lines = journal.read_text().splitlines()
        if not lines or json.loads(lines[0]) != header:
            raise SystemExit("the journal was written under another protocol or code")
        for line in lines[1:]:
            try:
                case = json.loads(line)
            except json.JSONDecodeError:
                continue  # a torn last line: the case is computed again, identically
            done[(case["replicate"], case["record_id"], case["arm"])] = case
        if not journal.read_text().endswith("\n"):
            with journal.open("a") as handle:
                handle.write("\n")
    else:
        with journal.open("x") as handle:
            handle.write(json.dumps(header, sort_keys=True, allow_nan=False) + "\n")
    stop = args.output.parent / "STOP"
    sampler = generator._cover_sampler
    total = args.replicates * len(targets) * 2
    for replicate in range(args.replicates):
        protocol_seed = PROTOCOL_SEED + replicate
        for target in targets:
            entry = classes[target.record_id]
            seed = case_seed(protocol_seed, target.record_id)
            key_rank = {json.dumps(item["key"]): rank
                        for rank, item in enumerate(entry["classes"], start=1)}
            target_key = json.dumps(entry["target_class_key"])
            for arm in ("iid", "top20"):
                if (replicate, target.record_id, arm) in done:
                    continue
                if stop.exists():
                    progress(f"STOP found; {len(done)} of {total} cases done")
                    return
                if arm == "iid":
                    case = evaluate_case(generator, target, track="reduced-formula",
                                         candidates=K, seed=seed, select_map=False,
                                         cover_protocol="iid-v1")
                    tables, ranks, in_target = _replayed_classes(
                        generator, target.composition, seed, device, key_rank, target_key)
                    case["replay_consistent"] = bool(
                        sum(key == table_key(target.cover) for key in tables)
                        >= case["target_table_valid"]
                        and len(set(tables)) >= case["distinct_tables"]
                        and (case["valid"] != K or (
                            sum(key == table_key(target.cover) for key in tables)
                            == case["target_table_valid"]
                            and len(set(tables)) == case["distinct_tables"]))
                    )
                    case["attempt_class_ranks"] = ranks
                    case["attempt_in_target_class"] = in_target
                else:
                    samples, ranks, members = _allocated_covers(
                        sampler, target.composition, entry, seed, device)
                    case = evaluate_case(generator, target, track="reduced-formula",
                                         candidates=K, seed=seed, cover_samples=samples,
                                         select_map=False)
                    case["attempt_class_ranks"] = ranks
                    case["attempt_members"] = members
                    case["attempt_in_target_class"] = [
                        rank == entry["target_rank"] for rank in ranks]
                case.update(arm=arm, replicate=replicate, protocol_seed=protocol_seed,
                            target_rank=entry["target_rank"])
                done[(replicate, target.record_id, arm)] = case
                with journal.open("a") as handle:
                    handle.write(json.dumps(case, sort_keys=True, allow_nan=False) + "\n")
                progress(f"r{replicate} {arm} {target.record_id[:8]} "
                         f"({len(done)}/{total}) {case['seconds']}")
    ordered = [done[(r, target.record_id, arm)] for r in range(args.replicates)
               for target in targets for arm in ("iid", "top20")]
    with args.output.open("x") as handle:
        json.dump({**header, "cases": ordered}, handle, indent=1, sort_keys=True,
                  allow_nan=False)
    progress(f"wrote {args.output}")


# ---------------------------------------------------------------------------------------
# Stage ``report`` (standard library only)
# ---------------------------------------------------------------------------------------


def paired(values: Sequence[float]) -> dict[str, float]:
    """Mean, standard error over records and their ratio."""

    mean = statistics.fmean(values)
    se = statistics.stdev(values) / math.sqrt(len(values)) if len(values) > 1 else math.nan
    return {"mean": mean, "se": se, "ratio": mean / se if se > 0 else math.nan,
            "n": len(values)}


def verdict(result: dict[str, float]) -> str:
    """(S) mean > 2 SE; (H) mean < -2 SE; (N) otherwise (registered rule)."""

    if result["mean"] > 2 * result["se"]:
        return "S"
    if result["mean"] < -2 * result["se"]:
        return "H"
    return "N"


def report(document: dict[str, object]) -> dict[str, object]:
    cases = document["cases"]
    records = document["record_ids"]
    replicates = int(document["replicates"])
    index = {(c["replicate"], c["record_id"], c["arm"]): c for c in cases}  # type: ignore[union-attr]
    missing = [(r, rid, arm) for r in range(replicates) for rid in records  # type: ignore[union-attr]
               for arm in ("iid", "top20") if (r, rid, arm) not in index]
    if missing:
        raise SystemExit(f"{len(missing)} cases are missing, e.g. {missing[0]}")
    inconsistent = [c["record_id"] for c in cases  # type: ignore[union-attr]
                    if c["arm"] == "iid" and not c["replay_consistent"]]
    out: dict[str, object] = {
        "stops": {"SC2_replay_inconsistent_cases": len(inconsistent)},
    }

    def per_record(arm: str, statistic) -> list[float]:  # type: ignore[no-untyped-def]
        return [statistics.fmean(statistic(index[(r, rid, arm)]) for r in range(replicates))
                for rid in records]  # type: ignore[union-attr]

    def any_match(case) -> float:  # type: ignore[no-untyped-def]
        return float(case["match_count"] > 0)

    def first_match(case) -> float:  # type: ignore[no-untyped-def]
        return float(case["first"]["match"])

    def consensus_match(case) -> float:  # type: ignore[no-untyped-def]
        return float(case["consensus"]["match"])

    def per_attempt(case) -> float:  # type: ignore[no-untyped-def]
        return case["match_count"] / K

    def valid(case) -> float:  # type: ignore[no-untyped-def]
        return case["valid"] / K

    def target_class(case) -> float:  # type: ignore[no-untyped-def]
        return float(any(case["attempt_in_target_class"]))

    def class_matches(case) -> float:  # type: ignore[no-untyped-def]
        return float(sum(case["attempt_in_target_class"][i] for i in case["matches"]))

    def other_matches(case) -> float:  # type: ignore[no-untyped-def]
        return float(sum(not case["attempt_in_target_class"][i] for i in case["matches"]))

    statistics_table = {
        "match_at_20": any_match, "match_at_1": first_match, "consensus": consensus_match,
        "match_per_attempt": per_attempt, "valid_fraction": valid,
        "target_class_attempted": target_class,
        "matches_in_target_class": class_matches, "matches_in_other_classes": other_matches,
    }
    rates: dict[str, object] = {}
    for name, function in statistics_table.items():
        top = per_record("top20", function)
        iid = per_record("iid", function)
        rates[name] = {
            "top20": statistics.fmean(top), "iid": statistics.fmean(iid),
            "difference": paired([a - b for a, b in zip(top, iid, strict=True)]),
        }
    out["rates"] = rates
    primary = rates["match_at_20"]["difference"]  # type: ignore[index]
    secondary = rates["match_at_1"]["difference"]  # type: ignore[index]
    out["P_C1_match_at_20"] = {**primary, "verdict": verdict(primary)}
    out["P_C2_match_at_1"] = {**secondary, "verdict": verdict(secondary)}
    out["distinct_tables"] = {
        arm: statistics.fmean(c["distinct_tables"] for c in cases if c["arm"] == arm)  # type: ignore[union-attr]
        for arm in ("iid", "top20")
    }
    return out


def stage_report(args: argparse.Namespace) -> None:
    document = json.loads(args.input.read_text())
    if document.get("schema") != SCHEMA:
        raise SystemExit("not a csp-allocation result")
    result = report(document)
    print(json.dumps(result, indent=1, sort_keys=True))
    if args.output is not None:
        with args.output.open("x") as handle:
            json.dump(result, handle, indent=1, sort_keys=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    stages = parser.add_subparsers(dest="stage", required=True)

    classes = stages.add_parser("classes")
    classes.add_argument("--run", type=Path, required=True)
    classes.add_argument("--label", default="after-geometry")
    classes.add_argument("--store", type=Path, required=True)
    classes.add_argument("--selector-results", type=Path, nargs="*", default=None)
    classes.add_argument("--output", type=Path, required=True)
    classes.add_argument("--partition", default="validation")
    classes.add_argument("--shard", type=int, default=0)
    classes.add_argument("--shards", type=int, default=1)
    classes.add_argument("--limit", type=int, default=None)

    csp = stages.add_parser("csp")
    if len(sys.argv) > 1 and sys.argv[1] == "csp":  # the report stage needs no torch
        sys.path.insert(0, str(REPOSITORY / "scripts"))
        from evaluate_csp_research_v7 import add_run_arguments

        add_run_arguments(csp)
    csp.add_argument("--classes", type=Path, nargs="+", required=True)
    csp.add_argument("--output", type=Path, required=True)
    csp.add_argument("--partition", default="validation")
    csp.add_argument("--replicates", type=int, default=REPLICATES)
    csp.add_argument("--limit", type=int, default=None)
    csp.add_argument("--resume", action="store_true")

    reported = stages.add_parser("report")
    reported.add_argument("--input", type=Path, required=True)
    reported.add_argument("--output", type=Path, default=None)

    args = parser.parse_args()
    {"classes": stage_classes, "csp": stage_csp, "report": stage_report}[args.stage](args)


if __name__ == "__main__":
    main()
