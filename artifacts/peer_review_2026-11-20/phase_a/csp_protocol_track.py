"""CSP of the default cover protocol against i.i.d. covers on one track (review 2026-11-20, M6).

Registered in ``artifacts/research_2026-10-30/R1_LOG.md`` ("CSP of the default protocol on the
primitive-count track") before any of its numbers was computed.  The reduced-formula
measurement (``csp_allocation.py``) took its classes from a CPU stage; this one measures the
default protocol exactly as the library runs it: ``crystalatlas.csp_protocol.
allocate_top_class_covers`` on the job's device, with the primitive-count condition and the
conditioned sampler's acceptance rule.

    CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONPATH=src python csp_protocol_track.py csp \
        --run RUN --store STORE --source-fingerprint ... --build-fingerprint ... \
        --storage-fingerprint ... --certification-fingerprint ... --certification RECEIPT \
        --track primitive-count --output OUT.json
    python csp_protocol_track.py report --input OUT.json

Per record and replicate r (protocol seed 20261530 + r; request seed ``case_seed``; 20
attempts; the track's condition, here the target's primitive atom count):

* ``iid``: ``evaluate_case(cover_protocol="iid-v1")``; the conditioned sampler's covers are
  replayed from their streams to label every attempt by class (stop SC2, the G1 rule);
* ``top20``: ``allocate_top_class_covers`` evaluated as given covers, which is the default
  protocol exactly (``tests/test_csp_evaluation_v7.py``); every attempt is labelled by the
  class of its cover.

MAP is skipped in both arms.  The report is ``csp_allocation.report``: the same statistics
and the same two-standard-error rule as the reduced-formula measurement.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPOSITORY = HERE.parents[2]
sys.path.insert(0, str(REPOSITORY / "scripts"))
sys.path.insert(0, str(HERE))

from csp_allocation import PROTOCOL_SEED, REPLICATES, K, progress, report  # noqa: E402

SCHEMA = "crystalatlas.review-2026-11-20.csp-protocol-track.v1"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def class_labels(sampler, covers, target_key, key_rank):  # type: ignore[no-untyped-def]
    """Class rank and target-class flag of every cover.

    The rank is that of the cover's class among the classes the allocation spends attempts
    on, and 0 for any other class.
    """

    from crystalatlas.nn.cover_search import class_key

    keys = [class_key(sampler, cover) for cover in covers]
    return [key_rank.get(key, 0) for key in keys], [key == target_key for key in keys]


def stage_csp(args: argparse.Namespace) -> None:
    import numpy as np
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

    from crystalatlas.csp_protocol import TopClassAllocation, allocate_top_class_covers
    from crystalatlas.errors import InvariantViolation
    from crystalatlas.nn.cover_search import class_key
    from crystalatlas.pipeline import GenerationMode, GenerationRequest
    from crystalatlas.trainer import TrainingPhase
    from crystalatlas.training_data import StoredTrainingDataset

    if args.output.exists():
        raise SystemExit(f"{args.output} exists; results are never overwritten")
    device = configure_torch(args.device, args.cpu_threads, PROTOCOL_SEED)
    loaded = load_run(
        args.run, args.checkpoint_label, certification=args.certification,
        certification_fingerprint=args.certification_fingerprint, device=device,
        geometry_sampler="mixed-v1",
    )
    generator, model = loaded.generator, loaded.model
    sampler = generator._cover_sampler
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
    allocation = TopClassAllocation()
    header = {
        "schema": SCHEMA,
        "run": str(args.run.absolute()),
        "checkpoint_label": loaded.label,
        "checkpoint_sha256": loaded.checkpoint_sha256,
        "partition": args.partition,
        "track": args.track,
        "record_ids": list(selected),
        "replicates": args.replicates,
        "protocol_seeds": [PROTOCOL_SEED + r for r in range(args.replicates)],
        "k": K,
        "allocation": allocation.to_manifest(),
        "arms": ["iid", "top20"],
        "code": code_fingerprint(),
        "script_sha256": {name: _sha256(HERE / name)
                          for name in ("csp_protocol_track.py", "csp_allocation.py")},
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
    total = args.replicates * len(targets) * 2
    for replicate in range(args.replicates):
        protocol_seed = PROTOCOL_SEED + replicate
        for target in targets:
            seed = case_seed(protocol_seed, target.record_id)
            count = target.primitive_atoms if args.track == "primitive-count" else None
            request = GenerationRequest(
                mode=GenerationMode.CSP, composition=target.composition, samples=K,
                seed=seed, primitive_atom_count=count,
            )
            target_key = class_key(sampler, target.cover)
            try:
                allocated = allocate_top_class_covers(generator, request, allocation)
            except InvariantViolation as exc:
                allocated, allocation_error = None, f"{type(exc).__name__}: {exc}"
            else:
                allocation_error = None
            key_rank: dict[object, int] = {}
            if allocated is not None:
                for sample, rank in zip(allocated.cover_samples, allocated.class_ranks,
                                        strict=True):
                    key_rank.setdefault(class_key(sampler, sample.cover), rank)
            for arm in ("iid", "top20"):
                if (replicate, target.record_id, arm) in done:
                    continue
                if stop.exists():
                    progress(f"STOP found; {len(done)} of {total} cases done")
                    return
                if arm == "iid":
                    case = evaluate_case(generator, target, track=args.track, candidates=K,
                                         seed=seed, select_map=False, cover_protocol="iid-v1")
                    try:
                        covers = []
                        for child in np.random.SeedSequence(seed).spawn(K):
                            stream = int(child.generate_state(4, dtype=np.uint64)[2])
                            covers.append(sampler.sample(
                                target.composition,
                                generator=generator._torch_generator(stream, device),
                                device=device, primitive_atom_count=count,
                            ).cover)
                    except InvariantViolation:
                        covers = []
                    if covers:
                        tables = [table_key(cover) for cover in covers]
                        on_table = sum(key == table_key(target.cover) for key in tables)
                        case["replay_consistent"] = bool(
                            on_table >= case["target_table_valid"]
                            and len(set(tables)) >= case["distinct_tables"]
                            and (case["valid"] != K or (
                                on_table == case["target_table_valid"]
                                and len(set(tables)) == case["distinct_tables"]))
                        )
                        ranks, in_target = class_labels(sampler, covers, target_key, key_rank)
                    else:
                        case["replay_consistent"] = case["request_error"] is not None
                        ranks, in_target = [0] * K, [False] * K
                elif allocated is None:
                    case = evaluate_case(generator, target, track=args.track, candidates=K,
                                         seed=seed, select_map=False)
                    case["allocation_error"] = allocation_error
                    ranks, in_target = [0] * K, [False] * K
                else:
                    case = evaluate_case(generator, target, track=args.track, candidates=K,
                                         seed=seed, select_map=False,
                                         cover_samples=allocated.cover_samples)
                    case["cover_protocol"] = "top-classes-v1"
                    case["allocation"] = {
                        "attempts_per_class": list(allocated.allocation),
                        "class_log_masses": list(allocated.class_log_masses),
                        "attempt_members": list(allocated.members),
                        "certified": allocated.certified,
                        "covers_examined": allocated.covers_examined,
                    }
                    ranks = list(allocated.class_ranks)
                    in_target = class_labels(
                        sampler, [item.cover for item in allocated.cover_samples],
                        target_key, key_rank,
                    )[1]
                case.update(arm=arm, replicate=replicate, protocol_seed=protocol_seed,
                            attempt_class_ranks=ranks, attempt_in_target_class=in_target)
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


def stage_report(args: argparse.Namespace) -> None:
    document = json.loads(args.input.read_text())
    if document.get("schema") != SCHEMA:
        raise SystemExit("not a csp-protocol-track result")
    result = report(document)
    cases = document["cases"]
    result["track"] = document["track"]
    result["request_errors"] = {
        arm: sum(bool(case["request_error"]) for case in cases if case["arm"] == arm)
        for arm in ("iid", "top20")
    }
    result["uncertified_allocations"] = sum(
        bool(case.get("allocation")) and not case["allocation"]["certified"]
        for case in cases if case["arm"] == "top20"
    )
    print(json.dumps(result, indent=1, sort_keys=True))
    if args.output is not None:
        with args.output.open("x") as handle:
            json.dump(result, handle, indent=1, sort_keys=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    stages = parser.add_subparsers(dest="stage", required=True)
    csp = stages.add_parser("csp")
    if len(sys.argv) > 1 and sys.argv[1] == "csp":  # the report stage needs no torch
        from evaluate_csp_research_v7 import add_run_arguments

        add_run_arguments(csp)
    csp.add_argument("--track", choices=("reduced-formula", "primitive-count"),
                     default="primitive-count")
    csp.add_argument("--output", type=Path, required=True)
    csp.add_argument("--partition", default="validation")
    csp.add_argument("--replicates", type=int, default=REPLICATES)
    csp.add_argument("--limit", type=int, default=None)
    csp.add_argument("--resume", action="store_true")
    reported = stages.add_parser("report")
    reported.add_argument("--input", type=Path, required=True)
    reported.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    {"csp": stage_csp, "report": stage_report}[args.stage](args)


if __name__ == "__main__":
    main()
