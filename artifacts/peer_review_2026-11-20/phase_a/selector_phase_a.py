"""Phase A of the 2026-11-20 review: exact selector analyses of R3 run 2 (CPU, no sampling).

Registered in ``artifacts/research_2026-10-30/R1_LOG.md`` ("Phase A of the 2026-11-20
review", registered before any Phase A number on the validation or test records was
computed).  Every quantity is an exact function of the run-2 ``after-cover`` selector;
no random number is drawn.

    PYTHONPATH=src python artifacts/peer_review_2026-11-20/phase_a/selector_phase_a.py \
        --run RUN_DIR --store STORE_DIR --csp-primitive CSP_JSON --output OUT.json \
        [--stage unit|calibrated --temperatures T.json] [--shard I --shards N]

Per record and partition, on the reduced-formula track (no atom-count condition):

* ``stored``: exact log pi of the stored cover table, split into its three factors;
* ``class``: the proper-normalizer class of that table (crystalatlas.cover_classes),
  its size and its exact log mass, the sum over every member;
* ``top``: the 20 classes of largest exact mass (crystalatlas.nn.cover_search), with the
  certificate, the target class's rank and the greedy allocation of 20 attempts at the
  oracle-cover success rate 0.443 (R1_LOG, carrier A/B control);
* the same at the factor temperatures fitted on the validation class NLL.

On the test records the primitive-count track adds the stored table's log pi under the
target's primitive atom count (from the stored CSP result), for the consistency check.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch

REPOSITORY = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPOSITORY / "scripts"))

import train_research_v7 as runner  # noqa: E402

from crystalatlas.composition import Composition  # noqa: E402
from crystalatlas.cover_classes import equivalent_covers  # noqa: E402
from crystalatlas.dataset_storage import DatasetStore  # noqa: E402
from crystalatlas.full_catalogue import build_full_catalogue  # noqa: E402
from crystalatlas.geometry import ContinuousCover, OrbitType  # noqa: E402
from crystalatlas.learned import CrystalAtlasModel, LearnedCrystalGenerator  # noqa: E402
from crystalatlas.nn.cover_sampling import (  # noqa: E402
    CoverDecisionLogits,
    FactorTemperatures,
    _factor_log_softmax,
)
from crystalatlas.nn.cover_search import (  # noqa: E402
    allocate_attempts,
    class_key,
    top_cover_classes,
)

K = 20
ORACLE_SUCCESS = 0.443
CLASS_SIZE_BOUND = 24  # largest proper-normalizer coset count over the 230 settings
STARTED = time.perf_counter()


def progress(message: str) -> None:
    print(f"[{time.perf_counter() - STARTED:8.1f} s] {message}", file=sys.stderr, flush=True)


def load(run: Path, label: str):  # type: ignore[no-untyped-def]
    contract = json.loads((run / "training-contract.json").read_text())
    arguments = contract["arguments"]
    expected = json.loads((run / f"{label}-evaluation.json").read_text())["checkpoint_sha256"]
    progress("building the catalogue")
    catalogue = build_full_catalogue()
    progress("catalogue built")
    config = runner.model_config(
        arguments["profile"], arguments["domain"], arguments.get("options", "default")
    )
    model = CrystalAtlasModel(config, catalogue=catalogue)
    stored = contract["scientific_manifest"]
    manifest = model.scientific_manifest(data_contract=stored["data_contract"])
    if manifest.to_dict() != stored:
        raise SystemExit("the rebuilt model's manifest differs from the run's contract")
    generator = LearnedCrystalGenerator.from_checkpoint(
        model, run / f"{label}.pt", scientific_manifest=manifest,
        expected_sha256=expected, map_location="cpu",
    )
    model.eval()
    progress(f"checkpoint {label} bound ({expected[:12]})")
    return contract, generator._cover_sampler, expected


def target_cover(record) -> tuple[Composition, ContinuousCover]:  # type: ignore[no-untyped-def]
    composition = Composition(tuple(
        (int(z), int(c))
        for z, c in zip(record.atomic_numbers, record.composition_coefficients, strict=True)
    ))
    cover = ContinuousCover(
        int(record.nu), record.space_group, composition,
        tuple(OrbitType(orbit.wyckoff_label, int(orbit.atomic_number))
              for orbit in record.orbits),
    )
    return composition, cover


def decisions_payload(decisions: CoverDecisionLogits) -> dict[str, object]:
    def one(item):  # type: ignore[no-untyped-def]
        logits, index = item
        finite = torch.isfinite(logits)
        return {"logits": [float(v) if bool(f) else None for v, f in zip(logits, finite,
                                                                       strict=True)],
                "index": int(index)}
    return {"nu": one(decisions.nu), "group": one(decisions.group),
            "rows": [one(item) for item in decisions.rows]}


def log_softmax_value(item: dict[str, object], temperature: float) -> float:
    logits = torch.tensor([-math.inf if v is None else v for v in item["logits"]],  # type: ignore[union-attr]
                          dtype=torch.float64)
    return float(_factor_log_softmax(logits, temperature)[int(item["index"])])  # type: ignore[call-overload]


def class_log_mass(entry: dict[str, object], temperatures: FactorTemperatures) -> float:
    members = entry["member_decisions"]
    head = members[0]  # type: ignore[index]
    shared = log_softmax_value(head["nu"], temperatures.nu) + log_softmax_value(
        head["group"], temperatures.group
    )
    rows = [
        math.fsum(log_softmax_value(item, temperatures.rows) for item in member["rows"])
        for member in members  # type: ignore[union-attr]
    ]
    top = max(rows)
    return shared + top + math.log(math.fsum(math.exp(value - top) for value in rows))


def analyse_record(sampler, record, temperatures: FactorTemperatures,  # type: ignore[no-untyped-def]
                   primitive_atoms: int | None, search: str) -> dict[str, object]:
    """One record's exact quantities; ``search`` names the top-K pass to run."""

    composition, cover = target_cover(record)
    setting = sampler.catalogue.get(cover.space_group)
    stored = sampler.decision_logits(composition, cover)
    members = equivalent_covers(setting, cover)
    member_decisions = [sampler.decision_logits(composition, member) for member in members]
    entry: dict[str, object] = {
        "record_id": record.record_id,
        "space_group": cover.space_group,
        "nu": cover.nu,
        "class_size": len(members),
        "stored_decisions": decisions_payload(stored),
        "member_decisions": [decisions_payload(value) for value in member_decisions],
    }
    unit = FactorTemperatures()
    value = stored.log_probability(unit)
    entry["stored"] = {"nu": value.nu, "group": value.group, "rows": value.rows,
                       "total": value.total}
    entry["class_log_mass"] = class_log_mass(entry, unit)
    if primitive_atoms is not None:
        entry["primitive_atoms"] = primitive_atoms
        entry["stored_primitive_track"] = sampler.cover_log_probability(
            composition, cover, primitive_atom_count=primitive_atoms).total
    target_key = class_key(sampler, cover)
    started = time.perf_counter()
    result = top_cover_classes(sampler, composition, K, class_size_bound=CLASS_SIZE_BOUND,
                               temperatures=temperatures)
    keys = [class_key(sampler, value.canonical) for value in result.classes]
    rank = keys.index(target_key) + 1 if target_key in keys else None
    masses = [value.log_mass for value in result.classes]
    allocation = allocate_attempts(masses, ORACLE_SUCCESS, K)
    entry[f"top_{search}"] = {
        "certified": result.certified,
        "covers_examined": result.covers_examined,
        "target_rank": rank,
        "log_masses": masses,
        "allocation": list(allocation),
        "target_attempts": allocation[rank - 1] if rank else 0,
        "class_log_mass": class_log_mass(entry, temperatures),
        "seconds": round(time.perf_counter() - started, 3),
    }
    return entry


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--label", default="after-cover")
    parser.add_argument("--store", type=Path, required=True)
    parser.add_argument("--csp-primitive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--partitions", default="validation,test")
    parser.add_argument("--stage", choices=("unit", "calibrated"), default="unit")
    parser.add_argument("--temperatures", type=Path, default=None,
                        help="{nu, group, rows} from phase_a_report.py fit")
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--limit", type=int, default=None, help="records per partition")
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit(f"{args.output} exists; results are never overwritten")
    if not 0 <= args.shard < args.shards:
        raise SystemExit("need 0 <= shard < shards")
    if (args.stage == "calibrated") != (args.temperatures is not None):
        raise SystemExit("--temperatures is required by, and only by, the calibrated stage")
    temperatures = FactorTemperatures(**json.loads(args.temperatures.read_text())) if (
        args.temperatures) else FactorTemperatures()
    torch.set_num_threads(1)
    torch.set_grad_enabled(False)
    contract, sampler, checkpoint = load(args.run, args.label)
    primitive = {case["record_id"]: case["target_primitive_atoms"]
                 for case in json.loads(args.csp_primitive.read_text())["cases"]}
    store = DatasetStore.open(args.store)
    work = [(partition, record_id)
            for partition in args.partitions.split(",")
            for record_id in list(contract["partitions"][partition])[: args.limit]]
    mine = work[args.shard :: args.shards]
    entries = []
    for index, (partition, record_id) in enumerate(mine):
        entry = analyse_record(
            sampler, store[record_id], temperatures,
            primitive.get(record_id) if partition == "test" else None, args.stage)
        entry["partition"] = partition
        entries.append(entry)
        top = entry[f"top_{args.stage}"]
        progress(f"{partition} {index + 1}/{len(mine)} ({top['seconds']} s, "
                 f"certified={top['certified']})")
    output = {
        "schema": "crystalatlas.review-2026-11-20.phase-a.v1",
        "stage": args.stage,
        "temperatures": {"nu": temperatures.nu, "group": temperatures.group,
                         "rows": temperatures.rows},
        "checkpoint_sha256": checkpoint,
        "k": K, "oracle_success": ORACLE_SUCCESS, "class_size_bound": CLASS_SIZE_BOUND,
        "shard": args.shard, "shards": args.shards,
        "entries": entries,
    }
    with args.output.open("x") as handle:
        json.dump(output, handle, indent=1, sort_keys=True)
    progress(f"wrote {args.output}")


if __name__ == "__main__":
    main()
