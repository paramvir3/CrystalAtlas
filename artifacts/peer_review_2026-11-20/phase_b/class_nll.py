"""Phase B scorer (review 2026-11-20): exact class NLL of a trained cover selector.

Registered in ``artifacts/research_2026-10-30/R1_LOG.md`` ("Phase B: selector factorial of
class-canonical labels and group-first factorization").  CPU, no random number.

    PYTHONPATH=src python class_nll.py --run RUN --store DEFAULT_STORE --output OUT.json

For every validation and test record of the *default* store, with c its composition and
alpha* its stored table:

* ``class_log_mass`` = log pi([alpha*] | c) = log sum_{alpha in [alpha*]} pi(alpha | c), the
  exact mass of the proper-normalizer class (``crystalatlas.nn.cover_search.cover_class``);
* ``table_log_probability`` = log pi(alpha* | c) of the stored member;
* ``head`` = the factor every member shares: log p(nu|c) + log p(g|nu,c) under
  ``nu-first-v1``, log p(g|c) + log p(m|g,c) under ``group-first-v1``;
* ``rows_class`` = class_log_mass - head = log sum_members prod_r p(a_r | ...).

A class-canonical label is a member of the same class, so the class of a record is the
same under either label policy and every arm is scored on the same records, which pairs
them exactly even where the relabelled store gives a record another id.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPOSITORY = HERE.parents[2]
sys.path.insert(0, str(REPOSITORY / "scripts"))
sys.path.insert(0, str(HERE.parent / "phase_a"))

SCHEMA = "crystalatlas.review-2026-11-20.phase-b-class-nll.v1"


def score_record(sampler, composition, target) -> dict[str, object]:  # type: ignore[no-untyped-def]
    """Exact class and table quantities of one record (module docstring)."""

    from crystalatlas.nn.cover_search import cover_class

    stored = sampler.cover_log_probability(composition, target)
    head = stored.nu + stored.group + stored.multiplier
    klass = cover_class(sampler, composition, target)
    return {
        "class_size": len(klass.members),
        "class_log_mass": klass.log_mass,
        "table_log_probability": stored.total,
        "head": head,
        "rows_class": klass.log_mass - head,
        "factors": {"nu": stored.nu, "group": stored.group,
                    "multiplier": stored.multiplier, "rows": stored.rows},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--label", default="after-cover")
    parser.add_argument("--store", type=Path, required=True,
                        help="the default-label store whose records every arm is scored on")
    parser.add_argument("--partitions", default="validation,test")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit(f"{args.output} exists; results are never overwritten")
    import torch
    from selector_phase_a import load, target_cover

    from crystalatlas.dataset_splits import parse_split_mode
    from crystalatlas.dataset_storage import DatasetStore
    from crystalatlas.training_data import split_partition_record_ids

    torch.set_num_threads(1)
    torch.set_grad_enabled(False)
    started = time.perf_counter()
    contract, sampler, checkpoint = load(args.run, args.label)
    store = DatasetStore.open(args.store)
    split = parse_split_mode(contract["arguments"]["split"])
    entries = []
    for partition in args.partitions.split(","):
        # The default store's own frozen split: every arm is scored on these records.
        for record_id in split_partition_record_ids(store, split, partition):
            composition, target = target_cover(store[record_id])
            entries.append({"record_id": record_id, "partition": partition,
                            **score_record(sampler, composition, target)})
    output = {
        "schema": SCHEMA,
        "run": str(args.run),
        "label": args.label,
        "checkpoint_sha256": checkpoint,
        "options": contract["arguments"].get("options", "default"),
        "store": str(args.store),
        "seconds": round(time.perf_counter() - started, 2),
        "entries": entries,
    }
    with args.output.open("x") as handle:
        json.dump(output, handle, indent=1, sort_keys=True)
    print(f"wrote {args.output} ({len(entries)} records)", file=sys.stderr)


if __name__ == "__main__":
    main()
