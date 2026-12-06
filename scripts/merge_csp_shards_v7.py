"""Merge the results of ``evaluate_csp_research_v7.py --shard I/N`` into one result.

    PYTHONPATH=src python scripts/merge_csp_shards_v7.py --output MERGED.json \\
        SHARD_0.json SHARD_1.json ...

A case depends only on its record, its track, the protocol and the checkpoint: ``case_seed``
gives it its own random stream, which the harness's resume also relies on.  N shards therefore
hold exactly the cases of one unsharded run, provided every shard computes like the others
(the same code, torch and GPU type; a run that spans hosts needs a bit-identity check of the
hosts first).  The merge checks that

* every shard ran under one header (every field but its record list and its shard record),
  with the indices 0..N-1 once each;
* interleaving the shards' record lists rebuilds the selection whose size and sha256 every
  shard recorded (so the shards are disjoint, complete and in the right order);
* each shard holds exactly the cases of its records on every track of the protocol;

then orders the cases as one run would (track, then record-id order), recomputes the
summaries, and writes the result.  When the shards saved structures, it writes the merged
export ``<output stem>.structures.jsonl`` from each shard's records of its finished cases
(verified by ``case_sha256``), under the merged header, so that
``score_benchmark_pymatgen_v7.py`` reads it as one run's export.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from csp_evaluation_v7 import summarize  # noqa: E402
from evaluate_csp_research_v7 import selection_digest  # noqa: E402

from crystalatlas.csp_structure_export import (  # noqa: E402
    case_digest,
    export_header,
    read_structure_export,
)
from crystalatlas.errors import DomainError  # noqa: E402

HEADER_KEYS = (
    "run",
    "checkpoint_label",
    "checkpoint_sha256",
    "partition",
    "protocol",
    "code",
    "geometry_sampler",
    "device",
    "torch",
)
"""The harness's progress-header fields other than ``record_ids`` and ``shard``."""


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def merge_results(results: Sequence[Mapping[str, object]]) -> dict[str, object]:
    """The merged result of N shard results (see the module docstring)."""

    if not results:
        raise DomainError("no shard result to merge")
    shards = [result.get("shard") for result in results]
    if any(not isinstance(shard, Mapping) for shard in shards):
        raise DomainError("every input must be a shard result (--shard I/N)")
    count = int(shards[0]["count"])  # type: ignore[index]
    order = sorted(range(len(results)), key=lambda item: int(shards[item]["index"]))  # type: ignore[index]
    if sorted(int(shard["index"]) for shard in shards) != list(range(count)):  # type: ignore[index]
        raise DomainError(f"the shard indices must be 0..{count - 1}, once each")
    reference = results[order[0]]
    for result, shard in zip(results, shards, strict=True):
        if any(result.get(key) != reference.get(key) for key in HEADER_KEYS):
            raise DomainError("the shards were run under different headers")
        for name in ("count", "selection_records", "selection_sha256"):
            if shard[name] != shards[order[0]][name]:  # type: ignore[index]
                raise DomainError(f"the shards disagree on their selection ({name})")
    lists = [list(results[item]["record_ids"]) for item in order]  # type: ignore[call-overload]
    selection = [
        lists[position % count][position // count]
        for position in range(sum(len(item) for item in lists))
    ]
    if any(lists[index] != selection[index::count] for index in range(count)) or (
        len(selection) != shards[order[0]]["selection_records"]  # type: ignore[index]
        or selection_digest(selection) != shards[order[0]]["selection_sha256"]  # type: ignore[index]
    ):
        raise DomainError("the shards' record lists do not rebuild the recorded selection")
    protocol = reference["protocol"]
    tracks = list(protocol["tracks"])  # type: ignore[index]
    candidates = int(protocol["candidates"])  # type: ignore[index]
    by_key: dict[tuple[str, str], Mapping[str, object]] = {}
    for item in order:
        result = results[item]
        expected = {(record, track) for record in result["record_ids"] for track in tracks}  # type: ignore[attr-defined]
        keys = [(str(case["record_id"]), str(case["track"])) for case in result["cases"]]  # type: ignore[attr-defined]
        if len(keys) != len(set(keys)) or set(keys) != expected:
            raise DomainError(f"shard {item} does not hold exactly its records' cases")
        by_key.update(zip(keys, result["cases"], strict=True))  # type: ignore[arg-type]
    cases = [by_key[(record, track)] for track in tracks for record in selection]
    merged: dict[str, object] = {key: reference[key] for key in HEADER_KEYS}
    merged["record_ids"] = selection
    merged["summary"] = {
        track: summarize(cases, track=track, candidates=candidates) for track in tracks
    }
    merged["cases"] = cases
    merged["resumed_cases"] = sum(int(results[item]["resumed_cases"]) for item in order)  # type: ignore[call-overload]
    merged["ignored_progress_lines"] = sum(
        int(results[item]["ignored_progress_lines"]) for item in order  # type: ignore[call-overload]
    )
    merged["shards"] = [
        {
            "index": int(shards[item]["index"]),  # type: ignore[index]
            "records": len(results[item]["record_ids"]),  # type: ignore[arg-type]
            "wall_seconds_this_invocation": results[item].get("wall_seconds_this_invocation"),
        }
        for item in order
    ]
    merged["merge"] = {
        "count": count,
        "selection_sha256": shards[order[0]]["selection_sha256"],  # type: ignore[index]
        "rule": "cases ordered by track, then by the record-id order of the selection",
    }
    return merged


def run_header(result: Mapping[str, object]) -> dict[str, object]:
    """The progress header of a (merged) result: what its structure export records."""

    header = {key: result[key] for key in HEADER_KEYS}
    header["record_ids"] = result["record_ids"]
    if "shard" in result:
        header["shard"] = result["shard"]
    return header


def merge_exports(
    paths: Sequence[Path], results: Sequence[Mapping[str, object]],
    merged: Mapping[str, object], output: Path,
) -> dict[str, object]:
    """Write the merged structure export of the shards' finished cases; return its manifest."""

    records: dict[tuple[str, str], str] = {}
    for path, result in zip(paths, results, strict=True):
        export = read_structure_export(path, cases=result["cases"])  # type: ignore[arg-type]
        if export.header != export_header(run_header(result)):
            raise DomainError(f"{path.name} was written for another run than its result")
        digests = {
            (str(case["record_id"]), str(case["track"])): case_digest(case)
            for case in result["cases"]  # type: ignore[attr-defined]
        }
        with path.open(encoding="utf-8", newline="\n") as handle:
            handle.readline()
            for raw in handle:
                text = raw.rstrip("\n")
                try:
                    value = json.loads(text)
                except json.JSONDecodeError:
                    continue
                key = (str(value.get("record_id")), str(value.get("track")))
                if digests.get(key) == value.get("case_sha256"):
                    records.setdefault(key, text)
        if set(digests) - set(records):
            raise DomainError(f"{path.name} lacks records of finished cases")
    with output.open("x", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(export_header(run_header(merged)), sort_keys=True,
                                allow_nan=False) + "\n")
        for case in merged["cases"]:  # type: ignore[attr-defined]
            handle.write(records[(str(case["record_id"]), str(case["track"]))] + "\n")
    check = read_structure_export(output, cases=merged["cases"])  # type: ignore[arg-type]
    if check.unused_records or check.ignored_lines:
        raise DomainError("the merged export has extra or torn lines")
    return {"file": output.name, "records_written": len(merged["cases"]),  # type: ignore[arg-type]
            "sha256": _sha256(output), "rule": "the shards' records, in the merged case order"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("shards", type=Path, nargs="+", help="the N shard result files")
    parser.add_argument("--output", type=Path, required=True, help="merged result (new file)")
    args = parser.parse_args()
    results = [json.loads(path.read_text()) for path in args.shards]
    merged = merge_results(results)
    merged["inputs"] = [{"file": str(path), "sha256": _sha256(path)} for path in args.shards]
    saved = ["structures" in result for result in results]
    if any(saved):
        if not all(saved):
            raise DomainError("only some shards saved structures")
        paths = [path.with_suffix(".structures.jsonl") for path in args.shards]
        merged["structures"] = merge_exports(
            paths, results, merged, args.output.with_suffix(".structures.jsonl")
        )
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(merged, handle, sort_keys=True, allow_nan=False, indent=1)
        handle.write("\n")
    print(json.dumps(merged["summary"], allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
