"""Sharded CSP evaluation (``--shard I/N``) and its merge: the same cases as one run.

A case depends only on its record, track, protocol and checkpoint, so evaluating the strided
shards of a selection and merging them must give one run's cases and summaries (up to the
per-case wall times), and a merged structure export that the reader accepts for those cases.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


@pytest.fixture
def modules(monkeypatch: pytest.MonkeyPatch):  # type: ignore[no-untyped-def]
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(SCRIPTS))
    import csp_evaluation_v7
    import evaluate_csp_research_v7
    import merge_csp_shards_v7

    return csp_evaluation_v7, evaluate_csp_research_v7, merge_csp_shards_v7


def test_shard_parsing_and_selection(modules) -> None:  # type: ignore[no-untyped-def]
    from crystalatlas.errors import DomainError

    _, runner, _ = modules
    assert runner.parse_shard(None) is None
    assert runner.parse_shard("1/3") == (1, 3)
    for text in ("3/3", "-1/2", "1", "a/b", "1/0"):
        with pytest.raises(DomainError, match="shard"):
            runner.parse_shard(text)
    selection = tuple(f"r{index}" for index in range(7))
    assert runner.shard_selection(selection, None) == (selection, None)
    pieces = [runner.shard_selection(selection, (index, 3)) for index in range(3)]
    assert [list(piece[0]) for piece in pieces] == [
        ["r0", "r3", "r6"], ["r1", "r4"], ["r2", "r5"]
    ]
    assert {piece[1]["selection_sha256"] for piece in pieces} == {
        runner.selection_digest(selection)
    }


def _header(csp, generator, targets, *, shard=None):  # type: ignore[no-untyped-def]
    header = {
        "run": "/runs/tiny",
        "checkpoint_label": "after-geometry",
        "checkpoint_sha256": "0" * 64,
        "partition": "test",
        "record_ids": [target.record_id for target in targets],
        "protocol": csp.protocol(candidates=3, seed=11, likelihood_steps=2,
                                 tracks=csp.TRACKS, cover_protocol="iid-v1", allocation=None),
        "code": {"sha256": "1" * 64},
        "geometry_sampler": generator.geometry_sampler,
        "device": "cpu",
        "torch": "x",
    }
    if shard is not None:
        header["shard"] = shard
    return header


def _run(csp, generator, targets, header, export_path=None):  # type: ignore[no-untyped-def]
    from crystalatlas.csp_structure_export import StructureExportWriter

    writer = None
    if export_path is not None:
        writer = StructureExportWriter.create(export_path, header)
    result = csp.evaluate_csp(generator, targets, candidates=3, seed=11, likelihood_steps=2,
                              cover_protocol="iid-v1",
                              export=None if writer is None else writer.write)
    result.update(header)
    result.update(resumed_cases=0, ignored_progress_lines=0, wall_seconds_this_invocation=1.0)
    if writer is not None:
        result["structures"] = writer.manifest()
    return json.loads(json.dumps(result, allow_nan=False))


def _strip(case):  # type: ignore[no-untyped-def]
    return {key: value for key, value in case.items() if key != "seconds"}


def _summary(summary):  # type: ignore[no-untyped-def]
    return {track: {k: v for k, v in rates.items() if k != "seconds"}
            for track, rates in summary.items()}


@pytest.mark.ml
def test_merged_shards_are_the_unsharded_run(modules, tmp_path: Path) -> None:  # type: ignore[no-untyped-def]
    from test_csp_evaluation_v7 import _stored_target, _tiny_generator

    from crystalatlas.csp_structure_export import read_structure_export
    from crystalatlas.errors import DomainError

    csp, runner, merge = modules
    generator = _tiny_generator()
    targets = tuple(_stored_target(csp, generator, f"mp-{name}") for name in "abcde")
    selection = tuple(target.record_id for target in targets)
    single = _run(csp, generator, targets, _header(csp, generator, targets),
                  tmp_path / "single.structures.jsonl")
    shards = []
    for index in range(2):
        records, record = runner.shard_selection(selection, (index, 2))
        chosen = tuple(target for target in targets if target.record_id in records)
        header = _header(csp, generator, chosen, shard=record)
        shards.append(_run(csp, generator, chosen, header,
                           tmp_path / f"shard{index}.structures.jsonl"))
    merged = merge.merge_results(list(reversed(shards)))  # input order does not matter
    assert merged["record_ids"] == list(selection)
    assert [_strip(case) for case in merged["cases"]] == [_strip(c) for c in single["cases"]]
    assert _summary(merged["summary"]) == _summary(single["summary"])
    assert all(merged[key] == single[key] for key in merge.HEADER_KEYS)

    manifest = merge.merge_exports(
        [tmp_path / f"shard{index}.structures.jsonl" for index in range(2)],
        shards, merged, tmp_path / "merged.structures.jsonl",
    )
    assert manifest["records_written"] == len(single["cases"])
    export = read_structure_export(tmp_path / "merged.structures.jsonl", cases=merged["cases"])
    assert export.header["run"]["record_ids"] == list(selection)
    assert "shard" not in export.header["run"]
    reference = read_structure_export(tmp_path / "single.structures.jsonl")

    def arrays(case):  # type: ignore[no-untyped-def]
        return [
            None if entry.structure is None else (
                entry.structure.lattice.tobytes(),
                entry.structure.fractional_positions.tobytes(),
                entry.structure.atomic_numbers.tobytes(),
            )
            for entry in case.structures
        ]

    assert set(export.cases) == set(reference.cases)
    for key, case in export.cases.items():
        assert arrays(case) == arrays(reference.cases[key])  # bit for bit

    # The checks: a missing shard, a repeated index, another header, a tampered list.
    with pytest.raises(DomainError, match="indices"):
        merge.merge_results(shards[:1])
    with pytest.raises(DomainError, match="indices"):
        merge.merge_results([shards[0], shards[0]])
    other = dict(shards[1], checkpoint_sha256="2" * 64)
    with pytest.raises(DomainError, match="headers"):
        merge.merge_results([shards[0], other])
    swapped = dict(shards[1], record_ids=list(reversed(shards[1]["record_ids"])))
    with pytest.raises(DomainError, match="rebuild"):
        merge.merge_results([shards[0], swapped])
    with pytest.raises(DomainError, match="shard result"):
        merge.merge_results([single])
    short = dict(shards[1], cases=shards[1]["cases"][:-1])
    with pytest.raises(DomainError, match="exactly its records"):
        merge.merge_results([shards[0], short])


def test_anti_annealing_option_parsing(modules) -> None:  # type: ignore[no-untyped-def]
    """``--velocity-anti-annealing S_LATTICE,S_TORUS`` (review 2026-12-06, 5.3(d))."""

    from crystalatlas.errors import DomainError

    _, runner, _ = modules
    assert runner.parse_anti_annealing(None) is None
    assert runner.parse_anti_annealing("0,5") == (0.0, 5.0)
    assert runner.parse_anti_annealing("1.5,2.5") == (1.5, 2.5)
    for text in ("5", "1,2,3", "-1,0", "nan,1", "inf,0", "a,b", ""):
        with pytest.raises(DomainError, match="anti-annealing"):
            runner.parse_anti_annealing(text)
