"""Phase A CSP allocation script (review 2026-11-20, M6): attempt plan, member law, report."""

from __future__ import annotations

import importlib.util
import json
import math
from collections import Counter
from pathlib import Path

import pytest

SCRIPT = (
    Path(__file__).resolve().parents[1]
    / "artifacts/peer_review_2026-11-20/phase_a/csp_allocation.py"
)


@pytest.fixture(scope="module")
def script():  # type: ignore[no-untyped-def]
    spec = importlib.util.spec_from_file_location("phase_a_csp_allocation", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_plan_spends_each_class_its_attempts_in_rank_order(script) -> None:  # type: ignore[no-untyped-def]
    assert script.attempt_plan([2, 0, 1]) == (0, 0, 2)
    assert script.attempt_plan([]) == ()
    for bad in ([1, -1], [True], [1.0]):
        with pytest.raises(ValueError):
            script.attempt_plan(bad)


def test_member_weights_are_the_conditional_law_of_the_class(script) -> None:  # type: ignore[no-untyped-def]
    assert script.member_probabilities([math.log(0.2), math.log(0.6)]) == pytest.approx(
        [0.25, 0.75], abs=1e-15
    )
    assert script.member_probabilities([-1000.0, -1000.0]) == [0.5, 0.5]


def _case(record_id: str, replicate: int, arm: str, matches: list[int],
          target: set[int]) -> dict[str, object]:
    return {
        "record_id": record_id, "replicate": replicate, "arm": arm,
        "match_count": len(matches), "matches": matches,
        "first": {"match": 0 in matches}, "consensus": {"match": bool(matches)},
        "valid": 20, "distinct_tables": 3, "replay_consistent": True,
        "attempt_in_target_class": [index in target for index in range(20)],
    }


def test_the_report_pairs_arms_by_record_and_averages_replicates(script) -> None:  # type: ignore[no-untyped-def]
    cases = [
        _case("a", 0, "top20", [0], {0}), _case("a", 1, "top20", [3], {3}),
        _case("a", 0, "iid", [5], set()), _case("a", 1, "iid", [], set()),
        _case("b", 0, "top20", [], set()), _case("b", 1, "top20", [], set()),
        _case("b", 0, "iid", [], set()), _case("b", 1, "iid", [], set()),
        _case("c", 0, "top20", [1], {1}), _case("c", 1, "top20", [], set()),
        _case("c", 0, "iid", [], set()), _case("c", 1, "iid", [2], {2}),
    ]
    result = script.report({"record_ids": ["a", "b", "c"], "replicates": 2, "cases": cases})
    rates = result["rates"]["match_at_20"]
    assert rates["top20"] == pytest.approx(0.5) and rates["iid"] == pytest.approx(1 / 3)
    # Per-record differences 0.5, 0, 0: mean 1/6, sample sd sqrt(1/12), SE 1/6.
    primary = result["P_C1_match_at_20"]
    assert primary["mean"] == pytest.approx(1 / 6)
    assert primary["se"] == pytest.approx(math.sqrt(1 / 12) / math.sqrt(3))
    assert primary["verdict"] == "N"
    assert result["rates"]["matches_in_target_class"]["top20"] == pytest.approx(0.5)
    assert result["rates"]["matches_in_other_classes"]["iid"] == pytest.approx(1 / 6)
    assert result["stops"]["SC2_replay_inconsistent_cases"] == 0
    with pytest.raises(SystemExit, match="missing"):
        script.report({"record_ids": ["a", "b", "c"], "replicates": 2, "cases": cases[:-1]})


def test_verdicts_follow_the_registered_two_standard_error_rule(script) -> None:  # type: ignore[no-untyped-def]
    assert script.verdict({"mean": 0.21, "se": 0.1}) == "S"
    assert script.verdict({"mean": 0.2, "se": 0.1}) == "N"
    assert script.verdict({"mean": -0.21, "se": 0.1}) == "H"


@pytest.mark.ml
def test_allocated_covers_follow_the_plan_and_the_member_law(script) -> None:  # type: ignore[no-untyped-def]
    pytest.importorskip("torch")
    from test_cover_exact_search import _sampler

    from crystalatlas.composition import Composition
    from crystalatlas.nn.cover_search import class_key

    sampler = _sampler()
    composition = Composition(((8, 2), (14, 1)))
    target = next(iter(sampler.covers_by_probability(composition))).cover
    entry = json.loads(json.dumps(script.class_entry(sampler, composition, target)))
    assert entry["certified"] and entry["target_rank"] == 1
    assert sum(entry["allocation"]) == script.K
    samples, ranks, members = script._allocated_covers(sampler, composition, entry, 99, None)
    assert ranks == [index + 1 for index in script.attempt_plan(entry["allocation"])]
    for sample, rank, member in zip(samples, ranks, members, strict=True):
        listed = entry["classes"][rank - 1]
        assert json.loads(json.dumps(script._key_json(class_key(sampler, sample.cover)))) == (
            listed["key"]
        )
        assert sample.log_probability == pytest.approx(
            listed["members"][member]["log_probability"], abs=1e-5
        )
    again = script._allocated_covers(sampler, composition, entry, 99, None)
    assert [item.cover for item in again[0]] == [item.cover for item in samples]

    # The member of a multi-member class is drawn from pi(member | class).
    index = next(i for i, item in enumerate(entry["classes"])
                 if len(item["members"]) > 1 and item["attempts"] > 0)
    expected = script.member_probabilities(
        [item["log_probability"] for item in entry["classes"][index]["members"]]
    )
    counts: Counter[int] = Counter()
    draws = 0
    for seed in range(150):
        _, ranks, members = script._allocated_covers(sampler, composition, entry, seed, None)
        for rank, member in zip(ranks, members, strict=True):
            if rank == index + 1:
                counts[member] += 1
                draws += 1
    for member, probability in enumerate(expected):
        bound = 5 * math.sqrt(probability * (1 - probability) / draws)
        assert abs(counts[member] / draws - probability) <= bound
