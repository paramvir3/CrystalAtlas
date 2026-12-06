"""Default CSP cover protocol ``top-classes-v1`` (owner decision 2026-11-24)."""

from __future__ import annotations

import importlib.util
import json
from dataclasses import replace
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from test_mixed_sampler import _assert_same_traces, _request  # noqa: E402
from test_padded_batching import mixed_model  # noqa: E402,F401 - pytest fixture

from crystalatlas.csp_protocol import (  # noqa: E402
    DEFAULT_CSP_COVER_PROTOCOL,
    TopClassAllocation,
    allocate_top_class_covers,
    attempt_plan,
    member_probabilities,
    sample_csp_attempts,
)
from crystalatlas.errors import DomainError  # noqa: E402
from crystalatlas.learned import LearnedCrystalGenerator  # noqa: E402
from crystalatlas.nn.cover_search import class_key, top_cover_classes  # noqa: E402
from crystalatlas.pipeline import GenerationMode  # noqa: E402

pytestmark = pytest.mark.ml

SCRIPT = (
    Path(__file__).resolve().parents[1]
    / "artifacts/peer_review_2026-11-20/phase_a/csp_allocation.py"
)


def _generator(model, sampler: str = "mixed-v1") -> LearnedCrystalGenerator:  # type: ignore[no-untyped-def]
    return LearnedCrystalGenerator(model, allow_untrained=True, geometry_sampler=sampler)


def test_the_default_is_top_classes_and_its_constants_are_checked() -> None:
    assert DEFAULT_CSP_COVER_PROTOCOL == "top-classes-v1"
    assert TopClassAllocation().to_manifest() == {
        "success": 0.443, "class_size_bound": 24, "max_covers": 20_000,
    }
    for bad in ({"success": 0.0}, {"success": 1.5}, {"success": True},
                {"class_size_bound": 0}, {"max_covers": 0}):
        with pytest.raises(DomainError):
            TopClassAllocation(**bad)  # type: ignore[arg-type]
    assert attempt_plan([2, 0, 1]) == (0, 0, 2)
    assert member_probabilities([0.0, 0.0]) == [0.5, 0.5]


def test_attempts_follow_the_exact_classes_and_the_greedy_plan(mixed_model) -> None:  # noqa: F811
    generator = _generator(mixed_model)
    request = _request(samples=12)
    allocated = allocate_top_class_covers(generator, request)
    sampler = generator._cover_sampler
    reference = top_cover_classes(sampler, request.composition, 12, class_size_bound=24)
    assert allocated.certified and allocated.certified == reference.certified
    assert allocated.class_log_masses == tuple(item.log_mass for item in reference.classes)
    assert sum(allocated.allocation) == 12
    assert allocated.class_ranks == tuple(i + 1 for i in attempt_plan(allocated.allocation))
    for sample, rank, member in zip(
        allocated.cover_samples, allocated.class_ranks, allocated.members, strict=True
    ):
        chosen = reference.classes[rank - 1]
        assert sample.cover == chosen.members[member]
        assert class_key(sampler, sample.cover) == class_key(sampler, chosen.canonical)
    again = allocate_top_class_covers(generator, request)
    assert again == allocated  # a function of the request alone


def test_the_default_reproduces_the_measured_top20_arm(mixed_model) -> None:  # noqa: F811
    spec = importlib.util.spec_from_file_location("phase_a_csp_allocation", SCRIPT)
    assert spec is not None and spec.loader is not None
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    generator = _generator(mixed_model)
    sampler = generator._cover_sampler
    request = _request(samples=script.K, seed=31)
    first = next(iter(sampler.covers_by_probability(request.composition))).cover
    entry = json.loads(json.dumps(script.class_entry(sampler, request.composition, first)))
    measured, ranks, members = script._allocated_covers(
        sampler, request.composition, entry, request.seed, None
    )
    allocated = allocate_top_class_covers(generator, request)
    assert [item.cover for item in allocated.cover_samples] == [item.cover for item in measured]
    assert list(allocated.class_ranks) == ranks and list(allocated.members) == members


@pytest.mark.parametrize("sampler", ("bucket-v1", "mixed-v1"))
def test_each_protocol_samples_its_own_covers(mixed_model, sampler: str) -> None:  # noqa: F811
    generator = _generator(mixed_model, sampler)
    request = _request()
    traces, none = sample_csp_attempts(generator, request, cover_protocol="iid-v1")
    assert none is None
    _assert_same_traces(mixed_model, traces, generator.sample(request), 0.0)
    traces, allocated = sample_csp_attempts(generator, request)
    assert allocated is not None
    _assert_same_traces(
        mixed_model,
        traces,
        generator.sample_given_covers(request, allocated.cover_samples),
        0.0,
    )
    with pytest.raises(DomainError, match="cover_protocol"):
        sample_csp_attempts(generator, request, cover_protocol="random")
    with pytest.raises(DomainError, match="CSP request"):
        sample_csp_attempts(generator, replace(request, mode=GenerationMode.DNG,
                                               composition=None))


def test_the_primitive_count_track_keeps_the_conditioned_support(mixed_model) -> None:  # noqa: F811
    generator = _generator(mixed_model)
    request = replace(_request(samples=12), primitive_atom_count=2)
    allocated = allocate_top_class_covers(generator, request)
    assert all(generator._meets_primitive_count(item.cover, 2)
               for item in allocated.cover_samples)
    sampler = generator._cover_sampler
    admitted = []
    for item in sampler.covers_by_probability(request.composition, primitive_atom_count=2):
        key = class_key(sampler, item.cover)
        if generator._meets_primitive_count(item.cover, 2) and key not in admitted:
            admitted.append(key)
    ranked = [class_key(sampler, sample.cover) for sample in allocated.cover_samples]
    assert set(ranked) <= set(admitted)


def test_an_exhausted_budget_is_used_and_reported(mixed_model) -> None:  # noqa: F811
    generator = _generator(mixed_model)
    allocated = allocate_top_class_covers(
        generator, _request(samples=12), TopClassAllocation(max_covers=2)
    )
    assert not allocated.certified and allocated.covers_examined == 2
    assert len(allocated.cover_samples) == 12
