"""Exact top-K cover classes and greedy allocation (review 2026-11-20, C1 and M6)."""

from __future__ import annotations

import itertools
import math
import random

import pytest

torch = pytest.importorskip("torch")

from test_cover_exact_search import _sampler  # noqa: E402

from crystalatlas.composition import Composition  # noqa: E402
from crystalatlas.errors import DomainError  # noqa: E402
from crystalatlas.nn.cover_search import (  # noqa: E402
    allocate_attempts,
    class_key,
    expected_classes_hit,
    top_cover_classes,
)

pytestmark = pytest.mark.ml

COMPOSITION = Composition(((8, 2), (14, 1)))


def _brute_force_classes(sampler, composition):  # type: ignore[no-untyped-def]
    masses: dict[object, float] = {}
    for item in sampler.covers_by_probability(composition):
        key = class_key(sampler, item.cover)
        masses[key] = masses.get(key, 0.0) + math.exp(item.log_probability)
    return sorted(masses.items(), key=lambda pair: -pair[1])


def test_class_masses_are_normalized_and_classes_are_nontrivial() -> None:
    sampler = _sampler()
    ranked = _brute_force_classes(sampler, COMPOSITION)
    assert math.isclose(math.fsum(mass for _, mass in ranked), 1.0, abs_tol=1e-5)
    covers = sum(1 for _ in sampler.covers_by_probability(COMPOSITION))
    assert len(ranked) < covers  # P-1 inversion centres merge tables


@pytest.mark.parametrize("k", (1, 3, 10))
def test_certified_top_classes_equal_brute_force(k: int) -> None:
    sampler = _sampler()
    expected = _brute_force_classes(sampler, COMPOSITION)[:k]
    result = top_cover_classes(sampler, COMPOSITION, k, class_size_bound=8)
    assert result.certified
    assert [class_key(sampler, value.canonical) for value in result.classes] == [
        key for key, _ in expected
    ]
    for value, (_, mass) in zip(result.classes, expected, strict=True):
        assert math.isclose(math.exp(value.log_mass), mass, rel_tol=1e-5)
    assert result.covers_examined <= sum(1 for _ in sampler.covers_by_probability(COMPOSITION))


def test_uncertified_result_is_reported() -> None:
    sampler = _sampler()
    result = top_cover_classes(sampler, COMPOSITION, 10, class_size_bound=8, max_covers=3)
    assert not result.certified
    assert result.covers_examined == 3


@pytest.mark.parametrize("seed", range(5))
def test_greedy_allocation_is_optimal(seed: int) -> None:
    generator = random.Random(seed)
    masses = [math.log(generator.uniform(0.01, 1.0)) for _ in range(4)]
    rates = [generator.uniform(0.05, 1.0) for _ in range(4)]
    budget = 5
    greedy = allocate_attempts(masses, rates, budget)
    assert sum(greedy) == budget
    best = max(
        expected_classes_hit(masses, rates, split)
        for split in itertools.product(range(budget + 1), repeat=4)
        if sum(split) == budget
    )
    assert math.isclose(expected_classes_hit(masses, rates, greedy), best, rel_tol=1e-12)


def test_allocation_with_certain_success_takes_the_top_classes() -> None:
    masses = [math.log(value) for value in (0.4, 0.3, 0.2, 0.1)]
    assert allocate_attempts(masses, 1.0, 3) == (1, 1, 1, 0)
    with pytest.raises(DomainError):
        allocate_attempts(masses, 0.0, 3)


def test_accepted_classes_equal_brute_force_over_the_accepted_covers() -> None:
    sampler = _sampler()
    ranked = _brute_force_classes(sampler, COMPOSITION)
    rejected = ranked[0][0]  # the most probable class is rejected as a whole

    def accept(cover) -> bool:  # type: ignore[no-untyped-def]
        return class_key(sampler, cover) != rejected

    expected = [key for key, _ in ranked if key != rejected][:3]
    result = top_cover_classes(sampler, COMPOSITION, 3, class_size_bound=8, accept=accept)
    assert result.certified
    assert [class_key(sampler, value.canonical) for value in result.classes] == expected
