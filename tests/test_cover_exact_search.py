"""Exact cover log-probabilities and best-first enumeration (review 2026-11-20, M6)."""

from __future__ import annotations

import math

import pytest

torch = pytest.importorskip("torch")

from crystalatlas.catalogue import MINIMAL_CATALOGUE  # noqa: E402
from crystalatlas.composition import Composition  # noqa: E402
from crystalatlas.cover_legality import legal_settings  # noqa: E402
from crystalatlas.errors import DomainError, ResourceLimitError  # noqa: E402
from crystalatlas.nn.cover_sampling import (  # noqa: E402
    FactorTemperatures,
    NeuralCoverSampler,
)
from crystalatlas.nn.selector import (  # noqa: E402
    ArithmeticCoverSelector,
    CoverSelectorConfig,
)

pytestmark = pytest.mark.ml

COMPOSITIONS = (Composition(((8, 1),)), Composition(((8, 2), (14, 1))))


def _sampler(max_raw_atoms: int = 6) -> NeuralCoverSampler:
    torch.manual_seed(59)
    model = ArithmeticCoverSelector(
        CoverSelectorConfig(
            num_nu_choices=4,
            num_space_groups=230,
            row_feature_dim=6,
            model_dim=24,
            num_heads=4,
            num_layers=2,
            feedforward_dim=48,
        )
    ).eval()
    return NeuralCoverSampler(model, catalogue=MINIMAL_CATALOGUE, max_raw_atoms=max_raw_atoms)


def _legal_cover_count(sampler: NeuralCoverSampler, composition: Composition) -> int:
    total = 0
    for nu in sampler.feasible_nu(composition):
        for setting in legal_settings(
            composition,
            nu,
            sampler._settings,
            bound=sampler.atom_bound,
            oracle=sampler._oracle,
        ):
            total += sampler._oracle(composition, nu, setting).completion_count_from(0)
    return total


@pytest.mark.parametrize("composition", COMPOSITIONS)
def test_enumeration_is_complete_ordered_and_normalized(composition: Composition) -> None:
    sampler = _sampler()
    ranked = list(sampler.covers_by_probability(composition))
    assert len(ranked) == _legal_cover_count(sampler, composition)
    assert len({item.cover for item in ranked}) == len(ranked)
    values = [item.log_probability for item in ranked]
    assert all(later <= earlier for earlier, later in zip(values, values[1:], strict=False))
    for item, following in zip(ranked, [*ranked[1:], None], strict=True):
        bound = item.frontier_log_bound
        assert following is None or following.log_probability <= bound + 1e-12
    assert math.isclose(math.fsum(math.exp(value) for value in values), 1.0, abs_tol=1e-5)


@pytest.mark.parametrize("composition", COMPOSITIONS)
def test_enumeration_agrees_with_teacher_forced_and_sampled_values(
    composition: Composition,
) -> None:
    sampler = _sampler()
    for item in list(sampler.covers_by_probability(composition))[:25]:
        exact = sampler.cover_log_probability(composition, item.cover)
        assert math.isclose(exact.total, item.log_probability, abs_tol=1e-5)
    generator = torch.Generator().manual_seed(7)
    for _ in range(10):
        drawn = sampler.sample(composition, generator=generator)
        exact = sampler.cover_log_probability(composition, drawn.cover)
        assert math.isclose(exact.total, min(drawn.log_probability, 0.0), abs_tol=1e-5)


def test_temperatures_keep_the_law_normalized() -> None:
    sampler = _sampler()
    composition = COMPOSITIONS[1]
    temperatures = FactorTemperatures(nu=0.5, group=2.0, rows=1.7)
    values = [
        item.log_probability
        for item in sampler.covers_by_probability(composition, temperatures=temperatures)
    ]
    assert math.isclose(math.fsum(math.exp(value) for value in values), 1.0, abs_tol=1e-5)
    with pytest.raises(DomainError):
        FactorTemperatures(rows=0.0)


def test_search_budget_and_support_are_enforced() -> None:
    sampler = _sampler()
    composition = COMPOSITIONS[1]
    with pytest.raises(ResourceLimitError):
        list(sampler.covers_by_probability(composition, max_expansions=2))
    other = next(iter(sampler.covers_by_probability(COMPOSITIONS[0]))).cover
    with pytest.raises(DomainError):
        sampler.cover_log_probability(composition, other)


@pytest.mark.parametrize("composition", COMPOSITIONS)
def test_cover_sample_rebuilds_the_samplers_record(composition: Composition) -> None:
    sampler = _sampler()
    generator = torch.Generator().manual_seed(11)
    for _ in range(10):
        drawn = sampler.sample(composition, generator=generator)
        rebuilt = sampler.cover_sample(composition, drawn.cover)
        assert rebuilt.cover == drawn.cover
        assert rebuilt.rows == drawn.rows
        assert rebuilt.occupation == drawn.occupation
        assert rebuilt.generic_translation_rejections == 0
        assert math.isclose(
            rebuilt.log_probability, min(drawn.log_probability, 0.0), abs_tol=1e-5
        )
    for item in list(sampler.covers_by_probability(composition))[:10]:
        rebuilt = sampler.cover_sample(composition, item.cover)
        assert (rebuilt.rows, rebuilt.occupation) == (item.rows, item.occupation)
        assert math.isclose(rebuilt.log_probability, item.log_probability, abs_tol=1e-5)
    foreign = COMPOSITIONS[1] if composition == COMPOSITIONS[0] else COMPOSITIONS[0]
    with pytest.raises(DomainError):
        sampler.cover_sample(
            composition, next(iter(sampler.covers_by_probability(foreign))).cover
        )
