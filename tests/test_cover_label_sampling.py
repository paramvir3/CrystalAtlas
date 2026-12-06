"""Class-canonical covers at sampling (review 2026-11-20, C1 Fix A).

Under ``cover_label_policy="class-canonical-v1"`` every cover is replaced by
the canonical member of its proper-normalizer class before the geometry is
sampled, and its record carries the exact class mass.  The default draws and
integrates exactly as before; the map draws no random number, so the policy
changes the covers and nothing else.
"""

from __future__ import annotations

import math

import pytest

torch = pytest.importorskip("torch")

from test_mixed_sampler import _assert_same_traces, _request  # noqa: E402
from test_padded_batching import mixed_model  # noqa: E402,F401 - pytest fixture

from crystalatlas.cover_classes import equivalent_covers  # noqa: E402
from crystalatlas.cover_labels import CLASS_CANONICAL_V1, class_canonical_cover  # noqa: E402
from crystalatlas.errors import DomainError  # noqa: E402
from crystalatlas.learned import LearnedCrystalGenerator  # noqa: E402

pytestmark = pytest.mark.ml


def _log_sum_exp(values: list[float]) -> float:
    top = max(values)
    return top + math.log(math.fsum(math.exp(value - top) for value in values))


def test_the_policy_is_off_by_default_and_validated(mixed_model) -> None:  # type: ignore[no-untyped-def]  # noqa: F811,E501
    generator = LearnedCrystalGenerator(mixed_model, allow_untrained=True)
    assert generator.cover_label_policy == "origin-rule-v1"
    generator.cover_label_policy = CLASS_CANONICAL_V1
    assert generator.cover_label_policy == CLASS_CANONICAL_V1
    for value in ("class-canonical", None, 1):
        with pytest.raises(DomainError, match="cover label policy"):
            generator.cover_label_policy = value  # type: ignore[assignment]
    with pytest.raises(DomainError, match="cover label policy"):
        LearnedCrystalGenerator(mixed_model, allow_untrained=True, cover_label_policy="v2")


def test_the_default_policy_changes_nothing(mixed_model) -> None:  # type: ignore[no-untyped-def]  # noqa: F811,E501
    implicit = LearnedCrystalGenerator(mixed_model, allow_untrained=True)
    explicit = LearnedCrystalGenerator(
        mixed_model, allow_untrained=True, cover_label_policy="origin-rule-v1"
    )
    _assert_same_traces(
        mixed_model, explicit.sample(_request()), implicit.sample(_request()), 0.0
    )


@pytest.mark.parametrize("geometry_sampler", ("bucket-v1", "mixed-v1"))
def test_covers_become_canonical_and_carry_the_class_mass(  # type: ignore[no-untyped-def]
    mixed_model,  # noqa: F811 - pytest fixture
    geometry_sampler,
) -> None:
    request = _request()
    default = LearnedCrystalGenerator(
        mixed_model, allow_untrained=True, geometry_sampler=geometry_sampler
    )
    canonical = LearnedCrystalGenerator(
        mixed_model,
        allow_untrained=True,
        geometry_sampler=geometry_sampler,
        cover_label_policy=CLASS_CANONICAL_V1,
    )
    drawn = default.sample(request)
    mapped = canonical.sample(request)
    sampler = mixed_model.cover_sampler()
    catalogue = mixed_model.catalogue
    moved = 0
    for before, after in zip(drawn, mapped, strict=True):
        assert before.succeeded and after.succeeded
        setting = catalogue.get(before.sample.cover_sample.cover.space_group)
        expected = class_canonical_cover(setting, before.sample.cover_sample.cover)
        record = after.sample.cover_sample
        assert record.cover == expected
        moved += expected != before.sample.cover_sample.cover
        members = equivalent_covers(setting, expected)
        assert members[0] == expected
        mass = _log_sum_exp(
            [
                sampler.cover_log_probability(request.composition, member).total
                for member in members
            ]
        )
        assert record.log_probability == pytest.approx(mass, abs=1e-9)
        own = sampler.cover_sample(request.composition, expected)
        assert (record.rows, record.occupation) == (own.rows, own.occupation)
        assert record.log_probability >= own.log_probability - 1e-12
    assert moved > 0  # the untrained selector draws non-canonical members
    # Only the covers change: the geometry of the canonical run is the default
    # generator's geometry on the same covers, bit for bit.
    covers = [trace.sample.cover_sample for trace in mapped]
    _assert_same_traces(mixed_model, mapped, default.sample_given_covers(request, covers), 0.0)
    # Given covers are mapped too, so the draws of ``sample`` reproduce its traces.
    given = canonical.sample_given_covers(
        request, [trace.sample.cover_sample for trace in drawn]
    )
    _assert_same_traces(mixed_model, given, mapped, 0.0)


def test_map_selection_reads_one_mass_per_class(mixed_model) -> None:  # type: ignore[no-untyped-def]  # noqa: F811,E501
    canonical = LearnedCrystalGenerator(
        mixed_model, allow_untrained=True, cover_label_policy=CLASS_CANONICAL_V1
    )
    samples = [
        trace.sample for trace in canonical.sample(_request(samples=6)) if trace.succeeded
    ]
    choice = canonical.select_map_sample(samples, num_steps=4)
    chosen = samples[choice.sample_index].cover_sample
    assert choice.log_cover == chosen.log_probability
    assert choice.log_cover == max(sample.cover_sample.log_probability for sample in samples)
