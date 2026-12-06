"""Opt-in sampling step count ``sampling_ode_steps`` (review 2026-11-20, M3)."""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from test_mixed_sampler import _assert_same_traces, _request  # noqa: E402
from test_padded_batching import mixed_model  # noqa: E402,F401 - pytest fixture

from crystalatlas.errors import DomainError  # noqa: E402
from crystalatlas.learned import LearnedCrystalGenerator  # noqa: E402

pytestmark = pytest.mark.ml


def test_the_override_is_off_by_default_and_validated(mixed_model) -> None:  # type: ignore[no-untyped-def]  # noqa: F811,E501
    generator = LearnedCrystalGenerator(mixed_model, allow_untrained=True)
    assert generator.sampling_ode_steps is None
    for value in (0, -3, 1.5, True, "64"):
        with pytest.raises(DomainError, match="sampling_ode_steps"):
            generator.sampling_ode_steps = value  # type: ignore[assignment]


@pytest.mark.parametrize("sampler", ("bucket-v1", "mixed-v1"))
def test_the_declared_count_changes_nothing_and_another_changes_only_geometry(  # noqa: F811
    mixed_model, sampler: str  # noqa: F811
) -> None:
    declared = mixed_model.scientific_config.numerics.ode_steps
    reference = LearnedCrystalGenerator(
        mixed_model, allow_untrained=True, geometry_sampler=sampler
    ).sample(_request())
    same = LearnedCrystalGenerator(
        mixed_model,
        allow_untrained=True,
        geometry_sampler=sampler,
        sampling_ode_steps=declared,
    ).sample(_request())
    _assert_same_traces(mixed_model, same, reference, 0.0)
    coarse = LearnedCrystalGenerator(
        mixed_model,
        allow_untrained=True,
        geometry_sampler=sampler,
        sampling_ode_steps=max(1, declared // 4),
    ).sample(_request())
    moved = False
    for trace, base in zip(coarse, reference, strict=True):
        if not (trace.succeeded and base.succeeded):
            continue
        assert trace.sample.cover_sample == base.sample.cover_sample
        moved |= not np.allclose(
            trace.sample.geometry.lattice_latent, base.sample.geometry.lattice_latent
        )
    assert moved
