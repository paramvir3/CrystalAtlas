"""Opt-in velocity anti-annealing of sampling (review 2026-12-06, section 5.3(d)).

The sampler integrates ``dq/dt = (1 + s t) v_t(q)``, with one ``s`` for the lattice
block and one for the torus block.  The law is biased toward the modes, so it is a
separate, declared sampler; ``None`` (the default) leaves every draw and every value
unchanged.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from test_mixed_sampler import _assert_same_traces, _request  # noqa: E402
from test_padded_batching import mixed_model  # noqa: E402,F401 - pytest fixture

from crystalatlas.errors import DomainError  # noqa: E402
from crystalatlas.flow import FlowVelocity, anti_annealed_field  # noqa: E402
from crystalatlas.learned import LearnedCrystalGenerator  # noqa: E402

pytestmark = pytest.mark.ml


def test_the_wrapped_field_scales_each_block_by_one_plus_s_t() -> None:
    z = torch.tensor([[0.3, -1.2]], dtype=torch.float64)
    eta = torch.tensor([[0.1, 0.4, 0.7]], dtype=torch.float64)

    def field(time, z_value, eta_value):  # type: ignore[no-untyped-def]
        return FlowVelocity(z=z_value * 2.0 + time, eta=eta_value - time)

    wrapped = anti_annealed_field(field, lattice=3.0, torus=5.0)
    for t in (0.0, 0.25, 0.9):
        time = torch.tensor(t, dtype=torch.float64)
        plain = field(time, z, eta)
        scaled = wrapped(time, z, eta)
        assert torch.equal(scaled.z, plain.z * (1.0 + 3.0 * t))
        assert torch.equal(scaled.eta, plain.eta * (1.0 + 5.0 * t))


def test_zero_scales_return_the_field_itself() -> None:
    def field(time, z_value, eta_value):  # type: ignore[no-untyped-def]
        return FlowVelocity(z=z_value, eta=eta_value)

    assert anti_annealed_field(field, lattice=0.0, torus=0.0) is field


@pytest.mark.parametrize(
    "value", ((-0.1, 0.0), (0.0, math.inf), (math.nan, 1.0), (1.0,), "5", (True, 1.0))
)
def test_the_setting_is_off_by_default_and_validated(mixed_model, value) -> None:  # type: ignore[no-untyped-def]  # noqa: F811,E501
    generator = LearnedCrystalGenerator(mixed_model, allow_untrained=True)
    assert generator.velocity_anti_annealing is None
    with pytest.raises(DomainError, match="velocity_anti_annealing"):
        generator.velocity_anti_annealing = value


@pytest.mark.parametrize("sampler", ("bucket-v1", "mixed-v1"))
def test_zero_changes_nothing_and_a_scale_changes_only_geometry(  # noqa: F811
    mixed_model, sampler: str  # noqa: F811
) -> None:
    reference = LearnedCrystalGenerator(
        mixed_model, allow_untrained=True, geometry_sampler=sampler
    ).sample(_request())
    zero = LearnedCrystalGenerator(
        mixed_model,
        allow_untrained=True,
        geometry_sampler=sampler,
        velocity_anti_annealing=(0.0, 0.0),
    ).sample(_request())
    _assert_same_traces(mixed_model, zero, reference, 0.0)
    annealed = LearnedCrystalGenerator(
        mixed_model,
        allow_untrained=True,
        geometry_sampler=sampler,
        velocity_anti_annealing=(2.0, 5.0),
    ).sample(_request())
    moved = False
    for trace, base in zip(annealed, reference, strict=True):
        if not (trace.succeeded and base.succeeded):
            continue
        assert trace.sample.cover_sample == base.sample.cover_sample
        moved |= not np.allclose(
            trace.sample.geometry.lattice_latent, base.sample.geometry.lattice_latent
        )
    assert moved
