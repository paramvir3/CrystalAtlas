"""Oracle distillation and the toy trainer's targets (review 2026-11-20, M2).

``TinyFlowOracle.velocity_at_times`` is the exact marginal velocity with one time per
state, the regression target of ``train_on_toy(target="oracle")``.  It must equal the
scalar oracle state by state: the lattice part is the same elementwise arithmetic and
the torus series is summed directly over its modes instead of axis by axis, in the
given basis instead of the LLL-reduced one (the phase ``n . a`` is frame-invariant).
The two-parameter toy has an unreduced basis, so the frame change is exercised.

The trainer tests check that

* the default target is the legacy trainer bit for bit;
* ``rao-blackwell`` regresses the objective's ``rao-blackwell-v1`` loss on the same
  draws, whose sampled loss is the default loss;
* ``oracle`` regresses the production-metric distance to ``v*`` on the oracle's
  path samples, computed here independently with the scalar oracle; and
* the options are validated.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

torch = pytest.importorskip("torch")

import test_flow_oracle as deterministic  # noqa: E402
from test_flow_oracle_learned import _model, _toy  # noqa: E402

from crystalatlas.errors import DomainError  # noqa: E402
from crystalatlas.flow_oracle import TinyFlowOracle  # noqa: E402
from crystalatlas.flow_oracle_learned import (  # noqa: E402
    TOY_TRAINING_TARGETS,
    LearnedToyField,
    _metric_norm,
    toy_oracle,
    train_on_toy,
    velocity_relative_error,
)
from crystalatlas.learned import LearnedCrystalGenerator  # noqa: E402

pytestmark = pytest.mark.ml

F64 = torch.float64


def _cartesian_two_parameter() -> TinyFlowOracle:
    covariances = [
        torch.tensor([[0.040, 0.008], [0.008, 0.030]], dtype=F64),
        torch.tensor([[0.036, -0.006], [-0.006, 0.044]], dtype=F64),
        torch.tensor([[0.032, 0.004], [0.004, 0.038]], dtype=F64),
    ]
    return deterministic.two_parameter_toy(sigma_eta=None, eta_covariances=covariances)


def _learned_oracle() -> TinyFlowOracle:
    model = _model()
    return toy_oracle(model, _toy(model))


ORACLES = {
    "one-orbit": deterministic.one_orbit_toy,
    "two-parameter": deterministic.two_parameter_toy,
    "two-parameter-cartesian": _cartesian_two_parameter,
    "learned-toy": _learned_oracle,
}


@pytest.mark.parametrize("name", sorted(ORACLES))
def test_velocity_at_times_equals_the_scalar_oracle(name: str) -> None:
    oracle = ORACLES[name]()
    generator = torch.Generator().manual_seed(11)
    time = torch.cat(
        (
            torch.tensor([0.0, 1e-9, 0.5, 0.999, 0.999999], dtype=F64),
            torch.rand(59, generator=generator, dtype=F64),
        )
    )
    path = oracle.sample_paths(time, generator=generator)
    z, eta = path.state.z, path.state.eta
    batched = oracle.velocity_at_times(time, z, eta)
    log_density = oracle._mixture_at_times(time, z, eta)[0]
    for index, value in enumerate(time):
        single = oracle.velocity(value, z[index : index + 1], eta[index : index + 1])
        scale = 1.0 + float(torch.cat((single.z, single.eta), dim=1).abs().max())
        assert float((batched.z[index] - single.z[0]).abs().max()) <= 1e-12 * scale
        assert float((batched.eta[index] - single.eta[0]).abs().max()) <= 1e-12 * scale
        expected = oracle.log_density(value, z[index : index + 1], eta[index : index + 1])
        assert abs(float(log_density[index] - expected[0])) <= 1e-12 * (
            1.0 + abs(float(expected[0]))
        )


def test_velocity_at_times_does_not_depend_on_the_chunking() -> None:
    import crystalatlas.flow_oracle as module

    oracle = deterministic.two_parameter_toy()
    generator = torch.Generator().manual_seed(5)
    time = torch.rand(37, generator=generator, dtype=F64)
    path = oracle.sample_paths(time, generator=generator)
    whole = oracle.velocity_at_times(time, path.state.z, path.state.eta)
    budget = module._DIRECT_BUDGET
    try:
        # One state per chunk: the chunks are concatenated in order.  Vectorized
        # reductions may round differently by shape, so equality is to 1e-14.
        module._DIRECT_BUDGET = 1
        pieces = oracle.velocity_at_times(time, path.state.z, path.state.eta)
    finally:
        module._DIRECT_BUDGET = budget
    torch.testing.assert_close(pieces.z, whole.z, rtol=1e-14, atol=1e-15)
    torch.testing.assert_close(pieces.eta, whole.eta, rtol=1e-14, atol=1e-15)


def test_velocity_at_times_requires_one_time_per_state() -> None:
    oracle = deterministic.one_orbit_toy()
    z = torch.zeros(3, 1, dtype=F64)
    eta = torch.full((3, 1), 0.25, dtype=F64)
    with pytest.raises(DomainError, match="one time per state"):
        oracle.velocity_at_times(torch.tensor(0.5, dtype=F64), z, eta)
    with pytest.raises(DomainError, match="one time per state"):
        oracle.velocity_at_times(torch.full((2,), 0.5, dtype=F64), z, eta)


def _state_bytes(model) -> list[bytes]:  # type: ignore[no-untyped-def]
    return [
        value.detach().cpu().numpy().tobytes()
        for _, value in sorted(model.geometry_field.state_dict().items())
    ]


def test_default_target_is_the_legacy_trainer() -> None:
    options = dict(steps=3, batch_size=4, learning_rate=1e-3, final_learning_rate=1e-5, seed=7)
    legacy, explicit = _model(), _model()
    toy = _toy(legacy)
    first = train_on_toy(legacy, toy, **options)  # type: ignore[arg-type]
    second = train_on_toy(explicit, toy, target="sampled", **options)  # type: ignore[arg-type]
    assert [x.hex() for x in first] == [x.hex() for x in second]
    assert _state_bytes(legacy) == _state_bytes(explicit)


def _objective_draws(model, toy, seed: int, batch: int, **options):  # type: ignore[no-untyped-def]
    """The first step's objective, replayed from the trainer's generator sequence."""

    generator = LearnedCrystalGenerator(model, allow_untrained=True)
    parameter = next(model.geometry_field.parameters())
    stream = torch.Generator(device=parameter.device).manual_seed(seed)
    records = torch.randint(
        len(toy.scaffolds), (batch,), generator=stream, device=parameter.device
    ).tolist()
    time = torch.rand(batch, generator=stream, dtype=parameter.dtype, device=parameter.device)
    model.geometry_field.train()
    return generator.geometry_cfm_objective_batch(
        tuple(toy.scaffolds[index] for index in records),
        tuple(toy.metrics[index] for index in records),
        time=time,
        sigma_z=toy.sigma_z,
        sigma_eta=toy.sigma_eta,
        generator=stream,
        geometry_field=model.geometry_field,
        **options,
    )


def test_rao_blackwell_target_regresses_the_objectives_conditional_loss() -> None:
    model = _model()
    toy = _toy(model)
    replay = _objective_draws(model, toy, 9, 6, cfm_target="rao-blackwell-v1")
    assert replay.sampled_loss is not None
    expected = float(replay.loss.per_sample.mean())
    sampled = float(replay.sampled_loss.per_sample.mean())
    rao = train_on_toy(
        _model(), toy, steps=1, batch_size=6, learning_rate=1e-3, seed=9, target="rao-blackwell"
    )
    legacy = train_on_toy(_model(), toy, steps=1, batch_size=6, learning_rate=1e-3, seed=9)
    assert rao[0].hex() == expected.hex()
    assert legacy[0].hex() == sampled.hex()
    assert rao[0] != legacy[0]


def test_oracle_target_is_the_metric_distance_to_the_exact_velocity() -> None:
    model = _model()
    toy = _toy(model)
    oracle = toy_oracle(model, toy)
    batch, seed = 12, 21
    stream = torch.Generator().manual_seed(seed)
    time = torch.rand(batch, generator=stream, dtype=F64)
    path = oracle.sample_paths(time, generator=stream)
    field = LearnedToyField(model, toy.cover)
    model.geometry_field.train()
    with torch.no_grad():
        evaluation = field._evaluate(time, path.state.z, path.state.eta)
    terms = []
    for index, value in enumerate(time):
        exact = oracle.velocity(
            value, path.state.z[index : index + 1], path.state.eta[index : index + 1]
        )
        terms.append(
            _metric_norm(
                evaluation.velocity.z[index : index + 1] - exact.z,
                evaluation.velocity.eta[index : index + 1] - exact.eta,
                evaluation.lattice_metric[index : index + 1],
                evaluation.coordinate_metric[index : index + 1],
                field.layout.expanded_atom_count,
            )
        )
    expected = float(torch.cat(terms).mean())
    losses = train_on_toy(
        model,
        toy,
        steps=1,
        batch_size=batch,
        learning_rate=1e-3,
        seed=seed,
        target="oracle",
        oracle=oracle,
    )
    assert math.isclose(losses[0], expected, rel_tol=1e-10, abs_tol=0.0)


def test_oracle_distillation_lowers_the_velocity_error() -> None:
    model = _model()
    toy = _toy(model)
    oracle = toy_oracle(model, toy)
    field = LearnedToyField(model, toy.cover)
    options = dict(times=(0.3, 0.7), samples_per_time=64, seed=4)
    before = velocity_relative_error(field, oracle, **options)["relative_velocity_error"]
    losses = train_on_toy(
        model,
        toy,
        steps=40,
        batch_size=32,
        learning_rate=3e-3,
        seed=2,
        target="oracle",
        oracle=oracle,
    )
    after = velocity_relative_error(field, oracle, **options)["relative_velocity_error"]
    assert all(np.isfinite(losses))
    assert np.mean(losses[-10:]) < np.mean(losses[:10])
    assert after < before


def test_target_options_are_validated() -> None:
    model = _model()
    toy = _toy(model)
    oracle = toy_oracle(model, toy)
    options = dict(steps=1, batch_size=2, learning_rate=1e-3, seed=0)
    assert TOY_TRAINING_TARGETS == ("sampled", "rao-blackwell", "oracle")
    with pytest.raises(DomainError, match="target must be one of"):
        train_on_toy(model, toy, target="exact", **options)  # type: ignore[arg-type]
    with pytest.raises(DomainError, match="only with, target='oracle'"):
        train_on_toy(model, toy, target="oracle", **options)  # type: ignore[arg-type]
    with pytest.raises(DomainError, match="only with, target='oracle'"):
        train_on_toy(model, toy, oracle=oracle, **options)  # type: ignore[arg-type]
    with pytest.raises(DomainError, match="independent coupling"):
        train_on_toy(
            model, toy, target="oracle", oracle=oracle, coupling="gauge-ot-v1", **options
        )  # type: ignore[arg-type]
    with pytest.raises(DomainError, match="kernel differs"):
        train_on_toy(
            model,
            toy,
            target="oracle",
            oracle=oracle,
            intrinsic_kernel="cartesian-v2",
            **options,  # type: ignore[arg-type]
        )
    with pytest.raises(DomainError, match="log_every"):
        train_on_toy(model, toy, log_every=0, **options)  # type: ignore[arg-type]
