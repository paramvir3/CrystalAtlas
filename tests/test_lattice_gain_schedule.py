"""Time-dependent bound of the lattice head's linear map (review 2026-11-20, C4).

The lattice velocity is ``v_z = C^T (A C z + r)`` with ``A = g T / D`` under the
legacy ``constant-v1`` schedule (``T = tanh(.)``, ``g = 8``, ``D = 6``: at most
``4/3`` per entry).  The exact CFM field of a mode of width ``sigma`` has slope
``s(t) = (t sigma^2 - (1 - t)) / ((1 - t)^2 + t^2 sigma^2)``, close to
``-1 / (2 sigma)`` near ``1 - t = sigma``.  ``exact-bound-v1`` uses

    A(t) = gamma(t) T,    gamma(t) = g / D + 1 / (sigma + (1 - t)_+),

so ``|A_kl(t)| <= gamma(t)`` for every input and ``gamma(1 - sigma) = g / D +
1 / (2 sigma)``; ``gamma`` is bounded by ``g / D + 1 / sigma`` and
``int_0^1 gamma = g / D + ln((1 + sigma) / sigma)``.  These tests check the bound
exactly, including adversarially large pre-activations, through the single,
packed and padded field paths, and that the default is the legacy head bit for
bit.
"""

from __future__ import annotations

import math
from dataclasses import replace
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from test_padded_batching import (  # noqa: E402
    _call_alone,
    _call_padded,
    _field_crystals,
    _pad_field_inputs,
)

from crystalatlas.config import CrystalAtlasConfig, ModelConfig  # noqa: E402
from crystalatlas.errors import DomainError  # noqa: E402
from crystalatlas.nn.field import (  # noqa: E402
    IntrinsicFieldConfig,
    IntrinsicGeometryField,
    lattice_gain_bound,
)

pytestmark = pytest.mark.ml

F64 = torch.float64
G, D = 8.0, 6
DYADIC_SIGMAS = (0.5, 0.25, 0.125, 0.0625, 0.03125)


def _field(head: str, schedule: str = "constant-v1", sigma: float | None = None):  # type: ignore[no-untyped-def]
    """The field of ``test_padded_batching`` with a chosen gain schedule."""

    torch.manual_seed(7)
    config = IntrinsicFieldConfig(
        atom_feature_dim=3,
        composition_dim=6,
        species_embedding_dim=4,
        max_lattice_dim=D,
        num_time_frequencies=2,
        scalar_dim=12,
        vector_dim=6,
        num_heads=2,
        num_layers=2,
        lattice_head=head,
        lattice_gain_schedule=schedule,
        lattice_gain_sigma=sigma,
    )
    return IntrinsicGeometryField(config).double().eval()


def _capture(field):  # type: ignore[no-untyped-def]
    """Record the ``tanh`` outputs ``T`` and ``r / R`` of the two lattice heads."""

    captured: dict[str, list[torch.Tensor]] = {"linear": [], "residual": []}
    field.lattice_linear_head.register_forward_hook(
        lambda module, inputs, output: captured["linear"].append(output.detach())
    )
    field.lattice_residual_head.register_forward_hook(
        lambda module, inputs, output: captured["residual"].append(output.detach())
    )
    return captured


def _saturate(field, *, scale: float, seed: int) -> None:  # type: ignore[no-untyped-def]
    """Adversarial pre-activations: the last linear layer times ``scale``."""

    generator = torch.Generator().manual_seed(seed)
    last = field.lattice_linear_head[2]
    with torch.no_grad():
        last.weight.copy_(
            scale * torch.randn(last.weight.shape, generator=generator, dtype=F64)
        )
        last.bias.copy_(scale * torch.randn(last.bias.shape, generator=generator, dtype=F64))


def _expected_lattice_velocity(linear, residual, z, commutant):  # type: ignore[no-untyped-def]
    """The head's algebra, written out with the same tensor operations."""

    d = z.shape[-1]
    if commutant is None:
        return linear[:d, :d] @ z + residual[:d]
    return commutant.T @ (linear @ (commutant @ z) + residual)


def test_gain_bound_closed_form_extremes_and_integral() -> None:
    for sigma in DYADIC_SIGMAS:  # 1 - sigma, sigma + sigma and 1 / (2 sigma) are exact
        at = lattice_gain_bound(
            torch.tensor(1.0 - sigma, dtype=F64), growth_bound=G, slots=D, sigma=sigma
        )
        assert float(at) == G / D + 1.0 / (2.0 * sigma)
    for sigma in (0.2, 0.05):
        at = lattice_gain_bound(
            torch.tensor(1.0 - sigma, dtype=F64), growth_bound=G, slots=D, sigma=sigma
        )
        assert float(at) == pytest.approx(G / D + 1.0 / (2.0 * sigma), rel=4e-16)
    sigma = 0.2
    times = torch.cat(
        (
            torch.linspace(-5.0, 5.0, 10_001, dtype=F64),
            torch.tensor([0.0, 1.0, math.inf, -math.inf], dtype=F64),
        )
    )
    gamma = lattice_gain_bound(times, growth_bound=G, slots=D, sigma=sigma)
    assert bool((gamma >= G / D).all()) and bool((gamma <= G / D + 1.0 / sigma).all())
    assert bool((gamma[:-1] > G / D).all())  # equality only at t = -inf
    late = times >= 1.0
    assert bool((gamma[late] == G / D + 1.0 / sigma).all())
    assert float(
        lattice_gain_bound(torch.tensor(0.0, dtype=F64), growth_bound=G, slots=D, sigma=sigma)
    ) == G / D + 1.0 / (1.0 + sigma)
    ordered = torch.sort(times[torch.isfinite(times)]).values
    increments = torch.diff(lattice_gain_bound(ordered, growth_bound=G, slots=D, sigma=sigma))
    assert bool((increments >= 0.0).all())  # nondecreasing in t
    for sigma in (0.2, 0.05):  # L1 norm on [0, 1]: g / D + ln((1 + sigma) / sigma)
        grid = torch.linspace(0.0, 1.0, 1_000_001, dtype=F64)
        values = lattice_gain_bound(grid, growth_bound=G, slots=D, sigma=sigma)
        integral = float(torch.trapezoid(values, grid))
        assert integral == pytest.approx(G / D + math.log((1.0 + sigma) / sigma), abs=2e-6)


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
def test_entry_bound_holds_for_every_tanh_output_including_saturated_ones(dtype) -> None:  # type: ignore[no-untyped-def]
    field = _field("truncated-v1", "exact-bound-v1", 0.2).to(dtype)
    generator = torch.Generator().manual_seed(11)
    batch = 64
    times = torch.cat(
        (
            torch.rand(batch - 4, generator=generator, dtype=F64),
            torch.tensor([0.0, 0.8, 1.0, 1.5], dtype=F64),
        )
    ).to(dtype)
    scale = torch.tensor([1.0, 1e3, 1e30, math.inf], dtype=F64)[torch.arange(batch) % 4]
    pre = scale[:, None, None] * torch.randn(batch, D, D, generator=generator, dtype=F64)
    neural = torch.tanh(pre).to(dtype)
    assert bool((neural.abs() <= 1.0).all())
    linear = field._lattice_linear(neural, times)
    gain = lattice_gain_bound(times, growth_bound=G, slots=D, sigma=0.2)
    assert linear.dtype == dtype and gain.dtype == dtype
    assert bool((linear.abs() <= gain[:, None, None]).all())  # exact, no tolerance
    saturated = neural.abs() == 1.0
    assert bool(saturated.any())
    assert bool(
        (linear.abs()[saturated] == gain[:, None, None].expand_as(linear)[saturated]).all()
    )
    single = field._lattice_linear(neural[1], times[1])
    assert torch.equal(single, linear[1])


@pytest.mark.parametrize("head", ["truncated-v1", "commutant-v2"])
def test_field_reaches_the_bound_at_one_minus_sigma_in_every_path(head: str) -> None:
    sigma = 0.25
    field = _field(head, "exact-bound-v1", sigma)
    with torch.no_grad():  # r = R tanh(0) = 0 and T = tanh(1e300) = 1 exactly
        for parameter in field.lattice_residual_head[2].parameters():
            parameter.zero_()
        field.lattice_linear_head[2].weight.zero_()
        field.lattice_linear_head[2].bias.fill_(1e300)
    crystal = dict(_field_crystals()[0])  # d_z = 1
    crystal["z"] = torch.ones(1, dtype=F64)
    crystal["bounded_lattice_coordinates"] = torch.tanh(crystal["z"])
    crystal["lattice_commutant_basis"] = torch.eye(6, dtype=F64)[:, :1]
    target = G / D + 1.0 / (2.0 * sigma)  # 4/3 + 2
    for time, gamma in ((0.75, target), (0.0, G / D + 1.0 / (1.0 + sigma)), (1.0, G / D + 4.0)):
        crystal["time"] = torch.tensor(time, dtype=F64)
        velocity = _call_alone(field, crystal).lattice_velocity
        assert velocity.tolist() == [gamma]
    crystals = []
    for time in (0.75, 0.0, 1.0):
        crystals.append(dict(crystal, time=torch.tensor(time, dtype=F64)))
    padded = _call_padded(field, _pad_field_inputs(crystals)).lattice_velocity
    assert padded[:, 0].tolist() == [target, G / D + 1.0 / (1.0 + sigma), G / D + 4.0]
    arguments = {
        key: torch.stack([c[key] for c in crystals]) for key in crystal if key != "time"
    }
    del arguments["composition_atomic_numbers"], arguments["composition_counts"]
    if head == "truncated-v1":
        arguments.pop("lattice_commutant_basis")
    else:
        arguments["lattice_commutant_basis"] = crystal["lattice_commutant_basis"]
    contexts = torch.stack(
        [
            field.encode_composition(c["composition_atomic_numbers"], c["composition_counts"])
            for c in crystals
        ]
    )
    packed = field(
        torch.tensor([0.75, 0.0, 1.0], dtype=F64),
        arguments.pop("z"),
        arguments.pop("eta"),
        contexts,
        **arguments,
    ).lattice_velocity
    assert packed[:, 0].tolist() == [target, G / D + 1.0 / (1.0 + sigma), G / D + 4.0]


@pytest.mark.parametrize("head", ["truncated-v1", "commutant-v2"])
@pytest.mark.parametrize("scale", [1.0, 1e3, 1e200])
def test_lattice_map_is_gamma_times_the_head_output_for_adversarial_inputs(head, scale) -> None:  # type: ignore[no-untyped-def]
    sigma = 0.2
    field = _field(head, "exact-bound-v1", sigma)
    _saturate(field, scale=scale, seed=17)
    captured = _capture(field)
    crystals = _field_crystals()
    for crystal in crystals:
        crystal["z"] = 50.0 * crystal["z"]  # large states: the bound is on A, not on z
        crystal["bounded_lattice_coordinates"] = torch.tanh(crystal["z"])
    for crystal in crystals:
        velocity = _call_alone(field, crystal).lattice_velocity
        neural, residual = captured["linear"][-1], captured["residual"][-1]  # one crystal
        gamma = lattice_gain_bound(crystal["time"], growth_bound=G, slots=D, sigma=sigma)
        linear = gamma * neural.reshape(D, D)
        assert bool((linear.abs() <= gamma).all())
        commutant = crystal["lattice_commutant_basis"] if head == "commutant-v2" else None
        expected = _expected_lattice_velocity(linear, 8.0 * residual, crystal["z"], commutant)
        torch.testing.assert_close(velocity, expected, rtol=1e-15, atol=0.0)
        bound = D * float(gamma) * float(crystal["z"].norm()) + 8.0 * math.sqrt(D)
        assert float(velocity.norm()) <= bound  # the linear-growth bound a(t)(1 + |z|)
        if scale >= 1e200:
            assert bool((neural.abs() == 1.0).all())
    padded = _call_padded(field, _pad_field_inputs(crystals)).lattice_velocity
    for b, crystal in enumerate(crystals):
        alone = _call_alone(field, crystal).lattice_velocity
        torch.testing.assert_close(
            padded[b, : len(crystal["z"])], alone, rtol=1e-12, atol=1e-12
        )


@pytest.mark.parametrize("head", ["truncated-v1", "commutant-v2"])
def test_default_schedule_is_the_legacy_head_bit_for_bit(head: str) -> None:
    default = _field(head)
    explicit = _field(head, "constant-v1", None)
    assert default.config.lattice_gain_schedule == "constant-v1"
    assert default.config.lattice_gain_sigma is None
    assert set(default.state_dict()) == set(_field(head, "exact-bound-v1", 0.2).state_dict())
    captured = _capture(default)
    crystals = _field_crystals()
    for crystal in crystals:
        velocity = _call_alone(default, crystal).lattice_velocity
        assert torch.equal(velocity, _call_alone(explicit, crystal).lattice_velocity)
        neural, residual = captured["linear"][-1], captured["residual"][-1]  # one crystal
        legacy = G * neural.reshape(D, D) / float(D)  # the legacy expression
        commutant = crystal["lattice_commutant_basis"] if head == "commutant-v2" else None
        expected = _expected_lattice_velocity(legacy, 8.0 * residual, crystal["z"], commutant)
        assert torch.equal(velocity, expected)
    padded = _call_padded(default, _pad_field_inputs(crystals)).lattice_velocity
    neural = captured["linear"][-1].reshape(len(crystals), D, D)
    residual = 8.0 * captured["residual"][-1]
    legacy = G * neural / float(D)
    for b, crystal in enumerate(crystals):
        d = len(crystal["z"])
        if head == "truncated-v1":
            expected = (
                torch.bmm(legacy[b : b + 1, :d, :d], crystal["z"][None, :, None]).squeeze(-1)[0]
                + residual[b, :d]
            )
            assert torch.equal(padded[b, :d], expected)
        assert bool((padded[b, d:] == 0.0).all())


def test_options_are_validated_and_recorded_in_the_scientific_config() -> None:
    base = CrystalAtlasConfig()
    payload = base.to_dict()["model"]
    for name in (
        "geometry_lattice_gain_schedule",
        "geometry_lattice_gain_sigma",
        "geometry_lattice_linear_growth_bound",
    ):
        assert name not in payload  # the legacy identity is unchanged
    explicit = replace(
        base,
        model=replace(
            base.model,
            geometry_lattice_gain_schedule="constant-v1",
            geometry_lattice_linear_growth_bound=8,
        ),
    )
    assert explicit.fingerprint == base.fingerprint
    exact = replace(
        base,
        model=replace(
            base.model,
            geometry_lattice_gain_schedule="exact-bound-v1",
            geometry_lattice_gain_sigma=0.05,
        ),
    )
    assert exact.to_dict()["model"]["geometry_lattice_gain_schedule"] == "exact-bound-v1"
    assert exact.to_dict()["model"]["geometry_lattice_gain_sigma"] == 0.05
    wide = replace(base, model=replace(base.model, geometry_lattice_linear_growth_bound=48))
    assert wide.model.geometry_lattice_linear_growth_bound == 48.0
    assert wide.to_dict()["model"]["geometry_lattice_linear_growth_bound"] == 48.0
    assert (
        wide.fingerprint
        == replace(
            base, model=replace(base.model, geometry_lattice_linear_growth_bound=48.0)
        ).fingerprint
    )
    assert len({base.fingerprint, exact.fingerprint, wide.fingerprint}) == 3
    other_sigma = replace(exact, model=replace(exact.model, geometry_lattice_gain_sigma=0.2))
    assert other_sigma.fingerprint != exact.fingerprint
    for bad in (
        dict(geometry_lattice_gain_schedule="exact-bound-v1"),
        dict(geometry_lattice_gain_sigma=0.05),
        dict(geometry_lattice_gain_schedule="exact-bound-v1", geometry_lattice_gain_sigma=0.0),
        dict(
            geometry_lattice_gain_schedule="exact-bound-v1",
            geometry_lattice_gain_sigma=math.inf,
        ),
        dict(geometry_lattice_gain_schedule="exact-bound-v1", geometry_lattice_gain_sigma=True),
        dict(geometry_lattice_gain_schedule="cosine-v1"),
        dict(geometry_lattice_linear_growth_bound=0.0),
        dict(geometry_lattice_linear_growth_bound=math.nan),
    ):
        with pytest.raises(DomainError):
            ModelConfig(**bad)  # type: ignore[arg-type]
    for bad in (
        dict(lattice_gain_schedule="exact-bound-v1"),
        dict(lattice_gain_schedule="exact-bound-v1", lattice_gain_sigma=-0.1),
        dict(lattice_gain_sigma=0.05),
        dict(lattice_gain_schedule="linear-v1"),
    ):
        with pytest.raises(DomainError):
            IntrinsicGeometryField(IntrinsicFieldConfig(atom_feature_dim=1, **bad))  # type: ignore[arg-type]


def _f10_model(sigma: float | None, *, growth: float = 8.0):  # type: ignore[no-untyped-def]
    from test_flow_oracle_learned import _catalogue, _model

    from crystalatlas.learned import CrystalAtlasModel

    config = _model().scientific_config
    options = dict(
        geometry_lattice_linear_growth_bound=growth, geometry_lattice_head="truncated-v1"
    )
    if sigma is not None:
        options |= dict(
            geometry_lattice_gain_schedule="exact-bound-v1", geometry_lattice_gain_sigma=sigma
        )
    torch.manual_seed(0)
    model = CrystalAtlasModel(
        replace(config, model=replace(config.model, **options)), catalogue=_catalogue()
    )
    return model.double()


def test_model_passes_the_options_to_the_field_and_the_f10_harness_trains() -> None:
    from test_flow_oracle_learned import _toy

    from crystalatlas.flow_oracle_learned import train_on_toy

    model = _f10_model(0.25)
    config = model.geometry_field.config
    assert (config.lattice_gain_schedule, config.lattice_gain_sigma) == ("exact-bound-v1", 0.25)
    assert config.lattice_linear_growth_bound == 8.0 and config.max_lattice_dim == 6
    toy = _toy(model)  # sigma_z = 0.25
    losses = train_on_toy(model, toy, steps=2, batch_size=4, learning_rate=1e-3, seed=7)
    assert len(losses) == 2 and all(np.isfinite(losses))
    wide = _f10_model(None, growth=48.0)
    assert wide.geometry_field.config.lattice_linear_growth_bound == 48.0
    assert wide.geometry_field.config.lattice_gain_schedule == "constant-v1"
    mismatched = _f10_model(0.2)
    with pytest.raises(DomainError, match="sigma_z"):
        train_on_toy(
            mismatched, _toy(mismatched), steps=1, batch_size=2, learning_rate=1e-3, seed=7
        )


def test_training_objective_refuses_a_gain_sigma_other_than_sigma_lattice() -> None:
    from test_learned import _tiny_config

    from crystalatlas.catalogue import MINIMAL_CATALOGUE
    from crystalatlas.decoder import CrystalScaffold, OrbitAssignment
    from crystalatlas.geometry import ContinuousCover
    from crystalatlas.learned import CrystalAtlasModel, LearnedCrystalGenerator
    from crystalatlas.training_objectives import (
        CFMDequantization,
        CrystalAtlasTrainingObjective,
        ObjectiveDataMeasure,
    )

    tiny = _tiny_config()
    config = replace(
        tiny,
        model=replace(
            tiny.model,
            geometry_lattice_gain_schedule="exact-bound-v1",
            geometry_lattice_gain_sigma=0.05,
        ),
    )
    torch.manual_seed(5)
    model = CrystalAtlasModel(config, catalogue=MINIMAL_CATALOGUE).double()
    measure = ObjectiveDataMeasure(
        structure_count=1, unique_composition_count=1, dataset_fingerprint="f" * 64
    )
    objective = CrystalAtlasTrainingObjective(model, measure)  # default sigma_lattice 0.05
    assert objective.dequantization.sigma_lattice == 0.05
    with pytest.raises(DomainError, match="sigma_lattice"):
        CrystalAtlasTrainingObjective(
            model, measure, dequantization=CFMDequantization(sigma_lattice=0.07)
        )
    generator = LearnedCrystalGenerator(model, allow_untrained=True)
    scaffold = CrystalScaffold.from_mapping(
        nu=2,
        space_group="P-1",
        reduced_composition={8: 1},
        orbits=(OrbitAssignment("2i", 8, (Fraction(1, 7), Fraction(2, 7), Fraction(3, 7))),),
    )
    layout = model.layout(ContinuousCover.from_exact_scaffold(scaffold))
    metric = layout.chart.decode_latent(np.zeros(layout.lattice_dimension))
    single = generator.geometry_cfm_objective(
        scaffold,
        metric,
        time=torch.tensor(0.95, dtype=F64),
        sigma_z=0.05,
        sigma_eta=0.03,
        generator=torch.Generator().manual_seed(1),
    )
    batch = generator.geometry_cfm_objective_batch(
        (scaffold, scaffold),
        (metric, metric),
        time=torch.tensor([0.2, 0.97], dtype=F64),
        sigma_z=0.05,
        sigma_eta=0.03,
        generator=torch.Generator().manual_seed(2),
    )
    (single.loss.total + batch.loss.total).backward()
    gradients = [p.grad for p in model.geometry_field.lattice_linear_head.parameters()]
    assert all(g is not None and bool(torch.isfinite(g).all()) for g in gradients)


def test_research_runner_declares_the_exact_bound_option(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import train_research_v7 as runner

    from crystalatlas.training_objectives import CFMDequantization

    legacy = runner.model_config("research-small", "v7")
    exact = runner.model_config("research-small", "v7", "lattice-gain-exact")
    assert exact.model.geometry_lattice_gain_schedule == "exact-bound-v1"
    assert exact.model.geometry_lattice_gain_sigma == CFMDequantization().sigma_lattice == 0.05
    assert runner.research_dequantization("lattice-gain-exact") is None
    assert (
        replace(
            exact.model,
            geometry_lattice_gain_schedule="constant-v1",
            geometry_lattice_gain_sigma=None,
        )
        == legacy.model
    )
    assert "lattice-gain-exact" not in runner.OPTION_SETS["review"]
