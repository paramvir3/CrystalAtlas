"""Band-limited flow-time features (review 2026-11-20, M3).

The field sees a flow time ``t`` through ``(t, sin 2 pi f_k t, cos 2 pi f_k t)``,
``k = 0..K-1``.  Classic RK4 with ``N`` steps of ``h = 1/N`` evaluates it only on
the stage grid ``S_N = {m / (2N) : m = 0, ..., 2N}``, whose Nyquist frequency is
``N`` cycles per unit time.

Criterion (exact).  A feature of ``f`` cycles per unit time is band-limited at
``N`` when ``f h <= 1/8``, i.e. ``8 f <= N``.  For integer ``0 < f < N`` this
implies, on the ``2N``-point periodic grid ``G_N = S_N minus {1}`` (every feature
repeats its ``t = 0`` value at ``t = 1``):

(a) discrete orthogonality: the Gram matrix of the columns ``1``,
    ``sin 2 pi f_k t_m`` and ``cos 2 pi f_k t_m`` is ``diag(2N, N, ..., N)``, so no
    feature vanishes, none is constant and no two coincide on the grid;
(b) quadrature: RK4 on the time-only field ``dy/dt = phi(t)`` is composite
    Simpson, which integrates every sine and cosine to exactly ``0`` and ``t`` to
    ``1/2``;
(c) step-count smoothness: on ``dy/dt = -y + phi(t)`` the RK4 error is a smooth
    function of ``h``, so ``|y_64 - y_65| / |y_65 - y_66|`` is close to the
    ``O(h^4)`` value ``(65.5 / 64.5)^5 = 1.080``, and ``y_64`` is no outlier
    between ``y_63`` and ``y_65``.

The legacy ``dyadic-v1`` features (``f = 2^k``, ``k <= 7``) break (a)-(c) at the
declared ``N = 64``: the ``f = 64`` and ``f = 128`` sines vanish on ``S_64``, the
``f = 128`` cosine is identically one, and RK4 integrates ``cos 2 pi 64 t`` to
``-1/3`` and ``cos 2 pi 128 t`` to ``1`` instead of ``0``.  Those assertions
document the defect; the default stays bit-identical.
"""

from __future__ import annotations

import math
from dataclasses import replace
from fractions import Fraction
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from crystalatlas.config import (  # noqa: E402
    GEOMETRY_TIME_FREQUENCIES,
    CrystalAtlasConfig,
    ModelConfig,
    NumericsConfig,
)
from crystalatlas.errors import DomainError  # noqa: E402
from crystalatlas.flow import FlowState, FlowVelocity, integrate_rk4  # noqa: E402
from crystalatlas.nn.field import (  # noqa: E402
    BAND_LIMIT_STEPS_PER_PERIOD,
    IntrinsicFieldConfig,
    IntrinsicGeometryField,
    _TimeFeatures,
    band_limited_step_count,
    time_feature_cycles,
)

pytestmark = pytest.mark.ml

F64 = torch.float64
K = 8
DECLARED_STEPS = NumericsConfig().ode_steps  # 64
STEP_COUNTS = (64, 65, 66, 96, 128)


def _features(scheme: str) -> _TimeFeatures:
    return _TimeFeatures(K, scheme=scheme).double()


def _periodic_grid(steps: int) -> torch.Tensor:
    """``G_N``: the distinct RK4 stage times in ``[0, 1)`` of ``steps`` steps."""

    return torch.arange(2 * steps, dtype=F64) / (2 * steps)


def _design(features: _TimeFeatures, times: torch.Tensor) -> torch.Tensor:
    """Columns ``1, sin 2 pi f_k t, cos 2 pi f_k t`` (the raw ``t`` column dropped)."""

    rows = features.batched(times, dtype=F64, device=times.device)
    return torch.cat((torch.ones_like(times)[:, None], rows[:, 1:]), dim=1)


def _rk4_endpoint(features: _TimeFeatures, steps: int, decay: float) -> torch.Tensor:
    """``y(1)`` of ``dy/dt = -decay y + phi(t)``, ``y(0) = 0``, by the production RK4."""

    def field(time: torch.Tensor, z: torch.Tensor, eta: torch.Tensor) -> FlowVelocity:
        phi = features.batched(time.reshape(1).expand(z.shape[0]), dtype=F64, device=z.device)
        return FlowVelocity(-decay * z + phi, torch.zeros_like(eta))

    start = FlowState(
        torch.zeros(1, features.output_dim, dtype=F64), torch.zeros(1, 1, dtype=F64)
    )
    final = integrate_rk4(field, start, torch.eye(1, dtype=F64), num_steps=steps).final_state
    return final.z[0]


def _exact_endpoint(features: _TimeFeatures, decay: float) -> torch.Tensor:
    """``int_0^1 exp(-decay (1 - s)) phi(s) ds`` in closed form."""

    omega = features.frequencies.to(F64)
    a, tail = decay, math.exp(-decay)
    linear = torch.tensor([(a - 1.0 + tail) / a**2] if a else [0.5], dtype=F64)
    sine = (a * torch.sin(omega) - omega * torch.cos(omega) + omega * tail) / (a**2 + omega**2)
    cosine = (a * torch.cos(omega) + omega * torch.sin(omega) - a * tail) / (a**2 + omega**2)
    return torch.cat((linear, sine, cosine))


def test_band_limited_frequencies_meet_the_band_limit_exactly() -> None:
    assert time_feature_cycles("band-limited-v1", K) == (1, 2, 3, 4, 5, 6, 7, 8)
    assert time_feature_cycles("dyadic-v1", K) == (1, 2, 4, 8, 16, 32, 64, 128)
    assert BAND_LIMIT_STEPS_PER_PERIOD == 8
    assert band_limited_step_count("band-limited-v1", K) == 64 == DECLARED_STEPS
    assert band_limited_step_count("dyadic-v1", K) == 1024
    for count in range(1, K + 1):
        assert band_limited_step_count("band-limited-v1", count) == 8 * count
    for steps in (*STEP_COUNTS, 1000):
        h = Fraction(1, steps)
        assert all(f * h <= Fraction(1, 8) for f in time_feature_cycles("band-limited-v1", K))
    assert Fraction(8, 63) > Fraction(1, 8)  # one step fewer breaks the limit
    with pytest.raises(DomainError, match="time_features"):
        time_feature_cycles("gaussian-v1", K)
    with pytest.raises(DomainError, match="positive integer"):
        time_feature_cycles("band-limited-v1", 0)


def test_feature_dimension_is_kept_and_the_legacy_buffer_is_verbatim() -> None:
    legacy = _TimeFeatures(K)
    explicit = _TimeFeatures(K, scheme="dyadic-v1")
    band = _TimeFeatures(K, scheme="band-limited-v1")
    assert legacy.output_dim == explicit.output_dim == band.output_dim == 1 + 2 * K
    # The historical construction, character for character (default dtype, persistent).
    historical = 2.0 * math.pi * torch.pow(torch.tensor(2.0), torch.arange(K))
    assert legacy.frequencies.dtype == historical.dtype
    assert torch.equal(legacy.frequencies, historical)
    assert torch.equal(explicit.frequencies, historical)
    assert list(legacy.state_dict()) == ["frequencies"]
    # Band-limited: exact float64 angular frequencies 2 pi (k + 1), not in the state dict.
    assert band.frequencies.dtype == F64
    assert band.frequencies.tolist() == [2.0 * math.pi * f for f in range(1, K + 1)]
    assert list(band.state_dict()) == []
    with pytest.raises(RuntimeError, match="Unexpected key"):
        band.load_state_dict(legacy.state_dict())
    with pytest.raises(RuntimeError, match="Missing key"):
        legacy.load_state_dict(band.state_dict())
    times = torch.linspace(0.0, 1.0, 9, dtype=F64)
    rows = band.double().batched(times, dtype=F64, device=times.device)
    torch.testing.assert_close(rows[:, 0], times, rtol=0, atol=0)
    phase = 2.0 * math.pi * times[:, None] * torch.arange(1, K + 1, dtype=F64)
    torch.testing.assert_close(
        rows[:, 1:], torch.cat((phase.sin(), phase.cos()), 1), rtol=0, atol=1e-13
    )


@pytest.mark.parametrize("steps", STEP_COUNTS)
def test_band_limited_features_are_orthogonal_on_the_stage_grid(steps: int) -> None:
    design = _design(_features("band-limited-v1"), _periodic_grid(steps))
    gram = design.T @ design
    expected = torch.diag(torch.tensor([2.0 * steps] + [float(steps)] * (2 * K), dtype=F64))
    torch.testing.assert_close(gram, expected, rtol=0, atol=1e-10)


def test_dyadic_features_alias_on_the_declared_stage_grid() -> None:
    times = torch.tensor(
        sorted({(j + s) / 64 for j in range(64) for s in (0.0, 0.5, 1.0)}), dtype=F64
    )
    assert len(times) == 2 * 64 + 1  # S_64
    rows = _features("dyadic-v1").batched(times, dtype=F64, device=times.device)
    sine, cosine = rows[:, 1 : 1 + K], rows[:, 1 + K :]
    assert float(sine[:, 6].abs().max()) < 1e-4 and float(sine[:, 7].abs().max()) < 1e-4
    torch.testing.assert_close(cosine[:, 7], torch.ones_like(times), rtol=0, atol=1e-8)
    alternating = torch.tensor([(-1.0) ** m for m in range(len(times))], dtype=F64)
    torch.testing.assert_close(cosine[:, 6], alternating, rtol=0, atol=1e-8)
    gram = _design(_features("dyadic-v1"), _periodic_grid(64))
    gram = gram.T @ gram
    assert float(gram[1 + 6, 1 + 6]) < 1e-6  # a vanishing sine (f = 64)
    assert float(gram[0, 1 + K + 7]) == pytest.approx(128.0, abs=1e-5)  # constant cosine


@pytest.mark.parametrize("steps", STEP_COUNTS)
def test_rk4_integrates_every_band_limited_feature_exactly(steps: int) -> None:
    features = _features("band-limited-v1")
    integral = _rk4_endpoint(features, steps, decay=0.0)
    expected = torch.zeros(1 + 2 * K, dtype=F64)
    expected[0] = 0.5
    torch.testing.assert_close(integral, expected, rtol=0, atol=1e-12)


def test_rk4_integrates_the_aliased_dyadic_cosines_to_one_third_and_one() -> None:
    integral = _rk4_endpoint(_features("dyadic-v1"), 64, decay=0.0)
    cosine = integral[1 + K :]
    assert float(cosine[6]) == pytest.approx(-1.0 / 3.0, abs=1e-6)  # f = 64 = N
    assert float(cosine[7]) == pytest.approx(1.0, abs=1e-6)  # f = 128 = 2N; exact: 0
    # The legacy buffer holds float32-rounded 2 pi 2^k, so the aliased sines carry
    # a phase error of order 1e-5 at t = 1; their integrals stay of that order.
    torch.testing.assert_close(
        integral[1 : 1 + K], torch.zeros(K, dtype=F64), rtol=0, atol=1e-4
    )
    torch.testing.assert_close(cosine[:6], torch.zeros(6, dtype=F64), rtol=0, atol=1e-6)


def test_rk4_error_is_smooth_in_the_step_count_only_with_band_limited_features() -> None:
    def summary(scheme: str) -> tuple[float, float, float, float]:
        features = _features(scheme)
        exact = _exact_endpoint(features, 1.0)
        ends = {n: _rk4_endpoint(features, n, decay=1.0) for n in (63, 64, 65, 66, 128)}
        distance = lambda a, b: float((ends[a] - ends[b]).norm())  # noqa: E731
        ratio = distance(64, 65) / distance(65, 66)
        spike = distance(63, 65) / distance(64, 65)
        return float((ends[64] - exact).norm()), float((ends[128] - exact).norm()), ratio, spike

    error64, error128, ratio, spike = summary("band-limited-v1")
    assert error64 < 1e-5 and error64 / error128 > 15.0  # O(h^4): 2.2e-6, ratio 16.2
    assert 1.0 < ratio < 1.12  # 1.0807 against (65.5 / 64.5)^5 = 1.0800
    assert 1.9 < spike < 2.3  # monotone in N: |y63 - y65| = 2.08 |y64 - y65|
    error64, _, ratio, spike = summary("dyadic-v1")
    assert error64 > 0.5  # O(a), from the aliased cosines (0.666)
    assert ratio > 10.0  # 22.1: the registered G2 signature, in an exact toy
    assert spike < 0.5  # 0.18: y_64 is the outlier, not a monotone error


def test_model_option_is_validated_recorded_and_reaches_the_field() -> None:
    base = CrystalAtlasConfig()
    assert base.model.geometry_time_features == "dyadic-v1"
    assert "geometry_time_features" not in base.to_dict()["model"]
    explicit = replace(base, model=replace(base.model, geometry_time_features="dyadic-v1"))
    assert explicit.fingerprint == base.fingerprint
    band = replace(base, model=replace(base.model, geometry_time_features="band-limited-v1"))
    assert band.to_dict()["model"]["geometry_time_features"] == "band-limited-v1"
    assert band.fingerprint != base.fingerprint
    assert band_limited_step_count("band-limited-v1", GEOMETRY_TIME_FREQUENCIES) == 64
    assert (
        IntrinsicFieldConfig(atom_feature_dim=1).num_time_frequencies
        == GEOMETRY_TIME_FREQUENCIES
    )
    with pytest.raises(DomainError, match="ode_steps >= 64"):
        replace(band, numerics=NumericsConfig(ode_steps=63))
    assert replace(band, numerics=NumericsConfig(ode_steps=96)).numerics.ode_steps == 96
    with pytest.raises(DomainError, match="geometry_time_features"):
        ModelConfig(geometry_time_features="dyadic-v2")
    with pytest.raises(DomainError, match="time_features"):
        IntrinsicGeometryField(IntrinsicFieldConfig(atom_feature_dim=1, time_features="none"))


def test_band_limited_model_trains_and_cannot_load_a_dyadic_state() -> None:
    from fractions import Fraction as Q

    import numpy as np
    from test_learned import _tiny_config

    from crystalatlas.catalogue import MINIMAL_CATALOGUE
    from crystalatlas.decoder import CrystalScaffold, OrbitAssignment
    from crystalatlas.geometry import ContinuousCover
    from crystalatlas.learned import CrystalAtlasModel, LearnedCrystalGenerator

    tiny = _tiny_config()
    band = replace(
        tiny,
        model=replace(tiny.model, geometry_time_features="band-limited-v1"),
        numerics=replace(tiny.numerics, ode_steps=64),
    )
    legacy = replace(tiny, numerics=replace(tiny.numerics, ode_steps=64))
    torch.manual_seed(3)
    model = CrystalAtlasModel(band, catalogue=MINIMAL_CATALOGUE).double()
    features = model.geometry_field.time_features
    assert features.scheme == "band-limited-v1" and features.cycles == tuple(range(1, 9))
    assert features.output_dim == 17
    assert "geometry_field.time_features.frequencies" not in model.state_dict()
    old = CrystalAtlasModel(legacy, catalogue=MINIMAL_CATALOGUE).double()
    assert set(old.state_dict()) - set(model.state_dict()) == {
        "geometry_field.time_features.frequencies"
    }
    with pytest.raises(RuntimeError, match="Unexpected key"):
        model.load_state_dict(old.state_dict())
    generator = LearnedCrystalGenerator(model, allow_untrained=True)
    scaffold = CrystalScaffold.from_mapping(
        nu=2,
        space_group="P-1",
        reduced_composition={8: 1},
        orbits=(OrbitAssignment("2i", 8, (Q(1, 7), Q(2, 7), Q(3, 7))),),
    )
    layout = model.layout(ContinuousCover.from_exact_scaffold(scaffold))
    metric = layout.chart.decode_latent(np.zeros(layout.lattice_dimension))
    result = generator.geometry_cfm_objective_batch(
        (scaffold, scaffold),
        (metric, metric),
        time=torch.tensor([0.3, 0.9], dtype=F64),
        sigma_z=0.05,
        sigma_eta=0.03,
        generator=torch.Generator().manual_seed(7),
    )
    result.loss.total.backward()
    gradients = [p.grad for p in model.geometry_field.parameters() if p.requires_grad]
    assert any(g is not None for g in gradients)
    assert all(g is None or bool(torch.isfinite(g).all()) for g in gradients)


def test_research_runner_declares_the_band_limited_option(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import train_research_v7 as runner

    legacy = runner.model_config("research-small", "v7")
    band = runner.model_config("research-small", "v7", "band-limited-time")
    assert band.model.geometry_time_features == "band-limited-v1"
    assert replace(band.model, geometry_time_features="dyadic-v1") == legacy.model
    assert band.fingerprint != legacy.fingerprint
    assert "band-limited-time" not in runner.OPTION_SETS["review"]
    assert runner.research_dequantization("band-limited-time") is None


@pytest.mark.xfail(
    strict=True,
    reason="the default is still the legacy dyadic-v1 (opt-in fix; review 2026-11-20, H4/M3)",
)
def test_default_time_features_are_band_limited_at_the_declared_step_count() -> None:
    scheme = IntrinsicFieldConfig(atom_feature_dim=1).time_features
    assert band_limited_step_count(scheme, GEOMETRY_TIME_FREQUENCIES) <= DECLARED_STEPS
