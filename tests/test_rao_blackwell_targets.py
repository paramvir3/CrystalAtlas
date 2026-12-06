"""Exact conditional (Rao--Blackwellized) CFM targets (review 2026-11-20, M2).

With ``X = (t, q_t, c)`` and the record ``m`` (latents after augmentation, kernel,
residual action), ``T(X, m) = E[U | X, m]`` satisfies ``E[(U - T) h(X)] = 0`` for
every ``h``, and then ``E||v - U||_W^2 - E||v - T||_W^2 = E||U - T||_W^2`` for every
field ``v`` (``crystalatlas.cfm_targets``).

Monte Carlo bounds.  Each statistic is a mean of ``n`` i.i.d. terms divided by its
standard error; a correct implementation exceeds ``BOUND = 5`` with two-sided
probability ``5.7e-7`` per statistic (normal limit), so a test with ``k``
statistics fails a correct implementation with probability at most
``k * 5.7e-7`` (Bonferroni; ``k`` is stated in each test).  Seeds are fixed, so
every test is deterministic.  The positive controls show that the same statistics
detect the wrong targets (the single-image formula, an unpushed target).
"""

from __future__ import annotations

import math
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from crystalatlas.catalogue import (  # noqa: E402
    FIXTURE_EXPECTED_ROWS,
    MINIMAL_CATALOGUE,
    CertifiedCatalogue,
)
from crystalatlas.cfm_targets import (  # noqa: E402
    CFM_TARGETS,
    lattice_bridge_slope,
    lattice_conditional_variance,
    lattice_conditional_velocity,
    rao_blackwell_target,
    torus_conditional_velocity,
    window_image_count,
    window_velocity,
)
from crystalatlas.config import (  # noqa: E402
    CrystalAtlasConfig,
    DomainConfig,
    ModelConfig,
    NumericsConfig,
)
from crystalatlas.decoder import CrystalScaffold, OrbitAssignment  # noqa: E402
from crystalatlas.errors import DomainError  # noqa: E402
from crystalatlas.flow import (  # noqa: E402
    conditional_flow_path,
    sample_dequantized_endpoint,
    sample_dequantized_endpoint_and_noise,
    sample_product_base,
)
from crystalatlas.flow_oracle import TinyFlowOracle  # noqa: E402
from crystalatlas.full_catalogue import build_space_group_setting  # noqa: E402
from crystalatlas.geometry import ContinuousCover  # noqa: E402
from crystalatlas.learned import CrystalAtlasModel, LearnedCrystalGenerator  # noqa: E402
from crystalatlas.training_objectives import CFMDequantization  # noqa: E402

pytestmark = pytest.mark.ml
F64 = torch.float64
BOUND = 5.0
ROUNDING = 1.0e-12


# --- fixtures ----------------------------------------------------------------


def _model(gauge: str = "relabel-v1", seed: int = 31) -> CrystalAtlasModel:
    settings = {key: MINIMAL_CATALOGUE.get(key) for key in ("P1", "P-1")}
    rows = dict(FIXTURE_EXPECTED_ROWS)
    for number in (123, 221):  # P4/mmm, Pm-3m
        setting = build_space_group_setting(number)
        settings[setting.key] = setting
        rows[setting.key] = frozenset(setting.wyckoff_positions)
    catalogue = CertifiedCatalogue(
        settings, rows, certification_scope="P1, P-1, P4/mmm, Pm-3m test subset"
    )
    config = CrystalAtlasConfig(
        domain=DomainConfig(
            element_vocabulary=(6, 8, 14),
            dng_element_vocabulary=(6, 8),
            max_distinct_elements=2,
            max_raw_atoms=8,
            max_formula_units=3,
            metric_radius=1.0,
            interaction_cutoff_angstrom=2.5,
            lattice_chart="ball-v1",
        ),
        numerics=NumericsConfig(ode_steps=2, max_periodic_edges=20000),
        model=ModelConfig(
            composition_width=24,
            composition_layers=1,
            selector_width=24,
            selector_layers=1,
            geometry_scalar_width=24,
            geometry_vector_width=12,
            geometry_layers=1,
            attention_heads=3,
            radial_features=6,
            geometry_residual_gauge=gauge,
        ),
    )
    torch.manual_seed(seed)
    return CrystalAtlasModel(config, catalogue=catalogue).double()


def _scaffold(nu, group, composition, *orbits) -> CrystalScaffold:  # type: ignore[no-untyped-def]
    return CrystalScaffold.from_mapping(
        nu=nu,
        space_group=group,
        reduced_composition=composition,
        orbits=tuple(OrbitAssignment(*orbit) for orbit in orbits),
    )


SCAFFOLDS = {
    # Three identical orbits: the anchor exchange is unimodular and nonorthogonal.
    "p1": _scaffold(
        3,
        "P1",
        {6: 1},
        *(
            ("1a", 6, tuple(Fraction(v, 100) for v in position))
            for position in ((0, 0, 0), (17, 23, 31), (41, 43, 47))
        ),
    ),
    "pm1": _scaffold(
        2, "P-1", {8: 1}, ("2i", 8, (Fraction(1, 7), Fraction(2, 7), Fraction(3, 7)))
    ),
    "cubic": _scaffold(1, "Pm-3m", {6: 1, 8: 6}, ("1a", 6, ()), ("6e", 8, (Fraction(2, 7),))),
    "tetra": _scaffold(1, "P4/mmm", {6: 1, 8: 2}, ("1a", 6, ()), ("2g", 8, (Fraction(3, 10),))),
}


def _metric(model: CrystalAtlasModel, scaffold: CrystalScaffold, shift: float = 0.06):
    layout = model.layout(ContinuousCover.from_exact_scaffold(scaffold))
    return layout.chart.decode_latent(np.full(layout.lattice_dimension, shift))


@pytest.fixture(scope="module")
def models():  # type: ignore[no-untyped-def]
    return {gauge: _model(gauge) for gauge in ("relabel-v1", "normalizer-v3")}


class _ZeroField:
    """Zero velocity and an identity metric: only the objective's draws and targets matter."""

    def __call__(self, time, z, eta, context, **kwargs):  # type: ignore[no-untyped-def]
        del time, context, kwargs
        batch, dimension = eta.shape
        return SimpleNamespace(
            lattice_velocity=torch.zeros_like(z),
            intrinsic_velocity=torch.zeros_like(eta),
            coordinate_metric=torch.eye(dimension, dtype=eta.dtype).expand(batch, -1, -1),
        )


def _z_scores(residual: torch.Tensor, tests: torch.Tensor) -> torch.Tensor:
    """``mean(r_i h_j) / SE`` for every residual coordinate ``i`` and test function ``j``."""

    products = residual[:, :, None] * tests[:, None, :]
    count = products.shape[0]
    return products.mean(0) / (products.std(0) / math.sqrt(count))


def _state_tests(time: torch.Tensor, z: torch.Tensor, eta: torch.Tensor) -> torch.Tensor:
    """``h(X)``: 1, t, each z_k, cos and sin of 2 pi eta_j, and t cos(2 pi eta_0)."""

    columns = [torch.ones_like(time), time, *z.T]
    columns += [torch.cos(2.0 * math.pi * eta[:, j]) for j in range(eta.shape[1])]
    columns += [torch.sin(2.0 * math.pi * eta[:, j]) for j in range(eta.shape[1])]
    if eta.shape[1]:
        columns.append(time * torch.cos(2.0 * math.pi * eta[:, 0]))
    return torch.stack(columns, dim=1)


def _review_window_velocity(offset, time, sigma):  # type: ignore[no-untyped-def]
    """The review's single-image formula (the ``n = 0`` term only)."""

    mu = offset - torch.floor(offset + 0.5)
    half = 0.5 * (1.0 - time)
    lower, upper = (-half - mu) / sigma, (half - mu) / sigma
    normal = torch.distributions.Normal(torch.zeros((), dtype=F64), torch.ones((), dtype=F64))
    pdf = lambda x: torch.exp(normal.log_prob(x))  # noqa: E731
    mass = torch.special.ndtr(upper) - torch.special.ndtr(lower)
    return (mu + sigma * (pdf(lower) - pdf(upper)) / mass) / (1.0 - time)


# --- closed forms --------------------------------------------------------------


def test_window_mean_matches_an_80_digit_image_sum() -> None:
    """``window_velocity`` against the image-sum formula evaluated with mpmath."""

    mp = pytest.importorskip("mpmath")
    mp.mp.dps = 80

    def reference(c: float, t: float, s: float) -> float:
        half = (1 - mp.mpf(t)) / 2
        if half == 0:
            return 0.0
        scale = mp.mpf(s)
        mass = first = mp.mpf(0)
        for n in range(-12 - int(12 * s), 13 + int(12 * s)):
            centre = mp.mpf(c) + n
            a, b = (-half - centre) / scale, (half - centre) / scale
            z = mp.ncdf(-a) - mp.ncdf(-b) if a > 0 else mp.ncdf(b) - mp.ncdf(a)
            mass += z
            first += centre * z + scale * (mp.npdf(a) - mp.npdf(b))
        return float(first / mass / (2 * half))

    worst = 0.0
    for s in (0.003, 0.03, 0.125, 0.4, 1.5):
        for t in (0.0, 0.05, 0.5, 0.95, 0.999, 1.0 - 1e-6, 1.0 - 1e-10, 1.0):
            centres = torch.tensor([-0.5, -0.37, 0.0, 1e-7, 0.26, 0.49, 0.4999999], dtype=F64)
            values = window_velocity(
                centres, torch.tensor(t, dtype=F64), s, images=window_image_count(s)
            )
            for c, value in zip(centres.tolist(), values.tolist(), strict=True):
                worst = max(worst, abs(value - reference(c, t, s)))
    assert worst <= 2.0e-12, worst
    # Odd in the offset, periodic, and zero at t = 1 (the window has collapsed).
    offsets = torch.linspace(-0.49, 0.49, 11, dtype=F64)
    for t in (0.2, 0.9):
        time = torch.tensor(t, dtype=F64)
        plus = window_velocity(offsets, time, 0.1, images=window_image_count(0.1))
        minus = window_velocity(-offsets, time, 0.1, images=window_image_count(0.1))
        shifted = window_velocity(offsets + 3.0, time, 0.1, images=window_image_count(0.1))
        torch.testing.assert_close(plus, -minus, rtol=0, atol=1e-14)
        torch.testing.assert_close(plus, shifted, rtol=0, atol=1e-13)
    torch.testing.assert_close(
        window_velocity(offsets, torch.tensor(1.0, dtype=F64), 0.1, images=2),
        torch.zeros_like(offsets),
        rtol=0,
        atol=1e-15,
    )
    assert window_image_count(0.03) == 2 and window_image_count(0.5) == 5
    for bad in (0.0, -1.0, math.inf):
        with pytest.raises(DomainError):
            window_image_count(bad)


def test_the_single_image_formula_misses_the_torus_heat_kernel_images() -> None:
    """The review's ``n = 0`` form is the image sum only far from the antipode."""

    time = torch.tensor(0.05, dtype=F64)
    near_antipode = torch.tensor([0.49], dtype=F64)
    exact = window_velocity(near_antipode, time, 0.03, images=2)
    single = _review_window_velocity(near_antipode, time, 0.03)
    assert abs(float(single - exact)) > 0.1  # both images touch the window
    centre = torch.tensor([0.05, -0.12], dtype=F64)
    torch.testing.assert_close(
        _review_window_velocity(centre, torch.tensor(0.5, dtype=F64), 0.03),
        window_velocity(centre, torch.tensor(0.5, dtype=F64), 0.03, images=2),
        rtol=0,
        atol=1e-12,
    )


def test_lattice_block_closed_form_against_monte_carlo() -> None:
    """Orthogonality and the residual variance ``sigma^2 / v_t`` of the lattice target.

    20 statistics; bound 5 SE (false-failure probability <= 1.2e-5).
    """

    sigma = 0.2
    t_grid = torch.linspace(0.0, 1.0, 101, dtype=F64)
    review = (
        1.0
        + sigma**2
        - (t_grid * sigma**2 - (1.0 - t_grid)) ** 2
        / ((1.0 - t_grid) ** 2 + t_grid**2 * sigma**2)
    )
    torch.testing.assert_close(
        lattice_conditional_variance(t_grid, sigma), review, rtol=1e-13, atol=1e-15
    )
    torch.testing.assert_close(
        lattice_bridge_slope(torch.tensor(0.0), sigma), torch.tensor(-1.0, dtype=F64)
    )
    torch.testing.assert_close(
        lattice_bridge_slope(torch.tensor(1.0), sigma), torch.tensor(1.0, dtype=F64)
    )
    g = torch.Generator().manual_seed(3)
    count = 200_000
    record = torch.tensor([0.7], dtype=F64)
    scores = []
    for t in (0.1, 0.5, 0.8, 0.95):
        z0 = torch.randn(count, 1, generator=g, dtype=F64)
        z1 = record + sigma * torch.randn(count, 1, generator=g, dtype=F64)
        zt = (1.0 - t) * z0 + t * z1
        target = lattice_conditional_velocity(zt, record.expand_as(zt), t, sigma)
        residual = (z1 - z0) - target
        tests = torch.cat([torch.ones_like(zt), zt, zt**2, torch.sin(3.0 * zt)], dim=1)
        scores.append(_z_scores(residual, tests).abs().max())
        excess = residual[:, 0] ** 2 - lattice_conditional_variance(torch.tensor(t), sigma)
        scores.append((excess.mean() / (excess.std() / math.sqrt(count))).abs())
    assert max(float(value) for value in scores) <= BOUND, scores


# --- the objective's own samplers -------------------------------------------------


@pytest.mark.parametrize(
    ("gauge", "name", "kernel", "augmentation", "sigma_eta"),
    [
        ("relabel-v1", "p1", "fractional-v1", "none", 0.15),
        ("normalizer-v3", "pm1", "fractional-v1", "none", 0.15),
        ("normalizer-v3", "p1", "cartesian-v2", "shear-v1", 0.4),
        ("relabel-v1", "pm1", "cartesian-v2", "shear-v1", 0.4),
    ],
)
def test_objective_targets_are_orthogonal_to_functions_of_the_state(  # type: ignore[no-untyped-def]
    models, gauge, name, kernel, augmentation, sigma_eta
) -> None:
    """``E[(U - T) h(X)] = 0`` on the batch objective's own paths.

    At most 12 residual coordinates times 21 test functions = 252 statistics; bound
    5 SE (false-failure probability <= 1.5e-4).  ``t`` is uniform on ``[0, 1]``.
    """

    model = models[gauge]
    generator = LearnedCrystalGenerator(model, allow_untrained=True)
    scaffold = SCAFFOLDS[name]
    metric = _metric(model, scaffold)
    g = torch.Generator().manual_seed(5)
    rows = []
    for _ in range(16):
        time = torch.rand(640, generator=g, dtype=F64)
        result = generator.geometry_cfm_objective_batch(
            (scaffold,) * 640,
            (metric,) * 640,
            time=time,
            sigma_z=0.2,
            sigma_eta=sigma_eta,
            generator=g,
            geometry_field=_ZeroField(),
            intrinsic_kernel=kernel,
            basis_augmentation=augmentation,
            cfm_target="rao-blackwell-v1",
        )
        sampled, conditional = result.path.target_velocity, result.conditional_target
        rows.append(
            (
                time,
                result.path.state.z,
                result.path.state.eta,
                torch.cat((sampled.z - conditional.z, sampled.eta - conditional.eta), dim=1),
            )
        )
    time, z, eta, residual = (torch.cat(items) for items in zip(*rows, strict=True))
    scores = _z_scores(residual, _state_tests(time, z, eta))
    assert scores.numel() <= 252
    assert float(scores.abs().max()) <= BOUND, float(scores.abs().max())


def _primitive_paths(kernel: str, count: int, seed: int):  # type: ignore[no-untyped-def]
    """Production samplers with a nonorthogonal unimodular action and a translation."""

    g = torch.Generator().manual_seed(seed)
    period = torch.eye(2, dtype=F64)
    record_z = torch.tensor([0.3], dtype=F64).expand(count, 1)
    record_eta = torch.tensor([0.48, 0.1], dtype=F64).expand(count, 2)
    action = torch.tensor([[1.0, 1.0], [0.0, 1.0]], dtype=F64)
    shift = torch.tensor([0.25, 0.0], dtype=F64)
    covariance = torch.tensor([[0.02, 0.012], [0.012, 0.03]], dtype=F64)
    transform = torch.linalg.cholesky(covariance).T if kernel == "cartesian-v2" else None
    time = 0.3 * torch.rand(count, generator=g, dtype=F64)
    base = sample_product_base(1, period, batch_shape=(count,), generator=g)
    endpoint, noise = sample_dequantized_endpoint_and_noise(
        record_z,
        record_eta,
        period,
        sigma_z=0.2,
        sigma_eta=0.15,
        generator=g,
        eta_noise_transform=transform,
    )
    path = conditional_flow_path(
        base.z,
        base.eta,
        endpoint.z,
        endpoint.eta,
        time,
        period,
        torus_action=action,
        torus_translation=shift,
    )
    inputs = dict(
        time=time,
        state_z=path.state.z,
        base=base,
        endpoint=endpoint,
        record_z=record_z,
        record_eta=record_eta,
        period_basis=period,
        sigma_z=0.2,
        sigma_eta=0.15,
        eta_noise=noise,
        eta_noise_transform=transform,
    )
    return path, inputs, action


@pytest.mark.parametrize("kernel", ["fractional-v1", "cartesian-v2"])
def test_orthogonality_detects_the_wrong_torus_targets(kernel: str) -> None:
    """The exact target passes; the single-image and the unpushed targets fail.

    The exact arm has 2 x 8 = 16 statistics (false-failure probability <= 1e-5);
    each wrong arm must exceed 8 SE somewhere.  ``t`` is uniform on ``[0, 0.3]``,
    where the heat-kernel images matter.
    """

    path, inputs, action = _primitive_paths(kernel, 60_000, seed=8)
    exact = rao_blackwell_target(torus_action=action, **inputs)
    tests = _state_tests(inputs["time"], path.state.z, path.state.eta)
    sampled = path.target_velocity.eta
    assert float(_z_scores(sampled - exact.eta, tests).abs().max()) <= BOUND
    unpushed = rao_blackwell_target(torus_action=None, **inputs).eta
    assert float(_z_scores(sampled - unpushed, tests).abs().max()) > 8.0
    if kernel == "fractional-v1":
        lift = path.torus_delta @ torch.linalg.inv(action)  # the unpushed lift
        offset = inputs["record_eta"] - inputs["base"].eta - inputs["time"][:, None] * lift
        single = _review_window_velocity(offset, inputs["time"][:, None], 0.15) @ action
        assert float(_z_scores(sampled - single, tests).abs().max()) > 8.0


# --- the exact Fourier oracle ----------------------------------------------------


def _one_record_oracle(covariance=None):  # type: ignore[no-untyped-def]
    kwargs = dict(sigma_eta=0.2) if covariance is None else dict(eta_covariances=[covariance])
    return TinyFlowOracle(
        torch.tensor([[0.3]], dtype=F64),
        torch.tensor([[0.48, 0.1]], dtype=F64),
        torch.tensor([1.0], dtype=F64),
        torch.eye(2, dtype=F64),
        sigma_z=0.2,
        **kwargs,
    )


def test_one_record_target_is_the_exact_marginal_field_of_the_fourier_oracle() -> None:
    """With one record and no action ``E[U | X, m]`` is ``v*(X)``, evaluated independently."""

    oracle = _one_record_oracle()
    g = torch.Generator().manual_seed(12)
    for t in (0.0, 0.05, 0.3, 0.6, 0.9, 0.99):
        z = torch.randn(64, 1, generator=g, dtype=F64)
        eta = torch.rand(64, 2, generator=g, dtype=F64)
        expected = oracle.velocity(torch.tensor(t, dtype=F64), z, eta)
        time = torch.tensor(t, dtype=F64)
        lattice = lattice_conditional_velocity(z, oracle.z_data.expand_as(z), time, 0.2)
        torus = torus_conditional_velocity(oracle.eta_data - eta, time, sigma=0.2)
        torch.testing.assert_close(lattice, expected.z, rtol=0, atol=1e-12)
        torch.testing.assert_close(torus, expected.eta, rtol=0, atol=1e-12)


def test_cartesian_single_site_target_is_unbiased_with_measured_variance() -> None:
    """Full covariance: no closed form; the single-site estimator is checked on the oracle.

    Unbiasedness: 2 x 6 statistics per time, 4 times (48; false-failure probability
    <= 2.7e-5).  The estimator keeps part of the torus target noise; the measured
    ratio ``E||T_hat - T||^2 / E||U - T||^2`` must lie in ``(0, 0.9)``.  For a
    diagonal covariance the estimator is the exact target.
    """

    covariance = torch.tensor([[0.06, 0.03], [0.03, 0.08]], dtype=F64)
    oracle = _one_record_oracle(covariance)
    transform = torch.linalg.cholesky(covariance).T
    g = torch.Generator().manual_seed(14)
    period = torch.eye(2, dtype=F64)
    kept, total = 0.0, 0.0
    for t in (0.1, 0.4, 0.7, 0.95):
        count = 20_000
        time = torch.full((count,), t, dtype=F64)
        base = sample_product_base(1, period, batch_shape=(count,), generator=g)
        endpoint, noise = sample_dequantized_endpoint_and_noise(
            oracle.z_data.expand(count, 1),
            oracle.eta_data.expand(count, 2),
            period,
            sigma_z=0.2,
            sigma_eta=1.0,
            generator=g,
            eta_noise_transform=transform,
        )
        path = conditional_flow_path(base.z, base.eta, endpoint.z, endpoint.eta, time, period)
        estimate = rao_blackwell_target(
            time=time,
            state_z=path.state.z,
            base=base,
            endpoint=endpoint,
            record_z=oracle.z_data.expand(count, 1),
            record_eta=oracle.eta_data.expand(count, 2),
            period_basis=period,
            sigma_z=0.2,
            sigma_eta=1.0,
            eta_noise=noise,
            eta_noise_transform=transform,
        ).eta
        exact = oracle.velocity(torch.tensor(t, dtype=F64), path.state.z, path.state.eta).eta
        tests = _state_tests(time, path.state.z, path.state.eta)[:, [0, *range(2, 7)]]
        assert float(_z_scores(estimate - exact, tests).abs().max()) <= BOUND, t
        kept += float(((estimate - exact) ** 2).sum(-1).mean())
        total += float(((path.target_velocity.eta - exact) ** 2).sum(-1).mean())
    assert 0.0 < kept / total < 0.9, kept / total
    diagonal = torch.diag(torch.tensor([0.05, 0.07], dtype=F64))
    diagonal_oracle = _one_record_oracle(diagonal)
    noise = torch.randn(64, 2, generator=g, dtype=F64)
    eta = torch.rand(64, 2, generator=g, dtype=F64)
    time = torch.tensor(0.5, dtype=F64)
    single_site = torus_conditional_velocity(
        diagonal_oracle.eta_data - eta,
        time,
        noise=noise,
        noise_transform=torch.sqrt(diagonal),
    )
    expected = diagonal_oracle.velocity(time, torch.zeros(64, 1, dtype=F64), eta).eta
    torch.testing.assert_close(single_site, expected, rtol=0, atol=1e-12)


# --- model independence and variance reduction ------------------------------------


def _objective_draws(model, scaffold, *, batches, size, seed, **options):  # type: ignore[no-untyped-def]
    """``(times, results)`` of the real batch objective under ``rao-blackwell-v1``."""

    generator = LearnedCrystalGenerator(model, allow_untrained=True)
    metric = _metric(model, scaffold)
    g = torch.Generator().manual_seed(seed)
    times, results = [], []
    with torch.no_grad():
        for _ in range(batches):
            time = torch.rand(size, generator=g, dtype=F64)
            times.append(time)
            results.append(
                generator.geometry_cfm_objective_batch(
                    (scaffold,) * size,
                    (metric,) * size,
                    time=time,
                    sigma_z=0.2,
                    sigma_eta=0.15,
                    generator=g,
                    cfm_target="rao-blackwell-v1",
                    **options,
                )
            )
    return torch.cat(times), results


def _mean_bound(values: torch.Tensor) -> float:
    return BOUND * float(values.std()) / math.sqrt(len(values))


def test_rao_blackwell_minus_cfm_loss_does_not_depend_on_the_model() -> None:
    """Two random fields on the same draws: the mean loss difference agrees.

    Statistics: the paired difference (1), its positivity (1), and per field the
    lattice part against its closed form ``tr H_z(z_t) sigma_z^2 / v_t`` (2); bound
    5 SE (false-failure probability <= 2.3e-6).
    """

    scaffold = SCAFFOLDS["pm1"]
    layout_cover = ContinuousCover.from_exact_scaffold(scaffold)
    differences = []
    for seed in (31, 32):
        model = _model(seed=seed)
        time, results = _objective_draws(model, scaffold, batches=8, size=256, seed=21)
        differences.append(
            torch.cat([r.sampled_loss.per_sample - r.loss.per_sample for r in results])
        )
        bridge = LearnedCrystalGenerator(model, allow_untrained=True)._bridge(
            model.layout(layout_cover), torch.device("cpu"), F64
        )
        parts, traces = [], []
        for result in results:
            metric = bridge.lattice_pullback_metric_batch(result.path.state.z)

            def quadratic(x, metric=metric):  # type: ignore[no-untyped-def]
                return torch.einsum("bi,bij,bj->b", x, metric, x)

            v, u, c = (
                result.prediction.z,
                result.path.target_velocity.z,
                result.conditional_target.z,
            )
            parts.append(quadratic(v - u) - quadratic(v - c))
            traces.append(torch.diagonal(metric, dim1=-2, dim2=-1).sum(-1))
        excess = torch.cat(parts) - torch.cat(traces) * lattice_conditional_variance(time, 0.2)
        assert abs(float(excess.mean())) <= _mean_bound(excess)
    assert not torch.equal(differences[0], differences[1])  # the two fields differ
    paired = differences[0] - differences[1]
    assert abs(float(paired.mean())) <= _mean_bound(paired)
    assert float(differences[0].mean()) > _mean_bound(differences[0])


def test_variance_reduction_of_the_validation_estimate_is_measured() -> None:
    """One record and a trivial residual group: ``E[U | X, m]`` is the exact field.

    Twelve independent draws of one 256-record validation pass with a fixed random
    field.  The sampled estimate's spread between draws holds the target noise; the
    Rao--Blackwellized estimate keeps only the spread of ||v - v*||^2 over states,
    large for an untrained field.  Measured on these seeds: standard deviations
    0.119 and 0.046 (2.6-fold); the test requires more than 2-fold.
    """

    model = _model(seed=31)
    scaffold = SCAFFOLDS["tetra"]  # P4/mmm 1a + 2g under relabel-v1: identity action only
    sampled, conditional = [], []
    for seed in range(12):
        _, results = _objective_draws(model, scaffold, batches=1, size=256, seed=100 + seed)
        sampled.append(float(results[0].sampled_loss.total))
        conditional.append(float(results[0].loss.total))
    spread = float(np.std(sampled, ddof=1)), float(np.std(conditional, ddof=1))
    assert spread[1] * 2.0 < spread[0], spread
    assert float(np.mean(conditional)) < float(np.mean(sampled))


# --- the defaults are unchanged ------------------------------------------------


def _three_objectives(generator, model, *, cfm_target=None, kernel="fractional-v1"):  # type: ignore[no-untyped-def]
    options = {} if cfm_target is None else {"cfm_target": cfm_target}
    common = dict(
        sigma_z=0.05,
        sigma_eta=0.07,
        intrinsic_kernel=kernel,
        basis_augmentation="shear-v1",
        **options,
    )
    p1 = SCAFFOLDS["p1"]
    metric = _metric(model, p1)
    single = generator.geometry_cfm_objective(
        p1,
        metric,
        time=torch.tensor(0.37, dtype=F64),
        generator=torch.Generator().manual_seed(101),
        **common,
    )
    batch = generator.geometry_cfm_objective_batch(
        (p1, p1, p1),
        (metric,) * 3,
        time=torch.tensor([0.1, 0.5, 0.93], dtype=F64),
        generator=torch.Generator().manual_seed(202),
        **common,
    )
    mixed = tuple(SCAFFOLDS[name] for name in ("p1", "pm1", "cubic", "tetra"))
    padded = generator.geometry_cfm_objective_padded(
        mixed,
        tuple(_metric(model, s, 0.03 * (i + 1)) for i, s in enumerate(mixed)),
        time=torch.tensor([0.2, 0.45, 0.7, 0.9], dtype=F64),
        generator=torch.Generator().manual_seed(17),
        **common,
    )
    return single, batch, padded


@pytest.mark.parametrize(
    ("gauge", "kernel"),
    [("relabel-v1", "fractional-v1"), ("normalizer-v3", "cartesian-v2")],
)
def test_the_option_changes_no_draw_and_the_default_is_the_legacy_objective(  # type: ignore[no-untyped-def]
    models, gauge, kernel
) -> None:
    """Default and explicit ``sampled-v1`` agree bitwise; ``rao-blackwell-v1`` makes the
    same draws and its sampled loss is the legacy loss bitwise."""

    model = models[gauge]
    generator = LearnedCrystalGenerator(model, allow_untrained=True)
    legacy = _three_objectives(generator, model, kernel=kernel)
    explicit = _three_objectives(generator, model, cfm_target="sampled-v1", kernel=kernel)
    rao = _three_objectives(generator, model, cfm_target="rao-blackwell-v1", kernel=kernel)
    for old, new, conditional in zip(legacy, explicit, rao, strict=True):
        assert old.conditional_target is None and old.sampled_loss is None
        for name in ("total", "lattice", "coordinates", "per_sample"):
            assert torch.equal(getattr(old.loss, name), getattr(new.loss, name)), name
            assert torch.equal(getattr(old.loss, name), getattr(conditional.sampled_loss, name))
        for block in ("z", "eta"):
            assert torch.equal(
                getattr(old.prediction, block), getattr(conditional.prediction, block)
            )
        old_paths = old.paths if hasattr(old, "paths") else (old.path,)
        new_paths = conditional.paths if hasattr(conditional, "paths") else (conditional.path,)
        for left, right in zip(old_paths, new_paths, strict=True):
            for part in ("state", "target_velocity"):
                for block in ("z", "eta"):
                    assert torch.equal(
                        getattr(getattr(left, part), block),
                        getattr(getattr(right, part), block),
                    )
        assert conditional.conditional_target is not None
        assert not torch.equal(conditional.loss.per_sample, old.loss.per_sample)
    # The padded objective equals the sequential single-record objectives (same draws).
    padded = rao[2]
    sequential = torch.Generator().manual_seed(17)
    mixed = tuple(SCAFFOLDS[name] for name in ("p1", "pm1", "cubic", "tetra"))
    times = torch.tensor([0.2, 0.45, 0.7, 0.9], dtype=F64)
    for index, scaffold in enumerate(mixed):
        single = generator.geometry_cfm_objective(
            scaffold,
            _metric(model, scaffold, 0.03 * (index + 1)),
            time=times[index],
            sigma_z=0.05,
            sigma_eta=0.07,
            intrinsic_kernel=kernel,
            basis_augmentation="shear-v1",
            generator=sequential,
            cfm_target="rao-blackwell-v1",
        )
        d, e = single.conditional_target.z.numel(), single.conditional_target.eta.numel()
        assert torch.allclose(
            padded.conditional_target.z[index, :d],
            single.conditional_target.z,
            rtol=ROUNDING,
            atol=ROUNDING,
        )
        assert torch.allclose(
            padded.conditional_target.eta[index, :e],
            single.conditional_target.eta,
            rtol=ROUNDING,
            atol=ROUNDING,
        )
        assert bool((padded.conditional_target.eta[index, e:] == 0.0).all())
        assert torch.allclose(
            padded.loss.per_sample[index], single.loss.total, rtol=ROUNDING, atol=ROUNDING
        )


def test_the_target_is_validated_and_recorded_only_when_opted_in(models) -> None:  # type: ignore[no-untyped-def]
    assert CFM_TARGETS == ("sampled-v1", "rao-blackwell-v1")
    legacy = CFMDequantization()
    assert legacy.cfm_target == "sampled-v1" and "cfm_target" not in legacy.to_dict()
    assert CFMDequantization(cfm_target="sampled-v1").to_dict() == legacy.to_dict()
    opted = CFMDequantization(cfm_target="rao-blackwell-v1")
    assert opted.to_dict() == {**legacy.to_dict(), "cfm_target": "rao-blackwell-v1"}
    with pytest.raises(DomainError, match="cfm_target"):
        CFMDequantization(cfm_target="rao-blackwell")
    generator = LearnedCrystalGenerator(models["relabel-v1"], allow_untrained=True)
    scaffold = SCAFFOLDS["p1"]
    metric = _metric(models["relabel-v1"], scaffold)
    kwargs = dict(time=torch.tensor([0.2, 0.6], dtype=F64), sigma_z=0.05, sigma_eta=0.07)
    with pytest.raises(DomainError, match="independent coupling"):
        generator.geometry_cfm_objective_batch(
            (scaffold, scaffold),
            (metric, metric),
            coupling="gauge-ot-v1",
            cfm_target="rao-blackwell-v1",
            **kwargs,
        )
    with pytest.raises(DomainError, match="cfm_target"):
        generator.geometry_cfm_objective_batch(
            (scaffold, scaffold), (metric, metric), cfm_target="exact", **kwargs
        )
    with pytest.raises(DomainError, match="identity period basis"):
        endpoint = sample_dequantized_endpoint(
            torch.zeros(1, 1, dtype=F64),
            torch.zeros(1, 2, dtype=F64),
            torch.eye(2, dtype=F64),
            sigma_z=0.1,
            sigma_eta=0.1,
        )
        rao_blackwell_target(
            time=torch.tensor([0.5], dtype=F64),
            state_z=endpoint.z,
            base=endpoint,
            endpoint=endpoint,
            record_z=endpoint.z,
            record_eta=endpoint.eta,
            period_basis=2.0 * torch.eye(2, dtype=F64),
            sigma_z=0.1,
            sigma_eta=0.1,
        )


# --- trainer objective and research runner ----------------------------------------


def test_validation_terms_reproduce_the_objective_bitwise(tmp_path: Path) -> None:
    from test_training_objectives import _setup

    from crystalatlas.trainer import TrainingPhase
    from crystalatlas.training_data import (
        DeterministicBucketBatchSampler,
        MixedTrainingBatch,
        TrainingMeasure,
    )
    from crystalatlas.training_objectives import (
        CrystalAtlasTrainingObjective,
        ObjectiveDataMeasure,
    )

    store, model, dataset, objective, models = _setup(tmp_path)
    try:
        batch = next(
            DeterministicBucketBatchSampler(
                dataset, 2, seed=11, measure=TrainingMeasure.STRUCTURE
            )
        )
        mixed = MixedTrainingBatch(
            (batch,), optimizer_normalization_count=batch.optimizer_normalization_count
        )
        rao = CrystalAtlasTrainingObjective(
            model,
            ObjectiveDataMeasure.from_dataset(dataset),
            dequantization=CFMDequantization(cfm_target="rao-blackwell-v1"),
        )
        assert rao.contract["dequantization"]["cfm_target"] == "rao-blackwell-v1"
        assert rao.contract_fingerprint != objective.contract_fingerprint
        for item in (batch, mixed):
            torch.manual_seed(23)
            legacy = objective(models, item, TrainingPhase.GEOMETRY).cfm_regression
            torch.manual_seed(23)
            terms = objective.geometry_validation_terms(models, item)
            assert torch.equal(terms.cfm_regression, legacy)
            assert torch.equal(terms.cfm_sampled, legacy)
            torch.manual_seed(23)
            trained = rao(models, item, TrainingPhase.GEOMETRY).cfm_regression
            torch.manual_seed(23)
            rao_terms = rao.geometry_validation_terms(models, item)
            assert torch.equal(rao_terms.cfm_regression, trained)
            assert torch.equal(rao_terms.cfm_rao_blackwell, trained)
            assert torch.equal(rao_terms.cfm_sampled, legacy)
            model.zero_grad(set_to_none=True)
            torch.manual_seed(23)
            rao(models, item, TrainingPhase.GEOMETRY).cfm_regression.backward()
            assert any(p.grad is not None for p in model.geometry_field.parameters())
    finally:
        store.close()


def test_runner_declares_the_option_and_reports_the_metric_next_to_cfm(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import train_research_v7 as runner
    from test_training_objectives import _setup

    from crystalatlas.trainer import TrainingPhase
    from crystalatlas.training_objectives import ExactBatchCrystallographicAudit

    assert runner.resolve_options("rao-blackwell") == {
        "model": {},
        "dequantization": {"cfm_target": "rao-blackwell-v1"},
    }
    assert runner.research_dequantization("rao-blackwell") == CFMDequantization(
        cfm_target="rao-blackwell-v1"
    )
    assert "rao-blackwell" not in runner.OPTION_SETS["review"]
    store, model, dataset, objective, _ = _setup(tmp_path)
    try:
        audit = ExactBatchCrystallographicAudit(model)
        kwargs = dict(seed=5, batch_size=2, phases=(TrainingPhase.GEOMETRY,), draws=2)
        legacy = runner.evaluate_losses(model, dataset, objective, audit, **kwargs)
        reported = runner.evaluate_losses(
            model, dataset, objective, audit, rao_blackwell=True, **kwargs
        )
        assert set(legacy) == {"cfm_regression"}
        assert set(reported) == {"cfm_regression", "cfm_sampled", "cfm_rao_blackwell"}
        assert reported["cfm_regression"] == legacy["cfm_regression"]
        assert reported["cfm_sampled"] == legacy["cfm_regression"]
        assert math.isfinite(reported["cfm_rao_blackwell"])
        assert reported["cfm_rao_blackwell"] < reported["cfm_sampled"]
        cover = runner.evaluate_losses(
            model,
            dataset,
            objective,
            audit,
            rao_blackwell=True,
            seed=5,
            batch_size=2,
            phases=(TrainingPhase.COVER,),
        )
        assert set(cover) == {"cover_nll"}
    finally:
        store.close()
