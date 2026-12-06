"""``batched-v4`` geometry paths: one padded expansion per batch (2026-12-01).

The 2026-12-01 profile of a production geometry step put about a third of it in per-record
Python: one chart call (``_metric_from_latent``) and one torus canonicalization per record in
``expand_padded``, and one closed-form pullback metric per record or chart group.
``batched-v4`` keeps every draw and path of ``batched-v3`` and expands the batch with one
:class:`PaddedCoverPlan`, so:

* the Loewner bounds are per cover, so the default plan (``chart_rows="per-chart-v1"``) makes
  one chart call per distinct bound; ``per-row-v1`` makes one for all ``loewner-v2`` rows, with
  the bounds as tensors, and its values and gradients equal the scalar map to rounding;
* under both, the plan's expansion equals the per-record bridge to rounding, and its padded
  pullback metric equals each record's :meth:`TorchCoverGeometry.lattice_pullback_metric` to
  rounding, with the identity on the padded slots and no dependence on what the padded slots
  of ``z`` hold; a plan with a ``ball-v1`` chart has no closed form and says so;
* ``_pad_rows`` is a copy, bit for bit, including empty rows;
* the objective consumes the same draws, builds the same paths bit for bit, and gives the
  losses and parameter gradients of ``batched-v3`` to rounding, for every residual gauge, both
  CFM targets, both charts (``ball-v1`` falls back to the per-chart pullback), on the CPU and
  on CUDA.
"""

from __future__ import annotations

from dataclasses import fields, replace

import pytest

torch = pytest.importorskip("torch")

from test_batched_cfm_paths import _gauge_model  # noqa: E402
from test_mixed_sampler import (  # noqa: E402
    _ball_bridges,
    _loewner_bridges,
    _pad_states,
    _states,
)
from test_padded_batching import (  # noqa: E402
    _mixed_scaffolds,
    _reference_metrics,
    mixed_model,  # noqa: F401 - pytest fixture
)

from crystalatlas.config import DomainConfig  # noqa: E402
from crystalatlas.errors import DomainError  # noqa: E402
from crystalatlas.learned import (  # noqa: E402
    GEOMETRY_PATH_BATCHINGS,
    CrystalAtlasModel,
    LearnedCrystalGenerator,
    _pad_rows,
)
from crystalatlas.nn.bridge import (  # noqa: E402
    PADDED_CHART_ROWS,
    PaddedCoverPlan,
    loewner_whitened_metric,
    loewner_whitened_metric_rows,
)

pytestmark = pytest.mark.ml

F64 = torch.float64
CPU = torch.device("cpu")
DEVICES = ["cpu"] + (["cuda:0"] if torch.cuda.is_available() else [])


def _assert_pullback_matches(bridges, *, fill: float, rows: str) -> None:  # type: ignore[no-untyped-def]
    plan = PaddedCoverPlan(bridges, dtype=F64, device=CPU, chart_rows=rows)
    assert plan.closed_form_pullback
    z_values, eta_values = _states(bridges, F64)
    z, eta = _pad_states(plan, z_values, eta_values, fill=fill)
    padded = plan.lattice_pullback_metric(z)
    expansion = plan.expand(z, eta)
    assert padded.shape == (plan.batch, plan.lattice_width, plan.lattice_width)
    for row, (bridge, z_row) in enumerate(zip(bridges, z_values, strict=True)):
        d = bridge.lattice_dimension
        expected = bridge.lattice_pullback_metric(z_row)
        torch.testing.assert_close(padded[row, :d, :d], expected, rtol=0, atol=1e-12)
        single = bridge(z_row, eta_values[row])
        n, k = bridge.atom_count, bridge.intrinsic_dimension
        for actual, reference in (
            (
                expansion.bounded_lattice_coordinates[row, :d],
                single.bounded_lattice_coordinates,
            ),
            (expansion.metric[row], single.metric),
            (expansion.lattice[row], single.lattice),
            (expansion.jacobian_cartesian[row, :n, :, :k], single.jacobian_cartesian),
        ):
            torch.testing.assert_close(actual, reference, rtol=0, atol=1e-12)
        rest = padded[row].clone()
        rest[:d, :d] = 0.0
        completion = torch.eye(plan.lattice_width, dtype=F64)
        completion[:d, :d] = 0.0
        assert torch.equal(rest, completion)  # identity on the padded slots, exactly


@pytest.mark.parametrize("rows", PADDED_CHART_ROWS)
@pytest.mark.parametrize("fill", [0.0, 0.7])
def test_the_padded_pullback_equals_the_per_record_metric(mixed_model, fill: float, rows: str) -> None:  # type: ignore[no-untyped-def]  # noqa: F811,E501
    _assert_pullback_matches(_loewner_bridges(mixed_model), fill=fill, rows=rows)


def test_the_loewner_bounds_are_per_cover_and_per_row_makes_one_call(mixed_model) -> None:  # type: ignore[no-untyped-def]  # noqa: F811,E501
    bridges = _loewner_bridges(mixed_model)
    bounds = {(b.loewner_lower, b.loewner_upper) for b in bridges}
    assert len(bounds) > 1  # the bounds differ by cover
    default = PaddedCoverPlan(bridges, dtype=F64, device=CPU)
    rows = PaddedCoverPlan(bridges, dtype=F64, device=CPU, chart_rows="per-row-v1")
    assert len(default._charts) == len(bounds) and len(rows._charts) == 1
    with pytest.raises(ValueError, match="chart_rows"):
        PaddedCoverPlan(bridges, dtype=F64, device=CPU, chart_rows="rows")


def test_a_mixed_chart_plan_keeps_the_ball_rows_apart(mixed_model) -> None:  # type: ignore[no-untyped-def]  # noqa: F811,E501
    ball, loewner = _ball_bridges(mixed_model), _loewner_bridges(mixed_model)
    bridges = [ball[0], loewner[1], ball[2], loewner[3], loewner[0], ball[1]]
    plan = PaddedCoverPlan(bridges, dtype=F64, device=CPU, chart_rows="per-row-v1")
    z_values, eta_values = _states(bridges, F64)
    expansion = plan.expand(*_pad_states(plan, z_values, eta_values, fill=0.4))
    for row, bridge in enumerate(bridges):
        single = bridge(z_values[row], eta_values[row])
        tolerance = 1e-12 if bridge.chart_kind == "loewner-v2" else (
            2.5e-10 * float(single.metric.abs().max()))
        torch.testing.assert_close(expansion.metric[row], single.metric, rtol=0, atol=tolerance)


def test_the_per_row_map_equals_the_scalar_map_with_its_gradient() -> None:
    generator = torch.Generator().manual_seed(4)
    raw = torch.randn(5, 3, 3, generator=generator, dtype=F64)
    algebra = 0.5 * (raw + raw.transpose(-1, -2))
    algebra[1] = torch.eye(3, dtype=F64)  # a repeated eigenvalue, as in cubic charts
    lower = torch.tensor([0.02, 0.1, 0.5, 0.02, 0.3], dtype=F64)
    upper = torch.tensor([90.0, 3.0, 1.5, 40.0, 7.0], dtype=F64)
    seeds = torch.randn(2, 5, 3, 3, generator=generator, dtype=F64)
    batched = algebra.clone().requires_grad_(True)
    whitened, logarithm = loewner_whitened_metric_rows(batched, lower, upper)
    ((whitened * seeds[0]).sum() + (logarithm * seeds[1]).sum()).backward()
    for b in range(5):
        single = algebra[b].clone().requires_grad_(True)
        w, log_w = loewner_whitened_metric(single, float(lower[b]), float(upper[b]))
        ((w * seeds[0, b]).sum() + (log_w * seeds[1, b]).sum()).backward()
        torch.testing.assert_close(whitened[b], w, rtol=0, atol=1e-13)
        torch.testing.assert_close(logarithm[b], log_w, rtol=0, atol=1e-13)
        torch.testing.assert_close(batched.grad[b], single.grad, rtol=0, atol=1e-12)
    with pytest.raises(ValueError, match="per-row"):
        loewner_whitened_metric_rows(algebra, lower[:4], upper)


def test_a_ball_chart_has_no_closed_form_pullback(mixed_model) -> None:  # type: ignore[no-untyped-def]  # noqa: F811,E501
    ball, loewner = _ball_bridges(mixed_model), _loewner_bridges(mixed_model)
    plan = PaddedCoverPlan([loewner[0], ball[1]], dtype=F64, device=CPU)
    assert not plan.closed_form_pullback
    with pytest.raises(DomainError, match="loewner-v2"):
        plan.lattice_pullback_metric(torch.zeros(plan.batch, plan.lattice_width, dtype=F64))


def test_pad_rows_is_a_copy() -> None:
    rows = [torch.randn(n, dtype=F64) for n in (3, 0, 6, 1)]
    padded = _pad_rows(rows, 6)
    expected = torch.zeros(4, 6, dtype=F64)
    for row, values in enumerate(rows):
        expected[row, : values.numel()] = values
    assert torch.equal(padded, expected)
    assert _pad_rows([torch.zeros(0, dtype=F64)] * 3, 0).shape == (3, 0)
    with pytest.raises(Exception, match="layout width"):
        _pad_rows(rows, 7)


def _model(mixed_model, kind: str, chart: str, device: str):  # type: ignore[no-untyped-def]  # noqa: F811
    if chart == "ball-v1":
        return _gauge_model(mixed_model, kind, device)
    config = mixed_model.scientific_config
    config = replace(
        config,
        domain=replace(
            config.domain,
            lattice_chart="loewner-v2",
            # a ball-v1 parameter: back to its default
            metric_radius={f.name: f.default for f in fields(DomainConfig)}["metric_radius"],
        ),
        model=replace(config.model, geometry_residual_gauge=kind),
    )
    torch.manual_seed(31)
    return CrystalAtlasModel(config, catalogue=mixed_model.catalogue).double().to(device)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("chart", ("loewner-v2", "ball-v1"))
@pytest.mark.parametrize("kind", ("relabel-v1", "normalizer-v2", "normalizer-v3"))
@pytest.mark.parametrize("cfm_target", ("sampled-v1", "rao-blackwell-v1"))
def test_batched_v4_is_batched_v3_to_rounding(  # noqa: F811
    mixed_model, kind: str, cfm_target: str, chart: str, device: str  # noqa: F811
) -> None:
    assert "batched-v4" in GEOMETRY_PATH_BATCHINGS
    model = _model(mixed_model, kind, chart, device)
    model.eval()
    generator = LearnedCrystalGenerator(model, allow_untrained=True)
    scaffolds = _mixed_scaffolds()
    metrics = _reference_metrics(model, scaffolds)
    times = torch.tensor([0.2, 0.45, 0.7, 0.9], dtype=F64)
    results, after, gradients = {}, {}, {}
    for mode in ("batched-v3", "batched-v4"):
        model.zero_grad(set_to_none=True)
        stream = torch.Generator(device=device).manual_seed(17)
        results[mode] = generator.geometry_cfm_objective_padded(
            scaffolds, metrics, time=times, sigma_z=0.05, sigma_eta=0.03,
            generator=stream, cfm_target=cfm_target, path_batching=mode,
        )
        after[mode] = torch.rand(4, generator=stream, device=device, dtype=F64)
        results[mode].loss.per_sample.sum().backward()
        gradients[mode] = {
            name: parameter.grad.detach().clone()
            for name, parameter in model.geometry_field.named_parameters()
            if parameter.grad is not None
        }
    v3, v4 = results["batched-v3"], results["batched-v4"]
    assert torch.equal(after["batched-v3"], after["batched-v4"])  # the same draws consumed
    for left, right in zip(v3.paths, v4.paths, strict=True):
        assert torch.equal(left.state.z, right.state.z)
        assert torch.equal(left.state.eta, right.state.eta)
    torch.testing.assert_close(v4.loss.per_sample, v3.loss.per_sample, rtol=1e-10, atol=1e-12)
    if cfm_target == "rao-blackwell-v1":
        torch.testing.assert_close(
            v4.sampled_loss.per_sample, v3.sampled_loss.per_sample, rtol=1e-10, atol=1e-12
        )
    v3_gradients, v4_gradients = gradients["batched-v3"], gradients["batched-v4"]
    assert v3_gradients and set(v3_gradients) == set(v4_gradients)
    for name, expected in v3_gradients.items():
        torch.testing.assert_close(v4_gradients[name], expected, rtol=1e-8, atol=1e-11)
