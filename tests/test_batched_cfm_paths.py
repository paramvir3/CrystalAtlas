"""Batched CFM paths (``path_batching="batched-v1"``, 2026-11-28 GPU profile).

``conditional_flow_paths_padded`` builds the paths of records of different dimensions in
one padded computation: lattice coordinates zero-padded, torus coordinates zero-padded on
an identity-padded period basis and action.  It must agree with per-record
``conditional_flow_path`` calls (lattice part bit for bit, torus part to rounding), and the
padded objective with the option must consume the same random draws as the default and
give the same losses to rounding.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from test_padded_batching import (  # noqa: E402
    _mixed_scaffolds,
    _reference_metrics,
    mixed_model,  # noqa: F401 - pytest fixture
)

from crystalatlas.errors import DomainError  # noqa: E402
from crystalatlas.flow import (  # noqa: E402
    conditional_flow_path,
    conditional_flow_paths_padded,
)
from crystalatlas.learned import GEOMETRY_PATH_BATCHINGS, LearnedCrystalGenerator  # noqa: E402

pytestmark = pytest.mark.ml

F64 = torch.float64


def _records():  # type: ignore[no-untyped-def]
    generator = torch.Generator().manual_seed(3)
    skew = torch.tensor([[1.0, 0.0, 0.0], [0.5, 1.2, 0.0], [-0.3, 0.4, 0.9]], dtype=F64)
    swap = torch.tensor([[0.0, 1.0], [1.0, 0.0]], dtype=F64)
    specs = [  # (d_z, basis, action, translation)
        (1, torch.eye(1, dtype=F64), torch.tensor([[-1.0]], dtype=F64), None),
        (6, skew, None, torch.tensor([0.25, 0.0, 0.5], dtype=F64)),
        (2, torch.tensor([[0.5, 0.5], [0.0, 1.0]], dtype=F64), swap,
         torch.tensor([0.5, 0.0], dtype=F64)),
        (1, torch.zeros(0, 0, dtype=F64), None, None),
        (3, skew, -torch.eye(3, dtype=F64), None),
    ]
    records = []
    for d, basis, action, shift in specs:
        e = basis.shape[0]
        records.append({
            "z0": torch.randn(d, generator=generator, dtype=F64),
            "z1": torch.randn(d, generator=generator, dtype=F64),
            "eta0": torch.rand(e, generator=generator, dtype=F64) @ basis if e else
            torch.zeros(0, dtype=F64),
            "eta1": torch.rand(e, generator=generator, dtype=F64) @ basis if e else
            torch.zeros(0, dtype=F64),
            "basis": basis, "action": action, "shift": shift,
        })
    times = torch.tensor([0.0, 0.3, 0.71, 0.5, 0.999], dtype=F64)
    return records, times


def test_padded_paths_equal_the_per_record_paths() -> None:
    records, times = _records()
    batched = conditional_flow_paths_padded(
        [r["z0"] for r in records], [r["eta0"] for r in records],
        [r["z1"] for r in records], [r["eta1"] for r in records], times,
        [r["basis"] for r in records],
        torus_actions=[r["action"] for r in records],
        torus_translations=[r["shift"] for r in records],
    )
    for record, time, path in zip(records, times, batched, strict=True):
        single = conditional_flow_path(
            record["z0"], record["eta0"], record["z1"], record["eta1"], time,
            record["basis"], torus_action=record["action"],
            torus_translation=record["shift"],
        )
        assert torch.equal(path.state.z, single.state.z)  # elementwise: bit for bit
        assert torch.equal(path.target_velocity.z, single.target_velocity.z)
        for left, right in ((path.state.eta, single.state.eta),
                            (path.target_velocity.eta, single.target_velocity.eta),
                            (path.torus_delta, single.torus_delta)):
            assert left.shape == right.shape
            torch.testing.assert_close(left, right, rtol=1e-12, atol=1e-13)


def test_padded_paths_are_validated() -> None:
    records, times = _records()
    arguments = (
        [r["z0"] for r in records], [r["eta0"] for r in records],
        [r["z1"] for r in records], [r["eta1"] for r in records],
    )
    bases = [r["basis"] for r in records]
    actions = [r["action"] for r in records]
    shifts = [r["shift"] for r in records]
    with pytest.raises(ValueError, match="one value per record"):
        conditional_flow_paths_padded(*arguments, times[:2], bases, torus_actions=actions,
                                      torus_translations=shifts)
    singular = list(bases)
    singular[1] = torch.zeros(3, 3, dtype=F64)
    with pytest.raises(ValueError, match="nonsingular"):
        conditional_flow_paths_padded(*arguments, times, singular, torus_actions=actions,
                                      torus_translations=shifts)
    broken = list(actions)
    broken[0] = torch.tensor([[float("nan")]], dtype=F64)
    with pytest.raises(ValueError, match="finite"):
        conditional_flow_paths_padded(*arguments, times, bases, torus_actions=broken,
                                      torus_translations=shifts)
    with pytest.raises(ValueError, match="every record"):
        conditional_flow_paths_padded(*arguments, times, bases[:-1], torus_actions=actions,
                                      torus_translations=shifts)


@pytest.mark.parametrize("cfm_target", ("sampled-v1", "rao-blackwell-v1"))
def test_the_objective_draws_the_same_and_agrees_to_rounding(  # noqa: F811
    mixed_model, cfm_target: str  # noqa: F811
) -> None:
    generator = LearnedCrystalGenerator(mixed_model, allow_untrained=True)
    scaffolds = _mixed_scaffolds()
    metrics = _reference_metrics(mixed_model, scaffolds)
    times = torch.tensor([0.2, 0.45, 0.7, 0.9], dtype=F64)
    mixed_model.eval()
    results, after = {}, {}
    for mode in GEOMETRY_PATH_BATCHINGS:
        stream = torch.Generator().manual_seed(17)
        results[mode] = generator.geometry_cfm_objective_padded(
            scaffolds, metrics, time=times, sigma_z=0.05, sigma_eta=0.03,
            generator=stream, cfm_target=cfm_target, path_batching=mode,
        )
        after[mode] = torch.rand(4, generator=stream, dtype=F64)
    legacy, batched = results["per-record-v1"], results["batched-v1"]
    assert torch.equal(after["per-record-v1"], after["batched-v1"])  # same draws consumed
    torch.testing.assert_close(batched.loss.per_sample, legacy.loss.per_sample,
                               rtol=1e-12, atol=1e-13)
    for left, right in zip(batched.paths, legacy.paths, strict=True):
        assert torch.equal(left.state.z, right.state.z)
        torch.testing.assert_close(left.state.eta, right.state.eta, rtol=1e-12, atol=1e-13)
    if cfm_target == "rao-blackwell-v1":
        assert legacy.sampled_loss is not None and batched.sampled_loss is not None
        torch.testing.assert_close(batched.sampled_loss.per_sample,
                                   legacy.sampled_loss.per_sample, rtol=1e-12, atol=1e-13)
    with pytest.raises(DomainError, match="path_batching"):
        generator.geometry_cfm_objective_padded(
            scaffolds, metrics, time=times, sigma_z=0.05, sigma_eta=0.03,
            generator=torch.Generator().manual_seed(17), path_batching="batched",
        )


def test_a_prevalidated_basis_draws_the_same_bits() -> None:
    from crystalatlas.flow import sample_dequantized_endpoint_and_noise, sample_product_base

    basis = torch.tensor([[1.0, 0.0], [0.5, 1.2]], dtype=F64)
    results = []
    for validated in (False, True):
        stream = torch.Generator().manual_seed(9)
        base = sample_product_base(3, basis, dtype=F64, generator=stream,
                                   period_basis_validated=validated)
        endpoint, noise = sample_dequantized_endpoint_and_noise(
            torch.zeros(3, dtype=F64), torch.tensor([0.2, 0.7], dtype=F64), basis,
            sigma_z=0.1, sigma_eta=0.05, generator=stream, period_basis_validated=validated,
        )
        results.append((base.z, base.eta, endpoint.z, endpoint.eta, noise,
                        torch.rand(2, generator=stream, dtype=F64)))
    for left, right in zip(*results, strict=True):
        assert torch.equal(left, right)


def test_metrics_grouped_by_chart_equal_the_per_bridge_metrics(mixed_model) -> None:  # noqa: F811
    from crystalatlas.geometry import ContinuousCover
    from crystalatlas.nn.bridge import (
        lattice_pullback_metrics,
        lattice_pullback_metrics_by_chart,
    )

    generator = LearnedCrystalGenerator(mixed_model, allow_untrained=True)
    scaffolds = _mixed_scaffolds() * 2  # every chart twice, through distinct records
    bridges = [
        generator._bridge(mixed_model.layout(ContinuousCover.from_exact_scaffold(scaffold)),
                          torch.device("cpu"), F64)
        for scaffold in scaffolds
    ]
    stream = torch.Generator().manual_seed(4)
    zs = [torch.randn(bridge.lattice_dimension, generator=stream, dtype=F64) * 0.3
          for bridge in bridges]
    grouped = lattice_pullback_metrics_by_chart(bridges, zs)
    reference = lattice_pullback_metrics(bridges, zs)
    assert len(grouped) == len(reference) == len(scaffolds)
    for left, right in zip(grouped, reference, strict=True):
        torch.testing.assert_close(left, right, rtol=1e-12, atol=1e-13)


def test_cached_target_tensors_are_fresh_exact_copies(mixed_model) -> None:  # noqa: F811
    from crystalatlas.geometry import ContinuousCover

    generator = LearnedCrystalGenerator(mixed_model, allow_untrained=True)
    scaffold = _mixed_scaffolds()[1]
    metric = _reference_metrics(mixed_model, (scaffold,))[0]
    layout = mixed_model.layout(ContinuousCover.from_exact_scaffold(scaffold))
    device = torch.device("cpu")
    first = generator._encoded_target(layout, scaffold, metric, device, F64)
    second = generator._encoded_target(layout, scaffold, metric, device, F64)
    arrays = generator._encoded_arrays(layout, scaffold, metric)
    for left, right, array in zip(first, second, arrays, strict=True):
        assert torch.equal(left, right)
        assert torch.equal(left, torch.tensor(array, dtype=F64))
        assert left.data_ptr() != right.data_ptr()  # no consumer aliases the cache
    first[0].add_(1.0)  # mutating a returned tensor leaves the cache intact
    assert torch.equal(generator._encoded_target(layout, scaffold, metric, device, F64)[0],
                       second[0])


def _element(matrix, shift):  # type: ignore[no-untyped-def]
    import numpy as np

    rows = np.round(np.asarray(matrix, dtype=np.float64), 12).tobytes()
    return rows + (b"" if shift is None else np.round(
        np.mod(np.asarray(shift, dtype=np.float64), 1.0), 12).tobytes())


def test_table_digits_draw_the_uniform_law_of_the_legacy_sampler(mixed_model) -> None:  # noqa: F811
    import numpy as np

    from crystalatlas.geometry import ContinuousCover

    generator = LearnedCrystalGenerator(mixed_model, allow_untrained=True)
    layouts = [mixed_model.layout(ContinuousCover.from_exact_scaffold(scaffold))
               for scaffold in _mixed_scaffolds()]
    tables = [generator._residual_action_table(layout) for layout in layouts]
    index = max(range(len(tables)), key=lambda item: tables[item].cardinality)
    layout, table = layouts[index], tables[index]
    assert table.cardinality > 1, "the fixture needs a nontrivial residual group"
    matrices, shifts = table.actions(table.all_rows())
    group = {_element(matrices[i], None if shifts is None else shifts[i])
             for i in range(len(matrices))}
    draws = 400 * len(group)
    counts = {"digits": {}, "legacy": {}}
    stream = torch.Generator().manual_seed(31)
    for _ in range(draws):
        digits = tuple(int(torch.randint(m, (), generator=stream)) for m in table.moduli)
        element = _element(*table.action(digits))
        counts["digits"][element] = counts["digits"].get(element, 0) + 1
        matrix, shift = generator._sample_residual_torus_action(
            layout, generator=stream, device=torch.device("cpu"), dtype=F64)
        element = _element(matrix.numpy(), None if shift is None else shift.numpy())
        counts["legacy"][element] = counts["legacy"].get(element, 0) + 1
    expected = draws / len(group)
    for name, histogram in counts.items():
        assert set(histogram) == group, name  # exactly the certified group
        chi2 = sum((histogram[element] - expected) ** 2 / expected for element in group)
        # chi-square with |G| - 1 degrees of freedom; 6 sigma above its mean
        dof = len(group) - 1
        assert chi2 < dof + 6.0 * np.sqrt(2.0 * dof), (name, chi2, dof)


def test_batched_v2_runs_on_the_cpu_stream(mixed_model) -> None:  # noqa: F811
    generator = LearnedCrystalGenerator(mixed_model, allow_untrained=True)
    scaffolds = _mixed_scaffolds()
    metrics = _reference_metrics(mixed_model, scaffolds)
    times = torch.tensor([0.2, 0.45, 0.7, 0.9], dtype=F64)
    mixed_model.eval()
    results = []
    for _ in range(2):
        result = generator.geometry_cfm_objective_padded(
            scaffolds, metrics, time=times, sigma_z=0.05, sigma_eta=0.03,
            generator=torch.Generator().manual_seed(17), path_batching="batched-v2",
        )
        results.append(result)
        assert bool(torch.isfinite(result.loss.per_sample).all())
    # Reproducible for a fixed stream.
    assert torch.equal(results[0].loss.per_sample, results[1].loss.per_sample)
    # With no generator, the action digits come from the global CPU stream.
    state = torch.get_rng_state()
    generator.geometry_cfm_objective_padded(
        scaffolds, metrics, time=times, sigma_z=0.05, sigma_eta=0.03,
        path_batching="batched-v2",
    )
    assert not torch.equal(state, torch.get_rng_state())


def _gauge_model(mixed_model, kind: str, device: str):  # type: ignore[no-untyped-def]  # noqa: F811
    from dataclasses import replace

    from crystalatlas.learned import CrystalAtlasModel

    config = mixed_model.scientific_config
    config = replace(config, model=replace(config.model, geometry_residual_gauge=kind))
    torch.manual_seed(31)
    return CrystalAtlasModel(config, catalogue=mixed_model.catalogue).double().to(device)


@pytest.mark.parametrize("device", ["cpu"] + (["cuda:0"] if torch.cuda.is_available() else []))
@pytest.mark.parametrize("kind", ("relabel-v1", "normalizer-v2", "normalizer-v3"))
@pytest.mark.parametrize("cfm_target", ("sampled-v1", "rao-blackwell-v1"))
def test_batched_v3_is_batched_v1_bit_for_bit(  # noqa: F811
    mixed_model, kind: str, cfm_target: str, device: str  # noqa: F811
) -> None:
    """``batched-v3`` reads the residual draws once per batch: same draws, same losses."""

    model = _gauge_model(mixed_model, kind, device)
    model.eval()
    generator = LearnedCrystalGenerator(model, allow_untrained=True)
    scaffolds = _mixed_scaffolds()
    metrics = _reference_metrics(model, scaffolds)
    times = torch.tensor([0.2, 0.45, 0.7, 0.9], dtype=F64)
    results, after = {}, {}
    for mode in ("batched-v1", "batched-v3"):
        stream = torch.Generator(device=device).manual_seed(17)
        results[mode] = generator.geometry_cfm_objective_padded(
            scaffolds, metrics, time=times, sigma_z=0.05, sigma_eta=0.03,
            generator=stream, cfm_target=cfm_target, path_batching=mode,
        )
        after[mode] = torch.rand(4, generator=stream, device=device, dtype=F64)
    v1, v3 = results["batched-v1"], results["batched-v3"]
    assert torch.equal(after["batched-v1"], after["batched-v3"])  # the same draws consumed
    assert torch.equal(v1.loss.per_sample, v3.loss.per_sample)
    for left, right in zip(v1.paths, v3.paths, strict=True):
        assert torch.equal(left.state.z, right.state.z)
        assert torch.equal(left.state.eta, right.state.eta)
    if cfm_target == "rao-blackwell-v1":
        assert torch.equal(v1.sampled_loss.per_sample, v3.sampled_loss.per_sample)


def test_batched_v3_reads_the_draws_once_per_batch(  # noqa: F811
    mixed_model, monkeypatch: pytest.MonkeyPatch  # noqa: F811
) -> None:
    """No per-draw host read: the batch's residual draws come back in one ``.cpu()``."""

    model = _gauge_model(mixed_model, "normalizer-v3", "cpu")
    model.eval()
    generator = LearnedCrystalGenerator(model, allow_untrained=True)
    scaffolds = _mixed_scaffolds()
    metrics = _reference_metrics(model, scaffolds)
    times = torch.tensor([0.2, 0.45, 0.7, 0.9], dtype=F64)
    calls = {"item": 0}
    original_item = torch.Tensor.item

    def counted_item(self):  # type: ignore[no-untyped-def]
        calls["item"] += 1
        return original_item(self)

    counts = {}
    for mode in ("batched-v1", "batched-v3"):
        calls["item"] = 0
        monkeypatch.setattr(torch.Tensor, "item", counted_item)
        generator.geometry_cfm_objective_padded(
            scaffolds, metrics, time=times, sigma_z=0.05, sigma_eta=0.03,
            generator=torch.Generator().manual_seed(17), path_batching=mode,
        )
        monkeypatch.setattr(torch.Tensor, "item", original_item)
        counts[mode] = calls["item"]
    # Every gauge draw of batched-v1 is one .item(): at least one per record more.
    assert counts["batched-v3"] + len(scaffolds) <= counts["batched-v1"]
