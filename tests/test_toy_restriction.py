"""The record restriction of an F10 toy (R1_LOG 2026-11-29, Phase C section C: E1-r1).

``F10Toy.restricted`` keeps the chosen records, in order, at uniform weight.  Its layout-gauge
oracle must be the full oracle's conditional law given the record: state by state, the full log
density is the mean of the record densities, and the full exact velocity is the record
velocities mixed by their posterior.  Checked on E1 (residual group of order 4 acting on one
coordinate) and E2 (two orbits, a two-dimensional torus).
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1] / "artifacts/f10_flow_oracle_2026-10-19")
)
import evaluate_heldout_f10 as heldout  # noqa: E402

from crystalatlas.errors import DomainError  # noqa: E402
from crystalatlas.flow_oracle_learned import toy_oracle  # noqa: E402

F64 = torch.float64


@pytest.fixture(scope="module")
def model():  # type: ignore[no-untyped-def]
    return heldout.subject_model(0, device="cpu", dtype=F64, tiny=True)


def test_restriction_keeps_the_chosen_records(model) -> None:  # type: ignore[no-untyped-def]
    toy = heldout.build_toy(model, "E1")
    one = toy.restricted((1,))
    assert one.scaffolds == (toy.scaffolds[1],)
    assert len(one.metrics) == 1 and (one.metrics[0] == toy.metrics[1]).all()
    assert (one.sigma_z, one.sigma_eta) == (toy.sigma_z, toy.sigma_eta)
    assert one.cover == toy.cover
    assert toy.restricted((2, 0)).scaffolds == (toy.scaffolds[2], toy.scaffolds[0])
    oracle = toy_oracle(model, one, layout_gauge=True)
    assert oracle.weights.tolist() == [1.0]
    assert oracle.z_data[:, 0].tolist() == pytest.approx([0.3], abs=1e-12)
    assert oracle.eta_data[:, 0].tolist() == pytest.approx([0.18], abs=1e-12)
    assert len(oracle.cartesian_actions) == 4


@pytest.mark.parametrize("records", [(), (1, 1), (3,), (-1,), (True,), (0.5,)])
def test_restriction_is_validated(model, records) -> None:  # type: ignore[no-untyped-def]
    toy = heldout.build_toy(model, "E1")
    with pytest.raises(DomainError, match="records"):
        toy.restricted(records)


@pytest.mark.parametrize("name", ["E1", "E2"])
def test_the_full_oracle_is_the_posterior_mixture_of_record_oracles(model, name) -> None:  # type: ignore[no-untyped-def]
    toy = heldout.build_toy(model, name)
    full = toy_oracle(model, toy, layout_gauge=True)
    parts = [
        toy_oracle(model, toy.restricted((record,)), layout_gauge=True)
        for record in range(len(toy.scaffolds))
    ]
    generator = torch.Generator().manual_seed(20261129)
    time = 0.01 + 0.98 * torch.rand(256, generator=generator, dtype=F64)
    path = full.sample_paths(time, generator=generator)
    z, eta = path.state.z, path.state.eta
    logs = torch.stack([part._mixture_at_times(time, z, eta)[0] for part in parts])
    full_log = full._mixture_at_times(time, z, eta)[0]
    torch.testing.assert_close(
        torch.logsumexp(logs, 0) - math.log(len(parts)), full_log, rtol=0.0, atol=1e-10
    )
    posterior = torch.softmax(logs, 0)
    exact = full.velocity_at_times(time, z, eta)
    velocities = [part.velocity_at_times(time, z, eta) for part in parts]
    mixed_z = sum(w[:, None] * v.z for w, v in zip(posterior, velocities, strict=True))
    mixed_eta = sum(w[:, None] * v.eta for w, v in zip(posterior, velocities, strict=True))
    torch.testing.assert_close(mixed_z, exact.z, rtol=0.0, atol=1e-10)
    torch.testing.assert_close(mixed_eta, exact.eta, rtol=0.0, atol=1e-10)
    # The records are distinguishable on these draws, so the identity is not vacuous.
    assert float(posterior.max(0).values.min()) < 0.9 < float(posterior.max(0).values.max())
