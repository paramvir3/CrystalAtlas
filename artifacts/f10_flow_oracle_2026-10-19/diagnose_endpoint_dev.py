"""Development diagnosis: small velocity error, large endpoint error (review M1).

    PYTHONPATH=src:tests:artifacts/f10_flow_oracle_2026-10-19 python \
        artifacts/f10_flow_oracle_2026-10-19/diagnose_endpoint_dev.py STATE.pt OUTPUT.json \
        [--device cuda --dtype float32]

The normalizer-v2 calibration gave rho_v = 0.045 (t <= 0.9) but an endpoint density
L1 of 0.44 with only 0.855 of the flow mass inside the quadrature window.  This
separates the candidate causes without the reverse-mode Jacobian:
* rho_v per time, including t = 0.95 and 0.99;
* forward Monte Carlo through the learned production RK4 flow (8192 base draws):
  the endpoint z mean/std, the mass outside the window, and torus Fourier moments,
  compared with the oracle's exact endpoint moments;
* the same Monte Carlo with the oracle velocity, as the control.
The trained state is saved to STATE.pt (training is skipped if it exists).
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import torch

import calibrate_learned_f10 as cal
import test_flow_oracle_learned as toy_module
from crystalatlas.config import NumericsConfig
from crystalatlas.flow import FlowState, integrate_rk4, sample_product_base
from crystalatlas.flow_oracle_learned import (
    LearnedToyField,
    toy_oracle,
    train_on_toy,
    velocity_relative_error,
)


def forward_statistics(  # type: ignore[no-untyped-def,type-arg]
    field, oracle, count: int, seed: int, *, device: str = "cpu", dtype=torch.float64
) -> dict:
    generator = torch.Generator().manual_seed(seed)
    base = sample_product_base(
        oracle.lattice_dimension, oracle.period_basis, batch_shape=(count,), generator=generator
    )
    base_z = base.z.to(device=device, dtype=dtype)
    base_eta = base.eta.to(device=device, dtype=dtype)
    period = oracle.period_basis.to(device=device, dtype=dtype)
    ends_z, ends_eta = [], []
    with torch.no_grad():
        for start in range(0, count, 512):  # the field's dense workspace budget
            end = integrate_rk4(
                field,
                FlowState(base_z[start : start + 512], base_eta[start : start + 512]),
                period,
                num_steps=NumericsConfig().ode_steps,
            ).final_state
            ends_z.append(end.z.double().cpu())
            ends_eta.append(end.eta.double().cpu())
    z = torch.cat(ends_z)[:, 0].double()
    a = (torch.cat(ends_eta).double() @ torch.linalg.inv(oracle.period_basis))[:, 0]
    low = float(oracle.z_data.min()) - 6.0 * oracle.sigma_z
    high = float(oracle.z_data.max()) + 6.0 * oracle.sigma_z
    # Exact endpoint z-marginal: the record mixture of N(z_m, sigma_z^2), on 0.25 bins.
    edges = torch.arange(low, high + 0.25, 0.25, dtype=torch.float64)
    histogram = torch.histc(z, bins=len(edges) - 1, min=float(edges[0]), max=float(edges[-1]))
    normal = torch.distributions.Normal(0.0, 1.0)
    exact_mass = torch.zeros(len(edges) - 1, dtype=torch.float64)
    for centre, weight in zip(oracle.z_data[:, 0].tolist(), oracle.weights.tolist(), strict=True):
        cdf = normal.cdf((edges - centre) / oracle.sigma_z)
        exact_mass += weight * (cdf[1:] - cdf[:-1])
    result: dict[str, object] = {
        "z_bins": edges.tolist(),
        "z_mass_learned": (histogram / count).tolist(),
        "z_mass_exact": exact_mass.tolist(),
        "z_marginal_total_variation": 0.5 * float((histogram / count - exact_mass).abs().sum()),
        "z_mean": float(z.mean()),
        "z_std": float(z.std()),
        "outside_window": float(((z < low) | (z > high)).double().mean()),
        "exact_z_mean": oracle.moment(1.0, (0,), z_index=0, z_power=1).real,
        "exact_z_second": oracle.moment(1.0, (0,), z_index=0, z_power=2).real,
        "z_second": float((z * z).mean()),
        "fourier": [],
    }
    for n in (1, 2, 3, 4, 8):
        estimate = complex(torch.exp(2j * math.pi * n * a).mean())
        exact = oracle.moment(1.0, (n,))
        result["fourier"].append(  # type: ignore[union-attr]
            {"n": n, "estimate": [estimate.real, estimate.imag],
             "exact": [exact.real, exact.imag], "abs_error": abs(estimate - exact),
             "monte_carlo_se": 1.0 / math.sqrt(count)}
        )
    return result


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("state", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--dtype", choices=tuple(cal.DTYPES), default="float64")
    args = parser.parse_args()
    state_path, output = args.state, args.output
    device, dtype = args.device, cal.DTYPES[args.dtype]
    model = cal.production_model(0, device=device, dtype=dtype, **cal.FIELD)
    toy = toy_module._toy(model)
    oracle = toy_oracle(model, toy, layout_gauge=True)
    field = LearnedToyField(model, toy.cover)
    if state_path.exists():
        model.load_state_dict(torch.load(state_path, map_location=device))
    else:
        train_on_toy(model, toy, steps=cal.STEPS, batch_size=cal.BATCH, learning_rate=1e-3,
                     final_learning_rate=1e-5, seed=7)
        torch.save(model.state_dict(), state_path)
    model.eval()
    report: dict[str, object] = {
        "device": str(device),
        "dtype": args.dtype,
        "per_time_rho_v": {},
    }
    for t in (0.1, 0.3, 0.5, 0.7, 0.9, 0.95, 0.99):
        report["per_time_rho_v"][str(t)] = velocity_relative_error(  # type: ignore[index]
            field, oracle, times=(t,), samples_per_time=256, seed=13
        )
    print(report, flush=True)
    report["learned_forward"] = forward_statistics(
        field, oracle, 8192, 3, device=device, dtype=dtype
    )
    print("learned", report["learned_forward"], flush=True)
    report["oracle_forward"] = forward_statistics(oracle.velocity, oracle, 8192, 3)
    print("oracle", report["oracle_forward"], flush=True)
    output.write_text(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    main()
