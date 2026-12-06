"""Development-toy budget scan of the learned F10 field (review M1).

    PYTHONPATH=src:tests:artifacts/f10_flow_oracle_2026-10-19 python \
        artifacts/f10_flow_oracle_2026-10-19/budget_scan_dev.py OUTPUT.json \
        --field production --batch 256 --steps 10000 [--device cuda --dtype float32]

Development toy only (calibrate_learned_f10.py).  The objective gauge
(``--gauge``: normalizer-v2, or the racemic normalizer-v3), the review-M2 radial
pair widths and the lattice head are options.  Adam with a cosine decay
1e-3 -> 1e-5 over ``--steps``.  It measures whether the
learned endpoint law converges with budget and capacity:
* rho_v per time (pooled, lattice and torus), 256 path samples per time;
* forward Monte Carlo of ``--samples`` base draws through the production RK4
  flow: binned z-marginal total variation against the exact mixture, z moments
  and torus Fourier moments (diagnose_endpoint_dev.forward_statistics).
The oracle-velocity control of the same estimator gives its Monte Carlo floor.
The held-out toys are NOT run.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import platform
import time
from pathlib import Path

import calibrate_learned_f10 as cal
import diagnose_endpoint_dev as diagnose
import numpy as np
import test_flow_oracle_learned as toy_module
import torch

from crystalatlas.config import NumericsConfig
from crystalatlas.flow_oracle_learned import (
    LearnedToyField,
    toy_oracle,
    train_on_toy,
    velocity_relative_error,
)

FIELDS = {"reduced": cal.FIELD, "production": {}}
TIMES = (0.1, 0.3, 0.5, 0.7, 0.9, 0.95, 0.99)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--field", choices=tuple(FIELDS), default="production")
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--steps", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--samples", type=int, default=32768)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", choices=tuple(cal.DTYPES), default="float32")
    parser.add_argument("--control", action="store_true", help="also run the oracle control")
    parser.add_argument(
        "--gauge", choices=("normalizer-v2", "normalizer-v3"), default="normalizer-v2"
    )
    parser.add_argument(
        "--radial-widths", type=float, nargs="*", default=(), help="review M2 widths in A"
    )
    parser.add_argument(
        "--lattice-head", choices=("truncated-v1", "commutant-v2"), default="truncated-v1"
    )
    parser.add_argument(
        "--max-radial-images",
        type=int,
        default=None,
        help="DIAGNOSTIC override of the Transformer's radial image budget (not a ModelConfig "
        "option); the 4096 default overflows on small cells of the CFM base",
    )
    args = parser.parse_args()
    dtype = cal.DTYPES[args.dtype]
    options = dict(FIELDS[args.field])
    if args.radial_widths:
        options["geometry_radial_gaussian_widths"] = tuple(args.radial_widths)
    options["geometry_lattice_head"] = args.lattice_head
    model = cal.production_model(
        args.seed, residual_gauge=args.gauge, device=args.device, dtype=dtype, **options
    )
    if args.max_radial_images is not None:
        transformer = model.geometry_field.transformer
        transformer.config = dataclasses.replace(
            transformer.config, max_radial_images=args.max_radial_images
        )
    toy = toy_module._toy(model)
    oracle = toy_oracle(model, toy, layout_gauge=True)
    field = LearnedToyField(model, toy.cover)
    report: dict[str, object] = {
        "diagnostic_max_radial_images": args.max_radial_images,
        "schema": "crystalatlas.f10-budget-scan-dev.v1",
        "toy": "development: P2_13 4a carbon, z=(-0.3,0.5,1.2), x=(3/25,3/10,41/100)",
        "residual_gauge": args.gauge,
        "residual_group_order": len(oracle.lattice_actions),
        "field": args.field,
        "field_options": options,
        "parameters": sum(p.numel() for p in model.geometry_field.parameters()),
        "batch": args.batch,
        "steps": args.steps,
        "seed": args.seed,
        "optimizer": f"Adam cosine 1e-3 -> 1e-5 over {args.steps} steps",
        "ode_steps": NumericsConfig().ode_steps,
        "device": args.device,
        "dtype": args.dtype,
        "python": platform.python_version(),
        "torch": torch.__version__,
    }
    started = time.perf_counter()
    losses = train_on_toy(
        model,
        toy,
        steps=args.steps,
        batch_size=args.batch,
        learning_rate=1e-3,
        final_learning_rate=1e-5,
        seed=args.seed * 1000 + 7,
    )
    report["train_seconds"] = round(time.perf_counter() - started, 1)
    report["mean_loss_by_tenth"] = [
        float(np.mean(chunk)) for chunk in np.array_split(np.asarray(losses), 10)
    ]
    model.eval()
    report["per_time_rho_v"] = {
        str(t): velocity_relative_error(
            field, oracle, times=(t,), samples_per_time=256, seed=13
        )
        for t in TIMES
    }
    print({k: v for k, v in report.items() if k != "per_time_rho_v"}, flush=True)
    print(report["per_time_rho_v"], flush=True)
    started = time.perf_counter()
    report["learned_forward"] = diagnose.forward_statistics(
        field, oracle, args.samples, 3, device=args.device, dtype=dtype
    )
    report["forward_seconds"] = round(time.perf_counter() - started, 1)
    if args.control:
        report["oracle_forward"] = diagnose.forward_statistics(
            oracle.velocity, oracle, args.samples, 3
        )
    summary = {
        name: {
            "z_tv": report[name]["z_marginal_total_variation"],  # type: ignore[index]
            "fourier_abs_error": [
                round(item["abs_error"], 4) for item in report[name]["fourier"]  # type: ignore[index]
            ],
        }
        for name in ("learned_forward", "oracle_forward")
        if name in report
    }
    print(summary, flush=True)
    args.output.write_text(json.dumps(report, indent=1) + "\n")
    torch.save(model.state_dict(), args.output.with_suffix(".pt"))


if __name__ == "__main__":
    main()
