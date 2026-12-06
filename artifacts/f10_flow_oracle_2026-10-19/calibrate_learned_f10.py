"""Calibration of the learned F10 measurements on the DEVELOPMENT toy (review M1).

    PYTHONPATH=src:tests:artifacts/f10_flow_oracle_2026-10-19 python \
        artifacts/f10_flow_oracle_2026-10-19/calibrate_learned_f10.py OUTPUT.json

Development toy only: P2_13 with one 4a carbon orbit, records
z = (-0.3, 0.5, 1.2) and x = (3/25, 3/10, 41/100), sigma_z = 0.25 and
sigma_eta = 0.125 (tests/test_flow_oracle_learned.py).  The held-out
evaluation toys are declared in the amendment draft and are NOT run here.

Production objective with ``geometry_residual_gauge = "normalizer-v2"``
(option (a)): every path's residual action is uniform on the cover's certified
group.  For P2_13 4a that group is {x, x + 1/2, 1/4 - x, 3/4 - x}
(``crystalatlas.residual_gauge``).  The comparison oracle carries the same group
(``toy_oracle(..., layout_gauge=True)``) and is exactly the production law.

Field: the production architecture and code path at reduced capacity
(``invariant_global``, scalar width 64, vector width 16, 3 layers, 4 heads, 16
radial features).  The production capacity costs 0.82 s per step and about
116 min per endpoint quadrature on this CPU.  Adam with a cosine decay
1e-3 -> 1e-5 over 3000 steps, batch 64, seeds 0 and 1.  Recorded:
* rho_v in the production loss metric (t = 0.1, 0.3, 0.5, 0.7, 0.9, 64 path
  samples each) at steps 0 and 3000, plus the mean CFM loss of the last 100 steps;
* at step 3000 of seed 0 only (about 35 min): the endpoint density L1 and moment
  errors by deterministic quadrature (z step 0.25, 16 torus points, production
  RK4 steps).
"""

from __future__ import annotations

import json
import platform
import time
from pathlib import Path

import numpy as np
import torch

import test_flow_oracle_learned as toy_module
from crystalatlas.config import CrystalAtlasConfig, DomainConfig, ModelConfig, NumericsConfig
from crystalatlas.flow_oracle_learned import (
    LearnedToyField,
    endpoint_errors,
    toy_oracle,
    train_on_toy,
    velocity_relative_error,
)
from crystalatlas.learned import CrystalAtlasModel

STEPS = 3000
BATCH = 64
SEEDS = (0, 1)
ENDPOINT_SEEDS = (0,)
FIELD = dict(
    geometry_scalar_width=64,
    geometry_vector_width=16,
    geometry_layers=3,
    attention_heads=4,
    radial_features=16,
)
TIMES = (0.1, 0.3, 0.5, 0.7, 0.9)


def production_model(  # type: ignore[no-untyped-def]
    seed: int,
    *,
    residual_gauge: str = "normalizer-v2",
    device: str = "cpu",
    dtype: torch.dtype = torch.float64,
    **field,
) -> CrystalAtlasModel:
    torch.manual_seed(seed)
    config = CrystalAtlasConfig(
        domain=DomainConfig(
            element_vocabulary=(6, 8),
            dng_element_vocabulary=(6, 8),
            max_distinct_elements=2,
            max_raw_atoms=8,
            max_formula_units=8,
        ),
        model=ModelConfig(
            composition_width=16,
            composition_layers=1,
            selector_width=16,
            selector_layers=1,
            geometry_residual_gauge=residual_gauge,
            # The 2026-10 calibrations and amendment A-F10L bind the legacy head;
            # commutant-v2 became the package default on 2026-10-29.
            **({"geometry_lattice_head": "truncated-v1"} | field),
        ),
    )
    model = CrystalAtlasModel(config, catalogue=toy_module._catalogue())
    return model.to(device=device, dtype=dtype)


DTYPES = {"float64": torch.float64, "float32": torch.float32}


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--dtype", choices=tuple(DTYPES), default="float64")
    args = parser.parse_args()
    output, device, dtype = args.output, args.device, DTYPES[args.dtype]
    report: dict[str, object] = {
        "schema": "crystalatlas.f10-learned-calibration.v2",
        "toy": "development: P2_13 4a carbon, z=(-0.3,0.5,1.2), x=(3/25,3/10,41/100)",
        "residual_gauge": "normalizer-v2 (certified group of order 4)",
        "python": platform.python_version(),
        "torch": torch.__version__,
        "ode_steps": NumericsConfig().ode_steps,
        "optimizer": f"Adam cosine 1e-3 -> 1e-5 over {STEPS} steps, batch {BATCH}",
        "field": FIELD,
        "device": str(device),
        "dtype": args.dtype,
        "runs": [],
    }
    for seed in SEEDS:
        model = production_model(seed, device=device, dtype=dtype, **FIELD)
        toy = toy_module._toy(model)
        oracle = toy_oracle(model, toy, layout_gauge=True)
        field = LearnedToyField(model, toy.cover)
        run: dict[str, object] = {"seed": seed}
        run["untrained_relative_velocity_error"] = velocity_relative_error(
            field, oracle, times=TIMES, samples_per_time=64, seed=11
        )["relative_velocity_error"]
        started = time.perf_counter()
        losses = train_on_toy(
            model,
            toy,
            steps=STEPS,
            batch_size=BATCH,
            learning_rate=1e-3,
            final_learning_rate=1e-5,
            seed=seed * 1000 + 7,
        )
        run["train_seconds"] = round(time.perf_counter() - started, 1)
        run["mean_loss_last_100"] = float(np.mean(losses[-100:]))
        run["relative_velocity_error"] = velocity_relative_error(
            field, oracle, times=TIMES, samples_per_time=64, seed=11
        )["relative_velocity_error"]
        print(seed, run, flush=True)
        if seed in ENDPOINT_SEEDS:
            started = time.perf_counter()
            endpoint = endpoint_errors(
                field,
                oracle,
                z_step=0.25,
                torus_points=16,
                steps=NumericsConfig().ode_steps,
                chunk_size=32,
                dtype=dtype,
                device=device,
            )
            run |= {
                "density_l1": endpoint["density_l1"],
                "flow_mass": endpoint["flow_mass"],
                "target_mass": endpoint["target_mass"],
                "max_relative_moment_error": endpoint["max_relative_moment_error"],
                "moments": endpoint["moments"],
                "endpoint_seconds": round(time.perf_counter() - started, 1),
            }
            print(seed, {k: v for k, v in run.items() if k != "moments"}, flush=True)
        report["runs"].append(run)  # type: ignore[union-attr]
        output.write_text(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    main()
