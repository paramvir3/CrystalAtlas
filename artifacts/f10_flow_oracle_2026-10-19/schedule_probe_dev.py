"""Development-toy probe: cosine learning-rate decay (review M1 protocol design).

    PYTHONPATH=src:tests:artifacts/f10_flow_oracle_2026-10-19 python \
        artifacts/f10_flow_oracle_2026-10-19/schedule_probe_dev.py OUTPUT.json

Same development toy, reduced-capacity field, batch 64, and symmetrized target
as calibrate_learned_f10.py.  Seed 0, 3000 steps, Adam with a cosine decay from
1e-3 to 1e-5.  rho_v is measured at the end only.  The constant-rate run of
the same seed plateaus at rho_v of about 0.12 from 1000 to 2000 steps.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import calibrate_learned_f10 as cal
import test_flow_oracle_learned as toy_module
from crystalatlas.flow_oracle_learned import (
    LearnedToyField,
    toy_oracle,
    train_on_toy,
    velocity_relative_error,
)


def main() -> None:
    output = Path(sys.argv[1])
    model = cal.production_model(0, **cal.FIELD)
    toy = toy_module._toy(model)
    oracle = toy_oracle(model, toy, gauge=cal.GAUGE)
    field = LearnedToyField(model, toy.cover)
    started = time.perf_counter()
    losses = train_on_toy(
        model, toy, steps=3000, batch_size=cal.BATCH, learning_rate=1e-3,
        final_learning_rate=1e-5, seed=7,
    )
    rho = velocity_relative_error(
        field, oracle, times=(0.1, 0.3, 0.5, 0.7, 0.9), samples_per_time=64, seed=11
    )["relative_velocity_error"]
    result = {
        "schedule": "cosine 1e-3 -> 1e-5 over 3000 steps",
        "batch": cal.BATCH,
        "field": cal.FIELD,
        "relative_velocity_error": rho,
        "mean_loss_last_100": sum(losses[-100:]) / 100,
        "train_seconds": round(time.perf_counter() - started, 1),
    }
    print(result, flush=True)
    output.write_text(json.dumps(result, indent=1) + "\n")


if __name__ == "__main__":
    main()
