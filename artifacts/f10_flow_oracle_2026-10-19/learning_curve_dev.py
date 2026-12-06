"""Development-toy learning curve for budgeting the learned F10 amendment (review M1).

    PYTHONPATH=src:tests python artifacts/f10_flow_oracle_2026-10-19/learning_curve_dev.py OUTPUT.json

Same development toy and reduced-capacity production field as
calibrate_learned_f10.py.  Batch 64, Adam 1e-3, seed 0.  rho_v is in the
production loss metric (coordinate term divided by the atom count), with 5 x 128
production path samples at fixed evaluation seed 11.  Only rho_v is measured
here; it costs seconds.  The endpoint quadrature (about 35 min) is not run.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

import calibrate_learned_f10 as cal
import test_flow_oracle_learned as toy_module
from crystalatlas.flow_oracle_learned import (
    LearnedToyField,
    toy_oracle,
    train_on_toy,
    velocity_relative_error,
)

CHECKPOINTS = (0, 250, 500, 1000, 1500, 2000)


def main() -> None:
    output = Path(sys.argv[1])
    model = cal.production_model(0, **cal.FIELD)
    toy = toy_module._toy(model)
    oracle = toy_oracle(model, toy)
    field = LearnedToyField(model, toy.cover)
    curve, losses, done = [], [], 0
    for checkpoint in CHECKPOINTS:
        started = time.perf_counter()
        if checkpoint > done:
            losses += train_on_toy(
                model, toy, steps=checkpoint - done, batch_size=64,
                learning_rate=1e-3, seed=checkpoint,
            )
        done = checkpoint
        entry = {
            "steps": checkpoint,
            "train_seconds": round(time.perf_counter() - started, 1),
            "mean_loss_last_100": float(np.mean(losses[-100:])) if losses else None,
            "relative_velocity_error": velocity_relative_error(
                field, oracle, times=(0.1, 0.3, 0.5, 0.7, 0.9), samples_per_time=128, seed=11
            )["relative_velocity_error"],
        }
        curve.append(entry)
        print(entry, flush=True)
        output.write_text(json.dumps({"field": cal.FIELD, "batch": 64, "curve": curve}, indent=1))


if __name__ == "__main__":
    main()
