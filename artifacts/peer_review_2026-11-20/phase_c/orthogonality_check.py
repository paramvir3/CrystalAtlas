"""Phase C: is the oracle's v* the conditional mean of U under the production draws?

    PYTHONPATH=src:tests:artifacts/f10_flow_oracle_2026-10-19 python \\
        artifacts/peer_review_2026-11-20/phase_c/orthogonality_check.py E1 --output OUT.json \\
        [--batches 400] [--batch 256] [--seed 20261129]

The CFM population minimizer is ``E[U | X]`` under the law the objective samples.  The F10
harness assumes that law is the toy oracle's, so that ``E[U - v*(X) | X] = 0``.  This checks it
directly on the production batched objective's own draws (called exactly as in
``train_on_toy``; the field's predictions are not used, so a tiny untrained field suffices and
the result does not depend on it): for test functions ``g_k(X)`` and each velocity component
``c``, the mean of ``(U_c - v*_c(X)) g_k(X)`` with its standard error.  Under the assumption
every z-score is standard normal; a non-zero mean in some direction is a mismatch between the
objective's law and the oracle's, located by component and test function.  Float64 on the CPU.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "f10_flow_oracle_2026-10-19"))
import evaluate_heldout_f10 as heldout  # noqa: E402

from crystalatlas.flow_oracle_learned import toy_oracle  # noqa: E402
from crystalatlas.learned import LearnedCrystalGenerator  # noqa: E402

F64 = torch.float64


def test_functions(time_value: torch.Tensor, z: torch.Tensor, eta: torch.Tensor,
                   period: torch.Tensor) -> dict[str, torch.Tensor]:
    """Bounded and polynomial functions of X = (t, z_t, eta_t); eta in lattice coordinates."""

    coefficients = torch.linalg.solve(period.T, eta.T).T  # eta = a @ period
    functions = {"1": torch.ones_like(time_value), "t": time_value,
                 "t>0.8": (time_value > 0.8).to(F64), "t<0.2": (time_value < 0.2).to(F64)}
    for index in range(z.shape[1]):
        functions[f"z{index}"] = z[:, index]
        functions[f"t*z{index}"] = time_value * z[:, index]
        functions[f"z{index}^2"] = z[:, index].square()
        functions[f"tanh(4 z{index})"] = torch.tanh(4.0 * z[:, index])
    for index in range(coefficients.shape[1]):
        angle = 2.0 * math.pi * coefficients[:, index]
        functions[f"sin a{index}"] = torch.sin(angle)
        functions[f"cos a{index}"] = torch.cos(angle)
        functions[f"sin 2a{index}"] = torch.sin(2.0 * angle)
    return functions


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("toy", choices=tuple(heldout.TOYS))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batches", type=int, default=400)
    parser.add_argument("--batch", type=int, default=heldout.BATCH)
    parser.add_argument("--seed", type=int, default=20261129)
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit(f"{args.output} exists; results are never overwritten")
    torch.set_num_threads(2)
    model = heldout.subject_model(0, device="cpu", dtype=F64, tiny=True)
    toy = heldout.build_toy(model, args.toy)
    oracle = toy_oracle(model, toy, layout_gauge=True)
    generator = LearnedCrystalGenerator(model, allow_untrained=True)
    period = oracle.period_basis
    sums: dict[str, list[float]] = {}
    count = 0
    started = time.perf_counter()
    stream = torch.Generator().manual_seed(args.seed)
    with torch.no_grad():
        for _ in range(args.batches):
            records = torch.randint(
                len(toy.scaffolds), (args.batch,), generator=stream
            ).tolist()
            times = torch.rand(args.batch, generator=stream, dtype=F64)
            result = generator.geometry_cfm_objective_batch(
                tuple(toy.scaffolds[i] for i in records),
                tuple(toy.metrics[i] for i in records),
                time=times, sigma_z=toy.sigma_z, sigma_eta=toy.sigma_eta,
                generator=stream, geometry_field=model.geometry_field,
            )
            z, eta = result.path.state.z, result.path.state.eta
            exact = oracle.velocity_at_times(times, z, eta)
            residuals = {f"U_z{i}": result.path.target_velocity.z[:, i] - exact.z[:, i]
                         for i in range(z.shape[1])}
            residuals.update({
                f"U_eta{i}": result.path.target_velocity.eta[:, i] - exact.eta[:, i]
                for i in range(eta.shape[1])
            })
            functions = test_functions(times, z, eta, period)
            for component, residual in residuals.items():
                for name, function in functions.items():
                    product = residual * function
                    entry = sums.setdefault(f"{component} x {name}", [0.0, 0.0])
                    entry[0] += float(product.sum())
                    entry[1] += float(product.square().sum())
            count += args.batch
    rows = {}
    for key, (total, squares) in sums.items():
        mean = total / count
        se = math.sqrt(max(squares / count - mean * mean, 0.0) / (count - 1))
        rows[key] = {"mean": mean, "se": se, "z": mean / se if se > 0 else 0.0}
    worst = max(rows.items(), key=lambda item: abs(item[1]["z"]))
    output = {
        "schema": "crystalatlas.review-2026-11-20.phase-c-orthogonality.v1",
        "toy": args.toy, "samples": count, "seed": args.seed, "dtype": "float64",
        "tests": len(rows), "max_abs_z": abs(worst[1]["z"]), "worst": worst[0],
        "rows": rows, "seconds": round(time.perf_counter() - started, 1),
    }
    with args.output.open("x") as handle:
        json.dump(output, handle, indent=1)
    print(json.dumps({key: output[key] for key in ("samples", "tests", "max_abs_z", "worst")}))
    for key, value in sorted(rows.items(), key=lambda item: -abs(item[1]["z"]))[:8]:
        print(f"{key:28s} mean {value['mean']:+.5f} se {value['se']:.5f} z {value['z']:+.2f}")


if __name__ == "__main__":
    main()
