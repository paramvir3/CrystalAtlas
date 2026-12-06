"""Held-out learned-F10 evaluation, exactly as amendment A-F10L §4-§7 declares it.

    PYTHONPATH=src:tests:artifacts/f10_flow_oracle_2026-10-19 python \
        artifacts/f10_flow_oracle_2026-10-19/evaluate_heldout_f10.py {E1,E2} OUTPUT.json \
        --amendment-sha256 HASH [--device cuda --dtype float32]

The script refuses to run until the amendment is approved.  Two conditions must
hold: the amendment file's status line starts with ``**Status: approved``, and
``HASH`` is the SHA-256 of that file.  Theory §4.10 then fixes the thresholds
before any held-out run.  The script trains seeds 0, 1 and 2 (§4), measures
§5, applies §6 to every seed, and writes everything it measured, pass or fail.
``--self-test`` runs the measurement code on a tiny untrained field on the CPU,
with no training; it checks the plumbing only and its numbers mean nothing.
``--control-only`` measures the exact-oracle control alone, at the full N, and
applies §6 to it.  No learned field is involved, so it may run before approval.
It checks that the estimator's floor lies below every threshold.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import platform
import time
from fractions import Fraction
from pathlib import Path

import numpy as np
import torch

from crystalatlas.catalogue import FIXTURE_EXPECTED_ROWS, MINIMAL_CATALOGUE, CertifiedCatalogue
from crystalatlas.config import CrystalAtlasConfig, DomainConfig, ModelConfig, NumericsConfig
from crystalatlas.decoder import CrystalScaffold, OrbitAssignment
from crystalatlas.flow import FlowState, integrate_rk4, sample_product_base
from crystalatlas.flow_oracle_learned import (
    F10Toy,
    LearnedToyField,
    toy_oracle,
    train_on_toy,
    velocity_relative_error,
)
from crystalatlas.full_catalogue import build_space_group_setting
from crystalatlas.geometry import ContinuousCover
from crystalatlas.learned import CrystalAtlasModel

AMENDMENT = Path(__file__).resolve().parents[2] / "theory/amendments/F10_LEARNED_AMENDMENT.md"
SEEDS = (0, 1, 2)
STEPS, BATCH = 30_000, 256
SAMPLES, DRAW_SEED, CHUNK = 32_768, 3, 512
TIMES = (0.1, 0.3, 0.5, 0.7, 0.9, 0.95, 0.99)
THRESHOLDS = {
    "z_marginal_total_variation": 0.08,
    "relative_z_moment_error": 0.03,
    "fourier_abs_error": 0.025,
    "outside_window": 0.005,
}
DTYPES = {"float64": torch.float64, "float32": torch.float32}
F = Fraction
TOYS = {
    "E1": {
        "space_group": "Pa-3",
        "nu": 8,
        "composition": {6: 1},
        "orbits": (("8c", 6),),
        "records": ((-0.5, (F(2, 25),)), (0.3, (F(9, 50),)), (1.0, (F(37, 100),))),
        "sigma_z": 0.2,
        "sigma_eta": 0.12,
    },
    "E2": {
        "space_group": "P2_13",
        "nu": 4,
        "composition": {6: 1, 8: 1},
        "orbits": (("4a", 6), ("4a", 8)),
        "records": (
            (-0.4, (F(11, 100), F(63, 100))),
            (0.35, (F(29, 100), F(43, 50))),
            (1.1, (F(19, 50), F(7, 100))),
        ),
        "sigma_z": 0.25,
        "sigma_eta": 0.18,
    },
}


def require_approval(expected_sha256: str) -> str:
    text = AMENDMENT.read_bytes()
    digest = hashlib.sha256(text).hexdigest()
    status = next(
        (line for line in text.decode().splitlines() if line.startswith("**Status:")), ""
    )
    if not status.startswith("**Status: approved"):
        raise SystemExit(f"amendment A-F10L is not approved ({status!r}); held-out runs refused")
    if digest != expected_sha256:
        raise SystemExit("amendment hash mismatch: the approved text was changed; refused")
    return digest


def catalogue() -> CertifiedCatalogue:
    settings = {key: MINIMAL_CATALOGUE.get(key) for key in ("P1", "P-1")}
    rows = dict(FIXTURE_EXPECTED_ROWS)
    for number in (198, 205):
        setting = build_space_group_setting(number)
        settings[setting.key] = setting
        rows[setting.key] = frozenset(setting.wyckoff_positions)
    return CertifiedCatalogue(settings, rows, certification_scope="F10 held-out toys")


def subject_model(seed: int, *, device: str, dtype: torch.dtype, tiny: bool) -> CrystalAtlasModel:
    """§3: ModelConfig geometry defaults, DomainConfig defaults, normalizer-v3."""

    torch.manual_seed(seed)
    geometry = (
        dict(geometry_scalar_width=24, geometry_vector_width=8, geometry_layers=2,
             attention_heads=2, radial_features=6)
        if tiny
        else {}
    )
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
            geometry_residual_gauge="normalizer-v3",
            # A-F10L section 3 names the truncated-v1 head; the package default
            # changed to commutant-v2 on 2026-10-29, after the approval.
            geometry_lattice_head="truncated-v1",
            **geometry,
        ),
    )
    return CrystalAtlasModel(config, catalogue=catalogue()).to(device=device, dtype=dtype)


def build_toy(model: CrystalAtlasModel, name: str) -> F10Toy:
    spec = TOYS[name]
    scaffolds = tuple(
        CrystalScaffold.from_mapping(
            nu=spec["nu"],
            space_group=spec["space_group"],
            reduced_composition=dict(spec["composition"]),
            orbits=tuple(
                OrbitAssignment(label, species, (value,))
                for (label, species), value in zip(spec["orbits"], parameters, strict=True)
            ),
        )
        for _, parameters in spec["records"]
    )
    layout = model.layout(ContinuousCover.from_exact_scaffold(scaffolds[0]))
    metrics = tuple(
        np.asarray(layout.chart.decode_latent([z])) for z, _ in spec["records"]
    )
    return F10Toy(scaffolds, metrics, sigma_z=spec["sigma_z"], sigma_eta=spec["sigma_eta"])


def fourier_set(dimension: int) -> list[tuple[int, ...]]:
    """§5.2: n = 1..8 for d = 1; every n with |n|_inf <= 4, n != 0, for d = 2."""

    if dimension == 1:
        return [(n,) for n in range(1, 9)]
    if dimension == 2:
        return [n for n in itertools.product(range(-4, 5), repeat=2) if any(n)]
    raise ValueError("the held-out toys have d_eta = 1 or 2")


def joint_set(dimension: int) -> list[tuple[int, ...]]:
    """§5.4: |n|_inf <= 2, n != 0."""

    return [n for n in itertools.product(range(-2, 3), repeat=dimension) if any(n)]


def endpoint(field, oracle, *, device: str, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:  # type: ignore[no-untyped-def]
    generator = torch.Generator().manual_seed(DRAW_SEED)
    base = sample_product_base(
        oracle.lattice_dimension, oracle.period_basis, batch_shape=(SAMPLES,), generator=generator
    )
    z0, eta0 = base.z.to(device=device, dtype=dtype), base.eta.to(device=device, dtype=dtype)
    period = oracle.period_basis.to(device=device, dtype=dtype)
    zs, etas = [], []
    with torch.no_grad():
        for start in range(0, SAMPLES, CHUNK):
            final = integrate_rk4(
                field,
                FlowState(z0[start : start + CHUNK], eta0[start : start + CHUNK]),
                period,
                num_steps=NumericsConfig().ode_steps,
            ).final_state
            zs.append(final.z.double().cpu())
            etas.append(final.eta.double().cpu())
    z = torch.cat(zs)[:, 0]
    a = torch.cat(etas) @ torch.linalg.inv(oracle.period_basis)
    return z, a


def measure(z: torch.Tensor, a: torch.Tensor, oracle) -> dict:  # type: ignore[no-untyped-def,type-arg]
    dimension = a.shape[1]
    low = float(oracle.z_data.min()) - 6.0 * oracle.sigma_z
    high = float(oracle.z_data.max()) + 6.0 * oracle.sigma_z
    edges = torch.arange(low, high + 0.25, 0.25, dtype=torch.float64)
    histogram = torch.histc(z, bins=len(edges) - 1, min=float(edges[0]), max=float(edges[-1]))
    normal = torch.distributions.Normal(0.0, 1.0)
    exact_mass = torch.zeros(len(edges) - 1, dtype=torch.float64)
    for centre, weight in zip(oracle.z_data[:, 0].tolist(), oracle.weights.tolist(), strict=True):
        cdf = normal.cdf((edges - centre) / oracle.sigma_z)
        exact_mass += weight * (cdf[1:] - cdf[:-1])
    zero = (0,) * dimension
    exact_mean = oracle.moment(1.0, zero, z_index=0, z_power=1).real
    exact_second = oracle.moment(1.0, zero, z_index=0, z_power=2).real
    result: dict[str, object] = {
        "z_marginal_total_variation": 0.5 * float((histogram / len(z) - exact_mass).abs().sum()),
        "relative_z_mean_error": abs(float(z.mean()) - exact_mean) / abs(exact_mean),
        "relative_z_second_error": abs(float((z * z).mean()) - exact_second) / exact_second,
        "outside_window": float(((z < low) | (z > high)).double().mean()),
        "monte_carlo_se": 1.0 / math.sqrt(len(z)),
        "fourier": [],
        "joint": [],
    }
    for n in fourier_set(dimension):
        phase = torch.exp(2j * math.pi * (a @ torch.tensor(n, dtype=torch.float64)))
        estimate, exact = complex(phase.mean()), oracle.moment(1.0, n)
        result["fourier"].append({"n": list(n), "abs_error": abs(estimate - exact)})  # type: ignore[union-attr]
    for n in joint_set(dimension):
        phase = torch.exp(2j * math.pi * (a @ torch.tensor(n, dtype=torch.float64)))
        estimate = complex((z * phase).mean())
        exact = oracle.moment(1.0, n, z_index=0, z_power=1)
        result["joint"].append({"n": list(n), "abs_error": abs(estimate - exact)})  # type: ignore[union-attr]
    return result


def verdict(learned: dict) -> dict:  # type: ignore[type-arg]
    checks = {
        "z_marginal_total_variation": learned["z_marginal_total_variation"]
        <= THRESHOLDS["z_marginal_total_variation"],
        "relative_z_mean_error": learned["relative_z_mean_error"]
        <= THRESHOLDS["relative_z_moment_error"],
        "relative_z_second_error": learned["relative_z_second_error"]
        <= THRESHOLDS["relative_z_moment_error"],
        "fourier": max(item["abs_error"] for item in learned["fourier"])
        <= THRESHOLDS["fourier_abs_error"],
        "outside_window": learned["outside_window"] <= THRESHOLDS["outside_window"],
    }
    return {"checks": checks, "passed": all(checks.values())}


def main() -> None:
    global SAMPLES, STEPS, BATCH
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("toy", choices=tuple(TOYS))
    parser.add_argument("output", type=Path)
    parser.add_argument("--amendment-sha256", default="")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", choices=tuple(DTYPES), default="float32")
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument(
        "--seeds",
        default="",
        help="comma-separated subset of the protocol seeds 0,1,2 (default: all)",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="keep the seeds already in the output report and run only the requested ones",
    )
    parser.add_argument("--control-only", action="store_true")
    args = parser.parse_args()
    if args.control_only:
        model = subject_model(0, device="cpu", dtype=torch.float64, tiny=True)
        toy = build_toy(model, args.toy)
        oracle = toy_oracle(model, toy, layout_gauge=True)
        control = measure(
            *endpoint(oracle.velocity, oracle, device="cpu", dtype=torch.float64), oracle
        )
        result = {"toy": args.toy, "samples": SAMPLES, "group_order": len(oracle.lattice_actions),
                  "oracle_control": control, "verdict": verdict(control)}
        args.output.write_text(json.dumps(result, indent=1) + "\n")
        print(args.toy, "control", result["verdict"], "TV", control["z_marginal_total_variation"],
              "max Fourier", max(i["abs_error"] for i in control["fourier"]), flush=True)
        return
    if args.self_test:
        SAMPLES, STEPS, BATCH = 512, 0, 8
        digest = "self-test (not an F10 run)"
        device, dtype = "cpu", torch.float64
    else:
        digest = require_approval(args.amendment_sha256)
        device, dtype = args.device, DTYPES[args.dtype]
    report: dict[str, object] = {
        "schema": "crystalatlas.f10-heldout.v1",
        "amendment": "A-F10L",
        "amendment_sha256": digest,
        "toy": args.toy,
        "toy_spec": json.loads(json.dumps(TOYS[args.toy], default=str)),
        "steps": STEPS,
        "batch": BATCH,
        "samples": SAMPLES,
        "thresholds": THRESHOLDS,
        "device": device,
        "dtype": str(dtype),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "seeds": [],
    }
    seeds = SEEDS[: 1 if args.self_test else None]
    if args.seeds:
        seeds = tuple(int(value) for value in args.seeds.split(","))
        if any(seed not in SEEDS for seed in seeds) or len(set(seeds)) != len(seeds):
            raise SystemExit("--seeds must be a subset of the protocol seeds 0,1,2")
    if args.resume and args.output.exists():
        previous = json.loads(args.output.read_text())
        fixed = ("amendment_sha256", "toy", "steps", "batch", "samples", "thresholds", "dtype")
        for key in fixed:
            if previous.get(key) != report[key]:
                raise SystemExit(f"cannot resume: {key} differs from the existing report")
        report["seeds"] = [run for run in previous["seeds"] if run["seed"] not in seeds]
        report["resumed"] = {
            "kept_seeds": sorted(run["seed"] for run in report["seeds"]),  # type: ignore[index]
            "previous_python": previous.get("python"),
            "previous_torch": previous.get("torch"),
            "note": "kept seeds ran on the code state of their original run; the amendment, "
            "thresholds, budget and declared model options are identical",
        }
    for seed in seeds:
        model = subject_model(seed, device=device, dtype=dtype, tiny=args.self_test)
        toy = build_toy(model, args.toy)
        oracle = toy_oracle(model, toy, layout_gauge=True)
        field = LearnedToyField(model, toy.cover)
        run: dict[str, object] = {"seed": seed, "group_order": len(oracle.lattice_actions)}
        started = time.perf_counter()
        if STEPS:
            losses = train_on_toy(
                model, toy, steps=STEPS, batch_size=BATCH, learning_rate=1e-3,
                final_learning_rate=1e-5, seed=seed * 1000 + 7,
            )
            run["mean_loss_last_1000"] = float(np.mean(losses[-1000:]))
        run["train_seconds"] = round(time.perf_counter() - started, 1)
        model.eval()
        run["per_time_rho_v"] = {
            str(t): velocity_relative_error(
                field, oracle, times=(t,), samples_per_time=256, seed=13
            )
            for t in TIMES
        }
        learned = measure(*endpoint(field, oracle, device=device, dtype=dtype), oracle)
        control = measure(*endpoint(oracle.velocity, oracle, device="cpu", dtype=torch.float64), oracle)
        run |= {"learned": learned, "oracle_control": control, "verdict": verdict(learned)}
        report["seeds"].append(run)  # type: ignore[union-attr]
        report["seeds"].sort(key=lambda item: item["seed"])  # type: ignore[union-attr]
        args.output.write_text(json.dumps(report, indent=1) + "\n")
        print(args.toy, seed, run["verdict"], flush=True)
    done = sorted(item["seed"] for item in report["seeds"])  # type: ignore[union-attr]
    all_pass = all(item["verdict"]["passed"] for item in report["seeds"])  # type: ignore[index,union-attr]
    report["complete"] = done == list(SEEDS) or bool(args.self_test)
    # The protocol verdict needs every seed; a partial report is INCOMPLETE, not a pass.
    report["passed"] = bool(report["complete"]) and all_pass
    args.output.write_text(json.dumps(report, indent=1) + "\n")
    status = "PASSED" if report["passed"] else ("FAILED" if not all_pass else "INCOMPLETE")
    print(args.toy, status, "seeds", done, flush=True)


if __name__ == "__main__":
    main()
