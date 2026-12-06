"""Review 2026-11-20, C4 and M3 on the F10 toy E1 (development use; E1 is not held out).

    PYTHONPATH=src:tests:artifacts/f10_flow_oracle_2026-10-19 python \\
        artifacts/peer_review_2026-11-20/phase_bc/c4_e1_lattice_gain.py E1 OUT.json \\
        --arm {baseline,gain-48,exact-bound} [--time-features band-limited-v1] \\
        [--target {sampled,rao-blackwell,oracle}] [--seeds 0] [--device cuda --dtype float32] \\
        [--stop-file PATH] [--log-every 1000] [--records 1] [--sigma-z 0.05] \\
        [--sigma-eta 0.12] [--z-tv-bin-sigmas 1.25] [--skip-diagnostics] [--self-test]

Everything not named by the arm is the A-F10L protocol of ``evaluate_heldout_f10.py``
(amendment sections 3-6): the subject model (``truncated-v1`` head, ``normalizer-v3``),
the toy, the budget (30 000 steps x 256, Adam, cosine 1e-3 -> 1e-5), the seeds, the
32768 forward Monte Carlo draws through 64 RK4 steps, the thresholds and the verdict.

Arms (review C4; ``g = geometry_lattice_linear_growth_bound``, six slots):

* ``baseline``     constant-v1, g = 8:  |A_kl| <= 4/3 (the A-F10L subject);
* ``gain-48``      constant-v1, g = 48: |A_kl| <= 8;
* ``exact-bound``  exact-bound-v1, g = 8, sigma = the toy's sigma_z (0.2 for E1):
                   |A_kl(t)| <= 4/3 + 1 / (1 - t + sigma).

``--time-features band-limited-v1`` replaces the dyadic time features (review M3).
``--target`` is the regression target of ``train_on_toy`` (review M2): ``sampled`` (the
A-F10L objective), ``rao-blackwell`` (``E[U | X, m]``) or ``oracle`` (oracle distillation:
the exact marginal velocity of the toy's layout-gauge oracle on its own path samples).
``--records`` restricts the toy to the listed record indices at uniform weight
(``F10Toy.restricted``; R1_LOG 2026-11-29, the one-record toy E1-r1): the oracle, the target
law and every measurement are then the restricted toy's.  ``--sigma-z`` and ``--sigma-eta``
override the toy's kernel widths after it (``kernel_toy``; R1_LOG 2026-11-29, section D),
and ``--z-tv-bin-sigmas W`` adds the z-TV of the learned field and of the oracle control with
bins of ``W sigma_z`` (``scaled_z_tv``; W = 1.25 is the protocol's 0.25 at E1's sigma_z 0.2).
``--skip-diagnostics`` omits the float64 diagnostics below.
No option changes a parameter shape or the initialization's random draws, so every
arm starts from the same weights for a given seed.

After the protocol measurement the trained field is cast to ``--diagnostic-dtype``
and four diagnostics separate RK4 aliasing from stiffness (no thresholds here; the
registered ones are in ``c4-m3-lattice-time.md``):

* the endpoints of the first ``--diagnostic-draws`` protocol draws at every count in
  ``--rk4-steps``, their paired displacements, and the ratios
  ``r = |q64 - q65| / |q65 - q66|`` (smooth field: 1.08) and
  ``S = |q63 - q65| / |q64 - q65|`` (error monotone in N: about 2 or more);
* the phase flip ``D = |(q(+d) + q(-d)) / 2 - q(0)|`` with the field read at ``t + d``,
  ``d = 1/256``, at 64 and at 256 steps (aliasing: ``D_64 >> D_256``);
* the time spectrum of ``t -> v(q, t)`` at fixed path states (energy near 64 and 128
  cycles);
* the local Jacobian along the 64-step trajectories (largest ``|lambda| h`` against
  the RK4 real-axis limit 2.785).

``--self-test`` checks the plumbing on the CPU with a tiny field (two training steps,
512 draws); its numbers mean nothing.  Before each seed the run stops if
``--stop-file`` exists.
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "f10_flow_oracle_2026-10-19"))
import evaluate_heldout_f10 as heldout  # noqa: E402

from crystalatlas.flow import (  # noqa: E402
    FlowState,
    canonicalize_torus_validated,
    integrate_rk4,
    sample_product_base,
)
from crystalatlas.flow_oracle_learned import (  # noqa: E402
    TOY_TRAINING_TARGETS,
    LearnedToyField,
    toy_oracle,
    train_on_toy,
    velocity_relative_error,
)
from crystalatlas.learned import CrystalAtlasModel  # noqa: E402

RK4_REAL_AXIS_LIMIT = 2.785  # |lambda h| on the negative real axis, classic RK4


def arm_options(arm: str, sigma_z: float, time_features: str) -> dict[str, object]:
    """ModelConfig fields of one arm on top of the A-F10L subject."""

    options: dict[str, object] = {
        "baseline": {},
        "gain-48": {"geometry_lattice_linear_growth_bound": 48.0},
        "exact-bound": {
            "geometry_lattice_gain_schedule": "exact-bound-v1",
            "geometry_lattice_gain_sigma": sigma_z,
        },
    }[arm]
    if time_features != "dyadic-v1":
        options = {**options, "geometry_time_features": time_features}
    return options


def arm_model(  # type: ignore[no-untyped-def]
    seed: int, options, *, device: str, dtype: torch.dtype, tiny: bool
) -> CrystalAtlasModel:
    """``heldout.subject_model`` with the arm's options; same seed, same initial draws."""

    subject = heldout.subject_model(seed, device="cpu", dtype=torch.float64, tiny=tiny)
    config = subject.scientific_config
    config = replace(config, model=replace(config.model, **options))
    torch.manual_seed(seed)
    return CrystalAtlasModel(config, catalogue=heldout.catalogue()).to(
        device=device, dtype=dtype
    )


def kernel_toy(toy, sigma_z: float | None, sigma_eta: float | None):  # type: ignore[no-untyped-def]
    """``toy`` with its kernel widths overridden (the same toy when neither is given)."""

    if sigma_z is None and sigma_eta is None:
        return toy
    return replace(
        toy,
        sigma_z=toy.sigma_z if sigma_z is None else float(sigma_z),
        sigma_eta=toy.sigma_eta if sigma_eta is None else float(sigma_eta),
    )


def scaled_z_tv(z: torch.Tensor, oracle, bin_sigmas: float) -> float:  # type: ignore[no-untyped-def]
    """``heldout.measure``'s z-marginal total variation with bins of ``bin_sigmas * sigma_z``.

    The window is the protocol's (6 sigma_z beyond the extreme records) and so is every step;
    only the bin width scales with sigma_z, so that a narrower kernel is resolved as finely, in
    units of sigma_z, as the protocol resolves E1's.
    """

    if not (math.isfinite(bin_sigmas) and bin_sigmas > 0.0):
        raise ValueError("bin_sigmas must be finite and positive")
    low = float(oracle.z_data.min()) - 6.0 * oracle.sigma_z
    high = float(oracle.z_data.max()) + 6.0 * oracle.sigma_z
    width = bin_sigmas * oracle.sigma_z
    edges = torch.arange(low, high + width, width, dtype=torch.float64)
    histogram = torch.histc(z, bins=len(edges) - 1, min=float(edges[0]), max=float(edges[-1]))
    normal = torch.distributions.Normal(0.0, 1.0)
    exact_mass = torch.zeros(len(edges) - 1, dtype=torch.float64)
    centres, weights = oracle.z_data[:, 0].tolist(), oracle.weights.tolist()
    for centre, weight in zip(centres, weights, strict=True):
        cdf = normal.cdf((edges - centre) / oracle.sigma_z)
        exact_mass += weight * (cdf[1:] - cdf[:-1])
    return 0.5 * float((histogram / len(z) - exact_mass).abs().sum())


def endpoints(field, oracle, *, steps: int, draws: int, device: str, dtype: torch.dtype):  # type: ignore[no-untyped-def]
    """``heldout.endpoint`` for any step count and the first ``draws`` protocol draws."""

    generator = torch.Generator().manual_seed(heldout.DRAW_SEED)
    base = sample_product_base(
        oracle.lattice_dimension,
        oracle.period_basis,
        batch_shape=(heldout.SAMPLES,),
        generator=generator,
    )
    z0 = base.z[:draws].to(device=device, dtype=dtype)
    eta0 = base.eta[:draws].to(device=device, dtype=dtype)
    period = oracle.period_basis.to(device=device, dtype=dtype)
    zs, etas = [], []
    with torch.no_grad():
        for start in range(0, draws, heldout.CHUNK):
            final = integrate_rk4(
                field,
                FlowState(
                    z0[start : start + heldout.CHUNK], eta0[start : start + heldout.CHUNK]
                ),
                period,
                num_steps=steps,
            ).final_state
            zs.append(final.z.double().cpu())
            etas.append(final.eta.double().cpu())
    z = torch.cat(zs)
    a = torch.cat(etas) @ torch.linalg.inv(oracle.period_basis)
    return z, a


def _paired(first, second) -> torch.Tensor:  # type: ignore[no-untyped-def]
    """Per-draw distance of two endpoint sets: z difference and minimum-image torus one."""

    return _difference(first, second).norm(dim=1)


def _quantiles(values: torch.Tensor) -> dict[str, float]:
    finite = values[torch.isfinite(values)]
    if not len(finite):
        return {"finite": 0}
    q = torch.quantile(finite, torch.tensor([0.5, 0.9], dtype=finite.dtype))
    return {
        "median": float(q[0]),
        "p90": float(q[1]),
        "max": float(finite.max()),
        "finite": int(len(finite)),
    }


def step_count_diagnostic(field, oracle, *, counts, draws, device, dtype) -> dict[str, object]:  # type: ignore[no-untyped-def]
    ends = {
        n: endpoints(field, oracle, steps=n, draws=draws, device=device, dtype=dtype)
        for n in counts
    }
    report: dict[str, object] = {
        "draws": draws,
        "dtype": str(dtype),
        "per_count": {str(n): heldout.measure(*ends[n], oracle) for n in counts},
        "paired_distance_to_64": {
            str(n): _quantiles(_paired(ends[n], ends[64])) for n in counts if n != 64
        },
    }
    if {64, 65, 66} <= set(counts):
        ratio = _paired(ends[64], ends[65]) / _paired(ends[65], ends[66])
        report["ratio_64_65_over_65_66"] = _quantiles(ratio)
    if {63, 64, 65} <= set(counts):
        spike = _paired(ends[63], ends[65]) / _paired(ends[64], ends[65])
        report["ratio_63_65_over_64_65"] = _quantiles(spike)
    report["phase_flip"] = phase_flip(
        field, oracle, draws=min(draws, 512), device=device, dtype=dtype
    )
    return report


def phase_flip(
    field, oracle, *, draws: int, device, dtype, fine: int = 256
) -> dict[str, object]:  # type: ignore[no-untyped-def]
    """``D = |(q(+d) + q(-d)) / 2 - q(0)|`` per draw; ``q(d)`` reads the field at ``t + d``.

    With ``d = 1/256`` the shift flips ``cos 2 pi 128 t`` and zeroes ``cos 2 pi 64 t``
    on the 64-step stage grid, so ``D`` is of the order of the aliased amplitude.  For
    a smooth or stiff but stable field it is the ``O(d^2)`` change of the ODE itself,
    which the ``fine``-step value measures.  A large ``D`` at 64 steps with a small one
    at ``fine`` steps is aliasing, unless the stiffness probe shows an unstable RK4.
    """

    def shifted(shift: float):  # type: ignore[no-untyped-def]
        return lambda time, z, eta: field(time + shift, z, eta)

    report: dict[str, object] = {"draws": draws, "shift": 1 / 256}
    per_draw = {}
    for steps in (64, fine):
        centre, plus, minus = (
            endpoints(shifted(s), oracle, steps=steps, draws=draws, device=device, dtype=dtype)
            for s in (0.0, 1 / 256, -1 / 256)
        )
        up, down = _difference(plus, centre), _difference(minus, centre)
        per_draw[steps] = ((up + down) / 2).norm(dim=1)
        report[f"D_{steps}_steps"] = _quantiles(per_draw[steps])
    # The registered statistic (R1_LOG 2026-11-28, H-M3 (a)): the per-draw ratio's median.
    report[f"ratio_D_64_over_D_{fine}"] = _quantiles(per_draw[64] / per_draw[fine])
    return report


def _difference(first, second) -> torch.Tensor:  # type: ignore[no-untyped-def]
    delta_a = first[1] - second[1]
    return torch.cat((first[0] - second[0], delta_a - torch.round(delta_a)), dim=1)


def time_spectrum(field, oracle, *, states: int, device, dtype) -> dict[str, object]:  # type: ignore[no-untyped-def]
    """Energy fractions of ``t -> v(q, t)`` at fixed path states (512 times, Hann window)."""

    generator = torch.Generator().manual_seed(29)
    report: dict[str, object] = {}
    grid = torch.arange(512, dtype=torch.float64) / 512
    for t_state in (0.5, 0.9):
        path = oracle.sample_paths(
            torch.full((states,), t_state, dtype=torch.float64), generator=generator
        )
        z = path.state.z.to(device=device, dtype=dtype)
        eta = path.state.eta.to(device=device, dtype=dtype)
        rows = []
        with torch.no_grad():
            for t in grid.tolist():
                velocity = field(torch.full((states,), t, dtype=dtype, device=device), z, eta)
                rows.append(torch.cat((velocity.z, velocity.eta), dim=1).double().cpu())
        signal = torch.stack(rows)  # [512, states, d]
        window = torch.sin(math.pi * grid).square()[:, None, None]  # the t ramp leaks less
        centred = (signal - signal.mean(dim=0)) * window
        power = torch.fft.rfft(centred, dim=0).abs().square().sum(dim=(1, 2))
        total = float(power.sum())
        report[str(t_state)] = {
            "fraction_near_64_cycles": float(power[63:66].sum()) / total,
            "fraction_near_128_cycles": float(power[127:130].sum()) / total,
            "fraction_above_32_cycles": float(power[33:].sum()) / total,
            "fraction_at_most_8_cycles": float(power[:9].sum()) / total,
        }
    return report


def stiffness(field, oracle, *, draws: int, device, dtype) -> dict[str, object]:  # type: ignore[no-untyped-def]
    """Largest ``|lambda| h`` of the local Jacobian at the 64-step trajectory points."""

    generator = torch.Generator().manual_seed(heldout.DRAW_SEED)
    base = sample_product_base(
        oracle.lattice_dimension,
        oracle.period_basis,
        batch_shape=(heldout.SAMPLES,),
        generator=generator,
    )
    period = oracle.period_basis.to(device=device, dtype=dtype)
    with torch.no_grad():
        result = integrate_rk4(
            field,
            FlowState(
                base.z[:draws].to(device=device, dtype=dtype),
                base.eta[:draws].to(device=device, dtype=dtype),
            ),
            period,
            num_steps=64,
            return_trajectory=True,
        )
    assert result.times is not None and result.z_trajectory is not None
    assert result.eta_trajectory is not None
    h, epsilon = 1.0 / 64, 1e-6
    largest, real_negative = [], []
    with torch.no_grad():
        for index in range(64):
            t = result.times[index]
            z, eta = result.z_trajectory[index], result.eta_trajectory[index]
            state = torch.cat((z, eta), dim=1)
            columns = []
            for k in range(state.shape[1]):
                step = torch.zeros_like(state)
                step[:, k] = epsilon
                plus, minus = state + step, state - step
                d = z.shape[1]
                # The field is periodic on the torus; the bridge takes canonical points.
                vp = field(
                    t.expand(draws),
                    plus[:, :d],
                    canonicalize_torus_validated(plus[:, d:], period),
                )
                vm = field(
                    t.expand(draws),
                    minus[:, :d],
                    canonicalize_torus_validated(minus[:, d:], period),
                )
                columns.append(
                    (torch.cat((vp.z, vp.eta), 1) - torch.cat((vm.z, vm.eta), 1))
                    / (2 * epsilon)
                )
            jacobian = torch.stack(columns, dim=2).double().cpu()
            eigenvalues = torch.linalg.eigvals(jacobian)
            largest.append(float(eigenvalues.abs().max()) * h)
            real_negative.append(float((-eigenvalues.real).clamp(min=0.0).max()) * h)
    return {
        "draws": draws,
        "max_abs_lambda_h": max(largest),
        "max_negative_real_lambda_h": max(real_negative),
        "steps_beyond_rk4_real_axis_limit": sum(v > RK4_REAL_AXIS_LIMIT for v in real_negative),
        "per_step_max_abs_lambda_h": largest,
        "rk4_real_axis_limit": RK4_REAL_AXIS_LIMIT,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("toy", choices=tuple(heldout.TOYS))
    parser.add_argument("output", type=Path)
    parser.add_argument("--arm", choices=("baseline", "gain-48", "exact-bound"), required=True)
    parser.add_argument(
        "--time-features", choices=("dyadic-v1", "band-limited-v1"), default="dyadic-v1"
    )
    parser.add_argument("--target", choices=TOY_TRAINING_TARGETS, default="sampled")
    parser.add_argument(
        "--save-field",
        type=Path,
        default=None,
        help="also save each seed's trained geometry field (float32 state dict, before the "
        "float64 diagnostics) to <stem>_seed<N>.pt",
    )
    parser.add_argument("--log-every", type=int, default=None)
    parser.add_argument(
        "--records",
        default=None,
        help="comma-separated record indices: restrict the toy to them (default: all)",
    )
    parser.add_argument("--sigma-z", type=float, default=None)
    parser.add_argument("--sigma-eta", type=float, default=None)
    parser.add_argument("--z-tv-bin-sigmas", type=float, default=None)
    parser.add_argument("--skip-diagnostics", action="store_true")
    parser.add_argument("--seeds", default="0")
    parser.add_argument("--steps", type=int, default=heldout.STEPS)
    parser.add_argument("--batch", type=int, default=heldout.BATCH)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", choices=tuple(heldout.DTYPES), default="float32")
    parser.add_argument("--rk4-steps", default="64,63,65,66,96,128")
    parser.add_argument("--diagnostic-draws", type=int, default=1024)
    parser.add_argument("--diagnostic-dtype", choices=tuple(heldout.DTYPES), default="float64")
    parser.add_argument("--stop-file", type=Path, default=None)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    counts = tuple(int(value) for value in args.rk4_steps.split(","))
    if counts[0] != 64 or len(set(counts)) != len(counts):
        raise SystemExit("--rk4-steps must start with the protocol's 64 and be distinct")
    device, dtype = args.device, heldout.DTYPES[args.dtype]
    diagnostic_dtype = heldout.DTYPES[args.diagnostic_dtype]
    steps, batch, draws, states = args.steps, args.batch, args.diagnostic_draws, 64
    if args.self_test:
        heldout.SAMPLES = 512
        steps, batch, draws, states = 2, 8, 64, 8  # two steps exercise the target
        device, dtype = "cpu", torch.float64
    records = None if args.records is None else tuple(int(v) for v in args.records.split(","))
    sigma_z = (
        float(heldout.TOYS[args.toy]["sigma_z"])  # type: ignore[arg-type]
        if args.sigma_z is None
        else float(args.sigma_z)
    )
    options = arm_options(args.arm, sigma_z, args.time_features)
    report: dict[str, object] = {
        "schema": "crystalatlas.review-2026-11-20.c4-m3-e1.v1",
        "note": "development run; E1 is not held out (A-F10L ran it on 2026-10-26)",
        "self_test": bool(args.self_test),
        "toy": args.toy,
        "toy_spec": json.loads(json.dumps(heldout.TOYS[args.toy], default=str)),
        "arm": args.arm,
        "time_features": args.time_features,
        "target": args.target,
        "model_options": options,
        "steps": steps,
        "batch": batch,
        "samples": heldout.SAMPLES,
        "rk4_steps": list(counts),
        "thresholds": heldout.THRESHOLDS,
        "device": device,
        "dtype": str(dtype),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "seeds": [],
    }
    if records is not None:
        report["records"] = list(records)
    for seed in (int(value) for value in args.seeds.split(",")):
        if args.stop_file is not None and args.stop_file.exists():
            report["stopped_before_seed"] = seed
            break
        model = arm_model(seed, options, device=device, dtype=dtype, tiny=args.self_test)
        toy = heldout.build_toy(model, args.toy)
        if records is not None:
            toy = toy.restricted(records)
        toy = kernel_toy(toy, args.sigma_z, args.sigma_eta)
        if args.sigma_z is not None or args.sigma_eta is not None:
            report["kernel_override"] = {"sigma_z": toy.sigma_z, "sigma_eta": toy.sigma_eta}
        oracle = toy_oracle(model, toy, layout_gauge=True)
        field = LearnedToyField(model, toy.cover)
        run: dict[str, object] = {
            "seed": seed,
            "scientific_config_fingerprint": model.scientific_config.fingerprint,
            "model_payload": model.scientific_config.to_dict()["model"],
        }
        started = time.perf_counter()
        if steps:
            losses = train_on_toy(
                model,
                toy,
                steps=steps,
                batch_size=batch,
                learning_rate=1e-3,
                final_learning_rate=1e-5,
                seed=seed * 1000 + 7,
                target=args.target,
                oracle=oracle if args.target == "oracle" else None,
                log_every=args.log_every,
            )
            run["mean_loss_last_1000"] = float(np.mean(losses[-1000:]))
            run["mean_loss_first_1000"] = float(np.mean(losses[:1000]))
        run["train_seconds"] = round(time.perf_counter() - started, 1)
        model.eval()
        if args.save_field is not None:
            target = args.save_field.with_name(f"{args.save_field.stem}_seed{seed}.pt")
            state = {key: value.detach().cpu() for key, value in
                     model.geometry_field.state_dict().items()}
            torch.save(state, target)
            run["saved_field"] = {"file": target.name, "tensors": len(state)}
        run["per_time_rho_v"] = {
            str(t): velocity_relative_error(
                field, oracle, times=(t,), samples_per_time=256, seed=13
            )
            for t in heldout.TIMES
        }
        learned_z, learned_a = heldout.endpoint(field, oracle, device=device, dtype=dtype)
        learned = heldout.measure(learned_z, learned_a, oracle)
        control_z, control_a = heldout.endpoint(
            oracle.velocity, oracle, device="cpu", dtype=torch.float64
        )
        control = heldout.measure(control_z, control_a, oracle)
        run |= {
            "learned": learned,
            "oracle_control": control,
            "verdict": heldout.verdict(learned),
        }
        if args.z_tv_bin_sigmas is not None:
            run["z_tv_scaled"] = {
                "bin_sigmas": args.z_tv_bin_sigmas,
                "learned": scaled_z_tv(learned_z, oracle, args.z_tv_bin_sigmas),
                "control": scaled_z_tv(control_z, oracle, args.z_tv_bin_sigmas),
            }
        if args.skip_diagnostics:
            run["diagnostics"] = "skipped"
            report["seeds"].append(run)  # type: ignore[union-attr]
            args.output.write_text(json.dumps(report, indent=1, allow_nan=True) + "\n")
            print(args.toy, args.arm, args.time_features, args.target, seed, run["verdict"],
                  "z-TV", learned["z_marginal_total_variation"], flush=True)
            continue
        model.to(dtype=diagnostic_dtype)
        precise = LearnedToyField(model, toy.cover)
        run["diagnostics"] = {
            "step_counts": step_count_diagnostic(
                precise,
                oracle,
                counts=counts,
                draws=draws,
                device=device,
                dtype=diagnostic_dtype,
            ),
            "time_spectrum": time_spectrum(
                precise, oracle, states=states, device=device, dtype=diagnostic_dtype
            ),
            "stiffness": stiffness(
                precise, oracle, draws=min(draws, 512), device=device, dtype=diagnostic_dtype
            ),
        }
        report["seeds"].append(run)  # type: ignore[union-attr]
        args.output.write_text(json.dumps(report, indent=1, allow_nan=True) + "\n")
        print(
            args.toy,
            args.arm,
            args.time_features,
            args.target,
            seed,
            run["verdict"],
            "z-TV",
            learned["z_marginal_total_variation"],
            flush=True,
        )
    args.output.write_text(json.dumps(report, indent=1, allow_nan=True) + "\n")
    print(args.toy, args.arm, args.time_features, args.target, "done", flush=True)


if __name__ == "__main__":
    main()
