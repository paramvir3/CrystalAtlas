"""Phase C (review 2026-11-20, M3): phase flip and spike checks on run 2, on G2's draws.

    CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONPATH=src python \\
        artifacts/peer_review_2026-11-20/phase_c/m3_run2_phase_flip.py --run RUN \\
        --store STORE --g2 phase_a_gpu.json --output OUT.json \\
        [--partition validation] [--limit N]

G2 (Phase A) integrated four attempts per validation record at 64, 65 and 66 RK4 steps from
the same covers and base draws and found rho_med = 3.10 for
``rho = |q64 - q65| / |q65 - q66|`` against 1.08 for a smooth field.  Stiffness can also raise
``rho`` (``phase_bc/c4-m3-lattice-time.md``, section 4), so this script repeats G2's solves and
adds the checks that separate the two, with no change to the sampler:

* unshifted solves at 63, 64, 65, 66 and 256 steps;
* the phase flip: solves with the geometry field read at ``t + d`` and ``t - d``,
  ``d = 1/256``, at 64 and at 256 steps.  On the 64-step stage grid the shift flips
  ``cos 2 pi 128 t`` and zeroes ``cos 2 pi 64 t``, the two dyadic time features that 64 divides;
  a smooth or stiff but stable dependence on time gives the second difference
  ``D = |(q(+d) + q(-d)) / 2 - q(0)|`` of the continuous problem at both counts.

Per attempt that decodes in every solve (latent norm, torus part by the shortest lift, as G2):
``rho``; ``S = |q63 - q65| / |q64 - q65|`` (about 2 or more when the error is monotone in the
step count, below 1 when ``q64`` is the outlier); ``D_64``, ``D_256`` and ``D_64 / D_256``; the
errors ``E_N = |q_N - q256|`` for N = 63..66 and ``E_64 / E_65``; the RMS Cartesian
displacement per expanded atom between the 64- and 256-step endpoints.

Replay gate (read first): the unshifted 64-, 65- and 66-step solves must reproduce G2's stored
``latent_64_65`` and ``latent_65_66`` (relative difference at most 1e-6) and decode stages for
every attempt; otherwise the draws are not G2's and the script stops before its summary.
``--partition train`` (smoke tests) reads no registered record and has no stored reference.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import statistics
import sys
import time
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "phase_a"))

import phase_a_gpu as g2  # noqa: E402
from csp_evaluation_v7 import case_seed  # noqa: E402
from evaluate_csp_research_v7 import configure_torch  # noqa: E402
from selector_phase_a import target_cover  # noqa: E402

from crystalatlas.dataset_storage import DatasetStore  # noqa: E402
from crystalatlas.flow import shortest_coordinate_lift  # noqa: E402
from crystalatlas.pipeline import GenerationMode, GenerationRequest  # noqa: E402

SHIFT = 1.0 / 256.0
FINE = 256  # the smallest power-of-two count that divides neither 64 nor 128
COUNTS = (63, 64, 65, 66, FINE)
SOLVES = tuple((steps, 0.0) for steps in COUNTS) + tuple(
    (steps, sign * SHIFT) for steps in (64, FINE) for sign in (1.0, -1.0)
)
REPLAY_TOLERANCE = 1.0e-6
STARTED = time.perf_counter()


def progress(message: str) -> None:
    print(f"[{time.perf_counter() - STARTED:8.1f} s] {message}", file=sys.stderr, flush=True)


@contextlib.contextmanager
def field_time_shift(model, shift: float, calls: list[int]) -> Iterator[None]:  # type: ignore[no-untyped-def]
    """The geometry field read at ``t + shift`` (diagnostic only; the sampler is unchanged).

    Both entry points take the time first.  ``calls[0]`` counts the shifted calls, so a
    sampler path that bypassed the wrapper would show up as zero.
    """

    if shift == 0.0:
        yield
        return
    field = model.geometry_field
    originals = {name: getattr(field, name) for name in ("forward", "forward_padded")}

    def wrap(original):  # type: ignore[no-untyped-def]
        def shifted(time_value, *args, **kwargs):  # type: ignore[no-untyped-def]
            calls[0] += 1
            return original(time_value + shift, *args, **kwargs)

        return shifted

    for name, original in originals.items():
        object.__setattr__(field, name, wrap(original))
    try:
        yield
    finally:
        for name in originals:
            object.__delattr__(field, name)


def _vector(state, period, a, b) -> torch.Tensor:  # type: ignore[no-untyped-def]
    """Latent displacement from endpoint ``b`` to ``a``; the torus part by the shortest lift."""

    dz = state[a][0] - state[b][0]
    deta = shortest_coordinate_lift(state[b][1], state[a][1], period)
    return torch.cat((dz.reshape(-1), deta.reshape(-1)))


def _norm(vector: torch.Tensor) -> float:
    return float(torch.sqrt(vector.double().square().sum()))


def record_rows(generator, record, device, calls) -> list[dict]:  # type: ignore[no-untyped-def,type-arg]
    composition, _ = target_cover(record)
    request = GenerationRequest(
        mode=GenerationMode.CSP,
        composition=composition,
        samples=g2.G2_ATTEMPTS,
        seed=case_seed(g2.PROTOCOL_SEED, record.record_id),
    )
    traces = {}
    for steps, shift in SOLVES:
        generator.sampling_ode_steps = steps
        with field_time_shift(generator.model, shift, calls):
            traces[(steps, shift)] = generator.sample(request)
    generator.sampling_ode_steps = None
    dtype = next(generator.model.parameters()).dtype
    rows = []
    for index in range(g2.G2_ATTEMPTS):
        outcome = {key: traces[key][index] for key in SOLVES}
        row: dict[str, object] = {
            "record_id": record.record_id,
            "attempt": index,
            "stages": {f"{s}{'' if d == 0 else ('+d' if d > 0 else '-d')}": o.failed_stage
                       for (s, d), o in outcome.items()},
        }
        if all(item.sample is not None for item in outcome.values()):
            cover = outcome[(64, 0.0)].sample.cover_sample.cover
            if any(item.sample.cover_sample.cover != cover for item in outcome.values()):
                raise SystemExit("covers differ between solves")
            bridge = generator._bridge(generator.model.layout(cover), device, dtype)
            period = bridge.period_basis.to(device=device, dtype=dtype)
            state = {}
            for key, item in outcome.items():
                geometry = item.sample.geometry
                z = torch.as_tensor(
                    np.array(geometry.lattice_latent), dtype=dtype, device=device
                )
                eta = torch.as_tensor(
                    np.array(geometry.intrinsic_coordinates), dtype=dtype, device=device
                )
                expanded = bridge(z, eta)
                state[key] = (z, eta, expanded.fractional_coordinates, expanded.lattice)
            unshifted = {steps: state[(steps, 0.0)] for steps in COUNTS}
            flips = {}
            for steps in (64, FINE):
                up = _vector(state, period, (steps, SHIFT), (steps, 0.0))
                down = _vector(state, period, (steps, -SHIFT), (steps, 0.0))
                flips[steps] = _norm((up + down) / 2)
            errors = {n: _norm(_vector(unshifted, period, n, FINE)) for n in (63, 64, 65, 66)}
            row.update({
                "latent_64_65": g2._latent(unshifted, period, 64, 65),
                "latent_65_66": g2._latent(unshifted, period, 65, 66),
                "latent_63_65": g2._latent(unshifted, period, 63, 65),
                "D_64": flips[64],
                f"D_{FINE}": flips[FINE],
                "error_to_256": {str(n): value for n, value in errors.items()},
                "cartesian_64_256": g2._cartesian(unshifted, 64, FINE),
                "cartesian_65_256": g2._cartesian(unshifted, 65, FINE),
            })
        rows.append(row)
    return rows


def replay_gate(rows: list[dict], reference: dict | None) -> dict[str, object]:  # type: ignore[type-arg]
    if reference is None:
        return {"reference": None, "passed": None}
    stored = {(row["record_id"], row["attempt"]): row for row in reference["g2"]}
    worst, failures = 0.0, []
    for row in rows:
        key = (row["record_id"], row["attempt"])
        old = stored.get(key)
        if old is None:
            failures.append({"attempt": key, "reason": "not in the stored G2 rows"})
            continue
        if any(row["stages"][str(s)] != old["stages"][str(s)] for s in g2.STEPS):
            failures.append({"attempt": key, "reason": "decode stages differ"})
            continue
        if ("latent_64_65" in row) != ("latent_64_65" in old):
            failures.append({"attempt": key, "reason": "measured in one run only"})
            continue
        for name in ("latent_64_65", "latent_65_66"):
            if name in row:
                relative = abs(row[name] - old[name]) / max(abs(old[name]), 1e-30)
                worst = max(worst, relative)
                if relative > REPLAY_TOLERANCE:
                    failures.append(
                        {"attempt": key, "reason": f"{name} differs by {relative:.3e}"}
                    )
    return {
        "reference": reference.get("checkpoint_sha256"),
        "attempts_compared": len(rows),
        "max_relative_difference": worst,
        "failures": failures[:20],
        "failure_count": len(failures),
        "passed": not failures,
    }


def _quartiles(values: list[float]) -> dict[str, float] | None:
    finite = [value for value in values if np.isfinite(value)]
    if not finite:
        return None
    q1, q2, q3 = np.quantile(finite, [0.25, 0.5, 0.75])
    return {"q1": float(q1), "median": float(q2), "q3": float(q3), "count": len(finite)}


def summarize(rows: list[dict]) -> dict[str, object]:  # type: ignore[type-arg]
    measured = [row for row in rows if "D_64" in row]

    def ratio(top: str, bottom: str) -> list[float]:
        return [row[top] / row[bottom] for row in measured if row[bottom] > 0.0]

    error_ratio = [row["error_to_256"]["64"] / row["error_to_256"]["65"] for row in measured
                   if row["error_to_256"]["65"] > 0.0]
    phase = ratio("D_64", f"D_{FINE}")
    median_phase = statistics.median(phase) if phase else None
    if median_phase is None:
        decision = "no measurement"
    elif median_phase >= 10.0:
        decision = "aliasing"
    elif median_phase <= 3.0:
        decision = "no aliasing"
    else:
        decision = "inconclusive"
    return {
        "attempts": len(rows),
        "measured": len(measured),
        "phase_flip_ratio_D64_over_D256": _quartiles(phase),
        "fraction_phase_flip_ratio_at_least_10": (
            sum(value >= 10.0 for value in phase) / len(phase) if phase else None
        ),
        "D_64": _quartiles([row["D_64"] for row in measured]),
        f"D_{FINE}": _quartiles([row[f"D_{FINE}"] for row in measured]),
        "rho_64_65_over_65_66": _quartiles(ratio("latent_64_65", "latent_65_66")),
        "spike_S_63_65_over_64_65": _quartiles(ratio("latent_63_65", "latent_64_65")),
        "error_ratio_E64_over_E65": _quartiles(error_ratio),
        "error_to_256": {
            str(n): _quartiles([row["error_to_256"][str(n)] for row in measured])
            for n in (63, 64, 65, 66)
        },
        "cartesian_64_256_angstrom": _quartiles([row["cartesian_64_256"] for row in measured]),
        "cartesian_65_256_angstrom": _quartiles([row["cartesian_65_256"] for row in measured]),
        "outcome_flips": sum(len(set(row["stages"].values())) > 1 for row in rows),
        "decision": decision,
        "decision_rule": "aliasing if the median D_64/D_256 >= 10; no aliasing if <= 3",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--label", default="after-geometry")
    parser.add_argument("--store", type=Path, required=True)
    parser.add_argument("--g2", type=Path, default=None, help="stored phase_a_gpu.json")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--partition", default="validation",
                        help="smoke tests use train, so no registered record is read")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit(f"{args.output} exists; results are never overwritten")
    reference = json.loads(args.g2.read_text()) if args.g2 is not None else None
    if args.partition == "validation" and reference is None:
        raise SystemExit("the validation run needs --g2 for its replay gate")
    device = configure_torch(args.device, 2, g2.PROTOCOL_SEED)
    contract, generator, checkpoint = g2._bind(args.run, args.label, device)
    if reference is not None and reference["checkpoint_sha256"] != checkpoint:
        raise SystemExit("the stored G2 rows belong to another checkpoint")
    store = DatasetStore.open(args.store)
    records = list(contract["partitions"][args.partition])[: args.limit]
    calls = [0]
    rows: list[dict] = []  # type: ignore[type-arg]
    for index, record_id in enumerate(records):
        rows.extend(record_rows(generator, store[record_id], device, calls))
        progress(f"{index + 1}/{len(records)} records; shifted field calls {calls[0]}")
    if not calls[0]:
        raise SystemExit("no shifted field call: the wrapper missed the sampler's field")
    gate = replay_gate(rows, reference if args.partition == "validation" else None)
    output = {
        "schema": "crystalatlas.review-2026-11-20.phase-c-m3-run2.v1",
        "checkpoint_sha256": checkpoint,
        "device": str(device),
        "torch": torch.__version__,
        "partition": args.partition,
        "shift": SHIFT,
        "solves": [[steps, shift] for steps, shift in SOLVES],
        "ode_terminal_time": generator.model.scientific_config.numerics.ode_terminal_time,
        "time_features": generator.model.scientific_config.model.geometry_time_features,
        "replay_gate": gate,
        "summary": summarize(rows) if gate["passed"] is not False else None,
        "rows": rows,
    }
    with args.output.open("x") as handle:
        json.dump(output, handle, indent=1, sort_keys=True)
    print(json.dumps({"replay_gate": gate, "summary": output["summary"]}, indent=1))
    progress(f"wrote {args.output}")
    if gate["passed"] is False:
        raise SystemExit("replay gate failed: the draws are not G2's; no summary")


if __name__ == "__main__":
    main()
