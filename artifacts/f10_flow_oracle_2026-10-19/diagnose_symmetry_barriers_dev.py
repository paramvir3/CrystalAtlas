"""Development toy: stagnation of the learned field at symmetry-raising points (review M1).

    PYTHONPATH=src:tests:artifacts/f10_flow_oracle_2026-10-19 python \
        artifacts/f10_flow_oracle_2026-10-19/diagnose_symmetry_barriers_dev.py STATE.pt OUTPUT.json

Records, in float64 on the CPU:
1. the torus velocity of the untrained and trained production field against the
   normalizer-v2 oracle at the FCC (centrosymmetric) points x = 0, 1/4, 1/2, 3/4,
   at the proper-gauge fixed points x = 1/8, 3/8, and at generic points;
2. the field's equivariance defect under each certified residual action
   ``eta -> eta A + m``;
3. that inversion at the origin normalizes this P2_13 setting and maps the orbit
   at x to the orbit at -x (so x -> -x is an improper normalizer element);
4. the exact endpoint masses of the eight sectors between those points.  A flow
   whose velocity vanishes there conserves the base masses (1/8 each), which gives
   a lower bound on the endpoint torus total variation.
"""

from __future__ import annotations

import json
import sys
from fractions import Fraction
from math import erf, sqrt
from pathlib import Path

import calibrate_learned_f10 as cal
import test_flow_oracle_learned as toy_module
import torch

from crystalatlas.algebra import AffineOperation
from crystalatlas.flow_oracle_learned import LearnedToyField, toy_oracle
from crystalatlas.normalizer import normalizes
from crystalatlas.residual_gauge import cover_residual_gauge

POINTS = {
    "fcc": (0.0, 0.25, 0.5, 0.75),
    "proper_gauge_fixed": (0.125, 0.375),
    "generic": (0.0625, 0.2, 0.33),
}


def velocities(model, toy) -> dict:  # type: ignore[no-untyped-def,type-arg]
    oracle = toy_oracle(model, toy, layout_gauge=True)
    field = LearnedToyField(model, toy.cover)
    period = oracle.period_basis
    z = torch.tensor([[-0.5], [0.4], [1.2]], dtype=torch.float64)
    result: dict[str, list[dict[str, float]]] = {}
    for kind, values in POINTS.items():
        rows = []
        for a in values:
            eta = torch.full((3, 1), a, dtype=torch.float64) @ period
            for t in (0.3, 0.6, 0.9):
                time = torch.tensor(t, dtype=torch.float64)
                with torch.no_grad():
                    learned = field(time, z, eta).eta
                exact = oracle.velocity(time, z, eta).eta
                rows.append(
                    {
                        "a": a,
                        "t": t,
                        "max_abs_learned": float(learned.abs().max()),
                        "max_abs_exact": float(exact.abs().max()),
                    }
                )
        result[kind] = rows
    return result


def equivariance(model, toy) -> list[dict]:  # type: ignore[no-untyped-def,type-arg]
    oracle = toy_oracle(model, toy, layout_gauge=True)
    field = LearnedToyField(model, toy.cover)
    rows = []
    for matrix, shift in cover_residual_gauge(model.layout(toy.cover)).all_eta_actions():
        action = torch.as_tensor(matrix, dtype=torch.float64)
        translation = torch.as_tensor(shift, dtype=torch.float64)
        generator = torch.Generator().manual_seed(1)
        z = torch.randn(64, 1, generator=generator, dtype=torch.float64)
        eta = torch.rand(64, 1, generator=generator, dtype=torch.float64)
        for t in (0.4, 0.8):
            time = torch.tensor(t, dtype=torch.float64)
            with torch.no_grad():
                here = field(time, z, eta)
                moved = field(time, z, eta @ action + translation)
            exact = oracle.velocity(time, z, eta)
            exact_moved = oracle.velocity(time, z, eta @ action + translation)
            rows.append(
                {
                    "A": action.flatten().tolist(),
                    "m": translation.flatten().tolist(),
                    "t": t,
                    "learned_eta_defect": float((moved.eta - here.eta @ action).abs().max()),
                    "learned_z_defect": float((moved.z - here.z).abs().max()),
                    "eta_velocity_scale": float(here.eta.abs().max()),
                    "oracle_eta_defect": float(
                        (exact_moved.eta - exact.eta @ action).abs().max()
                    ),
                }
            )
    return rows


def sector_masses(toy) -> dict:  # type: ignore[no-untyped-def,type-arg]
    sigma = toy.sigma_eta
    records = [float(item.orbits[0].parameter[0]) for item in toy.scaffolds]

    def images(x: float) -> tuple[float, ...]:
        return (x % 1, (x + 0.5) % 1, (0.25 - x) % 1, (0.75 - x) % 1)

    def cdf(u: float) -> float:
        return 0.5 * (1.0 + erf(u / sqrt(2.0)))

    def mass(lo: float, hi: float, centre: float) -> float:
        return sum(
            cdf((hi - centre + k) / sigma) - cdf((lo - centre + k) / sigma)
            for k in range(-4, 5)
        )

    edges = [k / 8 for k in range(9)]
    sectors = [0.0] * 8
    for x in records:
        for centre in images(x):
            for s in range(8):
                sectors[s] += mass(edges[s], edges[s + 1], centre) / (4 * len(records))
    return {
        "sector_edges": edges,
        "exact_sector_masses": sectors,
        "base_sector_mass": 0.125,
        "torus_total_variation_lower_bound": 0.5 * sum(abs(v - 0.125) for v in sectors),
    }


def main() -> None:
    state, output = Path(sys.argv[1]), Path(sys.argv[2])
    report: dict[str, object] = {"schema": "crystalatlas.f10-symmetry-barriers-dev.v1"}
    for label in ("untrained", "trained"):
        model = cal.production_model(0, device="cpu", dtype=torch.float64, **cal.FIELD)
        if label == "trained":
            model.load_state_dict(torch.load(state, map_location="cpu"))
        model.eval()
        toy = toy_module._toy(model)
        report[f"{label}_velocities"] = velocities(model, toy)
        if label == "trained":
            report["trained_equivariance"] = equivariance(model, toy)
            setting = model.layout(toy.cover).setting
            orbit = toy.scaffolds[0].orbits[0]
            row = setting.wyckoff(orbit.wyckoff_label)
            inverted = {tuple((-c) % 1 for c in p) for p in row.expand_exact(orbit.parameter)}
            mirrored = {
                tuple(c % 1 for c in p)
                for p in row.expand_exact(tuple(-v for v in orbit.parameter))
            }
            report["inversion"] = {
                "normalizes_setting": normalizes(
                    setting,
                    AffineOperation(((-1, 0, 0), (0, -1, 0), (0, 0, -1)), (Fraction(0),) * 3),
                ),
                "maps_orbit_x_to_orbit_minus_x": inverted == mirrored,
            }
            report["sectors"] = sector_masses(toy)
    output.write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps({k: report[k] for k in ("inversion", "sectors")}, indent=1))


if __name__ == "__main__":
    main()
