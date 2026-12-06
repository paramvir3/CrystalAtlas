"""Record the measured F8b/F10 deterministic-gate values (review M1).

Uses the same toys and helpers as tests/test_flow_oracle.py, which asserts the
theory 4.10 bounds.  This script writes the measured values that those
assertions bound, so the remediation record can quote them.

    PYTHONPATH=src:tests python artifacts/f10_flow_oracle_2026-10-19/record_deterministic_gate.py
"""

from __future__ import annotations

import json
import platform
import sys
from pathlib import Path

import numpy
import scipy
import torch

import test_flow_oracle as gate
from crystalatlas.flow_oracle import TinyFlowOracle

OUTPUT = Path(__file__).with_name("deterministic_gate.json")


def _ode_errors(oracle: TinyFlowOracle, steps: int) -> dict[str, float]:
    z0, eta0 = gate._random_states(oracle, 6, seed=4)
    z1, eta1 = gate._reference_solution(oracle, z0, eta0, (0.0, 1.0))
    forward = gate.integrate_rk4(
        oracle.velocity, gate.FlowState(z0, eta0), oracle.period_basis, num_steps=steps
    ).final_state
    zb, etab = gate._reference_solution(oracle, z1, eta1, (1.0, 0.0))
    backward = gate.integrate_rk4(
        gate._reversed(oracle), gate.FlowState(z1, eta1), oracle.period_basis, num_steps=steps
    ).final_state
    return {
        "forward_z": float((forward.z - z1).abs().max()),
        "forward_eta": float(gate._torus_distance(oracle, forward.eta, eta1).max()),
        "backward_z": float((backward.z - zb).abs().max()),
        "backward_eta": float(gate._torus_distance(oracle, backward.eta, etab).max()),
    }


def main() -> None:
    report: dict[str, object] = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "torch": torch.__version__,
        "numpy": numpy.__version__,
        "scipy": scipy.__version__,
        "production_ode_steps": gate.PRODUCTION_STEPS,
        "thresholds": {
            "ode_state": gate.ODE_STATE_TOLERANCE,
            "relative_moment": gate.QUADRATURE_TOLERANCE,
            "density_l1": gate.QUADRATURE_TOLERANCE,
            "moment_floor": gate.MOMENT_FLOOR,
        },
        "toys": {},
    }
    grids = {"one-orbit": 16, "two-parameter": 10}
    for name, build in gate.TOYS.items():
        oracle = build()
        l1, mass, errors = gate._endpoint_gate(oracle, z_step=0.25, torus_points=grids[name])
        report["toys"][name] = {  # type: ignore[index]
            "conditioning": vars(oracle.conditioning),
            "ode_errors_at_production_steps": _ode_errors(oracle, gate.PRODUCTION_STEPS),
            "endpoint_density_l1": l1,
            "target_quadrature_mass_minus_one": mass - 1.0,
            "relative_moment_errors": {"count": len(errors), "max": max(errors)},
        }
        print(name, report["toys"][name], flush=True)  # type: ignore[index]
    original = TinyFlowOracle.__dict__["_push_current"]
    TinyFlowOracle._push_current = staticmethod(lambda current, _: current)  # type: ignore[method-assign]
    try:
        l1, _, errors = gate._endpoint_gate(gate.one_orbit_toy(), z_step=0.25, torus_points=16)
    finally:
        TinyFlowOracle._push_current = original  # type: ignore[method-assign]
    report["mutation_unpushed_action_current_one_orbit"] = {
        "endpoint_density_l1": l1,
        "max_relative_moment_error": max(errors),
    }
    print("mutation", report["mutation_unpushed_action_current_one_orbit"], flush=True)
    OUTPUT.write_text(json.dumps(report, indent=1, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
