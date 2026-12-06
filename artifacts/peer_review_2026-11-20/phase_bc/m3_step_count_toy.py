"""M3: aliasing against stiffness in the 64/65/66-step check, on an exact toy (CPU, seconds).

    PYTHONPATH=src .venv/bin/python \
        artifacts/peer_review_2026-11-20/phase_bc/m3_step_count_toy.py

The ODE is dy/dt = -lambda(t) y + phi(t), y(0) = 0, with phi the 17 time features of
the field (dyadic-v1 or band-limited-v1), integrated by the production RK4
(``crystalatlas.flow.integrate_rk4``).  For each case it reports the registered G2
statistic r = |y64 - y65| / |y65 - y66| (smooth field: (65.5/64.5)^5 = 1.080) and the
proposed separator S = |y63 - y65| / |y64 - y65| (error monotone in N: about 2 or
more; y64 an outlier, as under aliasing at the resonant grid: well below 1).  It also
compares classic RK4 with Kutta's 3/8 rule at 64 steps: both have the stability
polynomial 1 + z + z^2/2 + z^3/6 + z^4/24, but their stage times differ.
"""

from __future__ import annotations

import json
import math

import torch

from crystalatlas.flow import FlowState, FlowVelocity, integrate_rk4
from crystalatlas.nn.field import _TimeFeatures

F64 = torch.float64


def endpoint(features: _TimeFeatures, rate, steps: int, shift: float = 0.0) -> torch.Tensor:  # type: ignore[no-untyped-def]
    """RK4 endpoint of the field evaluated at ``t + shift`` (the phase-flip test)."""

    def field(time: torch.Tensor, z: torch.Tensor, eta: torch.Tensor) -> FlowVelocity:
        time = time + shift
        phi = features.batched(time.reshape(1).expand(z.shape[0]), dtype=F64, device=z.device)
        return FlowVelocity(-rate(time) * z + phi, torch.zeros_like(eta))

    start = FlowState(
        torch.zeros(1, features.output_dim, dtype=F64), torch.zeros(1, 1, dtype=F64)
    )
    return integrate_rk4(field, start, torch.eye(1, dtype=F64), num_steps=steps).final_state.z[
        0
    ]


def kutta(features: _TimeFeatures, rate, steps: int) -> torch.Tensor:  # type: ignore[no-untyped-def]
    """Kutta's 3/8 rule: c = (0, 1/3, 2/3, 1), b = (1, 3, 3, 1) / 8."""

    def f(t: float, y: torch.Tensor) -> torch.Tensor:
        time = torch.tensor(t, dtype=F64)
        return -rate(time) * y + features(time, dtype=F64, device=y.device)

    y, h = torch.zeros(features.output_dim, dtype=F64), 1.0 / steps
    for j in range(steps):
        t = j * h
        k1 = f(t, y)
        k2 = f(t + h / 3, y + h * k1 / 3)
        k3 = f(t + 2 * h / 3, y + h * (-k1 / 3 + k2))
        k4 = f(t + h, y + h * (k1 - k2 + k3))
        y = y + h * (k1 + 3 * k2 + 3 * k3 + k4) / 8
    return y


def case(features: _TimeFeatures, rate) -> dict[str, float]:  # type: ignore[no-untyped-def]
    ends = {n: endpoint(features, rate, n) for n in (63, 64, 65, 66, 96, 128, 1024)}

    def distance(a: int, b: int) -> float:
        return float((ends[a] - ends[b]).norm())

    classic = ends[64]
    # Phase flip: shifting t by +-1/256 flips cos 2 pi 128 t and zeroes cos 2 pi 64 t on
    # S_64, so D = |(y(+d) + y(-d)) / 2 - y(0)| is O(a) under aliasing; for a smooth or
    # stiff field it is the O(d^2) change of the ODE itself (the 1024-step value).
    flip = {}
    for steps in (64, 1024):
        centre, plus, minus = (
            endpoint(features, rate, steps, s) for s in (0.0, 1 / 256, -1 / 256)
        )
        flip[steps] = float(((plus + minus) / 2 - centre).norm())
    return {
        "phase_flip_D_64_steps": flip[64],
        "phase_flip_D_1024_steps": flip[1024],
        "ratio_64_65_over_65_66": distance(64, 65) / distance(65, 66),
        "ratio_63_65_over_64_65": distance(63, 65) / distance(64, 65),
        **{f"error_{n}_vs_1024_steps": distance(n, 1024) for n in (63, 64, 65, 66, 96, 128)},
        "classic_minus_kutta_at_64": float((classic - kutta(features, rate, 64)).norm()),
    }


def main() -> None:
    def constant(value: float):  # type: ignore[no-untyped-def]
        return lambda time: torch.tensor(value, dtype=F64)

    def late(peak: float):  # type: ignore[no-untyped-def]
        return lambda time: peak / (1.0 + torch.exp(-(time - 0.9) / 0.02))

    rates = {
        "lambda = 1": constant(1.0),
        "lambda = 100 (lambda h = 1.56)": constant(100.0),
        "lambda = 170 (lambda h = 2.66)": constant(170.0),
        "lambda = 178 (lambda h = 2.78, at the real-axis limit 2.785)": constant(178.0),
        "lambda = 185 (lambda h = 2.89)": constant(185.0),
        "late lambda up to 200 for t > 0.9": late(200.0),
        "late lambda up to 250 for t > 0.9": late(250.0),
    }
    report: dict[str, object] = {"smooth_ratio": (65.5 / 64.5) ** 5}
    for scheme in ("dyadic-v1", "band-limited-v1"):
        features = _TimeFeatures(8, scheme=scheme).double()
        dyadic = (
            "lambda = 1",
            "lambda = 170 (lambda h = 2.66)",
            "late lambda up to 200 for t > 0.9",
        )
        names = dyadic if scheme == "dyadic-v1" else tuple(rates)
        report[scheme] = {name: case(features, rates[name]) for name in names}
    print(json.dumps(report, indent=1, default=lambda v: None if not math.isfinite(v) else v))


if __name__ == "__main__":
    main()
