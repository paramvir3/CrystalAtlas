"""C4: which exact CFM lattice slopes each lattice-head cap covers (CPU, seconds).

    PYTHONPATH=src .venv/bin/python \
        artifacts/peer_review_2026-11-20/phase_bc/c4_slope_coverage.py

Single mode (z_0 ~ N(0, 1), z_1 ~ N(m, sigma^2), linear path): the exact slope is
s(t) = (t sigma^2 - (1 - t)) / ((1 - t)^2 + t^2 sigma^2).  The exact-bound-v1 cap is
gamma(t) = 4/3 + 1/(1 - t + sigma) per entry (g = 8, six slots).  Mixtures: the F10
toys of review probe P7 (records of theory/amendments/F10_LEARNED_AMENDMENT.md section
7), with the same grids and mass weighting as P7, against the caps 4/3 (constant-v1,
g = 8), 8 (constant-v1, g = 48) and gamma(t).
"""

from __future__ import annotations

import json

import numpy as np
from scipy.optimize import brentq

ENTRY = 8.0 / 6.0


def single_slope(t: np.ndarray, sigma: float) -> np.ndarray:
    u = 1.0 - t
    return (t * sigma**2 - u) / (u**2 + (t * sigma) ** 2)


def gamma(t: np.ndarray, sigma: float) -> np.ndarray:
    return ENTRY + 1.0 / (np.maximum(1.0 - t, 0.0) + sigma)


def single_mode(sigma: float) -> dict[str, float]:
    t = np.linspace(0.0, 1.0, 2_000_001)
    s = single_slope(t, sigma)
    excess = np.abs(s) - gamma(t, sigma)
    worst = int(np.argmax(excess))
    coefficient = np.abs(s) * (1.0 - t + sigma)
    lowest = int(np.argmin(s))
    return {
        "min_slope": float(s[lowest]),
        "at_1_minus_t": float(1.0 - t[lowest]),
        "gamma_at_1_minus_t_equal_sigma": float(gamma(np.array(1.0 - sigma), sigma)),
        "max_excess_of_abs_slope_over_gamma": float(excess[worst]),
        "max_excess_at_1_minus_t": float(1.0 - t[worst]),
        "sup_abs_slope_times_1_minus_t_plus_sigma": float(coefficient.max()),
    }


def mixture(modes: tuple[float, ...], sigma: float) -> dict[str, object]:
    ts = np.linspace(0.0, 0.999, 2000)
    zs = np.linspace(-3.0, 3.0, 3001)
    m = np.asarray(modes)[:, None, None]
    t = ts[None, :, None]
    z = zs[None, None, :]
    var = (1 - t) ** 2 + (t * sigma) ** 2
    slope_single = (t * sigma**2 - (1 - t)) / var
    logw = -((z - t * m) ** 2) / (2 * var)
    w = np.exp(logw - logw.max(axis=0, keepdims=True))
    w /= w.sum(axis=0, keepdims=True)
    mean_i = m + slope_single * (z - t * m)
    dlog = -(z - t * m) / var
    dw = w * (dlog - (w * dlog).sum(0, keepdims=True))
    slope = (w * slope_single).sum(0) + (dw * mean_i).sum(0)
    density = np.exp(logw).sum(0)
    mass = density / density.sum(axis=1, keepdims=True)
    supported = mass > 1e-4
    report: dict[str, object] = {
        "slope_range": [float(slope[supported].min()), float(slope[supported].max())]
    }
    caps = {
        "4/3": np.full_like(ts, ENTRY),
        "8": np.full_like(ts, 8.0),
        "gamma(t)": gamma(ts, sigma),
    }
    for name, cap in caps.items():
        over = ((np.abs(slope) > cap[:, None]) * mass).sum(1)
        excess = np.where(supported, np.abs(slope) - cap[:, None], -np.inf).max(axis=1)
        majority = ts[over > 0.5]
        report[name] = {
            "t_averaged_mass_beyond_cap": float(over.mean()),
            "largest_mass_beyond_cap_at_one_t": float(over.max()),
            "at_t": float(ts[over.argmax()]),
            "largest_excess": float(excess.max()),
            "largest_excess_at_t": float(ts[excess.argmax()]),
            "t_range_with_majority_beyond_cap": (
                [float(majority.min()), float(majority.max())] if majority.size else None
            ),
        }
    return report


def main() -> None:
    report: dict[str, object] = {
        "single_mode": {str(s): single_mode(s) for s in (0.03, 0.05, 0.0563, 0.1, 0.2, 0.25)},
    }
    report["sigma_star_gamma_dominates_single_mode_slope_iff_sigma_at_least"] = brentq(
        lambda s: single_mode(s)["max_excess_of_abs_slope_over_gamma"], 0.03, 0.1, xtol=1e-6
    )
    toys = {
        "E1 (sigma_z 0.2)": ((-0.5, 0.3, 1.0), 0.2),
        "E2 (sigma_z 0.25)": ((-0.4, 0.35, 1.1), 0.25),
        "development toy (sigma_z 0.25)": ((-0.3, 0.5, 1.2), 0.25),
        "E1 records at production sigma_lattice 0.05": ((-0.5, 0.3, 1.0), 0.05),
    }
    report["mixtures"] = {name: mixture(modes, sigma) for name, (modes, sigma) in toys.items()}
    for sigma in (0.05, 0.2):
        report[f"L1 norm of 1/(1-t+sigma), sigma={sigma}"] = float(np.log((1 + sigma) / sigma))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
