"""Development toy: variance of the lattice CFM target, with and without Rao-Blackwellization.

    PYTHONPATH=src:tests:artifacts/f10_flow_oracle_2026-10-19 python \
        artifacts/f10_flow_oracle_2026-10-19/rao_blackwell_z_variance_dev.py

On the lattice block z_t = (1 - t) z0 + t z1, z0 ~ N(0, I) and z1 = m + sigma_z eps for
record m.  Given (z_t, m) the pair (z0, z1) is Gaussian, so

    E[z1 - z0 | z_t, m] = m + (t sigma^2 - (1 - t)) / s^2 (z_t - t m),  s^2 = (1-t)^2 + t^2 sigma^2.

Replacing u_z = z1 - z0 by this conditional mean changes the CFM loss by a
theta-independent constant only, so the population minimizer v* is unchanged.  This
script measures, on production path samples (normalizer-v3), the H-weighted target
noise E[(u - v*)^2 H] and the noise left after the replacement, E[(u_bar - v*)^2 H].
"""

from __future__ import annotations

import torch

import test_residual_gauge_objective as gauge_tests
from crystalatlas.flow_oracle_learned import toy_oracle
from crystalatlas.learned import LearnedCrystalGenerator
from crystalatlas.nn.bridge import TorchCoverGeometry


def main() -> None:
    model, toy = gauge_tests._models("normalizer-v3")
    oracle = toy_oracle(model, toy, layout_gauge=True)
    bridge = TorchCoverGeometry(model.layout(toy.cover)).double()
    generator = LearnedCrystalGenerator(model, allow_untrained=True)
    sigma = toy.sigma_z
    g = torch.Generator().manual_seed(31)
    for t in (0.3, 0.5, 0.7, 0.9, 0.95):
        raw, rb = [], []
        for _ in range(16):
            idx = torch.randint(len(toy.scaffolds), (256,), generator=g).tolist()
            with torch.no_grad():
                result = generator.geometry_cfm_objective_batch(
                    tuple(toy.scaffolds[i] for i in idx),
                    tuple(toy.metrics[i] for i in idx),
                    time=torch.full((256,), t, dtype=torch.float64),
                    sigma_z=sigma,
                    sigma_eta=toy.sigma_eta,
                    generator=g,
                    geometry_field=model.geometry_field,
                )
            state, target = result.path.state, result.path.target_velocity
            m = oracle.z_data[idx]
            s2 = (1 - t) ** 2 + t * t * sigma * sigma
            conditional = m + (t * sigma * sigma - (1 - t)) / s2 * (state.z - t * m)
            exact = oracle.velocity(torch.tensor(t, dtype=torch.float64), state.z, state.eta).z
            weight = bridge.lattice_pullback_metric_batch(state.z)[:, 0, 0]
            raw.append(weight * (target.z - exact)[:, 0] ** 2)
            rb.append(weight * (conditional - exact)[:, 0] ** 2)
        raw_mean, rb_mean = float(torch.cat(raw).mean()), float(torch.cat(rb).mean())
        print(
            f"t={t}: H-weighted lattice target noise {raw_mean:.4f} -> {rb_mean:.4f} "
            f"after Rao-Blackwellization (factor {raw_mean / rb_mean:.1f})",
            flush=True,
        )


if __name__ == "__main__":
    main()
