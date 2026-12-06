"""Mutation: a Cartesian nearest-image lift replaces the coordinate lift (eq. 1.32).

In one dimension the lifts coincide, so only the skew two-parameter toy can kill it.

    PYTHONPATH=src python artifacts/f10_flow_oracle_2026-10-19/verify_f10_lift_mutation.py
"""
import itertools, sys
sys.path.insert(0, "tests")
import torch
import crystalatlas.flow as flow
import test_flow_oracle as T

original = flow.shortest_coordinate_lift

def nearest_image(eta_start, eta_end, basis):
    base = original(eta_start, eta_end, basis)
    shifts = torch.tensor(list(itertools.product((-1, 0, 1), repeat=basis.shape[0])), dtype=basis.dtype) @ basis
    candidates = base[..., None, :] + shifts
    best = candidates.norm(dim=-1).argmin(dim=-1)
    return torch.gather(candidates, -2, best[..., None, None].expand(*best.shape, 1, basis.shape[0])).squeeze(-2)

for toy in T.TOYS:
    flow.shortest_coordinate_lift = nearest_image
    try:
        T.test_production_paths_sample_the_oracle_law_and_its_conditional_mean(toy); verdict = "SURVIVED"
    except AssertionError as error:
        verdict = f"killed ({str(error).splitlines()[0][:60]})"
    finally:
        flow.shortest_coordinate_lift = original
    print(f"cartesian-nearest-lift  mc-law+mean  {toy:14s} {verdict}", flush=True)
