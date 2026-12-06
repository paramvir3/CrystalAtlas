"""Development toy: CFM loss = irreducible target variance + excess E|v_theta - v*|^2_H.

    PYTHONPATH=src:tests:artifacts/f10_flow_oracle_2026-10-19 python \
        artifacts/f10_flow_oracle_2026-10-19/loss_decomposition_dev.py STATE.pt SCAN.json

On production path samples at fixed times (16 x 256 per time), the learned
field's loss is compared with the loss of the exact oracle velocity on the same
samples and targets.  The difference is the excess, the only part the field can
reduce.  Its share of the loss bounds the gradient signal-to-noise.
"""
import json, sys, torch
import calibrate_learned_f10 as cal
import test_flow_oracle_learned as toy_module
from crystalatlas.flow import FlowVelocity, conditional_flow_matching_loss
from crystalatlas.flow_oracle_learned import LearnedToyField, toy_oracle
from crystalatlas.learned import LearnedCrystalGenerator

report = json.load(open(sys.argv[2]))
model = cal.production_model(0, residual_gauge=report["residual_gauge"], device="cuda", dtype=torch.float32, **report["field_options"])
model.load_state_dict(torch.load(sys.argv[1], map_location="cuda"))
model.eval()
toy = toy_module._toy(model)
oracle = toy_oracle(model, toy, layout_gauge=True)
field = LearnedToyField(model, toy.cover)
generator = LearnedCrystalGenerator(model, allow_untrained=True)
g = torch.Generator(device="cuda").manual_seed(29)
for t in (0.3, 0.5, 0.7, 0.9):
    totals = {"learned": 0.0, "exact": 0.0, "excess": 0.0, "lattice_learned": 0.0, "lattice_exact": 0.0}
    count = 0
    for _ in range(16):
        idx = torch.randint(len(toy.scaffolds), (256,), generator=g, device="cuda").tolist()
        with torch.no_grad():
            result = generator.geometry_cfm_objective_batch(
                tuple(toy.scaffolds[i] for i in idx), tuple(toy.metrics[i] for i in idx),
                time=torch.full((256,), t, device="cuda"), sigma_z=toy.sigma_z, sigma_eta=toy.sigma_eta, generator=g)
            state, target = result.path.state, result.path.target_velocity
            evaluation = field._evaluate(torch.tensor(t, device="cuda"), state.z, state.eta)
            exact = oracle.velocity(torch.tensor(t, dtype=torch.float64), state.z.double().cpu(), state.eta.double().cpu())
            exact = FlowVelocity(exact.z.to(state.z), exact.eta.to(state.z))
            kwargs = dict(current_lattice_metric=evaluation.lattice_metric, current_coordinate_metric=evaluation.coordinate_metric, atom_count=4, reduction="none", return_terms=True)
            learned_terms = conditional_flow_matching_loss(evaluation.velocity, target, **kwargs)
            exact_terms = conditional_flow_matching_loss(exact, target, **kwargs)
            excess = conditional_flow_matching_loss(evaluation.velocity, exact, **kwargs)
        totals["learned"] += float(learned_terms.total.sum()); totals["exact"] += float(exact_terms.total.sum())
        totals["excess"] += float(excess.total.sum())
        totals["lattice_learned"] += float(learned_terms.lattice.sum()); totals["lattice_exact"] += float(exact_terms.lattice.sum())
        count += 256
    print(f"t={t}: mean loss learned {totals['learned']/count:.4f}, exact-velocity loss {totals['exact']/count:.4f}, "
          f"excess E|v_theta - v*|^2_H {totals['excess']/count:.4f} ({100*totals['excess']/totals['learned']:.2f}% of loss); "
          f"lattice part learned {totals['lattice_learned']/count:.4f} vs exact {totals['lattice_exact']/count:.4f}", flush=True)
