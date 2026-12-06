"""Phase C diagnostic: paired production-CFM losses of trained E1 fields (2026-11-29).

    PYTHONPATH=src:tests:artifacts/f10_flow_oracle_2026-10-19 python \\
        artifacts/peer_review_2026-11-20/phase_c/paired_cfm_loss.py E1 \\
        --field oracle=FIELD_A.pt --field sampled=FIELD_B.pt --output OUT.json \\
        [--batches 2000] [--batch 256] [--seed 20261129] [--device cuda] [--self-test] \\
        [--records 1] [--breakdown]

Every field is evaluated by the production batched CFM objective, called exactly as
``train_on_toy`` calls it, once per field with the same generator seed: the records, times,
bases, endpoints and residual actions, hence the states ``X`` and the sampled targets ``U``, are
the same for every field (checked bit for bit).  With ``W`` the production loss metric at
``X`` (checked against the objective's own per-sample loss) and ``v*`` the toy oracle's exact
velocity,

    l(v) = ||v - U||_W^2 = ||v - v*||_W^2 + ||v* - U||_W^2 + 2 <v - v*, v* - U>_W.

Reported per field: the mean loss ``E l(v)``, the excess ``E ||v - v*||_W^2`` and the cross term
``E l(v) - E l(v*) - E ||v - v*||_W^2`` with its standard error, and for every pair the paired
mean loss difference with its standard error.  If ``v*`` is the conditional mean of ``U`` under
the objective's own law, the cross term vanishes for every fixed field; a field nearer ``v*``
then has the lower loss.  ``--self-test`` checks the plumbing on the CPU with two random tiny
fields; its numbers mean nothing.

Opt-in additions (R1_LOG 2026-11-29, Phase C sections B and C; without them the output is
unchanged): ``--records`` restricts the toy to the listed record indices
(``F10Toy.restricted``), and ``--breakdown`` adds, per block (lattice, torus; the coordinate
term is divided by the atom count as in the loss) and per time bin of width 0.1, each field's
excess, the signal ``||v*||_W^2``, the sampled target's noise ``||U - v*||_W^2`` and the
Rao-Blackwell target's residual noise ``||T - v*||_W^2``.  ``T`` comes from one more objective
call with ``cfm_target="rao-blackwell-v1"`` on the same draws (checked equal).  For every
quantity, ``share`` is the bin's sum over all draws (shares add up to the overall mean) and
``mean`` / ``se`` are the bin's conditional mean and its standard error.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import tempfile
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "f10_flow_oracle_2026-10-19"))
import evaluate_heldout_f10 as heldout  # noqa: E402

from crystalatlas.flow import (  # noqa: E402
    CFMLossTerms,
    FlowVelocity,
    conditional_flow_matching_loss,
)
from crystalatlas.flow_oracle_learned import LearnedToyField, toy_oracle  # noqa: E402
from crystalatlas.learned import LearnedCrystalGenerator  # noqa: E402

F64 = torch.float64


class _Moments:
    """Running sum and sum of squares of per-sample values, for a mean and its SE."""

    def __init__(self) -> None:
        self.count, self.total, self.squares = 0, 0.0, 0.0

    def add(self, values: torch.Tensor) -> None:
        values = values.to(dtype=F64)
        self.count += int(values.numel())
        self.total += float(values.sum())
        self.squares += float(values.square().sum())

    def summary(self) -> dict[str, float]:
        mean = self.total / self.count
        spread = max(self.squares / self.count - mean * mean, 0.0)
        variance = spread * self.count / (self.count - 1)
        return {"mean": mean, "se": math.sqrt(variance / self.count), "count": self.count}


TIME_BINS = 10
BLOCKS = ("lattice", "torus", "total")


class _Binned:
    """Per time bin and block: count, sum and sum of squares of per-draw values."""

    def __init__(self) -> None:
        self.counts = torch.zeros(TIME_BINS, dtype=F64)
        self.sums: dict[tuple[str, str], torch.Tensor] = {}
        self.squares: dict[tuple[str, str], torch.Tensor] = {}

    @staticmethod
    def bins(times: torch.Tensor) -> torch.Tensor:
        return (times.to(F64) * TIME_BINS).floor().long().clamp(0, TIME_BINS - 1)

    def add_counts(self, bins: torch.Tensor) -> None:
        self.counts += torch.bincount(bins, minlength=TIME_BINS).to(F64)

    def add(self, name: str, terms: tuple[torch.Tensor, torch.Tensor],
            bins: torch.Tensor) -> None:
        lattice, torus = terms
        for block, values in zip(BLOCKS, (lattice, torus, lattice + torus), strict=True):
            values = values.to(F64)
            key = (name, block)
            total = torch.bincount(bins, weights=values, minlength=TIME_BINS)
            square = torch.bincount(bins, weights=values * values, minlength=TIME_BINS)
            self.sums[key] = self.sums.get(key, torch.zeros(TIME_BINS, dtype=F64)) + total
            previous = self.squares.get(key, torch.zeros(TIME_BINS, dtype=F64))
            self.squares[key] = previous + square

    def summary(self) -> dict[str, object]:
        count = float(self.counts.sum())
        quantities: dict[str, dict[str, object]] = {}
        for (name, block), total in self.sums.items():
            mean = total / self.counts.clamp(min=1.0)
            spread = (self.squares[(name, block)] / self.counts.clamp(min=1.0) - mean * mean)
            variance = spread.clamp(min=0.0) * self.counts / (self.counts - 1.0).clamp(min=1.0)
            quantities.setdefault(name, {})[block] = {
                "overall": float(total.sum()) / count,
                "share": (total / count).tolist(),
                "mean": mean.tolist(),
                "se": (variance / self.counts.clamp(min=1.0)).sqrt().tolist(),
            }
        return {
            "time_bins": [[k / TIME_BINS, (k + 1) / TIME_BINS] for k in range(TIME_BINS)],
            "counts": [int(value) for value in self.counts.tolist()],
            "quantities": quantities,
        }


def _terms(prediction: FlowVelocity, target: FlowVelocity, metrics,  # type: ignore[no-untyped-def]
           atoms: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-draw lattice and coordinate terms of the loss (unit block weights)."""

    terms = conditional_flow_matching_loss(
        prediction, target, current_lattice_metric=metrics[0],
        current_coordinate_metric=metrics[1], atom_count=atoms, reduction="none",
        validate_metrics=False, return_terms=True,
    )
    assert isinstance(terms, CFMLossTerms)
    return terms.lattice, terms.coordinates


def _loss(prediction: FlowVelocity, target: FlowVelocity, metrics, atoms: int) -> torch.Tensor:  # type: ignore[no-untyped-def]
    return conditional_flow_matching_loss(
        prediction, target, current_lattice_metric=metrics[0],
        current_coordinate_metric=metrics[1], atom_count=atoms, reduction="none",
        validate_metrics=False,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("toy", choices=tuple(heldout.TOYS))
    parser.add_argument("--field", action="append", default=[], help="NAME=PATH.pt")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batches", type=int, default=2000)
    parser.add_argument("--batch", type=int, default=heldout.BATCH)
    parser.add_argument("--seed", type=int, default=20261129)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", choices=tuple(heldout.DTYPES), default="float32")
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--records", default=None,
                        help="comma-separated record indices: restrict the toy to them")
    parser.add_argument("--breakdown", action="store_true")
    args = parser.parse_args()
    restriction = (None if args.records is None
                   else tuple(int(value) for value in args.records.split(",")))
    if args.output.exists():
        raise SystemExit(f"{args.output} exists; results are never overwritten")
    device, dtype = torch.device(args.device), heldout.DTYPES[args.dtype]
    tiny = args.self_test
    specs = [item.split("=", 1) for item in args.field]
    scratch = None
    if args.self_test:
        device, dtype, args.batches, args.batch = torch.device("cpu"), F64, 3, 8
        scratch = tempfile.TemporaryDirectory()
        specs = []
        for seed, name in ((0, "first"), (1, "second")):
            model = heldout.subject_model(seed, device="cpu", dtype=F64, tiny=True)
            path = Path(scratch.name) / f"{name}.pt"
            torch.save(model.geometry_field.state_dict(), path)
            specs.append([name, str(path)])
    if len(specs) < 2 or len({name for name, _ in specs}) != len(specs):
        raise SystemExit("give two or more --field NAME=PATH with distinct names")
    models = {}
    for name, path in specs:
        model = heldout.subject_model(0, device="cpu", dtype=F64, tiny=tiny).to(
            device=device, dtype=dtype)
        state = torch.load(path, map_location=device)
        model.geometry_field.load_state_dict(state)
        model.eval()
        models[name] = model
    reference = next(iter(models.values()))
    toy = heldout.build_toy(reference, args.toy)
    if restriction is not None:
        toy = toy.restricted(restriction)
    oracle = toy_oracle(reference, toy, layout_gauge=True)
    metric_field = LearnedToyField(reference, toy.cover)
    atoms = metric_field.layout.expanded_atom_count
    names = list(models)
    losses = {name: _Moments() for name in names}
    excess = {name: _Moments() for name in names}
    cross = {name: _Moments() for name in names}
    irreducible = _Moments()
    paired = {(a, b): _Moments() for i, a in enumerate(names) for b in names[i + 1:]}
    worst_consistency = 0.0
    binned = _Binned() if args.breakdown else None
    started = time.perf_counter()
    with torch.no_grad():
        for index in range(args.batches):
            results = {}
            for name, model in models.items():
                stream = torch.Generator(device=device).manual_seed(args.seed + index)
                records = torch.randint(len(toy.scaffolds), (args.batch,), generator=stream,
                                        device=device).tolist()
                times = torch.rand(args.batch, generator=stream, dtype=dtype, device=device)
                results[name] = LearnedCrystalGenerator(
                    model, allow_untrained=True
                ).geometry_cfm_objective_batch(
                    tuple(toy.scaffolds[i] for i in records),
                    tuple(toy.metrics[i] for i in records),
                    time=times, sigma_z=toy.sigma_z, sigma_eta=toy.sigma_eta,
                    generator=stream, geometry_field=model.geometry_field,
                )
            first = results[names[0]]
            for name in names[1:]:
                other = results[name].path
                if not (torch.equal(other.state.z, first.path.state.z)
                        and torch.equal(other.state.eta, first.path.state.eta)
                        and torch.equal(other.target_velocity.z, first.path.target_velocity.z)
                        and torch.equal(other.target_velocity.eta,
                                        first.path.target_velocity.eta)):
                    raise SystemExit("the fields were not evaluated on the same draws")
            z, eta = first.path.state.z, first.path.state.eta
            evaluation = metric_field._evaluate(times, z, eta)
            metrics = (evaluation.lattice_metric.to(F64).cpu(),
                       evaluation.coordinate_metric.to(F64).cpu())
            target = FlowVelocity(first.path.target_velocity.z.to(F64).cpu(),
                                  first.path.target_velocity.eta.to(F64).cpu())
            exact = oracle.velocity_at_times(times.to(F64).cpu(), z.to(F64).cpu(),
                                             eta.to(F64).cpu())
            star = _loss(exact, target, metrics, atoms)
            irreducible.add(star)
            per_field = {}
            predictions = {}
            for name in names:
                prediction = FlowVelocity(results[name].prediction.z.to(F64).cpu(),
                                          results[name].prediction.eta.to(F64).cpu())
                predictions[name] = prediction
                value = _loss(prediction, target, metrics, atoms)
                objective = results[name].loss.per_sample.to(F64).cpu()
                worst_consistency = max(worst_consistency, float(
                    ((value - objective).abs() / objective.abs().clamp(min=1e-12)).max()))
                distance = _loss(prediction, exact, metrics, atoms)
                losses[name].add(value)
                excess[name].add(distance)
                cross[name].add(value - star - distance)
                per_field[name] = value
            for (a, b), moments in paired.items():
                moments.add(per_field[a] - per_field[b])
            if binned is not None:
                stream = torch.Generator(device=device).manual_seed(args.seed + index)
                records = torch.randint(len(toy.scaffolds), (args.batch,), generator=stream,
                                        device=device).tolist()
                again = torch.rand(args.batch, generator=stream, dtype=dtype, device=device)
                conditional = LearnedCrystalGenerator(
                    reference, allow_untrained=True
                ).geometry_cfm_objective_batch(
                    tuple(toy.scaffolds[i] for i in records),
                    tuple(toy.metrics[i] for i in records),
                    time=again, sigma_z=toy.sigma_z, sigma_eta=toy.sigma_eta,
                    generator=stream, geometry_field=reference.geometry_field,
                    cfm_target="rao-blackwell-v1",
                )
                if not (torch.equal(again, times)
                        and torch.equal(conditional.path.state.z, first.path.state.z)
                        and torch.equal(conditional.path.state.eta, first.path.state.eta)
                        and torch.equal(conditional.path.target_velocity.z,
                                        first.path.target_velocity.z)
                        and torch.equal(conditional.path.target_velocity.eta,
                                        first.path.target_velocity.eta)):
                    raise SystemExit("the Rao-Blackwell call did not make the same draws")
                assert conditional.conditional_target is not None
                rao = FlowVelocity(conditional.conditional_target.z.to(F64).cpu(),
                                   conditional.conditional_target.eta.to(F64).cpu())
                bins = _Binned.bins(times.cpu())
                binned.add_counts(bins)
                zero = FlowVelocity(torch.zeros_like(exact.z), torch.zeros_like(exact.eta))
                binned.add("signal", _terms(exact, zero, metrics, atoms), bins)
                binned.add("noise_sampled", _terms(target, exact, metrics, atoms), bins)
                binned.add("noise_rao_blackwell", _terms(rao, exact, metrics, atoms), bins)
                for name in names:
                    binned.add(f"excess_{name}",
                               _terms(predictions[name], exact, metrics, atoms), bins)
            if (index + 1) % 100 == 0:
                print(f"{index + 1}/{args.batches} batches "
                      f"{time.perf_counter() - started:.0f} s", file=sys.stderr, flush=True)
    output = {
        "schema": "crystalatlas.review-2026-11-20.phase-c-paired-cfm.v1",
        "self_test": bool(args.self_test),
        "toy": args.toy,
        "fields": {name: path for name, path in specs} if not args.self_test else names,
        "batches": args.batches,
        "batch": args.batch,
        "seed": args.seed,
        "device": str(device),
        "dtype": str(dtype),
        "consistency_max_relative": worst_consistency,
        "irreducible_loss_of_v_star": irreducible.summary(),
        "per_field": {name: {"loss": losses[name].summary(), "excess": excess[name].summary(),
                             "cross_term": cross[name].summary()} for name in names},
        "paired_loss_difference": {f"{a} - {b}": moments.summary()
                                   for (a, b), moments in paired.items()},
        "seconds": round(time.perf_counter() - started, 1),
    }
    if restriction is not None:
        output["records"] = list(restriction)
    if binned is not None:
        output["breakdown"] = binned.summary()
    with args.output.open("x") as handle:
        json.dump(output, handle, indent=1)
    print(json.dumps(output, indent=1))
    if scratch is not None:
        scratch.cleanup()


if __name__ == "__main__":
    main()
