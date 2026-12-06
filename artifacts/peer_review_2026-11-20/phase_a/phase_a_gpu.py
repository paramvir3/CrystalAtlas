"""Phase A, GPU part (review 2026-11-20): cover replay by class (G1), step aliasing (G2).

    CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONPATH=src python \
        artifacts/peer_review_2026-11-20/phase_a/phase_a_gpu.py --run RUN --store STORE \
        --csp-reduced REDUCED.json --csp-primitive PRIMITIVE.json --output OUT.json

G1, test records, both tracks of the stored mixed-v1 CSP runs.  The 20 cover draws of every
stored attempt are replayed exactly: each attempt's cover comes from its own CUDA generator,
seeded by ``SeedSequence(case seed).spawn(20)[i].generate_state(4)[2]`` as in
``LearnedCrystalGenerator._sample_in_eval_mode``; no geometry is integrated.  Checks per case:
the replayed target-table count is at least the stored ``target_table_valid`` (valid attempts
only) and equal to it when all 20 attempts were valid; the same for ``distinct_tables``.  Then
every attempt is recounted by proper-normalizer class (crystalatlas.cover_classes) and every
stored matching attempt is labelled ``table`` (the target's table), ``class`` (another member
of the target's class) or ``other`` (another class).

G2, validation records.  Four attempts per record (request seed: the CSP protocol rule with
protocol seed 20261530) are sampled with the mixed-v1 sampler at 64, 65 and 66 RK4 steps from
identical covers and base draws.  The time features 2^6 and 2^7 cycles are commensurate with
64 steps only (``review_probes.py`` P1), while the RK4 truncation error is nearly the same for
the three counts: a smooth field gives ||q64 - q65|| / ||q65 - q66|| close to
(65/64)^5 = 1.08.  Reported per attempt: the latent differences, the RMS Cartesian
displacement per expanded atom between the endpoints (``_cartesian``: the nearest-image
fractional difference times the first lattice, plus the lattice change acting on the second
endpoint's coordinates), and the relative lattice change.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPOSITORY = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPOSITORY / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from csp_evaluation_v7 import case_seed, table_key  # noqa: E402
from evaluate_csp_research_v7 import configure_torch  # noqa: E402
from selector_phase_a import target_cover  # noqa: E402

from crystalatlas.dataset_storage import DatasetStore  # noqa: E402
from crystalatlas.nn.cover_search import class_key  # noqa: E402
from crystalatlas.pipeline import GenerationMode, GenerationRequest  # noqa: E402

PROTOCOL_SEED = 20261530
STEPS = (64, 65, 66)
G2_ATTEMPTS = 4
STARTED = time.perf_counter()


def progress(message: str) -> None:
    print(f"[{time.perf_counter() - STARTED:8.1f} s] {message}", file=sys.stderr, flush=True)


def replay_covers(generator, composition, seed: int, samples: int,  # type: ignore[no-untyped-def]
                  primitive: int | None, device: torch.device):
    sampler = generator._cover_sampler
    covers = []
    for child in np.random.SeedSequence(seed).spawn(samples):
        seeds = child.generate_state(4, dtype=np.uint64)
        covers.append(sampler.sample(
            composition,
            generator=generator._torch_generator(int(seeds[2]), device),
            device=device,
            primitive_atom_count=primitive,
        ).cover)
    return covers


def g1(generator, store, cases: list[dict], track: str, device: torch.device):  # type: ignore[no-untyped-def,type-arg]
    rows = []
    for case in cases:
        record = store[case["record_id"]]
        composition, target = target_cover(record)
        samples = int(case["attempts"])
        covers = replay_covers(generator, composition, int(case["seed"]), samples,
                               case["primitive_atom_count"], device)
        sampler = generator._cover_sampler
        target_table, target_class = table_key(target), class_key(sampler, target)
        tables = [table_key(cover) for cover in covers]
        classes = [class_key(sampler, cover) for cover in covers]
        on_table = sum(key == target_table for key in tables)
        all_valid = int(case["valid"]) == samples
        check = (on_table >= case["target_table_valid"]
                 and len(set(tables)) >= case["distinct_tables"]
                 and (not all_valid or (on_table == case["target_table_valid"]
                                        and len(set(tables)) == case["distinct_tables"])))
        labels = []
        for index in case["matches"]:
            labels.append("table" if tables[index] == target_table
                          else "class" if classes[index] == target_class else "other")
        rows.append({
            "record_id": case["record_id"], "track": track, "replay_consistent": check,
            "all_valid": all_valid, "attempts_on_table": on_table,
            "attempts_in_class": sum(key == target_class for key in classes),
            "distinct_tables": len(set(tables)), "distinct_classes": len(set(classes)),
            "stored_distinct_tables": case["distinct_tables"],
            "stored_target_table_valid": case["target_table_valid"],
            "match_labels": labels,
        })
    return rows


def _latent(state, period, a: int, b: int) -> float:  # type: ignore[no-untyped-def]
    """Euclidean latent distance; the torus part by the shortest lift."""

    from crystalatlas.flow import shortest_coordinate_lift

    dz = state[a][0] - state[b][0]
    deta = shortest_coordinate_lift(state[b][1], state[a][1], period)
    return float(torch.sqrt(dz.square().sum() + deta.square().sum()))


def _cartesian(state, a: int, b: int) -> float:  # type: ignore[no-untyped-def]
    """RMS displacement per expanded atom (A) between two endpoints of one cover.

    ``r_a - r_b = wrap(f_a - f_b) L_a + f_b (L_a - L_b)`` with the nearest-image
    fractional difference; both lattices are in the chart's one canonical frame.
    """

    delta = state[a][2] - state[b][2]
    delta = delta - torch.round(delta)
    moved = delta @ state[a][3] + state[b][2] @ (state[a][3] - state[b][3])
    return float(torch.sqrt(moved.square().sum(dim=-1).mean()))


def _lattice(state, a: int, b: int) -> float:  # type: ignore[no-untyped-def]
    """Relative Frobenius change of the lattice matrix."""

    return float(torch.linalg.norm(state[a][3] - state[b][3]) / torch.linalg.norm(state[b][3]))


def g2_record(generator, record, device: torch.device) -> list[dict]:  # type: ignore[no-untyped-def,type-arg]
    composition, _ = target_cover(record)
    request = GenerationRequest(mode=GenerationMode.CSP, composition=composition,
                                samples=G2_ATTEMPTS, seed=case_seed(PROTOCOL_SEED,
                                                                    record.record_id))
    traces = {}
    for steps in STEPS:
        generator.sampling_ode_steps = steps
        traces[steps] = generator.sample(request)
    generator.sampling_ode_steps = None
    rows = []
    dtype = next(generator.model.parameters()).dtype
    for index in range(G2_ATTEMPTS):
        outcome = {steps: traces[steps][index] for steps in STEPS}
        row: dict[str, object] = {
            "record_id": record.record_id, "attempt": index,
            "stages": {str(s): outcome[s].failed_stage for s in STEPS},
        }
        if all(outcome[s].sample is not None for s in STEPS):
            cover = outcome[64].sample.cover_sample.cover
            if any(outcome[s].sample.cover_sample.cover != cover for s in STEPS):
                raise SystemExit("covers differ between step counts")
            bridge = generator._bridge(generator.model.layout(cover), device, dtype)
            period = bridge.period_basis.to(device=device, dtype=dtype)
            state = {}
            for s in STEPS:
                geometry = outcome[s].sample.geometry
                z = torch.as_tensor(np.asarray(geometry.lattice_latent), dtype=dtype,
                                    device=device)
                eta = torch.as_tensor(np.asarray(geometry.intrinsic_coordinates),
                                      dtype=dtype, device=device)
                expanded = bridge(z, eta)
                state[s] = (z, eta, expanded.fractional_coordinates, expanded.lattice)

            row.update({
                "latent_64_65": _latent(state, period, 64, 65),
                "latent_65_66": _latent(state, period, 65, 66),
                "cartesian_64_65": _cartesian(state, 64, 65),
                "cartesian_65_66": _cartesian(state, 65, 66),
                "lattice_64_65": _lattice(state, 64, 65),
                "lattice_65_66": _lattice(state, 65, 66),
            })
        rows.append(row)
    return rows


def summarize(g1_rows: list[dict], g2_rows: list[dict]) -> dict[str, object]:  # type: ignore[type-arg]
    summary: dict[str, object] = {}
    for track in ("reduced", "primitive"):
        rows = [row for row in g1_rows if row["track"] == track]
        if not rows:
            continue
        labels = [label for row in rows for label in row["match_labels"]]
        summary[f"G1_{track}"] = {
            "replay_consistent_cases": sum(row["replay_consistent"] for row in rows),
            "cases": len(rows),
            "cases_with_target_table": sum(row["attempts_on_table"] > 0 for row in rows),
            "cases_with_target_class": sum(row["attempts_in_class"] > 0 for row in rows),
            "attempts_on_table": sum(row["attempts_on_table"] for row in rows),
            "attempts_in_class": sum(row["attempts_in_class"] for row in rows),
            "mean_distinct_tables": statistics.fmean(row["distinct_tables"] for row in rows),
            "mean_distinct_classes": statistics.fmean(row["distinct_classes"] for row in rows),
            "matching_attempts": {name: labels.count(name) for name in ("table", "class",
                                                                        "other")},
        }
    measured = [row for row in g2_rows if "latent_64_65" in row]
    ratios = [row["latent_64_65"] / row["latent_65_66"] for row in measured
              if row["latent_65_66"] > 0.0]
    summary["G2"] = {
        "attempts": len(g2_rows), "measured": len(measured),
        "median_ratio_64_65_over_65_66": statistics.median(ratios) if ratios else None,
        "smooth_field_reference_ratio": (65 / 64) ** 5,
        "median_cartesian_64_65_angstrom": statistics.median(
            row["cartesian_64_65"] for row in measured) if measured else None,
        "p90_cartesian_64_65_angstrom": float(np.quantile(
            [row["cartesian_64_65"] for row in measured], 0.9)) if measured else None,
        "median_cartesian_65_66_angstrom": statistics.median(
            row["cartesian_65_66"] for row in measured) if measured else None,
        "outcome_flips": sum(len({row["stages"][str(s)] for s in STEPS}) > 1
                             for row in g2_rows),
    }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--label", default="after-geometry")
    parser.add_argument("--store", type=Path, required=True)
    parser.add_argument("--csp-reduced", type=Path, required=True)
    parser.add_argument("--csp-primitive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--limit", type=int, default=None, help="records per part")
    parser.add_argument("--parts", default="g1,g2")
    parser.add_argument("--g2-partition", default="validation",
                        help="smoke tests use train, so no registered record is read")
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit(f"{args.output} exists; results are never overwritten")
    device = configure_torch(args.device, 2, PROTOCOL_SEED)
    contract, generator, checkpoint = _bind(args.run, args.label, device)
    store = DatasetStore.open(args.store)
    parts = set(args.parts.split(","))
    g1_rows: list[dict] = []  # type: ignore[type-arg]
    if "g1" in parts:
        for track, path in (("reduced", args.csp_reduced), ("primitive", args.csp_primitive)):
            cases = json.loads(path.read_text())["cases"][: args.limit]
            g1_rows.extend(g1(generator, store, cases, track, device))
            progress(f"G1 {track}: {len(cases)} cases replayed")
    g2_rows: list[dict] = []  # type: ignore[type-arg]
    if "g2" in parts:
        records = list(contract["partitions"][args.g2_partition])[: args.limit]
        for index, record_id in enumerate(records):
            g2_rows.extend(g2_record(generator, store[record_id], device))
            progress(f"G2 {index + 1}/{len(records)}")
    output = {"schema": "crystalatlas.review-2026-11-20.phase-a-gpu.v1",
              "checkpoint_sha256": checkpoint, "device": str(device),
              "torch": torch.__version__, "steps": list(STEPS),
              "summary": summarize(g1_rows, g2_rows), "g1": g1_rows, "g2": g2_rows}
    with args.output.open("x") as handle:
        json.dump(output, handle, indent=1, sort_keys=True)
    print(json.dumps(output["summary"], indent=1))
    progress(f"wrote {args.output}")


def _bind(run: Path, label: str, device: torch.device):  # type: ignore[no-untyped-def]
    """The run's contract and generator, checkpoint loaded onto ``device`` (mixed-v1)."""

    import train_research_v7 as runner

    from crystalatlas.full_catalogue import build_full_catalogue
    from crystalatlas.learned import CrystalAtlasModel, LearnedCrystalGenerator

    contract = json.loads((run / "training-contract.json").read_text())
    arguments = contract["arguments"]
    expected = json.loads((run / f"{label}-evaluation.json").read_text())["checkpoint_sha256"]
    config = runner.run_config(arguments)
    progress("building the catalogue")
    model = CrystalAtlasModel(config, catalogue=build_full_catalogue()).to(device=device)
    manifest = model.scientific_manifest(
        data_contract=contract["scientific_manifest"]["data_contract"])
    if manifest.to_dict() != contract["scientific_manifest"]:
        raise SystemExit("the rebuilt model's manifest differs from the run's contract")
    generator = LearnedCrystalGenerator.from_checkpoint(
        model, run / f"{label}.pt", scientific_manifest=manifest, expected_sha256=expected,
        map_location=device, geometry_sampler="mixed-v1",
    )
    model.eval()
    progress(f"checkpoint {label} bound ({expected[:12]}) on {device}")
    return contract, generator, expected


if __name__ == "__main__":
    main()
