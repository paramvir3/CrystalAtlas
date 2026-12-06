"""Phase C: GPU throughput of the v7 training phases and of the CSP sampler (speed only).

    CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONPATH=src python \\
        artifacts/peer_review_2026-11-20/phase_c/profile_gpu_v7.py --run RUN --store STORE \\
        --output OUT.json [--batches 16,64,256] [--attempts 20,80,320]

Training-partition records only; no validation or test record is read, and nothing about
accuracy is computed.

* Sampling: run 2's checkpoint (mixed-v1, float32), CSP requests of ``--compositions``
  training compositions at each attempt count (one warm-up request first): attempts per
  second and the GPU's busy fraction.
* Training: for each batch size, a fresh model of run 2's configuration and a trainer with
  two epochs per phase over the first ``--records`` training records (mixed batching, as
  run 2): the first epoch of each phase warms the caches, the second is timed (seconds per
  optimizer step, records per second, busy fraction).

The busy fraction is the mean of NVML's ``utilization.gpu`` (the share of time in which a
kernel ran) sampled every 200 ms during the timed pass.  A CUDA trace of every kernel is not
used: the sampler launches millions of small kernels, and tracing them took 39 GB of host
memory on 2026-11-28 before it was stopped.  Each measured row is also printed as it is done.
"""

from __future__ import annotations

import argparse
import cProfile
import io
import json
import pstats
import subprocess
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "phase_a"))

import phase_a_gpu as g2  # noqa: E402
import train_research_v7 as runner  # noqa: E402
from evaluate_csp_research_v7 import configure_torch  # noqa: E402
from selector_phase_a import target_cover  # noqa: E402

from crystalatlas.dataset_splits import parse_split_mode  # noqa: E402
from crystalatlas.dataset_storage import DatasetStore  # noqa: E402
from crystalatlas.learned import CrystalAtlasModel  # noqa: E402
from crystalatlas.pipeline import GenerationMode, GenerationRequest  # noqa: E402
from crystalatlas.trainer import (  # noqa: E402
    PrecisionMode,
    ScalableTrainer,
    StagedTrainingSchedule,
    TrainerConfig,
)
from crystalatlas.training_data import (  # noqa: E402
    StoredTrainingDataset,
    split_partition_record_ids,
)
from crystalatlas.training_objectives import (  # noqa: E402
    CrystalAtlasTrainingObjective,
    ExactBatchCrystallographicAudit,
    ObjectiveDataMeasure,
)

STARTED = time.perf_counter()


def progress(message: str) -> None:
    print(f"[{time.perf_counter() - STARTED:8.1f} s] {message}", file=sys.stderr, flush=True)


def timed(run) -> float:  # type: ignore[no-untyped-def]
    torch.cuda.synchronize()
    started = time.perf_counter()
    run()
    torch.cuda.synchronize()
    return time.perf_counter() - started


def measured(run) -> tuple[float, float | None]:  # type: ignore[no-untyped-def]
    """Wall seconds of ``run()`` and the mean NVML utilization while it ran."""

    index = torch.cuda.current_device()
    sampler = subprocess.Popen(
        ["nvidia-smi", "-i", str(index), "--query-gpu=utilization.gpu",
         "--format=csv,noheader,nounits", "-lms", "200"],
        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
    )
    try:
        wall = timed(run)
    finally:
        sampler.terminate()
        output, _ = sampler.communicate(timeout=30)
    samples = [int(line) for line in output.split() if line.strip().isdigit()]
    return wall, (sum(samples) / len(samples) / 100.0 if samples else None)


def _percent(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.1%}"


def sampling(generator, store, record_ids, attempts, compositions) -> list[dict]:  # type: ignore[no-untyped-def,type-arg]
    targets = [target_cover(store[record_id])[0] for record_id in record_ids[:compositions]]

    def requests(count: int):  # type: ignore[no-untyped-def]
        return [
            GenerationRequest(mode=GenerationMode.CSP, composition=composition,
                              samples=count, seed=1000 + index)
            for index, composition in enumerate(targets)
        ]

    def run(count: int):  # type: ignore[no-untyped-def]
        return lambda: [generator.sample(request) for request in requests(count)]

    timed(lambda: generator.sample(requests(attempts[0])[0]))  # warm caches
    rows = []
    for count in attempts:
        wall, busy = measured(run(count))
        total = count * len(targets)
        rows.append({"attempts_per_request": count, "requests": len(targets),
                     "wall_seconds": wall, "attempts_per_second": total / wall,
                     "gpu_busy_fraction": busy})
        print(json.dumps({"sampling": rows[-1]}), flush=True)
        progress(f"sampling {count} attempts: {total / wall:.2f} attempts/s, "
                 f"GPU busy {_percent(busy)}")
    return rows


def training(contract, catalogue, store, record_ids, batches, device,  # type: ignore[no-untyped-def]
             cprofile_top: int = 0, phases=None,
             composition_batching: str = "per-part-v1",
             cover_batching: str = "per-part-v1",
             geometry_path_batching: str = "per-record-v1",
             geometry_workspace_bytes: int | None = None,
             rank_certificate: str = "device-v1") -> list[dict]:  # type: ignore[type-arg]
    arguments = contract["arguments"]
    config = runner.model_config(
        arguments["profile"], arguments["domain"], arguments.get("options", "default"),
        geometry_workspace_bytes=geometry_workspace_bytes,
    )
    rows = []
    epochs = 3 if cprofile_top else 2
    for batch in batches:
        torch.manual_seed(1)
        model = CrystalAtlasModel(config, catalogue=catalogue).to(device=device)
        model.geometry_field.set_rank_certificate(rank_certificate)
        dataset = StoredTrainingDataset(store, model.composition_codec, catalogue,
                                        domain=model.scientific_config.domain,
                                        record_ids=record_ids)
        objective = CrystalAtlasTrainingObjective(
            model, ObjectiveDataMeasure.from_dataset(dataset),
            dequantization=runner.research_dequantization(arguments.get("options", "default")),
            composition_batching=composition_batching,
            cover_batching=cover_batching,
            geometry_path_batching=geometry_path_batching,
        )
        audit = ExactBatchCrystallographicAudit(model, memoize=True)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-2)
        trainer = ScalableTrainer(
            model, optimizer,
            StagedTrainingSchedule(composition_epochs=epochs, cover_epochs=epochs,
                                   geometry_epochs=epochs),
            config=TrainerConfig(precision=PrecisionMode.FLOAT32, accumulation_steps=1,
                                 max_gradient_norm=1.0, ema_decay=None),
        )
        for index, phase in enumerate(runner.PHASES):
            if phases is not None and phase.value not in phases:
                break  # the schedule's phases run in order, so ``phases`` is a prefix
            sampler = runner._sampler(dataset, phase, 11 + index, batch, "mixed")
            reports = []

            def epoch(trainer=trainer, sampler=sampler, objective=objective,  # type: ignore[no-untyped-def]
                      audit=audit, reports=reports) -> None:
                reports.append(trainer.train_epoch(sampler, objective,
                                                   crystallographic_audit=audit))

            if trainer.current_phase is not phase:
                raise SystemExit(f"trainer is in {trainer.current_phase}, expected {phase}")
            warm = timed(epoch)
            wall, busy = measured(epoch)
            steps = reports[1].optimizer_steps
            if cprofile_top:
                # A third epoch of the phase under cProfile: where the host time goes.
                profiler = cProfile.Profile()
                profiler.enable()
                epoch()
                torch.cuda.synchronize()
                profiler.disable()
                stream = io.StringIO()
                stats = pstats.Stats(profiler, stream=stream)
                stats.sort_stats("cumulative").print_stats(cprofile_top)
                lines = [line[:170] for line in stream.getvalue().splitlines() if line.strip()]
                print(f"== cProfile batch {batch} {phase.value}", *lines[3:], sep="\n",
                      flush=True)
            rows.append({"batch_size": batch, "phase": phase.value, "records": len(record_ids),
                         "composition_batching": composition_batching,
                         "cover_batching": cover_batching,
                         "geometry_path_batching": geometry_path_batching,
                         "geometry_workspace_bytes": geometry_workspace_bytes,
                         "rank_certificate": rank_certificate,
                         "warm_epoch_seconds": warm, "epoch_seconds": wall,
                         "optimizer_steps": steps, "seconds_per_step": wall / steps,
                         "records_per_second": len(record_ids) / wall,
                         "gpu_busy_fraction": busy})
            print(json.dumps({"training": rows[-1]}), flush=True)
            progress(f"training batch {batch} {phase.value}: {wall / steps:.3f} s/step, "
                     f"{len(record_ids) / wall:.1f} records/s, GPU busy {_percent(busy)}")
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--store", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--records", type=int, default=256)
    parser.add_argument("--batches", default="16,64,256")
    parser.add_argument("--attempts", default="20,80,320")
    parser.add_argument("--compositions", type=int, default=2)
    parser.add_argument("--parts", default="sampling,training")
    parser.add_argument(
        "--phases", default=None,
        help="comma list, a prefix of composition,cover,geometry (the schedule runs in order, "
        "so geometry alone needs composition,cover,geometry); default all three",
    )
    parser.add_argument("--composition-batching", default="per-part-v1")
    parser.add_argument("--cover-batching", default="per-part-v1")
    parser.add_argument("--geometry-path-batching", default="per-record-v1")
    parser.add_argument("--geometry-workspace-bytes", type=int, default=None)
    parser.add_argument("--cprofile-top", type=int, default=0,
                        help="also cProfile a third training epoch per phase (top N lines)")
    parser.add_argument("--rank-certificate", default="device-v1",
                        choices=("device-v1", "host-lapack-v1"))
    parser.add_argument(
        "--memory-fraction", type=float, default=None,
        help="cap this process's share of GPU memory (2026-11-30), so a profile beside a "
        "registered run fails on its own allocation instead of starving that run",
    )
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit(f"{args.output} exists; results are never overwritten")
    device = configure_torch(args.device, 2, 0)
    if args.memory_fraction is not None:
        if not 0.0 < args.memory_fraction <= 1.0:
            raise SystemExit("--memory-fraction must lie in (0, 1]")
        torch.cuda.set_per_process_memory_fraction(args.memory_fraction, device)
    order = [phase.value for phase in runner.PHASES]
    if args.phases is not None and args.phases.split(",") != order[: len(args.phases.split(","))]:
        raise SystemExit(f"--phases must be a prefix of {','.join(order)}")
    parts = set(args.parts.split(","))
    if "sampling" in parts:
        contract, generator, checkpoint = g2._bind(args.run, "after-geometry", device)
        catalogue = generator.model.catalogue
    else:
        # Training only needs the run's contract (2026-11-30): a run still in training has
        # no after-geometry checkpoint, and the profiled model is a fresh one anyway.
        from crystalatlas.full_catalogue import build_full_catalogue

        contract = json.loads((args.run / "training-contract.json").read_text())
        catalogue, checkpoint = build_full_catalogue(), None
    output: dict[str, object] = {
        "schema": "crystalatlas.review-2026-11-20.phase-c-gpu-profile.v1",
        "checkpoint_sha256": checkpoint, "device": torch.cuda.get_device_name(device),
        "torch": torch.__version__, "partition": "train",
        **({"memory_fraction": args.memory_fraction} if args.memory_fraction is not None
           else {}),
    }
    with DatasetStore.open(args.store) as store:
        mode = parse_split_mode(contract["arguments"]["split"])
        record_ids = split_partition_record_ids(store, mode, "train")
        if "sampling" in parts:
            output["sampling"] = sampling(
                generator, store, record_ids,
                [int(value) for value in args.attempts.split(",")], args.compositions,
            )
        if "training" in parts:
            output["training"] = training(
                contract, catalogue, store, record_ids[: args.records],
                [int(value) for value in args.batches.split(",")], device,
                cprofile_top=args.cprofile_top,
                phases=None if args.phases is None else set(args.phases.split(",")),
                composition_batching=args.composition_batching,
                cover_batching=args.cover_batching,
                geometry_path_batching=args.geometry_path_batching,
                geometry_workspace_bytes=args.geometry_workspace_bytes,
                rank_certificate=args.rank_certificate,
            )
    with args.output.open("x") as handle:
        json.dump(output, handle, indent=1)
    progress(f"wrote {args.output}")


if __name__ == "__main__":
    main()
