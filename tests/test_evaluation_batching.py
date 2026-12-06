"""Opt-in mixed-batch evaluation for ``scripts/train_research_v7.py`` (2026-11-29).

On the full MP-20 store the evaluation passes, which never cross a topology fibre, cost more
than training. ``--evaluation-batching mixed`` evaluates on the training's packed mixed
batches instead. It must change nothing it cannot:

* every batch loss is an unweighted mean over its records (the measures used in evaluation
  have unit weights, checked by the objective), so the evaluated value is the dataset mean
  under any batching: the composition and cover NLLs, exact likelihoods, agree with the
  bucket path to rounding;
* the CFM regression draws its times and base points per record, so under another batching it
  is another draw of the same Monte Carlo estimate: deterministic for a given batching and seed,
  and finite;
* the default stays the bucket path, bit for bit, and the option is validated and recorded.
"""

from __future__ import annotations

import math
from pathlib import Path

import pytest

pytest.importorskip("torch")


@pytest.fixture()
def runner(monkeypatch: pytest.MonkeyPatch):  # type: ignore[no-untyped-def]
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import train_research_v7

    return train_research_v7


def test_mixed_evaluation_keeps_the_exact_factor_losses(runner, tmp_path: Path) -> None:  # type: ignore[no-untyped-def]
    from test_training_objectives import _setup

    from crystalatlas.trainer import TrainingPhase
    from crystalatlas.training_objectives import ExactBatchCrystallographicAudit

    store, model, dataset, objective, _ = _setup(tmp_path)
    try:
        audit = ExactBatchCrystallographicAudit(model)
        for phase, metric in ((TrainingPhase.COMPOSITION, "composition_nll"),
                              (TrainingPhase.COVER, "cover_nll")):
            kwargs = dict(seed=5, batch_size=2, phases=(phase,))
            bucket = runner.evaluate_losses(model, dataset, objective, audit, **kwargs)
            mixed = runner.evaluate_losses(model, dataset, objective, audit,
                                           batching="mixed", **kwargs)
            assert set(mixed) == set(bucket) == {metric}
            assert mixed[metric] == pytest.approx(bucket[metric], rel=1e-12, abs=0.0)
        geometry = dict(seed=5, batch_size=2, phases=(TrainingPhase.GEOMETRY,), draws=2)
        default = runner.evaluate_losses(model, dataset, objective, audit, **geometry)
        explicit = runner.evaluate_losses(model, dataset, objective, audit,
                                          batching="bucket", **geometry)
        assert explicit == default  # the default is the bucket path, bit for bit
        first = runner.evaluate_losses(model, dataset, objective, audit,
                                       batching="mixed", **geometry)
        second = runner.evaluate_losses(model, dataset, objective, audit,
                                        batching="mixed", **geometry)
        assert first == second and math.isfinite(first["cfm_regression"])
        with pytest.raises(KeyError):
            runner.evaluate_losses(model, dataset, objective, audit,
                                   batching="buckets", **geometry)
    finally:
        store.close()


def test_the_option_is_declared_with_the_bucket_default(runner) -> None:  # type: ignore[no-untyped-def]
    assert runner.EVALUATION_BATCHINGS == ("bucket", "mixed")
    assert runner.EVALUATION_BATCHINGS[0] == "bucket"
