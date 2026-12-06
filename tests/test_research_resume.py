"""Exact resume of the research runner's phase loop (review 2026-12-06, H3).

``run_phases`` with ``checkpoint_every = K`` writes resume points without changing the run,
and a run stopped after any epoch and resumed with ``resume`` ends in the same weights,
optimizer moments, EMA, epoch records, selections and phase-end checkpoints as the
uninterrupted run, bit for bit.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from test_training_data import _store
from test_training_objectives import _config

torch = pytest.importorskip("torch")

from crystalatlas.catalogue import MINIMAL_CATALOGUE  # noqa: E402
from crystalatlas.errors import DomainError  # noqa: E402
from crystalatlas.learned import CrystalAtlasModel  # noqa: E402
from crystalatlas.provenance import ProvenanceRecord  # noqa: E402
from crystalatlas.trainer import (  # noqa: E402
    ScalableTrainer,
    StagedTrainingSchedule,
    TrainerConfig,
)
from crystalatlas.training_data import StoredTrainingDataset  # noqa: E402
from crystalatlas.training_objectives import (  # noqa: E402
    CrystalAtlasTrainingObjective,
    ExactBatchCrystallographicAudit,
    ObjectiveDataMeasure,
)

pytestmark = pytest.mark.ml
EPOCHS = (2, 3, 4)


@pytest.fixture()
def runner(monkeypatch: pytest.MonkeyPatch):  # type: ignore[no-untyped-def]
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import train_research_v7

    return train_research_v7


def _run(runner, root: Path, output: Path, *, epochs=EPOCHS, eval_every=(1, 1, 2),  # type: ignore[no-untyped-def]
         scripted=None, **options):
    """One invocation of the phase loop on a fresh model, as ``main`` builds it.

    ``scripted`` maps a global epoch to the validation loss the loop reads after it (both
    weight candidates), so a test can fix exactly when a phase stops improving.
    """

    torch.manual_seed(20261206)
    root.mkdir(exist_ok=True)
    store = _store(root)
    try:
        model = CrystalAtlasModel(_config(), catalogue=MINIMAL_CATALOGUE).double()
        datasets = {
            name: StoredTrainingDataset(
                store, model.composition_codec, MINIMAL_CATALOGUE,
                domain=model.scientific_config.domain,
            )
            for name in ("train", "validation")
        }
        objective = CrystalAtlasTrainingObjective(
            model, ObjectiveDataMeasure.from_dataset(datasets["train"])
        )
        validation_objective = CrystalAtlasTrainingObjective(
            model, ObjectiveDataMeasure.from_dataset(datasets["validation"])
        )
        optimizer = torch.optim.AdamW(
            [
                {"params": model.composition_model.parameters(), "lr": 1e-3},
                {"params": model.cover_selector.parameters(), "lr": 1e-3},
                {"params": model.geometry_field.parameters(), "lr": 1e-3},
            ],
            weight_decay=1e-2,
        )
        trainer = ScalableTrainer(
            model, optimizer, StagedTrainingSchedule(*epochs),
            config=TrainerConfig(max_gradient_norm=1.0, ema_decay=0.9),
        )
        scientific = model.scientific_manifest(data_contract={"test": "resume"})
        provenance = ProvenanceRecord.create(
            config=model.scientific_config, random_seed=7, task="resume-test",
            package_version="test",
        )
        args = SimpleNamespace(
            seed=7, batch_size=2, batching="bucket", validation_draws=2, select_best=True,
            validation_rao_blackwell=False, evaluation_batching="bucket",
            checkpoint_every=0, resume=False, stop_after_epoch=None,
        )
        for key, value in options.items():
            setattr(args, key, value)
        output.mkdir(exist_ok=True)
        if scripted is not None:
            original = runner.evaluate_losses

            def evaluate_losses(*arguments, **keywords):  # type: ignore[no-untyped-def]
                if "phases" not in keywords:
                    return original(*arguments, **keywords)
                (phase,) = keywords["phases"]
                metric = runner.METRICS[runner.PHASES.index(phase)]
                return {metric: scripted[trainer.cursor.epoch - 1]}

            runner.evaluate_losses = evaluate_losses
        try:
            evaluations, _ = runner.run_phases(
                model=model, trainer=trainer, datasets=datasets, objective=objective,
                validation_objective=validation_objective,
                audit=ExactBatchCrystallographicAudit(model, memoize=True), output=output,
                scientific=scientific, provenance=provenance, args=args, epochs=epochs,
                eval_every=eval_every,
            )
        except SystemExit:
            return None
        finally:
            if scripted is not None:
                runner.evaluate_losses = original
        return {
            "model": {k: v.clone() for k, v in model.state_dict().items()},
            "optimizer": optimizer.state_dict(),
            "ema": trainer.ema.state_dict(),
            "cursor": trainer.cursor,
            "evaluations": evaluations,
        }
    finally:
        store.close()


def _records(output: Path) -> dict[str, object]:
    """Every JSON record the loop wrote at the top level, by name.

    A checkpoint's file digest covers its save-time metadata, so evaluations are compared
    without it; the weights themselves are compared tensor by tensor.
    """

    records = {}
    for path in sorted(output.glob("*.json")):
        if path.name == "resume-latest.json":
            continue
        value = json.loads(path.read_text())
        if path.name.endswith("-evaluation.json"):
            value.pop("checkpoint_sha256")
        records[path.name] = value
    return records


def _assert_same(expected, actual) -> None:  # type: ignore[no-untyped-def]
    assert expected is not None and actual is not None
    assert expected["model"].keys() == actual["model"].keys()
    for name, value in expected["model"].items():
        assert torch.equal(value, actual["model"][name]), name
    for one, two in zip(expected["optimizer"]["state"].values(),
                        actual["optimizer"]["state"].values(), strict=True):
        for key in one:
            assert torch.equal(torch.as_tensor(one[key]), torch.as_tensor(two[key])), key
    assert expected["ema"]["updates"] == actual["ema"]["updates"]
    for name, value in expected["ema"]["shadow"].items():
        assert torch.equal(value, actual["ema"]["shadow"][name]), name
    assert expected["cursor"] == actual["cursor"]
    strip = lambda items: [{k: v for k, v in item.items() if k != "checkpoint_sha256"}  # noqa: E731
                           for item in items]
    assert strip(expected["evaluations"]) == strip(actual["evaluations"])


def test_resume_points_change_nothing(runner, tmp_path: Path) -> None:  # type: ignore[no-untyped-def]
    plain = _run(runner, tmp_path / "a", tmp_path / "plain")
    pointed = _run(runner, tmp_path / "b", tmp_path / "pointed", checkpoint_every=1)
    _assert_same(plain, pointed)
    assert _records(tmp_path / "plain") == _records(tmp_path / "pointed")
    pointer = json.loads((tmp_path / "pointed" / "resume-latest.json").read_text())
    # Global epochs count from 0; the last point is the geometry phase's last non-final
    # epoch, and older points are gone.
    assert pointer["epoch"] == sum(EPOCHS) - 2
    assert [p.name for p in (tmp_path / "pointed").glob("resume-[0-9]*")] == [
        pointer["directory"]
    ]


@pytest.mark.parametrize("stop", (1, 4, 7))
def test_a_stopped_run_resumes_to_the_uninterrupted_run(runner, tmp_path: Path, stop: int) -> None:  # type: ignore[no-untyped-def]  # noqa: E501
    """Stops at the last composition epoch (1) and the last cover epoch (4), where no point is
    written and the resume goes back to the previous one, and mid-geometry (7)."""

    reference = _run(runner, tmp_path / "a", tmp_path / "reference", checkpoint_every=1)
    output = tmp_path / "interrupted"
    assert _run(runner, tmp_path / "b", output, checkpoint_every=1,
                stop_after_epoch=stop) is None
    resumed = _run(runner, tmp_path / "c", output, checkpoint_every=1, resume=True)
    _assert_same(reference, resumed)
    expected = _records(tmp_path / "reference")
    actual = _records(output)
    assert expected.keys() == actual.keys()
    for name in expected:
        assert expected[name] == actual[name], name


def test_records_written_after_the_point_are_moved_aside(runner, tmp_path: Path) -> None:  # type: ignore[no-untyped-def]  # noqa: E501
    output = tmp_path / "run"
    # Points after every second epoch of a phase: stopping after global epoch 4 (cover
    # epoch 3; latest point after cover epoch 2) leaves a record past the point, which a
    # resume must move aside rather than overwrite.
    assert _run(runner, tmp_path / "a", output, checkpoint_every=2, stop_after_epoch=4) is None
    pointer = json.loads((output / "resume-latest.json").read_text())
    later = sorted(
        p.name
        for p in output.glob("epoch-*.json")
        if int(p.stem.split("-")[1]) > pointer["epoch"]
    )
    assert later  # the interruption left records after the point
    _run(runner, tmp_path / "b", output, checkpoint_every=2, resume=True)
    folders = list(output.glob("interrupted-after-*"))
    assert len(folders) == 1
    assert sorted(p.name for p in folders[0].glob("epoch-*.json")) == later


def test_resume_needs_a_point_and_refuses_a_tampered_one(runner, tmp_path: Path) -> None:  # type: ignore[no-untyped-def]  # noqa: E501
    output = tmp_path / "run"
    output.mkdir()
    with pytest.raises(DomainError, match="--resume needs"):
        _run(runner, tmp_path / "a", output, resume=True)
    assert _run(runner, tmp_path / "b", output, checkpoint_every=1, stop_after_epoch=2) is None
    pointer = json.loads((output / "resume-latest.json").read_text())
    runner_state = output / pointer["directory"] / "runner.pt"
    runner_state.write_bytes(runner_state.read_bytes() + b"x")
    with pytest.raises(DomainError, match="does not match"):
        _run(runner, tmp_path / "c", output, checkpoint_every=1, resume=True)


# Patience (review 2026-12-06, H4).  Epochs (2, 4, 4), evaluation after every epoch and
# patience 2: composition improves at both epochs; cover improves at its first epoch only
# and stops after its third (global 4) instead of running its fourth; geometry starts at
# global epoch 6, improves once and stops after global epoch 8 instead of running 9.
PATIENCE_EPOCHS = (2, 4, 4)
SCRIPT = {0: 5.0, 1: 4.0, 2: 3.0, 3: 3.5, 4: 3.5, 5: 1.0, 6: 2.0, 7: 2.0, 8: 2.0, 9: 0.5}


def _patience_run(runner, root, output, **options):  # type: ignore[no-untyped-def]
    return _run(runner, root, output, epochs=PATIENCE_EPOCHS, eval_every=(1, 1, 1),
                scripted=SCRIPT, patience=2, **options)


def test_patience_ends_a_phase_after_that_many_evaluations_without_improvement(runner, tmp_path: Path) -> None:  # type: ignore[no-untyped-def]  # noqa: E501
    output = tmp_path / "run"
    result = _patience_run(runner, tmp_path / "a", output)
    assert result is not None
    assert result["cursor"].epoch == sum(PATIENCE_EPOCHS)
    epochs = sorted(int(p.stem.split("-")[1]) for p in output.glob("epoch-*.json"))
    assert epochs == [0, 1, 2, 3, 4, 6, 7, 8]
    composition = json.loads((output / "selection-composition.json").read_text())
    assert "early_stop" not in composition
    cover = json.loads((output / "selection-cover.json").read_text())
    assert cover["early_stop"] == {"patience": 2, "after_phase_epoch": 3, "phase_epochs": 4}
    assert cover["selected"]["epoch"] == 2 and cover["selected"]["weights"] == "raw"
    geometry = json.loads((output / "selection-geometry.json").read_text())
    assert geometry["early_stop"] == {"patience": 2, "after_phase_epoch": 3, "phase_epochs": 4}
    assert [item["label"] for item in result["evaluations"]] == [
        "baseline", "after-composition", "after-cover", "after-geometry"
    ]


def test_patience_off_is_the_plain_loop(runner, tmp_path: Path) -> None:  # type: ignore[no-untyped-def]
    plain = _run(runner, tmp_path / "a", tmp_path / "plain")
    off = _run(runner, tmp_path / "b", tmp_path / "off", patience=0)
    _assert_same(plain, off)
    assert _records(tmp_path / "plain") == _records(tmp_path / "off")


@pytest.mark.parametrize("stop", (3, 7))
def test_a_patient_run_resumes_to_the_uninterrupted_run(runner, tmp_path: Path, stop: int) -> None:  # type: ignore[no-untyped-def]  # noqa: E501
    """Stops one evaluation short of each early stop: the resumed loop must carry the count
    of evaluations without improvement, or it would train past the stop."""

    reference = _patience_run(runner, tmp_path / "a", tmp_path / "reference",
                              checkpoint_every=1)
    output = tmp_path / "interrupted"
    assert _patience_run(runner, tmp_path / "b", output, checkpoint_every=1,
                         stop_after_epoch=stop) is None
    resumed = _patience_run(runner, tmp_path / "c", output, checkpoint_every=1, resume=True)
    _assert_same(reference, resumed)
    assert _records(tmp_path / "reference") == _records(output)


def test_patience_needs_model_selection(runner, tmp_path: Path) -> None:  # type: ignore[no-untyped-def]
    with pytest.raises(DomainError, match="patience"):
        _run(runner, tmp_path / "a", tmp_path / "run", patience=2, select_best=False)
