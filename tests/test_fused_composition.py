"""Training-step speed options (2026-11-28 GPU profile): exact caches and fused composition.

* ``CompositionTokenCodec.encode`` keeps each composition's exact encoding.  The training
  collate re-encoded every record of every batch of every epoch; the cached encoding is the
  same object with the same read-only arrays, and invalid inputs fail as before.
* The objective validates its one device and dtype once per call, not once per part.
* ``composition_batching="fused-v1"`` (opt-in) evaluates a mixed batch's composition loss in
  one network call instead of one per topology part.  The composition model does not see the
  topology, so the loss is the same record-weighted mean; only rounding differs.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from test_training_objectives import _setup

torch = pytest.importorskip("torch")

from crystalatlas.composition import Composition  # noqa: E402
from crystalatlas.errors import DomainError  # noqa: E402
from crystalatlas.trainer import TrainingPhase  # noqa: E402
from crystalatlas.training_data import (  # noqa: E402
    MixedTrainingBatch,
    TrainingBucketKey,
    TrainingMeasure,
)
from crystalatlas.training_objectives import (  # noqa: E402
    COMPOSITION_BATCHINGS,
    CrystalAtlasTrainingObjective,
    ObjectiveDataMeasure,
    _fused_composition_batch,
)

pytestmark = pytest.mark.ml


def test_the_codec_keeps_exact_encodings(tmp_path: Path) -> None:
    import crystalatlas.tokenization as tokenization

    store, model, dataset, _, _ = _setup(tmp_path)
    try:
        codec = model.composition_codec
        compositions = [item.composition for item in dataset._validated]
        first = codec.encode(compositions[0])
        assert codec.encode(compositions[0]) is first
        fresh = codec._encode(compositions[0])
        for name in ("token_ids", "token_types", "legal_mask"):
            assert np.array_equal(getattr(first, name), getattr(fresh, name))
            assert not getattr(first, name).flags.writeable
        batch = codec.collate(compositions)
        assert np.array_equal(batch.legal_mask, codec.collate(compositions).legal_mask)
        with pytest.raises((DomainError, TypeError)):
            codec.encode("SiO2")  # type: ignore[arg-type]
        outside = Composition.from_counts({1: 1})  # hydrogen is outside the test domain
        with pytest.raises(Exception) as uncached:
            codec._encode(outside)
        with pytest.raises(uncached.type):
            codec.encode(outside)
        assert outside not in codec._encoded
        size = tokenization._ENCODING_CACHE_SIZE
        try:
            tokenization._ENCODING_CACHE_SIZE = 1
            codec._encoded.clear()
            codec.encode(compositions[0])
            codec.encode(compositions[-1])
            assert list(codec._encoded) == [compositions[-1]]
        finally:
            tokenization._ENCODING_CACHE_SIZE = size
    finally:
        store.close()


def _mixed(dataset, measure):  # type: ignore[no-untyped-def]
    one = dataset._collate((0,), measure=measure)
    other = TrainingBucketKey(one.bucket_key.atom_count + 1, one.bucket_key.topology)
    pair = replace(
        dataset._collate((0, 1), measure=measure),
        record_ids=("synthetic-c", "synthetic-d"),
        bucket_key=other,
    )
    return one, MixedTrainingBatch((one, pair))


@pytest.mark.parametrize(
    "measure", (TrainingMeasure.STRUCTURE, TrainingMeasure.UNIQUE_COMPOSITION)
)
def test_fused_composition_is_the_per_part_loss_to_rounding(  # noqa: PLR0915
    tmp_path: Path, measure: TrainingMeasure
) -> None:
    torch.manual_seed(3)
    store, model, dataset, objective, models = _setup(tmp_path)
    try:
        fused = CrystalAtlasTrainingObjective(
            model, ObjectiveDataMeasure.from_dataset(dataset), composition_batching="fused-v1"
        )
        one, mixed = _mixed(dataset, measure)

        def loss_and_grads(target, batch):  # type: ignore[no-untyped-def]
            model.zero_grad(set_to_none=True)
            value = target(models, batch, TrainingPhase.COMPOSITION).composition_nll
            value.backward()
            grads = [p.grad.clone() for p in model.composition_model.parameters()
                     if p.grad is not None]
            return value.detach(), grads

        reference, reference_grads = loss_and_grads(objective, mixed)
        value, grads = loss_and_grads(fused, mixed)
        assert torch.allclose(value, reference, rtol=1e-12, atol=0.0)
        assert len(grads) == len(reference_grads) > 0
        for left, right in zip(grads, reference_grads, strict=True):
            assert torch.allclose(left, right, rtol=1e-10, atol=1e-13)
        # One part: the bucket path, bit for bit.
        single = MixedTrainingBatch((one,))
        assert torch.equal(
            fused(models, single, TrainingPhase.COMPOSITION).composition_nll,
            objective(models, single, TrainingPhase.COMPOSITION).composition_nll,
        )
        # The fused batch is the codec's collate of all records, in part order.
        batch = _fused_composition_batch(mixed)
        compositions = [dataset._validated[index].composition for index in (0, 0, 1)]
        collated = model.composition_codec.collate(compositions)
        for name in ("token_ids", "token_types", "legal_mask", "sequence_mask"):
            assert np.array_equal(getattr(batch.composition, name), getattr(collated, name))
        assert batch.record_ids == one.record_ids + ("synthetic-c", "synthetic-d")
        # The cover loss is untouched by the option.
        if measure is TrainingMeasure.STRUCTURE:
            assert torch.equal(
                fused(models, mixed, TrainingPhase.COVER).cover_nll,
                objective(models, mixed, TrainingPhase.COVER).cover_nll,
            )
    finally:
        store.close()


def test_the_option_is_validated_and_recorded_only_when_opted_in(tmp_path: Path) -> None:
    store, model, dataset, objective, models = _setup(tmp_path)
    try:
        assert COMPOSITION_BATCHINGS == ("per-part-v1", "fused-v1")
        assert "composition_batching" not in objective.contract
        measure = ObjectiveDataMeasure.from_dataset(dataset)
        explicit = CrystalAtlasTrainingObjective(
            model, measure, composition_batching="per-part-v1"
        )
        assert explicit.contract_fingerprint == objective.contract_fingerprint
        fused = CrystalAtlasTrainingObjective(
            model, ObjectiveDataMeasure.from_dataset(dataset), composition_batching="fused-v1"
        )
        assert fused.contract["composition_batching"] == "fused-v1"
        assert fused.contract_fingerprint != objective.contract_fingerprint
        with pytest.raises(DomainError, match="composition_batching"):
            CrystalAtlasTrainingObjective(
                model, ObjectiveDataMeasure.from_dataset(dataset), composition_batching="x"
            )
        _, mixed = _mixed(dataset, TrainingMeasure.STRUCTURE)
        objective(models, mixed, TrainingPhase.COMPOSITION)
        assert objective._call_device_dtype is None  # the per-call value does not persist
    finally:
        store.close()
