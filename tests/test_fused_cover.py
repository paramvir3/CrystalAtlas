"""Opt-in ``cover_batching="fused-v1"``: one selector call per mixed batch, exact padding.

Parts of a mixed batch differ in space group, so their species, rows and candidate actions
differ in number.  The fused batch pads all three at their ends: species with atomic number
0 and count 0 (masked by both encoders), actions as illegal, rows after the last real row
(the row transformer is causal, so no real row sees them).  A padded row keeps action 0 as
its only legal action and target, so its negative log-likelihood is exactly zero.

* On synthetic parts with different numbers of species, rows and actions, the fused
  per-record negative log-likelihoods and gradients equal the per-part ones to rounding,
  for both factorizations, and every padded row contributes exactly zero.
* On the store, the objective's fused cover loss equals the per-part loss to rounding, a
  single part is the bucket loss bit for bit, and the option is recorded only when set.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest
from test_training_objectives import _config, _setup

torch = pytest.importorskip("torch")

from crystalatlas.catalogue import MINIMAL_CATALOGUE  # noqa: E402
from crystalatlas.errors import DomainError  # noqa: E402
from crystalatlas.learned import CrystalAtlasModel  # noqa: E402
from crystalatlas.trainer import ComponentModels, TrainingPhase  # noqa: E402
from crystalatlas.training import exact_finite_action_nll  # noqa: E402
from crystalatlas.training_data import (  # noqa: E402
    MixedTrainingBatch,
    StoredTrainingDataset,
    TrainingBucketKey,
    TrainingMeasure,
)
from crystalatlas.training_objectives import (  # noqa: E402
    COVER_BATCHINGS,
    CrystalAtlasTrainingObjective,
    ObjectiveDataMeasure,
    _CoverInputs,
    _CoverLogits,
    _fused_cover_inputs,
    _GroupFirstCoverLogits,
)

pytestmark = pytest.mark.ml

F64 = torch.float64
SHAPES = ((2, 3, 1, 2), (1, 2, 3, 4), (2, 1, 2, 1))  # (records, species, rows, actions)


def _model(factorization: str = "nu-first-v1") -> CrystalAtlasModel:
    torch.manual_seed(5)
    config = _config()
    config = replace(config, model=replace(config.model, selector_factorization=factorization))
    return CrystalAtlasModel(config, catalogue=MINIMAL_CATALOGUE).double()


def _synthetic_parts(selector, seed: int = 0):  # type: ignore[no-untyped-def]
    generator = torch.Generator().manual_seed(seed)
    features = selector.config.row_feature_dim
    parts, extras = [], []
    for records, species, rows, actions in SHAPES:
        numbers = torch.tensor([[6, 7, 8][:species]] * records, dtype=torch.long)
        counts = torch.randint(1, 4, (records, species), generator=generator).to(F64)
        legal = torch.rand(records, rows, actions, generator=generator) < 0.6
        legal[..., 0] = True
        targets = torch.stack(
            [torch.multinomial(row.to(F64), 1, generator=generator).squeeze(-1)
             for row in legal.reshape(-1, actions)]
        ).reshape(records, rows)
        parts.append(_CoverInputs(
            numbers=numbers,
            counts=counts,
            group_targets=torch.randint(0, 230, (records,), generator=generator),
            row_features=torch.randn(records, rows, features, generator=generator, dtype=F64),
            selected_actions=torch.randint(0, 3, (records, rows, species),
                                           generator=generator).to(F64),
            candidates=torch.randint(0, 3, (records, rows, actions, species),
                                     generator=generator).to(F64),
            candidate_legal=legal,
            row_targets=targets,
        ))
        count = selector.config.num_nu_choices
        first = torch.randint(0, count, (records,), generator=generator)
        first_legal = torch.rand(records, count, generator=generator) < 0.5
        first_legal[torch.arange(records), first] = True
        group_legal = torch.rand(records, 230, generator=generator) < 0.5
        group_legal[torch.arange(records), parts[-1].group_targets] = True
        extras.append((first, first_legal, group_legal))
    return parts, extras


def _per_record_nll(selector, inputs, extra, group_first: bool):  # type: ignore[no-untyped-def]
    first, first_legal, group_legal = extra
    if group_first:
        group_logits, multiplier_logits, row_logits = selector(
            inputs.numbers, inputs.counts, None, inputs.group_targets, inputs.row_features,
            inputs.selected_actions, inputs.candidates, group_legal_mask=group_legal,
            candidate_legal_mask=inputs.candidate_legal,
            multiplier_target_indices=first, multiplier_legal_mask=first_legal,
        )
        terms = CrystalAtlasTrainingObjective._group_first_factor_nll(_GroupFirstCoverLogits(
            group_logits=group_logits, multiplier_logits=multiplier_logits,
            row_logits=row_logits, group_targets=inputs.group_targets,
            multiplier_targets=first, row_targets=inputs.row_targets,
            group_legal=group_legal, multiplier_legal=first_legal,
            row_legal=inputs.candidate_legal,
        ))
    else:
        nu_logits, group_logits, row_logits = selector(
            inputs.numbers, inputs.counts, first, inputs.group_targets, inputs.row_features,
            inputs.selected_actions, inputs.candidates, nu_legal_mask=first_legal,
            group_legal_mask=group_legal, candidate_legal_mask=inputs.candidate_legal,
        )
        terms = CrystalAtlasTrainingObjective._cover_factor_nll(_CoverLogits(
            nu_logits=nu_logits, group_logits=group_logits, row_logits=row_logits,
            nu_targets=first, group_targets=inputs.group_targets,
            row_targets=inputs.row_targets, nu_legal=first_legal, group_legal=group_legal,
            row_legal=inputs.candidate_legal,
        ))
    return terms[0] + terms[1] + terms[2], row_logits


@pytest.mark.parametrize("factorization", ("nu-first-v1", "group-first-v1"))
def test_padding_across_parts_is_exact_to_rounding(factorization: str) -> None:
    model = _model(factorization)
    selector = model.cover_selector
    group_first = factorization == "group-first-v1"
    parts, extras = _synthetic_parts(selector)

    def gradients(loss):  # type: ignore[no-untyped-def]
        selector.zero_grad(set_to_none=True)
        loss.backward()
        return [p.grad.clone() for p in selector.parameters() if p.grad is not None]

    separate = [_per_record_nll(selector, item, extra, group_first)[0]
                for item, extra in zip(parts, extras, strict=True)]
    reference = torch.cat(separate)
    reference_grads = gradients(reference.sum())
    fused, real = _fused_cover_inputs(parts)
    merged = tuple(torch.cat([extra[index] for extra in extras]) for index in range(3))
    values, row_logits = _per_record_nll(selector, fused, merged, group_first)
    assert values.shape == reference.shape == (5,)
    torch.testing.assert_close(values, reference, rtol=1e-12, atol=1e-12)
    for left, right in zip(gradients(values.sum()), reference_grads, strict=True):
        torch.testing.assert_close(left, right, rtol=1e-10, atol=1e-12)
    # Padded rows: action 0 alone is legal and is the target; the NLL is exactly zero.
    rows = exact_finite_action_nll(row_logits.detach(), fused.row_targets,
                                   legal_actions=fused.candidate_legal, reduction="none")
    assert bool((rows[~real] == 0.0).all())
    assert int((~real).sum()) == 2 * 2 + 1 * 0 + 2 * 1  # rows short of the maximum (3)
    # Padded species and actions are zero and illegal.
    assert fused.numbers.shape == (5, 3) and int(fused.numbers[2, 2]) == 0
    assert not bool(fused.candidate_legal[:2, 0, 2:].any())


def _two_parts(dataset):  # type: ignore[no-untyped-def]
    one = dataset._collate((0,), measure=TrainingMeasure.STRUCTURE)
    other = TrainingBucketKey(one.bucket_key.atom_count + 1, one.bucket_key.topology)
    pair = replace(dataset._collate((0, 1), measure=TrainingMeasure.STRUCTURE),
                   record_ids=("synthetic-c", "synthetic-d"), bucket_key=other)
    return one, MixedTrainingBatch((one, pair))


@pytest.mark.parametrize("factorization", ("nu-first-v1", "group-first-v1"))
def test_the_objective_fuses_the_cover_loss(tmp_path: Path, factorization: str) -> None:
    store, _, _, _, _ = _setup(tmp_path)
    try:
        model = _model(factorization)
        dataset = StoredTrainingDataset(store, model.composition_codec, MINIMAL_CATALOGUE,
                                        domain=model.scientific_config.domain)
        measure = ObjectiveDataMeasure.from_dataset(dataset)
        models = ComponentModels(root=model, composition=model.composition_model,
                                 cover=model.cover_selector, geometry=model.geometry_field)
        legacy = CrystalAtlasTrainingObjective(model, measure)
        fused = CrystalAtlasTrainingObjective(model, measure, cover_batching="fused-v1")
        one, mixed = _two_parts(dataset)
        torch.testing.assert_close(
            fused(models, mixed, TrainingPhase.COVER).cover_nll,
            legacy(models, mixed, TrainingPhase.COVER).cover_nll,
            rtol=1e-12, atol=0.0,
        )
        single = MixedTrainingBatch((one,))
        assert torch.equal(fused(models, single, TrainingPhase.COVER).cover_nll,
                           legacy(models, single, TrainingPhase.COVER).cover_nll)
        assert torch.equal(fused(models, mixed, TrainingPhase.COMPOSITION).composition_nll,
                           legacy(models, mixed, TrainingPhase.COMPOSITION).composition_nll)
        assert "cover_batching" not in legacy.contract
        assert fused.contract["cover_batching"] == "fused-v1"
        assert COVER_BATCHINGS == ("per-part-v1", "fused-v1")
        with pytest.raises(DomainError, match="cover_batching"):
            CrystalAtlasTrainingObjective(model, measure, cover_batching="fused")
    finally:
        store.close()


def test_chunks_cover_every_part_once_within_the_budget() -> None:
    from crystalatlas.training_objectives import _cover_chunks

    shapes = [(4, 3, 10, 2), (2, 1, 2, 3), (8, 30, 400, 5), (1, 3, 12, 2), (3, 1, 1, 1)]
    for budget in (1, 200, 2_000, 10**9):
        chunks = _cover_chunks(shapes, budget)
        assert sorted(index for chunk in chunks for index in chunk) == list(range(5))
        for chunk in chunks:
            size = (sum(shapes[i][0] for i in chunk),
                    *(max(shapes[i][axis] for i in chunk) for axis in (1, 2, 3)))
            assert len(chunk) == 1 or size[0] * size[1] * size[2] * size[3] <= budget
    assert len(_cover_chunks(shapes, 10**9)) == 1
    assert len(_cover_chunks(shapes, 1)) == 5


@pytest.mark.parametrize("budget", (1, 1 << 20))
def test_chunked_fusion_is_the_per_part_loss(tmp_path: Path, budget: int,
                                             monkeypatch: pytest.MonkeyPatch) -> None:
    import crystalatlas.training_objectives as objectives

    monkeypatch.setattr(objectives, "FUSED_COVER_ELEMENT_BUDGET", budget)
    store, _, _, _, _ = _setup(tmp_path)
    try:
        model = _model()
        dataset = StoredTrainingDataset(store, model.composition_codec, MINIMAL_CATALOGUE,
                                        domain=model.scientific_config.domain)
        measure = ObjectiveDataMeasure.from_dataset(dataset)
        models = ComponentModels(root=model, composition=model.composition_model,
                                 cover=model.cover_selector, geometry=model.geometry_field)
        _, mixed = _two_parts(dataset)
        torch.testing.assert_close(
            CrystalAtlasTrainingObjective(model, measure, cover_batching="fused-v1")(
                models, mixed, TrainingPhase.COVER).cover_nll,
            CrystalAtlasTrainingObjective(model, measure)(
                models, mixed, TrainingPhase.COVER).cover_nll,
            rtol=1e-12, atol=0.0,
        )
    finally:
        store.close()
