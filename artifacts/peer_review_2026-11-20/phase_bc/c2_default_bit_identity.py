"""Bit-identity check of the default (nu-first-v1) selector path (review 2026-11-20, C2).

Writes, for the default selector, hashes of the initial parameters and of the
teacher-forced forward outputs, and float.hex() of every sampled, enumerated,
tempered and teacher-forced log-probability (minimal catalogue and a centred
subset P1, P-1, C2/m, R-3, F222), plus the training objective's cover terms,
loss, contract, config and manifest fingerprints on the test fixture store.
Run it once on a tree without the C2 change and once with it, and compare:

    git archive <base> src tests pyproject.toml | tar -x -C /tmp/base
    (cd /tmp/base && PYTHONPATH=src:tests python <this file> before.json)
    PYTHONPATH=src:tests python <this file> after.json
    cmp before.json after.json

It reads no data and trains nothing (about 12 s on one CPU core).
"""

from __future__ import annotations

import hashlib
import json
import sys
import tempfile
from pathlib import Path

import torch

from crystalatlas.catalogue import FIXTURE_EXPECTED_ROWS, MINIMAL_CATALOGUE, CertifiedCatalogue
from crystalatlas.composition import Composition
from crystalatlas.full_catalogue import build_space_group_setting
from crystalatlas.nn.cover_sampling import FactorTemperatures, NeuralCoverSampler
from crystalatlas.nn.selector import ArithmeticCoverSelector, CoverSelectorConfig


def tensor_hash(value: torch.Tensor) -> str:
    return hashlib.sha256(value.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def centred_catalogue() -> CertifiedCatalogue:
    settings = {key: MINIMAL_CATALOGUE.get(key) for key in ("P1", "P-1")}
    rows = dict(FIXTURE_EXPECTED_ROWS)
    for number in (12, 148, 22):
        setting = build_space_group_setting(number)
        settings[setting.key] = setting
        rows[setting.key] = frozenset(setting.wyckoff_positions)
    return CertifiedCatalogue(settings, rows, certification_scope="golden subset")


def selector(
    dtype: torch.dtype = torch.float32, nu: int = 4, descriptors: bool = False
) -> ArithmeticCoverSelector:
    torch.manual_seed(59)
    table = None
    if descriptors:
        table = torch.randn(230, 5)
    model = ArithmeticCoverSelector(
        CoverSelectorConfig(
            num_nu_choices=nu,
            num_space_groups=230,
            row_feature_dim=6,
            model_dim=24,
            num_heads=4,
            num_layers=2,
            feedforward_dim=48,
            group_descriptor_dim=5 if descriptors else 0,
        ),
        group_descriptors=table,
    ).eval()
    return model.to(dtype)


def cover_repr(cover) -> str:  # type: ignore[no-untyped-def]
    return repr((cover.nu, cover.space_group, cover.composition.counts, cover.orbits))


def sampler_record(sampler: NeuralCoverSampler, compositions, primitive=None) -> dict:  # type: ignore[no-untyped-def]
    out: dict[str, object] = {}
    for composition in compositions:
        key = repr(composition.counts)
        generator = torch.Generator().manual_seed(7)
        draws = []
        for _ in range(12):
            sample = sampler.sample(
                composition, generator=generator, primitive_atom_count=primitive
            )
            draws.append(
                [
                    cover_repr(sample.cover),
                    float(sample.log_probability).hex(),
                    sample.generic_translation_rejections,
                ]
            )
        ranked = [
            [cover_repr(item.cover), item.log_probability.hex(), item.frontier_log_bound.hex()]
            for item in sampler.covers_by_probability(
                composition, primitive_atom_count=primitive
            )
        ]
        tempered = [
            item.log_probability.hex()
            for item in sampler.covers_by_probability(
                composition,
                primitive_atom_count=primitive,
                temperatures=FactorTemperatures(nu=0.5, group=2.0, rows=1.7),
            )
        ]
        decisions = []
        for item in list(
            sampler.covers_by_probability(composition, primitive_atom_count=primitive)
        )[:15]:
            logits = sampler.decision_logits(
                composition, item.cover, primitive_atom_count=primitive
            )
            decisions.append(
                [
                    tensor_hash(logits.nu[0]),
                    logits.nu[1],
                    tensor_hash(logits.group[0]),
                    logits.group[1],
                    [[tensor_hash(value), index] for value, index in logits.rows],
                ]
            )
            exact = sampler.cover_log_probability(
                composition, item.cover, primitive_atom_count=primitive
            )
            decisions.append(
                [exact.nu.hex(), exact.group.hex(), exact.rows.hex(), exact.total.hex()]
            )
            tempered_exact = sampler.cover_log_probability(
                composition,
                item.cover,
                primitive_atom_count=primitive,
                temperatures=FactorTemperatures(nu=0.5, group=2.0, rows=1.7),
            )
            decisions.append([tempered_exact.total.hex()])
            record = sampler.cover_sample(
                composition, item.cover, primitive_atom_count=primitive
            )
            decisions.append([cover_repr(record.cover), record.log_probability.hex()])
        out[key] = {
            "draws": draws,
            "ranked": ranked,
            "tempered": tempered,
            "decisions": decisions,
        }
    return out


def main() -> None:
    result: dict[str, object] = {}
    model = selector()
    result["state_dict"] = {
        name: tensor_hash(value) for name, value in model.state_dict().items()
    }
    result["parameter_count"] = sum(p.numel() for p in model.parameters())
    described = selector(descriptors=True)
    result["state_dict_descriptors"] = {
        name: tensor_hash(value) for name, value in described.state_dict().items()
    }
    o = Composition(((8, 1),))
    sio2 = Composition(((8, 2), (14, 1)))
    minimal = NeuralCoverSampler(model, catalogue=MINIMAL_CATALOGUE, max_raw_atoms=6)
    result["minimal"] = sampler_record(minimal, (o, sio2))
    result["minimal_primitive2"] = sampler_record(minimal, (o,), primitive=2)
    centred = NeuralCoverSampler(selector(nu=8), catalogue=centred_catalogue(), max_raw_atoms=8)
    result["centred"] = sampler_record(centred, (o,))
    result["centred_primitive2"] = sampler_record(centred, (o,), primitive=2)
    centred64 = NeuralCoverSampler(
        selector(torch.float64, nu=8), catalogue=centred_catalogue(), max_raw_atoms=8
    )
    result["centred64"] = sampler_record(centred64, (o,))
    described_sampler = NeuralCoverSampler(
        selector(nu=8, descriptors=True), catalogue=centred_catalogue(), max_raw_atoms=8
    )
    result["centred_descriptors"] = sampler_record(described_sampler, (o,))

    # Teacher-forced forward on random inputs.
    for name, descriptors in (("forward", False), ("forward_descriptors", True)):
        torch.manual_seed(3)
        fwd = selector(torch.float64, descriptors=descriptors)
        torch.manual_seed(4)
        numbers = torch.tensor([[8, 14], [6, 8]])
        counts = torch.tensor([[2.0, 1.0], [1.0, 1.0]], dtype=torch.float64)
        rows = torch.randn(2, 3, 6, dtype=torch.float64)
        selected = torch.tensor(
            [[[1.0, 0.0], [0.0, 1.0], [1.0, 0.0]], [[0.0, 1.0], [1.0, 0.0], [0.0, 0.0]]],
            dtype=torch.float64,
        )
        candidates = torch.randint(0, 3, (2, 3, 4, 2)).to(torch.float64)
        candidate_legal = torch.ones(2, 3, 4, dtype=torch.bool)
        nu_legal = torch.tensor([[True, False, True, True], [True, True, False, False]])
        group_legal = torch.zeros(2, 230, dtype=torch.bool)
        group_legal[:, :3] = True
        outputs = fwd(
            numbers,
            counts,
            torch.tensor([0, 1]),
            torch.tensor([1, 2]),
            rows,
            selected,
            candidates,
            nu_legal_mask=nu_legal,
            group_legal_mask=group_legal,
            candidate_legal_mask=candidate_legal,
        )
        result[name] = [tensor_hash(value) for value in outputs]

    # Training objective on the fixture store.
    from test_training_objectives import _setup  # type: ignore[import-not-found]

    from crystalatlas.trainer import TrainingPhase
    from crystalatlas.training_data import DeterministicBucketBatchSampler, TrainingMeasure

    with tempfile.TemporaryDirectory() as directory:
        torch.manual_seed(5)
        store, crystal, dataset, objective, models = _setup(Path(directory))
        try:
            values = []
            for batch in DeterministicBucketBatchSampler(
                dataset, 2, seed=11, measure=TrainingMeasure.STRUCTURE
            ):
                with torch.no_grad():
                    terms = objective.cover_factor_terms(crystal.cover_selector, batch)
                    loss = objective(models, batch, TrainingPhase.COVER).cover_nll
                values.append(
                    [
                        [float(v).hex() for v in terms.nu_nll.tolist()],
                        [float(v).hex() for v in terms.group_nll.tolist()],
                        [float(v).hex() for v in terms.row_nll.tolist()],
                        float(loss.item()).hex(),
                    ]
                )
            result["objective"] = values
            result["objective_contract"] = objective.contract_fingerprint
            result["config_fingerprint"] = crystal.scientific_config.fingerprint
            result["manifest"] = crystal.scientific_manifest(data_contract={"x": 1}).fingerprint
            result["model_state"] = {
                name: tensor_hash(value)
                for name, value in crystal.cover_selector.state_dict().items()
            }
        finally:
            store.close()
    from crystalatlas.config import CrystalAtlasConfig

    result["default_config_fingerprint"] = CrystalAtlasConfig().fingerprint
    result["default_config_payload"] = CrystalAtlasConfig().to_dict()
    Path(sys.argv[1]).write_text(json.dumps(result, indent=1, sort_keys=True))
    print("written", sys.argv[1])


if __name__ == "__main__":
    main()
