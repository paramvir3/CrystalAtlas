"""Group-first cover factorization (review 2026-11-20, C2).

``group-first-v1`` is ``pi(alpha | c) = p(g | c) p(m | g, c) prod_r p(a_r | a_<r, g, m, c)``
with ``nu = I_g m``.  The checks are exact, in float64, on a catalogue with every
centring index (P1 and P-1: 1, C2/m: 2, R-3: 3, F222: 4): the group-first support
is the legal support of ``nu-first-v1``, exhaustive enumeration sums to one in
non-increasing order under its frontier bounds, the factors marginalize exactly,
sampled, teacher-forced and enumerated log-probabilities agree, the
primitive-count condition fixes ``m`` (the multiplier factor is exactly zero),
and the training loss is the sampler's exact negative log-likelihood.  The
default factorization stays ``nu-first-v1``.
"""

from __future__ import annotations

import dataclasses
import math
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from crystalatlas.catalogue import (  # noqa: E402
    FIXTURE_EXPECTED_ROWS,
    MINIMAL_CATALOGUE,
    CertifiedCatalogue,
    SpaceGroupSetting,
)
from crystalatlas.composition import Composition  # noqa: E402
from crystalatlas.config import CrystalAtlasConfig, ModelConfig  # noqa: E402
from crystalatlas.constraints import SuffixReachability  # noqa: E402
from crystalatlas.cover import canonical_rows  # noqa: E402
from crystalatlas.cover_classes import equivalent_covers  # noqa: E402
from crystalatlas.cover_legality import (  # noqa: E402
    AtomBound,
    PrimitiveCountCondition,
    centring_multiplier,
    feasible_formula_units,
    legal_groups,
    legal_multipliers,
    legal_settings,
)
from crystalatlas.errors import DomainError, InvariantViolation  # noqa: E402
from crystalatlas.full_catalogue import build_space_group_setting  # noqa: E402
from crystalatlas.geometry import ContinuousCover, OrbitType  # noqa: E402
from crystalatlas.learned import CrystalAtlasModel  # noqa: E402
from crystalatlas.nn.cover_sampling import FactorTemperatures, NeuralCoverSampler  # noqa: E402
from crystalatlas.nn.cover_search import class_key, top_cover_classes  # noqa: E402
from crystalatlas.nn.selector import ArithmeticCoverSelector, CoverSelectorConfig  # noqa: E402

pytestmark = pytest.mark.ml

GROUP_FIRST = "group-first-v1"
NU_FIRST = "nu-first-v1"
OXYGEN = Composition(((8, 1),))
SILICA = Composition(((8, 2), (14, 1)))
CASES = ((OXYGEN, 8), (SILICA, 9))  # (composition, conventional atom bound)
SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


@lru_cache(maxsize=1)
def _catalogue() -> CertifiedCatalogue:
    settings = {key: MINIMAL_CATALOGUE.get(key) for key in ("P1", "P-1")}
    rows = dict(FIXTURE_EXPECTED_ROWS)
    for number in (12, 148, 22):  # C2/m (I = 2), R-3 (I = 3), F222 (I = 4)
        setting = build_space_group_setting(number)
        settings[setting.key] = setting
        rows[setting.key] = frozenset(setting.wyckoff_positions)
    return CertifiedCatalogue(settings, rows, certification_scope="C2 group-first test subset")


def _settings() -> tuple[SpaceGroupSetting, ...]:
    return tuple(
        sorted(_catalogue().settings.values(), key=lambda value: value.international_number)
    )


def _oracle(
    composition: Composition, nu: int, setting: SpaceGroupSetting
) -> SuffixReachability:
    return SuffixReachability(composition, nu, canonical_rows(setting))


def _selector(factorization: str | None, *, nu: int = 8) -> ArithmeticCoverSelector:
    torch.manual_seed(59)
    options = {} if factorization is None else {"factorization": factorization}
    config = CoverSelectorConfig(
        num_nu_choices=nu,
        num_space_groups=230,
        row_feature_dim=6,
        model_dim=24,
        num_heads=4,
        num_layers=2,
        feedforward_dim=48,
        **options,
    )
    return ArithmeticCoverSelector(config).double().eval()


def _sampler(factorization: str = GROUP_FIRST, *, max_raw_atoms: int = 8) -> NeuralCoverSampler:
    return NeuralCoverSampler(
        _selector(factorization), catalogue=_catalogue(), max_raw_atoms=max_raw_atoms
    )


def _legal_pairs(
    composition: Composition,
    bound: AtomBound,
    max_nu: int,
    condition: PrimitiveCountCondition | None = None,
) -> set[tuple[int, str]]:
    """Legal ``(nu, g)`` pairs by the nu-first masks."""

    settings = _settings()
    return {
        (nu, setting.key)
        for nu in feasible_formula_units(
            composition,
            settings,
            max_formula_units=max_nu,
            bound=bound,
            oracle=_oracle,
            condition=condition,
        )
        for setting in legal_settings(
            composition, nu, settings, bound=bound, oracle=_oracle, condition=condition
        )
    }


def _legal_cover_count(sampler: NeuralCoverSampler, composition: Composition) -> int:
    return sum(
        sampler._oracle(composition, nu, _catalogue().get(key)).number_of_completions
        for nu, key in _legal_pairs(
            composition, sampler.atom_bound, sampler.model.config.num_nu_choices
        )
    )


@pytest.mark.parametrize(
    "condition", (None, PrimitiveCountCondition(2), PrimitiveCountCondition(3))
)
@pytest.mark.parametrize("composition", (OXYGEN, SILICA, Composition(((6, 1), (8, 1)))))
def test_nu_is_a_multiple_of_the_centring_index_and_nu_to_g_m_is_a_bijection(
    composition: Composition, condition: PrimitiveCountCondition | None
) -> None:
    settings = _settings()
    assert {setting.centering_index for setting in settings} == {1, 2, 3, 4}
    for setting in settings:  # step (i) of the proof in ``centring_multiplier``
        assert all(
            row.multiplicity % setting.centering_index == 0
            for row in setting.wyckoff_positions.values()
        )
    bound = AtomBound(conventional=12)
    legal = _legal_pairs(composition, bound, 12, condition)
    support = {
        setting.key: legal_multipliers(
            composition,
            setting,
            max_formula_units=12,
            bound=bound,
            oracle=_oracle,
            condition=condition,
        )
        for setting in legal_groups(
            composition,
            settings,
            max_formula_units=12,
            bound=bound,
            oracle=_oracle,
            condition=condition,
        )
    }
    assert all(support.values())  # G(c) is exactly the groups with a legal multiplier
    image = {
        (_catalogue().get(key).centering_index * multiplier, key)
        for key, multipliers in support.items()
        for multiplier in multipliers
    }
    assert image == legal
    for nu, key in legal:
        multiplier = centring_multiplier(nu, _catalogue().get(key).centering_index)
        assert multiplier in support[key]
        if condition is not None:
            assert multiplier * composition.total_atoms == condition.primitive_atoms
    if composition == OXYGEN and condition is None:
        assert {_catalogue().get(key).centering_index for _, key in legal} == {1, 2, 3, 4}
    for nu, index in ((3, 2), (0, 1), (True, 1)):
        with pytest.raises(DomainError):
            centring_multiplier(nu, index)


@pytest.mark.parametrize(("composition", "max_raw_atoms"), CASES)
def test_enumeration_is_the_nu_first_support_ordered_bounded_and_normalized(
    composition: Composition, max_raw_atoms: int
) -> None:
    sampler = _sampler(max_raw_atoms=max_raw_atoms)
    legacy = _sampler(NU_FIRST, max_raw_atoms=max_raw_atoms)
    ranked = list(sampler.covers_by_probability(composition))
    covers = [item.cover for item in ranked]
    assert len(set(covers)) == len(covers) == _legal_cover_count(legacy, composition)
    assert set(covers) == {item.cover for item in legacy.covers_by_probability(composition)}
    assert {_catalogue().get(cover.space_group).centering_index for cover in covers} >= {
        1,
        2,
        3,
    }
    values = [item.log_probability for item in ranked]
    assert all(later <= earlier for earlier, later in zip(values, values[1:], strict=False))
    for item, following in zip(ranked, ranked[1:], strict=False):
        assert following.log_probability <= item.frontier_log_bound
    assert ranked[-1].frontier_log_bound == -math.inf
    assert math.isclose(math.fsum(math.exp(value) for value in values), 1.0, abs_tol=1e-12)


@pytest.mark.parametrize(("composition", "max_raw_atoms"), CASES)
def test_sampled_teacher_forced_and_enumerated_values_agree_and_marginalize(
    composition: Composition, max_raw_atoms: int
) -> None:
    sampler = _sampler(max_raw_atoms=max_raw_atoms)
    ranked = list(sampler.covers_by_probability(composition))
    by_group: dict[str, list[float]] = defaultdict(list)
    by_pair: dict[tuple[str, int], list[float]] = defaultdict(list)
    group_factor: dict[str, float] = {}
    multiplier_factor: dict[tuple[str, int], float] = {}
    for item in ranked:
        exact = sampler.cover_log_probability(composition, item.cover)
        assert exact.nu == 0.0
        assert math.isclose(exact.total, item.log_probability, rel_tol=0.0, abs_tol=1e-12)
        setting = _catalogue().get(item.cover.space_group)
        pair = (setting.key, centring_multiplier(item.cover.nu, setting.centering_index))
        by_group[setting.key].append(math.exp(exact.total))
        by_pair[pair].append(math.exp(exact.total))
        assert group_factor.setdefault(setting.key, exact.group) == exact.group
        assert multiplier_factor.setdefault(pair, exact.multiplier) == exact.multiplier
    # Every conditional is normalized: sum over the covers below a node is the
    # product of the head factors above it.
    for key, masses in by_group.items():
        assert math.isclose(math.fsum(masses), math.exp(group_factor[key]), abs_tol=1e-12)
    for pair, masses in by_pair.items():
        head = group_factor[pair[0]] + multiplier_factor[pair]
        assert math.isclose(math.fsum(masses), math.exp(head), abs_tol=1e-12)
    assert len(by_pair) > len(by_group)  # some group has several multipliers
    for item in ranked[:40]:
        record = sampler.cover_sample(composition, item.cover)
        assert (record.cover, record.rows, record.occupation) == (
            item.cover,
            item.rows,
            item.occupation,
        )
        decisions = sampler.decision_logits(composition, item.cover)
        assert decisions.nu is None
        multipliers = sampler.legal_multipliers(
            composition, _catalogue().get(item.cover.space_group)
        )
        assert (decisions.multiplier is None) == (len(multipliers) == 1)
        assert record.log_probability == decisions.log_probability().total
    generator = torch.Generator().manual_seed(7)
    for _ in range(40):
        drawn = sampler.sample(composition, generator=generator)
        exact = sampler.cover_log_probability(composition, drawn.cover)
        assert math.isclose(exact.total, drawn.log_probability, rel_tol=0.0, abs_tol=1e-12)


def test_temperatures_keep_the_law_normalized_and_absent_factors_are_refused() -> None:
    sampler = _sampler()
    temperatures = FactorTemperatures(group=2.0, multiplier=0.5, rows=1.7)
    ranked = list(sampler.covers_by_probability(OXYGEN, temperatures=temperatures))
    values = [item.log_probability for item in ranked]
    assert math.isclose(math.fsum(math.exp(value) for value in values), 1.0, abs_tol=1e-12)
    for item in ranked[:40]:
        exact = sampler.cover_log_probability(OXYGEN, item.cover, temperatures=temperatures)
        assert math.isclose(exact.total, item.log_probability, rel_tol=0.0, abs_tol=1e-12)
    with pytest.raises(DomainError, match="no nu factor"):
        sampler.covers_by_probability(OXYGEN, temperatures=FactorTemperatures(nu=0.5))
    with pytest.raises(DomainError, match="no nu factor"):
        sampler.cover_log_probability(
            OXYGEN, ranked[0].cover, temperatures=FactorTemperatures(nu=0.5)
        )
    legacy = _sampler(NU_FIRST)
    with pytest.raises(DomainError, match="no multiplier factor"):
        legacy.covers_by_probability(OXYGEN, temperatures=FactorTemperatures(multiplier=0.5))
    with pytest.raises(DomainError):
        FactorTemperatures(multiplier=0.0)


@pytest.mark.parametrize("primitive_atoms", (1, 2, 3, 4))
def test_primitive_count_fixes_the_multiplier_and_its_factor_is_exactly_zero(
    primitive_atoms: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    sampler = _sampler()
    legacy = _sampler(NU_FIRST)
    condition = PrimitiveCountCondition(primitive_atoms)

    def refuse(*args: object, **kwargs: object) -> None:
        raise AssertionError("a fixed multiplier needs no network call")

    monkeypatch.setattr(sampler.model, "multiplier_logits", refuse)
    ranked = list(sampler.covers_by_probability(OXYGEN, primitive_atom_count=primitive_atoms))
    assert ranked
    assert {item.cover for item in ranked} == {
        item.cover
        for item in legacy.covers_by_probability(OXYGEN, primitive_atom_count=primitive_atoms)
    }
    values = [item.log_probability for item in ranked]
    assert math.isclose(math.fsum(math.exp(value) for value in values), 1.0, abs_tol=1e-12)
    for item in ranked:
        setting = _catalogue().get(item.cover.space_group)
        assert item.cover.nu * OXYGEN.total_atoms == primitive_atoms * setting.centering_index
        assert sampler.legal_multipliers(OXYGEN, setting, condition) == (
            primitive_atoms // OXYGEN.total_atoms,
        )
        decisions = sampler.decision_logits(
            OXYGEN, item.cover, primitive_atom_count=primitive_atoms
        )
        assert decisions.nu is None and decisions.multiplier is None
        exact = decisions.log_probability()
        assert exact.multiplier == 0.0 and exact.nu == 0.0
        assert math.isclose(exact.total, item.log_probability, rel_tol=0.0, abs_tol=1e-12)
    generator = torch.Generator().manual_seed(5)
    for _ in range(10):
        drawn = sampler.sample(
            OXYGEN, generator=generator, primitive_atom_count=primitive_atoms
        )
        setting = _catalogue().get(drawn.cover.space_group)
        assert drawn.cover.nu * OXYGEN.total_atoms == primitive_atoms * setting.centering_index
        exact = sampler.cover_log_probability(
            OXYGEN, drawn.cover, primitive_atom_count=primitive_atoms
        )
        assert math.isclose(exact.total, drawn.log_probability, rel_tol=0.0, abs_tol=1e-12)


def test_an_infeasible_primitive_count_has_no_legal_cover() -> None:
    # m |c| = N_prim has no integer solution for |c| = 3 and N_prim = 4.
    sampler = _sampler(max_raw_atoms=12)
    legacy = _sampler(NU_FIRST, max_raw_atoms=12)
    condition = PrimitiveCountCondition(4)
    assert sampler.legal_groups(SILICA, condition) == ()
    assert legacy.feasible_nu(SILICA, condition) == ()
    cover = next(iter(sampler.covers_by_probability(SILICA))).cover
    for value in (sampler, legacy):
        with pytest.raises(InvariantViolation):
            value.sample(
                SILICA, generator=torch.Generator().manual_seed(0), primitive_atom_count=4
            )
        with pytest.raises(InvariantViolation):
            next(iter(value.covers_by_probability(SILICA, primitive_atom_count=4)))
        with pytest.raises(InvariantViolation):
            value.cover_log_probability(SILICA, cover, primitive_atom_count=4)


def test_covers_outside_the_support_are_refused() -> None:
    sampler = _sampler()
    cover = next(
        item.cover
        for item in sampler.covers_by_probability(OXYGEN)
        if item.cover.space_group == "F222"
    )
    wrong_multiple = dataclasses.replace(cover, nu=cover.nu + 1)
    with pytest.raises(DomainError):
        sampler.cover_log_probability(OXYGEN, wrong_multiple)
    with pytest.raises(DomainError):  # m = 2 needs 8 conventional atoms of the 4a cover
        sampler.cover_log_probability(OXYGEN, dataclasses.replace(cover, nu=2 * cover.nu))
    with pytest.raises(DomainError):
        sampler.cover_log_probability(SILICA, cover)


@pytest.mark.parametrize("k", (1, 4))
def test_certified_top_classes_equal_brute_force(k: int) -> None:
    sampler = _sampler()
    masses: dict[object, float] = {}
    size_bound = 1
    for item in sampler.covers_by_probability(OXYGEN):
        key = class_key(sampler, item.cover)
        masses[key] = masses.get(key, 0.0) + math.exp(item.log_probability)
        setting = _catalogue().get(item.cover.space_group)
        size_bound = max(size_bound, len(equivalent_covers(setting, item.cover)))
    expected = sorted(masses.items(), key=lambda pair: -pair[1])[:k]
    result = top_cover_classes(sampler, OXYGEN, k, class_size_bound=size_bound)
    assert result.certified
    assert [class_key(sampler, value.canonical) for value in result.classes] == [
        key for key, _ in expected
    ]
    for value, (_, mass) in zip(result.classes, expected, strict=True):
        assert math.isclose(math.exp(value.log_mass), mass, rel_tol=1e-9)


def test_selector_heads_parameter_count_and_api_guards() -> None:
    legacy = _selector(NU_FIRST)
    group_first = _selector(GROUP_FIRST)
    legacy_names = {name for name, _ in legacy.named_parameters()}
    names = {name for name, _ in group_first.named_parameters()}
    assert legacy_names - names == {
        "nu_embedding.weight",
        "nu_head.0.weight",
        "nu_head.0.bias",
        "nu_head.1.weight",
        "nu_head.1.bias",
    }
    assert names - legacy_names == {
        "multiplier_embedding.weight",
        "multiplier_head.0.weight",
        "multiplier_head.0.bias",
        "multiplier_head.1.weight",
        "multiplier_head.1.bias",
        "multiplier_head.3.weight",
        "multiplier_head.3.bias",
    }
    width = group_first.config.model_dim
    count = sum(parameter.numel() for parameter in group_first.parameters())
    legacy_count = sum(parameter.numel() for parameter in legacy.parameters())
    assert count - legacy_count == width * width + width
    context = torch.zeros(1, width, dtype=torch.float64)
    nu_mask = torch.ones(1, 8, dtype=torch.bool)
    group_mask = torch.ones(1, 230, dtype=torch.bool)
    with pytest.raises(ValueError, match="nu-first-v1"):
        group_first.nu_logits(context, legal_mask=nu_mask)
    with pytest.raises(ValueError, match="nu-first-v1"):
        group_first.group_logits(context, torch.tensor([0]), legal_mask=group_mask)
    with pytest.raises(ValueError, match="group-first-v1"):
        legacy.marginal_group_logits(context, legal_mask=group_mask)
    with pytest.raises(ValueError, match="group-first-v1"):
        legacy.multiplier_logits(context, torch.tensor([0]), legal_mask=nu_mask)
    with pytest.raises(ValueError, match="factorization"):
        ArithmeticCoverSelector(
            CoverSelectorConfig(
                num_nu_choices=2, model_dim=8, num_heads=2, factorization="m-first-v1"
            )
        )
    rows = torch.zeros(1, 1, 6, dtype=torch.float64)
    actions = torch.zeros(1, 1, 1, dtype=torch.float64)
    candidates = torch.zeros(1, 1, 1, 1, dtype=torch.float64)
    legal = torch.ones(1, 1, 1, dtype=torch.bool)
    numbers = torch.tensor([[8]])
    counts = torch.ones(1, 1, dtype=torch.float64)
    target = torch.tensor([0])
    with pytest.raises(ValueError, match="multiplier targets"):
        group_first(
            numbers, counts, target, target, rows, actions, candidates,
            nu_legal_mask=nu_mask, group_legal_mask=group_mask, candidate_legal_mask=legal,
        )
    with pytest.raises(ValueError, match="nu targets"):
        legacy(
            numbers, counts, target, target, rows, actions, candidates,
            nu_legal_mask=nu_mask, group_legal_mask=group_mask, candidate_legal_mask=legal,
            multiplier_target_indices=target, multiplier_legal_mask=nu_mask,
        )
    group_logits, multiplier_logits, row_logits = group_first(
        numbers, counts, None, target, rows, actions, candidates,
        group_legal_mask=group_mask, candidate_legal_mask=legal,
        multiplier_target_indices=target, multiplier_legal_mask=nu_mask,
    )
    assert group_logits.shape == (1, 230) and multiplier_logits.shape == (1, 8)
    assert row_logits.shape == (1, 1, 1)


def test_the_default_factorization_is_the_legacy_one() -> None:
    assert CoverSelectorConfig(num_nu_choices=2).factorization == NU_FIRST
    assert ModelConfig().selector_factorization == NU_FIRST
    default = CrystalAtlasConfig()
    explicit = CrystalAtlasConfig(model=ModelConfig(selector_factorization=NU_FIRST))
    group_first = CrystalAtlasConfig(model=ModelConfig(selector_factorization=GROUP_FIRST))
    assert "selector_factorization" not in default.to_dict()["model"]
    assert explicit.fingerprint == default.fingerprint
    assert group_first.to_dict()["model"]["selector_factorization"] == GROUP_FIRST
    assert group_first.fingerprint != default.fingerprint
    with pytest.raises(DomainError, match="selector_factorization"):
        ModelConfig(selector_factorization="group-first")
    # The default selector is the historical module, parameter for parameter.
    default_state = _selector(None).state_dict()
    explicit_state = _selector(NU_FIRST).state_dict()
    assert list(default_state) == list(explicit_state)
    assert all(torch.equal(default_state[name], explicit_state[name]) for name in default_state)


def _group_first_config() -> CrystalAtlasConfig:
    from test_learned import _tiny_config

    config = _tiny_config()
    return dataclasses.replace(
        config, model=dataclasses.replace(config.model, selector_factorization=GROUP_FIRST)
    )


def test_the_option_reaches_the_selector_sampler_and_manifest() -> None:
    from test_learned import _tiny_config

    model = CrystalAtlasModel(_group_first_config(), catalogue=MINIMAL_CATALOGUE)
    legacy = CrystalAtlasModel(_tiny_config(), catalogue=MINIMAL_CATALOGUE)
    assert model.cover_selector.config.factorization == GROUP_FIRST
    assert model.cover_sampler().group_first and not legacy.cover_sampler().group_first
    contract = {"measure": "unit-test", "split_sha256": "1" * 64}
    manifest = model.scientific_manifest(data_contract=contract)
    legacy_manifest = legacy.scientific_manifest(data_contract=contract)
    assert manifest.architecture["model"]["selector_factorization"] == GROUP_FIRST
    assert "selector_factorization" not in legacy_manifest.architecture["model"]
    with pytest.raises(DomainError):
        model.validate_scientific_manifest(legacy_manifest)


def test_learned_csp_samples_with_the_group_first_selector() -> None:
    from crystalatlas.cover_legality import generic_hidden_translation_index
    from crystalatlas.learned import LearnedCrystalGenerator
    from crystalatlas.pipeline import GenerationMode, GenerationRequest

    torch.manual_seed(37)
    model = CrystalAtlasModel(_group_first_config(), catalogue=MINIMAL_CATALOGUE).double()
    generator = LearnedCrystalGenerator(model, allow_untrained=True)
    for primitive_atoms in (1, 2):
        traces = generator.sample(
            GenerationRequest(
                mode=GenerationMode.CSP,
                composition=OXYGEN,
                samples=4,
                seed=11,
                primitive_atom_count=primitive_atoms,
            )
        )
        for trace in traces:
            assert trace.sample is not None, trace.error
            cover = trace.sample.cover_sample.cover
            centering = MINIMAL_CATALOGUE.get(cover.space_group).centering_index
            assert cover.nu * OXYGEN.total_atoms == primitive_atoms * centering
            assert generic_hidden_translation_index(cover, MINIMAL_CATALOGUE) == 1


class _UniformGroupFirstSelector(torch.nn.Module):
    """Stand-in group-first selector with equal logits on every legal action."""

    def forward(  # type: ignore[no-untyped-def]
        self,
        numbers,
        counts,
        nu_targets,
        group_targets,
        row_features,
        selected_actions,
        candidates,
        *,
        group_legal_mask,
        candidate_legal_mask,
        multiplier_target_indices,
        multiplier_legal_mask,
    ):
        assert nu_targets is None

        def flat(mask):  # type: ignore[no-untyped-def]
            zeros = torch.zeros(mask.shape, dtype=counts.dtype, device=counts.device)
            return zeros.masked_fill(~mask, -torch.inf)

        return flat(group_legal_mask), flat(multiplier_legal_mask), flat(candidate_legal_mask)


def _batch_covers(model: CrystalAtlasModel, batch) -> list[ContinuousCover]:  # type: ignore[no-untyped-def]
    setting = model.catalogue.get(batch.bucket_key.topology.space_group)
    rows = canonical_rows(setting)
    covers = []
    for index in range(len(batch.record_ids)):
        species = [int(value) for value in batch.composition.atomic_numbers[index]]
        coefficients = [int(value) for value in batch.composition.reduced_counts[index]]
        composition = Composition(tuple(zip(species, coefficients, strict=True)))
        orbits = tuple(
            OrbitType(row.label, z)
            for row, action in zip(rows, batch.cover.selected_actions[index], strict=True)
            for z, count in zip(species, action.tolist(), strict=True)
            for _ in range(count)
        )
        covers.append(
            ContinuousCover(int(batch.cover.nu[index]), setting.key, composition, orbits)
        )
    return covers


def test_group_first_cover_loss_is_the_exact_sampler_likelihood(tmp_path: Path) -> None:
    from test_training_data import _store
    from test_training_objectives import _config

    from crystalatlas.trainer import ComponentModels, TrainingPhase
    from crystalatlas.training import LossWeights
    from crystalatlas.training_data import (
        DeterministicBucketBatchSampler,
        StoredTrainingDataset,
        TrainingMeasure,
    )
    from crystalatlas.training_objectives import (
        CrystalAtlasTrainingObjective,
        ObjectiveDataMeasure,
    )

    store = _store(tmp_path)
    try:
        config = _config()
        config = dataclasses.replace(
            config, model=dataclasses.replace(config.model, selector_factorization=GROUP_FIRST)
        )
        torch.manual_seed(5)
        model = CrystalAtlasModel(config, catalogue=MINIMAL_CATALOGUE).double()
        dataset = StoredTrainingDataset(
            store,
            model.composition_codec,
            MINIMAL_CATALOGUE,
            domain=model.scientific_config.domain,
        )
        objective = CrystalAtlasTrainingObjective(
            model, ObjectiveDataMeasure.from_dataset(dataset)
        )
        assert objective.group_first
        assert objective.contract["cover_factorization"] == GROUP_FIRST
        models = ComponentModels(
            root=model,
            composition=model.composition_model,
            cover=model.cover_selector,
            geometry=model.geometry_field,
        )
        sampler = model.cover_sampler()
        batches = tuple(
            DeterministicBucketBatchSampler(
                dataset, 2, seed=11, measure=TrainingMeasure.STRUCTURE
            )
        )
        assert batches
        for batch in batches:
            with torch.no_grad():
                terms = objective.group_first_cover_factor_terms(model.cover_selector, batch)
                loss = objective(models, batch, TrainingPhase.COVER).cover_nll
            per_structure = terms.group_nll + terms.multiplier_nll + terms.row_nll
            assert loss.item() == per_structure.mean().item()
            for index, cover in enumerate(_batch_covers(model, batch)):
                exact = sampler.cover_log_probability(cover.composition, cover)
                setting = model.catalogue.get(cover.space_group)
                groups = sampler.legal_groups(cover.composition)
                multipliers = sampler.legal_multipliers(cover.composition, setting)
                for value, expected in (
                    (terms.group_nll, -exact.group),
                    (terms.multiplier_nll, -exact.multiplier),
                    (terms.row_nll, -exact.rows),
                    (terms.group_reference, math.log(len(groups))),
                    (terms.multiplier_reference, math.log(len(multipliers))),
                ):
                    assert math.isclose(float(value[index]), expected, abs_tol=1e-12)
            flat = objective.group_first_cover_factor_terms(_UniformGroupFirstSelector(), batch)
            for name in ("group", "multiplier", "row"):
                torch.testing.assert_close(
                    getattr(flat, f"{name}_nll"),
                    getattr(flat, f"{name}_reference"),
                    rtol=0.0,
                    atol=1e-12,
                )
            assert not bool(flat.group_rank.any() or flat.multiplier_rank.any())
            assert not bool(flat.row_errors.any())
        with pytest.raises(DomainError, match="no nu factor"):
            objective.cover_factor_terms(model.cover_selector, batches[0])

        model.zero_grad(set_to_none=True)
        losses = objective(models, batches[0], TrainingPhase.COVER)
        losses.objective(TrainingPhase.COVER, LossWeights()).backward()
        for parameter in model.cover_selector.parameters():
            assert parameter.grad is not None and bool(torch.isfinite(parameter.grad).all())
        for other in (model.composition_model, model.geometry_field):
            assert all(parameter.grad is None for parameter in other.parameters())

        # Data compiled under another support is refused, not silently renormalized.
        batch = batches[0]
        tampered = np.array(batch.cover.nu_legal_mask)
        tampered[:, -1] = True
        assert not np.array_equal(tampered, batch.cover.nu_legal_mask)
        forged = dataclasses.replace(
            batch, cover=dataclasses.replace(batch.cover, nu_legal_mask=tampered)
        )
        with pytest.raises(InvariantViolation, match="stored nu-first masks"):
            objective.group_first_cover_factor_terms(model.cover_selector, forged)
    finally:
        store.close()


def test_research_runner_declares_the_group_first_option(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.syspath_prepend(str(SCRIPTS))
    import train_research_v7 as runner

    legacy = runner.model_config("research-small", "v7")
    config = runner.model_config("research-small", "v7", "group-first")
    assert config.model.selector_factorization == GROUP_FIRST
    assert legacy.model.selector_factorization == NU_FIRST
    assert dataclasses.replace(config.model, selector_factorization=NU_FIRST) == legacy.model
    assert config.fingerprint != legacy.fingerprint
    assert "group-first" not in runner.OPTION_SETS["review"]
