"""Normalizer-exact geometry field by Reynolds averaging (review 2026-11-20, C3 Fix (a)).

``ModelConfig.geometry_field_symmetrization = "reynolds-v1"`` evaluates

    v_bar(t, q) = (1/K) sum_k D_k^-1 v(t, gamma_k . q),
    gamma . (z, eta) = (z, eta M + m),   D_gamma (v_z, v_eta) = (v_z, v_eta M),

over one residual action per linear class ``W P_G``
(:mod:`crystalatlas.field_symmetrization`).  In float64, with randomly initialized
fields, these tests check:

1. exact equivariance, ``||v_bar(t, gamma q) - D_gamma v_bar(t, q)|| / ||v_bar(t, q)||
   < 1e-12`` for the tested elements of the cover's certified residual group (every
   normalizer map and the whole group or a uniform sample of it), on representative
   settings here and on all 230 in ``test_field_symmetrization_all_groups.py``;
2. at a point fixed by ``gamma``, ``v_bar`` lies in the fixed subspace of ``D_gamma``;
3. the unaveraged field violates both, so the checks discriminate, while it is exact
   for every element whose physical map is a translation (no average needed there);
4. every evaluation of the field uses the average: the three CFM objectives, the
   ``bucket-v1`` and ``mixed-v1`` samplers, the likelihood and the F10 harness;
5. the default ``none`` never builds a quotient, so it is the legacy code path.
"""

from __future__ import annotations

import itertools
from dataclasses import replace
from fractions import Fraction
from functools import cache

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from crystalatlas.catalogue import CertifiedCatalogue  # noqa: E402
from crystalatlas.composition import Composition  # noqa: E402
from crystalatlas.config import (  # noqa: E402
    CrystalAtlasConfig,
    DomainConfig,
    ModelConfig,
)
from crystalatlas.decoder import CrystalScaffold, OrbitAssignment  # noqa: E402
from crystalatlas.errors import DomainError  # noqa: E402
from crystalatlas.field_symmetrization import (  # noqa: E402
    cover_linear_quotient,
    linear_class,
)
from crystalatlas.flow import FlowState, integrate_with_endpoint_estimate  # noqa: E402
from crystalatlas.full_catalogue import build_space_group_setting  # noqa: E402
from crystalatlas.geometry import ContinuousCover, ContinuousGeometry, OrbitType  # noqa: E402
from crystalatlas.learned import CrystalAtlasModel, LearnedCrystalGenerator  # noqa: E402
from crystalatlas.residual_gauge import ResidualActionTable, cover_residual_gauge  # noqa: E402

pytestmark = pytest.mark.ml

CPU = torch.device("cpu")
F64 = torch.float64
BOUND = 1.0e-12
IDENTITY = ((1, 0, 0), (0, 1, 0), (0, 0, 1))


# --------------------------------------------------------------------------------------
# Shared helpers (also used by test_field_symmetrization_all_groups.py)
# --------------------------------------------------------------------------------------
@cache
def setting(number: int):  # type: ignore[no-untyped-def]
    return build_space_group_setting(number)


@cache
def catalogue(*numbers: int) -> CertifiedCatalogue:
    settings = {setting(number).key: setting(number) for number in numbers}
    return CertifiedCatalogue(
        settings,
        {key: frozenset(item.wyckoff_positions) for key, item in settings.items()},
        certification_scope="field-symmetrization tests",
    )


def small_models(
    certified: CertifiedCatalogue, *, gauge: str, cell: str = "conventional-v1", seed: int = 0
) -> tuple[CrystalAtlasModel, CrystalAtlasModel]:
    """``(reynolds-v1, none)`` float64 models with identical random weights."""

    domain = DomainConfig(
        element_vocabulary=(6, 8),
        dng_element_vocabulary=(6, 8),
        max_distinct_elements=2,
        max_raw_atoms=192,
        max_formula_units=192,
        interaction_cutoff_angstrom=3.0,
    )

    def build(symmetrization: str) -> CrystalAtlasModel:
        torch.manual_seed(seed)
        model = ModelConfig(
            composition_width=16,
            composition_layers=1,
            selector_width=16,
            selector_layers=1,
            geometry_scalar_width=24,
            geometry_pair_width=16,
            geometry_vector_width=8,
            geometry_layers=2,
            attention_heads=2,
            radial_features=6,
            geometry_residual_gauge=gauge,
            geometry_field_symmetrization=symmetrization,
            geometry_expansion_cell=cell,
        )
        config = CrystalAtlasConfig(domain=domain, model=model)
        return CrystalAtlasModel(config, catalogue=certified).double()

    averaged, plain = build("reynolds-v1"), build("none")
    plain.load_state_dict(averaged.state_dict())
    return averaged, plain


def general_cover(number: int) -> ContinuousCover:
    """One carbon orbit on the general position: every normalizer element keeps it."""

    item = setting(number)
    row = max(item.wyckoff_positions.values(), key=lambda value: value.multiplicity)
    return ContinuousCover(
        nu=row.multiplicity,
        space_group=item.key,
        composition=Composition(((6, 1),)),
        orbits=(OrbitType(row.label, 6),),
    )


def _pair(output: object) -> tuple[torch.Tensor, torch.Tensor]:
    if hasattr(output, "lattice_velocity"):
        return output.lattice_velocity, output.intrinsic_velocity  # type: ignore[attr-defined]
    return output.z, output.eta  # type: ignore[attr-defined]


def _evaluate(velocity, capacity: int, time: float, z: torch.Tensor, eta: torch.Tensor):  # type: ignore[no-untyped-def]
    """The velocity at many states, in calls of at most ``capacity`` states."""

    parts = []
    with torch.no_grad():
        for start in range(0, z.shape[0], max(1, capacity)):
            stop = start + max(1, capacity)
            parts.append(
                _pair(velocity(torch.tensor(time, dtype=F64), z[start:stop], eta[start:stop]))
            )
    return torch.cat([p[0] for p in parts]), torch.cat([p[1] for p in parts])


def fixed_point(matrix: np.ndarray, shift: np.ndarray, rng: np.random.Generator):  # type: ignore[no-untyped-def]
    """A generic torus point with ``eta M + m = eta (mod Z^d)``, or ``None``.

    Solves ``eta (M - I) = n - m`` for small integer ``n`` and adds a random vector of
    the left null space of ``M - I`` (the fixed set is a union of affine subtori).
    """

    dimension = matrix.shape[0]
    if dimension == 0:
        return None
    defect = matrix - np.eye(dimension)
    _, singular, rows = np.linalg.svd(defect.T)
    null = rows[int((singular > 1e-9).sum()) :]
    for values in itertools.product(range(-2, 3), repeat=dimension):
        rhs = np.asarray(values, dtype=np.float64) - shift
        solution = np.linalg.lstsq(defect.T, rhs, rcond=None)[0]
        if np.allclose(solution @ defect, rhs, atol=1e-12, rtol=0.0):
            if len(null):
                solution = solution + rng.standard_normal(len(null)) @ null
            return np.mod(solution, 1.0)
    return None


def equivariance_report(
    number: int, gauge: str, *, cell: str = "conventional-v1", cap: int = 48, seed: int = 0
) -> dict[str, object]:
    """Tests 1-3 on the general-position cover of one setting.

    Tested elements: every normalizer map (identity per-orbit gauges and
    relabelling) and the whole certified group if it has at most ``cap`` elements,
    else ``cap`` uniform draws.  An element is in ``H`` when its normalizer
    component's class ``W P_G`` is the identity class (a translation modulo ``G``).
    """

    averaged_model, plain_model = small_models(
        catalogue(number), gauge=gauge, cell=cell, seed=seed
    )
    cover = general_cover(number)
    reynolds = LearnedCrystalGenerator(averaged_model, allow_untrained=True)
    plain = LearnedCrystalGenerator(plain_model, allow_untrained=True)
    layout = averaged_model.layout(cover)
    bridge = reynolds._bridge(layout, CPU, F64)
    v_bar = reynolds._single_cover_velocity(cover, bridge, CPU, F64)
    v = plain._single_cover_velocity(cover, plain._bridge(layout, CPU, F64), CPU, F64)
    quotient = cover_linear_quotient(layout, gauge)
    gauge_object = cover_residual_gauge(layout, improper=gauge == "normalizer-v3")
    point_group = layout.setting.point_group_rotations
    identity_class = linear_class(IDENTITY, point_group)
    in_h = [
        linear_class(element.rotation, point_group) == identity_class
        for element in gauge_object.normalizer_elements
    ]
    rng = np.random.default_rng(1000 + number)
    slots = len(gauge_object.orbit_choices)
    actions = [
        (*gauge_object.eta_action([0] * slots, tuple(range(slots)), index), in_h[index])
        for index in range(len(gauge_object.normalizer_maps))
    ]
    table = ResidualActionTable(layout, gauge)
    rows = (
        table.all_rows()
        if table.cardinality <= cap
        else np.stack([rng.integers(modulus, size=cap) for modulus in table.moduli], axis=1)
        if table.moduli
        else np.zeros((1, 0), dtype=np.int64)
    )
    matrices, shifts = table.actions(np.asarray(rows, dtype=np.int64))
    for row, matrix, shift in zip(rows, matrices, shifts, strict=True):
        normalizer_index = int(row[-1]) if table._normalizer_column else 0
        actions.append((matrix, shift, in_h[normalizer_index]))
    d_z, d_eta = layout.lattice_dimension, layout.intrinsic_dimension
    z0 = rng.standard_normal(d_z)
    eta0 = rng.random(d_eta)
    states = [eta0] + [eta0 @ matrix + shift for matrix, shift, _ in actions]
    fixed = []
    for index, (matrix, shift, member) in enumerate(
        actions[: len(gauge_object.normalizer_maps)]
    ):
        point = None if member else fixed_point(matrix, shift, rng)
        if point is not None:
            fixed.append((index, point))
            states.extend([point, point @ matrix + shift])
    z = torch.tensor(np.tile(z0, (len(states), 1)), dtype=F64).reshape(len(states), d_z)
    eta = torch.tensor(np.stack(states), dtype=F64).reshape(len(states), d_eta)
    time = 0.37
    bar_z, bar_eta = _evaluate(v_bar, reynolds._candidate_capacity(bridge, F64), time, z, eta)
    raw_z, raw_eta = _evaluate(v, plain._candidate_capacity(bridge, F64), time, z, eta)

    def violation(vz, veta, row: int, matrix: np.ndarray, base: int) -> float:  # type: ignore[no-untyped-def]
        mapped = veta[base] @ torch.tensor(matrix, dtype=F64).reshape(d_eta, d_eta)
        error = torch.cat([vz[row] - vz[base], veta[row] - mapped])
        return float(error.norm() / torch.cat([vz[base], veta[base]]).norm())

    report: dict[str, object] = {
        "setting": layout.setting.key,
        "number": number,
        "gauge": gauge,
        "cell": cell,
        "atoms": bridge.atom_count,
        "d_z": d_z,
        "d_eta": d_eta,
        "classes": quotient.order,
        "group_order": table.cardinality,
        "tested_elements": len(actions),
        "averaged_violation": 0.0,
        "base_violation_in_h": 0.0,
        "base_violation_outside_h": 0.0,
        "fixed_points": len(fixed),
        "averaged_fixed_defect": 0.0,
        "base_fixed_defect": 0.0,
    }
    for row, (matrix, _, member) in enumerate(actions, start=1):
        report["averaged_violation"] = max(
            report["averaged_violation"],
            violation(bar_z, bar_eta, row, matrix, 0),  # type: ignore[arg-type]
        )
        key = "base_violation_in_h" if member else "base_violation_outside_h"
        report[key] = max(report[key], violation(raw_z, raw_eta, row, matrix, 0))  # type: ignore[arg-type]
    start = 1 + len(actions)
    for offset, (index, _) in enumerate(fixed):
        matrix = actions[index][0]
        here = start + 2 * offset
        for name, (vz, veta) in (
            ("averaged_fixed_defect", (bar_z, bar_eta)),
            ("base_fixed_defect", (raw_z, raw_eta)),
        ):
            # Fixed subspace: v_eta M = v_eta at the fixed point (and at its wrapped image).
            mapped = veta[here] @ torch.tensor(matrix, dtype=F64).reshape(d_eta, d_eta)
            scale = torch.cat([vz[here], veta[here]]).norm()
            defect = max(
                float((mapped - veta[here]).norm() / scale),
                float(
                    torch.cat([vz[here + 1] - vz[here], veta[here + 1] - veta[here]]).norm()
                    / scale
                ),
            )
            report[name] = max(report[name], defect)  # type: ignore[call-overload]
    return report


# --------------------------------------------------------------------------------------
# The option and its manifest
# --------------------------------------------------------------------------------------
def test_field_symmetrization_is_a_versioned_option_recorded_in_the_manifest() -> None:
    legacy = CrystalAtlasConfig()
    assert legacy.model.geometry_field_symmetrization == "none"
    assert "geometry_field_symmetrization" not in legacy.to_dict()["model"]
    v3 = replace(legacy, model=replace(legacy.model, geometry_residual_gauge="normalizer-v3"))
    reynolds = replace(v3, model=replace(v3.model, geometry_field_symmetrization="reynolds-v1"))
    assert reynolds.to_dict()["model"]["geometry_field_symmetrization"] == "reynolds-v1"
    assert len({legacy.fingerprint, v3.fingerprint, reynolds.fingerprint}) == 3
    with pytest.raises(DomainError, match="geometry_field_symmetrization"):
        ModelConfig(geometry_field_symmetrization="reynolds")
    with pytest.raises(DomainError, match="normalizer-v2 or normalizer-v3"):
        ModelConfig(geometry_field_symmetrization="reynolds-v1")
    with pytest.raises(DomainError, match="invariant_global"):
        ModelConfig(
            geometry_backbone="equivariant_local",
            geometry_residual_gauge="normalizer-v2",
            geometry_field_symmetrization="reynolds-v1",
        )


def test_checkpoints_under_different_symmetrizations_cannot_be_mixed() -> None:
    averaged, plain = toy_models()
    contract = {"schema": "field-symmetrization-test"}
    manifest = averaged.scientific_manifest(data_contract=contract)
    assert manifest.architecture["model"]["geometry_field_symmetrization"] == "reynolds-v1"
    assert manifest.fingerprint != plain.scientific_manifest(data_contract=contract).fingerprint
    with pytest.raises(DomainError, match="scientific manifest"):
        plain.validate_scientific_manifest(manifest)


# --------------------------------------------------------------------------------------
# The linear quotient
# --------------------------------------------------------------------------------------
def test_tetragonal_axis_map_of_the_review_is_a_class_of_its_own() -> None:
    """P4 (No. 75): W = [[0,1,0],[1,0,0],[0,0,-1]] (review P2 row b) is a proper class."""

    layout = small_models(catalogue(75), gauge="normalizer-v2")[0].layout(general_cover(75))
    quotient = cover_linear_quotient(layout, "normalizer-v2")
    point_group = layout.setting.point_group_rotations
    axis_map = ((0, 1, 0), (1, 0, 0), (0, 0, -1))
    assert quotient.order == 2
    assert set(quotient.linear_classes) == {
        linear_class(IDENTITY, point_group),
        linear_class(axis_map, point_group),
    }
    assert np.array_equal(quotient.matrices[0], np.eye(layout.intrinsic_dimension))
    assert not quotient.shifts[0].any()
    racemic = cover_linear_quotient(layout, "normalizer-v3")
    assert racemic.order == 4  # 4/mmm over 4
    for matrix, inverse in zip(racemic.matrices, racemic.inverses, strict=True):
        assert np.array_equal(matrix @ inverse, np.eye(layout.intrinsic_dimension))


def test_p2_13_toy_quotient_separates_improper_torus_translations() -> None:
    """On 4a, x -> x + 1/4 is improper (a mirror image), x -> x + 1/2 a translation."""

    averaged, _ = toy_models()
    layout = averaged.layout(_toy_cover())
    assert cover_linear_quotient(layout, "normalizer-v2").order == 2
    quotient = cover_linear_quotient(layout, "normalizer-v3")
    assert quotient.order == 4
    actions = {
        (int(matrix[0, 0]), Fraction(float(shift[0])).limit_denominator(8))
        for matrix, shift in zip(quotient.matrices, quotient.shifts, strict=True)
    }
    # one representative per class: identity, inversion, 2-fold, improper translation
    assert len({matrix for matrix, _ in actions}) == 2
    assert any(
        matrix == 1 and shift in (Fraction(1, 4), Fraction(3, 4)) for matrix, shift in actions
    )


# --------------------------------------------------------------------------------------
# Tests 1-3: exact equivariance and fixed subspaces
# --------------------------------------------------------------------------------------
REPRESENTATIVE = [
    # (number, gauge, the base field breaks a class).  On the anchored single orbit of
    # the polar Cm and Pmm2 the second class (the inversion times a mirror of G) acts
    # as a translation, so the base field is exact there and the average changes nothing.
    (2, "normalizer-v3", False),  # P-1: eight inversion centres, translations only
    (4, "normalizer-v2", False),  # P2_1: polar; proper linear part 2 = P_G
    (8, "normalizer-v3", False),  # Cm: centred, conventional cell
    (16, "normalizer-v2", False),  # P222: normalizer linear part 222 = P_G (K = 1)
    (16, "normalizer-v3", True),  # improper classes only
    (25, "normalizer-v3", False),  # Pmm2: polar
    (75, "normalizer-v2", True),  # P4: the review's tetragonal axis map
    (75, "normalizer-v3", True),
    (79, "normalizer-v3", True),  # I4: centred, polar
    (143, "normalizer-v3", True),  # P3: trigonal, eight classes
    (146, "normalizer-v3", True),  # R3: rhombohedral, hexagonal axes
    (168, "normalizer-v2", True),  # P6
    (195, "normalizer-v3", True),  # P23: cubic, improper classes
    (198, "normalizer-v3", True),  # P2_13: the F10 toy group
]


@pytest.mark.parametrize(("number", "gauge", "discriminating"), REPRESENTATIVE)
def test_averaged_field_is_exactly_equivariant_on_representative_settings(
    number: int, gauge: str, discriminating: bool
) -> None:
    report = equivariance_report(number, gauge)
    assert report["averaged_violation"] < BOUND, report
    assert report["averaged_fixed_defect"] < BOUND, report
    # Translations modulo G need no average: the base field is exact on them.
    assert report["base_violation_in_h"] < BOUND, report
    if discriminating:  # the property is not vacuous: the base field breaks it
        assert report["classes"] > 1 and report["base_violation_outside_h"] > 1.0e-6, report
    else:
        assert report["base_violation_outside_h"] < BOUND, report


@pytest.mark.parametrize("number", [79, 146, 198])
def test_primitive_expansion_is_averaged_the_same_way(number: int) -> None:
    report = equivariance_report(number, "normalizer-v3", cell="primitive-v2")
    assert report["averaged_violation"] < BOUND, report
    assert report["averaged_fixed_defect"] < BOUND, report
    assert report["base_violation_in_h"] < BOUND, report


# --------------------------------------------------------------------------------------
# The F10 toy (P2_13 4a carbon) and a second topology (4a carbon + 4a oxygen)
# --------------------------------------------------------------------------------------
def toy_models(gauge: str = "normalizer-v3") -> tuple[CrystalAtlasModel, CrystalAtlasModel]:
    import test_flow_oracle_learned as toy_module

    base = toy_module._model()

    def build(symmetrization: str) -> CrystalAtlasModel:
        config = replace(
            base.scientific_config,
            model=replace(
                base.scientific_config.model,
                geometry_residual_gauge=gauge,
                geometry_field_symmetrization=symmetrization,
            ),
        )
        torch.manual_seed(0)
        return CrystalAtlasModel(config, catalogue=base.catalogue).double()

    averaged, plain = build("reynolds-v1"), build("none")
    plain.load_state_dict(averaged.state_dict())
    return averaged, plain


def _toy_cover() -> ContinuousCover:
    return ContinuousCover(
        nu=4,
        space_group="P2_13",
        composition=Composition(((6, 1),)),
        orbits=(OrbitType("4a", 6),),
    )


def _records(model: CrystalAtlasModel):  # type: ignore[no-untyped-def]
    """Two P2_13 topologies: 4a C (three records) and 4a C + 4a O (two records)."""

    one = [
        CrystalScaffold.from_mapping(
            nu=4,
            space_group="P2_13",
            reduced_composition={6: 1},
            orbits=(OrbitAssignment("4a", 6, (x,)),),
        )
        for x in (Fraction(3, 25), Fraction(3, 10), Fraction(41, 100))
    ]
    two = [
        CrystalScaffold.from_mapping(
            nu=4,
            space_group="P2_13",
            reduced_composition={6: 1, 8: 1},
            orbits=(OrbitAssignment("4a", 6, (x1,)), OrbitAssignment("4a", 8, (x2,))),
        )
        for x1, x2 in (
            (Fraction(11, 100), Fraction(63, 100)),
            (Fraction(29, 100), Fraction(7, 50)),
        )
    ]
    scaffolds = one + two
    metrics = []
    for scaffold, z in zip(scaffolds, (-0.3, 0.5, 1.2, -0.4, 0.35), strict=True):
        layout = model.layout(ContinuousCover.from_exact_scaffold(scaffold))
        metrics.append(np.asarray(layout.chart.decode_latent([z])))
    return scaffolds, metrics


def _averaged_at(generator: LearnedCrystalGenerator, cover, time, z, eta):  # type: ignore[no-untyped-def]
    layout = generator.model.layout(cover)
    velocity = generator._single_cover_velocity(
        cover, generator._bridge(layout, CPU, F64), CPU, F64
    )
    with torch.no_grad():
        return _pair(velocity(time, z, eta))


def test_toy_base_field_breaks_improper_maps_and_the_average_restores_them() -> None:
    averaged, plain = toy_models()
    reynolds = LearnedCrystalGenerator(averaged, allow_untrained=True)
    unaveraged = LearnedCrystalGenerator(plain, allow_untrained=True)
    cover = _toy_cover()
    g = torch.Generator().manual_seed(3)
    z = torch.randn(6, 1, generator=g, dtype=F64)
    eta = torch.rand(6, 1, generator=g, dtype=F64)
    time = torch.tensor(0.4, dtype=F64)
    group = cover_residual_gauge(averaged.layout(cover), improper=True).all_eta_actions()
    assert len(group) == 8
    for generator, exact_everywhere in ((reynolds, True), (unaveraged, False)):
        vz, veta = _averaged_at(generator, cover, time, z, eta)
        for matrix, shift in group:
            m = torch.as_tensor(matrix, dtype=F64)
            moved_z, moved_eta = _averaged_at(
                generator, cover, time, z, eta @ m + torch.as_tensor(shift, dtype=F64)
            )
            error = float(
                torch.cat([(moved_z - vz).ravel(), (moved_eta - veta @ m).ravel()]).norm()
                / torch.cat([vz.ravel(), veta.ravel()]).norm()
            )
            translation = float(matrix[0, 0]) == 1.0 and abs(float(shift[0]) - 0.5) < 1e-12
            identity = float(matrix[0, 0]) == 1.0 and abs(float(shift[0])) < 1e-12
            if exact_everywhere or translation or identity:
                assert error < BOUND, (matrix, shift, error)
            else:
                assert error > 1.0e-6, (matrix, shift, error)


def test_toy_field_vanishes_at_a_point_fixed_by_a_reflection() -> None:
    """x* = 1/8 is fixed by x -> 1/4 - x (D = -1), so v_eta(x*) must be 0."""

    averaged, plain = toy_models()
    z = torch.tensor([[-0.5], [0.4], [1.2]], dtype=F64)
    eta = torch.full((3, 1), 0.125, dtype=F64)
    time = torch.tensor(0.6, dtype=F64)
    vz, veta = _averaged_at(
        LearnedCrystalGenerator(averaged, allow_untrained=True), _toy_cover(), time, z, eta
    )
    _, base = _averaged_at(
        LearnedCrystalGenerator(plain, allow_untrained=True), _toy_cover(), time, z, eta
    )
    scale = torch.cat([vz.ravel(), veta.ravel()]).norm()
    assert float(veta.abs().max() / scale) < BOUND
    assert float(base.abs().max()) > 1.0e-6


# --------------------------------------------------------------------------------------
# Test 4: every evaluation path uses the averaged field
# --------------------------------------------------------------------------------------
def test_cfm_objectives_regress_the_averaged_field() -> None:
    averaged, _ = toy_models()
    generator = LearnedCrystalGenerator(averaged, allow_untrained=True)
    scaffolds, metrics = _records(averaged)
    g = torch.Generator().manual_seed(9)
    single = generator.geometry_cfm_objective(
        scaffolds[0],
        metrics[0],
        time=torch.tensor(0.3, dtype=F64),
        sigma_z=0.25,
        sigma_eta=0.125,
        generator=g,
    )
    batch = generator.geometry_cfm_objective_batch(
        tuple(scaffolds[:3]),
        tuple(metrics[:3]),
        time=torch.tensor([0.2, 0.5, 0.8], dtype=F64),
        sigma_z=0.25,
        sigma_eta=0.125,
        generator=g,
    )
    padded = generator.geometry_cfm_objective_padded(
        tuple(scaffolds),
        tuple(metrics),
        time=torch.tensor([0.2, 0.5, 0.8, 0.3, 0.6], dtype=F64),
        sigma_z=0.25,
        sigma_eta=0.125,
        generator=g,
    )
    covers = [ContinuousCover.from_exact_scaffold(item) for item in scaffolds]
    cases = [
        (
            covers[0],
            0.3,
            single.path.state.z[None],
            single.path.state.eta[None],
            single.prediction.z[None],
            single.prediction.eta[None],
        )
    ]
    for row, time in enumerate((0.2, 0.5, 0.8)):
        cases.append(
            (
                covers[row],
                time,
                batch.path.state.z[row : row + 1],
                batch.path.state.eta[row : row + 1],
                batch.prediction.z[row : row + 1],
                batch.prediction.eta[row : row + 1],
            )
        )
    for row, (path, time) in enumerate(
        zip(padded.paths, (0.2, 0.5, 0.8, 0.3, 0.6), strict=True)
    ):
        d, e = path.state.z.numel(), path.state.eta.numel()
        cases.append(
            (
                covers[row],
                time,
                path.state.z[None],
                path.state.eta[None],
                padded.prediction.z[row : row + 1, :d],
                padded.prediction.eta[row : row + 1, :e],
            )
        )
    for cover, time, z, eta, pred_z, pred_eta in cases:
        vz, veta = _averaged_at(generator, cover, torch.tensor(time, dtype=F64), z, eta)
        assert torch.allclose(pred_z.detach(), vz, atol=1e-12, rtol=1e-11)
        assert torch.allclose(pred_eta.detach(), veta, atol=1e-12, rtol=1e-11)
    # The padded tail of the second topology's lattice/torus slots stays exactly zero.
    assert torch.equal(
        padded.prediction.eta[:3, 1:], torch.zeros_like(padded.prediction.eta[:3, 1:])
    )


def test_samplers_integrate_the_averaged_field() -> None:
    averaged, plain = toy_models()
    scaffolds, _ = _records(averaged)
    covers = (
        ContinuousCover.from_exact_scaffold(scaffolds[0]),
        ContinuousCover.from_exact_scaffold(scaffolds[3]),
        ContinuousCover.from_exact_scaffold(scaffolds[1]),
    )
    results = {}
    for name, model in (("reynolds", averaged), ("none", plain)):
        generator = LearnedCrystalGenerator(model, allow_untrained=True)
        generator.sampling_ode_steps = 8
        with torch.no_grad():
            bucket = [
                generator._integrate_geometry_batch(
                    (cover,), (generator._torch_generator(seed, CPU),)
                )[0]
                for cover, seed in zip(covers, (11, 12, 13), strict=True)
            ]
            mixed = generator._integrate_mixed_chunk(
                covers, tuple(generator._torch_generator(seed, CPU) for seed in (11, 12, 13))
            )
        results[name] = bucket
        for left, right in zip(bucket, mixed, strict=True):
            np.testing.assert_allclose(left.lattice_latent, right.lattice_latent, atol=1e-9)
            np.testing.assert_allclose(
                left.intrinsic_coordinates, right.intrinsic_coordinates, atol=1e-9
            )
    # Same weights and draws: the average changes the trajectories.
    assert (
        max(
            float(np.abs(a.intrinsic_coordinates - b.intrinsic_coordinates).max())
            for a, b in zip(results["reynolds"], results["none"], strict=True)
        )
        > 1.0e-6
    )


def test_averaged_flow_commutes_with_the_residual_group() -> None:
    """Theorem 2.7 for the discrete RK4 map: Phi(gamma q0) = gamma Phi(q0) (mod Z^d)."""

    averaged, plain = toy_models()
    cover = _toy_cover()
    g = torch.Generator().manual_seed(5)
    z0 = torch.randn(4, 1, generator=g, dtype=F64)
    eta0 = torch.rand(4, 1, generator=g, dtype=F64)
    group = cover_residual_gauge(averaged.layout(cover), improper=True).all_eta_actions()
    worst = {}
    for name, model in (("reynolds", averaged), ("none", plain)):
        generator = LearnedCrystalGenerator(model, allow_untrained=True)
        layout = model.layout(cover)
        bridge = generator._bridge(layout, CPU, F64)
        velocity = generator._batched_velocity((cover,) * 4, (bridge,) * 4, CPU, F64)
        period = bridge.period_basis.to(dtype=F64)
        with torch.no_grad():
            final = integrate_with_endpoint_estimate(
                velocity, FlowState(z0, eta0), period, num_steps=8
            )
            errors = []
            for matrix, shift in group:
                m = torch.as_tensor(matrix, dtype=F64)
                t = torch.as_tensor(shift, dtype=F64)
                moved = integrate_with_endpoint_estimate(
                    velocity, FlowState(z0, eta0 @ m + t), period, num_steps=8
                )
                image = final.eta @ m + t
                gap = (moved.eta - image) - torch.round(moved.eta - image)
                errors.append(
                    max(float(gap.abs().max()), float((moved.z - final.z).abs().max()))
                )
        worst[name] = max(errors)
    assert worst["reynolds"] < 1.0e-12, worst
    assert worst["none"] > 1.0e-6, worst


def test_likelihood_of_the_averaged_field_is_invariant() -> None:
    averaged, plain = toy_models()
    cover = _toy_cover()
    group = cover_residual_gauge(averaged.layout(cover), improper=True).all_eta_actions()
    z, x = np.asarray([0.3]), np.asarray([0.21])
    geometries = [
        ContinuousGeometry(z, np.mod(x @ matrix + shift, 1.0)) for matrix, shift in group
    ]
    spread = {}
    for name, model in (("reynolds", averaged), ("none", plain)):
        generator = LearnedCrystalGenerator(model, allow_untrained=True)
        values = generator.geometry_log_density(cover, geometries, num_steps=4)
        loop = generator.geometry_log_density(
            cover, geometries[:2], num_steps=4, divergence="exact-loop"
        )
        np.testing.assert_allclose(loop, values[:2], atol=1e-10)
        spread[name] = float(values.max() - values.min())
    assert spread["reynolds"] < 1.0e-10, spread
    assert spread["none"] > 1.0e-6, spread


def test_f10_harness_evaluates_the_averaged_field() -> None:
    from crystalatlas.flow_oracle_learned import LearnedToyField

    averaged, _ = toy_models()
    cover = _toy_cover()
    g = torch.Generator().manual_seed(7)
    z = torch.randn(5, 1, generator=g, dtype=F64)
    eta = torch.rand(5, 1, generator=g, dtype=F64)
    time = torch.tensor(0.45, dtype=F64)
    with torch.no_grad():
        harness = LearnedToyField(averaged, cover)(time, z, eta)
    vz, veta = _averaged_at(
        LearnedCrystalGenerator(averaged, allow_untrained=True), cover, time, z, eta
    )
    assert torch.allclose(harness.z, vz, atol=1e-13, rtol=1e-12)
    assert torch.allclose(harness.eta, veta, atol=1e-13, rtol=1e-12)


def test_capacity_counts_the_reynolds_rows() -> None:
    averaged, plain = small_models(catalogue(75), gauge="normalizer-v3")
    cover = general_cover(75)
    capacities = []
    for model in (averaged, plain):
        generator = LearnedCrystalGenerator(model, allow_untrained=True)
        bridge = generator._bridge(model.layout(cover), CPU, F64)
        capacities.append(generator._candidate_capacity(bridge, F64))
    order = cover_linear_quotient(averaged.layout(cover), "normalizer-v3").order
    assert capacities[0] == capacities[1] // order


# --------------------------------------------------------------------------------------
# Test 5: the default is the legacy code path
# --------------------------------------------------------------------------------------
def test_default_never_builds_a_quotient(monkeypatch: pytest.MonkeyPatch) -> None:
    import crystalatlas.flow_oracle_learned as harness
    import crystalatlas.learned as learned

    def refuse(*args: object, **kwargs: object) -> None:
        raise AssertionError("the default field must not build a Reynolds quotient")

    monkeypatch.setattr(learned, "cover_linear_quotient", refuse)
    monkeypatch.setattr(harness, "cover_linear_quotient", refuse)
    _, plain = toy_models()
    generator = LearnedCrystalGenerator(plain, allow_untrained=True)
    generator.sampling_ode_steps = 2
    scaffolds, metrics = _records(plain)
    g = torch.Generator().manual_seed(1)
    generator.geometry_cfm_objective(
        scaffolds[0],
        metrics[0],
        time=torch.tensor(0.3, dtype=F64),
        sigma_z=0.25,
        sigma_eta=0.125,
        generator=g,
    )
    generator.geometry_cfm_objective_batch(
        tuple(scaffolds[:2]),
        tuple(metrics[:2]),
        time=torch.tensor([0.2, 0.5], dtype=F64),
        sigma_z=0.25,
        sigma_eta=0.125,
        generator=g,
    )
    generator.geometry_cfm_objective_padded(
        tuple(scaffolds[2:]),
        tuple(metrics[2:]),
        time=torch.tensor([0.2, 0.5, 0.7], dtype=F64),
        sigma_z=0.25,
        sigma_eta=0.125,
        generator=g,
    )
    covers = tuple(ContinuousCover.from_exact_scaffold(item) for item in scaffolds[2:4])
    with torch.no_grad():
        generator._integrate_geometry_batch(covers[:1], (generator._torch_generator(1, CPU),))
        generator._integrate_mixed_chunk(
            covers, tuple(generator._torch_generator(seed, CPU) for seed in (1, 2))
        )
    generator.geometry_log_density(
        covers[0], [ContinuousGeometry(np.asarray([0.1]), np.asarray([0.3]))], num_steps=2
    )
    harness.LearnedToyField(plain, covers[0])(
        torch.tensor(0.5, dtype=F64), torch.zeros(1, 1, dtype=F64), torch.zeros(1, 1, dtype=F64)
    )
