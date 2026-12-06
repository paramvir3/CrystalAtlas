"""Class-canonical cover labels (review 2026-11-20, C1 Fix A): exact properties.

For random exact scaffolds in settings of every crystal family, every member of
the scaffold's proper-normalizer class is presented as a record (the scaffold
moved by each normalizer coset, and again with a continuous-origin shift), and
every presentation must canonicalize to one scaffold whose table is the class
minimum.  Each canonicalization is checked to be the exact image of its input
under a proper normalizer element that preserves every metric of the family,
the result is checked against a brute-force reference of the selection rule
and, for one scaffold per setting, against the physical matcher on a generic
metric.  Idempotence and the default policy are checked too.
"""

from __future__ import annotations

import math
import random
from collections import Counter
from fractions import Fraction

import numpy as np
import pytest

from crystalatlas.algebra import AffineOperation
from crystalatlas.cover import canonical_rows
from crystalatlas.cover_classes import (
    canonical_table,
    coset_row_actions,
    cover_table,
    equivalent_covers,
    equivalent_tables,
    row_permutations,
    table_from_orbits,
    table_image,
)
from crystalatlas.cover_labels import (
    CLASS_CANONICAL_V1,
    COVER_LABEL_POLICIES,
    DEFAULT_COVER_LABEL_POLICY,
    class_canonical_cover,
    class_canonical_scaffold,
    coloured_motif,
    map_scaffold,
    metric_family_preserved,
    orbit_parameter,
    require_cover_label_policy,
)
from crystalatlas.decoder import CrystalScaffold, OrbitAssignment
from crystalatlas.errors import DomainError, InvariantViolation
from crystalatlas.full_catalogue import build_space_group_setting
from crystalatlas.geometry import ContinuousCover
from crystalatlas.normalizer import free_origin_axes, normalizes
from crystalatlas.physical_matching import encode_physical_structure, physical_structure_match
from crystalatlas.standardization import _species_key, canonicalize_exact_origin

# Settings of every crystal family, most with a normalizer that moves rows, and
# polar settings (P1, P2_1, Pm, Pmm2, P4mm, R3m, P6_3mc, ...) for the continuous
# origin.  The whole file runs in about three minutes on one core.
NUMBERS = (
    1,
    2,
    3,
    4,
    5,
    6,
    8,
    9,
    10,
    11,
    12,
    13,
    14,
    15,
    19,
    25,
    31,
    33,
    36,
    38,
    44,
    47,
    51,
    55,
    58,
    59,
    62,
    63,
    64,
    65,
    69,
    71,
    72,
    74,
    87,
    99,
    107,
    113,
    115,
    119,
    122,
    123,
    127,
    129,
    136,
    139,
    140,
    141,
    146,
    147,
    148,
    156,
    160,
    162,
    164,
    166,
    167,
    176,
    186,
    187,
    189,
    191,
    193,
    194,
    198,
    200,
    205,
    215,
    216,
    221,
    223,
    225,
    227,
    229,
)
SPECIES = (8, 12, 26)
PRIMES = (1009, 1013, 1019)
MAX_MULTIPLICITY = 16
STATS: Counter[str] = Counter()


def _table(setting, scaffold: CrystalScaffold):  # type: ignore[no-untyped-def]
    return table_from_orbits(
        setting, ((orbit.wyckoff_label, int(orbit.species)) for orbit in scaffold.orbits)
    )


def _scaffold(setting, orbits: list[OrbitAssignment]) -> CrystalScaffold:  # type: ignore[no-untyped-def]
    counts: Counter[int] = Counter()
    for orbit in orbits:
        counts[int(orbit.species)] += setting.wyckoff(orbit.wyckoff_label).multiplicity
    nu = math.gcd(*counts.values())
    return CrystalScaffold.from_mapping(
        nu=nu,
        space_group=setting.key,
        reduced_composition={z: count // nu for z, count in counts.items()},
        orbits=orbits,
    )


def _random_scaffold(setting, rng: random.Random) -> CrystalScaffold | None:  # type: ignore[no-untyped-def]
    """Two or three generic orbits, the first in a row the normalizer moves (if any)."""

    specs = [spec for spec in canonical_rows(setting) if spec.multiplicity <= MAX_MULTIPLICITY]
    rank = {spec.label: index for index, spec in enumerate(canonical_rows(setting))}
    moved = {
        i
        for permutation in row_permutations(setting)
        for i, j in enumerate(permutation)
        if i != j
    }
    first = [spec for spec in specs if rank[spec.label] in moved] or specs
    for _ in range(50):
        chosen = [rng.choice(first)] + [rng.choice(specs) for _ in range(rng.randint(1, 2))]
        fixed = [spec.label for spec in chosen if spec.free_dimension == 0]
        if len(fixed) != len(set(fixed)):
            continue
        orbits = [
            OrbitAssignment(
                spec.label,
                rng.choice(SPECIES),
                tuple(Fraction(rng.randrange(1, p), p) for p in PRIMES[: spec.free_dimension]),
            )
            for spec in chosen
        ]
        scaffold = _scaffold(setting, orbits)
        try:
            motif = coloured_motif(scaffold, setting)
        except InvariantViolation:
            continue
        points = [point for point, _ in motif.elements()]
        if len(set(points)) == len(points):
            return scaffold
    return None


def _assert_exact_image(setting, source: CrystalScaffold, relabeling) -> None:  # type: ignore[no-untyped-def]
    operation = relabeling.operation
    rotation = operation.rotation
    determinant = (
        rotation[0][0] * (rotation[1][1] * rotation[2][2] - rotation[1][2] * rotation[2][1])
        - rotation[0][1] * (rotation[1][0] * rotation[2][2] - rotation[1][2] * rotation[2][0])
        + rotation[0][2] * (rotation[1][0] * rotation[2][1] - rotation[1][1] * rotation[2][0])
    )
    assert determinant == 1
    assert normalizes(setting, operation)
    assert metric_family_preserved(setting, rotation)
    image = Counter(
        (operation.apply_exact(point), z)
        for point, z in coloured_motif(source, setting).elements()
    )
    assert coloured_motif(relabeling.scaffold, setting) == image
    assert _table(setting, relabeling.scaffold) == relabeling.table


def _reference_motif(setting, scaffold: CrystalScaffold) -> Counter:  # type: ignore[type-arg,no-untyped-def]
    """Brute force: least anchored motif over every coset that reaches the class minimum."""

    table = _table(setting, scaffold)
    target = min(table_image(permutation, table) for permutation in row_permutations(setting))
    motif = list(coloured_motif(scaffold, setting).elements())
    best = None
    for operation, permutation in coset_row_actions(setting):
        if table_image(permutation, table) != target:
            continue
        moved = canonicalize_exact_origin(
            [operation.apply_exact(point) for point, _ in motif],
            [z for _, z in motif],
            free_axes=free_origin_axes(setting),
        )
        key = tuple(
            (_species_key(z), point)
            for point, z in zip(moved.fractional_positions, moved.species, strict=True)
        )
        if best is None or key < best:
            best = key
    assert best is not None
    return Counter((point, int(z[1])) for z, point in best)


def _generic_lattice(setting, rng: random.Random) -> np.ndarray:  # type: ignore[no-untyped-def]
    """Rows of a lattice whose metric is a generic invariant metric of the setting."""

    seed = np.asarray([[rng.uniform(-0.3, 0.3) for _ in range(3)] for _ in range(3)])
    start = seed @ seed.T + np.diag([rng.uniform(9.0, 16.0) for _ in range(3)])
    rotations = [
        np.asarray(rotation, dtype=float) for rotation in setting.point_group_rotations
    ]
    metric = sum(rotation @ start @ rotation.T for rotation in rotations) / len(rotations)
    return np.linalg.cholesky(metric)


def _physical(setting, scaffold: CrystalScaffold, lattice: np.ndarray) -> bytes:  # type: ignore[no-untyped-def]
    motif = list(coloured_motif(scaffold, setting).elements())
    positions = np.asarray([[float(value) for value in point] for point, _ in motif])
    return encode_physical_structure(lattice, positions, [z for _, z in motif])


@pytest.fixture(scope="module")
def settings():  # type: ignore[no-untyped-def]
    return {number: build_space_group_setting(number) for number in NUMBERS}


@pytest.mark.parametrize("number", NUMBERS)
def test_every_class_member_canonicalizes_to_one_record(settings, number: int) -> None:  # type: ignore[no-untyped-def]
    setting = settings[number]
    rng = random.Random(1000 + number)
    axes = free_origin_axes(setting)
    actions = coset_row_actions(setting)
    scaffolds = [item for item in (_random_scaffold(setting, rng) for _ in range(3)) if item]
    assert scaffolds
    physically_checked = False
    for scaffold in scaffolds:
        table = _table(setting, scaffold)
        canonical = class_canonical_scaffold(scaffold, setting)
        assert canonical.table == canonical_table(setting, table)
        assert canonical.class_size == len(equivalent_tables(setting, table))
        _assert_exact_image(setting, scaffold, canonical)
        assert coloured_motif(canonical.scaffold, setting) == _reference_motif(
            setting, scaffold
        )
        presented = set()
        for operation, permutation in actions:
            shifts = [(Fraction(0),) * 3]
            if axes:
                shifts.append(
                    tuple(
                        Fraction(rng.randrange(1, 997), 997) if axis in axes else Fraction(0)
                        for axis in range(3)
                    )
                )
            for shift in shifts:
                moved = AffineOperation(
                    operation.rotation,
                    tuple(t + s for t, s in zip(operation.translation, shift, strict=True)),
                )
                member = map_scaffold(scaffold, setting, moved, permutation)
                assert _table(setting, member) == table_image(permutation, table)
                presented.add(_table(setting, member))
                relabeled = class_canonical_scaffold(member, setting)
                assert relabeled.scaffold == canonical.scaffold
                _assert_exact_image(setting, member, relabeled)
                STATS["presentations"] += 1
        assert presented == set(equivalent_tables(setting, table))
        again = class_canonical_scaffold(canonical.scaffold, setting)
        assert again.scaffold == canonical.scaffold
        STATS["scaffolds"] += 1
        STATS[f"class size {canonical.class_size}"] += 1
        STATS["nontrivial classes"] += canonical.class_size > 1
        STATS["relabeled"] += canonical.source_table != canonical.table
        if not physically_checked:
            lattice = _generic_lattice(setting, rng)
            try:
                source = _physical(setting, scaffold, lattice)
            except (DomainError, InvariantViolation):
                # A random motif with two sites of one species within the
                # encoder's reduction tolerance has no payload; try the next one.
                continue
            assert physical_structure_match(
                source, _physical(setting, canonical.scaffold, lattice)
            )
            physically_checked = True
            STATS["physical matches"] += 1
    STATS["settings"] += 1
    if any(
        permutation != tuple(sorted(permutation)) for permutation in row_permutations(setting)
    ):
        STATS["settings whose normalizer moves rows"] += 1
        # The first orbit sits in a moved row, so some scaffold has a nontrivial class.
        assert any(
            len(equivalent_tables(setting, _table(setting, item))) > 1 for item in scaffolds
        )
        STATS["settings with a nontrivial class"] += 1


def test_coverage_counts() -> None:
    """Runs last in this file; prints the counts for the design note."""

    if STATS["settings"] < len(NUMBERS):
        pytest.skip("run the whole file to count the coverage")
    print("\ncover label coverage:", dict(sorted(STATS.items())))
    assert (
        STATS["settings with a nontrivial class"]
        == STATS["settings whose normalizer moves rows"]
    )
    assert STATS["nontrivial classes"] >= STATS["scaffolds"] // 2
    assert STATS["physical matches"] >= len(NUMBERS) - 5


def test_rock_salt_and_p_minus_one_examples() -> None:
    fm3m = build_space_group_setting(225)
    swapped = _scaffold(fm3m, [OrbitAssignment("4b", 11, ()), OrbitAssignment("4a", 17, ())])
    result = class_canonical_scaffold(swapped, fm3m)
    assert [(o.wyckoff_label, o.species) for o in result.scaffold.orbits] == [
        ("4a", 11),
        ("4b", 17),
    ]
    assert result.operation.rotation == ((1, 0, 0), (0, 1, 0), (0, 0, 1))
    assert result.operation.translation in {
        (Fraction(1, 2), Fraction(0), Fraction(0)),
        (Fraction(0), Fraction(1, 2), Fraction(0)),
        (Fraction(0), Fraction(0), Fraction(1, 2)),
        (Fraction(1, 2), Fraction(1, 2), Fraction(1, 2)),
    }
    p1bar = build_space_group_setting(2)
    general = (Fraction(13, 101), Fraction(29, 103), Fraction(47, 107))
    off_centre = _scaffold(
        p1bar, [OrbitAssignment("1c", 8, ()), OrbitAssignment("2i", 12, general)]
    )
    result = class_canonical_scaffold(off_centre, p1bar)
    assert result.class_size == 8 and result.candidates == 1
    assert [o.wyckoff_label for o in result.scaffold.orbits] == ["1a", "2i"]


def test_orbit_parameter_is_the_least_exact_chart_parameter() -> None:
    pm3m = build_space_group_setting(221)
    row = pm3m.wyckoff("6e")  # chart (x, 0, 0); the orbit also holds (-x, 0, 0)
    assert row.coordinate_matrix == ((1, 0, 0),) and not any(row.representative_offset)
    for numerator in range(1, 7):
        value = Fraction(numerator, 7)
        points = frozenset(row.expand_exact((value,)))
        assert orbit_parameter(row, points) == (min(value, 1 - value),)
    assert frozenset(row.expand_exact((Fraction(4, 7),))) == frozenset(
        row.expand_exact((Fraction(3, 7),))
    )
    with pytest.raises(InvariantViolation):
        orbit_parameter(row, frozenset(list(points)[:-1]))
    with pytest.raises(InvariantViolation):
        orbit_parameter(pm3m.wyckoff("8g"), points)


def test_metric_family_and_improper_elements_are_refused() -> None:
    pmmm = build_space_group_setting(47)
    assert metric_family_preserved(pmmm, ((1, 0, 0), (0, -1, 0), (0, 0, -1)))
    assert not metric_family_preserved(pmmm, ((0, 1, 0), (1, 0, 0), (0, 0, -1)))  # a <-> b
    p4mm = build_space_group_setting(99)
    assert metric_family_preserved(p4mm, ((0, 1, 0), (1, 0, 0), (0, 0, -1)))


def test_sampling_map_matches_the_class_minimum() -> None:
    pm3m = build_space_group_setting(221)
    from crystalatlas.composition import Composition
    from crystalatlas.geometry import OrbitType

    cover = ContinuousCover(
        1, pm3m.key, Composition(((17, 1), (55, 1))), (OrbitType("1b", 55), OrbitType("1a", 17))
    )
    canonical = class_canonical_cover(pm3m, cover)
    assert canonical == equivalent_covers(pm3m, cover)[0]
    assert cover_table(pm3m, canonical) == canonical_table(pm3m, cover_table(pm3m, cover))
    assert class_canonical_cover(pm3m, canonical) == canonical


def test_policy_names_are_validated() -> None:
    assert DEFAULT_COVER_LABEL_POLICY == "origin-rule-v1"
    assert COVER_LABEL_POLICIES == ("origin-rule-v1", CLASS_CANONICAL_V1)
    for name in COVER_LABEL_POLICIES:
        assert require_cover_label_policy(name) == name
    for bad in ("class-canonical", None, 1):
        with pytest.raises(DomainError, match="cover label policy"):
            require_cover_label_policy(bad)


def test_default_builder_identity_is_unchanged_and_the_option_is_bound() -> None:
    from crystalatlas.catalogue import MINIMAL_CATALOGUE
    from crystalatlas.config import DomainConfig
    from crystalatlas.dataset_builder import CatalogueDatasetTargetBuilder
    from crystalatlas.ingestion import CatalogueTargetAssigner
    from crystalatlas.standardization import SpglibPolicy, SpglibStandardizer

    assigner = object.__new__(CatalogueTargetAssigner)
    assigner.catalogue = MINIMAL_CATALOGUE
    assigner.hall_map_fingerprint = "a" * 64
    assigner.rational_decimals = 12
    assigner.roundtrip_tolerance = 2.0e-8
    assigner.merge_quantization_equivalent_orbits = False
    parts = (SpglibStandardizer({1: 1}, SpglibPolicy()), assigner, DomainConfig())
    legacy = CatalogueDatasetTargetBuilder(*parts)
    explicit = CatalogueDatasetTargetBuilder(*parts, cover_label_policy="origin-rule-v1")
    canonical = CatalogueDatasetTargetBuilder(*parts, cover_label_policy=CLASS_CANONICAL_V1)
    assert legacy.cover_label_policy == DEFAULT_COVER_LABEL_POLICY
    assert legacy.builder_fingerprint == explicit.builder_fingerprint
    assert canonical.builder_fingerprint != legacy.builder_fingerprint
    with pytest.raises(DomainError, match="cover label policy"):
        CatalogueDatasetTargetBuilder(*parts, cover_label_policy="class-canonical")
