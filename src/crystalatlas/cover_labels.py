"""Opt-in cover label policies (review 2026-11-20, C1, Fix A).

A table ``alpha`` of a pinned setting ``G`` and its images ``n . alpha`` under
the proper Euclidean normalizer ``N+(G)`` decode to properly congruent crystals
(:mod:`crystalatlas.cover_classes`), so the physical label is the class
``[alpha] = N+(G) . alpha``.  Which member a record or a sample carries is a
*label policy*:

``origin-rule-v1`` (the default)
    The member the standardizer's lexicographic origin rule picks
    (``standardization._canonicalize_float_origin``), which reads atomic
    positions.  Records and samples are unchanged, bit for bit.
``class-canonical-v1``
    The class minimum ``alpha_bar = min [alpha]`` in tuple order
    (:func:`crystalatlas.cover_classes.canonical_table`), a function of the
    class alone.

Conventions are those of :meth:`AffineOperation.apply_exact`: an operation
``m = (W, w)`` maps fractional row vectors ``x -> x W + w``; Cartesian
coordinates are ``x L`` for a lattice ``L`` with row vectors, and the metric is
``M = L L^T``.

Record canonicalization (:func:`class_canonical_scaffold`).  Let ``X`` be the
exact coloured motif of a scaffold (every orbit expanded, coordinates modulo
one) and ``S = {n : n . alpha = alpha_bar}`` the representatives of
``N+(G)`` modulo ``G`` and the continuous origin translations
(:func:`crystalatlas.cover_classes.coset_row_actions`) that carry its table to
the class minimum.  ``S`` is not empty, and two of its members differ by an
element of the stabilizer of ``alpha_bar``.  For every ``n`` in ``S`` the
image ``n(X)`` is anchored on the continuous origin axes by the exact origin
rule (:func:`crystalatlas.standardization.canonicalize_exact_origin`: each atom
of the least species is tried as the origin of those axes and the sorted
coloured motif least in lexicographic order wins), and the candidate whose
anchored motif is least wins; that is the origin rule restricted to ``S``.
With ``n = (W, w)`` the winner's proper coset member (``n g`` for an improper
``g`` in ``G`` when the representative is improper; both map every orbit
alike) and ``s`` the anchor shift, the applied map is

    m = (W, w - s),        x -> x W + w - s   (mod 1),

and every orbit's parameter is recovered exactly in its image row: the least
``p`` in ``[0, 1)^d`` whose orbit is the image orbit (:func:`orbit_parameter`,
the rule of ingestion's orbit inversion without floats).  The metric is not
changed: ``W M W^T = M`` holds exactly for every metric of the setting's family,
because it holds on an exact basis of the invariant metrics
(:func:`metric_family_preserved`); with ``det W = 1`` the Cartesian map
``x L -> x L Q + w L``, ``Q = L^-1 W L``, is a proper rotation.

Uniqueness.  If ``X' = k(X)`` for ``k`` in ``N+(G)`` (continuous translations
included), the table of ``X'`` lies in the same class, ``S(X') = S(X) k^-1``
modulo ``G`` and the continuous translations, and ``G`` fixes a crystal as a
point set.  So both presentations have the same candidate motifs up to
continuous origin translations, which the anchor rule removes exactly, the
same least motif, and the same recovered parameters.  The canonical record is
a function of the ``N+(G)``-orbit of the presentation, and its label of the
class.  Applying the rule twice changes nothing.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from itertools import product

from .algebra import AffineOperation, FractionVector
from .catalogue import SpaceGroupSetting
from .cover import canonical_rows
from .cover_classes import (
    CoverTable,
    RowPermutation,
    canonical_table,
    coset_row_actions,
    cover_table,
    cover_with_table,
    table_from_orbits,
    table_image,
)
from .decoder import CrystalScaffold, OrbitAssignment
from .errors import DomainError, InvariantViolation
from .geometry import ContinuousCover
from .normalizer import compose, free_origin_axes, invariant_metric_basis, normalizes
from .standardization import _species_key, canonicalize_exact_origin
from .wyckoff import WyckoffPosition

ORIGIN_RULE_V1 = "origin-rule-v1"
CLASS_CANONICAL_V1 = "class-canonical-v1"
COVER_LABEL_POLICIES = (ORIGIN_RULE_V1, CLASS_CANONICAL_V1)
DEFAULT_COVER_LABEL_POLICY = ORIGIN_RULE_V1

ColouredPoint = tuple[FractionVector, int]


def require_cover_label_policy(policy: object) -> str:
    """Return ``policy`` if it names a registered label policy."""

    if not isinstance(policy, str) or policy not in COVER_LABEL_POLICIES:
        raise DomainError(
            "cover label policy must be one of " + ", ".join(COVER_LABEL_POLICIES)
        )
    return policy


@dataclass(frozen=True, slots=True)
class ScaffoldRelabeling:
    """One scaffold moved onto its class-canonical member, with the exact map used."""

    scaffold: CrystalScaffold
    """The canonical scaffold, orbits in canonical row order."""
    operation: AffineOperation
    """``m = (W, w)`` with ``x -> x W + w``: the canonical motif is ``m(X)``."""
    source_table: CoverTable
    table: CoverTable
    """The class minimum; the canonical scaffold's table."""
    candidates: int
    """Normalizer cosets that carry the source table to ``table`` (the stabilizer's order)."""
    class_size: int


def _determinant(matrix: Sequence[Sequence[int]]) -> int:
    return (
        matrix[0][0] * (matrix[1][1] * matrix[2][2] - matrix[1][2] * matrix[2][1])
        - matrix[0][1] * (matrix[1][0] * matrix[2][2] - matrix[1][2] * matrix[2][0])
        + matrix[0][2] * (matrix[1][0] * matrix[2][1] - matrix[1][1] * matrix[2][0])
    )


def metric_family_preserved(
    setting: SpaceGroupSetting, rotation: Sequence[Sequence[int]]
) -> bool:
    """Exactly: ``W M W^T = M`` for every basis matrix ``M`` of the invariant metrics.

    The invariant metrics of the setting (``R M R^T = M`` for every rotation
    ``R`` of the point group) form a linear space; equality on an exact basis
    is equality for every metric of the family.
    """

    w = tuple(tuple(int(value) for value in row) for row in rotation)
    for metric in invariant_metric_basis(setting.point_group_rotations):
        image = tuple(
            tuple(
                sum(
                    (w[i][k] * metric[k][el] * w[j][el] for k in range(3) for el in range(3)),
                    Fraction(0),
                )
                for j in range(3)
            )
            for i in range(3)
        )
        if image != tuple(tuple(row) for row in metric):
            return False
    return True


def _integer_rotation(operation: AffineOperation) -> tuple[tuple[int, ...], ...]:
    return tuple(tuple(int(value) for value in row) for row in operation.rotation)


def _proper_coset_member(
    setting: SpaceGroupSetting, operation: AffineOperation
) -> AffineOperation:
    """``n`` if ``det W = 1``, else ``n g`` (``g`` first) for the first improper ``g`` in ``G``.

    A proper normalizer coset ``n G`` is represented by an improper element when
    ``G`` has improper operations; ``n g`` lies in the same coset and maps every
    ``G``-invariant point set (every orbit) exactly as ``n`` does.
    """

    if _determinant(_integer_rotation(operation)) == 1:
        return operation
    for member in setting.operations:
        if _determinant(_integer_rotation(member)) == -1:
            return compose(operation, member)
    raise InvariantViolation("an improper normalizer coset of a proper group")


def _require_proper_normalizer_element(
    setting: SpaceGroupSetting, operation: AffineOperation
) -> None:
    rotation = _integer_rotation(operation)
    if _determinant(rotation) != 1:
        raise InvariantViolation("a cover relabeling must be a proper map (det W = 1)")
    if not normalizes(setting, operation):
        raise InvariantViolation("a cover relabeling does not normalize the space group")
    if not metric_family_preserved(setting, rotation):
        raise InvariantViolation("a cover relabeling changes a metric of the family")


def _vecmat(vector: Sequence[Fraction], matrix: Sequence[Sequence[Fraction]]) -> FractionVector:
    return tuple(
        sum((vector[k] * matrix[k][j] for k in range(len(vector))), Fraction(0))
        for j in range(len(matrix[0]))
    )


def _right_inverse(matrix: Sequence[Sequence[Fraction]]) -> tuple[FractionVector, ...]:
    """``C^T (C C^T)^-1`` of a full-row-rank ``C`` (``d x 3``), exactly."""

    from .residual_gauge import _right_pseudo_inverse

    return _right_pseudo_inverse(tuple(tuple(Fraction(v) for v in row) for row in matrix))


def orbit_parameter(row: WyckoffPosition, points: frozenset[FractionVector]) -> FractionVector:
    """The least parameter ``p`` in ``[0, 1)^d`` whose orbit in ``row`` is ``points``.

    Each point ``y`` of the orbit that lies on the row's chart
    ``x(p) = c + p C`` gives the solutions of ``p C = y - c + k`` with ``k``
    integral.  ``C`` is integral (identity period basis), so ``p`` and
    ``p mod 1`` name one point, and for ``p`` in ``[0, 1]^d`` the vector
    ``p C`` lies in the box ``[sum_i min(C_ij, 0), sum_i max(C_ij, 0)]``, which
    bounds ``k``.  The least solution over all points must reproduce
    ``points`` exactly; ingestion's orbit inversion applies the same rule to
    float input.
    """

    if row.dimension == 0:
        if frozenset(row.expand_exact(())) != points:
            raise InvariantViolation(f"the points are not the orbit of fixed row {row.label}")
        return ()
    matrix = row.coordinate_matrix
    if any(value.denominator != 1 for line in matrix for value in line):
        raise InvariantViolation(f"Wyckoff chart {row.label} is not integral")
    right_inverse = _right_inverse(matrix)
    low = [sum((min(line[j], Fraction(0)) for line in matrix), Fraction(0)) for j in range(3)]
    high = [sum((max(line[j], Fraction(0)) for line in matrix), Fraction(0)) for j in range(3)]
    offset = row.representative_offset
    best: FractionVector | None = None
    for point in points:
        delta = [point[j] - offset[j] for j in range(3)]
        ranges = [
            range(math.ceil(low[j] - delta[j]), math.floor(high[j] - delta[j]) + 1)
            for j in range(3)
        ]
        for shift in product(*ranges):
            target = tuple(delta[j] + shift[j] for j in range(3))
            parameter = _vecmat(target, right_inverse)
            if _vecmat(parameter, matrix) != target:
                continue
            if any(not 0 <= value < 1 for value in parameter):
                continue
            if best is None or parameter < best:
                best = parameter
    if best is None:
        raise InvariantViolation(f"no point of the orbit lies on Wyckoff chart {row.label}")
    if frozenset(row.expand_exact(best, require_declared_multiplicity=True)) != points:
        raise InvariantViolation(f"the least chart parameter of {row.label} changes the orbit")
    return best


def _integer_species(scaffold: CrystalScaffold) -> tuple[int, ...]:
    species: list[int] = []
    for orbit in scaffold.orbits:
        if isinstance(orbit.species, bool) or not isinstance(orbit.species, int):
            raise DomainError("cover labels need atomic-number species")
        species.append(orbit.species)
    return tuple(species)


def scaffold_orbit_points(
    scaffold: CrystalScaffold, setting: SpaceGroupSetting
) -> tuple[frozenset[FractionVector], ...]:
    """The exact point set of every orbit, in scaffold order."""

    if scaffold.space_group != setting.key:
        raise DomainError("the scaffold belongs to another setting")
    return tuple(
        frozenset(
            setting.wyckoff(orbit.wyckoff_label).expand_exact(
                orbit.parameter, require_declared_multiplicity=True
            )
        )
        for orbit in scaffold.orbits
    )


def coloured_motif(
    scaffold: CrystalScaffold, setting: SpaceGroupSetting
) -> Counter[ColouredPoint]:
    """The exact coloured motif ``X`` of a scaffold: ``(point mod 1, species)`` counts."""

    species = _integer_species(scaffold)
    motif: Counter[ColouredPoint] = Counter()
    for points, atomic_number in zip(
        scaffold_orbit_points(scaffold, setting), species, strict=True
    ):
        for point in points:
            motif[(point, atomic_number)] += 1
    return motif


def _image(
    points: frozenset[FractionVector], operation: AffineOperation
) -> frozenset[FractionVector]:
    return frozenset(operation.apply_exact(point) for point in points)


def map_scaffold(
    scaffold: CrystalScaffold,
    setting: SpaceGroupSetting,
    operation: AffineOperation,
    permutation: RowPermutation,
) -> CrystalScaffold:
    """The scaffold of ``m(X)``, ``m`` a normalizer element acting on rows as ``permutation``.

    Orbit ``i`` in row ``r`` goes to row ``permutation[r]`` with the least
    parameter of its image orbit (:func:`orbit_parameter`); orbits are sorted
    as the target lift sorts them (row rank, species, parameter).
    """

    species = _integer_species(scaffold)
    specs = canonical_rows(setting)
    rank = {spec.label: index for index, spec in enumerate(specs)}
    if sorted(permutation) != list(range(len(specs))):
        raise DomainError("the row permutation does not permute the setting's rows")
    orbits: list[OrbitAssignment] = []
    for orbit, points, atomic_number in zip(
        scaffold.orbits, scaffold_orbit_points(scaffold, setting), species, strict=True
    ):
        label = specs[permutation[rank[orbit.wyckoff_label]]].label
        row = setting.wyckoff(label)
        orbits.append(
            OrbitAssignment(
                label, atomic_number, orbit_parameter(row, _image(points, operation))
            )
        )
    orbits.sort(key=lambda item: (rank[item.wyckoff_label], int(item.species), item.parameter))
    return CrystalScaffold(
        scaffold.nu, scaffold.space_group, scaffold.reduced_composition, tuple(orbits)
    )


def _anchored(
    points: Sequence[FractionVector], species: Sequence[int], axes: tuple[int, ...]
) -> tuple[tuple[tuple[tuple[str, str], FractionVector], ...], FractionVector]:
    """The exact origin rule on the continuous axes: (sorted coloured motif key, shift)."""

    result = canonicalize_exact_origin(points, species, free_axes=axes)
    key = tuple(
        (_species_key(value), point)
        for point, value in zip(result.fractional_positions, result.species, strict=True)
    )
    return key, result.subtracted_origin


def class_canonical_scaffold(
    scaffold: CrystalScaffold, setting: SpaceGroupSetting
) -> ScaffoldRelabeling:
    """The class-canonical presentation of one exact scaffold (module docstring).

    Raises ``InvariantViolation`` if any exact check fails: the applied map is
    a proper normalizer element preserving every metric of the family, the
    canonical scaffold's table is the class minimum, and its decoded coloured
    motif is exactly the image of the input motif.
    """

    if not isinstance(scaffold, CrystalScaffold):
        raise TypeError("scaffold must be a CrystalScaffold")
    if not isinstance(setting, SpaceGroupSetting):
        raise TypeError("setting must be a SpaceGroupSetting")
    species = _integer_species(scaffold)
    source = table_from_orbits(
        setting,
        (
            (orbit.wyckoff_label, atomic_number)
            for orbit, atomic_number in zip(scaffold.orbits, species, strict=True)
        ),
    )
    target = canonical_table(setting, source)
    actions = coset_row_actions(setting)
    candidates = [
        (operation, permutation)
        for operation, permutation in actions
        if table_image(permutation, source) == target
    ]
    if not candidates:
        raise InvariantViolation("no normalizer coset reaches the class minimum")
    orbit_points = scaffold_orbit_points(scaffold, setting)
    atom_species = [
        atomic_number
        for points, atomic_number in zip(orbit_points, species, strict=True)
        for _ in points
    ]
    axes = free_origin_axes(setting)
    scored = []
    for index, (operation, _) in enumerate(candidates):
        moved = [point for points in orbit_points for point in _image(points, operation)]
        key, shift = _anchored(moved, atom_species, axes)
        scored.append((key, index, shift))
    key, index, shift = min(scored)  # the first least motif in coset order
    representative, permutation = candidates[index]
    operation = _proper_coset_member(setting, representative)
    applied = AffineOperation(
        operation.rotation,
        tuple(
            value - offset for value, offset in zip(operation.translation, shift, strict=True)
        ),
    )
    _require_proper_normalizer_element(setting, applied)
    canonical = map_scaffold(scaffold, setting, applied, permutation)
    if (
        table_from_orbits(
            setting,
            (
                (orbit.wyckoff_label, atomic_number)
                for orbit, atomic_number in zip(
                    canonical.orbits, _integer_species(canonical), strict=True
                )
            ),
        )
        != target
    ):
        raise InvariantViolation("the relabeled scaffold left its class minimum")
    expected = Counter(
        (applied.apply_exact(point), atomic_number)
        for points, atomic_number in zip(orbit_points, species, strict=True)
        for point in points
    )
    if coloured_motif(canonical, setting) != expected:
        raise InvariantViolation("the relabeled scaffold is not the image of the record")
    if tuple(sorted((_species_key(z), p) for p, z in expected.elements())) != key:
        raise InvariantViolation("the relabeled motif is not the anchored least motif")
    return ScaffoldRelabeling(
        scaffold=canonical,
        operation=applied,
        source_table=source,
        table=target,
        candidates=len(candidates),
        class_size=len({table_image(permutation, source) for _, permutation in actions}),
    )


def class_canonical_cover(
    setting: SpaceGroupSetting, cover: ContinuousCover
) -> ContinuousCover:
    """The cover with its table replaced by the class minimum (sampling, C1 Fix A).

    A cover carries no geometry, so this is the table map alone; it is the
    identity on canonical covers and the class's canonical member
    (:func:`crystalatlas.cover_classes.equivalent_covers`, first member) in
    sampler order.
    """

    table = cover_table(setting, cover)
    return cover_with_table(cover, setting, canonical_table(setting, table))


__all__ = [
    "CLASS_CANONICAL_V1",
    "COVER_LABEL_POLICIES",
    "DEFAULT_COVER_LABEL_POLICY",
    "ORIGIN_RULE_V1",
    "ScaffoldRelabeling",
    "class_canonical_cover",
    "class_canonical_scaffold",
    "coloured_motif",
    "map_scaffold",
    "metric_family_preserved",
    "orbit_parameter",
    "require_cover_label_policy",
    "scaffold_orbit_points",
]
