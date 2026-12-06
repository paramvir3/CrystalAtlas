"""Exact normalizer-equivalence classes of arithmetic cover tables (review 2026-11-20, C1).

A cover table is the multiset of occupied ``(Wyckoff row, species)`` pairs of one
pinned setting.  An element ``n = (W, w)`` of the Euclidean normalizer of ``G``
maps every Wyckoff row onto a Wyckoff row of the same multiplicity and freedom
(the exact ``_row_affine`` test of :mod:`crystalatlas.residual_gauge`), so it
maps a table onto a table with the same formula, multiplier and group.  Two
tables in one orbit of the *proper* normalizer decode to properly congruent
crystals, so they are one physical label; with ``improper=True`` the orbit also
identifies enantiomorphs (the racemic quotient of ``normalizer-v3``).

The selector is trained on one member of each class, the one picked by the
coordinate-dependent origin rule of preprocessing.  This module computes the
whole class and a canonical member that depends on the table alone.

Tables are represented as sorted tuples of ``(row index, atomic number, count)``
with row indices in :func:`crystalatlas.cover.canonical_rows` order and positive
counts.  The canonical member is the minimum of the class under tuple order.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable

from .algebra import AffineOperation
from .catalogue import SpaceGroupSetting
from .cover import canonical_rows
from .errors import DomainError, InvariantViolation
from .geometry import ContinuousCover, OrbitType
from .normalizer import compose, euclidean_normalizer, proper_euclidean_normalizer

CoverTable = tuple[tuple[int, int, int], ...]
"""Sorted ``(canonical row index, atomic number, orbit count)`` triples, counts > 0."""

RowPermutation = tuple[int, ...]
"""``permutation[i]`` is the canonical index of the image of canonical row ``i``."""

_COSET_ACTIONS: dict[
    tuple[str, str, bool], tuple[tuple[AffineOperation, RowPermutation], ...]
] = {}


def coset_row_actions(
    setting: SpaceGroupSetting, *, improper: bool = False
) -> tuple[tuple[AffineOperation, RowPermutation], ...]:
    """Every normalizer coset representative with its action on the canonical rows.

    The representatives are those of :func:`proper_euclidean_normalizer` (or
    :func:`euclidean_normalizer` if ``improper``), in that order, so the
    identity comes first.  ``n = (W, w)`` acts on fractional rows as
    ``x -> x W + w``.  A row ``r`` maps to the unique row ``r'`` whose
    parametrized chart some ``g n`` (``g`` in ``G``, ``n`` applied first)
    carries onto; uniqueness and bijectivity are checked, not assumed.  Several
    representatives can induce one permutation.  When ``G`` has improper
    operations a representative of a proper coset can itself be improper; the
    coset also holds ``n g`` with ``det = +1`` for an improper ``g`` in ``G``,
    which acts identically on every ``G``-invariant set.  Computed once per
    setting.
    """

    from .residual_gauge import _row_affine

    if not isinstance(setting, SpaceGroupSetting):
        raise TypeError("setting must be a SpaceGroupSetting")
    if not isinstance(improper, bool):
        raise TypeError("improper must be bool")
    key = (setting.key, setting.hall_symbol, improper)
    cached = _COSET_ACTIONS.get(key)
    if cached is not None:
        return cached
    specs = canonical_rows(setting)
    rows = [setting.wyckoff(spec.label) for spec in specs]
    cosets = (euclidean_normalizer if improper else proper_euclidean_normalizer)(setting)
    actions: list[tuple[AffineOperation, RowPermutation]] = []
    for coset in cosets:
        images: list[int] = []
        for source, row in enumerate(rows):
            targets = [
                target
                for target, other in enumerate(rows)
                if other.multiplicity == row.multiplicity
                and other.dimension == row.dimension
                and any(
                    _row_affine(row, other, compose(op, coset)) for op in setting.operations
                )
            ]
            if len(targets) != 1:
                raise InvariantViolation(
                    f"{setting.key}: row {specs[source].label} has {len(targets)} images "
                    "under one normalizer coset"
                )
            images.append(targets[0])
        if sorted(images) != list(range(len(rows))):
            raise InvariantViolation(f"{setting.key}: a normalizer coset does not permute rows")
        actions.append((coset, tuple(images)))
    identity = tuple(range(len(rows)))
    if identity not in {permutation for _, permutation in actions}:
        raise InvariantViolation(f"{setting.key}: the normalizer action lost the identity")
    result = tuple(actions)
    _COSET_ACTIONS[key] = result
    return result


def row_permutations(
    setting: SpaceGroupSetting, *, improper: bool = False
) -> tuple[RowPermutation, ...]:
    """Distinct actions of the Euclidean normalizer on the canonical rows.

    Every coset representative ``n`` of the normalizer (proper only unless
    ``improper``) is composed with every operation of ``G``; a row ``r`` maps to
    the unique row ``r'`` whose parametrized chart some ``g n`` carries onto
    (:func:`coset_row_actions`).  The identity is always a member.  The result
    is sorted.
    """

    actions = coset_row_actions(setting, improper=improper)
    return tuple(sorted({permutation for _, permutation in actions}))


def table_from_orbits(
    setting: SpaceGroupSetting, orbits: Iterable[tuple[str, int]]
) -> CoverTable:
    """The table of ``(Wyckoff label, atomic number)`` orbit instances."""

    index = {spec.label: position for position, spec in enumerate(canonical_rows(setting))}
    counts: Counter[tuple[int, int]] = Counter()
    for label, atomic_number in orbits:
        if label not in index:
            raise DomainError(f"{label!r} is not a Wyckoff row of {setting.key}")
        counts[(index[label], int(atomic_number))] += 1
    if not counts:
        raise DomainError("a cover table needs at least one orbit")
    return tuple(sorted((row, z, count) for (row, z), count in counts.items()))


def cover_table(setting: SpaceGroupSetting, cover: ContinuousCover) -> CoverTable:
    """The table of a cover of ``setting``."""

    if cover.space_group != setting.key:
        raise DomainError("the cover belongs to another setting")
    return table_from_orbits(
        setting, ((orbit.wyckoff_label, orbit.atomic_number) for orbit in cover.orbits)
    )


def table_image(permutation: RowPermutation, table: CoverTable) -> CoverTable:
    """The table moved by one row permutation."""

    return tuple(sorted((permutation[row], z, count) for row, z, count in table))


def equivalent_tables(
    setting: SpaceGroupSetting, table: CoverTable, *, improper: bool = False
) -> tuple[CoverTable, ...]:
    """Every member of the table's normalizer class, sorted; the table is a member."""

    members = {table_image(permutation, table) for permutation in row_permutations(
        setting, improper=improper
    )}
    if table not in members:
        raise InvariantViolation("a normalizer class lost its own member")
    return tuple(sorted(members))


def canonical_table(
    setting: SpaceGroupSetting, table: CoverTable, *, improper: bool = False
) -> CoverTable:
    """The class member that is smallest in tuple order; a class invariant."""

    return equivalent_tables(setting, table, improper=improper)[0]


def cover_with_table(cover: ContinuousCover, setting: SpaceGroupSetting,
                     table: CoverTable) -> ContinuousCover:
    """``cover`` with its orbits replaced by ``table``, in sampler order.

    The sampler lists orbits row by row in canonical order and, within a row,
    in the order of ``composition.support``; equal covers therefore compare
    equal as dataclasses.
    """

    if cover.space_group != setting.key:
        raise DomainError("the cover belongs to another setting")
    specs = canonical_rows(setting)
    support = cover.composition.support
    counts = {(row, z): count for row, z, count in table}
    orbits: list[OrbitType] = []
    for row, spec in enumerate(specs):
        for z in support:
            orbits.extend(OrbitType(spec.label, z) for _ in range(counts.get((row, z), 0)))
    if len(orbits) != sum(count for _, _, count in table):
        raise DomainError("the table names a species outside the cover's composition")
    return ContinuousCover(cover.nu, cover.space_group, cover.composition, tuple(orbits))


def equivalent_covers(
    setting: SpaceGroupSetting, cover: ContinuousCover, *, improper: bool = False
) -> tuple[ContinuousCover, ...]:
    """Every cover of the cover's normalizer class, canonical member first."""

    return tuple(
        cover_with_table(cover, setting, table)
        for table in equivalent_tables(setting, cover_table(setting, cover), improper=improper)
    )


__all__ = [
    "CoverTable",
    "RowPermutation",
    "canonical_table",
    "coset_row_actions",
    "cover_table",
    "cover_with_table",
    "equivalent_covers",
    "equivalent_tables",
    "row_permutations",
    "table_from_orbits",
    "table_image",
]
