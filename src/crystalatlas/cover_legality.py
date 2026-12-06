"""Atom-bound legality of arithmetic covers, shared by sampler and targets.

The cover sampler's masks and the training targets' masks define the support
on which the selector's likelihood is normalized.  Both call the functions
here, so the two supports cannot diverge.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import TYPE_CHECKING, Protocol

import numpy as np

from .errors import DomainError, InvariantViolation

if TYPE_CHECKING:
    from .catalogue import CertifiedCatalogue, SpaceGroupSetting
    from .composition import Composition
    from .geometry import ContinuousCover


class _Reachability(Protocol):
    def is_reachable(self) -> bool: ...


Oracle = Callable[["Composition", int, "SpaceGroupSetting"], _Reachability]


@dataclass(frozen=True, slots=True)
class AtomBound:
    """Conventional resource cap plus an optional primitive-cell atom bound.

    ``primitive=None`` is the legacy rule ``nu |c| <= conventional``.  Otherwise
    a cover is admitted iff ``nu |c| <= min(conventional, primitive * I_G)``.
    Canonical targets carry no translations beyond the centring of ``G``, so the
    primitive cell holds exactly ``nu |c| / I_G`` atoms.
    """

    conventional: int
    primitive: int | None = None

    def __post_init__(self) -> None:
        for name, value in (("conventional", self.conventional), ("primitive", self.primitive)):
            if value is None and name == "primitive":
                continue
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise DomainError(f"{name} atom bound must be a positive integer")

    def capacity(self, centering_index: int) -> int:
        """Largest admitted conventional atom count for a centring index."""

        if centering_index < 1:
            raise DomainError("centring index must be positive")
        if self.primitive is None:
            return self.conventional
        return min(self.conventional, self.primitive * centering_index)

    def admits(self, nu: int, formula_atoms: int, centering_index: int) -> bool:
        if nu < 1 or formula_atoms < 1:
            raise DomainError("cover multiplicities must be positive")
        return nu * formula_atoms <= self.capacity(centering_index)


@dataclass(frozen=True, slots=True)
class PrimitiveCountCondition:
    """Condition on the primitive atom count ``N_prim`` (review M6).

    A canonical cover has no translations beyond the centring of ``G``, so it
    holds ``nu |c| / I_G`` primitive atoms; tables whose generic hidden index
    exceeds one are excluded separately (see
    :func:`generic_hidden_translation_index`).
    """

    primitive_atoms: int

    def __post_init__(self) -> None:
        value = self.primitive_atoms
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise DomainError("primitive_atoms must be a positive integer")

    def admits(self, nu: int, formula_atoms: int, centering_index: int) -> bool:
        return nu * formula_atoms == self.primitive_atoms * centering_index


def _legal(
    bound: AtomBound,
    condition: PrimitiveCountCondition | None,
    nu: int,
    formula_atoms: int,
    centering_index: int,
) -> bool:
    return bound.admits(nu, formula_atoms, centering_index) and (
        condition is None or condition.admits(nu, formula_atoms, centering_index)
    )


def legal_settings(
    composition: Composition,
    nu: int,
    settings: Sequence[SpaceGroupSetting],
    *,
    bound: AtomBound,
    oracle: Oracle,
    condition: PrimitiveCountCondition | None = None,
) -> tuple[SpaceGroupSetting, ...]:
    """Settings that admit ``nu`` formula units and have an exact Wyckoff cover."""

    return tuple(
        setting
        for setting in settings
        if _legal(bound, condition, nu, composition.total_atoms, setting.centering_index)
        and oracle(composition, nu, setting).is_reachable()
    )


def feasible_formula_units(
    composition: Composition,
    settings: Sequence[SpaceGroupSetting],
    *,
    max_formula_units: int,
    bound: AtomBound,
    oracle: Oracle,
    condition: PrimitiveCountCondition | None = None,
) -> tuple[int, ...]:
    """Multipliers ``nu`` for which at least one setting is legal."""

    return tuple(
        nu
        for nu in range(1, max_formula_units + 1)
        if any(
            _legal(bound, condition, nu, composition.total_atoms, setting.centering_index)
            and oracle(composition, nu, setting).is_reachable()
            for setting in settings
        )
    )


def centring_multiplier(nu: int, centering_index: int) -> int:
    """``m = nu / I_g``, the formula units per primitive cell (review 2026-11-20, C2).

    Raises ``DomainError`` unless ``I_g`` divides ``nu``.  For every legal pair
    ``(nu, g)`` it does, so ``(nu, g) <-> (g, m)`` with ``nu = I_g m`` is a
    bijection of the legal pairs onto ``{(g, m) : g in G(c), m in M(g, c)}``
    (:func:`legal_groups`, :func:`legal_multipliers`).

    Proof.  (i) ``I_g`` divides every conventional multiplicity ``mu_gr``.  The
    centring translations form a normal subgroup ``T_c/T`` of order ``I_g`` of
    ``G/T``, and a nonzero centring translation moves every point, so the site
    stabilizer ``S_x`` meets ``T_c/T`` trivially.  Hence ``S_x (T_c/T)`` is a
    subgroup of order ``|S_x| I_g`` and ``mu_gr = |G/T| / |S_x|
    = I_g [G/T : S_x (T_c/T)]`` (the catalogue certifies
    ``mu_gr |S_x| = |G/T|``).  (ii) A legal pair has a table with
    ``sum_r mu_gr a_rZ = nu c_Z`` for every species ``Z`` (terminal condition
    ``B(R, 0) = 1`` of eq. (1.16)), so by (i) ``I_g`` divides every ``nu c_Z``.
    A reduced composition has ``gcd_Z c_Z = 1``, so ``sum_Z x_Z c_Z = 1`` for
    some integers ``x_Z`` (Bezout) and ``nu = sum_Z x_Z (nu c_Z)`` is a multiple
    of ``I_g``.  Equivalently ``N_Z = nu c_Z / I_g = m c_Z`` (theory eq. (0.3))
    is integral, and ``m`` counts formula units per primitive cell.
    """

    for name, value in (("nu", nu), ("centering_index", centering_index)):
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise DomainError(f"{name} must be a positive integer")
    multiplier, remainder = divmod(nu, centering_index)
    if remainder:
        raise DomainError("the centring index does not divide nu; the pair is not legal")
    return multiplier


def _legal_multiplier_values(
    composition: Composition,
    setting: SpaceGroupSetting,
    *,
    max_formula_units: int,
    bound: AtomBound,
    oracle: Oracle,
    condition: PrimitiveCountCondition | None,
) -> Iterator[int]:
    index = setting.centering_index
    for multiplier in range(1, max_formula_units // index + 1):
        nu = index * multiplier
        if (
            _legal(bound, condition, nu, composition.total_atoms, index)
            and oracle(composition, nu, setting).is_reachable()
        ):
            yield multiplier


def legal_multipliers(
    composition: Composition,
    setting: SpaceGroupSetting,
    *,
    max_formula_units: int,
    bound: AtomBound,
    oracle: Oracle,
    condition: PrimitiveCountCondition | None = None,
) -> tuple[int, ...]:
    """``M(g, c) = {m >= 1 : (I_g m, g) is legal}`` in increasing order (review C2).

    ``m`` ranges over ``1 <= I_g m <= max_formula_units``, the ``nu`` support of
    :func:`feasible_formula_units`, and legality is the same test as there and
    in :func:`legal_settings`: the atom bound, the optional condition and the
    exact suffix oracle.  So ``(g, m) -> (I_g m, g)`` maps the group-first
    support onto the legal pairs (:func:`centring_multiplier`).  Under
    ``PrimitiveCountCondition(N_prim)`` the condition ``nu |c| = I_g N_prim``
    reads ``m |c| = N_prim``: ``M(g, c)`` is ``()`` or ``(N_prim / |c|,)``.
    """

    return tuple(
        _legal_multiplier_values(
            composition,
            setting,
            max_formula_units=max_formula_units,
            bound=bound,
            oracle=oracle,
            condition=condition,
        )
    )


def legal_groups(
    composition: Composition,
    settings: Sequence[SpaceGroupSetting],
    *,
    max_formula_units: int,
    bound: AtomBound,
    oracle: Oracle,
    condition: PrimitiveCountCondition | None = None,
) -> tuple[SpaceGroupSetting, ...]:
    """``G(c) = {g : M(g, c) is nonempty}`` in the given order (review C2).

    It equals the union of :func:`legal_settings` over the multipliers of
    :func:`feasible_formula_units`.
    """

    return tuple(
        setting
        for setting in settings
        if next(
            _legal_multiplier_values(
                composition,
                setting,
                max_formula_units=max_formula_units,
                bound=bound,
                oracle=oracle,
                condition=condition,
            ),
            None,
        )
        is not None
    )


_HIDDEN_INDEX_CACHE: OrderedDict[tuple[object, ...], int] = OrderedDict()
_HIDDEN_INDEX_CACHE_SIZE = 1 << 20
"""Indices by (catalogue fingerprint, attempts, species pattern); least recently used first."""


def _species_pattern(cover: ContinuousCover) -> tuple[object, ...]:
    """The cover with each species replaced by the rank of its first appearance."""

    ranks: dict[int, int] = {}
    orbits = tuple(
        (orbit.wyckoff_label, ranks.setdefault(int(orbit.atomic_number), len(ranks)))
        for orbit in cover.orbits
    )
    counts = tuple(sorted((ranks[int(z)], int(n)) for z, n in cover.composition.counts))
    return (cover.space_group, cover.nu, orbits, counts)


def generic_hidden_translation_index(
    cover: ContinuousCover, catalogue: CertifiedCatalogue, *, attempts: int = 3
) -> int:
    """Hidden translation index of a cover table at generic parameters, memoized.

    A hidden translation ``t`` maps the coloured motif onto itself, ``{(x + t, s)} =
    {(x, s)}``, an equation that a bijection of the species labels leaves unchanged; the
    generic parameters below depend only on each orbit's row slot in the cover's orbit order.
    The index is therefore a function of the setting, the multiplier and the orbit sequence
    with every species replaced by the rank of its first appearance, and it is cached under
    that pattern (with the catalogue fingerprint and ``attempts``), so the tables of one
    prototype are decoded once however many compositions share it
    (``tests/test_hidden_translation_cache.py``).  Failures are not cached.
    """

    key = (catalogue.fingerprint, attempts, _species_pattern(cover))
    cached = _HIDDEN_INDEX_CACHE.get(key)
    if cached is not None:
        _HIDDEN_INDEX_CACHE.move_to_end(key)
        return cached
    value = _generic_hidden_translation_index(cover, catalogue, attempts=attempts)
    _HIDDEN_INDEX_CACHE[key] = value
    if len(_HIDDEN_INDEX_CACHE) > _HIDDEN_INDEX_CACHE_SIZE:
        _HIDDEN_INDEX_CACHE.popitem(last=False)
    return value


def _generic_hidden_translation_index(
    cover: ContinuousCover, catalogue: CertifiedCatalogue, *, attempts: int = 3
) -> int:
    """Hidden translation index of a cover table at generic parameters (uncached).

    Free orbits get distinct rational offsets of their row's certified generic
    parameter, and the exact decoder counts translations beyond the centring.
    The index can only grow at special parameters, so the minimum over the
    attempts is an upper bound on the generic index, and it equals the generic
    index whenever it is one.  An attempt whose parameters specialize an orbit
    is skipped.
    """

    from .decoder import CrystalScaffold, ExactCrystalDecoder, OrbitAssignment

    setting = catalogue.get(cover.space_group)
    metric = np.asarray(setting.reference_metric, dtype=np.float64)
    decoder = ExactCrystalDecoder(catalogue)
    best: int | None = None
    for attempt in range(attempts):
        used: dict[str, int] = {}
        assignments = []
        for orbit in cover.orbits:
            row = setting.wyckoff(orbit.wyckoff_label)
            slot = used.get(orbit.wyckoff_label, 0)
            used[orbit.wyckoff_label] = slot + 1
            parameter = tuple(
                Fraction(value) + Fraction(1 + axis + 3 * slot + 11 * attempt, 997)
                for axis, value in enumerate(row.generic_parameter)
            )
            assignments.append(
                OrbitAssignment(orbit.wyckoff_label, orbit.atomic_number, parameter)
            )
        try:
            scaffold = CrystalScaffold.from_mapping(
                nu=cover.nu,
                space_group=cover.space_group,
                reduced_composition=cover.composition.as_dict(),
                orbits=assignments,
            )
            index = decoder.decode(scaffold, metric).hidden_translation_index
        except (DomainError, InvariantViolation):
            continue
        best = index if best is None else min(best, index)
        if best == 1:
            return 1
    if best is None:
        raise InvariantViolation("no generic parameter choice decoded this cover table")
    return best
