"""Exact top-K cover classes and budget allocation (review 2026-11-20, C1 and M6).

The CSP candidate protocol of theory section 3.8 spends ``K`` attempts on
distinct covers.  Two covers in one normalizer class describe the same physical
cover (:mod:`crystalatlas.cover_classes`), so the unit of allocation is the
class, whose probability is the sum over its members.

``top_cover_classes`` returns the ``k`` classes of largest mass, exactly when its
certificate holds.  The selector's covers arrive in exact non-increasing order
(:meth:`NeuralCoverSampler.covers_by_probability`), and every member of a
discovered class is scored exactly, so discovered masses are exact.  A class
not yet discovered has every member below the frontier bound ``B``, so its mass
is at most ``S exp(B)`` with ``S`` an upper bound on class sizes.  When the
``k``-th discovered mass is at least ``S exp(B)``, no undiscovered class can
enter the top ``k``.

``allocate_attempts`` maximizes ``sum_i m_i (1 - (1 - s_i)^{k_i})`` over integer
``k_i >= 0`` with ``sum_i k_i = budget``: the expected number of classes that
receive a successful attempt when class ``i`` is the target with probability
``m_i`` and one attempt on it succeeds with probability ``s_i``.  Each term is
concave in ``k_i`` (its increments ``m_i s_i (1 - s_i)^k`` do not increase), so
the greedy rule is optimal for this separable problem.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from ..composition import Composition
from ..cover_classes import canonical_table, cover_table, equivalent_covers
from ..errors import DomainError
from ..geometry import ContinuousCover
from .cover_sampling import FactorTemperatures, NeuralCoverSampler


def _log_sum_exp(values: Sequence[float]) -> float:
    top = max(values)
    if top == -math.inf:
        return -math.inf
    return top + math.log(math.fsum(math.exp(value - top) for value in values))


@dataclass(frozen=True, slots=True)
class CoverClass:
    """One normalizer class of covers with the exact log-probability of each member."""

    members: tuple[ContinuousCover, ...]
    """Canonical member first (smallest table in tuple order)."""
    member_log_probabilities: tuple[float, ...]

    @property
    def canonical(self) -> ContinuousCover:
        return self.members[0]

    @property
    def log_mass(self) -> float:
        return _log_sum_exp(self.member_log_probabilities)


@dataclass(frozen=True, slots=True)
class TopCoverClasses:
    classes: tuple[CoverClass, ...]
    """At most ``k`` classes in non-increasing mass."""
    certified: bool
    """The list is exactly the ``k`` classes of largest mass."""
    covers_examined: int
    frontier_log_bound: float


def cover_class(
    sampler: NeuralCoverSampler,
    composition: Composition,
    cover: ContinuousCover,
    *,
    improper: bool = False,
    primitive_atom_count: int | None = None,
    temperatures: FactorTemperatures | None = None,
) -> CoverClass:
    """The cover's normalizer class with every member scored exactly."""

    setting = sampler.catalogue.get(cover.space_group)
    members = equivalent_covers(setting, cover, improper=improper)
    return CoverClass(
        members=members,
        member_log_probabilities=tuple(
            sampler.cover_log_probability(
                composition,
                member,
                primitive_atom_count=primitive_atom_count,
                temperatures=temperatures,
            ).total
            for member in members
        ),
    )


def class_key(sampler: NeuralCoverSampler, cover: ContinuousCover, *, improper: bool = False):  # type: ignore[no-untyped-def]
    """A hashable class invariant: multiplier, group and canonical table."""

    setting = sampler.catalogue.get(cover.space_group)
    return (
        cover.nu,
        cover.space_group,
        canonical_table(setting, cover_table(setting, cover), improper=improper),
    )


def top_cover_classes(
    sampler: NeuralCoverSampler,
    composition: Composition,
    k: int,
    *,
    class_size_bound: int,
    improper: bool = False,
    primitive_atom_count: int | None = None,
    temperatures: FactorTemperatures | None = None,
    max_covers: int = 20_000,
    max_expansions: int | None = None,
    accept: Callable[[ContinuousCover], bool] | None = None,
) -> TopCoverClasses:
    """The ``k`` normalizer classes of largest exact mass (see the module docstring).

    ``class_size_bound`` must bound the class size of every legal group, for
    example the largest number of normalizer cosets over the catalogue.  When
    ``max_covers`` tables are examined before the certificate holds, the best
    classes found so far are returned with ``certified=False``.

    ``accept`` admits only covers for which it is true, as a sampler's rejection
    step does (the primitive-count track's test of the generic hidden translation
    index).  It must be constant on every class; a class is judged by the first
    member that arrives.  Rejected covers count as examined.  The frontier bound
    still bounds every cover not yet yielded, so the certificate holds for the
    accepted classes, whose masses are those of the masked law, not divided by
    the acceptance mass: the ranking and the allocation do not depend on it.
    """

    if isinstance(k, bool) or not isinstance(k, int) or k < 1:
        raise DomainError("k must be a positive integer")
    if (
        isinstance(class_size_bound, bool)
        or not isinstance(class_size_bound, int)
        or class_size_bound < 1
    ):
        raise DomainError("class_size_bound must be a positive integer")
    found: dict[object, CoverClass] = {}
    dominated: set[object] = set()
    examined = 0
    bound = 0.0
    certified = False
    log_size = math.log(class_size_bound)

    def kth_mass() -> float:
        masses = sorted((value.log_mass for value in found.values()), reverse=True)
        return masses[k - 1] if len(masses) >= k else -math.inf

    for item in sampler.covers_by_probability(
        composition,
        primitive_atom_count=primitive_atom_count,
        temperatures=temperatures,
        max_expansions=max_expansions,
    ):
        examined += 1
        bound = item.frontier_log_bound
        key = class_key(sampler, item.cover, improper=improper)
        if key not in found and key not in dominated and (
            accept is not None and not accept(item.cover)
        ):
            dominated.add(key)  # rejected, and constant on its class: never enters
        if key not in found and key not in dominated:
            # The first member to arrive has the class's largest member
            # probability, so size * that probability bounds the class mass.
            # A class below the current k-th exact mass can never enter.
            setting = sampler.catalogue.get(item.cover.space_group)
            size = len(equivalent_covers(setting, item.cover, improper=improper))
            if math.log(size) + item.log_probability <= kth_mass():
                dominated.add(key)
            else:
                found[key] = cover_class(
                    sampler,
                    composition,
                    item.cover,
                    improper=improper,
                    primitive_atom_count=primitive_atom_count,
                    temperatures=temperatures,
                )
        if log_size + bound <= kth_mass():
            certified = True
            break
        if examined >= max_covers:
            break
    else:
        certified = True
        bound = -math.inf
    ranked = sorted(found.values(), key=lambda value: -value.log_mass)
    return TopCoverClasses(
        classes=tuple(ranked[:k]),
        certified=certified,
        covers_examined=examined,
        frontier_log_bound=bound,
    )


def allocate_attempts(
    log_masses: Sequence[float], success: float | Sequence[float], budget: int
) -> tuple[int, ...]:
    """Greedy, hence optimal, attempts per class (see the module docstring).

    Ties go to the lower index, so the result is deterministic.
    """

    if isinstance(budget, bool) or not isinstance(budget, int) or budget < 0:
        raise DomainError("budget must be a nonnegative integer")
    count = len(log_masses)
    rates = [float(success)] * count if isinstance(success, (int, float)) else [
        float(value) for value in success
    ]
    if len(rates) != count or any(not 0.0 < rate <= 1.0 for rate in rates):
        raise DomainError("success rates must lie in (0, 1], one per class")
    masses = [math.exp(value) for value in log_masses]
    allocation = [0] * count
    for _ in range(budget if count else 0):
        gains = [
            masses[index] * rates[index] * (1.0 - rates[index]) ** allocation[index]
            for index in range(count)
        ]
        best = max(range(count), key=lambda index: (gains[index], -index))
        allocation[best] += 1
    return tuple(allocation)


def expected_classes_hit(
    log_masses: Sequence[float], success: float | Sequence[float], allocation: Sequence[int]
) -> float:
    """``sum_i m_i (1 - (1 - s_i)^{k_i})`` for one allocation."""

    rates = [float(success)] * len(log_masses) if isinstance(success, (int, float)) else [
        float(value) for value in success
    ]
    return math.fsum(
        math.exp(mass) * (1.0 - (1.0 - rate) ** attempts)
        for mass, rate, attempts in zip(log_masses, rates, allocation, strict=True)
    )


__all__ = [
    "CoverClass",
    "TopCoverClasses",
    "allocate_attempts",
    "class_key",
    "cover_class",
    "expected_classes_hit",
    "top_cover_classes",
]
