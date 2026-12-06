"""CSP candidate protocols: which covers the ``K`` attempts of a CSP request use.

Owner decision 2026-11-24: the default protocol is ``top-classes-v1``.  It spends the
``K`` attempts on the exact top-``K`` proper-normalizer classes of the cover selector
with the greedy allocation, instead of ``K`` i.i.d. selector draws.  Registered
measurement on R3 run 2 (``artifacts/research_2026-10-30/R1_LOG.md``, "Phase A: CSP of
the top-20 class allocation"; 50 validation records, reduced-formula track, 3
replicates): match@20 0.293 against 0.200 (paired +0.093, SE 0.034) and match@1 0.14
against 0.04, at the same cost per case.

``top-classes-v1``
    1. Classes.  ``C_1, ..., C_n`` (``n <= K``) are the classes of largest exact mass
       ``m_i = sum_{alpha in C_i} pi(alpha | c)`` (:func:`top_cover_classes`; certified
       unless the search budget ends first, which the result records).  Under a
       primitive-count condition only classes whose tables pass the conditioned
       sampler's acceptance (generic hidden translation index 1) enter, so the
       support is that of :meth:`NeuralCoverSampler.sample`; their masses are those of
       the masked law, which changes neither the ranking nor the allocation.
    2. Allocation.  ``k = argmax sum_i m_i (1 - (1 - s)^{k_i})`` subject to
       ``sum_i k_i = K`` (:func:`allocate_attempts`: greedy, optimal by concavity),
       with ``s`` the declared per-draw match rate of an attempt on the right class.
    3. Attempts.  Attempt ``j`` goes to class ``plan[j]``, the classes in rank order
       with class ``i`` repeated ``k_i`` times.  Its member is drawn from
       ``pi(alpha | C) = pi(alpha | c) / m_C`` by a PCG64 generator seeded with the
       attempt's cover-stream state,
       ``SeedSequence(request.seed).spawn(K)[j].generate_state(4)[2]``, the stream
       :meth:`LearnedCrystalGenerator.sample` would use for its cover draw.  The
       geometry uses the attempt's own geometry stream
       (:meth:`LearnedCrystalGenerator.sample_given_covers`).  The within-class law is
       therefore the i.i.d. one; only the spread over classes differs.
``iid-v1``
    The ``K`` attempts of :meth:`LearnedCrystalGenerator.sample`: covers i.i.d. from
    ``pi``.  ``sample`` itself is unchanged: it draws from the model's law, which the
    likelihood, MAP selection and de novo generation need.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from .cover_legality import generic_hidden_translation_index
from .errors import DomainError, InvariantViolation
from .geometry import ContinuousCover
from .nn.cover_sampling import NeuralCoverSample
from .nn.cover_search import allocate_attempts, top_cover_classes
from .pipeline import GenerationMode, GenerationRequest

if TYPE_CHECKING:
    from .learned import LearnedCrystalGenerator, LearnedGenerationTrace

TOP_CLASSES_V1 = "top-classes-v1"
IID_V1 = "iid-v1"
CSP_COVER_PROTOCOLS = (TOP_CLASSES_V1, IID_V1)
DEFAULT_CSP_COVER_PROTOCOL = TOP_CLASSES_V1


@dataclass(frozen=True, slots=True)
class TopClassAllocation:
    """Declared constants of ``top-classes-v1``."""

    success: float = 0.443
    """Per-draw match rate ``s`` of an attempt on the right class: run 2's oracle-cover
    rate (carrier A/B control, R1_LOG).  A model with another geometry field should
    declare its own."""
    class_size_bound: int = 24
    """Largest proper-normalizer coset count over the 230 settings."""
    max_covers: int = 20_000
    """Search budget; a search that ends here is used uncertified and says so."""

    def __post_init__(self) -> None:
        if (
            isinstance(self.success, bool)
            or not isinstance(self.success, (int, float))
            or not 0.0 < float(self.success) <= 1.0
        ):
            raise DomainError("the allocation success rate must lie in (0, 1]")
        for name in ("class_size_bound", "max_covers"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise DomainError(f"{name} must be a positive integer")

    def to_manifest(self) -> dict[str, object]:
        return {
            "success": float(self.success),
            "class_size_bound": self.class_size_bound,
            "max_covers": self.max_covers,
        }


@dataclass(frozen=True, slots=True)
class AllocatedCovers:
    """The covers of one ``top-classes-v1`` request, with how they were chosen."""

    cover_samples: tuple[NeuralCoverSample, ...]
    class_ranks: tuple[int, ...]
    """1-based rank of each attempt's class."""
    members: tuple[int, ...]
    """Index of each attempt's member in its class (canonical member first)."""
    allocation: tuple[int, ...]
    """Attempts per class, in rank order."""
    class_log_masses: tuple[float, ...]
    certified: bool
    covers_examined: int


def attempt_plan(allocation: Sequence[int]) -> tuple[int, ...]:
    """Class index of every attempt: classes in rank order, class ``i`` ``k_i`` times."""

    if any(isinstance(k, bool) or not isinstance(k, int) or k < 0 for k in allocation):
        raise DomainError("an allocation holds nonnegative integers")
    return tuple(index for index, count in enumerate(allocation) for _ in range(count))


def member_probabilities(log_probabilities: Sequence[float]) -> list[float]:
    """``pi(member | class) = exp(lp_i - max) / sum_j exp(lp_j - max)``."""

    if not log_probabilities:
        raise DomainError("a class has at least one member")
    top = max(log_probabilities)
    weights = [math.exp(value - top) for value in log_probabilities]
    total = math.fsum(weights)
    return [weight / total for weight in weights]


def _require_csp(request: GenerationRequest) -> None:  # type: ignore[type-arg]
    if request.mode is not GenerationMode.CSP:
        raise DomainError("a CSP cover protocol requires a CSP request")


def allocate_top_class_covers(
    generator: LearnedCrystalGenerator,
    request: GenerationRequest,  # type: ignore[type-arg]
    allocation: TopClassAllocation | None = None,
) -> AllocatedCovers:
    """The covers of ``request`` under ``top-classes-v1`` (module docstring)."""

    _require_csp(request)
    allocation = allocation or TopClassAllocation()
    sampler = generator._cover_sampler  # the generator's own masked selector law
    composition = request.composition
    condition = request.primitive_atom_count

    def accept(cover: ContinuousCover) -> bool:
        return generic_hidden_translation_index(cover, sampler.catalogue) == 1

    result = top_cover_classes(
        sampler,
        composition,
        request.samples,
        class_size_bound=allocation.class_size_bound,
        primitive_atom_count=condition,
        max_covers=allocation.max_covers,
        accept=None if condition is None else accept,
    )
    if not result.classes:
        raise InvariantViolation("no admissible cover class for the request")
    masses = tuple(item.log_mass for item in result.classes)
    counts = allocate_attempts(masses, float(allocation.success), request.samples)
    plan = attempt_plan(counts)
    if len(plan) != request.samples:
        raise InvariantViolation("the allocation does not spend every attempt")
    samples: list[NeuralCoverSample] = []
    members: list[int] = []
    children = np.random.SeedSequence(request.seed).spawn(request.samples)
    for child, index in zip(children, plan, strict=True):
        stream = int(child.generate_state(4, dtype=np.uint64)[2])
        chosen_class = result.classes[index]
        weights = member_probabilities(chosen_class.member_log_probabilities)
        chosen = int(np.random.Generator(np.random.PCG64(stream)).choice(len(weights),
                                                                          p=weights))
        samples.append(
            sampler.cover_sample(
                composition, chosen_class.members[chosen], primitive_atom_count=condition
            )
        )
        members.append(chosen)
    return AllocatedCovers(
        cover_samples=tuple(samples),
        class_ranks=tuple(index + 1 for index in plan),
        members=tuple(members),
        allocation=tuple(counts),
        class_log_masses=masses,
        certified=result.certified,
        covers_examined=result.covers_examined,
    )


def sample_csp_attempts(
    generator: LearnedCrystalGenerator,
    request: GenerationRequest,  # type: ignore[type-arg]
    *,
    cover_protocol: str = DEFAULT_CSP_COVER_PROTOCOL,
    allocation: TopClassAllocation | None = None,
) -> tuple[tuple[LearnedGenerationTrace, ...], AllocatedCovers | None]:
    """The attempts of a CSP request under ``cover_protocol``, with the allocation if any."""

    _require_csp(request)
    if cover_protocol == IID_V1:
        return generator.sample(request), None
    if cover_protocol != TOP_CLASSES_V1:
        raise DomainError(f"cover_protocol must be one of {CSP_COVER_PROTOCOLS}")
    allocated = allocate_top_class_covers(generator, request, allocation)
    return generator.sample_given_covers(request, allocated.cover_samples), allocated


__all__ = [
    "CSP_COVER_PROTOCOLS",
    "DEFAULT_CSP_COVER_PROTOCOL",
    "IID_V1",
    "TOP_CLASSES_V1",
    "AllocatedCovers",
    "TopClassAllocation",
    "allocate_top_class_covers",
    "attempt_plan",
    "member_probabilities",
    "sample_csp_attempts",
]
