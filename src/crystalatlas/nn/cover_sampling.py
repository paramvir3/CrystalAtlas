"""Rejection-free neural sampling over exact arithmetic cover fibres."""

from __future__ import annotations

import heapq
import itertools
import math
from collections import Counter, OrderedDict
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, replace

import numpy as np

from .._optional import require_torch
from ..catalogue import CertifiedCatalogue, SpaceGroupSetting
from ..composition import Composition
from ..constraints import OccupationTable, RowAction, SuffixReachability, WyckoffRowSpec
from ..cover import canonical_rows
from ..cover_legality import (
    AtomBound,
    PrimitiveCountCondition,
    centring_multiplier,
    feasible_formula_units,
    generic_hidden_translation_index,
    legal_groups,
    legal_multipliers,
    legal_settings,
)
from ..errors import DomainError, InvariantViolation, ResourceLimitError
from ..geometry import ContinuousCover, OrbitType
from ..symmetry_descriptors import (
    ROW_GEOMETRY_DESCRIPTOR_DIM,
    ROW_SITE_DESCRIPTOR_DIM,
    row_geometry_descriptor,
    row_site_descriptor,
)
from .selector import GROUP_FIRST, ArithmeticCoverSelector

torch = require_torch()
Tensor = torch.Tensor


def operation_derived_row_features(
    setting: SpaceGroupSetting,
    rows: Sequence[WyckoffRowSpec],
    *,
    feature_dim: int,
    reference: Tensor,
    geometry: bool = False,
) -> Tensor:
    """Return the shared non-learned descriptor of each exact Wyckoff row.

    The base block is ``(log(1 + mu), d/3, log(1 + |S|), [d = 0])``.  A site
    block follows when ``feature_dim`` has room for it (review m1).  With
    ``geometry`` the exact-chart block of
    :func:`~crystalatlas.symmetry_descriptors.row_geometry_descriptor` follows
    (review 2026-10-29, M1); without it the output is the legacy one.
    """

    if not isinstance(setting, SpaceGroupSetting):
        raise TypeError("setting must be a SpaceGroupSetting")
    if feature_dim < 1:
        raise DomainError("row feature dimension must be positive")
    if not isinstance(geometry, bool):
        raise TypeError("geometry must be bool")
    geometry_dim = ROW_GEOMETRY_DESCRIPTOR_DIM if geometry else 0
    if feature_dim < 4 + geometry_dim:
        raise DomainError("row feature dimension cannot hold the geometry block")
    # The site block is keyed on the room left once the geometry block is
    # reserved, so (feature_dim, geometry) fixes the layout; legacy calls
    # (geometry=False) keep the old threshold.
    with_site = feature_dim - geometry_dim >= 4 + ROW_SITE_DESCRIPTOR_DIM
    features = reference.new_zeros(len(rows), feature_dim)
    for index, row_spec in enumerate(rows):
        row = setting.wyckoff(row_spec.label)
        values: tuple[float, ...] = (
            np.log1p(row.multiplicity),
            row.dimension / 3.0,
            np.log1p(row.site_symmetry_order),
            float(row.dimension == 0),
        )
        if with_site:
            # Site-symmetry type (review m1): rotation-type histogram of the
            # exact site stabilizer, shared by normalizer-equivalent rows.
            values = (*values, *row_site_descriptor(setting, row))
        if geometry:
            values = (*values, *row_geometry_descriptor(setting, row))
        limit = min(len(values), feature_dim)
        features[index, :limit] = reference.new_tensor(values[:limit])
    return features


@dataclass(frozen=True, slots=True)
class NeuralCoverSample:
    cover: ContinuousCover
    rows: tuple[WyckoffRowSpec, ...]
    occupation: OccupationTable
    log_probability: float
    generic_translation_rejections: int = 0
    """Tables rejected for a generic hidden translation (primitive-count track only).

    ``log_probability`` is that of the masked table law; under conditioning the
    exact conditional law also divides by the unnormalized acceptance mass,
    which is not computed.
    """


@dataclass(frozen=True, slots=True)
class FactorTemperatures:
    """Softmax temperature of each selector factor (review 2026-11-20, M6).

    Every factor divides its logits by its temperature before the exact masked
    softmax, so every legal action keeps a positive probability and the law
    stays normalized.  All ones is the trained law.  ``multiplier`` belongs to
    ``group-first-v1`` and ``nu`` to ``nu-first-v1``; the temperature of a
    factor the selector does not have must stay 1 (review 2026-11-20, C2).
    """

    nu: float = 1.0
    group: float = 1.0
    rows: float = 1.0
    multiplier: float = 1.0

    def __post_init__(self) -> None:
        for name in ("nu", "group", "rows", "multiplier"):
            value = getattr(self, name)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(float(value))
                or float(value) <= 0.0
            ):
                raise DomainError(f"temperature {name} must be finite and positive")


@dataclass(frozen=True, slots=True)
class CoverLogProbability:
    """Exact log-probability of one cover, split into its factors.

    ``nu-first-v1``: ``nu = log p(nu | c)``, ``group = log p(g | nu, c)`` and
    ``multiplier = 0``.  ``group-first-v1``: ``group = log p(g | c)``,
    ``multiplier = log p(m | g, c)`` and ``nu = 0``.  ``rows`` is
    ``sum_r log p(a_r | ...)`` in both.
    """

    nu: float
    group: float
    rows: float
    multiplier: float = 0.0

    @property
    def total(self) -> float:
        # Adding the absent factor's exact 0.0 last leaves the nu-first sum unchanged.
        return self.nu + self.group + self.rows + self.multiplier


@dataclass(frozen=True, slots=True)
class CoverDecisionLogits:
    """Masked logits and chosen index of every decision on one cover's path.

    Illegal actions carry ``-inf``.  Rows with one legal action are omitted:
    they contribute exactly zero at every temperature.  The log-probability at
    any :class:`FactorTemperatures` follows in closed form (:meth:`log_probability`),
    which makes temperature calibration cheap.  ``nu`` is ``None`` under
    ``group-first-v1``; ``multiplier`` is ``None`` under ``nu-first-v1`` and,
    under ``group-first-v1``, when ``M(g, c)`` has one element (for example on
    the primitive-count track), which also contributes exactly zero.
    """

    nu: tuple[Tensor, int] | None
    group: tuple[Tensor, int]
    rows: tuple[tuple[Tensor, int], ...]
    multiplier: tuple[Tensor, int] | None = None

    def log_probability(
        self, temperatures: FactorTemperatures | None = None
    ) -> CoverLogProbability:
        temperatures = temperatures or FactorTemperatures()
        _require_present_factor_temperatures(
            temperatures, "multiplier" if self.nu is not None else "nu"
        )

        def value(decision: tuple[Tensor, int] | None, temperature: float) -> float:
            if decision is None:
                return 0.0
            logits, index = decision
            return float(_factor_log_softmax(logits, temperature)[index])

        return CoverLogProbability(
            value(self.nu, temperatures.nu),
            value(self.group, temperatures.group),
            math.fsum(value(decision, temperatures.rows) for decision in self.rows),
            value(self.multiplier, temperatures.multiplier),
        )


def _require_present_factor_temperatures(
    temperatures: FactorTemperatures, absent: str
) -> None:
    """A temperature for a factor the selector does not have must be 1."""

    if getattr(temperatures, absent) != 1.0:
        raise DomainError(
            f"this selector factorization has no {absent} factor; its temperature must be 1"
        )


@dataclass(frozen=True, slots=True)
class RankedCover:
    """One cover of :meth:`NeuralCoverSampler.covers_by_probability`."""

    cover: ContinuousCover
    rows: tuple[WyckoffRowSpec, ...]
    occupation: OccupationTable
    log_probability: float
    frontier_log_bound: float
    """Upper bound on the log-probability of every cover not yet yielded."""


def _factor_log_softmax(logits: Tensor, temperature: float) -> Tensor:
    """Masked log-softmax at one temperature, clamped at zero.

    ``log_softmax`` can round a dominant action to a tiny positive value; the
    clamp keeps every path log-probability non-increasing along the selector
    tree, which the best-first search relies on.  It changes no value by more
    than one rounding error.
    """

    return torch.clamp(torch.log_softmax(logits / temperature, dim=-1), max=0.0)


def _table_cover(
    composition: Composition,
    nu: int,
    setting: SpaceGroupSetting,
    rows: Sequence[WyckoffRowSpec],
    actions: Sequence[RowAction],
) -> ContinuousCover:
    """The cover of one complete occupation table, orbits in row-then-species order."""

    orbit_types: list[OrbitType] = []
    for row, action in zip(rows, actions, strict=True):
        for z, count in zip(composition.support, action.counts, strict=True):
            orbit_types.extend(OrbitType(row.label, z) for _ in range(count))
    return ContinuousCover(nu, setting.key, composition, tuple(orbit_types))


class NeuralCoverSampler:
    """Bind learned scores to exact ``nu/group/suffix`` legality masks."""

    def __init__(
        self,
        model: ArithmeticCoverSelector,
        *,
        catalogue: CertifiedCatalogue | None = None,
        max_raw_atoms: int = 40,
        max_primitive_atoms: int | None = None,
        oracle_cache_size: int = 4096,
    ) -> None:
        if catalogue is None:
            raise DomainError(
                "NeuralCoverSampler requires an explicit certified catalogue"
            )
        if max_raw_atoms <= 0:
            raise DomainError("max_raw_atoms must be positive")
        if oracle_cache_size < 1:
            raise DomainError("oracle_cache_size must be positive")
        catalogue.validate()
        if model.config.num_space_groups < max(catalogue.supported_international_numbers):
            raise DomainError("selector group vocabulary cannot represent the catalogue")
        self.model = model
        self.catalogue = catalogue
        self.max_raw_atoms = int(max_raw_atoms)
        # Shared with the training targets, so both normalize over one support.
        self.atom_bound = AtomBound(
            conventional=self.max_raw_atoms, primitive=max_primitive_atoms
        )
        self.oracle_cache_size = int(oracle_cache_size)
        self._settings = tuple(
            sorted(catalogue.settings.values(), key=lambda item: item.international_number)
        )
        self._oracle_cache: OrderedDict[
            tuple[Composition, int, str], SuffixReachability
        ] = OrderedDict()

    def _oracle(
        self, composition: Composition, nu: int, setting: SpaceGroupSetting
    ) -> SuffixReachability:
        key = (composition, nu, setting.key)
        oracle = self._oracle_cache.get(key)
        if oracle is None:
            oracle = SuffixReachability(composition, nu, canonical_rows(setting))
            self._oracle_cache[key] = oracle
            if len(self._oracle_cache) > self.oracle_cache_size:
                self._oracle_cache.popitem(last=False)
        else:
            self._oracle_cache.move_to_end(key)
        return oracle

    def feasible_nu(
        self, composition: Composition, condition: PrimitiveCountCondition | None = None
    ) -> tuple[int, ...]:
        return feasible_formula_units(
            composition,
            self._settings,
            max_formula_units=self.model.config.num_nu_choices,
            bound=self.atom_bound,
            oracle=self._oracle,
            condition=condition,
        )

    @property
    def group_first(self) -> bool:
        """Whether the selector draws ``g``, then ``m``, then the rows (review C2)."""

        return self.model.config.factorization == GROUP_FIRST

    def legal_groups(
        self, composition: Composition, condition: PrimitiveCountCondition | None = None
    ) -> tuple[SpaceGroupSetting, ...]:
        """``G(c)``: the settings with at least one legal ``nu`` (``group-first-v1`` mask)."""

        return legal_groups(
            composition,
            self._settings,
            max_formula_units=self.model.config.num_nu_choices,
            bound=self.atom_bound,
            oracle=self._oracle,
            condition=condition,
        )

    def legal_multipliers(
        self,
        composition: Composition,
        setting: SpaceGroupSetting,
        condition: PrimitiveCountCondition | None = None,
    ) -> tuple[int, ...]:
        """``M(g, c)``: the ``m`` with ``(I_g m, g)`` legal (``group-first-v1`` mask)."""

        return legal_multipliers(
            composition,
            setting,
            max_formula_units=self.model.config.num_nu_choices,
            bound=self.atom_bound,
            oracle=self._oracle,
            condition=condition,
        )

    @staticmethod
    def _draw(
        logits: Tensor,
        *,
        temperature: float,
        generator: torch.Generator | None,
    ) -> tuple[int, float]:
        tempered = logits / temperature
        probabilities = torch.softmax(tempered, dim=-1)
        index = int(torch.multinomial(probabilities, 1, generator=generator).item())
        return index, float(torch.log_softmax(tempered, dim=-1)[index].item())

    def _row_features(
        self, setting: SpaceGroupSetting, rows: Sequence[WyckoffRowSpec], reference: Tensor
    ) -> Tensor:
        return operation_derived_row_features(
            setting,
            rows,
            feature_dim=self.model.config.row_feature_dim,
            reference=reference,
            geometry=self.model.config.row_geometry_features,
        )

    @torch.no_grad()
    def sample(
        self,
        composition: Composition,
        *,
        temperature: float = 1.0,
        generator: torch.Generator | None = None,
        device: torch.device | None = None,
        primitive_atom_count: int | None = None,
        max_table_attempts: int = 64,
    ) -> NeuralCoverSample:
        """Sample one exact cover; optionally condition on the primitive atom count.

        With ``primitive_atom_count`` the (nu, G) masks enforce
        ``nu |c| = I_G N_prim`` (review M6), and whole tables whose generic hidden
        translation index exceeds one are rejected and redrawn.  Without it the
        legacy masks and random stream are unchanged.  Under ``group-first-v1``
        the condition reads ``m |c| = N_prim``: ``M(g, c)`` has one element, so
        ``p(m | g, c) = 1`` is not drawn and adds exactly zero.
        """

        condition = (
            None if primitive_atom_count is None
            else PrimitiveCountCondition(primitive_atom_count)
        )
        for attempt in range(max_table_attempts):
            sample = self._sample_once(
                composition,
                temperature=temperature,
                generator=generator,
                device=device,
                condition=condition,
            )
            if condition is None:
                return sample
            if generic_hidden_translation_index(sample.cover, self.catalogue) == 1:
                return replace(sample, generic_translation_rejections=attempt)
        raise InvariantViolation(
            "every sampled table carried a generic hidden translation; the primitive "
            "count is not attainable within the table-attempt budget"
        )

    def _sample_once(
        self,
        composition: Composition,
        *,
        temperature: float,
        generator: torch.Generator | None,
        device: torch.device | None,
        condition: PrimitiveCountCondition | None,
    ) -> NeuralCoverSample:
        if not isinstance(composition, Composition):
            raise TypeError("composition must be a Composition")
        if temperature <= 0.0:
            raise ValueError("temperature must be positive")
        if self.group_first:
            return self._sample_once_group_first(
                composition,
                temperature=temperature,
                generator=generator,
                device=device,
                condition=condition,
            )
        target_device = device or next(self.model.parameters()).device
        dtype = next(self.model.parameters()).dtype
        atomic_numbers = torch.as_tensor(
            [composition.support], dtype=torch.long, device=target_device
        )
        counts = torch.as_tensor(
            [composition.coefficients], dtype=dtype, device=target_device
        )
        context = self.model.encode_composition(atomic_numbers, counts)
        feasible_nu = self.feasible_nu(composition, condition)
        if not feasible_nu:
            raise InvariantViolation("no formula-unit multiplier has an arithmetic cover")
        nu_mask = torch.zeros(
            (1, self.model.config.num_nu_choices),
            dtype=torch.bool,
            device=target_device,
        )
        for nu in feasible_nu:
            nu_mask[0, nu - 1] = True
        nu_logits = self.model.nu_logits(context, legal_mask=nu_mask)[0]
        nu_index, log_probability = self._draw(
            nu_logits, temperature=temperature, generator=generator
        )
        nu = nu_index + 1

        group_mask = torch.zeros(
            (1, self.model.config.num_space_groups),
            dtype=torch.bool,
            device=target_device,
        )
        reachable: dict[int, SuffixReachability] = {}
        for setting in legal_settings(
            composition,
            nu,
            self._settings,
            bound=self.atom_bound,
            oracle=self._oracle,
            condition=condition,
        ):
            group_index = setting.international_number - 1
            group_mask[0, group_index] = True
            reachable[group_index] = self._oracle(composition, nu, setting)
        group_logits = self.model.group_logits(
            context,
            torch.as_tensor([nu_index], dtype=torch.long, device=target_device),
            legal_mask=group_mask,
        )[0]
        group_index, group_log_probability = self._draw(
            group_logits, temperature=temperature, generator=generator
        )
        log_probability += group_log_probability
        try:
            oracle = reachable[group_index]
        except KeyError as exc:  # guarded by the exact group mask
            raise RuntimeError("selector sampled a masked arithmetic group") from exc
        setting = self.catalogue.get(group_index + 1)
        return self._sample_rows(
            composition,
            setting,
            oracle,
            nu_index,
            group_index,
            context,
            atomic_numbers,
            log_probability,
            dtype=dtype,
            device=target_device,
            temperature=temperature,
            generator=generator,
        )

    def _sample_once_group_first(
        self,
        composition: Composition,
        *,
        temperature: float,
        generator: torch.Generator | None,
        device: torch.device | None,
        condition: PrimitiveCountCondition | None,
    ) -> NeuralCoverSample:
        """Draw ``g ~ p(g | c)`` on ``G(c)``, ``m ~ p(m | g, c)`` on ``M(g, c)``, then the rows.

        A singleton ``M(g, c)`` is not drawn: it adds exactly ``log 1 = 0``.
        """

        target_device, dtype, atomic_numbers, context = self._decision_inputs(
            composition, device
        )
        group_logits, legal = self._marginal_group_logits(composition, condition, context)
        group_index, log_probability = self._draw(
            group_logits, temperature=temperature, generator=generator
        )
        try:
            setting = legal[group_index]
        except KeyError as exc:  # guarded by the exact group mask
            raise RuntimeError("selector sampled a masked arithmetic group") from exc
        multipliers = self.legal_multipliers(composition, setting, condition)
        if len(multipliers) == 1:
            multiplier = multipliers[0]
        else:
            multiplier_index, multiplier_log_probability = self._draw(
                self._multiplier_logits(group_index, multipliers, context),
                temperature=temperature,
                generator=generator,
            )
            multiplier = multiplier_index + 1
            if multiplier not in multipliers:  # guarded by the exact multiplier mask
                raise RuntimeError("selector sampled a masked multiplier")
            log_probability += multiplier_log_probability
        oracle = self._oracle(composition, setting.centering_index * multiplier, setting)
        return self._sample_rows(
            composition,
            setting,
            oracle,
            multiplier - 1,
            group_index,
            context,
            atomic_numbers,
            log_probability,
            dtype=dtype,
            device=target_device,
            temperature=temperature,
            generator=generator,
        )

    def _sample_rows(
        self,
        composition: Composition,
        setting: SpaceGroupSetting,
        oracle: SuffixReachability,
        count_index: int,
        group_index: int,
        context: Tensor,
        atomic_numbers: Tensor,
        log_probability: float,
        *,
        dtype: torch.dtype,
        device: torch.device,
        temperature: float,
        generator: torch.Generator | None,
    ) -> NeuralCoverSample:
        """Draw every row of ``oracle``'s fibre; ``count_index`` is ``nu - 1`` or ``m - 1``.

        ``log_probability`` (the head factors) is continued in draw order.
        """

        target_device = device
        rows = oracle.rows
        row_features = self._row_features(setting, rows, context).unsqueeze(0)
        previous = torch.zeros(
            (1, len(rows), len(composition)), dtype=dtype, device=target_device
        )
        residual = oracle.initial_residual
        selected_actions: list[RowAction] = []
        count_tensor = torch.as_tensor([count_index], dtype=torch.long, device=target_device)
        group_tensor = torch.as_tensor([group_index], dtype=torch.long, device=target_device)
        for row_index in range(len(rows)):
            allowed = oracle.allowed_actions(row_index, residual)
            if not allowed:
                raise RuntimeError("reachable suffix state had no legal row action")
            action_count = max(len(allowed), 1)
            candidates = torch.zeros(
                (1, len(rows), action_count, len(composition)),
                dtype=dtype,
                device=target_device,
            )
            legal = torch.zeros(
                (1, len(rows), action_count), dtype=torch.bool, device=target_device
            )
            # Past/future rows get a harmless singleton because their logits are
            # ignored. Causal hidden state at row_index sees only selected past.
            legal[:, :, 0] = True
            for candidate_index, action in enumerate(allowed):
                candidates[0, row_index, candidate_index] = torch.as_tensor(
                    action.counts, dtype=dtype, device=target_device
                )
                legal[0, row_index, candidate_index] = True
            logits = self.model.row_logits(
                context,
                count_tensor,
                group_tensor,
                atomic_numbers,
                row_features,
                previous,
                candidates,
                legal_mask=legal,
            )[0, row_index]
            selected_index, action_log_probability = self._draw(
                logits, temperature=temperature, generator=generator
            )
            if selected_index >= len(allowed):
                raise RuntimeError("selector sampled a padded row action")
            action = allowed[selected_index]
            log_probability += action_log_probability
            selected_actions.append(action)
            previous[0, row_index] = torch.as_tensor(
                action.counts, dtype=dtype, device=target_device
            )
            residual = oracle.advance(
                row_index, residual, action, require_completion_safe=True
            )
        occupation = OccupationTable(tuple(selected_actions))
        if not oracle.accepts(occupation):
            raise RuntimeError("neural cover path failed the exact suffix oracle")
        cover = _table_cover(composition, oracle.multiplier, setting, rows, occupation.actions)
        return NeuralCoverSample(
            cover=cover,
            rows=rows,
            occupation=occupation,
            log_probability=log_probability,
        )

    # ------------------------------------------------------------------
    # Exact evaluation and exact enumeration (review 2026-11-20, M6).  These
    # methods draw no random number and leave ``sample`` untouched.  The
    # primitive-count condition enters through the same masks as ``sample``;
    # its extra rejection of tables with a generic hidden translation is a
    # rejection step outside this masked law and is not applied here.
    # ------------------------------------------------------------------

    def _decision_inputs(
        self, composition: Composition, device: torch.device | None
    ) -> tuple[torch.device, torch.dtype, Tensor, Tensor]:
        if not isinstance(composition, Composition):  # the exact methods' own guard
            raise TypeError("composition must be a Composition")
        target_device = device or next(self.model.parameters()).device
        dtype = next(self.model.parameters()).dtype
        atomic_numbers = torch.as_tensor(
            [composition.support], dtype=torch.long, device=target_device
        )
        counts = torch.as_tensor([composition.coefficients], dtype=dtype, device=target_device)
        context = self.model.encode_composition(atomic_numbers, counts)
        return target_device, dtype, atomic_numbers, context

    def _nu_logits(
        self,
        composition: Composition,
        condition: PrimitiveCountCondition | None,
        context: Tensor,
    ) -> tuple[Tensor, tuple[int, ...]]:
        feasible = self.feasible_nu(composition, condition)
        if not feasible:
            raise InvariantViolation("no formula-unit multiplier has an arithmetic cover")
        mask = torch.zeros(
            (1, self.model.config.num_nu_choices), dtype=torch.bool, device=context.device
        )
        for nu in feasible:
            mask[0, nu - 1] = True
        return self.model.nu_logits(context, legal_mask=mask)[0], feasible

    def _nu_log_probabilities(
        self,
        composition: Composition,
        condition: PrimitiveCountCondition | None,
        context: Tensor,
        temperature: float,
    ) -> dict[int, float]:
        logits, feasible = self._nu_logits(composition, condition, context)
        values = _factor_log_softmax(logits, temperature)
        return {nu: float(values[nu - 1]) for nu in feasible}

    def _group_logits(
        self,
        composition: Composition,
        nu: int,
        condition: PrimitiveCountCondition | None,
        context: Tensor,
    ) -> tuple[Tensor, dict[int, SuffixReachability]]:
        mask = torch.zeros(
            (1, self.model.config.num_space_groups), dtype=torch.bool, device=context.device
        )
        reachable: dict[int, SuffixReachability] = {}
        for setting in legal_settings(
            composition,
            nu,
            self._settings,
            bound=self.atom_bound,
            oracle=self._oracle,
            condition=condition,
        ):
            index = setting.international_number - 1
            mask[0, index] = True
            reachable[index] = self._oracle(composition, nu, setting)
        if not reachable:
            raise InvariantViolation("a feasible multiplier has no legal group")
        logits = self.model.group_logits(
            context,
            torch.as_tensor([nu - 1], dtype=torch.long, device=context.device),
            legal_mask=mask,
        )[0]
        return logits, reachable

    def _group_log_probabilities(
        self,
        composition: Composition,
        nu: int,
        condition: PrimitiveCountCondition | None,
        context: Tensor,
        temperature: float,
    ) -> dict[int, tuple[float, SuffixReachability]]:
        """``{group index: (log p(g | nu, c), suffix oracle)}`` over the legal groups."""

        logits, reachable = self._group_logits(composition, nu, condition, context)
        values = _factor_log_softmax(logits, temperature)
        return {index: (float(values[index]), oracle) for index, oracle in reachable.items()}

    def _marginal_group_logits(
        self,
        composition: Composition,
        condition: PrimitiveCountCondition | None,
        context: Tensor,
    ) -> tuple[Tensor, dict[int, SpaceGroupSetting]]:
        """Masked logits of ``p(g | c)`` on ``G(c)`` and the legal settings by index."""

        mask = torch.zeros(
            (1, self.model.config.num_space_groups), dtype=torch.bool, device=context.device
        )
        legal: dict[int, SpaceGroupSetting] = {}
        for setting in self.legal_groups(composition, condition):
            index = setting.international_number - 1
            mask[0, index] = True
            legal[index] = setting
        if not legal:
            raise InvariantViolation("no space group has an arithmetic cover")
        return self.model.marginal_group_logits(context, legal_mask=mask)[0], legal

    def _marginal_group_log_probabilities(
        self,
        composition: Composition,
        condition: PrimitiveCountCondition | None,
        context: Tensor,
        temperature: float,
    ) -> dict[int, tuple[float, SpaceGroupSetting]]:
        """``{group index: (log p(g | c), setting)}`` over ``G(c)``."""

        logits, legal = self._marginal_group_logits(composition, condition, context)
        values = _factor_log_softmax(logits, temperature)
        return {index: (float(values[index]), setting) for index, setting in legal.items()}

    def _multiplier_logits(
        self, group_index: int, multipliers: Sequence[int], context: Tensor
    ) -> Tensor:
        """Masked logits of ``p(m | g, c)`` on ``M(g, c) = multipliers``."""

        mask = torch.zeros(
            (1, self.model.config.num_nu_choices), dtype=torch.bool, device=context.device
        )
        for multiplier in multipliers:
            mask[0, multiplier - 1] = True
        return self.model.multiplier_logits(
            context,
            torch.as_tensor([group_index], dtype=torch.long, device=context.device),
            legal_mask=mask,
        )[0]

    def _multiplier_log_probabilities(
        self,
        group_index: int,
        multipliers: Sequence[int],
        context: Tensor,
        temperature: float,
    ) -> dict[int, float]:
        """``{m: log p(m | g, c)}`` over ``M(g, c)``; a singleton is exactly ``{m: 0}``."""

        if len(multipliers) == 1:
            return {multipliers[0]: 0.0}
        values = _factor_log_softmax(
            self._multiplier_logits(group_index, multipliers, context), temperature
        )
        return {multiplier: float(values[multiplier - 1]) for multiplier in multipliers}

    def _row_logits(
        self,
        composition: Composition,
        count: int,
        group_index: int,
        rows: tuple[WyckoffRowSpec, ...],
        row_features: Tensor,
        atomic_numbers: Tensor,
        context: Tensor,
        prefix: Sequence[RowAction],
        allowed: Sequence[RowAction],
    ) -> Tensor:
        """Masked logits of ``allowed`` at row ``len(prefix)``; the tensors of ``sample``.

        ``count`` is the factorization's count decision: ``nu`` or ``m``.
        """

        row_index = len(prefix)
        dtype = context.dtype
        device = context.device
        species = len(composition)
        previous = torch.zeros((1, len(rows), species), dtype=dtype, device=device)
        for index, action in enumerate(prefix):
            previous[0, index] = torch.as_tensor(action.counts, dtype=dtype, device=device)
        candidates = torch.zeros(
            (1, len(rows), len(allowed), species), dtype=dtype, device=device
        )
        legal = torch.zeros((1, len(rows), len(allowed)), dtype=torch.bool, device=device)
        legal[:, :, 0] = True
        for candidate_index, action in enumerate(allowed):
            candidates[0, row_index, candidate_index] = torch.as_tensor(
                action.counts, dtype=dtype, device=device
            )
            legal[0, row_index, candidate_index] = True
        return self.model.row_logits(
            context,
            torch.as_tensor([count - 1], dtype=torch.long, device=device),
            torch.as_tensor([group_index], dtype=torch.long, device=device),
            atomic_numbers,
            row_features,
            previous,
            candidates,
            legal_mask=legal,
        )[0, row_index]

    def _row_log_probabilities(
        self,
        composition: Composition,
        count: int,
        group_index: int,
        rows: tuple[WyckoffRowSpec, ...],
        row_features: Tensor,
        atomic_numbers: Tensor,
        context: Tensor,
        prefix: Sequence[RowAction],
        allowed: Sequence[RowAction],
        temperature: float,
    ) -> list[float]:
        """Log-probabilities of ``allowed`` at row ``len(prefix)``, as in ``sample``."""

        logits = self._row_logits(
            composition,
            count,
            group_index,
            rows,
            row_features,
            atomic_numbers,
            context,
            prefix,
            allowed,
        )
        values = _factor_log_softmax(logits, temperature)
        return [float(values[index]) for index in range(len(allowed))]

    def decision_logits(
        self,
        composition: Composition,
        cover: ContinuousCover,
        *,
        primitive_atom_count: int | None = None,
        device: torch.device | None = None,
    ) -> CoverDecisionLogits:
        """Masked logits of every decision on ``cover``'s path, teacher-forced.

        Each row is scored with the same tensors as :meth:`sample`.  A cover
        outside the legal support raises ``DomainError``.
        """

        return self._teacher_forced(
            composition, cover, primitive_atom_count=primitive_atom_count, device=device
        )[0]

    def cover_sample(
        self,
        composition: Composition,
        cover: ContinuousCover,
        *,
        primitive_atom_count: int | None = None,
        device: torch.device | None = None,
    ) -> NeuralCoverSample:
        """The record :meth:`sample` returns when it draws ``cover``.

        ``rows`` and ``occupation`` are those of the sampler's own path to the
        cover, and ``log_probability`` is the exact masked ``log pi(cover | c)``,
        equal to the value :meth:`sample` accumulates up to float rounding.  It
        hands chosen covers (for example members of the exact top-K classes) to
        ``LearnedCrystalGenerator.sample_given_covers``.  A cover outside the
        legal support raises ``DomainError``.
        """

        decisions, rows, actions = self._teacher_forced(
            composition, cover, primitive_atom_count=primitive_atom_count, device=device
        )
        return NeuralCoverSample(
            cover=cover,
            rows=rows,
            occupation=OccupationTable(actions),
            log_probability=decisions.log_probability().total,
        )

    @torch.no_grad()
    def _teacher_forced(
        self,
        composition: Composition,
        cover: ContinuousCover,
        *,
        primitive_atom_count: int | None,
        device: torch.device | None,
    ) -> tuple[CoverDecisionLogits, tuple[WyckoffRowSpec, ...], tuple[RowAction, ...]]:
        """Decision logits, rows and row actions of ``cover``'s path."""

        if not isinstance(cover, ContinuousCover) or cover.composition != composition:
            raise DomainError("the cover must belong to the requested composition")
        condition = (
            None if primitive_atom_count is None
            else PrimitiveCountCondition(primitive_atom_count)
        )
        _, _, atomic_numbers, context = self._decision_inputs(composition, device)
        if self.group_first:
            return self._teacher_forced_group_first(
                composition, cover, condition, atomic_numbers, context
            )
        nu_logits, feasible = self._nu_logits(composition, condition, context)
        if cover.nu not in feasible:
            raise DomainError("the cover's multiplier is outside the legal support")
        setting = self.catalogue.get(cover.space_group)
        group_index = setting.international_number - 1
        group_logits, reachable = self._group_logits(composition, cover.nu, condition, context)
        if group_index not in reachable:
            raise DomainError("the cover's group is outside the legal support")
        decisions, rows, targets = self._teacher_forced_rows(
            composition,
            cover,
            setting,
            reachable[group_index],
            cover.nu,
            atomic_numbers,
            context,
        )
        return (
            CoverDecisionLogits(
                nu=(nu_logits.detach().cpu(), cover.nu - 1),
                group=(group_logits.detach().cpu(), group_index),
                rows=decisions,
            ),
            rows,
            targets,
        )

    def _teacher_forced_group_first(
        self,
        composition: Composition,
        cover: ContinuousCover,
        condition: PrimitiveCountCondition | None,
        atomic_numbers: Tensor,
        context: Tensor,
    ) -> tuple[CoverDecisionLogits, tuple[WyckoffRowSpec, ...], tuple[RowAction, ...]]:
        """``_teacher_forced`` on the path ``g``, ``m = nu / I_g``, rows."""

        group_logits, legal = self._marginal_group_logits(composition, condition, context)
        setting = self.catalogue.get(cover.space_group)
        group_index = setting.international_number - 1
        if group_index not in legal:
            raise DomainError("the cover's group is outside the legal support")
        multiplier = centring_multiplier(cover.nu, setting.centering_index)
        multipliers = self.legal_multipliers(composition, setting, condition)
        if multiplier not in multipliers:
            raise DomainError("the cover's multiplier is outside the legal support")
        multiplier_decision = (
            None
            if len(multipliers) == 1
            else (
                self._multiplier_logits(group_index, multipliers, context).detach().cpu(),
                multiplier - 1,
            )
        )
        decisions, rows, targets = self._teacher_forced_rows(
            composition,
            cover,
            setting,
            self._oracle(composition, cover.nu, setting),
            multiplier,
            atomic_numbers,
            context,
        )
        return (
            CoverDecisionLogits(
                nu=None,
                group=(group_logits.detach().cpu(), group_index),
                rows=decisions,
                multiplier=multiplier_decision,
            ),
            rows,
            targets,
        )

    def _teacher_forced_rows(
        self,
        composition: Composition,
        cover: ContinuousCover,
        setting: SpaceGroupSetting,
        oracle: SuffixReachability,
        count: int,
        atomic_numbers: Tensor,
        context: Tensor,
    ) -> tuple[
        tuple[tuple[Tensor, int], ...], tuple[WyckoffRowSpec, ...], tuple[RowAction, ...]
    ]:
        """Row decisions of ``cover`` in ``oracle``'s fibre; ``count`` is ``nu`` or ``m``."""

        group_index = setting.international_number - 1
        rows = oracle.rows
        counts = Counter((orbit.wyckoff_label, orbit.atomic_number) for orbit in cover.orbits)
        targets = [
            RowAction(tuple(counts[(row.label, z)] for z in composition.support))
            for row in rows
        ]
        if sum(counts.values()) != sum(action.number_of_orbits for action in targets):
            raise DomainError("the cover names a row outside its setting")
        row_features = self._row_features(setting, rows, context).unsqueeze(0)
        residual = oracle.initial_residual
        decisions: list[tuple[Tensor, int]] = []
        for row_index, target in enumerate(targets):
            allowed = oracle.allowed_actions(row_index, residual)
            if target not in allowed:
                raise DomainError("the cover leaves the exact completion support")
            if len(allowed) > 1:
                logits = self._row_logits(
                    composition,
                    count,
                    group_index,
                    rows,
                    row_features,
                    atomic_numbers,
                    context,
                    targets[:row_index],
                    allowed,
                )
                decisions.append((logits.detach().cpu(), allowed.index(target)))
            residual = oracle.advance(row_index, residual, target, require_completion_safe=True)
        if not oracle.accepts(OccupationTable(tuple(targets))):
            raise DomainError("the cover leaves the exact completion support")
        return tuple(decisions), rows, tuple(targets)

    def cover_log_probability(
        self,
        composition: Composition,
        cover: ContinuousCover,
        *,
        primitive_atom_count: int | None = None,
        temperatures: FactorTemperatures | None = None,
        device: torch.device | None = None,
    ) -> CoverLogProbability:
        """Exact ``log pi(cover | c)`` of the masked law, per factor.

        The sum equals the ``log_probability`` that :meth:`sample` reports for
        this cover.  A row with a single legal action contributes exactly zero.
        """

        return self.decision_logits(
            composition, cover, primitive_atom_count=primitive_atom_count, device=device
        ).log_probability(temperatures)

    def covers_by_probability(
        self,
        composition: Composition,
        *,
        primitive_atom_count: int | None = None,
        temperatures: FactorTemperatures | None = None,
        device: torch.device | None = None,
        max_expansions: int | None = None,
    ) -> Iterator[RankedCover]:
        """Every legal cover in exactly non-increasing probability order.

        Best-first search on the selector's decision tree: ``nu``, then the
        group, then each row (``nu-first-v1``), or the group, then ``m``, then
        each row (``group-first-v1``).  A child's log-probability never exceeds its
        parent's, so the largest entry of the frontier bounds every cover not yet
        yielded; a complete cover is yielded only when it is the largest entry.
        Ties are broken by insertion order, so the order is deterministic.  Rows
        and multipliers with one legal action are crossed without a network call.
        ``max_expansions`` bounds the number of network calls and raises
        ``ResourceLimitError`` when it is exceeded.
        """

        if max_expansions is not None and (
            isinstance(max_expansions, bool)
            or not isinstance(max_expansions, int)
            or max_expansions < 1
        ):
            raise DomainError("max_expansions must be a positive integer or None")
        temperatures = temperatures or FactorTemperatures()
        _require_present_factor_temperatures(
            temperatures, "nu" if self.group_first else "multiplier"
        )
        condition = (
            None if primitive_atom_count is None
            else PrimitiveCountCondition(primitive_atom_count)
        )
        return self._covers_by_probability(
            composition, condition, temperatures, device, max_expansions
        )

    def _covers_by_probability(
        self,
        composition: Composition,
        condition: PrimitiveCountCondition | None,
        temperatures: FactorTemperatures,
        device: torch.device | None,
        max_expansions: int | None,
    ) -> Iterator[RankedCover]:
        with torch.no_grad():
            _, _, atomic_numbers, context = self._decision_inputs(composition, device)
        heap: list[tuple[float, int, tuple[object, ...]]] = []
        order = itertools.count()
        features: dict[int, Tensor] = {}

        def push(value: float, node: tuple[object, ...]) -> None:
            heapq.heappush(heap, (-value, next(order), node))

        push(0.0, ("root",))
        expansions = 0
        while heap:
            negative, _, node = heapq.heappop(heap)
            value = -negative
            kind = node[0]
            if kind == "done":
                # ``count`` is nu or m; the cover's nu is the fibre's own multiplier.
                _, count, group_index, oracle, actions = node
                occupation = OccupationTable(actions)  # type: ignore[arg-type]
                if not oracle.accepts(occupation):  # type: ignore[attr-defined]
                    raise InvariantViolation("best-first path failed the exact suffix oracle")
                setting = self.catalogue.get(int(group_index) + 1)  # type: ignore[arg-type]
                yield RankedCover(
                    cover=_table_cover(
                        composition,
                        oracle.multiplier,  # type: ignore[attr-defined]
                        setting,
                        oracle.rows,  # type: ignore[attr-defined]
                        occupation.actions,
                    ),
                    rows=oracle.rows,  # type: ignore[attr-defined]
                    occupation=occupation,
                    log_probability=value,
                    frontier_log_bound=-heap[0][0] if heap else -math.inf,
                )
                continue
            if max_expansions is not None and expansions >= max_expansions:
                raise ResourceLimitError("cover search exceeded max_expansions")
            with torch.no_grad():
                if kind == "root" and self.group_first:
                    expansions += 1
                    for group_index, (group_value, setting) in (
                        self._marginal_group_log_probabilities(
                            composition, condition, context, temperatures.group
                        ).items()
                    ):
                        push(value + group_value, ("group", group_index, setting))
                    continue
                if kind == "group":
                    group_index, group_setting = node[1], node[2]
                    if not isinstance(group_setting, SpaceGroupSetting):
                        raise InvariantViolation("a group node must carry its setting")
                    multipliers = self.legal_multipliers(composition, group_setting, condition)
                    if len(multipliers) > 1:
                        expansions += 1
                    for multiplier, multiplier_value in self._multiplier_log_probabilities(
                        int(group_index),  # type: ignore[call-overload]
                        multipliers,
                        context,
                        temperatures.multiplier,
                    ).items():
                        oracle = self._oracle(
                            composition,
                            group_setting.centering_index * multiplier,
                            group_setting,
                        )
                        push(
                            value + multiplier_value,
                            (
                                "rows",
                                multiplier,
                                group_index,
                                oracle,
                                (),
                                oracle.initial_residual,
                            ),
                        )
                    continue
                if kind == "root":
                    expansions += 1
                    for nu, nu_value in self._nu_log_probabilities(
                        composition, condition, context, temperatures.nu
                    ).items():
                        push(value + nu_value, ("nu", nu))
                    continue
                if kind == "nu":
                    expansions += 1
                    nu = int(node[1])  # type: ignore[call-overload]
                    for group_index, (group_value, oracle) in self._group_log_probabilities(
                        composition, nu, condition, context, temperatures.group
                    ).items():
                        push(
                            value + group_value,
                            ("rows", nu, group_index, oracle, (), oracle.initial_residual),
                        )
                    continue
                _, count, group_index, oracle, actions, residual = node
                rows = oracle.rows  # type: ignore[attr-defined]
                row_index = len(actions)  # type: ignore[arg-type]
                allowed = ()
                while row_index < len(rows):
                    allowed = oracle.allowed_actions(row_index, residual)  # type: ignore[attr-defined]
                    if len(allowed) != 1:
                        break
                    actions = (*actions, allowed[0])  # type: ignore[misc]
                    residual = oracle.advance(  # type: ignore[attr-defined]
                        row_index, residual, allowed[0], require_completion_safe=True
                    )
                    row_index += 1
                if row_index == len(rows):
                    push(value, ("done", count, group_index, oracle, actions))
                    continue
                if not allowed:
                    raise InvariantViolation("reachable suffix state had no legal row action")
                expansions += 1
                index = int(group_index)  # type: ignore[call-overload]
                if index not in features:
                    features[index] = self._row_features(
                        self.catalogue.get(index + 1), rows, context
                    ).unsqueeze(0)
                values = self._row_log_probabilities(
                    composition,
                    int(count),  # type: ignore[call-overload]
                    index,
                    rows,
                    features[index],
                    atomic_numbers,
                    context,
                    actions,  # type: ignore[arg-type]
                    allowed,
                    temperatures.rows,
                )
                for action, action_value in zip(allowed, values, strict=True):
                    push(
                        value + action_value,
                        (
                            "rows",
                            count,
                            group_index,
                            oracle,
                            (*actions, action),  # type: ignore[misc]
                            oracle.advance(  # type: ignore[attr-defined]
                                row_index, residual, action, require_completion_safe=True
                            ),
                        ),
                    )


__all__ = [
    "CoverDecisionLogits",
    "CoverLogProbability",
    "FactorTemperatures",
    "NeuralCoverSample",
    "NeuralCoverSampler",
    "RankedCover",
    "canonical_rows",
    "operation_derived_row_features",
]
