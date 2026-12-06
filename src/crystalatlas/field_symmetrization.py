"""Normalizer-exact geometry field by Reynolds averaging (review 2026-11-20, C3 Fix (a)).

``ModelConfig.geometry_field_symmetrization = "reynolds-v1"`` replaces the learned
intrinsic field ``v`` of a cover by its average over the cover's certified residual
gauge ``Gamma`` (theory 3.6, ``03_ARCHITECTURE.md``; the gauge of
``geometry_residual_gauge``, normalizer-v2 or normalizer-v3):

    v_bar(t, q) = (1/|Gamma|) sum_{gamma in Gamma} D_gamma^-1 v(t, gamma . q).

**Action** (row vectors, as everywhere in the package).  A residual element acts on
the latent state ``q = (z, eta)`` and, through its derivative, on velocities as

    gamma . (z, eta) = (z, eta M_gamma + m_gamma)   (mod Lambda),
    D_gamma (v_z, v_eta) = (v_z, v_eta M_gamma),

with ``M_gamma`` integral and unimodular
(:meth:`crystalatlas.residual_gauge.CoverResidualGauge.eta_action`).  ``z`` is fixed:
the physical map of ``gamma`` is a normalizer element ``g = (W, w)``,
``x -> x W + w``, whose ``W`` preserves every metric of the family,
``W G W^T = G`` (:mod:`crystalatlas.normalizer`), so the metric, and with it the
chart latent ``z`` (the chart is a bijection), is unchanged.  Time, composition and
cover are not acted on.  In space the crystal moves by ``r -> r Q_W + w L`` with
``Q_W = L^-1 W L`` orthogonal: ``Q_W Q_W^T = L^-1 W G W^T L^-T = I``.

**Group law.**  ``(gamma_1 gamma_2) . eta = (eta M_2 + m_2) M_1 + m_1``, so
``M_{gamma_1 gamma_2} = M_2 M_1`` and, as maps of velocities,
``D_{gamma_1 gamma_2} = D_{gamma_1} D_{gamma_2}``.

**Exact equivariance.**  For any ``gamma'`` substitute ``g = gamma gamma'``, a
bijection of ``Gamma``, and use ``D_{g gamma'^-1}^-1 = (D_g D_gamma'^-1)^-1 =
D_gamma' D_g^-1``:

    v_bar(t, gamma' q) = (1/|Gamma|) sum_gamma D_gamma^-1 v(t, gamma gamma' q)
                       = D_gamma' (1/|Gamma|) sum_g D_g^-1 v(t, g q)
                       = D_gamma' v_bar(t, q).

At a fixed point ``gamma q* = q*`` it follows that ``v_bar(t, q*) = D_gamma
v_bar(t, q*)``: the field lies in the fixed subspace of ``D_gamma``.  Theorem 2.7
then holds for the implementation: the flow commutes with ``Gamma``.  The
divergence of the average is the average of ``div v`` at the moved points
(``tr(D^-1 J D) = tr J``), which autograd evaluates through the average.

**One field call per linear class.**  Let ``H`` hold the elements whose physical map
is a translation modulo ``G`` (``W`` in the point group ``P_G``): per-orbit in-group
gauges, identical-orbit relabellings and normalizer translations.  For them
``x_a(gamma . eta) = x_{pi(a)}(eta) + w + tau(eta)`` identically in ``eta``, for a
permutation ``pi`` of the expanded atoms and a common translation ``tau`` (the
origin re-anchoring of polar settings), so the expansion matrices satisfy
``M_gamma A_a = A_{pi(a)} + c^T e``, a term common to all atoms.  The dense backbone
reads fractional differences, the lattice and orbit constants, and is permutation
equivariant, so its Cartesian vectors are permuted, ``s_a(gamma q) =
s_{pi(a)}(q)``; in the reduction (3.10), ``v = u M_gamma`` gives ``u M_gamma A_a L =
u A_{pi(a)} L + (u . c) e L``, whose common term the free translation absorbs, so
``v_eta(gamma q) = v_eta(q) M_gamma``; the pooled lattice head gives ``v_z(gamma q)
= v_z(q)``.  Hence ``v`` is ``H``-equivariant to rounding.  ``H`` is the kernel of
the homomorphism ``gamma -> W P_G``, hence normal; for ``h`` in ``H`` write
``gamma h = h' gamma`` with ``h'`` in ``H``:

    D_{gamma h}^-1 v(gamma h q) = (D_h' D_gamma)^-1 D_h' v(gamma q) = D_gamma^-1 v(gamma q).

The summand is constant on the cosets of ``H``, so the average over one action per
class ``W P_G`` of the cover's normalizer automorphisms, the linear quotient
``Gamma_lin`` of :func:`cover_linear_quotient`, is the full Reynolds average.  The
classes map onto ``Gamma / H`` by a homomorphism, whose fibres have one size, so the
average stays uniform even if two classes act alike on a special cover.  A field
with exact ``W`` equivariance would need no average; the dense backbone has none
(review P2: relative violation 1.45 for an axis map of a tetragonal cell).

``H`` is defined by the physical map, not by the torus action: a torus translation
can come from an improper element.  Under normalizer-v3 the improper part of P2_13
acts on 4a as ``x -> x + 1/4`` and ``x + 3/4``, which map a crystal onto its mirror
image; those are classes of their own, and the base field is not invariant under
them.  The physical translation ``x -> x + 1/2`` lies in ``H``.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

from ._optional import require_torch
from .algebra import IntegerMatrix
from .errors import DomainError, InvariantViolation
from .flow import FlowVelocity
from .residual_gauge import cover_residual_gauge

torch = require_torch()
Tensor = torch.Tensor

FIELD_SYMMETRIZATIONS: tuple[str, ...] = ("none", "reynolds-v1")
"""Values of ``ModelConfig.geometry_field_symmetrization``; ``none`` is the legacy field."""
REYNOLDS_RESIDUAL_GAUGES: tuple[str, ...] = ("normalizer-v2", "normalizer-v3")
"""Residual gauges whose group ``reynolds-v1`` averages over (proper; with improper)."""


def _integer_product(left: IntegerMatrix, right: IntegerMatrix) -> IntegerMatrix:
    return tuple(
        tuple(sum(left[i][k] * right[k][j] for k in range(3)) for j in range(3))
        for i in range(3)
    )


def linear_class(
    rotation: IntegerMatrix, point_group: Sequence[IntegerMatrix]
) -> IntegerMatrix:
    """Canonical member of the class ``W P_G``: the least ``W R`` over the point group.

    ``g = (W, w)`` normalizes ``G``, so ``W P_G = P_G W`` and the class is a coset.
    Two normalizer elements differ by a translation modulo ``G`` exactly when their
    classes agree.
    """

    return min(_integer_product(rotation, item) for item in point_group)


@dataclass(frozen=True)
class LinearQuotient:
    """One residual action ``eta -> eta M_k + m_k`` per class of ``Gamma / H``.

    ``matrices[K, d, d]``, ``shifts[K, d]`` and the exact integer ``inverses[K, d, d]``
    in float64; row 0 is the identity.  ``linear_classes[k]`` is the canonical
    ``W`` of class ``k`` (:func:`linear_class`).
    """

    matrices: np.ndarray
    shifts: np.ndarray
    inverses: np.ndarray
    linear_classes: tuple[IntegerMatrix, ...]

    @property
    def order(self) -> int:
        """``|Gamma_lin|``, the field calls one averaged evaluation costs."""

        return int(self.matrices.shape[0])


_QUOTIENTS: dict[tuple[object, ...], LinearQuotient] = {}


def cover_linear_quotient(layout: object, residual_gauge: str) -> LinearQuotient:
    """The cached linear quotient ``Gamma_lin`` of one cover's residual gauge.

    Every class ``W P_G`` of the cover's normalizer automorphisms
    (``CoverResidualGauge.normalizer_elements``) keeps the action of its first map,
    with the identity per-orbit gauges and relabelling.  A cover without free
    parameters has a one-point torus on which every action is the identity, so its
    quotient is the identity alone and the average is the field itself.
    """

    if residual_gauge not in REYNOLDS_RESIDUAL_GAUGES:
        raise DomainError(
            "reynolds-v1 averages over the normalizer-v2 or normalizer-v3 residual gauge"
        )
    setting = layout.setting  # type: ignore[attr-defined]
    key = (layout.cover, setting.key, setting.hall_symbol, residual_gauge)  # type: ignore[attr-defined]
    cached = _QUOTIENTS.get(key)
    if cached is not None:
        return cached
    gauge = cover_residual_gauge(layout, improper=residual_gauge == "normalizer-v3")
    dimension = int(layout.intrinsic_dimension)  # type: ignore[attr-defined]
    point_group = setting.point_group_rotations
    first: dict[IntegerMatrix, int] = {}
    for index, element in enumerate(gauge.normalizer_elements):
        first.setdefault(linear_class(element.rotation, point_group), index)
    if dimension == 0:
        first = dict(list(first.items())[:1])
    slots = len(gauge.orbit_choices)
    matrices, shifts, inverses = [], [], []
    for index in first.values():
        matrix, shift = gauge.eta_action([0] * slots, tuple(range(slots)), index)
        matrix = np.asarray(matrix, dtype=np.float64).reshape(dimension, dimension)
        inverse = np.rint(np.linalg.inv(matrix)) if dimension else matrix.copy()
        if not (
            np.array_equal(matrix, np.rint(matrix))
            and np.array_equal(matrix @ inverse, np.eye(dimension))
        ):
            raise InvariantViolation("a residual torus action is not integral and unimodular")
        matrices.append(matrix)
        shifts.append(np.mod(np.asarray(shift, dtype=np.float64).reshape(dimension), 1.0))
        inverses.append(inverse)
    if not (np.array_equal(matrices[0], np.eye(dimension)) and not shifts[0].any()):
        raise InvariantViolation("the first Reynolds representative must be the identity")
    quotient = LinearQuotient(
        matrices=np.stack(matrices).reshape(len(matrices), dimension, dimension),
        shifts=np.stack(shifts).reshape(len(shifts), dimension),
        inverses=np.stack(inverses).reshape(len(inverses), dimension, dimension),
        linear_classes=tuple(first),
    )
    for array in (quotient.matrices, quotient.shifts, quotient.inverses):
        array.setflags(write=False)
    _QUOTIENTS[key] = quotient
    return quotient


@dataclass(frozen=True)
class ReynoldsRows:
    """Field rows of a Reynolds average over ``B`` member states.

    Row ``r`` evaluates the field at ``gamma_r . q_{owner[r]}``.  The rows of member
    ``b`` are ``slots[b, :K_b]`` (padded by its first row) with ``weights[b, j] =
    1 / K_b`` (0 on padding), so that

        v_bar_b = sum_j weights[b, j] D_{gamma_{slots[b, j]}}^-1 v(row slots[b, j]).

    ``matrices[R, E, E]``, ``shifts[R, E]`` and ``inverses[R, E, E]`` are padded to the
    widest torus by the identity and zero, so padded coordinates stay where they
    are.  ``first[b]`` is the row of member ``b``'s identity action.
    """

    owner: Tensor
    matrices: Tensor
    shifts: Tensor
    inverses: Tensor
    slots: Tensor
    weights: Tensor
    first: Tensor

    @property
    def count(self) -> int:
        return int(self.owner.shape[0])

    def states(self, z: Tensor, eta: Tensor) -> tuple[Tensor, Tensor]:
        """``(z[owner], eta[owner] M_r + m_r)``, the moved states (not wrapped)."""

        moved = torch.matmul(eta[self.owner].unsqueeze(-2), self.matrices).squeeze(-2)
        return z[self.owner], moved + self.shifts

    def times(self, time: Tensor) -> Tensor:
        return time if time.ndim == 0 else time[self.owner]

    def average(self, z_velocity: Tensor, eta_velocity: Tensor) -> tuple[Tensor, Tensor]:
        """``sum_j w_bj (v_z, v_eta M^-1)`` of each member's rows."""

        pulled = torch.matmul(eta_velocity.unsqueeze(-2), self.inverses).squeeze(-2)
        weights = self.weights.to(dtype=z_velocity.dtype)[..., None]
        return (
            (z_velocity[self.slots] * weights).sum(dim=1),
            (pulled[self.slots] * weights).sum(dim=1),
        )


def reynolds_rows(
    quotients: Sequence[LinearQuotient],
    width: int,
    *,
    dtype: torch.dtype,
    device: torch.device,
) -> ReynoldsRows:
    """Rows of members with their own quotients, member-major, tori padded to ``width``."""

    if not quotients:
        raise ValueError("a Reynolds average needs at least one member")
    owner: list[int] = []
    matrices, shifts, inverses = [], [], []
    for member, quotient in enumerate(quotients):
        dimension = quotient.matrices.shape[-1]
        if dimension > width:
            raise ValueError("a member's torus is wider than the padded width")
        for k in range(quotient.order):
            owner.append(member)
            matrix = np.eye(width)
            inverse = np.eye(width)
            shift = np.zeros(width)
            matrix[:dimension, :dimension] = quotient.matrices[k]
            inverse[:dimension, :dimension] = quotient.inverses[k]
            shift[:dimension] = quotient.shifts[k]
            matrices.append(matrix)
            inverses.append(inverse)
            shifts.append(shift)
    orders = [quotient.order for quotient in quotients]
    widest = max(orders)
    starts = np.cumsum([0, *orders[:-1]])
    slots = np.asarray(
        [
            [start + min(j, order - 1) if j < order else start for j in range(widest)]
            for start, order in zip(starts, orders, strict=True)
        ],
        dtype=np.int64,
    )
    weights = np.asarray(
        [[1.0 / order if j < order else 0.0 for j in range(widest)] for order in orders]
    )

    def tensor(values: object, kind: torch.dtype) -> Tensor:
        return torch.as_tensor(np.asarray(values), dtype=kind, device=device)

    return ReynoldsRows(
        owner=tensor(owner, torch.long),
        matrices=tensor(matrices, dtype).reshape(len(owner), width, width),
        shifts=tensor(shifts, dtype).reshape(len(owner), width),
        inverses=tensor(inverses, dtype).reshape(len(owner), width, width),
        slots=tensor(slots, torch.long),
        weights=tensor(weights, dtype),
        first=tensor(starts, torch.long),
    )


@dataclass(frozen=True)
class QuotientTensors:
    """One cover's :class:`LinearQuotient` on a device, for rows built per call."""

    matrices: Tensor
    shifts: Tensor
    inverses: Tensor

    @property
    def order(self) -> int:
        return int(self.matrices.shape[0])

    def rows(self, members: int) -> ReynoldsRows:
        """Rows of ``members`` states of this cover, ``K`` consecutive rows each."""

        order = self.order
        device = self.matrices.device
        slots = torch.arange(members * order, device=device).reshape(members, order)
        return ReynoldsRows(
            owner=torch.arange(members, device=device).repeat_interleave(order),
            matrices=self.matrices.repeat(members, 1, 1),
            shifts=self.shifts.repeat(members, 1),
            inverses=self.inverses.repeat(members, 1, 1),
            slots=slots,
            weights=torch.full(
                (members, order), 1.0 / order, dtype=self.matrices.dtype, device=device
            ),
            first=slots[:, 0],
        )


def quotient_tensors(
    quotient: LinearQuotient, *, dtype: torch.dtype, device: torch.device
) -> QuotientTensors:
    """Device copies of the quotient (the cached arrays are read-only)."""

    return QuotientTensors(
        matrices=torch.tensor(quotient.matrices, dtype=dtype, device=device),
        shifts=torch.tensor(quotient.shifts, dtype=dtype, device=device),
        inverses=torch.tensor(quotient.inverses, dtype=dtype, device=device),
    )


@dataclass(frozen=True)
class ReynoldsFieldOutput:
    """The averaged velocity of each member and its coordinate metric.

    The metric is the base field's at the member's own state (the identity row);
    it is invariant, ``M G_eta M^T = G_eta``, and depends on ``z`` only.
    """

    lattice_velocity: Tensor
    intrinsic_velocity: Tensor
    coordinate_metric: Tensor


def average_output(rows: ReynoldsRows, output: object) -> ReynoldsFieldOutput:
    """Average a field output over ``rows`` (it must have ``rows.count`` rows)."""

    z_velocity, eta_velocity = rows.average(
        output.lattice_velocity,  # type: ignore[attr-defined]
        output.intrinsic_velocity,  # type: ignore[attr-defined]
    )
    return ReynoldsFieldOutput(
        z_velocity,
        eta_velocity,
        output.coordinate_metric[rows.first],  # type: ignore[attr-defined]
    )


def symmetrized_velocity(
    velocity: Callable[[Tensor, Tensor, Tensor], object],
    tensors: QuotientTensors,
) -> Callable[[Tensor, Tensor, Tensor], FlowVelocity]:
    """``v_bar`` of one cover, from a field ``velocity`` that accepts any number of rows.

    A batch of ``B`` states becomes one field call of ``B K`` rows.  Each averaged
    row depends on its own state only, which the replicated-batch divergence of
    :func:`crystalatlas.flow.log_density_transport` requires.
    """

    def averaged(time: Tensor, z: Tensor, eta: Tensor) -> FlowVelocity:
        rows = tensors.rows(int(z.shape[0]))
        z_rows, eta_rows = rows.states(z, eta)
        output = velocity(rows.times(time), z_rows, eta_rows)
        z_velocity, eta_velocity = rows.average(
            output.lattice_velocity,  # type: ignore[attr-defined]
            output.intrinsic_velocity,  # type: ignore[attr-defined]
        )
        return FlowVelocity(z_velocity, eta_velocity)

    return averaged


__all__ = [
    "FIELD_SYMMETRIZATIONS",
    "REYNOLDS_RESIDUAL_GAUGES",
    "LinearQuotient",
    "QuotientTensors",
    "ReynoldsFieldOutput",
    "ReynoldsRows",
    "average_output",
    "cover_linear_quotient",
    "linear_class",
    "quotient_tensors",
    "reynolds_rows",
    "symmetrized_velocity",
]
