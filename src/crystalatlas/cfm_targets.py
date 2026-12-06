"""Exact conditional (Rao--Blackwellized) targets of the geometry CFM objective.

Review 2026-11-20, finding M2.  Write ``X = (t, q_t, c)`` for what the field sees
and ``m`` for everything the objective draws before the base and the endpoint
noise: the record's latents ``(z_m, eta_m)`` after any basis augmentation, the
torus noise covariance ``Sigma`` evaluated there, and the residual action
``gamma: eta -> eta A + b``.  For ``T(X, m) = E[U | X, m]`` and every weight
``W`` that is a function of ``(X, m)`` (the current-state metrics of (1.37) are
functions of ``X``)

    E ||v(X) - U||_W^2 = E ||v(X) - T||_W^2 + E ||U - T||_W^2,

because ``E[(v - T)^T W (T - U) | X, m] = 0``.  The second term does not depend on
``v``, so regressing on ``T`` keeps the population minimizer of Theorem 2.9 and
gives unbiased gradients with smaller variance.  The identity needs the
production law: ``z_0 ~ N(0, I)`` and ``eta_0 ~ Haar`` independent of ``m`` and of
the endpoint noise (the ``independent`` coupling; ``gauge-ot-v1`` couples them).

**Lattice block.**  ``z_1 = z_m + sigma_z eps``, ``z_t = (1 - t) z_0 + t z_1`` and
``U_z = z_1 - z_0`` are jointly Gaussian given ``m``; the residual action does not
act on ``z``.  With ``v_t = (1 - t)^2 + t^2 sigma_z^2``,

    E[U_z | z_t, m]   = z_m + s(t) (z_t - t z_m),   s(t) = (t sigma_z^2 - (1 - t)) / v_t,
    Cov[U_z | z_t, m] = (sigma_z^2 / v_t) I.

**Torus block** (identity period basis, the only one ``IntrinsicCoverLayout``
builds).  The path is built in the unpushed coordinates and then pushed
(:func:`~crystalatlas.flow.conditional_flow_path`): ``eta_1' = eta_m + xi`` mod 1
with ``xi ~ N(0, Sigma)``, ``Delta = wrap(eta_1' - eta_0) in [-1/2, 1/2)^d``,
``eta_t' = eta_0 + t Delta`` mod 1, ``eta_t = eta_t' A + b`` and ``U_eta = Delta A``.
Because ``eta_0`` is Haar, ``Delta`` is uniform and independent of ``eta_1'``, so
``eta_t'`` is uniform on the box of side ``1 - t`` that ends at ``eta_1'``.  Let
``delta = (1 - t) Delta``, the representative of ``eta_1' - eta_t'`` in the window
``W_t = (1 - t)[-1/2, 1/2)^d``.  Given ``(eta_t', m)`` it has the density

    p(delta | eta_t', m)  propto  sum_{n in Z^d} N(delta; mu + n, Sigma) 1[delta in W_t],
    mu = eta_m - eta_t'  (any representative),

and ``E[U_eta | X, m] = E[delta | eta_t', m] A / (1 - t)``: compute at the unpushed
state, push by the linear part ``A``.  The image sum is the torus heat kernel; the
review's formula keeps only ``n = 0``, which is wrong at small ``t`` when a
coordinate of ``mu`` is near ``+-1/2`` (both images then touch the window).

* ``fractional-v1`` (``Sigma = sigma^2 I``): the law factorizes, and per coordinate
  with ``w = (1 - t)/2``, ``a_n = (-w - mu_j - n)/sigma``, ``b_n = (w - mu_j - n)/sigma``
  and ``Z_n = Phi(b_n) - Phi(a_n)``,

      E[delta_j] = sum_n [ (mu_j + n) Z_n + sigma (phi(a_n) - phi(b_n)) ] / sum_n Z_n.

  This target is exact (:func:`window_velocity` evaluates it stably).
* ``cartesian-v2`` (full ``Sigma``): the mean of a correlated normal truncated to a
  box has no closed form (Tallis's formula needs ``(d - 1)``-variate normal box
  probabilities).  The target is the single-site conditional expectation given
  the other coordinates of the drawn noise, with ``Q = Sigma^-1``,

      T_j = E[U_j' | X, m, xi_{-j}],   centre mu_j + xi_j - (Q xi)_j / Q_jj,
      scale Q_jj^{-1/2},

  the same one-dimensional window mean.  It is unbiased for ``E[U' | X, m]``
  (tower property: ``xi`` is an exact draw from its posterior given ``(X, m)``),
  and per coordinate ``Var(T_j | X, m) = Var(U_j' | X, m) -
  E[Var(U_j' | X, m, xi_{-j}) | X, m] <= Var(U_j' | X, m)``.  For diagonal ``Sigma``
  it equals the exact target.
"""

from __future__ import annotations

import math

import numpy as np

from ._optional import require_torch
from .errors import DomainError
from .flow import FlowState, FlowVelocity, shortest_coordinate_lift, wrap_half_open

torch = require_torch()
Tensor = torch.Tensor

CFM_TARGETS: tuple[str, ...] = ("sampled-v1", "rao-blackwell-v1")
"""Regression targets of the geometry CFM objectives (review 2026-11-20, M2).

``sampled-v1`` (legacy) regresses on the sampled conditional velocity ``U``.
``rao-blackwell-v1`` regresses on ``E[U | X, m]``: exact for the ``fractional-v1``
kernel, the single-site conditional expectation on the torus block for
``cartesian-v2`` (the lattice block is exact for both).  It needs the
``independent`` coupling.  It draws exactly the same random numbers.
"""

_QUADRATURE_NODES, _QUADRATURE_WEIGHTS = np.polynomial.legendre.leggauss(48)
_QUADRATURE_WIDTH = 0.125
"""Windows with ``w <= 0.125 sigma`` and ``w <= 16 sigma^2`` use Gauss--Legendre."""
_QUADRATURE_TILT = 16.0
_LOG_SQRT_TWO_PI = 0.5 * math.log(2.0 * math.pi)
_FLOAT64 = torch.float64


def _mills_ratio(x: Tensor) -> Tensor:
    """``Phi(x) / phi(x) = sqrt(pi/2) erfcx(-x / sqrt 2)``, accurate for ``x <= 0``."""

    return math.sqrt(0.5 * math.pi) * torch.special.erfcx(-x / math.sqrt(2.0))


def require_cfm_target(name: str) -> None:
    if name not in CFM_TARGETS:
        raise DomainError("cfm_target must be one of " + ", ".join(CFM_TARGETS))


def _time_column(time: Tensor | float, like: Tensor) -> Tensor:
    """``time`` as float64 ``[..., 1]`` over the batch of ``like`` (``[..., d]``)."""

    value = torch.as_tensor(time, dtype=_FLOAT64, device=like.device)
    while value.ndim < like.ndim:
        value = value.unsqueeze(-1)
    try:
        return torch.broadcast_to(value, like.shape[:-1] + (1,))
    except RuntimeError as exc:
        raise DomainError("time is not broadcastable over the state batch") from exc


def lattice_bridge_slope(time: Tensor, sigma: float) -> Tensor:
    """``s(t) = (t sigma^2 - (1 - t)) / ((1 - t)^2 + t^2 sigma^2)`` in float64."""

    if not (math.isfinite(sigma) and sigma > 0.0):
        raise DomainError("sigma_z must be finite and positive")
    t = torch.as_tensor(time, dtype=_FLOAT64)
    variance = (1.0 - t) ** 2 + t * t * sigma * sigma
    return (t * sigma * sigma - (1.0 - t)) / variance


def lattice_conditional_variance(time: Tensor, sigma: float) -> Tensor:
    """``Var[U_z,k | z_t, m] = sigma^2 / ((1 - t)^2 + t^2 sigma^2)`` per coordinate.

    This is ``1 + sigma^2 - (t sigma^2 - (1 - t))^2 / v_t``, the review's form, in
    one fraction; it is the variance the lattice block removes from the loss.
    """

    if not (math.isfinite(sigma) and sigma > 0.0):
        raise DomainError("sigma_z must be finite and positive")
    t = torch.as_tensor(time, dtype=_FLOAT64)
    return (sigma * sigma) / ((1.0 - t) ** 2 + t * t * sigma * sigma)


def lattice_conditional_velocity(
    state_z: Tensor, record_z: Tensor, time: Tensor | float, sigma: float
) -> Tensor:
    """``E[U_z | z_t, m] = z_m + s(t) (z_t - t z_m)`` in float64 (``[..., d_z]``)."""

    if state_z.shape != record_z.shape:
        raise DomainError("the lattice state and record must have the same shape")
    z_t = state_z.to(dtype=_FLOAT64)
    z_m = record_z.to(dtype=_FLOAT64, device=z_t.device)
    t = _time_column(time, z_t)
    return z_m + lattice_bridge_slope(t, sigma) * (z_t - t * z_m)


def window_image_count(scale: float) -> int:
    """Images ``|n| <= K`` that make the window sums of :func:`window_velocity` exact.

    On the window, ``|delta - c_0| < 1`` for the principal image ``c_0`` in
    ``[-1/2, 1/2)``, so an image ``c_0 + n`` has at most
    ``exp(-|n|(|n| - 2) / (2 s^2))`` times the principal density at every point.
    ``K = ceil(sqrt(1 + 88 s^2)) >= 2`` bounds the omitted sum by ``2e-19`` times
    the principal density, pointwise, so both window moments are exact to that.
    """

    if not (math.isfinite(scale) and scale > 0.0):
        raise DomainError("the window scale must be finite and positive")
    return max(2, math.ceil(math.sqrt(1.0 + 88.0 * scale * scale)))


def window_velocity(
    offset: Tensor, time: Tensor | float, scale: Tensor | float, *, images: int
) -> Tensor:
    """``E[delta] / (1 - t)`` coordinatewise, for the window law of the module docstring.

    ``delta`` lives on ``[-w, w)``, ``w = (1 - t)/2``, with density proportional to
    ``sum_{|n| <= images} N(delta; c + n, s^2)`` (``c = offset``, ``s = scale``; take
    ``images`` from :func:`window_image_count`).  Float64, ``[..., d]``.

    Two exact evaluations, chosen per coordinate:

    * ``w > s/8`` or ``w > 16 s^2``: the closed form.  By symmetry
      ``E[delta | image c] = sign(c) g(|c|)``; with ``b' = (w - |c|)/s``,
      ``a' = -(w + |c|)/s``, ``Z = Phi(b') - Phi(a')`` and
      ``phi(a') / phi(b') = exp(-2 w |c| / s^2)``,

          g(|c|) = |c| - s (phi(b') / Z) (-expm1(-2 w |c| / s^2)).

      For ``b' <= 0`` the ratio uses Mills ratios ``R = Phi / phi``:
      ``Z / phi(b') = R(b') - R(a') exp(-2 w |c| / s^2)``; for ``b' > 0``,
      ``log Z = log Phi(b') + log(-expm1(log Phi(a') - log Phi(b')))``.  The images
      are mixed with weights ``softmax(log Z)``.
    * otherwise (a window narrower than s/8 whose log-density tilt
      ``|c| w / s^2`` is at most about 24): 48-point Gauss--Legendre quadrature of
      ``E[x]``, ``x = delta / w`` in ``[-1, 1]``, and the result ``E[x] / 2``.  There the
      closed form loses digits to the cancellation in ``g``; the quadrature is
      exact to rounding, and it is finite at ``t = 1`` (the limit is 0).

    Against an 80-digit evaluation of the image sum on ``s`` in ``[1e-4, 2.5]``,
    ``t`` in ``[0, 1]`` and ``c`` in ``[-1/2, 1/2)`` the absolute error was at most
    ``1.3e-12`` for ``s >= 3e-3`` and ``1.3e-10`` for ``s >= 1e-4``.
    """

    if isinstance(images, bool) or not isinstance(images, int) or images < 1:
        raise DomainError("images must be a positive integer")
    centre = wrap_half_open(offset.to(dtype=_FLOAT64))
    device = centre.device
    half = 0.5 * (1.0 - _time_column(time, centre))  # [..., 1]
    if bool((half < 0.0).any().item()) or bool((half > 0.5).any().item()):
        raise DomainError("window times must lie in [0, 1]")
    sigma = torch.as_tensor(scale, dtype=_FLOAT64, device=device)
    if not bool((torch.isfinite(sigma) & (sigma > 0.0)).all().item()):
        raise DomainError("the window scale must be finite and positive")
    sigma = torch.broadcast_to(sigma, centre.shape)[..., None]  # [..., d, 1]
    width = torch.broadcast_to(half, centre.shape)[..., None]  # [..., d, 1]
    shifts = torch.arange(-images, images + 1, dtype=_FLOAT64, device=device)
    image = centre[..., None] + shifts  # [..., d, I]
    quadrature = (width <= _QUADRATURE_WIDTH * sigma) & (width <= _QUADRATURE_TILT * sigma**2)

    # Gauss--Legendre branch: E[x] for x = delta / w on [-1, 1].
    nodes = torch.as_tensor(_QUADRATURE_NODES, dtype=_FLOAT64, device=device)
    weights = torch.as_tensor(_QUADRATURE_WEIGHTS, dtype=_FLOAT64, device=device)
    delta = width[..., None] * nodes[:, None]  # [..., d, J, 1]
    exponent = -((delta - image[..., None, :]) ** 2) / (2.0 * sigma[..., None] ** 2)
    log_density = torch.logsumexp(exponent, dim=-1) + torch.log(weights)  # [..., d, J]
    quadrature_mean = 0.5 * (torch.softmax(log_density, dim=-1) * nodes).sum(-1)

    # Closed-form branch (a positive stand-in width keeps unused lanes finite).
    safe = torch.where(quadrature, sigma, width)
    distance = image.abs()
    upper = (safe - distance) / sigma
    lower = -(safe + distance) / sigma
    tilt = torch.exp(-2.0 * safe * distance / sigma**2)  # phi(a') / phi(b')
    shrink = -torch.expm1(-2.0 * safe * distance / sigma**2)
    # Below the centre (b' <= 0) use Mills ratios R(x) = Phi(x)/phi(x) =
    # sqrt(pi/2) erfcx(-x/sqrt 2): Z/phi(b') = R(b') - R(a') phi(a')/phi(b') then
    # has no large-exponent cancellation, which costs digits in g in the far tail.
    below = upper <= 0.0
    mills_upper = _mills_ratio(torch.where(below, upper, torch.zeros_like(upper)))
    mills_lower = _mills_ratio(lower)
    scaled_mass = mills_upper - mills_lower * tilt  # Z / phi(b') where b' <= 0
    log_upper = torch.special.log_ndtr(upper)
    log_mass_above = log_upper + torch.log(
        -torch.expm1(torch.special.log_ndtr(lower) - log_upper)
    )
    log_phi_upper = -0.5 * upper * upper - _LOG_SQRT_TWO_PI
    log_mass = torch.where(below, log_phi_upper + torch.log(scaled_mass), log_mass_above)
    density_ratio = torch.where(
        below, 1.0 / scaled_mass, torch.exp(log_phi_upper - log_mass_above)
    )  # phi(b') / Z
    image_mean = torch.sign(image) * (distance - sigma * density_ratio * shrink)
    closed_mean = (torch.softmax(log_mass, dim=-1) * image_mean).sum(-1) / (2.0 * safe[..., 0])
    return torch.where(quadrature[..., 0], quadrature_mean, closed_mean)


def torus_conditional_velocity(
    offset: Tensor,
    time: Tensor | float,
    *,
    sigma: float | None = None,
    noise: Tensor | None = None,
    noise_transform: Tensor | None = None,
) -> Tensor:
    """The unpushed torus target ``E[U' | X, m]`` (float64, ``[..., d]``).

    ``offset`` is ``mu = eta_m - eta_t'`` in the unpushed coordinates.  Give
    ``sigma`` for the ``fractional-v1`` kernel ``sigma^2 I`` (exact), or the drawn
    unwrapped noise ``xi`` and the transform ``T`` with ``T^T T = Sigma`` for
    ``cartesian-v2`` (single-site conditional expectation; one host read for the
    image count).
    """

    if (sigma is None) == (noise_transform is None):
        raise DomainError("give exactly one of sigma and noise_transform")
    if offset.shape[-1] == 0:
        return offset.to(dtype=_FLOAT64).clone()
    if sigma is not None:
        if not (math.isfinite(sigma) and sigma > 0.0):
            raise DomainError("sigma_eta must be finite and positive")
        return window_velocity(offset, time, sigma, images=window_image_count(sigma))
    if noise is None or noise.shape != offset.shape:
        raise DomainError("the cartesian-v2 target needs the drawn noise of every coordinate")
    assert noise_transform is not None
    transform = noise_transform.to(dtype=_FLOAT64, device=offset.device)
    precision = torch.linalg.inv(transform.transpose(-1, -2) @ transform)
    precision = 0.5 * (precision + precision.transpose(-1, -2))
    xi = noise.to(dtype=_FLOAT64, device=offset.device)
    diagonal = torch.diagonal(precision, dim1=-2, dim2=-1)
    pulled = torch.matmul(xi.unsqueeze(-2), precision).squeeze(-2)
    conditional_mean = xi - pulled / diagonal
    scale = torch.rsqrt(diagonal)
    images = window_image_count(float(scale.max().item()))
    centre = offset.to(dtype=_FLOAT64) + conditional_mean
    return window_velocity(centre, time, scale, images=images)


def rao_blackwell_target(
    *,
    time: Tensor,
    state_z: Tensor,
    base: FlowState,
    endpoint: FlowState,
    record_z: Tensor,
    record_eta: Tensor,
    period_basis: Tensor,
    sigma_z: float,
    sigma_eta: float,
    torus_action: Tensor | None = None,
    eta_noise: Tensor | None = None,
    eta_noise_transform: Tensor | None = None,
) -> FlowVelocity:
    """``E[U | X, m]`` of one sampled CFM path, in the state dtype.

    ``base`` and ``endpoint`` are the draws given to
    :func:`~crystalatlas.flow.conditional_flow_path`, ``state_z`` its lattice state,
    ``(record_z, record_eta)`` the record after any basis augmentation and
    ``torus_action`` the linear part ``A`` of the residual action (the translation
    does not change the target).  Without ``eta_noise_transform`` the torus kernel is
    ``sigma_eta^2 I``; with it, ``eta_noise`` must be the drawn unwrapped noise
    (:func:`~crystalatlas.flow.sample_dequantized_endpoint_and_noise`).  Shapes are
    ``[d]`` or ``[B, d]``; ``time`` is a scalar or ``[B]``.
    """

    dimension = record_eta.shape[-1]
    if dimension:
        identity = torch.eye(dimension, dtype=period_basis.dtype, device=period_basis.device)
        if period_basis.shape != (dimension, dimension) or not torch.equal(
            period_basis, identity
        ):
            raise DomainError(
                "the Rao-Blackwellized torus target needs the identity period basis"
            )
    lattice = lattice_conditional_velocity(state_z, record_z, time, sigma_z)
    if dimension == 0:
        torus = record_eta.to(dtype=_FLOAT64).clone()
    else:
        lift = shortest_coordinate_lift(base.eta, endpoint.eta, period_basis)
        t = _time_column(time, record_eta)
        offset = (
            record_eta.to(dtype=_FLOAT64)
            - base.eta.to(dtype=_FLOAT64)
            - t * lift.to(dtype=_FLOAT64)
        )
        if eta_noise_transform is None:
            torus = torus_conditional_velocity(offset, t, sigma=sigma_eta)
        else:
            torus = torus_conditional_velocity(
                offset, t, noise=eta_noise, noise_transform=eta_noise_transform
            )
        if torus_action is not None:
            action = torus_action.to(dtype=_FLOAT64, device=torus.device)
            torus = torch.matmul(torus.unsqueeze(-2), action).squeeze(-2)
    dtype = state_z.dtype
    return FlowVelocity(lattice.to(dtype=dtype), torus.to(dtype=dtype))


__all__ = [
    "CFM_TARGETS",
    "lattice_bridge_slope",
    "lattice_conditional_variance",
    "lattice_conditional_velocity",
    "rao_blackwell_target",
    "require_cfm_target",
    "torus_conditional_velocity",
    "window_image_count",
    "window_velocity",
]
