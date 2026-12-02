"""Numerical solver for the fractional Riccati equation (2.4) with a point-mass
measure F = q*delta_0 (Section 2.2, "The singular point transform"):

    w_q = q*K - K * (kappa*w_q + a*w_q^2),      a = sigma^2 / 2,   K = K_alpha.

Here q*K = K * (q*delta_0) is the kernel itself convolved with a point mass at
the origin, *not* the fractional integral of the constant function q. Because
K(t) = t^{alpha-1}/Gamma(alpha) blows up as t -> 0 for alpha < 1, the solution
inherits the same leading singularity, w_q(u) ~ q*K(u) as u -> 0 (the paper
uses this directly: "since w_1(u) ~ K(u) > 0 as u -> 0"). This is a materially
different object from the bounded-at-zero Caputo problem
^C D^alpha w = q - kappa*w - a*w^2, w(0) = 0 (that equation instead corresponds
to the *regular* density F = q, used elsewhere in the paper, e.g. (3.12) at
lambda = 0 with F = q + lambda*(L + kappa)); a predictor-corrector scheme for
that ODE would silently solve the wrong Riccati problem for this experiment.

No scipy/statsmodels/arch routine solves singular Volterra equations of this
type, so this is a custom implementation. We discretize (0, T] on a graded
(geometric) grid 0 < t_1 < ... < t_N = T, refined near zero to resolve the
singularity, and approximate the Volterra convolution by product integration:
on each subinterval [t_{j-1}, t_j] (t_0 = 0), the nonlinearity
P(w) = kappa*w + a*w^2 is held at its right-endpoint value P(w(t_j)), and the
kernel is integrated exactly,

    W[i, j] = integral_{t_{j-1}}^{t_j} K(t_i - s) ds
            = [(t_i - t_{j-1})^alpha - (t_i - t_j)^alpha] / (alpha*Gamma(alpha)),   j <= i.

The nonlinear system w = q*K(t) - W @ P(w) (vectors over the grid) is then
solved by damped Picard (fixed-point) iteration, w <- (1-d)*w + d*[qK - W@P(w)]
projected onto w >= 0, started from w^(0) = q*K(t), matching the
fixed-point scheme w_q^{(n+1)} = qK - K*(kappa*w_q^{(n)} + a*(w_q^{(n)})^2)
for the Volterra Riccati equation (2.4). The self term W[i, i]
(the interval ending at t_i itself) couples w(t_i) implicitly to its own
nonlinearity, which is the correct discretization of the convolution's
contribution from (t_{i-1}, t_i] and converges under damping because P is
locally Lipschitz away from the removable singularity at t=0.

For a fixed q, the spike in w_q near t = 0 has width of order t_c ~ q^{-1/beta}
(beta = 2*alpha-1); for alpha close to 1/2 and q large this width underflows a
directly resolvable grid, and the damped Picard iteration itself becomes
unstable once the point mass q (equivalently the canonical value Q = q*u^beta
reached through the exact kappa=0 scaling identity w_q(u) = u^{-alpha}
w_{q u^beta}(1), Sec. 2.2) is pushed much beyond a few thousand: the iterates
either underflow to zero or diverge in double precision. The singular limit
q -> infinity can therefore only be verified up to the point-mass range where
this fixed-point scheme remains numerically stable (see `w_at_one`,
`scaled_w`, and the "Deviations from the paper" discussion of Experiment 1).
"""

from __future__ import annotations

import numpy as np
from scipy.special import gamma as gamma_fn


def _product_integration_matrix(t: np.ndarray, alpha: float) -> np.ndarray:
    """Weight matrix W[i, j] = integral_{t_{j-1}}^{t_j} K_alpha(t_i - s) ds for
    the graded grid t (t_0 = 0 implicit), j <= i, zero otherwise."""
    gam = gamma_fn(alpha)
    t_full = np.concatenate(([0.0], t))
    t_i = t_full[1:].reshape(-1, 1)
    t_left = t_full[:-1].reshape(1, -1)
    t_right = t_full[1:].reshape(1, -1)
    reach = t_i - t_right
    mask = reach >= -1e-300
    # Clip the bases to >= 0 before the power so masked-out (negative) entries
    # never trigger an invalid-value warning; their value is discarded below.
    left_pow = np.where(mask, np.maximum(t_i - t_left, 0.0) ** alpha, 0.0)
    right_pow = np.where(mask, np.maximum(reach, 0.0) ** alpha, 0.0)
    return np.where(mask, (left_pow - right_pow) / (alpha * gam), 0.0)


def _geometric_grid(T: float, n_steps: int, t_min: float) -> np.ndarray:
    """Grid 0 < t_1 < ... < t_N = T with geometric spacing, refined near zero
    to resolve the K_alpha(t) ~ t^{alpha-1} singularity (paper Section 2.2)."""
    ratio = (T / t_min) ** (1.0 / (n_steps - 1))
    return t_min * ratio ** np.arange(n_steps)


def solve_riccati(
    q: float,
    alpha: float,
    kappa: float,
    sigma: float,
    T: float,
    n_steps: int,
    t_min: float | None = None,
    max_iter: int = 4000,
    tol: float = 1e-11,
    damping: float = 0.3,
) -> tuple[np.ndarray, np.ndarray]:
    """Solve w_q of the fractional Riccati equation (2.4) with F = q*delta_0 on
    a graded grid t_1 < ... < t_N = T covering (0, T] (t_0 = 0 is the point
    mass's location and is not part of the returned grid, since w_q blows up
    there for alpha < 1).

    `t_min` defaults to a value adapted to q so the grid resolves the spike of
    width ~ q^{-1/(2*alpha-1)} near zero; pass it explicitly to override.

    Returns (t, w) with t.shape == w.shape == (n_steps,).
    """
    if alpha <= 0.5 or alpha >= 1.0:
        raise ValueError(f"alpha must lie in (1/2, 1), got {alpha}")
    if q < 0:
        raise ValueError(f"q must be nonnegative, got {q}")
    if n_steps < 2:
        raise ValueError("n_steps must be >= 2")

    a = sigma ** 2 / 2.0
    beta = 2 * alpha - 1
    if t_min is None:
        spike_width = 0.05 * q ** (-1.0 / beta) if q > 0 else 1e-6
        t_min = min(1e-6, max(spike_width, 1e-14)) if q > 0 else 1e-6
        t_min = min(t_min, T * 1e-6)

    t = _geometric_grid(T, n_steps, t_min)
    W = _product_integration_matrix(t, alpha)
    gam = gamma_fn(alpha)
    qK = q * t ** (alpha - 1) / gam

    w = qK.copy()
    for _ in range(max_iter):
        Pw = kappa * w + a * w ** 2
        candidate = np.maximum(qK - W @ Pw, 0.0)
        diff = np.max(np.abs(candidate - w)) / max(1.0, np.max(np.abs(w)))
        w = (1 - damping) * w + damping * candidate
        if diff < tol:
            break
    return t, w


def solve_riccati_grid(
    q_values: list[float],
    alpha: float,
    kappa: float,
    sigma: float,
    T: float,
    n_steps: int,
) -> dict[float, tuple[np.ndarray, np.ndarray]]:
    """Solve the Riccati equation for several values of q; returns {q: (t, w)}."""
    return {q: solve_riccati(q, alpha, kappa, sigma, T, n_steps) for q in q_values}


def w_at_one(Q: float, alpha: float, kappa: float, sigma: float, n_steps: int = 600) -> float:
    """g(Q) = w_Q(1), the canonical value used by the exact kappa=0 scaling
    identity w_q(u) = u^{-alpha} * w_{q u^beta}(1) (Section 2.2) to reach
    point-mass weights far beyond what a single grid can resolve directly."""
    t, w = solve_riccati(Q, alpha, kappa, sigma, T=1.0, n_steps=n_steps)
    return float(w[-1])


def scaled_w(q: float, u: float, alpha: float, kappa: float, sigma: float, n_steps: int = 600) -> float:
    """w_q(u) via the exact kappa=0 scaling relation w_q(u) = u^{-alpha}*w_{q u^beta}(1).

    Valid for kappa = 0 (exact); used with kappa > 0 only as an approximate
    extension for extreme q, since the paper shows the kappa>0 correction is
    O(kappa*q*u^beta) relative to the kappa=0 solution (page 7).
    """
    beta = 2 * alpha - 1
    Q = q * u ** beta
    return u ** (-alpha) * w_at_one(Q, alpha, kappa, sigma, n_steps=n_steps)
