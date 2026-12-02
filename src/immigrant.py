"""Immigrant process under size bias (paper Sec. 3, Eq. (3.1)-(3.2), Lemma 3.1).

The immigrant process U solves (2.2) with pulse immigration
    j(s) = (eps/d) * 1_[0,d](s),  d = eps^(1/alpha),             (Eq. (3.1))
and U_0 = 0. Its auxiliary martingale is, by definition (Eq. (3.2)),
    Z_s = eps + M_s^U = eps - A_s + (L*U)(s) + kappa*J_s,
with A_s = (eps/d) min(s, d) and J_s = int_0^s U_v dv. Z is a nonnegative
P-martingale with Z_0 = eps, so dQ/dP = Z_r/eps on F_r defines the size-bias
change of measure used in Lemma 3.1. Numerically, M^U is realized directly as
the discrete Euler-Maruyama martingale sigma*sum sqrt(U^+)dB (see
`simulate_immigrant` below) rather than through the (L*U) identity, which is
exact only in the continuum and is biased once U is already discretized.
"""

from __future__ import annotations

import numpy as np
from scipy.integrate import cumulative_trapezoid

from src.sde import simulate_variance_paths


def pulse_parameters(eps: float, alpha: float) -> float:
    """Pulse duration d = eps^(1/alpha) (Eq. (3.1))."""
    assert eps > 0.0
    return eps ** (1.0 / alpha)


def pulse_forcing(eps: float, alpha: float, T: float, n_steps: int) -> np.ndarray:
    """Left-point values j(t_j), j = 0, ..., n_steps - 1, of the pulse in Eq. (3.1)."""
    d = pulse_parameters(eps, alpha)
    dt = T / n_steps
    t = np.arange(n_steps) * dt
    return np.where(t < d, eps / d, 0.0)


def simulate_immigrant(
    eps: float,
    alpha: float,
    kappa: float,
    sigma: float,
    T: float,
    n_steps: int,
    n_paths: int,
    rng: np.random.Generator,
) -> dict:
    """Simulate the immigrant process U and its auxiliary martingale Z.

    Z_s = eps + M_s^U (Eq. (3.2)) is built directly as the discrete stochastic
    integral M_s^U = sigma * sum_{t_j < s} sqrt(U_{t_j}^+) dB_j, i.e. the same
    Euler-Maruyama martingale increments used inside `simulate_variance_paths`
    to drive U. This is a numerically exact discrete-time P-martingale with
    E[Z_s] = eps (up to floating point), unlike recovering M^U from the
    identity M_s^U = (L*U)(s) - A_s + kappa*J_s (Eq. (2.2)): that identity is
    exact for the continuum solution, but convolving the *already discretized*
    U with the L-kernel product-integration weights is not the numerical
    inverse of the K-kernel scheme used to generate U, so it introduces a
    systematic (non-mean-zero) bias in Z that grows with s (verified
    empirically: E[Z_s]/eps drifted from 1.0 at s=0 up to about 1.34 at
    s=0.1 under the former construction). This choice of discretization for
    the auxiliary martingale is this implementation's reading of Sec. 3;
    the paper gives only the continuum identity (3.2).

    Returns a dict with keys 't', 'U' (shape (n_steps+1, n_paths)), 'Z', 'J'
    (integrated variance, same shape) and 'd' (pulse duration).
    """
    d = pulse_parameters(eps, alpha)
    forcing = pulse_forcing(eps, alpha, T, n_steps)
    t, U, dB = simulate_variance_paths(alpha, kappa, sigma, 0.0, forcing, T, n_steps, n_paths, rng)

    dt = T / n_steps
    J = cumulative_trapezoid(U, dx=dt, axis=0, initial=0.0)  # J_s = int_0^s U_v dv (Sec. 3)

    stoch_increments = sigma * np.sqrt(np.maximum(U[:-1], 0.0)) * dB  # sigma*sqrt(U_j^+)*dB_j
    M_U = np.vstack([np.zeros((1, n_paths)), np.cumsum(stoch_increments, axis=0)])

    Z = eps + M_U
    return {"t": t, "U": U, "Z": Z, "J": J, "d": d}


def size_bias_weights(Z_r: np.ndarray, eps: float) -> np.ndarray:
    """Radon-Nikodym density dQ/dP = Z_r/eps at the terminal age r (Sec. 3).

    Z is a nonnegative P-martingale in the continuum model (Sec. 3, Eq. (3.2)).
    The Euler-Maruyama discretization of the driving square-root process can
    produce small negative excursions of Z, the usual artifact of explicit
    schemes for square-root diffusions; Z_r is floored at zero here, mirroring
    the V^+ convention already used for the diffusion coefficient in
    `src/sde.py`, so the Radon-Nikodym density stays nonnegative.
    """
    return np.maximum(Z_r, 0.0) / eps


def q_expectation(weights: np.ndarray, observable: np.ndarray) -> float:
    """E_Q[observable] = E_P[weights * observable] via importance sampling."""
    assert weights.shape == observable.shape
    return float(np.mean(weights * observable))


def q_probability(weights: np.ndarray, event: np.ndarray) -> float:
    """Q(event) = E_P[weights * 1_event] via importance sampling."""
    assert weights.shape == event.shape
    return float(np.mean(weights * event.astype(float)))
