"""Immigrant process under size bias (paper Sec. 3, Eq. (3.1)-(3.2), Lemma 3.1).

The immigrant process U solves (2.2) with pulse immigration
    j(s) = (eps/d) * 1_[0,d](s),  d = eps^(1/alpha),             (Eq. (3.1))
and U_0 = 0. Its auxiliary martingale is
    Z_s = eps + M_s^U = eps - A_s + (L*U)(s) + kappa*J_s,        (Eq. (3.2))
with A_s = (eps/d) min(s, d) and J_s = int_0^s U_v dv. Z is a nonnegative
P-martingale with Z_0 = eps, so dQ/dP = Z_r/eps on F_r defines the size-bias
change of measure used in Lemma 3.1.
"""

from __future__ import annotations

import numpy as np
from scipy.integrate import cumulative_trapezoid

from src.kernels import product_integration_weights_L, volterra_convolve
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

    Returns a dict with keys 't', 'U' (shape (n_steps+1, n_paths)), 'Z', 'J'
    (integrated variance, same shape) and 'd' (pulse duration).
    """
    d = pulse_parameters(eps, alpha)
    forcing = pulse_forcing(eps, alpha, T, n_steps)
    t, U, _ = simulate_variance_paths(alpha, kappa, sigma, 0.0, forcing, T, n_steps, n_paths, rng)

    dt = T / n_steps
    J = cumulative_trapezoid(U, dx=dt, axis=0, initial=0.0)  # J_s = int_0^s U_v dv (Sec. 3)

    weights_L = product_integration_weights_L(alpha, dt, n_steps)
    LU = volterra_convolve(weights_L, U[:-1])  # (L*U)(t_1), ..., (L*U)(t_N); (L*U)(0) = 0
    LU = np.vstack([np.zeros((1, n_paths)), LU])

    A = (eps / d) * np.minimum(t, d)[:, None]
    Z = eps - A + LU + kappa * J
    return {"t": t, "U": U, "Z": Z, "J": J, "d": d}


def size_bias_weights(Z_r: np.ndarray, eps: float) -> np.ndarray:
    """Radon-Nikodym density dQ/dP = Z_r/eps at the terminal age r (Sec. 3)."""
    return Z_r / eps


def q_expectation(weights: np.ndarray, observable: np.ndarray) -> float:
    """E_Q[observable] = E_P[weights * observable] via importance sampling."""
    assert weights.shape == observable.shape
    return float(np.mean(weights * observable))


def q_probability(weights: np.ndarray, event: np.ndarray) -> float:
    """Q(event) = E_P[weights * 1_event] via importance sampling."""
    assert weights.shape == event.shape
    return float(np.mean(weights * event.astype(float)))
