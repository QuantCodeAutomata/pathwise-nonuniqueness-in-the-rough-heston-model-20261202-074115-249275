"""Fractional kernels and Volterra convolution weights (paper Sec. 2, Eq. (2.1)).

K_alpha(t) = t^(alpha-1) / Gamma(alpha)   -- the rough Heston memory kernel
L_alpha(t) = t^(-alpha)   / Gamma(1-alpha) -- its conjugate kernel, K*L = 1 on (0, T]

Both kernels are singular at t = 0. Time-stepping schemes below use
"product integration" (a.k.a. convolution quadrature): the kernel is
integrated exactly against a piecewise-constant interpolant of the
integrand, so the integrable singularity at zero never needs to be
evaluated pointwise. This is the standard construction for weakly
singular Volterra equations (Diethelm, "The Analysis of Fractional
Differential Equations", Springer LNM 2004, Ch. 5); no equivalent
ready-made routine was found in scipy/arch/statsmodels for this
fractional-kernel convolution, so it is implemented here.
"""

from __future__ import annotations

import numpy as np
from scipy.special import gamma as gamma_fn


def c_alpha(alpha: float, sigma: float) -> float:
    """c_alpha = 2*beta*Gamma(1-alpha) / (sigma^2 * Gamma(2-2*alpha)), beta = 2*alpha-1.

    Paper Sec. 2.2, display preceding Lemma 2.1.
    """
    beta = 2.0 * alpha - 1.0
    return 2.0 * beta * gamma_fn(1.0 - alpha) / (sigma ** 2 * gamma_fn(2.0 - 2.0 * alpha))


def K_alpha(t: np.ndarray, alpha: float) -> np.ndarray:
    """Kernel K_alpha(t) = t^(alpha-1) / Gamma(alpha), t > 0 (Eq. (2.1))."""
    t = np.asarray(t, dtype=float)
    out = np.zeros_like(t)
    mask = t > 0
    out[mask] = t[mask] ** (alpha - 1.0) / gamma_fn(alpha)
    return out


def L_alpha(t: np.ndarray, alpha: float) -> np.ndarray:
    """Kernel L_alpha(t) = t^(-alpha) / Gamma(1-alpha), t > 0 (Eq. (2.1))."""
    t = np.asarray(t, dtype=float)
    out = np.zeros_like(t)
    mask = t > 0
    out[mask] = t[mask] ** (-alpha) / gamma_fn(1.0 - alpha)
    return out


def product_integration_weights(alpha: float, dt: float, n_steps: int) -> np.ndarray:
    """Exact weights for convolving K_alpha against a left-point-constant function
    on a uniform grid of step dt.

    weight[n] = integral_{(n-1)*dt}^{n*dt} K_alpha(s) ds
              = ((n*dt)^alpha - ((n-1)*dt)^alpha) / (alpha * Gamma(alpha)),  n = 1, ..., n_steps.

    Then (K * f)(t_i) ~= sum_{j=0}^{i-1} weight[i-j] * f(t_j), where f is held
    constant at its left endpoint on each subinterval [t_j, t_{j+1}).
    """
    n = np.arange(1, n_steps + 1, dtype=float)
    return ((n * dt) ** alpha - ((n - 1.0) * dt) ** alpha) / (alpha * gamma_fn(alpha))


def product_integration_weights_L(alpha: float, dt: float, n_steps: int) -> np.ndarray:
    """Exact weights for convolving L_alpha against a left-point-constant function,
    analogous to `product_integration_weights` but for L_alpha(t) = t^-alpha/Gamma(1-alpha).

    weight[n] = ((n*dt)^(1-alpha) - ((n-1)*dt)^(1-alpha)) / ((1-alpha) * Gamma(1-alpha)).
    """
    n = np.arange(1, n_steps + 1, dtype=float)
    p = 1.0 - alpha
    return ((n * dt) ** p - ((n - 1.0) * dt) ** p) / (p * gamma_fn(1.0 - alpha))


def volterra_convolve(weights: np.ndarray, f_values: np.ndarray) -> np.ndarray:
    """(K * f)(t_i) for i = 1, ..., N using precomputed product-integration weights.

    `f_values` holds f(t_0), ..., f(t_{N-1}) (left endpoints). Returns an array of
    length N with the convolution value at t_1, ..., t_N. Works for 1-D (single
    path) or 2-D `f_values` of shape (N, n_paths) for vectorized Monte Carlo.
    """
    f_values = np.asarray(f_values)
    n = f_values.shape[0]
    out_shape = (n,) + f_values.shape[1:]
    out = np.zeros(out_shape)
    for i in range(1, n + 1):
        # out[i-1] = sum_{j=0}^{i-1} weights[i-1-j] * f_values[j]
        out[i - 1] = np.tensordot(weights[i - 1::-1][:i], f_values[:i], axes=(0, 0))
    return out


def resolvent_kernel_series(alpha: float, kappa: float, t: np.ndarray, n_terms: int = 40) -> np.ndarray:
    """Resolvent kernel R_kappa(u) = sum_{n>=0} (-kappa)^n K^{*(n+1)}(u), where the
    n-fold convolution power K^{*m}(u) = u^(m*alpha - 1) / Gamma(m*alpha) follows
    from the beta-integral identity K^{*a} * K^{*b} = K^{*(a+b)} (paper Sec. 3,
    "implementation_notes"; the beta-integral identity itself is stated in
    paper Sec. 2, preceding Eq. (2.2)).

    R_kappa solves R_kappa = K - kappa * K * R_kappa, i.e. it is the resolvent of
    the Volterra kernel K with respect to the linear term -kappa*K*V. The series
    is truncated once terms are negligible (relative to the running sum) or after
    `n_terms` terms, whichever comes first.
    """
    t = np.asarray(t, dtype=float)
    out = np.zeros_like(t)
    mask = t > 0
    tm = t[mask]
    term_prev_log_coeff = None
    for n in range(n_terms):
        m = n + 1
        coeff = (-kappa) ** n
        term = coeff * tm ** (m * alpha - 1.0) / gamma_fn(m * alpha)
        out[mask] += term
        if n > 2 and np.max(np.abs(term)) < 1e-14 * (np.max(np.abs(out[mask])) + 1e-300):
            break
    return out
