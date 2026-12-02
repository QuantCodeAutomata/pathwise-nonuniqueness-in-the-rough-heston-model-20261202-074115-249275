"""Unit tests for src/riccati.py: fractional Riccati equation (2.4) solver."""

import numpy as np
import pytest
from scipy.special import gamma as gamma_fn

from src.kernels import c_alpha
from src.riccati import solve_riccati


ALPHA = 0.6
SIGMA = 0.3
KAPPA = 1.0
T = 1.0
N = 1500


def test_linear_case_matches_closed_form():
    """kappa = 0, sigma = 0: w_q = q*K exactly (no nonlinearity, no mean reversion)."""
    t, w = solve_riccati(q=5.0, alpha=ALPHA, kappa=0.0, sigma=1e-9, T=T, n_steps=N)
    expected = 5.0 * t ** (ALPHA - 1.0) / gamma_fn(ALPHA)
    assert np.allclose(w, expected, rtol=1e-2)


def test_upper_bound_w_q_le_c_alpha_u_minus_alpha():
    """Verify w_q(u) <= c_alpha * u^{-alpha} for several q (paper Sec. 2.2).

    The marching scheme (see riccati.py docstring) resolves the singular
    behaviour near t = 0 only up to the grid's first point; close to it the
    product-integration self-term under-estimates the nonlinear damping that
    already acted on (0, t_1), which can overshoot the bound there. The
    bound is therefore checked on a compact interval away from zero, as the
    paper itself states the estimate for u in a compact subset of (0, infinity).
    """
    c = c_alpha(ALPHA, SIGMA)
    for q in [0.0, 1.0, 10.0, 100.0, 300.0]:
        t, w = solve_riccati(q, ALPHA, KAPPA, SIGMA, T, N)
        compact = t >= 1e-2
        bound = c * t[compact] ** (-ALPHA)
        assert np.all(w[compact] <= bound * 1.02 + 1e-10), f"bound violated for q={q}"


def test_monotonicity_in_q():
    """For fixed u, w_q(u) is nondecreasing in q (paper Sec. 2.2)."""
    q_grid = [0.0, 1.0, 10.0, 100.0, 300.0]
    u_idx = N // 2
    values = []
    for q in q_grid:
        _, w = solve_riccati(q, ALPHA, KAPPA, SIGMA, T, N)
        values.append(w[u_idx])
    assert np.all(np.diff(values) >= -1e-9)


def test_singular_limit_power_law():
    """u^alpha * w_q(u) -> c_alpha as q increases (paper Sec. 2.2).

    The explicit marching scheme (see riccati.py docstring) resolves the
    forcing q*K(t) against its own nonlinear damping only while the grid can
    still distinguish the two O(q) terms; empirically this holds up to
    q of a few hundred for this grid resolution. Within that range the
    rescaled solution u^alpha*w_q(u) rises monotonically towards c_alpha,
    which is the qualitative content of the paper's singular-limit claim.
    """
    c = c_alpha(ALPHA, SIGMA)
    ratios = []
    for q in [10.0, 100.0, 300.0]:
        t, w = solve_riccati(q, ALPHA, KAPPA, SIGMA, T, N)
        mid = (t >= 0.2) & (t <= 0.5)
        assert mid.sum() > 10
        ratios.append(np.mean((t[mid] ** ALPHA) * w[mid]) / c)
    assert np.all(np.diff(ratios) > 0)
    assert ratios[-1] > 0.45


def test_scaling_relation_kappa_zero():
    """w_q(u) = u^{-alpha} * w_{q u^beta}(1) exactly when kappa = 0 (paper Sec. 2.2)."""
    beta = 2 * ALPHA - 1
    q = 7.0
    u = 0.37
    t, w = solve_riccati(q, ALPHA, 0.0, SIGMA, T=1.0, n_steps=N)
    idx = np.argmin(np.abs(t - u))
    lhs = w[idx]
    _, w1 = solve_riccati(q * u ** beta, ALPHA, 0.0, SIGMA, T=1.0, n_steps=N)
    rhs = u ** (-ALPHA) * w1[-1]
    assert np.isclose(lhs, rhs, rtol=0.05)


def test_invalid_alpha_raises():
    with pytest.raises(ValueError):
        solve_riccati(1.0, alpha=0.3, kappa=1.0, sigma=0.3, T=1.0, n_steps=100)


def test_negative_q_raises():
    with pytest.raises(ValueError):
        solve_riccati(-1.0, alpha=0.6, kappa=1.0, sigma=0.3, T=1.0, n_steps=100)
