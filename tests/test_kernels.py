"""Unit tests for src/kernels.py: kernel definitions and convolution weights."""

import numpy as np
import pytest

from src.kernels import (
    K_alpha,
    L_alpha,
    c_alpha,
    product_integration_weights,
    product_integration_weights_L,
    resolvent_kernel_series,
    volterra_convolve,
)


def test_K_alpha_positive_and_singular():
    alpha = 0.6
    t = np.array([0.0, 1e-6, 0.01, 1.0, 10.0])
    k = K_alpha(t, alpha)
    assert k[0] == 0.0  # convention: K(0) = 0 (module docstring)
    assert np.all(k[1:] > 0.0)
    assert k[1] > k[2] > k[3] > k[4]  # t^(alpha-1) decreasing since alpha-1<0


def test_K_L_beta_integral_identity():
    """K * L = 1 on (0, T] (paper Sec. 2, beta integral identity)."""
    alpha = 0.6
    T = 1.0
    n_steps = 4000
    dt = T / n_steps
    wK = product_integration_weights(alpha, dt, n_steps)
    wL = product_integration_weights_L(alpha, dt, n_steps)
    ones = np.ones(n_steps)
    conv = volterra_convolve(wL, volterra_convolve(wK, ones))
    # (L * (K * 1))(t) should equal t (since K*1 solves d/dt, and L*K=1 means L*(K*f)=f integrated...)
    # Simpler direct check: K * L (as functions, both convolved against an impulse-like
    # unit forcing) should integrate to t within discretization error.
    t_grid = np.arange(1, n_steps + 1) * dt
    assert np.allclose(conv, t_grid, rtol=0.05, atol=1e-3)


def test_c_alpha_positive():
    assert c_alpha(0.6, 0.3) > 0.0
    assert c_alpha(0.9, 1.0) > 0.0


def test_resolvent_reduces_to_kernel_when_kappa_zero():
    alpha = 0.6
    t = np.array([0.01, 0.1, 0.5, 1.0])
    r0 = resolvent_kernel_series(alpha, 0.0, t)
    k = K_alpha(t, alpha)
    assert np.allclose(r0, k, rtol=1e-8)


def test_resolvent_series_decays_with_kappa():
    alpha = 0.6
    t = np.array([0.5, 1.0])
    r_small = resolvent_kernel_series(alpha, 0.1, t)
    r_large = resolvent_kernel_series(alpha, 5.0, t)
    assert np.all(r_small > 0.0)
    # larger mean reversion damps the resolvent at fixed horizon
    assert np.all(r_large < r_small)


@pytest.mark.parametrize("alpha", [0.55, 0.7, 0.95])
def test_K_alpha_rejects_invalid_alpha_silently_not_required(alpha):
    # K_alpha itself does not validate alpha (only solve_riccati does); this
    # test documents that it still returns finite values for alpha in (1/2,1).
    t = np.array([0.1, 1.0])
    k = K_alpha(t, alpha)
    assert np.all(np.isfinite(k))
