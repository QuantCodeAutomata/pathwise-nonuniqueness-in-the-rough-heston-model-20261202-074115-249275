"""Unit tests for the Volterra square-root SDE simulator (src/sde.py)."""

from __future__ import annotations

import numpy as np
import pytest

from src.sde import simulate_variance_paths


def test_initial_value_and_shapes():
    rng = np.random.default_rng(0)
    n_steps, n_paths = 50, 200
    forcing = np.full(n_steps, 0.04)
    t, V, dB = simulate_variance_paths(0.6, 1.0, 0.3, 0.04, forcing, 1.0, n_steps, n_paths, rng)
    assert t.shape == (n_steps + 1,)
    assert V.shape == (n_steps + 1, n_paths)
    assert dB.shape == (n_steps, n_paths)
    assert np.allclose(V[0], 0.04)
    assert t[0] == 0.0 and t[-1] == 1.0


def test_nonnegativity():
    """The paper's V^+ convention (Sec. 2.2) must keep every path nonnegative."""
    rng = np.random.default_rng(1)
    n_steps, n_paths = 80, 500
    forcing = np.zeros(n_steps)
    _, V, _ = simulate_variance_paths(0.6, 1.0, 0.3, 0.0, forcing, 1.0, n_steps, n_paths, rng)
    assert np.all(V >= 0.0)


def test_martingale_property_zero_drift():
    """With kappa=0 and zero forcing, V = v0 + sigma*(K*sqrt(V)dB) is a P-martingale,
    so E[V_T] should stay close to v0 (law of large numbers over many paths).
    The explicit Euler-Maruyama scheme with the V^+ convention has a known
    O(dt) upward bias for square-root diffusions, so the tolerance combines
    Monte Carlo noise with a discretization-bias margin rather than testing
    exact martingality of the discrete scheme."""
    rng = np.random.default_rng(2)
    n_steps, n_paths = 100, 60_000
    v0 = 0.04
    forcing = np.zeros(n_steps)
    _, V, _ = simulate_variance_paths(0.6, 0.0, 0.3, v0, forcing, 1.0, n_steps, n_paths, rng)
    mean_VT = V[-1].mean()
    se = V[-1].std() / np.sqrt(n_paths)
    dt = 1.0 / n_steps
    assert abs(mean_VT - v0) <= 5.0 * se + 0.5 * dt


def test_reproducibility_with_given_dB():
    """Passing the same dB array must reproduce exactly the same path (used to
    couple two processes to a shared Brownian motion, paper Sec. 4)."""
    n_steps, n_paths = 40, 30
    forcing = np.full(n_steps, 0.02)
    rng = np.random.default_rng(3)
    dB = rng.normal(0.0, np.sqrt(1.0 / n_steps), size=(n_steps, n_paths))
    _, V1, _ = simulate_variance_paths(0.6, 1.0, 0.3, 0.04, forcing, 1.0, n_steps, n_paths,
                                        np.random.default_rng(999), dB=dB)
    _, V2, _ = simulate_variance_paths(0.6, 1.0, 0.3, 0.04, forcing, 1.0, n_steps, n_paths,
                                        np.random.default_rng(111), dB=dB)
    assert np.allclose(V1, V2)


def test_invalid_alpha_rejected():
    rng = np.random.default_rng(4)
    with pytest.raises(AssertionError):
        simulate_variance_paths(1.2, 1.0, 0.3, 0.04, np.zeros(10), 1.0, 10, 5, rng)
