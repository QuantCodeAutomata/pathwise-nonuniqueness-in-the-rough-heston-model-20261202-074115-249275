"""Unit tests for the coupled pulse/constant-immigration system (src/coupling.py, Sec. 4)."""

from __future__ import annotations

import numpy as np

from src.coupling import simulate_coupled


def test_shapes_and_initial_values():
    rng = np.random.default_rng(0)
    v0, kappa, theta = 0.04, 1.0, 0.04
    out = simulate_coupled(alpha=0.6, kappa=kappa, theta=theta, sigma=0.3, v0=v0,
                            eps=0.1, T=0.2, n_steps=40, n_paths=50, rng=rng)
    assert out["X"].shape == (41, 50)
    assert out["Y"].shape == (41, 50)
    assert np.allclose(out["X"][0], v0)
    assert np.allclose(out["Y"][0], v0)


def test_nonnegativity_of_both_processes():
    rng = np.random.default_rng(1)
    out = simulate_coupled(alpha=0.6, kappa=1.0, theta=0.04, sigma=0.3, v0=0.04,
                            eps=0.05, T=0.2, n_steps=40, n_paths=100, rng=rng)
    assert np.all(out["X"] >= 0.0)
    assert np.all(out["Y"] >= 0.0)


def test_components_sum_to_X():
    """X^eps_t = U^0_t + sum_i U^i_t (Eq. (4.1))."""
    rng = np.random.default_rng(2)
    out = simulate_coupled(alpha=0.6, kappa=1.0, theta=0.04, sigma=0.3, v0=0.04,
                            eps=0.1, T=0.2, n_steps=30, n_paths=20, rng=rng)
    assert np.allclose(out["components"].sum(axis=0), out["X"])


def test_pulse_duration_within_mesh():
    """The construction requires the pulse duration d not to exceed the
    immigration mesh eps/b (Sec. 4, 'For small eps, the pulse width d ... is
    smaller than this mesh')."""
    rng = np.random.default_rng(3)
    out = simulate_coupled(alpha=0.6, kappa=1.0, theta=0.04, sigma=0.3, v0=0.04,
                            eps=0.01, T=0.2, n_steps=50, n_paths=10, rng=rng)
    assert out["pulse_d"] <= out["mesh"]


def test_number_of_components_matches_mesh():
    """n_eps = ceil(b*T/eps) pulses in [0, T) (Sec. 4, before Eq. (4.1))."""
    kappa, theta, T, eps = 1.0, 0.04, 1.0, 0.1
    b = kappa * theta
    expected_n_eps = int(np.ceil(b * T / eps))
    rng = np.random.default_rng(4)
    out = simulate_coupled(alpha=0.6, kappa=kappa, theta=theta, sigma=0.3, v0=0.04,
                            eps=eps, T=T, n_steps=50, n_paths=5, rng=rng)
    assert out["n_components"] == expected_n_eps + 1
