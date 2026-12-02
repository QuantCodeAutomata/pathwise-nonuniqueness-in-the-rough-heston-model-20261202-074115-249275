"""Unit tests for the immigrant process under size bias (src/immigrant.py, Sec. 3)."""

from __future__ import annotations

import numpy as np

from src.immigrant import (
    pulse_parameters,
    pulse_forcing,
    simulate_immigrant,
    size_bias_weights,
    q_expectation,
    q_probability,
)


def test_pulse_duration_scaling():
    """d = eps^(1/alpha) (Eq. (3.1)): smaller eps gives a shorter pulse, and
    d -> 0 as eps -> 0."""
    alpha = 0.6
    d1 = pulse_parameters(0.1, alpha)
    d2 = pulse_parameters(0.01, alpha)
    assert d2 < d1
    assert np.isclose(pulse_parameters(0.01, alpha), 0.01 ** (1.0 / alpha))


def test_pulse_forcing_total_mass():
    """int_0^T j(s) ds = eps (Eq. (3.1): rate eps/d on [0, d]).

    The grid must resolve the pulse width d = eps^(1/alpha) with several
    points (dt << d); otherwise the piecewise-constant forcing deposits mass
    over a coarser interval than [0, d] and the discrete total mass departs
    from eps. Choose n_steps so dt is a small fraction of d."""
    eps, alpha, T = 0.01, 0.6, 1.0
    d = pulse_parameters(eps, alpha)
    n_steps = int(T / (d / 50.0))  # about 50 grid points across the pulse
    j = pulse_forcing(eps, alpha, T, n_steps)
    dt = T / n_steps
    total_mass = j.sum() * dt
    assert np.isclose(total_mass, eps, rtol=1e-2)


def test_simulate_immigrant_shapes_and_nonnegativity():
    rng = np.random.default_rng(0)
    out = simulate_immigrant(eps=0.01, alpha=0.6, kappa=1.0, sigma=0.3, T=0.1,
                              n_steps=60, n_paths=400, rng=rng)
    assert out["U"].shape == (61, 400)
    assert np.all(out["U"] >= 0.0)
    assert np.allclose(out["U"][0], 0.0)  # U_0 = 0 (Sec. 3)
    assert out["d"] == pulse_parameters(0.01, 0.6)


def test_Z_is_mean_eps_martingale():
    """Z_s = eps + M_s^U is a P-martingale with Z_0 = eps (Eq. (3.2)), so
    E[Z_r] should stay close to eps for every r (checked via Monte Carlo)."""
    eps = 0.01
    rng = np.random.default_rng(1)
    out = simulate_immigrant(eps=eps, alpha=0.6, kappa=1.0, sigma=0.3, T=0.1,
                              n_steps=80, n_paths=50_000, rng=rng)
    Z = out["Z"]
    for idx in (20, 40, 80):
        mean_Z = Z[idx].mean()
        se = Z[idx].std() / np.sqrt(Z.shape[1])
        assert abs(mean_Z - eps) <= 6.0 * se, f"E[Z_{idx}]={mean_Z} deviates too far from eps={eps}"


def test_size_bias_weights_mean_one():
    """E_P[Z_r/eps] = E_P[Z_r]/eps = 1 since E_P[Z_r] = eps (Z is a P-martingale),
    i.e. the size-bias density dQ/dP has mean one under P.

    `size_bias_weights` floors Z at zero (the continuum Z_s is nonnegative,
    Sec. 3, p. 9), which mechanically biases the empirical mean upward when
    the discrete Euler martingale swings below zero on a coarse grid. Use a
    grid that resolves the pulse width d = eps^(1/alpha) with several points
    (matching the resolution used in exp_3/exp_5) to keep that bias small,
    and allow for it explicitly rather than treating this as exact."""
    eps = 0.01
    rng = np.random.default_rng(2)
    out = simulate_immigrant(eps=eps, alpha=0.6, kappa=1.0, sigma=0.3, T=0.1,
                              n_steps=500, n_paths=50_000, rng=rng)
    weights = size_bias_weights(out["Z"][-1], eps)
    assert np.all(weights >= 0.0)
    se = weights.std() / np.sqrt(weights.shape[0])
    assert abs(weights.mean() - 1.0) <= 6.0 * se + 0.1


def test_q_expectation_and_probability_helpers():
    weights = np.array([0.0, 1.0, 2.0, 3.0])
    observable = np.array([1.0, 1.0, 1.0, 1.0])
    assert np.isclose(q_expectation(weights, observable), weights.mean())
    event = np.array([True, False, True, False])
    assert np.isclose(q_probability(weights, event), (weights * event).mean())
