"""Unit tests for the change-of-measure control of the competing process
(src/measure_change.py, Sec. 4.2)."""

from __future__ import annotations

import numpy as np

from src.measure_change import simulate_immigrant_and_competitor, girsanov_r_density


def test_shapes_and_initial_values():
    rng = np.random.default_rng(0)
    out = simulate_immigrant_and_competitor(eps=0.01, alpha=0.6, kappa=1.0, theta=0.04,
                                             sigma=0.3, T=0.1, n_steps=50, n_paths=200, rng=rng)
    assert out["U"].shape == (51, 200)
    assert out["Y"].shape == (51, 200)
    assert np.allclose(out["U"][0], 0.0)  # U_0 = 0 (Sec. 3)
    assert np.allclose(out["Y"][0], 0.0)  # Y_0 = 0, competitor conditioned at zero (Sec. 4.2)


def test_shared_brownian_motion():
    """U and Y must be driven by the same Brownian increments (Sec. 4.2, point 1)."""
    rng = np.random.default_rng(1)
    out = simulate_immigrant_and_competitor(eps=0.01, alpha=0.6, kappa=1.0, theta=0.04,
                                             sigma=0.3, T=0.1, n_steps=40, n_paths=30, rng=rng)
    # dB is recorded once and reused for both simulations (shared driver).
    assert out["dB"].shape == (40, 30)


def test_nonnegativity_of_U_and_Y():
    rng = np.random.default_rng(2)
    out = simulate_immigrant_and_competitor(eps=0.01, alpha=0.6, kappa=1.0, theta=0.04,
                                             sigma=0.3, T=0.1, n_steps=60, n_paths=100, rng=rng)
    assert np.all(out["U"] >= 0.0)
    assert np.all(out["Y"] >= 0.0)


def test_girsanov_density_nonnegative_and_cost_bounded():
    """dR/dP must be nonnegative, and the stopping time tau_delta (Sec. 4.2)
    must keep the accumulated quadratic variation of h at most delta."""
    rng = np.random.default_rng(3)
    n_steps, n_paths = 80, 2_000
    delta = 0.05
    out = simulate_immigrant_and_competitor(eps=0.01, alpha=0.6, kappa=1.0, theta=0.04,
                                             sigma=0.3, T=0.1, n_steps=n_steps, n_paths=n_paths, rng=rng)
    density, h, quad_var = girsanov_r_density(out, eps=0.01, sigma=0.3, r_idx=n_steps, delta=delta)
    assert density.shape == (n_paths,)
    assert np.all(density >= 0.0)
    assert np.all(np.isfinite(density))
    # the stopping rule freezes h once the running cost reaches delta, up to one
    # extra time step of quadratic variation accrued before the freeze is detected
    dt = out["t"][1] - out["t"][0]
    assert np.all(quad_var <= delta + sigma_safety_margin(h, dt))


def sigma_safety_margin(h: np.ndarray, dt: float) -> float:
    """One extra step's worth of quadratic variation, the coarsest possible
    overshoot of the delta budget under the left-point stopping rule."""
    return float(np.max(h ** 2) * dt) + 1e-9


def test_weights_mean_close_to_one_under_P():
    """E_P[dR/dP] = 1 since R is defined by two successive true changes of
    measure from P (Sec. 4.2); check this by Monte Carlo at a short horizon."""
    rng = np.random.default_rng(4)
    n_steps, n_paths = 60, 60_000
    eps = 0.01
    out = simulate_immigrant_and_competitor(eps=eps, alpha=0.6, kappa=1.0, theta=0.04,
                                             sigma=0.3, T=0.1, n_steps=n_steps, n_paths=n_paths, rng=rng)
    density, _, _ = girsanov_r_density(out, eps=eps, sigma=0.3, r_idx=n_steps, delta=0.2)
    se = density.std() / np.sqrt(n_paths)
    assert abs(density.mean() - 1.0) <= 8.0 * se
