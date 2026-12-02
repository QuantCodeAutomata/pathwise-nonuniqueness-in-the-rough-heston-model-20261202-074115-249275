"""Monte Carlo simulation of the rough Heston variance equation (paper Eq. (1.1)/(2.2)).

The shared stochastic representation used by exp_2, exp_3, exp_4 and exp_5 is

    V_t = v0 + (K_alpha * (forcing - kappa * V))(t) + sigma * (K_alpha * sqrt(V^+) dB)(t),

which specializes to every process used in the paper:
  - constant immigration b = kappa*theta (Eq. (1.1))      -> forcing(s) = kappa*theta, v0 = v0
  - a single immigration pulse j(s) (Eq. (3.1)), U_0 = 0   -> forcing(s) = j(s), v0 = 0, no reversion target
  - the zero-immigration base component U^0 (Sec. 4)       -> forcing(s) = 0, v0 = v0

Discretization follows the explicit Euler-Maruyama scheme described in the
paper's numerical notes for exp_2: on a uniform grid of step dt, the Volterra
convolution against K_alpha is evaluated with the exact "product integration"
weights from `kernels.product_integration_weights` (the integral of K_alpha
over each sub-interval, Diethelm Ch. 5), applied to the piecewise-constant
left-point values of the integrand. No equivalent ready-made Volterra-SDE
integrator was found in scipy/arch/statsmodels, so the scheme is implemented
here directly from the paper's description (Sec. 2.2 "implementation_notes").
"""

from __future__ import annotations

import numpy as np

from src.kernels import product_integration_weights


def simulate_variance_paths(
    alpha: float,
    kappa: float,
    sigma: float,
    v0: float,
    forcing: np.ndarray,
    T: float,
    n_steps: int,
    n_paths: int,
    rng: np.random.Generator,
    dB: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Simulate M = n_paths Monte Carlo paths of the Volterra square-root process.

    Parameters
    ----------
    alpha : roughness parameter in (1/2, 1).
    kappa : mean-reversion / damping coefficient (>= 0).
    sigma : vol-of-vol coefficient (> 0).
    v0 : initial value V_0 (>= 0).
    forcing : array of shape (n_steps,) with the deterministic forcing f(t_j)
        held constant on [t_j, t_{j+1}), j = 0, ..., n_steps - 1.
    T : time horizon.
    n_steps : number of time steps on [0, T].
    n_paths : number of Monte Carlo paths.
    rng : numpy random Generator.
    dB : optional array of shape (n_steps, n_paths) of pre-generated Brownian
        increments (N(0, dt)). Passed in to couple two processes to the same
        driving noise (paper Sec. 4, Sec. 4.2). If None, fresh increments are drawn.

    Returns
    -------
    t : array of shape (n_steps + 1,), the time grid (t_0 = 0, ..., t_N = T).
    V : array of shape (n_steps + 1, n_paths), the simulated paths (V_0 = v0).
    dB : array of shape (n_steps, n_paths), the Brownian increments actually used
        (so callers can reuse them to couple another process).
    """
    assert 0.5 < alpha < 1.0, "alpha must lie in (1/2, 1)"
    assert kappa >= 0.0 and sigma > 0.0 and v0 >= 0.0
    assert n_steps >= 2 and n_paths >= 1
    forcing = np.asarray(forcing, dtype=float)
    assert forcing.shape == (n_steps,), f"forcing must have shape ({n_steps},)"

    dt = T / n_steps
    t = np.linspace(0.0, T, n_steps + 1)
    weights = product_integration_weights(alpha, dt, n_steps)  # weights[n-1] = int_{(n-1)dt}^{n dt} K_alpha

    if dB is None:
        dB = rng.normal(loc=0.0, scale=np.sqrt(dt), size=(n_steps, n_paths))
    else:
        assert dB.shape == (n_steps, n_paths)

    V = np.zeros((n_steps + 1, n_paths))
    V[0] = v0
    # integrand_drift[j] = forcing(t_j) - kappa * V_j  (piecewise-constant on [t_j, t_{j+1}))
    # integrand_stoch[j] = sigma * sqrt(V_j^+) ; its contribution to step j is integrand_stoch[j] * dB_j / dt
    #   (the product-integration weight already carries the dt-integration of K_alpha,
    #    so the Brownian increment dB_j, not a rate, is the natural multiplier: this is
    #    the Euler-Maruyama analogue of the deterministic left-point convolution rule).
    drift_hist = np.empty((n_steps, n_paths))
    stoch_hist = np.empty((n_steps, n_paths))
    for i in range(n_steps):
        drift_hist[i] = forcing[i] - kappa * V[i]
        stoch_hist[i] = sigma * np.sqrt(np.maximum(V[i], 0.0))
        # Convolution value at t_{i+1} = sum_{j=0}^{i} weight[i-j] * drift_hist[j]  (deterministic part)
        #                              + sum_{j=0}^{i} weight[i-j] * stoch_hist[j] * dB_j / dt (stochastic part)
        w = weights[i::-1]  # weights[i], weights[i-1], ..., weights[0] aligned with j = 0..i
        drift_term = np.tensordot(w, drift_hist[: i + 1], axes=(0, 0))
        stoch_term = np.tensordot(w, stoch_hist[: i + 1] * dB[: i + 1] / dt, axes=(0, 0))
        V[i + 1] = v0 + drift_term + stoch_term
        V[i + 1] = np.maximum(V[i + 1], 0.0)  # enforce nonnegativity (paper: V^+ in the diffusion coefficient)
    return t, V, dB
