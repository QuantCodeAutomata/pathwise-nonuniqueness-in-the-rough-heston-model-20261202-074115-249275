"""Coupled pulse/constant-immigration approximations X^eps, Y^eps (paper Sec. 4).

X^eps_t = U^0_t + sum_{i=1}^{n_eps} U^i_t                                  (Eq. (4.1))
Y^eps solves the rough Heston variance equation (1.1) with b = kappa*theta.

U^0 solves (2.2) with j = v0*L (initial variance v0, zero immigration).
Each U^i (i >= 1) is zero up to its pulse time t_i = (i-1)*eps/b and then
follows the immigrant dynamics of Sec. 3 on its own local clock.

The shared driving noise has covariation density (Sec. 4, paper's
"research_objectives" and the recovery formula before Thm. 1.1 in Sec. 5):
    d<M^i, M^Y>_t = sigma^2 * U^i_t * sqrt(Y^eps_t) / sqrt(X^eps_t) dt.
Writing u_i = sqrt(U^i / X^eps) (u_i = 0 by convention when X^eps = 0), this is
realized with a shared scalar Brownian motion B and an independent
(n_eps+1)-dimensional Brownian motion W via
    dM^i = sigma * sqrt(U^i) * (u_i dB + dW_i - u_i (u . dW)),   dM^Y = sigma*sqrt(Y) dB,
so that sum_i u_i^2 = 1 whenever X^eps > 0 reproduces d<M^X>=sigma^2 X dt and
d<M^X,M^Y>=sigma^2 sqrt(XY) dt (implementation_notes of exp_4).
"""

from __future__ import annotations

import numpy as np

from src.kernels import product_integration_weights
from src.immigrant import pulse_parameters, pulse_forcing


def simulate_coupled(
    alpha: float,
    kappa: float,
    theta: float,
    sigma: float,
    v0: float,
    eps: float,
    T: float,
    n_steps: int,
    n_paths: int,
    rng: np.random.Generator,
) -> dict:
    """Simulate the coupled system (X^eps, Y^eps) of Sec. 4 for one pulse mass eps.

    Returns a dict with 't', 'X' (shape (n_steps+1, n_paths)), 'Y' (same shape),
    'components' (shape (n_components, n_steps+1, n_paths), U^0..U^{n_eps}),
    'start_idx' (pulse start step index for each component, 0 for U^0),
    and 'n_components'.
    """
    assert 0.5 < alpha < 1.0 and kappa >= 0.0 and sigma > 0.0 and v0 >= 0.0 and eps > 0.0
    b = kappa * theta
    assert b > 0.0, "constant immigration rate b = kappa*theta must be positive"
    dt = T / n_steps
    mesh = eps / b
    n_eps = int(np.ceil(b * T / eps))
    pulse_d = pulse_parameters(eps, alpha)
    assert pulse_d <= mesh, "pulse duration must not exceed the immigration mesh eps/b"

    t = np.linspace(0.0, T, n_steps + 1)
    weights = product_integration_weights(alpha, dt, n_steps)

    n_comp = n_eps + 1  # U^0, U^1, ..., U^{n_eps}
    start_idx = np.zeros(n_comp, dtype=int)
    forcing = np.zeros((n_comp, n_steps))  # forcing[k, j] = forcing of component k at t_j (local pulse)
    pulse_local = pulse_forcing(eps, alpha, T, n_steps)  # pulse shape on [0, d] relative to its own start
    for i in range(1, n_comp):
        t_i = (i - 1) * mesh
        idx = int(round(t_i / dt))
        start_idx[i] = idx
        remaining = n_steps - idx
        if remaining > 0:
            forcing[i, idx:] = pulse_local[:remaining]

    U = np.zeros((n_comp, n_steps + 1, n_paths))
    U[0, 0] = v0
    Y = np.zeros((n_steps + 1, n_paths))
    Y[0] = v0

    drift_hist = np.zeros((n_comp, n_steps, n_paths))
    stoch_hist = np.zeros((n_comp, n_steps, n_paths))
    drift_hist_Y = np.zeros((n_steps, n_paths))
    stoch_hist_Y = np.zeros((n_steps, n_paths))

    for i in range(n_steps):
        X_i = U[:, i].sum(axis=0)  # (n_paths,)
        safe_X = np.where(X_i > 0.0, X_i, 1.0)
        u = np.where(X_i[None, :] > 0.0, np.sqrt(np.maximum(U[:, i], 0.0) / safe_X[None, :]), 0.0)  # (n_comp, n_paths)

        dB = rng.normal(0.0, np.sqrt(dt), size=n_paths)
        dW = rng.normal(0.0, np.sqrt(dt), size=(n_comp, n_paths))
        u_dot_dW = np.einsum("kp,kp->p", u, dW)
        dM = sigma * np.sqrt(np.maximum(U[:, i], 0.0)) * (u * dB[None, :] + dW - u * u_dot_dW[None, :])
        dM_Y = sigma * np.sqrt(np.maximum(Y[i], 0.0)) * dB

        active = (np.arange(n_comp)[:, None] <= i) & (start_idx[:, None] <= i)
        drift_hist[:, i] = np.where(active, forcing[:, i][:, None] - kappa * U[:, i], 0.0)
        drift_hist[0, i] = -kappa * U[0, i]  # U^0 has zero pulse forcing by construction
        stoch_hist[:, i] = dM
        drift_hist_Y[i] = kappa * theta - kappa * Y[i]
        stoch_hist_Y[i] = dM_Y

        w = weights[i::-1]
        drift_term = np.tensordot(w, drift_hist[:, : i + 1], axes=(0, 1))  # (n_comp, n_paths)
        stoch_term = np.tensordot(w, stoch_hist[:, : i + 1] / dt, axes=(0, 1))
        base = np.where(np.arange(n_comp)[:, None] == 0, v0, 0.0)
        U[:, i + 1] = base + drift_term + stoch_term
        for k in range(1, n_comp):
            if i + 1 <= start_idx[k]:
                U[k, i + 1] = 0.0
        U[:, i + 1] = np.maximum(U[:, i + 1], 0.0)

        drift_term_Y = np.tensordot(w, drift_hist_Y[: i + 1], axes=(0, 0))
        stoch_term_Y = np.tensordot(w, stoch_hist_Y[: i + 1] / dt, axes=(0, 0))
        Y[i + 1] = np.maximum(v0 + drift_term_Y + stoch_term_Y, 0.0)

    X = U.sum(axis=0)
    return {
        "t": t,
        "X": X,
        "Y": Y,
        "components": U,
        "start_idx": start_idx,
        "n_components": n_comp,
        "mesh": mesh,
        "pulse_d": pulse_d,
    }
