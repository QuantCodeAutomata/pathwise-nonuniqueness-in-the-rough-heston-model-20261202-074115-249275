"""Change of measure and competing-process control (paper Sec. 4.2).

The immigrant U (pulse, Sec. 3) and the competitor Y (rough Heston, Y_0 = 0)
share the same driving Brownian motion B, since for a single immigrant
X = U and u = sqrt(U/X) = 1, so d<M^U, M^Y>_t = sigma^2 sqrt(U_t Y_t) dt is
realized exactly by driving both with the same B (Sec. 4.2, "methodology"
point 1). Under the size-bias measure Q (dQ/dP = Z_r/eps, Sec. 3), B acquires
a drift zeta_s = sigma*sqrt(U_s)/Z_s. The paper then removes the part of this
drift that acts while Y_s > 0 by a second Girsanov change with
h_s = zeta_s * 1_{Y_s > 0}, giving a measure R under which Y is controlled to
stay near zero (Sec. 4.2, Eq. around (4.9)-(4.11)).

Both changes of measure are evaluated here by importance sampling from paths
simulated under the physical measure P: Q-expectations use the exact density
Z_r/eps (as in `immigrant.py`); R-expectations use the composed density

    dR/dP = (Z_r/eps) * exp(-int_0^r h_s dB_s - 1/2 int_0^r h_s^2 ds),

built from the same Brownian increments that drove the P-simulation. This is
the natural Monte Carlo realization of the two successive Girsanov changes
described in the paper; the paper does not give a closed form for this
composed density, so this construction is this implementation's reading of
Sec. 4.2 (recorded as an assumption in README/RESULTS).
"""

from __future__ import annotations

import numpy as np

from src.immigrant import pulse_forcing, pulse_parameters
from src.sde import simulate_variance_paths
from scipy.integrate import cumulative_trapezoid


def simulate_immigrant_and_competitor(
    eps: float,
    alpha: float,
    kappa: float,
    theta: float,
    sigma: float,
    T: float,
    n_steps: int,
    n_paths: int,
    rng: np.random.Generator,
) -> dict:
    """Jointly simulate the immigrant U (pulse, U_0=0) and the competitor Y
    (rough Heston with constant immigration kappa*theta, Y_0=0), driven by the
    same Brownian motion B (Sec. 4.2, point 1: X = U, u = 1 for a single immigrant).
    """
    dt = T / n_steps
    dB = rng.normal(0.0, np.sqrt(dt), size=(n_steps, n_paths))

    pulse = pulse_forcing(eps, alpha, T, n_steps)
    t, U, _ = simulate_variance_paths(alpha, kappa, sigma, 0.0, pulse, T, n_steps, n_paths, rng, dB=dB)

    forcing_Y = np.full(n_steps, kappa * theta)
    _, Y, _ = simulate_variance_paths(alpha, kappa, sigma, 0.0, forcing_Y, T, n_steps, n_paths, rng, dB=dB)

    J = cumulative_trapezoid(U, dx=dt, axis=0, initial=0.0)
    # Z_s = eps + M_s^U is built directly as the discrete martingale
    # sigma * sum_{t_j<s} sqrt(U_j^+) dB_j, the same increments that drove U
    # (see src/immigrant.py::simulate_immigrant for why recovering M^U from
    # the continuum identity (L*U)(s) - A_s + kappa*J_s is numerically biased).
    stoch_increments = sigma * np.sqrt(np.maximum(U[:-1], 0.0)) * dB
    M_U = np.vstack([np.zeros((1, n_paths)), np.cumsum(stoch_increments, axis=0)])
    d = pulse_parameters(eps, alpha)
    Z = eps + M_U

    return {"t": t, "U": U, "Y": Y, "Z": Z, "J": J, "dB": dB, "d": d}


def girsanov_r_density(
    sim: dict, eps: float, sigma: float, r_idx: int, delta: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Composed density dR/dP on F_{t_{r_idx}} (see module docstring).

    zeta_s = sigma*sqrt(U_s)/Z_s is the Q-drift of B; h_s = zeta_s * 1_{Y_s>0}
    is stopped where the competitor is already zero, and additionally stopped
    the first time the running cost int_0^s h_u^2 du reaches `delta` -- the
    stopping time tau_delta of Sec. 4.2 that keeps the Girsanov exponent's
    quadratic variation bounded by delta, as required for (4.10)-(4.11). The
    Ito integral int h dB is approximated by a left-point Riemann sum against
    the simulated increments `sim['dB']`.
    """
    U, Y, Z, dB = sim["U"], sim["Y"], sim["Z"], sim["dB"]
    t = sim["t"]
    dt = t[1] - t[0]
    n = r_idx
    # Z is a genuine P-martingale and stays strictly positive while U > 0
    # (Lemma 3.1), but the explicit Euler-Maruyama discretization of Z can
    # produce isolated near-zero floating-point values; floor at a scale tied
    # to the pulse mass eps (Z_0 = eps) rather than machine precision, and cap
    # the resulting drift, so that discretization artifacts do not overflow
    # double precision in the squared cost below (a numerical safeguard, not
    # part of the paper's construction).
    zeta = sigma * np.sqrt(np.maximum(U[:n], 0.0)) / np.maximum(Z[:n], 1e-6 * eps)
    zeta = np.minimum(zeta, 1.0 / np.sqrt(dt))
    active = (Y[:n] > 0.0)
    h_raw = zeta * active
    cum_cost = np.cumsum(h_raw ** 2, axis=0) * dt
    stopped = cum_cost >= delta  # tau_delta: freeze h to 0 once the budget delta is used up
    not_yet_stopped = np.vstack([np.zeros((1, h_raw.shape[1]), dtype=bool), stopped[:-1]])
    h = h_raw * (~not_yet_stopped)
    ito_integral = np.sum(h * dB[:n], axis=0)
    quad_var = np.sum(h ** 2, axis=0) * dt
    q_density = np.maximum(Z[r_idx], 0.0) / eps  # Z nonnegative in the continuum model (Sec. 3)
    # tau_delta caps the accumulated quadratic variation at delta (Novikov), so
    # the exponent is theoretically bounded; clip before exp to avoid an
    # overflow-times-zero NaN on paths where q_density is already zero.
    exponent = np.clip(-ito_integral - 0.5 * quad_var, -700.0, 700.0)
    r_given_q_density = np.exp(exponent)
    return q_density * r_given_q_density, h, quad_var
