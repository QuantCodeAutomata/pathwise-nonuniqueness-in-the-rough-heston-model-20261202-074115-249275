"""Experiment 5: change of measure and competing-process control (paper
Sec. 4.2).

Jointly simulates the pulse immigrant U (Sec. 3) and the competitor Y
(rough Heston, Y_0 = 0), driven by the same Brownian motion B
(`src/measure_change.py`). Applies the size-bias change of measure
dQ/dP = Z_r/eps and the second Girsanov change with drift
h_s = zeta_s 1_{Y_s>0}, zeta_s = sigma*sqrt(U_s)/Z_s, to obtain the measure R
of Sec. 4.2, and checks:

  (i)   the envelope zeta_s^2 = sigma^2 U_s/Z_s^2 <= C_gamma s^-1 (r/s)^{3 gamma}
        (Lemma 3.1's bound, applied to the Sec. 4.2 drift);
  (ii)  the entropy bound E_R[int_0^tau h_s^2 ds] <= C r^eta;
  (iii) R(tau>=s, Y_s>0) <= P(Y_s>0 | Y_0=0) decaying like s^eta
        (consistent with the Prop. 2.2 zero-boundary estimate of exp_2);
  (iv)  the separation probability P(U_r>=c r^beta, Y_r=0) scales like c_r*eps
        (Eq. (4.11)).
"""

from __future__ import annotations

import argparse
import json

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src import config as cfg
from src.measure_change import simulate_immigrant_and_competitor, girsanov_r_density


def run(full: bool = False) -> dict:
    alpha, kappa, theta, sigma = cfg.ALPHA, cfg.KAPPA, cfg.THETA, cfg.SIGMA
    eps = cfg.EXP5_EPS
    beta = 2.0 * alpha - 1.0
    p_exponent = cfg.EXP2_P_EXPONENT
    eta = p_exponent - beta  # same convention as exp_2 (Eq. (2.12))
    assert eta > 0.0, "eta = p - beta must be positive (Eq. (2.12))"
    gamma = cfg.EXP5_GAMMA
    r_grid = cfg.EXP5_R_GRID
    n_steps = cfg.EXP5_N_STEPS_PAPER if full else cfg.EXP5_N_STEPS_RUN
    n_paths = cfg.EXP5_N_PATHS_PAPER if full else cfg.EXP5_N_PATHS_RUN
    rng = np.random.default_rng(cfg.EXP5_SEED)
    zero_threshold = cfg.EXP2_ZERO_THRESHOLD
    c_const = cfg.EXP3_C_CONST

    results_per_r = {}
    entropy_over_r_eta = []
    r_frac_target, c_r_values = [], []
    for r in r_grid:
        delta = r ** (2.0 * eta / 3.0)  # Sec. 4.2: delta = r^{2 eta/3}
        sim = simulate_immigrant_and_competitor(eps, alpha, kappa, theta, sigma, r, n_steps, n_paths, rng)
        t, U, Y, Z, dB = sim["t"], sim["U"], sim["Y"], sim["Z"], sim["dB"]
        dt = r / n_steps

        density_r, h_r, quad_var_r = girsanov_r_density(sim, eps, sigma, n_steps, delta)

        # (i) envelope bound on the Q-drift zeta_s = sigma*sqrt(U_s)/Z_s, at s = r/8, r/4, r/2, r.
        envelope = {}
        for frac in (1 / 8, 1 / 4, 1 / 2, 1.0):
            s = frac * r
            idx_s = max(int(round(s / dt)), 1)
            # Same numerical floor as src/measure_change.py::girsanov_r_density.
            zeta2 = sigma ** 2 * U[idx_s] / np.maximum(Z[idx_s], 1e-6 * eps) ** 2
            bound = (s ** -1.0) * (r / s) ** (3 * gamma)
            envelope[str(round(s, 5))] = float(np.mean(zeta2 <= bound))

        # (ii) entropy bound: E_R[int_0^tau h^2 ds] <= C r^eta.
        entropy_R = float(np.mean(density_r * quad_var_r))
        entropy_over_r_eta.append(entropy_R / r ** eta)

        # (iii) R(tau>=s, Y_s>0) decaying like s^eta.
        tau_decay = {}
        for frac in (1 / 8, 1 / 4, 1 / 2, 1.0):
            s = frac * r
            idx_s = max(int(round(s / dt)), 1)
            _, h_s, _ = girsanov_r_density(sim, eps, sigma, idx_s, delta)
            cum_cost_s = np.cumsum(h_s ** 2, axis=0)[-1] * dt if idx_s > 0 else np.zeros(n_paths)
            tau_ge_s = cum_cost_s < delta
            Y_s_positive = Y[idx_s] > 0.0
            prob = float(np.mean(density_r * tau_ge_s * Y_s_positive))
            tau_decay[str(round(s, 5))] = prob

        # (iv) separation probability under P: P(U_r>=c r^beta, Y_r=0) ~ c_r * eps.
        event = (U[-1] >= c_const * r ** beta) & (Y[-1] <= zero_threshold)
        p_sep = float(np.mean(event))
        c_r = p_sep / eps
        r_frac_target.append(r)
        c_r_values.append(c_r)

        results_per_r[str(r)] = {
            "delta": delta,
            "envelope_prob_by_s": envelope,
            "entropy_E_R[int h^2]": entropy_R,
            "r^eta": r ** eta,
            "entropy/r^eta": entropy_R / r ** eta,
            "R(tau>=s,Y_s>0)_by_s": tau_decay,
            "P(U_r>=c r^beta, Y_r=0)": p_sep,
            "c_r = P/eps": c_r,
        }

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    s_vals = [float(k) for k in results_per_r[str(r_grid[-1])]["R(tau>=s,Y_s>0)_by_s"].keys()]
    probs = list(results_per_r[str(r_grid[-1])]["R(tau>=s,Y_s>0)_by_s"].values())
    axes[0].loglog(s_vals, np.maximum(probs, 1e-6), "o-", label=r"$R(\tau\geq s, Y_s>0)$")
    axes[0].loglog(s_vals, [s ** eta for s in s_vals], "k--", label=rf"$s^{{\eta={eta:.2f}}}$")
    axes[0].set_xlabel("s")
    axes[0].set_title("Competing process controlled near zero (Sec. 4.2)")
    axes[0].legend()

    axes[1].plot(r_grid, c_r_values, "s-")
    axes[1].set_xlabel("r")
    axes[1].set_ylabel(r"$c_r = P(U_r\geq c r^\beta, Y_r=0)/\varepsilon$")
    axes[1].set_title("Separation probability scales with $\\varepsilon$ (Eq. (4.11))")
    fig.tight_layout()
    fig.savefig("results/exp5_measure_change_control.png", dpi=150)
    plt.close(fig)

    out = {
        "n_steps": n_steps,
        "n_paths": n_paths,
        "eps": eps,
        "alpha": alpha,
        "beta": beta,
        "eta": eta,
        "gamma": gamma,
        "per_r": results_per_r,
        "entropy_ratio_min": min(entropy_over_r_eta),
        "entropy_ratio_max": max(entropy_over_r_eta),
        "c_r_min": min(c_r_values),
        "c_r_max": max(c_r_values),
    }
    with open("results/exp5_measure_change_control_summary.json", "w") as f:
        json.dump(out, f, indent=2)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--full", action="store_true", help="run with the paper's configuration")
    args = parser.parse_args()
    result = run(full=args.full)
    print(json.dumps(result, indent=2))
