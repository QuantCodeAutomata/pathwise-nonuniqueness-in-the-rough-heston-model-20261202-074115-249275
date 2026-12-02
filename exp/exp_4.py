"""Experiment 4: coupled pulse/constant-immigration approximations and
pathwise nonuniqueness (paper Sec. 4, Theorem 1.1).

For a grid of pulse masses eps, simulates the coupled system (X^eps, Y^eps)
of `src/coupling.py` (Eq. (4.1)), both driven by the same Brownian motion B,
and checks:

  (i)   the cumulative pulse immigration A^eps_t converges to b*t = kappa*theta*t
        uniformly on [0, T] as eps -> 0 (paper, discussion before Thm. 1.1);
  (ii)  the separation probability P(sup_{t<=T} |X^eps_t - Y^eps_t| >= ell)
        stays bounded away from zero as eps -> 0 (Sec. 4.3, Thm. 1.1).
"""

from __future__ import annotations

import argparse
import json

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src import config as cfg
from src.coupling import simulate_coupled


def cumulative_pulse_immigration(sim: dict, eps: float, b: float) -> np.ndarray:
    """A^eps_t = sum_i integral_0^t j_i(s) ds (total pulse mass delivered by t)."""
    t = sim["t"]
    start_idx = sim["start_idx"]
    d = sim["pulse_d"]
    rate = eps / d
    A = np.zeros_like(t)
    for idx in start_idx[1:]:  # component 0 is U^0 (zero immigration, Eq. (4.1)); only i>=1 pulse
        t_i = t[idx]
        elapsed = np.clip(t - t_i, 0.0, d)
        A += rate * elapsed
    return A


def run(full: bool = False) -> dict:
    alpha, kappa, theta, sigma, v0 = cfg.ALPHA, cfg.KAPPA, cfg.THETA, cfg.SIGMA, cfg.V0
    T = cfg.T_HORIZON
    b = kappa * theta
    n_steps = cfg.EXP4_N_STEPS_PAPER if full else cfg.EXP4_N_STEPS_RUN
    n_paths = cfg.EXP4_N_PATHS_PAPER if full else cfg.EXP4_N_PATHS_RUN
    eps_grid = cfg.EXP4_EPS_GRID_PAPER if full else cfg.EXP4_EPS_GRID_RUN
    ell = cfg.EXP4_SEPARATION_THRESHOLD
    rng = np.random.default_rng(cfg.EXP4_SEED)

    t_ref = np.linspace(0.0, T, n_steps + 1)
    results = {}
    immigration_errors = []
    separation_probs = []
    for eps in eps_grid:
        sim = simulate_coupled(alpha, kappa, theta, sigma, v0, eps, T, n_steps, n_paths, rng)
        t, X, Y = sim["t"], sim["X"], sim["Y"]

        A = cumulative_pulse_immigration(sim, eps, b)
        bt = b * t
        max_immigration_error = float(np.max(np.abs(A - bt)))

        sup_abs_diff = np.max(np.abs(X - Y), axis=0)  # sup_t |X_t-Y_t| per path
        p_separation = float(np.mean(sup_abs_diff >= ell))

        immigration_errors.append(max_immigration_error)
        separation_probs.append(p_separation)

        mid = n_steps // 2
        results[str(eps)] = {
            "n_components": sim["n_components"],
            "pulse_duration_d": sim["pulse_d"],
            "mesh_eps_over_b": sim["mesh"],
            "max_|A^eps_t - b t|": max_immigration_error,
            "eps^alpha_scale": eps ** alpha,
            "P(sup|X-Y|>=ell)": p_separation,
            "mean_X_mid": float(np.mean(X[mid])),
            "mean_Y_mid": float(np.mean(Y[mid])),
            "mean_sup_|X-Y|": float(np.mean(sup_abs_diff)),
        }

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    axes[0].plot(eps_grid, immigration_errors, "o-")
    axes[0].set_xscale("log")
    axes[0].set_xlabel(r"$\varepsilon$")
    axes[0].set_ylabel(r"$\max_t|A^\varepsilon_t - bt|$")
    axes[0].set_title("Pulse immigration converges to $bt$ as " r"$\varepsilon\to0$")

    axes[1].plot(eps_grid, separation_probs, "s-")
    axes[1].set_xscale("log")
    axes[1].set_xlabel(r"$\varepsilon$")
    axes[1].set_ylabel(r"$P(\sup_t|X^\varepsilon_t-Y^\varepsilon_t|\geq\ell)$")
    axes[1].set_title("Separation probability bounded away from zero (Thm. 1.1)")
    fig.tight_layout()
    fig.savefig("results/exp4_coupling_separation.png", dpi=150)
    plt.close(fig)

    out = {
        "n_steps": n_steps,
        "n_paths": n_paths,
        "eps_grid": eps_grid,
        "ell": ell,
        "b": b,
        "per_eps": results,
        "p_separation_min": min(separation_probs),
        "max_immigration_error_largest_eps": immigration_errors[0],
        "max_immigration_error_smallest_eps": immigration_errors[-1],
    }
    with open("results/exp4_coupling_separation_summary.json", "w") as f:
        json.dump(out, f, indent=2)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--full", action="store_true", help="run with the paper's configuration")
    args = parser.parse_args()
    result = run(full=args.full)
    print(json.dumps(result, indent=2))
