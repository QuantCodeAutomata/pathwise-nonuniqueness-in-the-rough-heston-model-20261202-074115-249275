"""Experiment 2: conditional zero-boundary estimate for the rough Heston variance.

Simulates V solving Eq. (1.1)/(2.2) with constant immigration b = kappa*theta
(the stochastic representation implemented in `src/sde.py`), and numerically
checks Proposition 2.2 (paper Sec. 2.2, p. 7):

    P(V_t = 0) >= c > 0,         P(V_{t+h} > 0 | V_t = 0) <= C h^eta,

for t in a compact interval I, estimating the exponent eta from a log-log
regression of the conditional probability against the lag h.
"""

from __future__ import annotations

import argparse
import json

import numpy as np
from scipy.special import gamma as gamma_fn
from scipy.stats import linregress

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src import config as cfg
from src.kernels import c_alpha
from src.sde import simulate_variance_paths


def theoretical_eta(alpha: float, sigma: float, p: float) -> float:
    """eta = p - beta with beta = 2*alpha - 1 (Eq. (2.12), p. 9), provided
    d_p = p*Gamma(alpha-p)/Gamma(1-p) < sigma^2 * c_alpha(alpha, sigma)."""
    beta = 2.0 * alpha - 1.0
    d_p = p * gamma_fn(alpha - p) / gamma_fn(1.0 - p)
    assert d_p < sigma ** 2 * c_alpha(alpha, sigma), (
        f"d_p={d_p:.4f} must be < sigma^2*c_alpha={sigma**2*c_alpha(alpha, sigma):.4f} (Eq. 2.12)"
    )
    return p - beta


def run(full: bool = False) -> dict:
    alpha, kappa, theta, sigma, v0 = cfg.ALPHA, cfg.KAPPA, cfg.THETA, cfg.SIGMA, cfg.V0
    T = cfg.T_HORIZON
    n_steps = cfg.EXP2_N_STEPS_PAPER if full else cfg.EXP2_N_STEPS_RUN
    n_paths = cfg.EXP2_N_PATHS_PAPER if full else cfg.EXP2_N_PATHS_RUN
    rng = np.random.default_rng(cfg.EXP2_SEED)

    forcing = np.full(n_steps, kappa * theta)
    t, V, _ = simulate_variance_paths(alpha, kappa, sigma, v0, forcing, T, n_steps, n_paths, rng)

    dt = T / n_steps
    t_cond = cfg.EXP2_T_COND
    assert cfg.EXP2_I_INTERVAL[0] <= t_cond <= cfg.EXP2_I_INTERVAL[1]
    idx_t = int(round(t_cond / dt))

    zero_mask = V[idx_t] < cfg.EXP2_ZERO_THRESHOLD
    n_zero = int(zero_mask.sum())
    p_zero = n_zero / n_paths

    h_grid = [h for h in cfg.EXP2_H_GRID if idx_t + int(round(h / dt)) <= n_steps]
    cond_probs = {}
    for h in h_grid:
        idx_h = int(round(h / dt))
        if n_zero == 0:
            cond_probs[h] = float("nan")
            continue
        positive_after = V[idx_t + idx_h, zero_mask] > cfg.EXP2_ZERO_THRESHOLD
        cond_probs[h] = float(positive_after.mean())

    valid_h = [h for h in h_grid if cond_probs[h] > 0]
    eta_hat = float("nan")
    r_value = float("nan")
    intercept = float("nan")
    if len(valid_h) >= 2:
        log_h = np.log([h for h in valid_h])
        log_p = np.log([cond_probs[h] for h in valid_h])
        slope, intercept, r_value, _, _ = linregress(log_h, log_p)
        eta_hat = float(slope)
        r_value = float(r_value)

    # Localization check: the bound (1.2)/Proposition 2.2 is an h -> 0 asymptotic
    # statement, so the log-log slope is expected to be most accurate when fitted
    # only over the smallest lags h, where the power law is least contaminated by
    # the saturation of the conditional probability at larger h. Refit on the
    # smallest half of the valid h-grid as a diagnostic, without changing the
    # headline eta_hat (fitted over the full grid) reported above.
    eta_hat_small_h = float("nan")
    small_h_used = []
    if len(valid_h) >= 4:
        n_small = max(2, len(valid_h) // 2)
        small_h_used = sorted(valid_h)[:n_small]
        log_h_small = np.log(small_h_used)
        log_p_small = np.log([cond_probs[h] for h in small_h_used])
        slope_small, _, _, _, _ = linregress(log_h_small, log_p_small)
        eta_hat_small_h = float(slope_small)

    p_candidate = cfg.EXP2_P_EXPONENT
    eta_theory = theoretical_eta(alpha, sigma, p_candidate)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    axes[0].plot(t, V[:, :30], lw=0.6, alpha=0.7)
    axes[0].axhline(0.0, color="k", lw=0.5)
    axes[0].set_title("Sample paths of the rough Heston variance $V_t$")
    axes[0].set_xlabel("t")
    axes[0].set_ylabel("$V_t$")

    if valid_h:
        hs = np.array(valid_h)
        ps = np.array([cond_probs[h] for h in valid_h])
        axes[1].loglog(hs, ps, "o-", label="simulated $P(V_{t+h}>0\\,|\\,V_t=0)$")
        if not np.isnan(eta_hat):
            axes[1].loglog(hs, np.exp(intercept) * hs ** eta_hat, "--",
                            label=f"fit slope $\\hat\\eta$={eta_hat:.3f}")
        axes[1].set_xlabel("h")
        axes[1].set_ylabel("conditional probability")
        axes[1].set_title(f"Conditional zero-boundary estimate at t={t_cond}")
        axes[1].legend()
    fig.tight_layout()
    fig.savefig("results/exp2_zero_boundary.png", dpi=150)
    plt.close(fig)

    result = {
        "n_steps": n_steps,
        "n_paths": n_paths,
        "t_cond": t_cond,
        "P_V_t_zero": p_zero,
        "n_zero_paths": n_zero,
        "conditional_probabilities": cond_probs,
        "eta_hat": eta_hat,
        "loglog_r_value": r_value,
        "eta_hat_small_h": eta_hat_small_h,
        "small_h_used": small_h_used,
        "eta_theory_p_candidate": p_candidate,
        "eta_theory": eta_theory,
    }
    with open("results/exp2_zero_boundary_summary.json", "w") as f:
        json.dump(result, f, indent=2)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--full", action="store_true", help="run with the paper's configuration")
    args = parser.parse_args()
    out = run(full=args.full)
    print(json.dumps(out, indent=2))
