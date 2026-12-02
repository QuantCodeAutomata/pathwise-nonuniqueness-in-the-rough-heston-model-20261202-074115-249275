"""Experiment 3: immigrant process under size bias (paper Sec. 3, Lemma 3.1).

Simulates the single-pulse immigrant process U and its auxiliary martingale Z
(`src/immigrant.py`), applies the size-bias change of measure dQ/dP = Z_r/eps,
and checks the estimates of Lemma 3.1 (p. 10-13):

  (i)   Q(U_r >= c r^beta, Z_r <= C r^alpha) >= p0                      (3.3 region)
  (ii)  Q(sigma^2 U_s / Z_s^2 <= C_gamma s^-1 (r/s)^{3 gamma}, all 0<s<=r) >= 1 - p0/4   (envelope, 3.4)
  (iii) Q(J_s <= x s^{2 alpha}) <= C sqrt(x), for 2d <= s <= r, 0 < x <= 1   (3.11)
"""

from __future__ import annotations

import argparse
import json

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src import config as cfg
from src.immigrant import simulate_immigrant, size_bias_weights, q_expectation, q_probability


def run(full: bool = False) -> dict:
    alpha, kappa, sigma = cfg.ALPHA, cfg.KAPPA, cfg.SIGMA
    eps = cfg.EXP3_EPS
    beta = 2.0 * alpha - 1.0
    r_grid = cfg.EXP3_R_GRID
    T = max(r_grid)
    n_steps = cfg.EXP3_N_STEPS_PAPER if full else cfg.EXP3_N_STEPS_RUN
    n_paths = cfg.EXP3_N_PATHS_PAPER if full else cfg.EXP3_N_PATHS_RUN
    rng = np.random.default_rng(cfg.EXP3_SEED)

    sim = simulate_immigrant(eps, alpha, kappa, sigma, T, n_steps, n_paths, rng)
    t, U, Z, J, d = sim["t"], sim["U"], sim["Z"], sim["J"], sim["d"]
    dt = T / n_steps

    c_const, C_upper, gamma = cfg.EXP3_C_CONST, cfg.EXP3_C_UPPER, cfg.EXP3_GAMMA
    results_per_r = {}
    for r in r_grid:
        assert d <= r / 8.0, f"pulse duration d={d:.5f} must satisfy d <= r/8={r/8:.5f} (Lemma 3.1 range)"
        idx_r = int(round(r / dt))
        weights = size_bias_weights(Z[idx_r], eps)

        event = (U[idx_r] >= c_const * r ** beta) & (Z[idx_r] <= C_upper * r ** alpha)
        p_event = q_probability(weights, event)

        EQ_U_r = q_expectation(weights, U[idx_r])
        EQ_Z_r = q_expectation(weights, Z[idx_r])

        # Envelope bound (3.4): check at s = r/8, r/4, r/2, r.
        envelope = {}
        for frac in (1 / 8, 1 / 4, 1 / 2, 1.0):
            s = frac * r
            idx_s = int(round(s / dt))
            if idx_s < 1:
                continue
            ratio = sigma ** 2 * U[idx_s] / np.maximum(Z[idx_s], 1e-300) ** 2
            bound = (s ** -1.0) * (r / s) ** (3 * gamma)
            c_gamma_needed = q_expectation(weights, (ratio <= bound).astype(float))
            envelope[str(round(s, 5))] = c_gamma_needed

        # Integrated-variance tail (3.11): Q(J_s <= x s^{2 alpha}) <= C sqrt(x), for 2d<=s<=r.
        tail = {}
        if 2 * d <= r:
            idx_s = idx_r
            s = r
            for x in (0.01, 0.05, 0.1, 0.2, 0.5):
                prob = q_probability(weights, J[idx_s] <= x * s ** (2 * alpha))
                tail[str(x)] = {"prob": prob, "sqrt_x": float(np.sqrt(x))}

        results_per_r[str(r)] = {
            "d": d,
            "P(U_r>=c r^beta, Z_r<=C r^alpha)": p_event,
            "EQ_U_r": EQ_U_r,
            "r^beta": r ** beta,
            "EQ_U_r/r^beta": EQ_U_r / r ** beta,
            "EQ_Z_r": EQ_Z_r,
            "r^alpha": r ** alpha,
            "EQ_Z_r/r^alpha": EQ_Z_r / r ** alpha,
            "envelope_Q_prob_by_s": envelope,
            "integrated_variance_tail": tail,
        }

    p0_values = [results_per_r[str(r)]["P(U_r>=c r^beta, Z_r<=C r^alpha)"] for r in r_grid]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    axes[0].plot(r_grid, [results_per_r[str(r)]["EQ_U_r/r^beta"] for r in r_grid], "o-", label=r"$E_Q[U_r]/r^\beta$")
    axes[0].plot(r_grid, [results_per_r[str(r)]["EQ_Z_r/r^alpha"] for r in r_grid], "s-", label=r"$E_Q[Z_r]/r^\alpha$")
    axes[0].set_xlabel("r")
    axes[0].set_title("Size-biased scaling of $U_r$, $Z_r$ (Lemma 3.1)")
    axes[0].legend()

    axes[1].plot(r_grid, p0_values, "o-")
    axes[1].set_xlabel("r")
    axes[1].set_ylabel(r"$Q(U_r\geq c r^\beta,\, Z_r\leq C r^\alpha)$")
    axes[1].set_title("Joint size-bias probability bounded below (Lemma 3.1 (3.3))")
    fig.tight_layout()
    fig.savefig("results/exp3_immigrant_size_bias.png", dpi=150)
    plt.close(fig)

    out = {
        "n_steps": n_steps,
        "n_paths": n_paths,
        "eps": eps,
        "pulse_duration_d": d,
        "beta": beta,
        "alpha": alpha,
        "per_r": results_per_r,
        "p0_min": min(p0_values),
    }
    with open("results/exp3_immigrant_size_bias_summary.json", "w") as f:
        json.dump(out, f, indent=2)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--full", action="store_true", help="run with the paper's configuration")
    args = parser.parse_args()
    result = run(full=args.full)
    print(json.dumps(result, indent=2))
