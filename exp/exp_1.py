"""Experiment 1: fractional Riccati equation bounds and singular limit.

Reproduces the qualitative content of Sec. 2.2 of the paper for the Volterra
Riccati equation (2.4) with point-mass measure F = q*delta_0:

  * the upper bound w_q(u) <= c_alpha * u^{-alpha},
  * monotonicity of w_q(u) in q for fixed u > 0,
  * the exact scaling relation w_q(u) = u^{-alpha} w_{q u^beta}(1) at kappa = 0,
  * the singular limit u^alpha * w_q(u) -> c_alpha as q -> infinity.

Run with ``python -m exp.exp_1`` (reduced configuration) or
``python -m exp.exp_1 --full`` (paper configuration, Sec. 2.2 "implementation_notes").
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src import config
from src.kernels import c_alpha
from src.riccati import solve_riccati

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"


def run(full: bool = False) -> dict:
    alpha, kappa, sigma, T = config.ALPHA, config.KAPPA, config.SIGMA, config.EXP1_T
    n_steps = config.EXP1_N_TIME_PAPER if full else config.EXP1_N_TIME_RUN
    q_grid = config.EXP1_Q_GRID_PAPER if full else config.EXP1_Q_GRID_RUN
    beta = 2.0 * alpha - 1.0
    c = c_alpha(alpha, sigma)

    solutions = {q: solve_riccati(q, alpha, kappa, sigma, T, n_steps) for q in q_grid}

    def w_at(t: np.ndarray, w: np.ndarray, u: float) -> float:
        """Interpolate w(u) from a solution's own (t, w) arrays.

        Each call to solve_riccati uses a q-dependent adaptive grid (see
        riccati.py), so solutions for different q live on different time
        grids: values must be read off by interpolation at the physical
        time u, never by reusing a grid index from another solution.
        """
        return float(np.interp(u, t, w))

    # 1. Upper bound w_q(u) <= c_alpha * u^{-alpha}, checked away from t=0 where
    # the explicit marching scheme (riccati.py docstring) is least accurate.
    bound_violations = {}
    max_ratio = {}
    for q, (t, w) in solutions.items():
        compact = t >= 1e-2
        bound = c * t[compact] ** (-alpha)
        ratio = w[compact] / bound
        bound_violations[q] = int(np.sum(ratio > 1.02))
        max_ratio[q] = float(np.max(ratio))

    # 2. Monotonicity of w_q(u) in q, for several fixed u.
    monotonicity = {}
    for u in config.EXP1_U_MONOTONICITY:
        values = [w_at(solutions[q][0], solutions[q][1], u) for q in q_grid]
        monotonicity[u] = {
            "q_grid": q_grid,
            "w_q_u": values,
            "is_nondecreasing": bool(np.all(np.diff(values) >= -1e-9)),
        }

    # 3. Exact scaling relation at kappa = 0: w_q(u) = u^{-alpha} * w_{q u^beta}(1).
    u_s = config.EXP1_U_SCALING
    scaling_errors = {}
    for q in q_grid:
        t_q0, w_q_kappa0 = solve_riccati(q, alpha, 0.0, sigma, T, n_steps)
        lhs = w_at(t_q0, w_q_kappa0, u_s)
        q_scaled = q * u_s ** beta
        t_scaled, w_scaled = solve_riccati(q_scaled, alpha, 0.0, sigma, T, n_steps)
        rhs = u_s ** (-alpha) * w_at(t_scaled, w_scaled, 1.0)
        rel_err = abs(lhs - rhs) / (abs(rhs) + 1e-12)
        scaling_errors[q] = {"lhs": float(lhs), "rhs": float(rhs), "rel_error": float(rel_err)}

    # 4. Singular limit: u^alpha * w_q(u) -> c_alpha as q -> infinity.
    u_fixed = 0.3
    singular_limit = {
        q: float(u_fixed ** alpha * w_at(solutions[q][0], solutions[q][1], u_fixed))
        for q in q_grid
    }

    # 4b. Extra large-q points beyond direct-grid resolution (see src/config.py
    # EXP1_Q_GRID_RUN comment): reach them via the exact kappa=0 scaling
    # identity w_q(u) = u^{-alpha} w_{q u^beta}(1), evaluated at Q = q*u^beta
    # held at a numerically feasible magnitude. This is the same rescaling
    # the paper itself uses to take the q -> infinity limit (Sec. 2.2, p. 6-7).
    from src.riccati import w_at_one

    large_q_singular_limit = {}
    for q in config.EXP1_Q_LARGE_VIA_SCALING:
        beta_pow = q ** (-1.0 / beta)
        u_implied = min(0.3, 50.0 * beta_pow)  # keeps Q = q*u^beta in a stable range
        Q_eff = q * u_implied ** beta
        g = w_at_one(Q_eff, alpha, kappa, sigma, n_steps=n_steps)
        large_q_singular_limit[q] = {
            "u_implied": float(u_implied),
            "Q_effective": float(Q_eff),
            "u_alpha_w_q_u": float(g),  # = u_implied^alpha * w_q(u_implied) by the scaling identity
            "ratio_to_c_alpha": float(g / c),
        }

    results = {
        "alpha": alpha,
        "kappa": kappa,
        "sigma": sigma,
        "c_alpha": c,
        "beta": beta,
        "n_steps": n_steps,
        "q_grid": q_grid,
        "bound_violations_per_q": bound_violations,
        "max_ratio_w_over_bound": max_ratio,
        "monotonicity_in_q": monotonicity,
        "scaling_relation_kappa0": scaling_errors,
        "singular_limit_u_alpha_w_q": singular_limit,
        "singular_limit_target_c_alpha": c,
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_DIR / "exp1_riccati_summary.json", "w") as f:
        json.dump(results, f, indent=2, default=str)

    _plot(solutions, c, alpha, u_fixed, singular_limit)
    return results


def _plot(solutions, c, alpha, u_fixed, singular_limit):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

    ax = axes[0]
    for q, (t, w) in solutions.items():
        compact = t >= 1e-2  # plot away from the grid's adaptive near-zero region
        ax.loglog(t[compact], w[compact], label=f"q={q:g}")
    t_plot = np.geomspace(1e-2, 1.0, 200)
    ax.loglog(t_plot, c * t_plot ** (-alpha), "k--", label=r"$c_\alpha u^{-\alpha}$ bound")
    ax.set_xlabel("u")
    ax.set_ylabel(r"$w_q(u)$")
    ax.set_title("Riccati solutions and the bound (paper Sec. 2.2)")
    ax.legend(fontsize=7)

    ax = axes[1]
    q_grid = list(singular_limit.keys())
    scaled = [singular_limit[q] for q in q_grid]
    ax.semilogx(q_grid, scaled, "o-", label=rf"$u^\alpha w_q(u)$ at $u={u_fixed}$")
    ax.axhline(c, color="k", linestyle="--", label=r"$c_\alpha$")
    ax.set_xlabel("q")
    ax.set_ylabel(r"$u^\alpha w_q(u)$")
    ax.set_title("Singular limit as $q\\to\\infty$")
    ax.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "exp1_riccati_bounds.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true", help="use the paper's full configuration")
    args = parser.parse_args()
    out = run(full=args.full)
    print(json.dumps({k: v for k, v in out.items() if k != "monotonicity_in_q"}, indent=2, default=str))
