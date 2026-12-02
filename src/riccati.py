"""Numerical solver for the fractional Riccati equation (2.4) with a point-mass
measure F = q*delta_0:

    w_q = q*K - K * (kappa*w_q + a*w_q^2),      a = sigma^2 / 2.

This is a Volterra--Hammerstein integral equation of the second kind with a
quadratic nonlinearity. Discretizing with the product-integration weights from
`kernels.py` (exact convolution of K against a left-point-constant
interpolant of w_q) turns it into an explicit marching scheme: at each new
time point t_i, every past contribution is known, and the only unknown is
w_q(t_i) itself, entering through the self-weight (lag 0) term. Because the
nonlinearity a*w_q^2 + kappa*w_q is quadratic, this self-reference reduces to
a single quadratic equation solved in closed form at every step -- there is no
need for a global fixed-point iteration over the whole time grid (unlike the
naive scheme suggested when q is large), and no regularization is required.

No existing library (scipy, statsmodels, arch) implements this
fractional-kernel Riccati-Volterra solver; it is a custom implementation of
paper Eq. (2.4).
"""

from __future__ import annotations

import numpy as np

from src.kernels import K_alpha


def _graded_grid(T: float, n_steps: int, grading: float, t_min: float = 1e-6) -> np.ndarray:
    """Geometric (log-uniform) grid t_1 < ... < t_N = T, t_1 = t_min.

    A constant ratio t_{i+1}/t_i keeps the *relative* resolution of each cell
    the same across all scales. This is needed because the nonlinear history
    term kappa*w + a*w^2 inherits the power-law singularity of
    w_q ~ q*K(t) ~ t^(alpha-1) near the origin: a polynomially graded grid
    t_i = T*(i/N)^p still has a large ratio t_2/t_1 for small i and resolves
    the singularity poorly exactly where it is strongest, while a geometric
    grid gives a bounded per-cell relative error uniformly, as is standard
    for weakly singular Volterra/Abel equations (Diethelm, "The Analysis of
    Fractional Differential Equations", Springer LNM 2004, Sec. 6.1; the
    paper's implementation_notes for Experiment 1 recommend a grid "refined
    near zero", for which a geometric grid is the natural choice). The
    `grading` argument is kept for backward compatibility but unused.
    """
    del grading
    ratio = (T / t_min) ** (1.0 / (n_steps - 1))
    return t_min * ratio ** np.arange(n_steps)


def solve_riccati(
    q: float,
    alpha: float,
    kappa: float,
    sigma: float,
    T: float,
    n_steps: int,
    grading: float = 3.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Solve w_q of the fractional Riccati equation (2.4) with F = q*delta_0 on a
    graded grid t_1 < ... < t_N = T (t_0 = 0 implicit).

    Marching scheme (product integration / convolution quadrature): on each
    past interval [t_j, t_{j+1}] the nonlinear history g(w) = kappa*w + a*w^2
    is held at its value at the interval's right endpoint w(t_{j+1}), and
    K(t_{i+1}-s) is integrated exactly against this piecewise-constant
    interpolant:

        weight[i, j] = integral_{t_j}^{t_{j+1}} K(t_{i+1}-s) ds
                     = ((t_{i+1}-t_j)^alpha - (t_{i+1}-t_{j+1})^alpha) / (alpha*Gamma(alpha)).

    The forcing term q*K is convolved exactly against the point mass q*delta_0,
    giving q*K(t_{i+1}) pointwise (no quadrature needed there). At each new
    grid point i, every term is known except the self-interval (j = i), whose
    unknown w_i enters quadratically; this reduces to one scalar quadratic
    equation solved in closed form, so no outer fixed-point iteration over q
    is needed.

    Returns (t, w) with t.shape == w.shape == (n_steps,).
    """
    if alpha <= 0.5 or alpha >= 1.0:
        raise ValueError(f"alpha must lie in (1/2, 1), got {alpha}")
    if q < 0:
        raise ValueError(f"q must be nonnegative, got {q}")
    if n_steps < 2:
        raise ValueError("n_steps must be >= 2")

    from scipy.special import beta as beta_fn
    from scipy.special import gamma as gamma_fn

    a = sigma ** 2 / 2.0
    beta_exp = 2.0 * alpha - 1.0
    # Adaptive first grid point. Near t = 0, w_q(s) ~ q*K(s) (paper Sec. 2.2,
    # the asymptotic used as an initial guess in the implementation notes).
    # The self-interval step at i = 0 and the head correction below both rely
    # on this asymptotic holding throughout [0, t_1], which requires
    # q*t_1^beta to be small. A fixed t_1 = 1e-6 satisfies this for
    # moderate q but not for the large q used to probe the singular limit
    # w_infinity, where it produces a spurious cancellation in the i = 0
    # quadratic step and a breakdown of the marching scheme. Scaling
    # t_1 = min(1e-6, (eps_q/q)^(1/beta)) keeps q*t_1^beta <= eps_q = 1e-2
    # uniformly in q, at the cost of a wider geometric grid span for large q
    # (still resolved by n_steps points, just at a coarser per-step ratio).
    eps_q = 1e-2
    t_min = 1e-6 if q <= 0 else min(1e-6, (eps_q / q) ** (1.0 / beta_exp))
    t_grid = _graded_grid(T, n_steps, grading, t_min=t_min)
    t_full = np.concatenate(([0.0], t_grid))  # t_full[j] = t_j, j = 0, ..., n_steps

    qK_point = q * K_alpha(t_grid, alpha)

    w = np.zeros(n_steps)
    nonlinear_hist = np.zeros(n_steps)  # g(w(t_{j+1})) = kappa*w_j + a*w_j^2

    gam = gamma_fn(alpha)
    beta = 2.0 * alpha - 1.0
    # Exact head correction for the j = 0 interval [t_0, t_1] = [0, t_1]. For
    # j >= 1, the geometric grid keeps the ratio t_{j+1}/t_j bounded away from
    # 1 at a fixed, N-independent level, so the right-endpoint
    # product-integration weight used below converges as N grows. The j = 0
    # interval is different: t_0 = 0 exactly, so w_q(s) ~ q*K(s) (paper Sec.
    # 2.2) diverges as s -> 0+, and a right-endpoint estimate of g(w) on
    # [0, t_1] uses only g(w(t_1)), understating the true integral by an
    # amount that does not shrink with N because t_1 = t_min is fixed. Since
    # t_1 is tiny, w(s) ~ q*K(s) is accurate throughout [0, t_1], so this
    # contribution to the history convolution is computed in closed form via
    # the incomplete beta integral (substituting s = t_{i+1}*x):
    #   int_0^{t_1} K(t_{i+1}-s) K(s)^m ds
    #     = t_{i+1}^{(m+1)*alpha-m} / Gamma(alpha)^(m+1)
    #       * B(m*(alpha-1)+alpha, alpha) * I_{t_1/t_{i+1}}(m*(alpha-1)+alpha, alpha)
    # for m = 1 (the kappa*w term) and m = 2 (the a*w^2 term), with I_z the
    # regularized incomplete beta function (scipy.special.betainc).
    from scipy.special import betainc

    t_ip1_all = t_full[1:]  # t_{i+1} for i = 0, ..., n_steps-1
    z = t_grid[0] / t_ip1_all
    head_lin = np.zeros(n_steps)
    head_quad = np.zeros(n_steps)
    if kappa > 0:
        head_lin[1:] = (
            t_ip1_all[1:] ** beta / gam ** 2
            * beta_fn(alpha, alpha)
            * betainc(alpha, alpha, z[1:])
        )
    head_quad[1:] = (
        t_ip1_all[1:] ** (3.0 * alpha - 2.0) / gam ** 3
        * beta_fn(beta, alpha)
        * betainc(beta, alpha, z[1:])
    )
    head_known = kappa * q * head_lin + a * q ** 2 * head_quad

    for i in range(n_steps):
        t_ip1 = t_full[i + 1]
        if i >= 2:
            # weight_{i,j} for j = 1, ..., i-1 (interior past intervals; j = 0
            # is replaced by the exact head_known correction above)
            left = t_ip1 - t_full[1:i]        # t_{i+1} - t_j
            right = t_ip1 - t_full[2:i + 1]   # t_{i+1} - t_{j+1}
            # left^alpha - right^alpha, computed as right^alpha*expm1(alpha*log(left/right))
            # to avoid catastrophic cancellation when left and right are close
            # (as they are on a geometric grid, where consecutive points differ
            # by a small constant ratio at every scale, however small).
            weights_ij = right ** alpha * np.expm1(alpha * np.log(left / right)) / (alpha * gam)
            known = head_known[i] + np.dot(weights_ij, nonlinear_hist[1:i])
        elif i == 1:
            known = head_known[i]
        else:
            known = 0.0
        S = qK_point[i] - known
        # Self-interval weight: integral_{t_i}^{t_{i+1}} K(t_{i+1}-s) ds = (t_{i+1}-t_i)^alpha / (alpha*Gamma(alpha))
        w0 = (t_ip1 - t_full[i]) ** alpha / (alpha * gam)
        A_coef = a * w0
        B_coef = 1.0 + kappa * w0
        # Positive root of A_coef*w^2 + B_coef*w - S = 0. The textbook formula
        # (-B+sqrt(B^2+4AS))/(2A) cancels catastrophically in floating point
        # whenever A_coef*S << B_coef**2 (e.g. sigma near 0, or S large and
        # A_coef tiny at the start of the graded grid): B^2+4AS then rounds to
        # exactly B^2, giving sqrt(disc)-B = 0 and w = 0 for every step. The
        # algebraically equivalent form 2*S/(B+sqrt(disc)) has no cancellation
        # and reduces to the linear root S/B_coef as A_coef -> 0.
        disc = B_coef ** 2 + 4.0 * A_coef * S
        root = 2.0 * S / (B_coef + np.sqrt(disc)) if disc > 0 else 0.0
        w[i] = max(root, 0.0)
        nonlinear_hist[i] = kappa * w[i] + a * w[i] ** 2

    return t_grid, w


def solve_riccati_grid(
    q_values: list[float],
    alpha: float,
    kappa: float,
    sigma: float,
    T: float,
    n_steps: int,
) -> dict[float, tuple[np.ndarray, np.ndarray]]:
    """Solve the Riccati equation for several values of q; returns {q: (t, w)}."""
    return {q: solve_riccati(q, alpha, kappa, sigma, T, n_steps) for q in q_values}
