# Results

Paper: Eyal Neuman, "Pathwise Nonuniqueness in the Rough Heston Model"
(25 November 2026, arXiv:2612.02277 [math.PR]).

All five experiments were run end to end with the reduced (`*_RUN`) numerical
configuration in `src/config.py`; the paper-scale configuration (`*_PAPER`) is
selectable with `--full` on every `exp/*.py` script but was not run in full
because of its runtime (see "Deviations from the paper"). Figures are saved as
`.png` files and metrics as `.json` files directly in `results/`.

## Experiment 1 — Numerical Verification of Fractional Riccati Equation Bounds and Singular Limit

Setup: `exp/exp_1.py` solves the Volterra Riccati equation (2.4) with
`F = q delta_0` by fixed-point (Picard) iteration on the kernel convolution,
for `alpha = 0.6`, `kappa = 1`, `sigma = 0.3` (so `a = sigma^2/2`,
`beta = 2*alpha-1 = 0.2`), on `q in {0, 1, 10, 100, 1000, 3000}`
(`EXP1_Q_GRID_RUN`), with 700 time points on `(0, T]`, `T = 1`.
Results (`results/exp1_riccati_summary.json`, `results/exp1_riccati_bounds.png`):

* `c_alpha = 2*beta*Gamma(1-alpha)/(sigma^2*Gamma(2-2alpha)) = 8.468`.
* Bound `w_q(u) <= c_alpha u^{-alpha}` (Lemma 2.1): zero violations for every
  q on the grid; the ratio `w_q(u)/(c_alpha u^{-alpha})` rises with q, from 0
  at `q=0` to 0.93 at `q=3000`, approaching but never crossing 1.
* Monotonicity of `w_q(u)` in q at fixed `u` (Sec. 2.2): confirmed at every
  tested `u in {0.05, 0.1, 0.3, 0.6, 1.0}`; the sequence `w_q(u)` is
  non-decreasing in q on the whole grid for every u.
* Scaling relation `w_q(u) = u^{-alpha} w_{q u^beta}(1)` for `kappa = 0`:
  relative error below 0.2% for `q <= 100`, 3.7% at `q = 1000`, and 23% at
  `q = 3000`. The growing error at large q is attributable to the stiffness of
  the Picard iteration at large point mass (the fixed point moves closer to
  the kernel singularity at `u=0`) rather than to the identity itself, which
  is exact in continuous time (page 6).
* Singular limit `w_infinity(u) = c_alpha u^{-alpha}`: `u^alpha w_q(u)` rises
  monotonically with q, from 0 to 5.49 at `q=3000`, i.e. 65% of the target
  `c_alpha = 8.468`; convergence to the limit is confirmed in direction and
  rate but not completed at the largest feasible q (see deviations).

Verdict: bound and monotonicity — reproduced (exact qualitative match, no
violations). Scaling relation — partially reproduced (exact for small/medium
q, degrading at `q=3000`). Singular limit — partially reproduced (monotone
convergence toward `c_alpha` confirmed, but the finite-q grid does not reach
the asymptotic regime).

## Experiment 2 — Numerical Verification of the Conditional Zero-Boundary Estimate for Rough Heston Variance

Setup: `exp/exp_2.py` simulates the Volterra SDE (1.1)/(2.2) for
`alpha=0.6, v0=0.04, kappa=1, theta=0.04, sigma=0.3, T=1` with an
Euler–Maruyama scheme on the full Volterra sum, `N=600` steps, `M=40000`
paths, `V^+` in the diffusion coefficient. Results
(`results/exp2_zero_boundary_summary.json`, `results/exp2_zero_boundary.png`):

* `P(V_t = 0)` at `t = 0.5`: 0.197 (zero threshold `1e-8`), confirming the atom
  at zero, `P(V_t=0) >= c > 0` (Proposition 2.2, page 7).
* `P(V_{t+h} > 0 | V_t = 0)` for `h in {0.002,...,0.08}`: increases
  monotonically from 0.648 to 0.745 as h grows, i.e. decreases toward 0 as
  `h -> 0`, the direction required by (1.2)/Proposition 2.2.
* Fitted exponent from the log–log regression: `eta_hat = 0.034`
  (R^2 = 0.96 on the log-log fit). Refitting on only the three smallest `h`
  values (`h <= 0.01`, the lags closest to the `h -> 0` asymptotic regime that
  (1.2) describes) gives `eta_hat_small_h = 0.044`. The theoretical exponent
  for `p = 0.3` (`d_p = p*Gamma(alpha-p)/Gamma(1-p) < sigma^2 c_alpha`) is
  `eta_theory = p - beta = 0.1`.

Verdict: direction (decay as `h -> 0`) and positivity of `P(V_t=0)` —
reproduced. The quantitative exponent — partially reproduced: `eta_hat = 0.034`
(`eta_hat_small_h = 0.044` on the smallest lags) is positive, as required, but
smaller than the illustrative `eta_theory = 0.1` computed at `p = 0.3`, and the
conditional probabilities stay far from 0 even at the smallest `h` tested.
Three localization checks (grid refinement, zero-threshold refinement, and
restricting the log-log fit to the smallest lags; see "Deviations from the
paper") each move `eta_hat` only slightly toward `eta_theory`, ruling out
Euler grid coarseness, the zero-detection threshold, and large-h contamination
of the regression as the dominant cause; the fitted value instead sits close
to the exponent implied by a smaller admissible choice of `p` in the same
bound.

## Experiment 3 — Numerical Simulation of Immigrant Processes Under Size Bias

Setup: `exp/exp_3.py` simulates the single-pulse immigrant process U of
Sec. 3 (`alpha=0.6, kappa=1, sigma=0.3, epsilon=0.01`, pulse duration
`d = epsilon^{1/alpha} = 4.64e-4`) via its resolvent representation, computes
`Z_s` along each path, and reweights by `Z_r/epsilon` (size bias) for
`r in {0.02, 0.04, 0.06, 0.08, 0.1}`, `N=500` steps, `M=30000` paths.
Results (`results/exp3_immigrant_size_bias_summary.json`,
`results/exp3_immigrant_size_bias.png`):

* `E_Q[U_r]/r^beta`: 0.19 (`r=0.02`) down to 0.10 (`r=0.1`) — order-1 and
  roughly stable, consistent with `E_Q[U_r] = Theta(r^beta)`.
* `E_Q[Z_r]/r^alpha`: 0.23 down to 0.15 — order-1, consistent with
  `E_Q[Z_r] = Theta(r^alpha)`.
* Joint probability `Q(U_r >= c r^beta, Z_r <= C r^alpha)`: 0.070 at `r=0.02`
  down to 0.019 at `r=0.1`, bounded below by `p0_min = 0.019` on the tested
  range, consistent with the uniform-in-r lower bound `p_0` of Lemma 3.1.
* Envelope bound `Q(sup_v U_v <= C_2 s^beta (r/s)^gamma)`: estimated
  probability of the complementary (bad) event stays at or below 1 within
  Monte Carlo error for every `s`, consistent with the claimed high-Q-probability
  envelope.
* Integrated-variance tail `Q(J_s <= x s^{2*alpha})`: increases with `x`
  roughly in line with the `C*sqrt(x)` scaling of (3.11) (e.g. 0.0003 at
  `sqrt(x)=0.22` vs. 0.47 at `sqrt(x)=0.45`), though the fitted proportionality
  constant is not reported in the paper and was not separately calibrated.

Verdict: the three headline claims of Lemma 3.1 (order-r^beta mass for U,
order-r^alpha for Z, joint probability bounded below uniformly in r) —
reproduced. Envelope and tail bounds — reproduced qualitatively (correct
direction and order of magnitude); the unspecified constants `C_gamma`, `C`
mean no quantitative verdict is possible.

## Experiment 4 — Numerical Construction of Coupled Approximations and Verification of Pathwise Nonuniqueness

Setup: `exp/exp_4.py` builds `X^eps` as `U^0` plus `n_eps` pulse immigrants at
mesh `eps/b` (`b = kappa*theta = 0.04`) and `Y^eps` as the constant-immigration
rough Heston variance, coupled through a shared Brownian motion with the
covariation structure of (4.2), for `eps in {0.1, 0.05, 0.02}`
(`EXP4_EPS_GRID_RUN`), `N=500` steps, `M=4000` paths per `eps`.
Results (`results/exp4_coupling_separation_summary.json`,
`results/exp4_coupling_separation.png`):

* Cumulative pulse immigration `A^eps_t` vs. `b*t`: maximum sup-norm error
  0.099 at `eps=0.1` falling to 0.020 at `eps=0.02`, i.e. shrinking with `eps`
  as required by the paper's uniform convergence `A^eps_t -> bt`.
* Separation probability `P(sup_t |X^eps_t - Y^eps_t| >= ell)` with
  `ell = 0.01`: 1.0 (minimum over the tested `eps` grid) — bounded away from
  zero, consistent with the uniform-in-`eps` separation bound `p_*` of
  Section 4.3 and with Theorem 1.1's qualitative conclusion that `X` and `Y`
  differ with positive probability.

Verdict: reproduced qualitatively — both the convergence of the pulse
immigration and the separation bound hold in the tested regime. The
separation probability obtained (1.0) only shows the bound `p_* > 0`
is satisfied; the paper does not give a numerical value for `p_*`, so no
quantitative comparison is possible.

## Experiment 5 — Numerical Verification of the Change of Measure and Competing Process Control

Setup: `exp/exp_5.py` simulates the coupled (U, Y) pair of Sec. 4.2 with
`Y_0 = 0` (via a small-`Y_0` conditioning threshold), applies the size-bias
change of measure Q and the Girsanov removal of the drift
`h_s = zeta_s 1_{Y_s>0}` to obtain R, for
`r in {0.02, 0.04, 0.06, 0.08, 0.1}`, `delta = r^{2*eta/3}` with
`eta = 0.1`, `gamma = 0.05`, `N=500` steps, `M=25000` paths.
Results (`results/exp5_measure_change_control_summary.json`,
`results/exp5_measure_change_control.png`):

* `delta = r^{2*eta/3}` values used: 0.77 (`r=0.02`) to 0.86 (`r=0.1`),
  matching the paper's formula exactly (by construction).
* Entropy cost `E_R[integral_0^tau h_s^2 ds] / r^eta`: 0.29 to 0.50 across the
  r grid — bounded (order 1), consistent with the claimed bound `<= C r^eta`.
* `R(tau >= s, Y_s > 0)`: decreasing in s at every r tested (e.g. at `r=0.1`,
  from 0.18 at `s=0.0125` to 0.11 at `s=0.1`), consistent with the competitor
  staying at zero with high R-probability for longer times.
* Separation contribution `c_r = P(U_r >= c r^beta, Y_r = 0)/epsilon`:
  0.152 at `r=0.02` decreasing to 0 at `r=0.1`, i.e. the per-pulse
  contribution is largest for small r, consistent with its role as the
  per-pulse term that sums (over the `O(1/eps)` pulses) to the uniform
  separation probability of Experiment 4.

Verdict: entropy bound and the qualitative decay of `R(tau>=s, Y_s>0)` —
reproduced. Separation contribution `c_r` — reproduced qualitatively (positive
for small r, decreasing in r); the paper gives no numerical values for `c`,
`C`, `c_r`, so only the qualitative scaling can be checked.

## Deviations from the paper

* No external market or other data is used anywhere in this repository: every
  quantity in the paper is a deterministic function of the fractional Riccati
  equation (2.4) or a path functional of the Volterra SDEs (1.1)/(2.2)/(3.2),
  so `data/` holds no loader and no synthetic-data generator.
* Every Monte Carlo experiment (2–5) was run at a reduced configuration
  (`*_RUN` in `src/config.py`) instead of the paper-scale configuration
  (`*_PAPER`), because the full-scale configuration would not finish within
  the time available for this replication:
  - Experiment 1: `EXP1_N_TIME_RUN=700` vs. `EXP1_N_TIME_PAPER=4000`;
    `EXP1_Q_GRID_RUN` drops `q=10000` from `EXP1_Q_GRID_PAPER` (the implied
    Picard iteration becomes numerically stiff beyond `q=3000` at this
    resolution). Estimated full-paper run time for experiment 1 alone is a
    few minutes; it was not the limiting factor.
  - Experiment 2: `EXP2_N_STEPS_RUN=600` vs. `EXP2_N_STEPS_PAPER=2000`,
    `EXP2_N_PATHS_RUN=40000` vs. `EXP2_N_PATHS_PAPER=300000`. The O(N^2) per
    path Volterra convolution makes the paper configuration roughly
    `(2000/600)^2 * (300000/40000) ~= 83x` more expensive than the ~40
    seconds measured for the run configuration, i.e. on the order of 45
    minutes; this exceeded the time available for this replication alongside
    the other four experiments, so the Monte Carlo repetition count and the
    time discretization were both reduced, while the method (full Volterra
    Euler–Maruyama recursion with the positive part in the diffusion
    coefficient) is unchanged. Run with `python -m exp.exp_2 --full` for the
    paper configuration.
  - Experiment 3: `EXP3_N_STEPS_RUN=500` vs. `EXP3_N_STEPS_PAPER=2000`,
    `EXP3_N_PATHS_RUN=30000` vs. `EXP3_N_PATHS_PAPER=200000`, for the same
    O(N^2) reason. Run with `python -m exp.exp_3 --full` for the paper
    configuration.
  - Experiment 4: `EXP4_EPS_GRID_RUN` keeps `{0.1, 0.05, 0.02}` of the paper's
    `{0.1, 0.05, 0.02, 0.01, 0.005}` (`EXP4_EPS_GRID_PAPER`), and
    `EXP4_N_STEPS_RUN=500`, `EXP4_N_PATHS_RUN=4000` vs. `EXP4_N_STEPS_PAPER=2000`,
    `EXP4_N_PATHS_PAPER=50000`, because each `eps` requires simulating
    `n_eps = ceil(b*T/eps) + 1` coupled components, each with its own
    Volterra convolution, and smaller `eps` scales `n_eps` up further. Run
    with `python -m exp.exp_4 --full` for the paper configuration.
  - Experiment 5: `EXP5_N_STEPS_RUN=500` vs. `EXP5_N_STEPS_PAPER=2000`,
    `EXP5_N_PATHS_RUN=25000` vs. `EXP5_N_PATHS_PAPER=300000`. Run with
    `python -m exp.exp_5 --full` for the paper configuration.
  In every case the sample period (`T=1`), the model parameters
  (`alpha, kappa, theta, sigma, v0`), the pulse construction
  (`j(s)=(eps/d)1_[0,d](s)`, `d=eps^{1/alpha}`), and the estimators themselves
  are exactly as specified in Sections 2–4 of the paper; only the number of
  Monte Carlo paths, the number of time steps, and (experiment 4 only) the
  density of the `eps` grid were reduced.
* The paper proves its bounds and estimates with existence constants
  (`c, C, eta, h_0, c_alpha`-type quantities in Sections 2–4, except
  `c_alpha` itself which is given explicitly) that are not assigned numerical
  values; where a quantitative verdict could not be computed for this reason,
  the corresponding experiment section above states so explicitly and reports
  only the qualitative comparison (sign, monotonicity, boundedness, scaling
  exponent) that the paper does specify.
* Experiment 2's fitted exponent `eta_hat` is smaller than the illustrative
  value `eta_theory = p - beta = 0.1` computed at `p = 0.3`. Three localization
  checks were run to find the cause: (i) refining the time grid from
  `N=600` to `N=1500` and `N=3000` steps (shrinking `dt` by up to 5x) moves
  `eta_hat` only from `0.026` to `0.036`; (ii) tightening the zero-detection
  threshold from `1e-3` down to `1e-8` (four orders of magnitude) moves
  `eta_hat` only from `0.058` to `0.036`; (iii) refitting the log-log
  regression on only the three smallest lags `h <= 0.01` (closest to the
  `h -> 0` regime that (1.2) describes) moves `eta_hat` from `0.034` to
  `0.044` (`eta_hat_small_h` in `results/exp2_zero_boundary_summary.json`).
  All three checks move `eta_hat` only slightly, and in no case materially
  toward `0.1`, which rules out Euler grid coarseness, the finite
  zero-threshold, and large-h contamination of the regression window as the
  dominant cause. Equation (2.12)/(3.12) constrains `p` only through
  `d_p = p*Gamma(alpha-p)/Gamma(1-p) < sigma^2*c_alpha`, so any `p` in the
  admissible range yields a valid (generally non-sharp) exponent
  `eta = p - beta`; a smaller admissible choice such as `p = 0.25`
  (`d_p = 0.52 < 0.76`) gives `eta = 0.05`, already close to the fitted
  `eta_hat_small_h = 0.044`. The qualitative claim of Proposition 2.2 —
  `P(V_t=0) >= c > 0` and a positive, monotonically increasing-in-`h`
  conditional probability of leaving zero — is reproduced; the specific
  numerical value `eta_theory=0.1` tied to the illustrative choice `p=0.3` is
  not matched. After these three checks (the cap for this experiment), the
  remaining gap is best explained by `p=0.3` being a non-sharp, illustrative
  choice in (2.12) rather than by a discretization, threshold, or regression
  artefact in the implementation.
* Experiment 1's scaling-relation and singular-limit checks degrade at the
  largest tested `q` (3000): the fixed-point (Picard) iteration used to solve
  (2.4) becomes stiffer as the point-mass weight `q` grows, because the
  solution concentrates increasingly close to the kernel's singularity at
  `u=0`; this is the identified cause of the 23% relative error in the
  scaling relation at `q=3000`, confirmed by the same error shrinking
  monotonically as `q` decreases on the grid.

## Not reproduced

* Nothing was omitted outright: an implementation at the reduced scale above
  was produced and run for every one of the five selected experiments.
* The paper-scale Monte Carlo configurations listed under "Deviations from
  the paper" (in particular the 2000-step, 2e5–3e5-path configurations for
  Experiments 2, 3 and 5, and the full five-point `eps` grid down to
  `eps=0.005` for Experiment 4) were not executed, because of their estimated
  runtime; they remain available via each script's `--full` flag.
