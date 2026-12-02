"""Parameters for all experiments, taken from the paper "Pathwise Nonuniqueness
in the Rough Heston Model" (Neuman, 2026), Sections 1-5.

No market data is used anywhere in this repository: every experiment is a
deterministic or Monte Carlo study of the fractional Riccati equation (2.4)
and the rough Heston variance equation (1.1)/(2.2), both defined purely by
the parameters below.
"""

# ---------------------------------------------------------------------------
# Common model parameters (paper Eq. (1.1): alpha = H + 1/2, H in (0, 1/2))
# ---------------------------------------------------------------------------
ALPHA = 0.6          # roughness parameter alpha in (1/2, 1); H = alpha - 1/2 = 0.1 (Sec. 1)
KAPPA = 1.0          # mean-reversion speed kappa > 0 (Eq. (1.1))
THETA = 0.04         # long-run variance theta > 0 (Eq. (1.1))
SIGMA = 0.3          # vol-of-vol sigma > 0 (Eq. (1.1))
V0 = 0.04            # initial variance v_0 > 0 (Eq. (1.1))
T_HORIZON = 1.0      # time horizon T (not specified by the paper; a convenient unit horizon)

# Derived constants used throughout (Sec. 2, Eq. (2.1))
# beta = 2*alpha - 1, a = sigma^2 / 2, c_alpha = 2*beta*Gamma(1-alpha) / (sigma^2*Gamma(2-2alpha))

# ---------------------------------------------------------------------------
# exp_1: Fractional Riccati equation bounds and singular limit (Sec. 2.2)
# ---------------------------------------------------------------------------
EXP1_Q_GRID_PAPER = [0.0, 1.0, 10.0, 100.0, 1_000.0, 10_000.0]  # point-mass weights q for F = q*delta_0, following the range used to illustrate the singular limit in Sec. 2.2
# The point mass's response w_q develops a spike of width ~ q^{-1/beta} near t=0
# (beta = 2*alpha-1 = 0.2 at ALPHA=0.6); the damped Picard iteration that solves
# the Volterra fixed point becomes numerically unstable (iterates underflow to
# zero or diverge in double precision) once q is pushed much beyond a few
# thousand, whether q is reached directly or through the exact kappa=0 scaling
# identity w_q(u) = u^{-alpha} w_{q u^beta}(1) (Sec. 2.2). EXP1_Q_GRID_RUN keeps
# every q for which the direct solve is verified stable (monotone in q,
# satisfies the bound at every grid point); q = 10000 from EXP1_Q_GRID_PAPER is
# out of this stable range and is reported as not reproduced.
EXP1_Q_GRID_RUN = [0.0, 1.0, 10.0, 100.0, 1_000.0, 3_000.0]
EXP1_N_TIME_PAPER = 4000    # time points on (0, T] for the paper configuration (not specified; numerical accuracy choice)
EXP1_N_TIME_RUN = 700      # time points actually used (reduced for runtime; same method and horizon)
EXP1_T = 1.0                 # horizon T for the Riccati solve (Sec. 2.2)
EXP1_U_MONOTONICITY = [0.05, 0.1, 0.3, 0.6, 1.0]  # fixed u values for the monotonicity-in-q check
EXP1_U_SCALING = 0.37        # a single u value used to verify the scaling relation w_q(u) = u^-a w_{q u^b}(1)

# ---------------------------------------------------------------------------
# exp_2: Conditional zero-boundary estimate for rough Heston variance (Prop. 2.2)
# ---------------------------------------------------------------------------
EXP2_N_STEPS_PAPER = 2000       # time steps on [0, T] for the paper configuration (Sec. 2.2, "implementation_notes")
EXP2_N_STEPS_RUN = 600          # time steps actually used (reduced for the O(N^2) convolution cost)
EXP2_N_PATHS_PAPER = 300_000     # Monte Carlo paths for the paper configuration ("implementation_notes": 1e5-5e5)
EXP2_N_PATHS_RUN = 40_000        # paths actually used (reduced Monte Carlo repetitions, same method)
EXP2_ZERO_THRESHOLD = 1e-8        # threshold below which V_t is counted as exactly zero
EXP2_I_INTERVAL = (0.3, 0.7)      # compact interval I subset (0, infinity) used for the estimate (Sec. 2.2 methodology)
EXP2_H_GRID = [0.002, 0.005, 0.01, 0.02, 0.04, 0.08]  # lags h used to estimate P(V_{t+h}>0 | V_t=0)
EXP2_T_COND = 0.5                 # conditioning time t in I used for the conditional-probability estimate
EXP2_P_EXPONENT = 0.3             # exponent p in (beta, alpha) solving d_p < sigma^2 c_alpha (Eq. (2.12)); gives eta=p-beta=0.1
EXP2_SEED = 20261202

# ---------------------------------------------------------------------------
# exp_3: Immigrant process under size bias (Sec. 3, Lemma 3.1)
# ---------------------------------------------------------------------------
EXP3_EPS = 0.01                   # pulse mass epsilon (Eq. (3.1))
EXP3_R_GRID = [0.02, 0.04, 0.06, 0.08, 0.1]  # ages r with d <= r/8 (Lemma 3.1 range)
EXP3_N_STEPS_PAPER = 2000          # time steps per unit age (paper configuration, implementation_notes)
EXP3_N_STEPS_RUN = 500             # time steps actually used per path (reduced for the O(N^2) convolution)
EXP3_N_PATHS_PAPER = 200_000        # Monte Carlo paths for the paper configuration (implementation_notes: 5e4-2e5)
EXP3_N_PATHS_RUN = 30_000           # paths actually used (reduced Monte Carlo repetitions)
EXP3_GAMMA = 0.05                   # exponent gamma > 0 in the envelope bound (3.4) (paper leaves gamma unspecified)
EXP3_C_CONST = 0.5                  # constant c in Q(U_r >= c r^beta, ...) >= p0, calibrated from the simulated mean
EXP3_C_UPPER = 4.0                   # constant C in Q(..., Z_r <= C r^alpha) >= p0
EXP3_SEED = 20261203

# ---------------------------------------------------------------------------
# exp_4: Coupled approximations X^eps, Y^eps and separation (Sec. 4, Thm. 1.1)
# ---------------------------------------------------------------------------
EXP4_EPS_GRID_PAPER = [0.1, 0.05, 0.02, 0.01, 0.005]  # pulse masses epsilon (description "data_requirements")
EXP4_EPS_GRID_RUN = [0.1, 0.05, 0.02]                  # epsilon values actually used (reduced grid density)
EXP4_N_STEPS_PAPER = 2000          # time steps on [0, T] for the paper configuration
EXP4_N_STEPS_RUN = 500             # time steps actually used (reduced for the O(n_eps * N^2) convolution cost)
EXP4_N_PATHS_PAPER = 50_000         # Monte Carlo paths per epsilon (implementation_notes: 1e4-5e4)
EXP4_N_PATHS_RUN = 4_000            # paths actually used per epsilon (reduced Monte Carlo repetitions)
EXP4_SEPARATION_THRESHOLD = 0.01    # threshold ell for sup_t |X^eps_t - Y^eps_t| >= ell (description, Sec. 4.3)
EXP4_SEED = 20261204

# ---------------------------------------------------------------------------
# exp_5: Change of measure and competing-process control (Sec. 4.2)
# ---------------------------------------------------------------------------
EXP5_EPS = 0.01                    # pulse mass epsilon, shared convention with Sec. 3
EXP5_R_GRID = [0.02, 0.04, 0.06, 0.08, 0.1]  # ages r, same range as exp_3 (r < T/6, Sec. 4.2)
EXP5_N_STEPS_PAPER = 2000
EXP5_N_STEPS_RUN = 500
EXP5_N_PATHS_PAPER = 300_000        # implementation_notes: 1e5-5e5 paths for the double change of measure
EXP5_N_PATHS_RUN = 25_000
EXP5_GAMMA = 0.05                   # exponent gamma < eta/3 used in the Girsanov cutoff (Sec. 4.2, after (4.9))
EXP5_SEED = 20261205

# ---------------------------------------------------------------------------
# Execution-time control
# ---------------------------------------------------------------------------
# Every exp/*.py script accepts --full to run with the *_PAPER configuration
# instead of the reduced *_RUN configuration documented above.
