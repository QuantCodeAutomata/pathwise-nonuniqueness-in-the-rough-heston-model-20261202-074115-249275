# Pathwise Nonuniqueness in the Rough Heston Model

Replication of numerical experiments from:

Eyal Neuman, "Pathwise Nonuniqueness in the Rough Heston Model", 25 November 2026
(arXiv:2612.02277 [math.PR]).

The paper proves that the square-root Volterra variance equation of the rough
Heston model,

    V_t = v_0 + kappa * int_0^t K_alpha(t-s) (theta - V_s) ds
              + sigma * int_0^t K_alpha(t-s) sqrt(V_s) dB_s,   K_alpha(t) = t^(alpha-1)/Gamma(alpha),

admits two continuous nonnegative solutions driven by the same Brownian
motion that differ with positive probability, so pathwise uniqueness fails
for every correlation rho. The construction rests on (i) the singular limit
of the fractional Riccati equation (2.4), (ii) a conditional zero-boundary
estimate for the variance process (Proposition 2.2), (iii) a size-bias change
of measure applied to a single immigrant (Section 3, Lemma 3.1), and (iv) a
coupling of a pulse-immigration process with the constant-immigration process
(Section 4, Theorem 1.1).

This repository is a purely numerical/simulation study: no market data is
used anywhere, since every quantity in the paper is a deterministic function
or a stochastic process defined directly by the model parameters.

## Repository layout

```
src/            fractional kernels, Riccati solver, rough Heston SDE simulator,
                immigrant process, coupling construction, change-of-measure tools
exp/            one script per experiment (exp_1 .. exp_5)
tests/          unit tests for src/
data/           empty (no external data is loaded; kept for layout compliance)
results/        RESULTS.md and the saved metrics/figures of each experiment
```

## Setup

```bash
pip install -r requirements.txt
```

No API keys are required: the paper's experiments involve no market data.

## Running the tests

```bash
python -m pytest -q
```

## Running the experiments

Each experiment can be run at a reduced configuration (default, chosen to
finish within the time available for this replication) or at the paper's
full configuration with `--full`:

```bash
python -m exp.exp_1              # fractional Riccati equation: bounds, monotonicity, singular limit
python -m exp.exp_2              # conditional zero-boundary estimate for rough Heston variance
python -m exp.exp_3              # immigrant process under size bias
python -m exp.exp_4              # coupled pulse/constant-immigration approximations (Theorem 1.1)
python -m exp.exp_5              # change of measure and competing-process control

python -m exp.exp_1 --full       # paper configuration (see src/config.py for the *_PAPER constants)
```

Each script writes its metrics to `results/exp_N_metrics.json` and its figures
to `results/exp_N_*.png`, overwriting any previous run.

## Reproduction entry point

```bash
./reproduce.sh
```

runs the test suite followed by every experiment at its reduced (default)
configuration.

See `results/RESULTS.md` for the comparison between the simulated/numerical
outcomes and the paper's statements, and for every deviation from the paper's
configuration.
