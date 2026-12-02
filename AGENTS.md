# Repository guide

Implements numerical experiments from Eyal Neuman, "Pathwise Nonuniqueness in
the Rough Heston Model" (25 November 2026, arXiv:2612.02277 [math.PR]).

## Layout

- `src/` — flat modules: `config.py` (all parameters), `kernels.py` (fractional
  kernel K_alpha, L, product-integration weights, c_alpha), `riccati.py`
  (fractional Riccati equation solver, Eq. (2.4)), `sde.py` (rough Heston
  variance Volterra SDE simulator, Eq. (1.1)/(2.2)), `immigrant.py` (pulse
  immigrant process and size-bias change of measure, Section 3),
  `coupling.py` (pulse/constant-immigration coupling, Section 4),
  `measure_change.py` (Girsanov drift and competing-process control, Section
  4.2).
- `exp/` — one script per experiment, `exp_1.py` .. `exp_5.py`, each runnable
  as `python -m exp.exp_N` (reduced configuration) or `python -m exp.exp_N
  --full` (paper configuration).
- `tests/` — pytest unit tests for every `src/` module.
- `results/` — `RESULTS.md` plus the metrics (`.json`) and static figures
  (`.png`) written by the experiment scripts. Rerunning an experiment
  overwrites its files; the numbers and verdicts in `RESULTS.md` must then be
  checked against the new files and updated by hand.
- `data/` — contains only an empty `__init__.py`. The paper's experiments
  involve no market data or external dataset; every object (the Riccati
  solution, the variance process, the immigrant process) is generated
  in-process from the model parameters in `src/config.py`.

## Commands

```bash
pip install -r requirements.txt
python -m pytest -q                       # all unit tests
python -m pytest -q -m "not market_data"  # equivalent here: no market_data tests exist
python -m exp.exp_1                       # .. exp_5, reduced configuration
python -m exp.exp_1 --full                # paper configuration
./reproduce.sh                            # tests + all five experiments (reduced configuration)
```

## Conventions

- All experiment parameters live in `src/config.py` as module-level
  `UPPER_CASE` variables, each with a one-line comment stating its meaning,
  unit, and source (a paper section/equation, or "not specified in the
  paper"). Where a run is reduced to fit the time available, the paper value
  and the executed value are both kept as adjacent `*_PAPER` / `*_RUN`
  variables; `--full` on an experiment script selects the `*_PAPER` values.
- No market data is read, cached, or committed anywhere in this repository.
- Tests use small, fast configurations (few grid points, few hundred Monte
  Carlo paths) to check the qualitative properties the paper states (signs,
  bounds, monotonicity, scaling relations, absence of look-ahead), not its
  exact reported constants.
- API keys are never required by this repository; it performs no external
  data access.
