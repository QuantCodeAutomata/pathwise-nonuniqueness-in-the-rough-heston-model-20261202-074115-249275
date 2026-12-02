#!/usr/bin/env bash
# Runs the test suite and every experiment at its reduced (default) configuration.
# Use `python -m exp.exp_N --full` manually to run the paper's full configuration.
set -uo pipefail
cd "$(dirname "$0")"

python -m pytest -q
python -m exp.exp_1
python -m exp.exp_2
python -m exp.exp_3
python -m exp.exp_4
python -m exp.exp_5
