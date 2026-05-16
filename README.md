
# Anvil P-E

Minimal, clean README for the Anvil P-E project.

## Overview

Anvil P-E is a compact research codebase for simulating and analyzing physical dynamics, retrieval, and memory models used in experiments and benchmarks.

## Quick start

- Create a virtual environment and install dependencies (example):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

- Run tests:

```powershell
pytest -q
```

## Changing noise and seed

The synthetic evaluation script controls query noise and random seeds in-place. Edit the following in `experiments/adapters/evaluate.py` to modify behavior:

- `noise_levels` in `run_evaluation()` — the list of noise values used when generating queries.
- `seeds` in `run_evaluation()` — the list of integer seeds used for repeatable runs.
- `make_queries(..., noise=..., seed=...)` — per-call defaults for query noise and RNG seed.
- `TwinMemoryGenerator(..., twin_noise=..., seed=...)` in `evaluate_seed()` — the noise used when generating stored patterns and the generator seed.

Example: to run with a single seed and lower noise, change the top-level variables and run the script:

```python
# in experiments/adapters/evaluate.py
seeds = [123]
noise_levels = [0.1]

# then run
python experiments/adapters/evaluate.py
```

This keeps experiments reproducible while letting you sweep noise values and seeds easily.

## Project layout

- `core/` — core modules: dynamics, energy, memory store, retrieval, precision, models
- `experiments/` — experiment scripts and evaluations
- `benchmark/` — benchmarking utilities
- `visualization/` — (removed) analysis helpers
- `tests/` — unit and integration tests
