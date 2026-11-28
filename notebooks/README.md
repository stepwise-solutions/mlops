# Notebooks (local exploration)

This folder is for data scientists exploring models **locally**. It is part of the git repo, but it is **not** part of the published `mlops` wheel.

| Included in | notebooks/ |
| --- | --- |
| Shared package feed (wheel / sdist) | No |
| CI quality / publish jobs | No (optional dep group) |
| Local clone + `uv sync --group notebooks` | Yes |

Promote stable code into `src/mlops/` (or a job repo). Leave experiments, plots, and scratch cells here.

## Setup

From the repo root (after the normal `uv sync --frozen`):

```powershell
uv sync --group notebooks
uv run --group notebooks jupyter lab
```

Or open VS Code / Cursor against this folder and select the interpreter at `.venv\Scripts\python.exe`. The `mlops` package is already editable-installed into that venv.

## Conventions

- Name files with a short prefix and topic: `01_churn_baseline.ipynb`
- Put large or regenerated outputs under `outputs/` (gitignored)
- Prefer importing the library: `from mlops import load_settings, Pipeline, ...`
- Do not `pip install` / `%pip install`; use `uv add` or `uv add --group notebooks`
- When an experiment becomes a real feature, move it into `src/mlops` with tests — do not treat notebooks as the production API

## Template (script-friendly)

Duplicate [`_template_experiment.ipynb`](_template_experiment.ipynb) for each new experiment. Layout:

| Section | Purpose |
| --- | --- |
| 0 Header | Purpose, owner, target, data source, date |
| 1 Parameters | One cell tagged `parameters` (Papermill) |
| 2 Imports | Single cell, no install magic |
| 3–7 Functions | `load_data` → `clean` → `add_features` → `build_pipeline` → `evaluate` |
| 8 Orchestration | Short `main()` that only calls the functions |
| 9 Results | Inspect metrics; optional local `joblib` / JSON handoff |
| 10 Notes | Limitations and next ideas |

Notebooks stay on **build and train**. Experiment tracking / model registry belong in the promoted job script, not here.

That shape converts cleanly to a `.py` job: copy imports + defs, keep `main()`, drop markdown/plots.

## Starter

Open [`00_getting_started.ipynb`](00_getting_started.ipynb) to confirm the editable install and a tiny pipeline run.

## Examples

| Notebook | Task |
| --- | --- |
| [`01_simple_regression.ipynb`](01_simple_regression.ipynb) | Housing-price `RandomForestRegressor` from local datalake CSV |

Seed the local S3 mimic first: `uv run python scripts/seed_datalake.py` (see [`datalake/README.md`](../datalake/README.md)).
