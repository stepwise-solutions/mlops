# Jobs (production scripts)

Notebooks explore. Jobs train and **productionize** through the shared `mlops` package.

| Notebook | Job |
| --- | --- |
| `notebooks/01_simple_regression.ipynb` | `jobs/simple_regression.py` |

## Simple regression

Seed the local S3-style datalake once (gitignored, not part of the package):

```powershell
uv run python scripts/seed_datalake.py
```

Then run the job (default `--data-path` points at the datalake CSV):

```powershell
uv run python jobs/simple_regression.py --config configs/simple_regression.yaml
```

This will:

1. Load housing data from `datalake/mlops-lake/raw/housing/sale_prices/...`
2. Train the housing-price `RandomForestRegressor` (same logic as the notebook)
3. Log params/metrics via `MlflowTracker`
4. Persist the model with `productionize_sklearn_model`
5. Register it and set the `staging` alias via `MlflowRegistry`

Skip registry:

```powershell
uv run python jobs/simple_regression.py --registered-model-name ""
```
