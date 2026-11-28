"""Production job promoted from notebooks/01_simple_regression.ipynb.

Trains the housing-price regressor, then productionizes it through the shared
mlops MLflow helpers (tracking + optional registry).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from mlops import load_settings, productionize_sklearn_model, seed_everything
from mlops.logging import get_logger
from mlops.registry import MlflowRegistry
from mlops.tracking import MlflowTracker

_LOGGER = get_logger(__name__)

# Local S3 mimic: s3://mlops-lake/raw/housing/sale_prices/year=2026/month=11/part-0000.csv
DEFAULT_DATA_PATH = (
    "datalake/mlops-lake/raw/housing/sale_prices/year=2026/month=11/part-0000.csv"
)


def resolve_data_path(path: str | Path) -> Path:
    """Resolve a datalake object path from cwd or the repo root."""

    candidate = Path(path)
    if candidate.is_file():
        return candidate.resolve()

    cwd = Path.cwd().resolve()
    for root in [cwd, *cwd.parents]:
        if (root / "pyproject.toml").is_file():
            rooted = root / path
            if rooted.is_file():
                return rooted.resolve()
            break

    raise FileNotFoundError(
        f"data file not found: {path} "
        "(seed the local datalake with: uv run python scripts/seed_datalake.py)"
    )


def load_data(path: str | Path) -> pd.DataFrame:
    """Load tabular training data from the local datalake (CSV or Parquet)."""

    file_path = resolve_data_path(path)
    if file_path.suffix.lower() == ".csv":
        return pd.read_csv(file_path)
    if file_path.suffix.lower() in {".parquet", ".pq"}:
        return pd.read_parquet(file_path)
    raise ValueError(f"unsupported data format: {file_path.suffix}")


def clean(df: pd.DataFrame, *, target_col: str) -> pd.DataFrame:
    out = df.copy()
    out.columns = [column.strip().lower() for column in out.columns]
    out = out.drop_duplicates().dropna(how="all")
    if target_col in out.columns:
        out[target_col] = pd.to_numeric(out[target_col], errors="coerce")
        out = out.dropna(subset=[target_col])
    if "sqft" in out.columns:
        out = out[out["sqft"] > 0]
    return out.reset_index(drop=True)


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if "year_built" in out.columns:
        out["home_age"] = 2026 - out["year_built"]
    if {"sqft", "bedrooms"}.issubset(out.columns):
        out["sqft_per_bedroom"] = out["sqft"] / out["bedrooms"].clip(lower=1)
    if {"bathrooms", "bedrooms"}.issubset(out.columns):
        out["bath_bed_ratio"] = out["bathrooms"] / out["bedrooms"].clip(lower=1)
    return out


def build_pipeline(
    params: dict[str, Any], feature_frame: pd.DataFrame, *, target_col: str
) -> Pipeline:
    feature_cols = [column for column in feature_frame.columns if column != target_col]
    numeric_cols = feature_frame[feature_cols].select_dtypes(include=["number"]).columns.tolist()
    categorical_cols = [column for column in feature_cols if column not in numeric_cols]

    preprocess = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                numeric_cols,
            ),
            (
                "cat",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                categorical_cols,
            ),
        ]
    )
    model = RandomForestRegressor(
        n_estimators=int(params["n_estimators"]),
        max_depth=int(params["max_depth"]),
        random_state=int(params["random_seed"]),
        n_jobs=-1,
    )
    return Pipeline(steps=[("preprocess", preprocess), ("model", model)])


def evaluate(model: Pipeline, X: pd.DataFrame, y: pd.Series) -> dict[str, float]:
    pred = model.predict(X)
    return {
        "mae": float(mean_absolute_error(y, pred)),
        "rmse": float(np.sqrt(mean_squared_error(y, pred))),
        "r2": float(r2_score(y, pred)),
        "mape": float(np.mean(np.abs((y - pred) / np.clip(np.abs(y), 1e-8, None))) * 100),
    }


def train(
    *,
    data_path: str,
    target_col: str,
    test_size: float,
    seed: int,
    n_estimators: int,
    max_depth: int,
) -> dict[str, Any]:
    seed_everything(seed)
    resolved = resolve_data_path(data_path)
    raw = load_data(resolved)
    featured = add_features(clean(raw, target_col=target_col))
    if target_col not in featured.columns:
        raise KeyError(f"target column missing after feature step: {target_col}")

    X = featured.drop(columns=[target_col])
    y = featured[target_col]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=seed
    )
    params = {
        "n_estimators": n_estimators,
        "max_depth": max_depth,
        "random_seed": seed,
        "test_size": test_size,
        "data_path": str(resolved),
        "target_col": target_col,
        "n_rows": len(featured),
        "n_features": int(X.shape[1]),
    }
    model = build_pipeline(params, featured, target_col=target_col)
    model.fit(X_train, y_train)
    metrics = evaluate(model, X_test, y_test)
    return {
        "params": params,
        "metrics": metrics,
        "model": model,
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        default="configs/simple_regression.yaml",
        help="YAML settings file (mlops Settings schema)",
    )
    parser.add_argument(
        "--data-path",
        default=DEFAULT_DATA_PATH,
        help="Local datalake CSV/Parquet path (S3-style layout under datalake/)",
    )
    parser.add_argument("--target-col", default="sale_price")
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--n-estimators", type=int, default=100)
    parser.add_argument("--max-depth", type=int, default=6)
    parser.add_argument(
        "--registered-model-name",
        default="housing-price-regressor",
        help="MLflow registered model name (empty string to skip registry)",
    )
    parser.add_argument(
        "--stage",
        default="staging",
        choices=["none", "staging", "production", "archived"],
        help="Registry alias/stage after registration",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    settings = load_settings(args.config)
    tracking_uri = settings.tracking_uri or "sqlite:///.mlops/mlflow.db"
    settings.resolved_artifact_root().mkdir(parents=True, exist_ok=True)
    if tracking_uri.startswith("sqlite:///"):
        db_path = Path(tracking_uri.removeprefix("sqlite:///"))
        if not db_path.is_absolute():
            db_path = Path.cwd() / db_path
        db_path.parent.mkdir(parents=True, exist_ok=True)

    _LOGGER.info(
        "training experiment=%s tracking_uri=%s",
        settings.experiment_name,
        tracking_uri,
    )
    result = train(
        data_path=args.data_path,
        target_col=args.target_col,
        test_size=args.test_size,
        seed=settings.seed,
        n_estimators=args.n_estimators,
        max_depth=args.max_depth,
    )

    tracker = MlflowTracker(tracking_uri)
    registry = MlflowRegistry(tracking_uri)
    registered_name = args.registered_model_name.strip() or None

    production = productionize_sklearn_model(
        result["model"],
        experiment=settings.experiment_name,
        run_name=settings.run_name or "baseline",
        params=result["params"],
        metrics=result["metrics"],
        tags={"job": "simple_regression", "task": "regression"},
        input_example=result["X_train"].head(5),
        registered_model_name=registered_name,
        tracking_uri=tracking_uri,
        tracker=tracker,
        registry=registry if registered_name else None,
    )

    if production.registered_model is not None and args.stage != "none":
        staged = registry.transition(
            production.registered_model.name,
            production.registered_model.version,
            args.stage,
        )
        production_payload = {
            "run_id": production.run_id,
            "model_uri": production.model_uri,
            "registered_model": staged.model_dump(),
            "metrics": result["metrics"],
        }
    else:
        production_payload = {
            "run_id": production.run_id,
            "model_uri": production.model_uri,
            "registered_model": (
                production.registered_model.model_dump() if production.registered_model else None
            ),
            "metrics": result["metrics"],
        }

    print(json.dumps(production_payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
