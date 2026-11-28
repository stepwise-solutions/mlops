from pathlib import Path

import pandas as pd
from sklearn.linear_model import LinearRegression

from mlops.productionize import productionize_sklearn_model
from mlops.registry import MlflowRegistry
from mlops.tracking import MlflowTracker


def test_productionize_sklearn_model_logs_and_registers(tmp_path: Path) -> None:
    db = tmp_path / "mlflow.db"
    tracking_uri = f"sqlite:///{db.as_posix()}"
    tracker = MlflowTracker(tracking_uri)
    registry = MlflowRegistry(tracking_uri)

    X = pd.DataFrame({"x": [1.0, 2.0, 3.0, 4.0]})
    y = pd.Series([2.0, 4.0, 6.0, 8.0])
    model = LinearRegression().fit(X, y)

    result = productionize_sklearn_model(
        model,
        experiment="unit-prod",
        run_name="linreg",
        params={"fit_intercept": True},
        metrics={"r2": 1.0},
        tags={"suite": "unit"},
        input_example=X.head(2),
        registered_model_name="unit-linreg",
        tracking_uri=tracking_uri,
        tracker=tracker,
        registry=registry,
    )

    assert result.run_id
    assert result.model_uri
    assert result.registered_model is not None
    assert result.registered_model.name == "unit-linreg"
    assert result.registered_model.version >= 1

    record = tracker.get_run(result.run_id)
    assert record.status == "finished"
    assert record.params["fit_intercept"] == "True"
