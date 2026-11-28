"""Generic helpers to productionize a fitted model via the tracking/registry protocols.

Jobs train models; this module logs params/metrics, persists the model with an
MLflow flavor, and optionally registers it — without baking MLflow into notebooks.
"""

from __future__ import annotations

import contextlib
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal

import mlflow
import mlflow.sklearn
from mlflow.models import infer_signature

from mlops.exceptions import TrackingError
from mlops.registry.base import ModelRegistry, ModelVersion
from mlops.repro import merge_run_tags
from mlops.tracking.base import ExperimentTracker
from mlops.tracking.mlflow_tracker import MlflowTracker, configure_mlflow


@dataclass(frozen=True)
class ProductionResult:
    """Outcome of logging (and optionally registering) a model."""

    run_id: str
    model_uri: str
    experiment: str
    registered_model: ModelVersion | None = None


def productionize_sklearn_model(
    model: Any,
    *,
    experiment: str,
    params: Mapping[str, Any] | None = None,
    metrics: Mapping[str, float] | None = None,
    tags: Mapping[str, Any] | None = None,
    run_name: str | None = None,
    input_example: Any | None = None,
    registered_model_name: str | None = None,
    artifact_name: str = "model",
    tracking_uri: str | None = None,
    tracker: ExperimentTracker | None = None,
    registry: ModelRegistry | None = None,
    serialization_format: Literal["cloudpickle", "pickle"] = "cloudpickle",
    include_environment_tags: bool = True,
) -> ProductionResult:
    """Log a fitted sklearn-compatible model to MLflow and optionally register it.

    Works with any object that ``mlflow.sklearn`` can save (sklearn ``Pipeline``,
    estimator, etc.). Tracking goes through ``ExperimentTracker`` when provided;
    model binary logging uses the MLflow sklearn flavor (requires an active MLflow
    run, so the default tracker is ``MlflowTracker``).
    """

    if tracking_uri:
        configure_mlflow(tracking_uri)

    if tracker is None:
        active_tracker: ExperimentTracker = MlflowTracker(tracking_uri)
    elif isinstance(tracker, MlflowTracker):
        active_tracker = tracker
    else:
        raise TrackingError(
            "productionize_sklearn_model requires an MlflowTracker so model "
            "artifacts can be logged inside an active MLflow run"
        )

    run_tags = (
        merge_run_tags(tags)
        if include_environment_tags
        else {key: str(value) for key, value in (tags or {}).items()}
    )

    run_id = active_tracker.start_run(experiment, run_name=run_name, tags=run_tags)
    registered: ModelVersion | None = None
    try:
        if params:
            active_tracker.log_params(run_id, dict(params))
        if metrics:
            active_tracker.log_metrics(run_id, dict(metrics))

        signature = None
        if input_example is not None:
            try:
                prediction = model.predict(input_example)
            except Exception as exc:
                raise TrackingError("failed to build model signature from input_example") from exc
            signature = infer_signature(input_example, prediction)

        model_info = mlflow.sklearn.log_model(
            sk_model=model,
            name=artifact_name,
            signature=signature,
            input_example=input_example,
            serialization_format=serialization_format,
        )
        model_uri = model_info.model_uri

        if registered_model_name:
            if registry is None:
                from mlops.registry.mlflow_registry import MlflowRegistry

                registry = MlflowRegistry(tracking_uri)
            registered = registry.register(
                registered_model_name,
                model_uri,
                tags={"run_id": run_id, "experiment": experiment},
            )

        active_tracker.end_run(run_id, status="finished")
    except Exception:
        with contextlib.suppress(TrackingError):
            active_tracker.end_run(run_id, status="failed")
        raise

    return ProductionResult(
        run_id=run_id,
        model_uri=model_uri,
        experiment=experiment,
        registered_model=registered,
    )
