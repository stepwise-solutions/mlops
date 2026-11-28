"""MLflow-backed experiment tracker implementing ``ExperimentTracker``."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any, Literal

import mlflow
from mlflow.tracking import MlflowClient

from mlops.exceptions import TrackingError
from mlops.tracking.base import Metric, RunRecord


def configure_mlflow(tracking_uri: str | None = None) -> None:
    """Point the process at a tracking store (sqlite / server / Databricks)."""

    if tracking_uri:
        mlflow.set_tracking_uri(tracking_uri)


class MlflowTracker:
    """``ExperimentTracker`` adapter over the MLflow fluent / client APIs."""

    def __init__(self, tracking_uri: str | None = None) -> None:
        configure_mlflow(tracking_uri)
        self._client = MlflowClient()
        self._active: dict[str, Any] = {}

    def start_run(
        self,
        experiment: str,
        run_name: str | None = None,
        tags: dict[str, str] | None = None,
    ) -> str:
        mlflow.set_experiment(experiment)
        run = mlflow.start_run(run_name=run_name, tags=tags or {})
        run_id = str(run.info.run_id)
        self._active[run_id] = run
        return run_id

    def log_params(self, run_id: str, params: dict[str, Any]) -> None:
        self._require_active(run_id)
        sanitized = {key: _stringify(value) for key, value in params.items()}
        mlflow.log_params(sanitized)

    def log_metrics(
        self,
        run_id: str,
        metrics: dict[str, float],
        step: int | None = None,
    ) -> None:
        self._require_active(run_id)
        mlflow.log_metrics({key: float(value) for key, value in metrics.items()}, step=step)

    def end_run(self, run_id: str, status: Literal["finished", "failed"] = "finished") -> None:
        self._require_active(run_id)
        mlflow_status = "FINISHED" if status == "finished" else "FAILED"
        mlflow.end_run(status=mlflow_status)
        self._active.pop(run_id, None)

    def get_run(self, run_id: str) -> RunRecord:
        try:
            run = self._client.get_run(run_id)
        except Exception as exc:
            raise TrackingError(f"unknown run_id: {run_id}") from exc

        status_map: dict[str, Literal["running", "finished", "failed"]] = {
            "RUNNING": "running",
            "FINISHED": "finished",
            "FAILED": "failed",
            "KILLED": "failed",
        }
        started = datetime.fromtimestamp(run.info.start_time / 1000, tz=UTC)
        ended = (
            datetime.fromtimestamp(run.info.end_time / 1000, tz=UTC) if run.info.end_time else None
        )
        metrics = [
            Metric(key=key, value=float(value), timestamp=started)
            for key, value in run.data.metrics.items()
        ]
        return RunRecord(
            run_id=run_id,
            experiment=run.info.experiment_id,
            run_name=run.info.run_name or None,
            status=status_map.get(run.info.status, "running"),
            params=dict(run.data.params),
            metrics=metrics,
            tags=dict(run.data.tags),
            started_at=started,
            ended_at=ended,
        )

    def _require_active(self, run_id: str) -> None:
        active = mlflow.active_run()
        if active is None or active.info.run_id != run_id:
            raise TrackingError(
                f"run {run_id!r} is not the active MLflow run; "
                "start it with start_run() before logging"
            )


def _stringify(value: Any) -> str:
    if isinstance(value, (str, int, float, bool)) or value is None:
        return str(value)
    return str(value)
