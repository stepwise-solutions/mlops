"""Experiment tracking protocol plus an in-memory implementation."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from typing import Any, Literal, Protocol, runtime_checkable

from pydantic import BaseModel, Field


class Metric(BaseModel):
    key: str
    value: float
    step: int | None = None
    timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))


class RunRecord(BaseModel):
    run_id: str
    experiment: str
    run_name: str | None = None
    status: Literal["running", "finished", "failed"] = "running"
    params: dict[str, str] = Field(default_factory=dict)
    metrics: list[Metric] = Field(default_factory=list)
    tags: dict[str, str] = Field(default_factory=dict)
    started_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    ended_at: datetime | None = None


@runtime_checkable
class ExperimentTracker(Protocol):
    def start_run(
        self,
        experiment: str,
        run_name: str | None = None,
        tags: dict[str, str] | None = None,
    ) -> str: ...

    def log_params(self, run_id: str, params: dict[str, Any]) -> None: ...

    def log_metrics(
        self,
        run_id: str,
        metrics: dict[str, float],
        step: int | None = None,
    ) -> None: ...

    def end_run(self, run_id: str, status: Literal["finished", "failed"] = "finished") -> None: ...

    def get_run(self, run_id: str) -> RunRecord: ...


class InMemoryTracker:
    """Local tracker for tests and jobs that do not yet have a remote backend."""

    def __init__(self) -> None:
        self._runs: dict[str, RunRecord] = {}

    def start_run(
        self,
        experiment: str,
        run_name: str | None = None,
        tags: dict[str, str] | None = None,
    ) -> str:
        run_id = uuid.uuid4().hex
        self._runs[run_id] = RunRecord(
            run_id=run_id,
            experiment=experiment,
            run_name=run_name,
            tags=tags or {},
        )
        return run_id

    def log_params(self, run_id: str, params: dict[str, Any]) -> None:
        run = self._require(run_id)
        run.params.update({key: str(value) for key, value in params.items()})

    def log_metrics(
        self,
        run_id: str,
        metrics: dict[str, float],
        step: int | None = None,
    ) -> None:
        run = self._require(run_id)
        run.metrics.extend(
            Metric(key=key, value=value, step=step) for key, value in metrics.items()
        )

    def end_run(self, run_id: str, status: Literal["finished", "failed"] = "finished") -> None:
        run = self._require(run_id)
        run.status = status
        run.ended_at = datetime.now(UTC)

    def get_run(self, run_id: str) -> RunRecord:
        return self._require(run_id).model_copy(deep=True)

    def _require(self, run_id: str) -> RunRecord:
        try:
            return self._runs[run_id]
        except KeyError as exc:
            raise KeyError(f"unknown run_id: {run_id}") from exc
