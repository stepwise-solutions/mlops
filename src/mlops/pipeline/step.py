"""Sequential pipeline primitives with a serializable run context."""

from __future__ import annotations

import uuid
from collections.abc import Callable, Sequence
from typing import Any, Protocol, Self, runtime_checkable

from pydantic import BaseModel, Field

from mlops.exceptions import PipelineError
from mlops.logging import get_logger

_LOGGER = get_logger(__name__)


class RunContext(BaseModel):
    """Mutable bag of state that flows through pipeline steps."""

    run_id: str = Field(default_factory=lambda: uuid.uuid4().hex)
    experiment: str = "default"
    params: dict[str, Any] = Field(default_factory=dict)
    metrics: dict[str, float] = Field(default_factory=dict)
    tags: dict[str, str] = Field(default_factory=dict)
    artifacts: dict[str, str] = Field(default_factory=dict)


@runtime_checkable
class Step(Protocol):
    name: str

    def run(self, context: RunContext) -> RunContext: ...


class FunctionStep:
    """Wrap a callable as a named pipeline step."""

    def __init__(self, name: str, fn: Callable[[RunContext], RunContext]) -> None:
        if not name.strip():
            raise PipelineError("step name must not be empty")
        self.name = name
        self._fn = fn

    def run(self, context: RunContext) -> RunContext:
        try:
            return self._fn(context)
        except PipelineError:
            raise
        except Exception as exc:
            raise PipelineError(f"step {self.name!r} failed") from exc


class Pipeline:
    def __init__(self, name: str, steps: Sequence[Step] | None = None) -> None:
        if not name.strip():
            raise PipelineError("pipeline name must not be empty")
        self.name = name
        self._steps: list[Step] = list(steps or [])

    def add(self, step: Step) -> Self:
        self._steps.append(step)
        return self

    def run(self, context: RunContext | None = None) -> RunContext:
        current = context or RunContext(experiment=self.name)
        for step in self._steps:
            _LOGGER.info("running step %s", step.name)
            current = step.run(current)
        return current

    @property
    def steps(self) -> tuple[Step, ...]:
        return tuple(self._steps)
