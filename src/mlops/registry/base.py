"""Model registry protocol plus an in-memory implementation."""

from __future__ import annotations

from typing import Literal, Protocol, runtime_checkable

from pydantic import BaseModel, Field

from mlops.exceptions import RegistryError

Stage = Literal["none", "staging", "production", "archived"]


class ModelVersion(BaseModel):
    name: str
    version: int
    uri: str
    stage: Stage = "none"
    tags: dict[str, str] = Field(default_factory=dict)


@runtime_checkable
class ModelRegistry(Protocol):
    def register(self, name: str, uri: str, tags: dict[str, str] | None = None) -> ModelVersion: ...

    def get(self, name: str, version: int | None = None) -> ModelVersion: ...

    def transition(self, name: str, version: int, stage: Stage) -> ModelVersion: ...

    def latest(self, name: str, stage: Stage | None = None) -> ModelVersion: ...


class InMemoryRegistry:
    """Versioned registry used until a remote model store is wired in."""

    def __init__(self) -> None:
        self._models: dict[str, list[ModelVersion]] = {}

    def register(self, name: str, uri: str, tags: dict[str, str] | None = None) -> ModelVersion:
        versions = self._models.setdefault(name, [])
        model = ModelVersion(
            name=name,
            version=len(versions) + 1,
            uri=uri,
            tags=tags or {},
        )
        versions.append(model)
        return model.model_copy(deep=True)

    def get(self, name: str, version: int | None = None) -> ModelVersion:
        versions = self._require_name(name)
        if version is None:
            return versions[-1].model_copy(deep=True)
        for model in versions:
            if model.version == version:
                return model.model_copy(deep=True)
        raise RegistryError(f"model {name!r} has no version {version}")

    def transition(self, name: str, version: int, stage: Stage) -> ModelVersion:
        versions = self._require_name(name)
        for model in versions:
            if model.version == version:
                model.stage = stage
                return model.model_copy(deep=True)
        raise RegistryError(f"model {name!r} has no version {version}")

    def latest(self, name: str, stage: Stage | None = None) -> ModelVersion:
        versions = self._require_name(name)
        if stage is None:
            return versions[-1].model_copy(deep=True)
        for model in reversed(versions):
            if model.stage == stage:
                return model.model_copy(deep=True)
        raise RegistryError(f"model {name!r} has no version in stage {stage!r}")

    def _require_name(self, name: str) -> list[ModelVersion]:
        versions = self._models.get(name)
        if not versions:
            raise RegistryError(f"unknown model: {name}")
        return versions
