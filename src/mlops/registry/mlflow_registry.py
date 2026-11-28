"""MLflow model registry adapter implementing ``ModelRegistry``."""

from __future__ import annotations

import contextlib
from typing import Any

from mlflow.tracking import MlflowClient

from mlops.exceptions import RegistryError
from mlops.registry.base import ModelVersion, Stage
from mlops.tracking.mlflow_tracker import configure_mlflow

_STAGE_TO_ALIAS: dict[Stage, str] = {
    "staging": "staging",
    "production": "production",
    "archived": "archived",
    "none": "none",
}


class MlflowRegistry:
    """``ModelRegistry`` backed by the MLflow Model Registry (aliases as stages)."""

    def __init__(self, tracking_uri: str | None = None) -> None:
        configure_mlflow(tracking_uri)
        self._client = MlflowClient()

    def register(self, name: str, uri: str, tags: dict[str, str] | None = None) -> ModelVersion:
        try:
            self._client.get_registered_model(name)
        except Exception:
            self._client.create_registered_model(name)

        mv = self._client.create_model_version(
            name=name,
            source=uri,
            run_id=_run_id_from_uri(uri),
        )
        if tags:
            for key, value in tags.items():
                self._client.set_model_version_tag(name, mv.version, key, value)
        return ModelVersion(
            name=name,
            version=int(mv.version),
            uri=uri,
            stage="none",
            tags=tags or {},
        )

    def get(self, name: str, version: int | None = None) -> ModelVersion:
        if version is None:
            return self.latest(name)
        try:
            mv = self._client.get_model_version(name, str(version))
        except Exception as exc:
            raise RegistryError(f"model {name!r} has no version {version}") from exc
        return _to_model_version(mv)

    def transition(self, name: str, version: int, stage: Stage) -> ModelVersion:
        try:
            if stage == "none":
                for existing in ("staging", "production", "archived"):
                    with contextlib.suppress(Exception):
                        self._client.delete_registered_model_alias(name, existing)
            else:
                self._client.set_registered_model_alias(name, _STAGE_TO_ALIAS[stage], str(version))
        except Exception as exc:
            raise RegistryError(f"failed to transition {name!r} v{version} to {stage!r}") from exc
        return self.get(name, version)

    def latest(self, name: str, stage: Stage | None = None) -> ModelVersion:
        try:
            if stage is None or stage == "none":
                versions = self._client.search_model_versions(f"name='{name}'")
                if not versions:
                    raise RegistryError(f"unknown model: {name}")
                newest = max(versions, key=lambda item: int(item.version))
                return _to_model_version(newest)
            mv = self._client.get_model_version_by_alias(name, _STAGE_TO_ALIAS[stage])
            return _to_model_version(mv)
        except RegistryError:
            raise
        except Exception as exc:
            raise RegistryError(
                f"model {name!r} has no version in stage {stage!r}"
                if stage
                else f"unknown model: {name}"
            ) from exc


def _to_model_version(mv: Any) -> ModelVersion:
    tags = dict(getattr(mv, "tags", {}) or {})
    stage: Stage = "none"
    for alias in list(getattr(mv, "aliases", []) or []):
        if alias in {"staging", "production", "archived"}:
            stage = alias
            break
    return ModelVersion(
        name=mv.name,
        version=int(mv.version),
        uri=mv.source,
        stage=stage,
        tags=tags,
    )


def _run_id_from_uri(uri: str) -> str | None:
    if uri.startswith("runs:/"):
        parts = uri.split("/")
        if len(parts) >= 2 and parts[1]:
            return parts[1]
    return None
