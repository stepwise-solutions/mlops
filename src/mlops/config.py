"""Versioned runtime settings loaded from env, YAML, or explicit values."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import Field, ValidationError, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from mlops.exceptions import ConfigError

SCHEMA_VERSION: Literal["1"] = "1"


class Settings(BaseSettings):
    """Process-wide configuration.

    Environment variables use the ``MLOPS_`` prefix, for example
    ``MLOPS_EXPERIMENT_NAME`` and ``MLOPS_ARTIFACT_ROOT``.
    """

    model_config = SettingsConfigDict(
        env_prefix="MLOPS_",
        env_file=".env",
        extra="forbid",
        frozen=True,
    )

    schema_version: Literal["1"] = SCHEMA_VERSION
    experiment_name: str = "default"
    tracking_uri: str | None = None
    registry_uri: str | None = None
    artifact_root: Path = Field(default=Path(".mlops/artifacts"))
    seed: int = 42
    run_name: str | None = None

    @field_validator("experiment_name")
    @classmethod
    def _experiment_name_not_empty(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("experiment_name must not be empty")
        return value

    def resolved_artifact_root(self) -> Path:
        return self.artifact_root.expanduser().resolve()


def load_settings(path: str | Path | None = None, **overrides: Any) -> Settings:
    """Load settings from an optional YAML file, then apply keyword overrides.

    Precedence is keyword overrides, then YAML, then ``MLOPS_`` environment
    variables, then defaults.
    """

    file_values: dict[str, Any] = {}
    if path is not None:
        config_path = Path(path)
        if not config_path.is_file():
            raise ConfigError(f"config file not found: {config_path}")
        try:
            loaded = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
        except yaml.YAMLError as exc:
            raise ConfigError(f"invalid YAML in {config_path}") from exc
        if not isinstance(loaded, dict):
            raise ConfigError(f"config root must be a mapping: {config_path}")
        file_values = loaded

    try:
        return Settings(**{**file_values, **overrides})
    except ValidationError as exc:
        raise ConfigError("invalid settings") from exc


def settings_from_env() -> Settings:
    """Construct settings from environment variables and ``.env`` only."""

    try:
        return Settings()
    except ValidationError as exc:
        raise ConfigError("invalid settings from environment") from exc
