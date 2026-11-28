from pathlib import Path

import pytest

from mlops.config import Settings, load_settings
from mlops.exceptions import ConfigError


def test_settings_defaults() -> None:
    settings = Settings()
    assert settings.schema_version == "1"
    assert settings.experiment_name == "default"
    assert settings.seed == 42


def test_load_settings_from_yaml(tmp_path: Path) -> None:
    path = tmp_path / "job.yaml"
    path.write_text("experiment_name: churn\nseed: 7\n", encoding="utf-8")
    settings = load_settings(path)
    assert settings.experiment_name == "churn"
    assert settings.seed == 7


def test_load_settings_overrides_file(tmp_path: Path) -> None:
    path = tmp_path / "job.yaml"
    path.write_text("experiment_name: churn\n", encoding="utf-8")
    settings = load_settings(path, experiment_name="fraud")
    assert settings.experiment_name == "fraud"


def test_missing_config_file(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="not found"):
        load_settings(tmp_path / "missing.yaml")


def test_invalid_yaml(tmp_path: Path) -> None:
    path = tmp_path / "job.yaml"
    path.write_text("experiment_name: [unterminated\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="invalid YAML"):
        load_settings(path)


def test_empty_experiment_name_rejected() -> None:
    with pytest.raises(ConfigError):
        load_settings(experiment_name="   ")
