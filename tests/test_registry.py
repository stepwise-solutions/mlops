import pytest

from mlops.exceptions import RegistryError
from mlops.registry import InMemoryRegistry


def test_register_increments_versions() -> None:
    registry = InMemoryRegistry()
    first = registry.register("churn", "file:///models/churn-1.pkl")
    second = registry.register("churn", "file:///models/churn-2.pkl")
    assert first.version == 1
    assert second.version == 2
    assert registry.get("churn").version == 2


def test_stage_transition_and_latest() -> None:
    registry = InMemoryRegistry()
    registry.register("churn", "file:///models/churn-1.pkl")
    registry.register("churn", "file:///models/churn-2.pkl")
    registry.transition("churn", 1, "production")
    latest_prod = registry.latest("churn", stage="production")
    assert latest_prod.version == 1
    assert registry.latest("churn").version == 2


def test_unknown_model() -> None:
    with pytest.raises(RegistryError, match="unknown model"):
        InMemoryRegistry().get("missing")
