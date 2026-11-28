from mlops.logging import configure_logging, get_logger


def test_get_logger_is_idempotent() -> None:
    configure_logging()
    first = get_logger("mlops.test")
    second = get_logger("mlops.test")
    assert first is second
    assert first.name == "mlops.test"
