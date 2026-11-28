"""Process-wide structured logging setup."""

from __future__ import annotations

import logging
from typing import Final

_FORMAT: Final[str] = "%(asctime)s %(levelname)s [%(name)s] %(message)s"
_CONFIGURED: bool = False


def configure_logging(level: int = logging.INFO) -> None:
    """Idempotent logging configuration for library consumers and the CLI."""

    global _CONFIGURED
    if _CONFIGURED:
        return
    logging.basicConfig(level=level, format=_FORMAT)
    _CONFIGURED = True


def get_logger(name: str) -> logging.Logger:
    configure_logging()
    return logging.getLogger(name)
