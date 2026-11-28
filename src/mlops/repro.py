"""Helpers that make a run reconstructable on another machine."""

from __future__ import annotations

import os
import platform
import random
import sys
from collections.abc import Mapping
from typing import Any

from mlops._version import __version__


def seed_everything(seed: int) -> None:
    """Seed the Python RNG and NumPy when it is installed."""

    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import numpy as np
    except ImportError:
        return
    np.random.seed(seed)


def environment_fingerprint() -> dict[str, str]:
    """Capture interpreter, OS, and library version for run metadata."""

    return {
        "python": sys.version.split()[0],
        "implementation": platform.python_implementation(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "mlops": __version__,
    }


def merge_run_tags(tags: Mapping[str, Any] | None = None) -> dict[str, str]:
    """Combine caller tags with the environment fingerprint."""

    merged = {key: str(value) for key, value in environment_fingerprint().items()}
    if tags:
        merged.update({key: str(value) for key, value in tags.items()})
    return merged
