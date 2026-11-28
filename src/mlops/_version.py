from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("mlops")
except PackageNotFoundError:  # pragma: no cover - checkout without install metadata
    __version__ = "0.0.0"
