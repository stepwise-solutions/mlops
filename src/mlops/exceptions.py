"""Public error types for the library."""


class MlopsError(Exception):
    """Base error for all library failures."""


class ConfigError(MlopsError):
    """Raised when settings cannot be loaded or are invalid."""


class RegistryError(MlopsError):
    """Raised when a model cannot be registered, found, or transitioned."""


class ArtifactError(MlopsError):
    """Raised when an artifact cannot be stored or retrieved."""


class PipelineError(MlopsError):
    """Raised when a pipeline step fails."""


class TrackingError(MlopsError):
    """Raised when experiment tracking or model logging fails."""
