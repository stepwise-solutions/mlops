"""Dataset references with content fingerprints for lineage."""

from __future__ import annotations

import hashlib
from pathlib import Path

from pydantic import BaseModel, Field

BUFFER_SIZE = 1024 * 1024


class DatasetRef(BaseModel):
    """Pointer to a versioned dataset. The hash is the reproducibility key."""

    name: str
    version: str
    uri: str
    sha256: str | None = None
    format: str | None = None
    tags: dict[str, str] = Field(default_factory=dict)


def fingerprint_file(path: str | Path) -> str:
    """Return the SHA-256 digest of a file in streaming chunks."""

    file_path = Path(path)
    digest = hashlib.sha256()
    with file_path.open("rb") as handle:
        while chunk := handle.read(BUFFER_SIZE):
            digest.update(chunk)
    return digest.hexdigest()


def dataset_from_file(
    name: str,
    version: str,
    path: str | Path,
    *,
    format: str | None = None,
    tags: dict[str, str] | None = None,
) -> DatasetRef:
    file_path = Path(path).expanduser().resolve()
    return DatasetRef(
        name=name,
        version=version,
        uri=file_path.as_uri(),
        sha256=fingerprint_file(file_path),
        format=format or file_path.suffix.lstrip(".") or None,
        tags=tags or {},
    )
