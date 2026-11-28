"""Artifact storage protocol plus a local filesystem implementation."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Protocol, runtime_checkable

from mlops.exceptions import ArtifactError


@runtime_checkable
class ArtifactStore(Protocol):
    def put(self, key: str, src: str | Path) -> str: ...

    def get(self, key: str, dest: str | Path) -> Path: ...

    def exists(self, key: str) -> bool: ...

    def uri(self, key: str) -> str: ...


class LocalArtifactStore:
    """Store artifacts under a local root, addressed by slash-separated keys."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root).expanduser().resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    def put(self, key: str, src: str | Path) -> str:
        source = Path(src)
        if not source.is_file():
            raise ArtifactError(f"artifact source is not a file: {source}")
        destination = self._path_for(key)
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
        return self.uri(key)

    def get(self, key: str, dest: str | Path) -> Path:
        source = self._path_for(key)
        if not source.is_file():
            raise ArtifactError(f"artifact not found: {key}")
        destination = Path(dest)
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
        return destination

    def exists(self, key: str) -> bool:
        return self._path_for(key).is_file()

    def uri(self, key: str) -> str:
        return self._path_for(key).as_uri()

    def _path_for(self, key: str) -> Path:
        relative = Path(key)
        if relative.is_absolute() or ".." in relative.parts:
            raise ArtifactError(f"invalid artifact key: {key}")
        return self.root / relative
