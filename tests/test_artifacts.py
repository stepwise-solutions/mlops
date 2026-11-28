from pathlib import Path

import pytest

from mlops.artifacts import LocalArtifactStore
from mlops.exceptions import ArtifactError


def test_put_and_get_roundtrip(artifact_root: Path, tmp_path: Path) -> None:
    store = LocalArtifactStore(artifact_root)
    source = tmp_path / "model.bin"
    source.write_bytes(b"weights")
    uri = store.put("runs/1/model.bin", source)
    assert store.exists("runs/1/model.bin")
    assert uri.startswith("file:")

    dest = tmp_path / "downloaded.bin"
    store.get("runs/1/model.bin", dest)
    assert dest.read_bytes() == b"weights"


def test_rejects_path_escape(artifact_root: Path, tmp_path: Path) -> None:
    store = LocalArtifactStore(artifact_root)
    source = tmp_path / "model.bin"
    source.write_bytes(b"weights")
    with pytest.raises(ArtifactError, match="invalid artifact key"):
        store.put("../secret.bin", source)


def test_missing_artifact(artifact_root: Path, tmp_path: Path) -> None:
    store = LocalArtifactStore(artifact_root)
    with pytest.raises(ArtifactError, match="not found"):
        store.get("missing.bin", tmp_path / "out.bin")
