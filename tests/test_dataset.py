from pathlib import Path

from mlops.data import dataset_from_file, fingerprint_file


def test_fingerprint_is_stable(tmp_path: Path) -> None:
    path = tmp_path / "train.csv"
    path.write_text("id,y\n1,0\n", encoding="utf-8")
    assert fingerprint_file(path) == fingerprint_file(path)


def test_dataset_from_file_sets_hash_and_uri(tmp_path: Path) -> None:
    path = tmp_path / "train.csv"
    path.write_text("id,y\n1,0\n", encoding="utf-8")
    dataset = dataset_from_file("churn", "v1", path, tags={"split": "train"})
    assert dataset.name == "churn"
    assert dataset.version == "v1"
    assert dataset.format == "csv"
    assert dataset.sha256 == fingerprint_file(path)
    assert dataset.uri.startswith("file:")
    assert dataset.tags["split"] == "train"
