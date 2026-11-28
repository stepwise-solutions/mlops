import random

from mlops.repro import environment_fingerprint, merge_run_tags, seed_everything


def test_seed_everything_is_deterministic() -> None:
    seed_everything(123)
    first = random.random()
    seed_everything(123)
    second = random.random()
    assert first == second


def test_environment_fingerprint_has_required_keys() -> None:
    fingerprint = environment_fingerprint()
    assert fingerprint["python"]
    assert fingerprint["mlops"]
    assert fingerprint["platform"]


def test_merge_run_tags_includes_fingerprint() -> None:
    tags = merge_run_tags({"git_sha": "abc"})
    assert tags["git_sha"] == "abc"
    assert tags["mlops"]
    assert tags["python"]
