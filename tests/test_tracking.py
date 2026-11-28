from mlops.tracking import InMemoryTracker


def test_run_lifecycle() -> None:
    tracker = InMemoryTracker()
    run_id = tracker.start_run("churn", run_name="baseline", tags={"git_sha": "abc"})
    tracker.log_params(run_id, {"max_depth": 4})
    tracker.log_metrics(run_id, {"auc": 0.81}, step=1)
    tracker.end_run(run_id)

    record = tracker.get_run(run_id)
    assert record.experiment == "churn"
    assert record.run_name == "baseline"
    assert record.params["max_depth"] == "4"
    assert record.metrics[0].key == "auc"
    assert record.status == "finished"
    assert record.ended_at is not None
    assert record.tags["git_sha"] == "abc"
