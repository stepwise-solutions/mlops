import pytest

from mlops.exceptions import PipelineError
from mlops.pipeline import FunctionStep, Pipeline, RunContext


def _set_metric(context: RunContext) -> RunContext:
    context.metrics["accuracy"] = 0.9
    return context


def test_pipeline_runs_steps_in_order() -> None:
    def tag(context: RunContext) -> RunContext:
        context.tags["stage"] = "trained"
        return context

    result = (
        Pipeline("train")
        .add(FunctionStep("metrics", _set_metric))
        .add(FunctionStep("tag", tag))
        .run()
    )
    assert result.experiment == "train"
    assert result.metrics["accuracy"] == 0.9
    assert result.tags["stage"] == "trained"
    assert result.run_id


def test_pipeline_wraps_step_failures() -> None:
    def boom(context: RunContext) -> RunContext:
        raise RuntimeError("bad split")

    pipeline = Pipeline("train").add(FunctionStep("split", boom))
    with pytest.raises(PipelineError, match="split"):
        pipeline.run()


def test_empty_pipeline_name_rejected() -> None:
    with pytest.raises(PipelineError):
        Pipeline(" ")
