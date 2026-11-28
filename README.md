# mlops

Reproducible Python library for shared MLOps primitives, published to a private package feed.

Downstream jobs install a **versioned wheel**. Local development and CI install from a **lockfile**. Those two layers stay separate on purpose: consumers get compatible ranges, this repo gets bit-for-bit the same toolchain every time.

## What you get

| Piece | Role |
| --- | --- |
| `Settings` | Versioned config from env or YAML (`schema_version: "1"`) |
| `Pipeline` / `FunctionStep` | Sequential job steps with a serializable `RunContext` |
| `InMemoryTracker` | Experiment runs, params, and metrics (swap in MLflow later) |
| `InMemoryRegistry` | Model versions and stage transitions |
| `LocalArtifactStore` | Content addressed by key under a local root |
| `DatasetRef` | Dataset pointer with a SHA-256 fingerprint |
| `seed_everything` / `environment_fingerprint` | Run-level reproducibility metadata |
| `mlops doctor` | Confirms a feed install actually works |
| `MlflowTracker` / `MlflowRegistry` | MLflow adapters for the tracking/registry protocols |
| `productionize_sklearn_model` | Log params/metrics + sklearn model (+ optional register) |

Protocols (`ExperimentTracker`, `ModelRegistry`, `ArtifactStore`) are the extension points. In-memory backends are for tests; MLflow backends productionize jobs.

## Layout

```text
src/mlops/          library code (src layout, PEP 561 typed) — published
tests/              pytest suite
notebooks/          local DS exploration — NOT in the wheel
jobs/               production scripts — NOT in the wheel
datalake/           local S3 mimic (gitignored data) — NOT in the wheel
configs/            job YAML settings (experiment, seed, tracking URI)
.python-version     canonical interpreter for this repo
uv.lock             pinned toolchain for local + CI
.github/workflows/  test matrix and tag-triggered publish
```

## Prerequisites

- [uv](https://docs.astral.sh/uv/) 0.11+
- Python 3.12+ (this repo pins **3.12** in `.python-version`)

## Local setup

```bash
uv python install
uv sync --frozen
uv run mlops doctor
uv run pytest
```

### Notebooks (data science exploration)

`notebooks/` is for local model exploration. It is **not** included in the published package. Jupyter lives in an optional dependency group so CI and the wheel stay lean:

```bash
uv sync --group notebooks
uv run --group notebooks jupyter lab
```

Use the repo `.venv` as the kernel so `import mlops` resolves to the editable install. See [`notebooks/README.md`](notebooks/README.md).

### Jobs (promote a notebook)

After a notebook experiment is stable, copy the functions into `jobs/` and call `productionize_sklearn_model`:

```bash
uv run python jobs/simple_regression.py --config configs/simple_regression.yaml
```

See [`jobs/README.md`](jobs/README.md).

Common tasks:

```bash
uv run ruff check src tests
uv run ruff format src tests
uv run mypy
uv run pytest --cov
uv build
uv run pre-commit install
```

`uv sync --frozen` fails if `pyproject.toml` drifted from `uv.lock`. After changing dependencies run `uv lock` and commit both files.

## Reproducibility model

1. **Interpreter** — `.python-version` is committed. CI and `uv python install` use it.
2. **Toolchain** — `uv.lock` pins every transitive dependency used to test, lint, and build.
3. **Library metadata** — `pyproject.toml` keeps version ranges so consumers are not locked to this repo's CI pins.
4. **Runtime** — jobs should call `seed_everything(settings.seed)` and attach `environment_fingerprint()` as run tags.
5. **Data** — `dataset_from_file(...)` records a SHA-256 so a rerun can assert the same bytes.
6. **Release** — Git tags (`v0.1.0`) publish an immutable wheel to the shared feed. Jobs depend on that version, not a branch.

## Shared package feed

The workflows talk to any PEP 503 index (Azure Artifacts, Google Artifact Registry, AWS CodeArtifact, GitHub Packages). Configure these GitHub secrets:

| Secret | Purpose |
| --- | --- |
| `MLOPS_FEED_URL` | Upload endpoint (`.../pypi/upload/`) |
| `MLOPS_FEED_USERNAME` | Feed username (often `build` or `pypi`) |
| `MLOPS_FEED_PASSWORD` | PAT, API key, or publish token |

Publish by tagging:

```bash
git tag v0.1.0
git push origin v0.1.0
```

The `publish` workflow runs tests, builds the wheel, then `uv publish` against `MLOPS_FEED_URL`.

To publish locally (after copying `.env.example` to `.env`):

```bash
uv build
uv publish --publish-url "$env:UV_PUBLISH_URL"
```

### Consuming the library from another project

```bash
uv add mlops --index-url https://pkgs.dev.azure.com/ORG/PROJECT/_packaging/FEED/pypi/simple/
```

Or with pip:

```bash
pip install mlops --index-url https://pkgs.dev.azure.com/ORG/PROJECT/_packaging/FEED/pypi/simple/
```

Pin a released version in the consumer (`mlops==0.1.0`), then verify:

```bash
mlops version
mlops doctor
```

When you are ready to resolve *internal* packages through uv as well, uncomment `[[tool.uv.index]]` in `pyproject.toml` and point it at the feed.

## Minimal job

```python
from mlops import (
    FunctionStep,
    InMemoryRegistry,
    InMemoryTracker,
    LocalArtifactStore,
    Pipeline,
    RunContext,
    dataset_from_file,
    load_settings,
    seed_everything,
    environment_fingerprint,
)

settings = load_settings("configs/simple_regression.yaml")
seed_everything(settings.seed)

tracker = InMemoryTracker()
registry = InMemoryRegistry()
store = LocalArtifactStore(settings.resolved_artifact_root())
dataset = dataset_from_file("churn", "v1", "data/train.csv")

run_id = tracker.start_run(
    settings.experiment_name,
    tags=environment_fingerprint() | {"dataset_sha256": dataset.sha256 or ""},
)

def train(context: RunContext) -> RunContext:
    context.metrics["auc"] = 0.81
    return context

result = Pipeline(settings.experiment_name).add(FunctionStep("train", train)).run()
tracker.log_metrics(run_id, result.metrics)
tracker.end_run(run_id)
```

## Versioning

The package version lives in `pyproject.toml`. Bump it before tagging:

```bash
uv version 0.1.1
git commit -am "release 0.1.1"
git tag v0.1.1
```
