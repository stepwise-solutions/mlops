"""Seed a local S3-style datalake with synthetic housing CSV data.

The ``datalake/`` tree mimics ``s3://mlops-lake/...`` for local development.
It is gitignored and is not part of the published package.

Usage (from repo root)::

    uv run python scripts/seed_datalake.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

# Mimics: s3://mlops-lake/raw/housing/sale_prices/year=2026/month=11/part-0000.csv
DEFAULT_RELATIVE_PATH = Path(
    "datalake/mlops-lake/raw/housing/sale_prices/year=2026/month=11/part-0000.csv"
)


def repo_root() -> Path:
    here = Path(__file__).resolve().parent.parent
    if (here / "pyproject.toml").is_file():
        return here
    cwd = Path.cwd().resolve()
    for candidate in [cwd, *cwd.parents]:
        if (candidate / "pyproject.toml").is_file():
            return candidate
    return cwd


def make_housing_frame(*, seed: int = 42, n_rows: int = 800) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    sqft = rng.normal(1800, 450, size=n_rows).clip(600, 4500)
    bedrooms = rng.integers(1, 6, size=n_rows)
    bathrooms = rng.choice([1.0, 1.5, 2.0, 2.5, 3.0], size=n_rows)
    year_built = rng.integers(1950, 2024, size=n_rows)
    neighborhood = rng.choice(
        ["north", "south", "east", "west"], size=n_rows, p=[0.3, 0.25, 0.25, 0.2]
    )
    neighborhood_lift = {"north": 1.08, "south": 0.95, "east": 1.02, "west": 0.98}
    lift = np.array([neighborhood_lift[name] for name in neighborhood])
    noise = rng.normal(0, 18000, size=n_rows)
    sale_price = (
        80_000
        + 160 * sqft
        + 12_000 * bedrooms
        + 18_000 * bathrooms
        + 400 * (year_built - 1950)
    ) * lift + noise
    return pd.DataFrame(
        {
            "sqft": sqft.round(0).astype(int),
            "bedrooms": bedrooms.astype(int),
            "bathrooms": bathrooms,
            "year_built": year_built.astype(int),
            "neighborhood": neighborhood,
            "sale_price": sale_price.round(0).astype(int),
        }
    )


def seed(output: Path, *, seed: int, n_rows: int) -> Path:
    output.parent.mkdir(parents=True, exist_ok=True)
    frame = make_housing_frame(seed=seed, n_rows=n_rows)
    frame.to_csv(output, index=False)
    return output


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help=f"CSV path (default: <repo>/{DEFAULT_RELATIVE_PATH.as_posix()})",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-rows", type=int, default=800)
    args = parser.parse_args(argv)

    root = repo_root()
    output = args.output or (root / DEFAULT_RELATIVE_PATH)
    if not output.is_absolute():
        output = root / output

    written = seed(output, seed=args.seed, n_rows=args.n_rows)
    relative = written.relative_to(root / "datalake" / "mlops-lake").as_posix()
    print(f"wrote {len(pd.read_csv(written))} rows → {written}")
    print(f"s3-style URI  → s3://mlops-lake/{relative}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
