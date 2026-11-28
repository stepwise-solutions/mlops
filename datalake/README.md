# Local datalake (S3 mimic)

This folder is a **local stand-in** for an S3 data lake. It is **not** part of the published `mlops` package and is gitignored (except this README).

## Layout

Mirrors a typical raw zone prefix:

```text
s3://mlops-lake/raw/housing/sale_prices/year=2026/month=11/part-0000.csv
```

On disk:

```text
datalake/
  mlops-lake/                         # bucket
    raw/                              # zone
      housing/                        # domain
        sale_prices/                  # dataset
          year=2026/month=11/         # partition
            part-0000.csv
```

## Seed / refresh data

From the repo root:

```powershell
uv run python scripts/seed_datalake.py
```

Default object path used by the notebook and job:

`datalake/mlops-lake/raw/housing/sale_prices/year=2026/month=11/part-0000.csv`
