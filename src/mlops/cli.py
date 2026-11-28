"""Minimal CLI so a feed install can be verified with ``mlops doctor``."""

from __future__ import annotations

import argparse
import json
import sys

from mlops._version import __version__
from mlops.config import settings_from_env
from mlops.exceptions import ConfigError
from mlops.repro import environment_fingerprint


def _cmd_version(_: argparse.Namespace) -> int:
    print(__version__)
    return 0


def _cmd_doctor(_: argparse.Namespace) -> int:
    fingerprint = environment_fingerprint()
    try:
        settings = settings_from_env()
        config_ok = True
        config_error = None
    except ConfigError as exc:
        settings = None
        config_ok = False
        config_error = str(exc)

    payload = {
        "version": __version__,
        "environment": fingerprint,
        "config_ok": config_ok,
        "config_error": config_error,
        "artifact_root": str(settings.resolved_artifact_root()) if settings else None,
        "experiment_name": settings.experiment_name if settings else None,
    }
    json.dump(payload, sys.stdout, indent=2)
    sys.stdout.write("\n")
    return 0 if config_ok else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="mlops", description="MLOps library utilities")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("version", help="print the installed package version").set_defaults(
        func=_cmd_version
    )
    sub.add_parser("doctor", help="print environment and config diagnostics").set_defaults(
        func=_cmd_doctor
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
