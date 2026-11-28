import json

from mlops._version import __version__
from mlops.cli import main


def test_version_command(capsys: object) -> None:
    assert main(["version"]) == 0
    captured = capsys.readouterr()  # type: ignore[attr-defined]
    assert captured.out.strip() == __version__


def test_doctor_command(capsys: object) -> None:
    assert main(["doctor"]) == 0
    captured = capsys.readouterr()  # type: ignore[attr-defined]
    payload = json.loads(captured.out)
    assert payload["config_ok"] is True
    assert payload["version"] == __version__
    assert payload["environment"]["mlops"] == __version__
