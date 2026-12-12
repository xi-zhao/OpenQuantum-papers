from __future__ import annotations

from fastapi.testclient import TestClient
from typer.testing import CliRunner

import liangguang
from liangguang.api.server import create_app
from liangguang.cli import app as cli_app


def test_v401_version_and_cli_validate_help(tmp_path):
    assert liangguang.__version__ == "4.0.1"
    client = TestClient(create_app(trajectory_dir=tmp_path / "trajs"))
    health = client.get("/api/health")
    assert health.status_code == 200
    assert health.json()["version"] == "4.0.1"

    runner = CliRunner()
    res = runner.invoke(cli_app, ["validate", "--help"])
    assert res.exit_code == 0
    assert "67 checks" not in res.stdout
    assert "74 checks" in res.stdout
