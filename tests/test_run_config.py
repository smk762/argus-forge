"""A run reports the sha256 of the config it launched, and trains from copies of those files (#95)."""

from __future__ import annotations

import hashlib
import time
from pathlib import Path

from conftest import ExportFactory, forge_stub
from fastapi.testclient import TestClient

from argus_forge.core import forge_config
from argus_forge.manifest import FORGE_DIR_NAME
from argus_forge.models import ForgeRequest, RunRequest
from argus_forge.runner import snapshot_run_config
from argus_forge.server import create_app


def _wait_terminal(client: TestClient, run_id: str, timeout: float = 15.0) -> dict:
    deadline = time.time() + timeout
    while time.time() < deadline:
        body = client.get(f"/run/{run_id}").json()
        if body["status"] != "running":
            return body
        time.sleep(0.05)
    raise AssertionError(f"run {run_id} still running after {timeout}s")


def test_snapshot_hashes_the_bytes_the_trainer_will_read(tmp_path: Path, export_factory: ExportFactory) -> None:
    export = export_factory(n=5)
    forged = forge_config(ForgeRequest(export_dir=str(export), trainer="kohya"))
    dest = tmp_path / "snap"
    launch = snapshot_run_config(RunRequest(export_dir=str(export), trainer="kohya"), dest)
    by_name = {f.name: f.content for f in forged.files}
    for rel in ("forge/kohya/config.toml", "forge/kohya/dataset.toml"):
        want = hashlib.sha256(by_name[rel].encode("utf-8")).hexdigest()
        assert launch.config_sha256[rel] == want
        assert hashlib.sha256((export / rel).read_bytes()).hexdigest() == want
    copied = dest / "train.sh"
    assert launch.command == ["bash", str(copied)]
    text = copied.read_text(encoding="utf-8")
    assert str(dest / "config.toml") in text
    assert str(dest / "dataset.toml") in text
    assert "$HERE/config.toml" not in text
    assert launch.config_sha256["forge/kohya/train.sh"] == hashlib.sha256(copied.read_bytes()).hexdigest()


def test_run_reports_config_sha256_on_start_and_poll(tmp_path: Path) -> None:
    export = forge_stub(tmp_path, "kohya", "echo hi\n")
    with TestClient(create_app(host="127.0.0.1", export_root=str(tmp_path))) as client:
        started = client.post("/run", json={"export_dir": str(export), "trainer": "kohya"}).json()
        assert (
            started["config_sha256"]["forge/kohya/config.toml"]
            == hashlib.sha256((export / "forge/kohya/config.toml").read_bytes()).hexdigest()
        )
        assert (
            started["config_sha256"]["forge/kohya/dataset.toml"]
            == hashlib.sha256((export / "forge/kohya/dataset.toml").read_bytes()).hexdigest()
        )
        final = _wait_terminal(client, started["run_id"])
        assert final["config_sha256"] == started["config_sha256"]
        listed = client.get("/runs").json()
        assert listed[0]["config_sha256"] == started["config_sha256"]


def test_rewriting_the_export_config_does_not_change_a_running_trainer(tmp_path: Path) -> None:
    """The trainer reads the snapshot: a later write of the export's config.toml is invisible to it."""
    marker = tmp_path / "seen.txt"
    export = forge_stub(
        tmp_path,
        "kohya",
        f'sleep 0.4\ncat "$(dirname "$0")/config.toml" > "{marker}"\n',
    )
    original = (export / FORGE_DIR_NAME / "kohya" / "config.toml").read_text(encoding="utf-8")
    with TestClient(create_app(host="127.0.0.1", export_root=str(tmp_path))) as client:
        run_id = client.post("/run", json={"export_dir": str(export), "trainer": "kohya"}).json()["run_id"]
        (export / FORGE_DIR_NAME / "kohya" / "config.toml").write_text(
            'output_dir = "hijacked"\noutput_name = "other"\n', encoding="utf-8"
        )
        final = _wait_terminal(client, run_id)
        assert final["status"] == "succeeded"
    assert marker.read_text(encoding="utf-8") == original


def test_writing_config_is_409_while_that_export_has_a_run(tmp_path: Path, export_factory: ExportFactory) -> None:
    export = export_factory(n=5)
    forge_config(ForgeRequest(export_dir=str(export), trainer="kohya"))
    train_sh = export / FORGE_DIR_NAME / "kohya" / "train.sh"
    train_sh.write_text("#!/usr/bin/env bash\nsleep 30\n", encoding="utf-8")
    with TestClient(create_app(host="127.0.0.1", export_root=str(tmp_path))) as client:
        run_id = client.post("/run", json={"export_dir": str(export), "trainer": "kohya"}).json()["run_id"]
        blocked = client.post("/config", json={"export_dir": str(export), "trainer": "kohya"})
        assert blocked.status_code == 409
        assert run_id in blocked.json()["detail"]
        preview = client.post("/config", json={"export_dir": str(export), "trainer": "kohya", "dry_run": True})
        assert preview.status_code == 200
        client.post(f"/run/{run_id}/cancel")
        _wait_terminal(client, run_id)
        again = client.post("/config", json={"export_dir": str(export), "trainer": "kohya"})
        assert again.status_code == 200


def test_config_sha256_survives_a_restart(tmp_path: Path) -> None:
    export = forge_stub(tmp_path, "kohya", "echo hi\n")
    state_dir = tmp_path / "state"
    with TestClient(create_app(host="127.0.0.1", export_root=str(tmp_path), state_dir=str(state_dir))) as client:
        started = client.post("/run", json={"export_dir": str(export), "trainer": "kohya"}).json()
        _wait_terminal(client, started["run_id"])
    with TestClient(create_app(host="127.0.0.1", export_root=str(tmp_path), state_dir=str(state_dir))) as client:
        restored = client.get(f"/run/{started['run_id']}").json()
        assert restored["config_sha256"] == started["config_sha256"]
