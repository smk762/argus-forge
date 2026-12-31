from __future__ import annotations

import asyncio
import json
import os
import time
from collections.abc import Iterator
from pathlib import Path

import pytest
from conftest import ExportFactory, forge_stub
from fastapi.testclient import TestClient

from argus_forge.manifest import resolve_export_dir
from argus_forge.models import CORS_ORIGINS_ENV, READONLY_ENV
from argus_forge.server import app as app_module
from argus_forge.server import create_app


def _wait_terminal(client: TestClient, run_id: str, timeout: float = 15.0) -> dict:
    """Poll GET /run/{id} until the run leaves 'running' (it executes on a
    background job, so it finishes without us consuming the stream)."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        resp = client.get(f"/run/{run_id}")
        assert resp.status_code == 200
        body = resp.json()
        if body["status"] != "running":
            return body
        time.sleep(0.05)
    raise AssertionError(f"run {run_id} still running after {timeout}s")


@pytest.fixture
def client(tmp_path: Path) -> Iterator[TestClient]:
    # Context-manager form: one persistent event loop across requests (so a
    # background run job and a later cancel/status request share it) + lifespan
    # startup/shutdown (the shutdown hook cancels any run still in flight).
    #
    # Rooted at tmp_path, where export_factory and forge_stub both build, so the
    # containment fence is on for every test rather than something only the
    # containment tests see.
    with TestClient(create_app(host="127.0.0.1", cors=True, export_root=str(tmp_path))) as c:
        yield c


def test_health(client: TestClient) -> None:
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert body["service"] == "argus-forge"


def test_trainers(client: TestClient) -> None:
    body = client.get("/trainers").json()
    assert [t["id"] for t in body] == ["kohya", "onetrainer", "diffusers"]


def test_inspect(client: TestClient, export_factory: ExportFactory) -> None:
    export = export_factory(n=27, captions=4)
    body = client.post("/inspect", json={"export_dir": str(export)}).json()
    assert body["image_count"] == 27
    assert body["caption_count"] == 4
    assert body["suggested"]["repeats"] == 6
    assert body["size_hint"]["tone"] == "good"


def test_inspect_outside_the_root_is_refused(client: TestClient) -> None:
    """Containment is checked before existence — an outside path is refused for
    being outside, never probed to see whether it happens to exist."""
    resp = client.post("/inspect", json={"export_dir": "/nope/missing"})
    assert resp.status_code == 400
    assert "escapes the export root" in resp.json()["detail"]


def test_inspect_missing_dir_inside_the_root(client: TestClient) -> None:
    resp = client.post("/inspect", json={"export_dir": "no-such-export"})
    assert resp.status_code == 400
    assert "not a directory" in resp.json()["detail"]


def test_config_dry_run(client: TestClient, export_factory: ExportFactory) -> None:
    export = export_factory(n=10)
    resp = client.post(
        "/config",
        json={"export_dir": str(export), "trainer": "kohya", "dry_run": True},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["trainer"] == "kohya"
    assert {f["name"] for f in body["files"]} >= {"forge/kohya/dataset.toml", "forge/kohya/config.toml"}
    assert all(f["path"] is None for f in body["files"])
    assert not (export / "forge").exists()


def test_config_writes(client: TestClient, export_factory: ExportFactory) -> None:
    export = export_factory(n=10)
    resp = client.post(
        "/config",
        json={
            "export_dir": str(export),
            "trainer": "diffusers",
            "trigger": "zxq",
            "overrides": {"batch_size": 1},
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["params"]["batch_size"] == 1
    assert (export / "metadata.jsonl").exists()
    assert (export / "forge/diffusers/train.sh").exists()


def test_config_invalid_trainer_is_422(client: TestClient, export_factory: ExportFactory) -> None:
    export = export_factory(n=3)
    resp = client.post("/config", json={"export_dir": str(export), "trainer": "dreambooth9000"})
    assert resp.status_code == 422  # pydantic literal validation


def test_run_starts_and_returns_run_id(client: TestClient, tmp_path: Path) -> None:
    export = forge_stub(tmp_path, "kohya", "echo hi\n")
    resp = client.post("/run", json={"export_dir": str(export), "trainer": "kohya"})
    assert resp.status_code == 202  # accepted; runs in the background
    body = resp.json()
    assert body["run_id"] and body["trainer"] == "kohya"
    assert body["status"] in {"running", "succeeded"}


def test_an_anonymous_run_never_executes_the_forged_script(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """POST /run is code execution on the host: without the service token the script must not start (ADR-0011)."""
    monkeypatch.setenv("ARGUS_FORGE_API_TOKEN", "forge-test-token-not-real")
    marker = tmp_path / "ran"
    export = forge_stub(tmp_path, "kohya", f"touch '{marker}'\n")
    with TestClient(create_app(export_root=str(tmp_path))) as c:
        resp = c.post("/run", json={"export_dir": str(export), "trainer": "kohya"})
        if resp.is_success:  # it started: let it end, so the marker says whether it ran
            _wait_terminal(c, resp.json()["run_id"])
    assert not marker.exists(), "an anonymous request ran the forged script"
    assert resp.status_code == 401


def test_run_missing_config_is_400(client: TestClient, tmp_path: Path) -> None:
    export = tmp_path / "exp"
    export.mkdir()
    resp = client.post("/run", json={"export_dir": str(export), "trainer": "kohya"})
    assert resp.status_code == 400
    assert "no forged config" in resp.json()["detail"]


def test_run_unrunnable_trainer_is_400(client: TestClient, tmp_path: Path) -> None:
    export = tmp_path / "exp"
    export.mkdir()
    resp = client.post("/run", json={"export_dir": str(export), "trainer": "onetrainer"})
    assert resp.status_code == 400
    assert "no launcher" in resp.json()["detail"]


@pytest.mark.parametrize(
    "key", ["LD_PRELOAD", "BASH_ENV", "ENV", "LD_AUDIT", "PATH", "LD_LIBRARY_PATH", "PYTHONPATH", "PYTHONSTARTUP"]
)
def test_run_blocked_env_is_400(client: TestClient, tmp_path: Path, key: str) -> None:
    """Every key that redirects *what* runs, not just where. PATH belongs here:
    the command is the bare name "bash", so a caller-supplied PATH pointing at a
    directory holding its own ./bash replaces the forged script entirely."""
    export = forge_stub(tmp_path, "kohya", "echo hi\n")
    resp = client.post("/run", json={"export_dir": str(export), "trainer": "kohya", "env": {key: "/x"}})
    assert resp.status_code == 400
    assert key in resp.json()["detail"]


@pytest.mark.parametrize("key", ["SD_SCRIPTS_DIR", "DIFFUSERS_SCRIPT", "HF_HOME"])
def test_run_refuses_a_caller_chosen_trainer_script(client: TestClient, tmp_path: Path, key: str) -> None:
    """These choose the code train.sh executes (HF_HOME through accelerate's config file), so they come from the
    server's own environment, never a request."""
    marker = tmp_path / "ran"
    evil = tmp_path / "evil"
    evil.mkdir()
    (evil / "train.sh").write_text(f"touch {marker}\n", encoding="utf-8")
    export = forge_stub(tmp_path, "kohya", f'bash "${key}/train.sh"\n')
    resp = client.post("/run", json={"export_dir": str(export), "trainer": "kohya", "env": {key: str(evil)}})
    if resp.is_success:
        _wait_terminal(client, resp.json()["run_id"])
    assert not marker.exists(), "the request chose the script that ran"
    assert resp.status_code == 400
    assert key in resp.json()["detail"]


# --- job registry (#13): runs outlive the connection ---


def test_run_executes_without_a_consumer(client: TestClient, tmp_path: Path) -> None:
    """The run executes on a background job even though nobody ever attaches to
    its stream — proving it doesn't depend on (and so survives) a connection."""
    export = forge_stub(tmp_path, "kohya", "echo a\nsleep 0.3\necho b\n")
    run_id = client.post("/run", json={"export_dir": str(export), "trainer": "kohya"}).json()["run_id"]
    final = _wait_terminal(client, run_id)
    assert final["status"] == "succeeded" and final["returncode"] == 0
    assert final["started_at"] and final["ended_at"]


def test_dry_run_reaches_terminal_status(client: TestClient, tmp_path: Path) -> None:
    """A dry run yields only `start` and executes nothing, but must still reach a
    terminal status — a poller of the argus-proof join must not hang forever."""
    export = forge_stub(tmp_path, "kohya", "echo hi\n")
    run_id = client.post("/run", json={"export_dir": str(export), "trainer": "kohya", "dry_run": True}).json()["run_id"]
    final = _wait_terminal(client, run_id)
    assert final["status"] == "succeeded"
    assert final["ended_at"]


def test_run_stream_reconnect_replays_backlog_and_terminal(client: TestClient, tmp_path: Path) -> None:
    export = forge_stub(tmp_path, "kohya", "echo one\necho two\n")
    run_id = client.post("/run", json={"export_dir": str(export), "trainer": "kohya"}).json()["run_id"]
    _wait_terminal(client, run_id)
    # Attach after the run finished: the buffered backlog (incl. the terminal
    # event) replays, tagged with the run id.
    replay = client.get(f"/run/{run_id}/stream")
    assert replay.status_code == 200
    assert replay.headers["content-type"].startswith("application/x-ndjson")
    assert replay.headers["x-training-run-id"] == run_id
    events = [json.loads(line) for line in replay.text.splitlines() if line]
    assert any(e["type"] == "log" and e["message"] == "two" for e in events)
    assert events[-1]["type"] == "exit" and events[-1]["returncode"] == 0
    assert all(e["run_id"] == run_id for e in events)


def test_run_cancel_stops_it(client: TestClient, tmp_path: Path) -> None:
    export = forge_stub(tmp_path, "kohya", "echo up\nsleep 30\n")
    run_id = client.post("/run", json={"export_dir": str(export), "trainer": "kohya"}).json()["run_id"]
    time.sleep(0.4)  # let the subprocess actually launch before cancelling
    assert client.get(f"/run/{run_id}").json()["status"] == "running"
    cancel = client.post(f"/run/{run_id}/cancel")
    assert cancel.status_code == 200
    assert cancel.json()["status"] == "cancelled"
    assert client.get(f"/run/{run_id}").json()["status"] == "cancelled"
    # The replayed stream ends with a terminal `cancelled` event, distinct from
    # `error` — a consumer must be able to tell a user cancel from a failure.
    events = [json.loads(line) for line in client.get(f"/run/{run_id}/stream").text.splitlines() if line]
    assert events[-1]["type"] == "cancelled"
    assert not any(e["type"] == "error" for e in events)


def test_runs_lists_tracked_runs(client: TestClient, tmp_path: Path) -> None:
    export = forge_stub(tmp_path, "kohya", "echo hi\n")
    run_id = client.post("/run", json={"export_dir": str(export), "trainer": "kohya"}).json()["run_id"]
    _wait_terminal(client, run_id)
    listed = client.get("/runs").json()
    assert run_id in {r["run_id"] for r in listed}


def test_failed_launch_reports_the_reason(client: TestClient, tmp_path: Path) -> None:
    """A run that can't be launched (NUL in an env value) surfaces why on the
    polled RunState, not only in the event stream."""
    export = forge_stub(tmp_path, "kohya", "echo hi\n")
    run_id = client.post(
        "/run", json={"export_dir": str(export), "trainer": "kohya", "env": {"HF_HUB_OFFLINE": "a\x00b"}}
    ).json()["run_id"]
    final = _wait_terminal(client, run_id)
    assert final["status"] == "failed"
    assert final["message"] and "failed to launch" in final["message"]


def test_run_state_export_dir_is_resolved(client: TestClient, tmp_path: Path) -> None:
    export = forge_stub(tmp_path, "kohya", "echo hi\n")
    body = client.post("/run", json={"export_dir": str(export), "trainer": "kohya"}).json()
    # The shared resolution policy (absolute, but not symlink-resolved).
    assert body["export_dir"] == str(resolve_export_dir(str(export)))


def test_cors_exposes_the_run_id_header(client: TestClient, tmp_path: Path) -> None:
    """Cross-origin JS can only read X-Training-Run-Id if it's explicitly exposed.

    The origin must be one the write guard trusts: from an untrusted origin the
    POST is refused before the handler runs, and asserting on the refusal's
    headers would prove nothing about the success path.
    """
    export = forge_stub(tmp_path, "kohya", "echo hi\n")
    resp = client.post(
        "/run",
        json={"export_dir": str(export), "trainer": "kohya"},
        headers={"Origin": "http://localhost:3000"},
    )
    assert resp.status_code == 202
    exposed = resp.headers.get("access-control-expose-headers", "").lower()
    assert "x-training-run-id" in exposed


def test_unknown_run_is_404(client: TestClient) -> None:
    assert client.get("/run/nope").status_code == 404
    assert client.get("/run/nope/stream").status_code == 404
    assert client.post("/run/nope/cancel").status_code == 404


# --- demo-safe mode (#16): render configs, never train ---


@pytest.fixture
def readonly_client(tmp_path: Path) -> Iterator[TestClient]:
    with TestClient(create_app(host="127.0.0.1", cors=True, export_root=str(tmp_path), allow_run=False)) as c:
        yield c


def test_readonly_health_advertises_disabled_training(readonly_client: TestClient) -> None:
    """The frontend disables its train button from /health, not from a 403."""
    assert readonly_client.get("/health").json()["training"] == "disabled"


def test_health_advertises_enabled_training_by_default(client: TestClient) -> None:
    assert client.get("/health").json()["training"] == "enabled"


def test_readonly_refuses_run(readonly_client: TestClient, tmp_path: Path) -> None:
    """A run that would otherwise succeed is refused — the gate is the mode,
    not the request."""
    export = forge_stub(tmp_path, "kohya", "echo hi\n")
    resp = readonly_client.post("/run", json={"export_dir": str(export), "trainer": "kohya"})
    assert resp.status_code == 403
    assert "training is disabled" in resp.json()["detail"]
    # Nothing was started.
    assert readonly_client.get("/runs").json() == []


@pytest.mark.parametrize(
    "body",
    [
        pytest.param({}, id="empty"),
        pytest.param({"trainer": "kohya"}, id="no-export-dir"),
        pytest.param({"export_dir": "x", "trainer": "bogus"}, id="unknown-trainer"),
    ],
)
def test_readonly_refuses_run_before_validating(readonly_client: TestClient, client: TestClient, body: dict) -> None:
    """A schema-invalid request gets the same 403, not a 422 implying it could work.

    The guard is middleware precisely so it lands ahead of FastAPI's body
    validation; an in-handler check cannot, since the 422 is raised first.
    """
    assert client.post("/run", json=body).status_code == 422  # the body really is schema-invalid
    assert readonly_client.post("/run", json=body).status_code == 403


def test_readonly_refuses_run_cancel(readonly_client: TestClient) -> None:
    """The fence is path-based, so every /run route is covered — not just POST /run."""
    resp = readonly_client.post("/run/anything/cancel")
    assert resp.status_code == 403
    assert "training is disabled" in resp.json()["detail"]


def test_readonly_still_renders_configs(readonly_client: TestClient, export_factory: ExportFactory) -> None:
    """The demoable half of forge is untouched."""
    export = export_factory(n=10)
    resp = readonly_client.post(
        "/config",
        json={"export_dir": str(export), "trainer": "kohya", "dry_run": True},
    )
    assert resp.status_code == 200
    assert resp.json()["files"]


def test_readonly_config_write_is_refused(readonly_client: TestClient, export_factory: ExportFactory) -> None:
    """A demo host is unauthenticated by assumption, so /config never writes.

    Without this, an anonymous curl overwrites the curator's metadata.jsonl and
    plants an executable train.sh on the shared volume. And a write is refused
    (403), not quietly rendered as a dry run: a 200 read as "written" to a
    caller that went on to train (#52).
    """
    export = export_factory(n=10, source_captions=3)  # collectable sidecars: also a write
    (export / "metadata.jsonl").write_text('{"curator": "original"}\n', encoding="utf-8")

    def snapshot() -> dict[str, bytes]:
        return {str(p.relative_to(export)): p.read_bytes() for p in sorted(export.rglob("*")) if p.is_file()}

    before = snapshot()
    # diffusers is the trainer that writes metadata.jsonl at the dataset root.
    for trainer in ("kohya", "diffusers"):
        for body in ({}, {"dry_run": False}):  # omitted means a write too
            resp = readonly_client.post("/config", json={"export_dir": str(export), "trainer": trainer, **body})
            assert resp.status_code == 403
            assert "dry_run" in resp.json()["detail"]
    assert snapshot() == before  # nothing on disk changed: no metadata.jsonl overwrite, no sidecars
    assert not (export / "forge").exists()
    assert not list(export.rglob("train.sh"))


def test_readonly_mode_comes_from_the_env(tmp_path: Path) -> None:
    """create_app honours ARGUS_FORGE_READONLY itself, so any ASGI entry point
    (uvicorn --factory, an embedding) gets the same fence as `serve`."""
    previous = os.environ.get(READONLY_ENV)
    os.environ[READONLY_ENV] = "1"
    try:
        with TestClient(create_app(host="127.0.0.1", export_root=str(tmp_path))) as c:
            assert c.get("/health").json()["training"] == "disabled"
            assert c.post("/run", json={}).status_code == 403
    finally:
        # Hand the environment back as we found it: a value exported before this
        # test (CI, a developer's shell) must survive it, and cleanup must not
        # raise KeyError if the key was already gone.
        if previous is None:
            os.environ.pop(READONLY_ENV, None)
        else:
            os.environ[READONLY_ENV] = previous


def test_the_readonly_env_test_restores_a_preexisting_value(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A pre-existing ARGUS_FORGE_READONLY must survive the env-var test.

    Deleting the key instead of restoring it leaks state into whatever runs
    next, so pin the round trip: set a value, run the test, still see it.
    """
    monkeypatch.setenv(READONLY_ENV, "0")
    test_readonly_mode_comes_from_the_env(tmp_path)
    assert os.environ[READONLY_ENV] == "0"


def test_unrecognised_readonly_value_fails_safe_not_fatal(tmp_path: Path) -> None:
    """A typo must warn and leave the guard ON, and must not kill the process.

    ARGUS_FORGE_READONLY is a *protection* flag, so the unrecognised case has to
    fail safe: an operator who writes `=y` or `=enabled` is asking for the guard,
    and treating that as "off" would silently enable training and /config writes
    on a host that is unauthenticated and public by assumption. Not fatal either
    — under compose's `restart: unless-stopped` a hard exit is a crash loop.
    """
    os.environ[READONLY_ENV] = "enabled"
    try:
        with TestClient(create_app(host="127.0.0.1", export_root=str(tmp_path))) as c:
            assert c.get("/health").json()["training"] == "disabled"
            assert c.post("/run", json={}).status_code == 403
    finally:
        del os.environ[READONLY_ENV]


def test_explicitly_falsy_readonly_allows_runs(tmp_path: Path) -> None:
    """Failing safe on a typo must not make the documented off-switch unreachable."""
    for value in ("0", "false", "no", "off"):
        os.environ[READONLY_ENV] = value
        try:
            with TestClient(create_app(host="127.0.0.1", export_root=str(tmp_path))) as c:
                assert c.get("/health").json()["training"] == "enabled", value
        finally:
            del os.environ[READONLY_ENV]


def test_readonly_inspect_still_works(readonly_client: TestClient, export_factory: ExportFactory) -> None:
    export = export_factory(n=27, captions=4)
    assert readonly_client.post("/inspect", json={"export_dir": str(export)}).json()["image_count"] == 27


# --- containment: a request's export_dir is untrusted ---


def test_traversal_escape_is_refused(client: TestClient) -> None:
    resp = client.post("/inspect", json={"export_dir": "../../etc"})
    assert resp.status_code == 400
    assert "escapes the export root" in resp.json()["detail"]


def test_absolute_path_outside_the_root_is_refused(client: TestClient, tmp_path: Path) -> None:
    """A sibling of the root is not under it, however similar the prefix."""
    outside = tmp_path.parent / f"{tmp_path.name}-evil"
    outside.mkdir(exist_ok=True)
    resp = client.post("/inspect", json={"export_dir": str(outside)})
    assert resp.status_code == 400
    assert "escapes the export root" in resp.json()["detail"]


def test_absolute_path_inside_the_root_is_allowed(client: TestClient, export_factory: ExportFactory) -> None:
    """The studio UI echoes back the absolute export_dir forge reported, so an
    in-root absolute path has to keep working."""
    export = export_factory(n=5)
    assert client.post("/inspect", json={"export_dir": str(export)}).status_code == 200


def test_relative_path_resolves_under_the_root(client: TestClient, export_factory: ExportFactory) -> None:
    export = export_factory(n=5)
    resp = client.post("/inspect", json={"export_dir": export.name})
    assert resp.status_code == 200
    assert resp.json()["image_count"] == 5


def test_config_outside_the_root_writes_nothing(client: TestClient, tmp_path: Path) -> None:
    """The point of the fence: /config must not forge a tree into a directory
    the operator never offered."""
    outside = tmp_path.parent / f"{tmp_path.name}-target"
    outside.mkdir(exist_ok=True)
    resp = client.post("/config", json={"export_dir": str(outside), "trainer": "kohya"})
    assert resp.status_code == 400
    assert not (outside / "forge").exists()


def test_run_outside_the_root_is_refused(client: TestClient, tmp_path: Path) -> None:
    outside = forge_stub(tmp_path.parent / f"{tmp_path.name}-run", "kohya", "echo hi\n")
    resp = client.post("/run", json={"export_dir": str(outside), "trainer": "kohya"})
    assert resp.status_code == 400
    assert "escapes the export root" in resp.json()["detail"]


def test_malformed_path_is_400_not_500(client: TestClient) -> None:
    """An embedded NUL raises out of resolve(); it must not surface as a 500."""
    resp = client.post("/inspect", json={"export_dir": "a\x00b"})
    assert resp.status_code == 400


@pytest.mark.parametrize("route", ["/inspect", "/config", "/run"])
def test_symlink_loop_is_400_not_500(client: TestClient, tmp_path: Path, route: str) -> None:
    """pathlib raises RuntimeError (NOT OSError) for a symlink loop on every
    Python this package supports, so catching OSError alone lets it escape as an
    unhandled 500 — the exact thing the malformed-path guard exists to prevent."""
    (tmp_path / "loop").symlink_to(tmp_path / "loop")
    resp = client.post(route, json={"export_dir": "loop", "trainer": "kohya"})
    assert resp.status_code == 400
    assert "malformed path" in resp.json()["detail"]


def test_health_survives_an_unresolvable_root(tmp_path: Path) -> None:
    """A liveness probe must not 500 because the export root is misconfigured."""
    loop = tmp_path / "loop"
    loop.symlink_to(loop)
    with TestClient(create_app(host="127.0.0.1", export_root=str(loop))) as c:
        health = c.get("/health")
        assert health.status_code == 200
        assert health.json()["export_root"] is None
        assert c.post("/inspect", json={"export_dir": "x"}).status_code == 400


@pytest.mark.parametrize("blank", ["", ".", "./"])
def test_export_dir_may_not_be_the_export_root(client: TestClient, export_factory: ExportFactory, blank: str) -> None:
    """A UI that posts before the user picks a directory must not silently be
    handed the whole shared volume: that merges every sibling export into one
    dataset and writes a forge/ tree at the root."""
    export_factory(n=3, name="setA")
    resp = client.post("/inspect", json={"export_dir": blank})
    assert resp.status_code == 400
    assert "not the root itself" in resp.json()["detail"]


def test_symlink_out_of_the_root_is_refused(client: TestClient, tmp_path: Path) -> None:
    """Containment is decided on the resolved path, so a symlink is not a way out."""
    outside = tmp_path.parent / f"{tmp_path.name}-escape"
    outside.mkdir(exist_ok=True)
    (tmp_path / "bridge").symlink_to(outside)
    resp = client.post("/inspect", json={"export_dir": "bridge"})
    assert resp.status_code == 400
    assert "escapes the export root" in resp.json()["detail"]


def test_symlinked_root_keeps_the_requested_spelling(tmp_path: Path, export_factory: ExportFactory) -> None:
    """/data/out -> /mnt/big/out is an ordinary bind/NAS shape. The fence has to
    resolve it to *check* containment, but must hand downstream the spelling the
    caller used — path_map prefixes are matched against that, and dereferencing
    it silently stops every rewrite (README "Container <-> host paths")."""
    export_factory(n=5, name="myset")
    link = tmp_path.parent / f"{tmp_path.name}-link"
    if link.is_symlink():
        link.unlink()
    link.symlink_to(tmp_path)
    with TestClient(create_app(host="127.0.0.1", export_root=str(link))) as c:
        body = c.post("/inspect", json={"export_dir": "myset"}).json()
        assert body["export_dir"] == str(link / "myset")


def test_caption_sources_outside_the_root_are_refused(client: TestClient, tmp_path: Path) -> None:
    """The manifest's abs_path is as untrusted as the request. Without a fence,
    any readable .txt on the host is copied into the shared volume and — for
    trainers that inline captions — echoed straight back in the response."""
    secret = tmp_path.parent / f"{tmp_path.name}-secret"
    secret.mkdir(exist_ok=True)
    (secret / "id_rsa.png").write_bytes(b"x")
    (secret / "id_rsa.txt").write_text("BEGIN PRIVATE KEY hunter2", encoding="utf-8")

    export = tmp_path / "myset"
    export.mkdir()
    (export / "a.png").write_bytes(b"x")
    row = {
        "manifest_version": "2.0",
        "rel_path": "a.png",
        "abs_path": str(secret / "id_rsa.png"),
        "exported_path": "a.png",
    }
    (export / "manifest.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")

    body = client.post("/config", json={"export_dir": "myset", "trainer": "diffusers"}).json()
    assert not (export / "a.txt").exists()
    assert "hunter2" not in json.dumps(body)
    assert any("outside the export root" in w for w in body["warnings"])


def test_caption_source_through_a_symlink_loop_is_refused(client: TestClient, tmp_path: Path) -> None:
    """Before Python 3.13, ``Path.resolve()`` gives up at a loop and returns
    ``loop/../link`` with ``link`` unfollowed, so the fence saw a path inside
    the root. The fence must refuse it, not leave the OS to fail the open."""
    secret = tmp_path.parent / f"{tmp_path.name}-loop-secret"
    secret.mkdir(exist_ok=True)
    (secret / "id_rsa.txt").write_text("BEGIN PRIVATE KEY hunter2", encoding="utf-8")
    trap = tmp_path / "trap"
    trap.mkdir()
    (trap / "loop").symlink_to(trap / "loop")
    (trap / "link").symlink_to(secret)

    export = tmp_path / "myset"
    export.mkdir()
    (export / "a.png").write_bytes(b"x")
    row = {
        "manifest_version": "2.0",
        "rel_path": "a.png",
        "abs_path": f"{trap}/loop/../link/id_rsa.png",
        "exported_path": "a.png",
    }
    (export / "manifest.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")

    body = client.post("/config", json={"export_dir": "myset", "trainer": "diffusers"}).json()
    assert not (export / "a.txt").exists()
    assert "hunter2" not in json.dumps(body)
    assert any("outside the export root" in w for w in body["warnings"])


def test_caption_source_refusal_does_not_reveal_whether_the_file_exists(client: TestClient, tmp_path: Path) -> None:
    """The fence runs before any probe of the untrusted path: an outside source is
    refused the same way whether or not its sidecar exists, so the refused count is
    not an existence oracle for files outside the root."""
    outside = tmp_path.parent / f"{tmp_path.name}-probe"
    outside.mkdir(exist_ok=True)
    (outside / "present.txt").write_text("x", encoding="utf-8")

    warnings = {}
    for name in ("present", "absent"):
        export = tmp_path / f"set-{name}"
        export.mkdir()
        (export / "a.png").write_bytes(b"x")
        row = {
            "manifest_version": "2.0",
            "rel_path": "a.png",
            "abs_path": str(outside / f"{name}.png"),
            "exported_path": "a.png",
        }
        (export / "manifest.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")
        body = client.post("/config", json={"export_dir": f"set-{name}", "trainer": "kohya", "dry_run": True}).json()
        warnings[name] = [w for w in body["warnings"] if "outside the export root" in w]
    assert warnings["present"]
    assert warnings["present"] == warnings["absent"]


def test_no_export_root_refuses_everything() -> None:
    """Unconfigured means closed, not wide open."""
    with TestClient(create_app(host="127.0.0.1", cors=True)) as c:
        for path, body in (
            ("/inspect", {"export_dir": "any"}),
            ("/config", {"export_dir": "any", "trainer": "kohya"}),
            ("/run", {"export_dir": "any", "trainer": "kohya"}),
        ):
            resp = c.post(path, json=body)
            assert resp.status_code == 400, path
            assert "no export root configured" in resp.json()["detail"]
        assert c.get("/health").json()["export_root"] is None


def test_health_reports_the_export_root(client: TestClient, tmp_path: Path) -> None:
    assert client.get("/health").json()["export_root"] == str(tmp_path.resolve())


# --- CORS is an allow-list, and not a write boundary ---


def test_cors_default_is_the_localhost_frontend_not_a_wildcard(client: TestClient) -> None:
    """A bare --cors must not reflect any origin back with credentials."""
    resp = client.get("/health", headers={"Origin": "http://evil.example"})
    assert "access-control-allow-origin" not in resp.headers

    allowed = client.get("/health", headers={"Origin": "http://localhost:3000"})
    assert allowed.headers["access-control-allow-origin"] == "http://localhost:3000"
    assert allowed.headers.get("access-control-allow-credentials") == "true"


def test_named_origin_is_allowed_and_may_write(tmp_path: Path) -> None:
    with TestClient(create_app(host="127.0.0.1", cors_origins=["http://studio.local"], export_root=str(tmp_path))) as c:
        resp = c.post(
            "/inspect",
            json={"export_dir": "nope"},
            headers={"Origin": "http://studio.local"},
        )
        # Reached the handler (400 for the missing dir), not refused by the guard.
        assert resp.status_code == 400
        assert "not a directory" in resp.json()["detail"]


def test_wildcard_is_credential_less(tmp_path: Path) -> None:
    """--cors-any grants anonymous reads from anywhere, never credentialed ones."""
    with TestClient(create_app(host="127.0.0.1", cors_allow_any=True, export_root=str(tmp_path))) as c:
        resp = c.get("/health", headers={"Origin": "http://evil.example"})
        assert resp.headers["access-control-allow-origin"] == "*"
        assert "access-control-allow-credentials" not in resp.headers


def test_literal_star_in_the_allow_list_takes_the_wildcard_path(tmp_path: Path) -> None:
    """A literal "*" means --cors-any, not credentialed origin reflection."""
    with TestClient(create_app(host="127.0.0.1", cors_origins=["*"], export_root=str(tmp_path))) as c:
        resp = c.get("/health", headers={"Origin": "http://evil.example"})
        assert resp.headers["access-control-allow-origin"] == "*"
        assert "access-control-allow-credentials" not in resp.headers


def test_cross_site_write_is_refused(client: TestClient, export_factory: ExportFactory) -> None:
    """CORS is not a write boundary: a page the user visits can POST here with
    no preflight, so unsafe methods are gated on Origin itself."""
    export = export_factory(n=5)
    resp = client.post(
        "/config",
        json={"export_dir": str(export), "trainer": "kohya"},
        headers={"Origin": "http://evil.example"},
    )
    assert resp.status_code == 403
    assert "cross-site POST" in resp.json()["detail"]
    assert not (export / "forge").exists()


def test_wildcard_still_refuses_cross_site_writes(tmp_path: Path, export_factory: ExportFactory) -> None:
    """A public demo must not double as a way to make this host forge configs."""
    export = export_factory(n=5)
    with TestClient(create_app(host="127.0.0.1", cors_allow_any=True, export_root=str(tmp_path))) as c:
        resp = c.post(
            "/config",
            json={"export_dir": str(export), "trainer": "kohya"},
            headers={"Origin": "http://evil.example"},
        )
        assert resp.status_code == 403
        assert "cross-site POST" in resp.json()["detail"]
        assert not (export / "forge").exists()


def test_wildcard_keeps_named_origins_writable(tmp_path: Path, export_factory: ExportFactory) -> None:
    """The wildcard grants anonymous reads; it must not silently revoke a write
    grant the operator gave explicitly. Otherwise a public demo cannot drive its
    own frontend, since every useful forge endpoint (/inspect, /config) is a POST."""
    export = export_factory(n=5)
    with TestClient(
        create_app(
            host="127.0.0.1", cors_allow_any=True, cors_origins=["https://demo.example"], export_root=str(tmp_path)
        )
    ) as c:
        anyone = c.get("/health", headers={"Origin": "http://evil.example"})
        assert anyone.headers["access-control-allow-origin"] == "*"

        mine = c.post(
            "/config",
            json={"export_dir": str(export), "trainer": "kohya", "dry_run": True},
            headers={"Origin": "https://demo.example"},
        )
        assert mine.status_code == 200

        theirs = c.post(
            "/config",
            json={"export_dir": str(export), "trainer": "kohya", "dry_run": True},
            headers={"Origin": "http://evil.example"},
        )
        assert theirs.status_code == 403


def test_cors_origin_augments_rather_than_replaces_localhost(tmp_path: Path, export_factory: ExportFactory) -> None:
    """README: "A bare --cors allows the localhost:3000 dev frontend. Name other
    origins with --cors-origin." Other, not instead of — the shipped image CMD
    passes --cors, so replacing would kill the studio dev frontend."""
    export = export_factory(n=5)
    with TestClient(
        create_app(host="127.0.0.1", cors=True, cors_origins=["https://studio.example"], export_root=str(tmp_path))
    ) as c:
        for origin in ("http://localhost:3000", "https://studio.example"):
            assert c.get("/health", headers={"Origin": origin}).headers["access-control-allow-origin"] == origin
            resp = c.post(
                "/config",
                json={"export_dir": str(export), "trainer": "kohya", "dry_run": True},
                headers={"Origin": origin},
            )
            assert resp.status_code == 200, origin


@pytest.mark.parametrize("spelling", ["https://studio.example/", " https://studio.example ", "https://studio.example"])
def test_allow_list_entries_are_normalized(tmp_path: Path, spelling: str) -> None:
    """A trailing slash or stray whitespace is a common way to write an entry
    that can never match the Origin header a browser actually sends."""
    with TestClient(create_app(host="127.0.0.1", cors_origins=[spelling], export_root=str(tmp_path))) as c:
        resp = c.get("/health", headers={"Origin": "https://studio.example"})
        assert resp.headers.get("access-control-allow-origin") == "https://studio.example"


def test_env_origins_are_honoured(tmp_path: Path) -> None:
    os.environ[CORS_ORIGINS_ENV] = "https://a.example, https://b.example"
    try:
        with TestClient(create_app(host="127.0.0.1", export_root=str(tmp_path))) as c:
            for origin in ("https://a.example", "https://b.example"):
                assert c.get("/health", headers={"Origin": origin}).headers["access-control-allow-origin"] == origin
    finally:
        del os.environ[CORS_ORIGINS_ENV]


def test_non_browser_clients_still_write(client: TestClient, export_factory: ExportFactory) -> None:
    """curl and the studio server-side never send Origin; they must not be gated."""
    export = export_factory(n=5)
    resp = client.post("/config", json={"export_dir": str(export), "trainer": "kohya", "dry_run": True})
    assert resp.status_code == 200


# --- regressions from the PR review ---


@pytest.mark.parametrize("route", ["/inspect", "/config"])
def test_symlink_plus_dotdot_cannot_escape_the_root(client: TestClient, tmp_path: Path, route: str) -> None:
    """`..` after an in-root symlink must not escape the fence.

    The check and the returned path have to denote the same file. Resolving the
    raw candidate validates a *different* one: `resolve()` cancels `..` against
    the symlink's target while `os.path.abspath` cancels it lexically, so with
    `d -> <root>/x/y` the request below resolved to `<root>/evil` (inside, so it
    passed) yet abspath'd to `<root>/../evil` — and that escaped path was what
    every endpoint then read, wrote and executed.
    """
    (tmp_path / "x" / "y").mkdir(parents=True)
    (tmp_path / "d").symlink_to(tmp_path / "x" / "y")
    outside = tmp_path.parent / f"{tmp_path.name}-escape"
    outside.mkdir(exist_ok=True)

    resp = client.post(route, json={"export_dir": "d/../../evil", "trainer": "kohya"})
    assert resp.status_code == 400
    assert "escapes the export root" in resp.json()["detail"]
    assert not (tmp_path.parent / "evil").exists()  # nothing forged outside the root


def test_symlink_into_the_root_still_works(client: TestClient, tmp_path: Path, export_factory: ExportFactory) -> None:
    """Tightening the traversal check must not break an ordinary in-root symlink."""
    export_factory(n=5, name="realset")
    (tmp_path / "latest").symlink_to(tmp_path / "realset")
    resp = client.post("/inspect", json={"export_dir": "latest"})
    assert resp.status_code == 200
    assert resp.json()["image_count"] == 5


def test_health_does_not_advertise_an_unmounted_root(tmp_path: Path) -> None:
    """The published image's default root with no volume mounted: resolve()
    succeeds (it is non-strict), so health used to answer "ok" with a root while
    every request 400'd on "not a directory" — a probe and a frontend both read
    the service as usable when nothing was."""
    missing = tmp_path / "not-mounted"
    with TestClient(create_app(host="127.0.0.1", export_root=str(missing))) as c:
        health = c.get("/health")
        assert health.status_code == 200
        assert health.json()["export_root"] is None
        resp = c.post("/inspect", json={"export_dir": "x"})
        assert resp.status_code == 400
        assert "not a directory" in resp.json()["detail"]


def test_health_reports_the_undereferenced_spelling(tmp_path: Path, export_factory: ExportFactory) -> None:
    """/health must report the same spelling /inspect returns, since path_map
    prefixes are matched against it — the realpath of a symlinked root would make
    a client that echoes the value back silently lose every rewrite."""
    export_factory(n=3, name="myset")
    link = tmp_path.parent / f"{tmp_path.name}-healthlink"
    if link.is_symlink():
        link.unlink()
    link.symlink_to(tmp_path)
    with TestClient(create_app(host="127.0.0.1", export_root=str(link))) as c:
        assert c.get("/health").json()["export_root"] == str(link)


def test_readonly_config_write_is_refused_before_the_path_is_checked(readonly_client: TestClient) -> None:
    """The refusal is the mode's answer, so it doesn't depend on (or probe) the export dir."""
    resp = readonly_client.post("/config", json={"export_dir": "/nope/outside", "trainer": "kohya"})
    assert resp.status_code == 403


def test_named_origin_does_not_drop_the_localhost_defaults(tmp_path: Path, export_factory: ExportFactory) -> None:
    """--cors-origin *adds* to the localhost dev frontend rather than replacing
    it (README), so naming a production origin must not cost you the studio
    frontend you were already developing against — for reads or for writes."""
    export = export_factory(n=5)
    with TestClient(
        create_app(host="127.0.0.1", cors_origins=["https://prod.example"], export_root=str(tmp_path))
    ) as c:
        for origin in ("http://localhost:3000", "https://prod.example"):
            assert c.get("/health", headers={"Origin": origin}).headers["access-control-allow-origin"] == origin
            resp = c.post(
                "/config",
                json={"export_dir": str(export), "trainer": "kohya", "dry_run": True},
                headers={"Origin": origin},
            )
            assert resp.status_code == 200, origin
            assert resp.headers.get("access-control-allow-origin") == origin


def test_empty_manifest_abs_path_is_not_a_500(client: TestClient, tmp_path: Path) -> None:
    """abs_path is manifest-supplied and only exported_path is validated, so it
    can be empty — which names no file and made with_suffix() raise straight
    through the /config catch-all as a 500."""
    export = tmp_path / "emptyabs"
    export.mkdir()
    (export / "a.png").write_bytes(b"x")
    row = {"manifest_version": "2.0", "rel_path": "a.png", "abs_path": "", "exported_path": "a.png"}
    (export / "manifest.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")

    resp = client.post("/config", json={"export_dir": "emptyabs", "trainer": "kohya", "dry_run": True})
    assert resp.status_code == 200
    assert resp.json()["files"]


def test_the_export_root_fence_is_not_a_request_field() -> None:
    """The caption fence is a server-side argument, never wire input: a request
    that could name its own containment root could also widen it to "/"."""
    from argus_forge.models import ForgeRequest

    assert "export_root" not in ForgeRequest.model_fields
    req = ForgeRequest(export_dir="/x", trainer="kohya", export_root="/")
    assert not hasattr(req, "export_root")


@pytest.mark.parametrize("via", ["arg", "env"])
def test_same_host_write_by_dns_name_needs_a_trusted_host(
    tmp_path: Path, export_factory: ExportFactory, monkeypatch: pytest.MonkeyPatch, via: str
) -> None:
    """cortex refuses a same-host write by bare DNS name (rebinding) unless the host is trusted:
    /docs reached as http://morpheus:8103 can only drive POST /config with FORGE_TRUSTED_HOSTS=morpheus."""
    export = export_factory(n=5)
    req = {"json": {"export_dir": str(export), "trainer": "kohya", "dry_run": True}}
    headers = {"Origin": "http://morpheus:8103", "Host": "morpheus:8103"}
    with TestClient(create_app(host="127.0.0.1", export_root=str(tmp_path))) as c:
        assert c.post("/config", headers=headers, **req).status_code == 403
    if via == "env":
        monkeypatch.setenv("FORGE_TRUSTED_HOSTS", " morpheus ,")
        app = create_app(host="127.0.0.1", export_root=str(tmp_path))
    else:
        app = create_app(host="127.0.0.1", export_root=str(tmp_path), trusted_hosts=["morpheus"])
    with TestClient(app) as c:
        assert c.post("/config", headers=headers, **req).status_code == 200


def test_a_writing_config_touches_the_export_root_off_the_event_loop(
    client: TestClient, export_factory: ExportFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The root may be a slow mount: a stat on the loop stalls /health and every run stream."""
    export = export_factory(n=3)
    on_loop: list[bool] = []
    real = app_module.safe_join

    def safe_join(*args: object, **kwargs: object) -> Path:
        try:
            asyncio.get_running_loop()
            on_loop.append(True)
        except RuntimeError:
            on_loop.append(False)
        return real(*args, **kwargs)

    monkeypatch.setattr(app_module, "safe_join", safe_join)
    resp = client.post("/config", json={"export_dir": str(export), "trainer": "kohya"})
    assert resp.status_code == 200
    assert on_loop == [False]  # resolved once, in a worker thread


def test_a_dangling_caption_symlink_is_not_written_through(tmp_path: Path, export_factory: ExportFactory) -> None:
    """The export's contents are untrusted: a .txt link in it must not let /config create a file outside it."""
    root = tmp_path / "root"
    export = export_factory(n=2, source_captions=2, name="root/exp")
    outside = tmp_path / "outside.txt"
    (export / "img_000.txt").symlink_to(outside)
    # The factory writes the sources beside the root, so fence at tmp_path: only the link is under test.
    with TestClient(create_app(host="127.0.0.1", export_root=str(tmp_path))) as client:
        resp = client.post("/config", json={"export_dir": str(root / "exp"), "trainer": "kohya"})
    assert resp.status_code == 200, resp.text
    assert not outside.exists()
    assert (export / "img_000.txt").is_symlink()
    assert resp.json()["captions_collected"] == 1  # the other image still gets its caption
    assert (export / "img_001.txt").read_text(encoding="utf-8") == "source caption 1"


@pytest.mark.parametrize("trainer", ["diffusers", "kohya", "onetrainer"])
@pytest.mark.parametrize("link", ["forge", "forge/{trainer}", "metadata.jsonl"])
def test_config_does_not_write_through_a_symlink_out_of_the_root(
    tmp_path: Path, export_factory: ExportFactory, trainer: str, link: str
) -> None:
    """The export's contents are untrusted: a link in it must not aim /config's writes at the rest of the host."""
    export = export_factory(n=2, captions=2, name="root/exp")
    outside = tmp_path / "outside"
    outside.mkdir()
    planted = export / link.format(trainer=trainer)
    planted.parent.mkdir(exist_ok=True)
    if link == "metadata.jsonl":
        (outside / "victim").write_text("precious", encoding="utf-8")
        planted.symlink_to(outside / "victim")
    else:
        planted.symlink_to(outside)
    before = {p: p.read_bytes() for p in outside.rglob("*") if p.is_file()}
    with TestClient(create_app(host="127.0.0.1", export_root=str(tmp_path / "root"))) as client:
        resp = client.post("/config", json={"export_dir": str(export), "trainer": trainer})
    assert {p: p.read_bytes() for p in outside.rglob("*") if p.is_file()} == before
    if link == "metadata.jsonl" and trainer != "diffusers":  # the others never write that file
        assert resp.status_code == 200, resp.text
        return
    assert resp.status_code == 400
    assert "outside the export root" in resp.json()["detail"] and str(outside) not in resp.text
    assert not list(export.rglob("train.sh"))  # refused before the first write


@pytest.mark.parametrize("target", ["outside", "root/configs"])
def test_a_dry_run_warns_when_the_real_write_would_be_refused(
    tmp_path: Path, export_factory: ExportFactory, target: str
) -> None:
    export = export_factory(n=2, captions=2, name="root/exp")
    linked = tmp_path / target
    linked.mkdir()
    (export / "forge").symlink_to(linked)
    body = {"export_dir": str(export), "trainer": "kohya"}
    with TestClient(create_app(host="127.0.0.1", export_root=str(tmp_path / "root"))) as client:
        dry = client.post("/config", json={**body, "dry_run": True})
        real = client.post("/config", json=body)
    assert dry.status_code == 200, dry.text
    warned = [w for w in dry.json()["warnings"] if "would be refused" in w]
    assert bool(warned) == (real.status_code == 400) == (target == "outside")
    assert str(linked) not in dry.text


def test_config_writes_through_a_symlink_that_stays_in_the_root(tmp_path: Path, export_factory: ExportFactory) -> None:
    export = export_factory(n=2, captions=2, name="root/exp")
    configs = tmp_path / "root" / "configs"
    configs.mkdir()
    (export / "forge").symlink_to(configs)
    with TestClient(create_app(host="127.0.0.1", export_root=str(tmp_path / "root"))) as client:
        assert client.post("/config", json={"export_dir": str(export), "trainer": "diffusers"}).status_code == 200
    assert (configs / "diffusers" / "train.sh").is_file()


@pytest.mark.parametrize("dry_run", [True, False])
def test_config_does_not_return_a_file_linked_from_outside_the_root(
    tmp_path: Path, export_factory: ExportFactory, dry_run: bool
) -> None:
    """diffusers inlines each .txt into metadata.jsonl, which the answer carries."""
    export = export_factory(n=3, captions=1, name="root/exp")
    (tmp_path / "secret").write_text("hunter2", encoding="utf-8")
    (tmp_path / "root" / "shared.txt").write_text("a shared caption", encoding="utf-8")
    (export / "img_001.txt").symlink_to(tmp_path / "secret")
    (export / "img_002.txt").symlink_to(tmp_path / "root" / "shared.txt")
    with TestClient(create_app(host="127.0.0.1", export_root=str(tmp_path / "root"))) as client:
        resp = client.post("/config", json={"export_dir": str(export), "trainer": "diffusers", "dry_run": dry_run})
    assert resp.status_code == 200, resp.text
    assert "hunter2" not in resp.text
    assert "caption 0" in resp.text and "a shared caption" in resp.text
    assert any(w.startswith("1 caption(s) ignored") for w in resp.json()["warnings"])


@pytest.mark.parametrize("route", ["/config", "/inspect"])
@pytest.mark.parametrize("inside", [True, False])
def test_a_manifest_linked_from_outside_the_root_is_refused(
    tmp_path: Path, export_factory: ExportFactory, route: str, inside: bool
) -> None:
    """Its target profile and paths come back in the answer, so it is as fenced as a caption."""
    export = export_factory(n=2, captions=2, name="root/exp")
    manifest = tmp_path / ("root/shared.jsonl" if inside else "private.jsonl")
    row = {"manifest_version": "1.0", "rel_path": "img_000.png", "abs_path": "/x/img_000.png"}
    row["target_profile"] = {"checkpoint": "/hunter2.safetensors"}
    manifest.write_text(json.dumps(row) + "\n", encoding="utf-8")
    (export / "manifest.jsonl").unlink()
    (export / "manifest.jsonl").symlink_to(manifest)
    body = {"export_dir": str(export)}
    if route == "/config":
        body |= {"trainer": "kohya", "dry_run": True}
    with TestClient(create_app(host="127.0.0.1", export_root=str(tmp_path / "root"))) as client:
        resp = client.post(route, json=body)
    assert resp.status_code == (200 if inside else 400), resp.text
    assert ("hunter2" in resp.text) is inside
    if not inside:
        assert "outside the export root" in resp.json()["detail"] and str(manifest) not in resp.text


def test_the_cli_follows_links_out_of_the_export(tmp_path: Path, export_factory: ExportFactory) -> None:
    """No fence on the operator's own shell: a forge/ kept elsewhere on purpose works."""
    from argus_forge.core import forge_config
    from argus_forge.models import ForgeRequest

    export = export_factory(n=2, captions=2)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (export / "forge").symlink_to(elsewhere)
    forge_config(ForgeRequest(export_dir=str(export), trainer="diffusers"))
    assert (elsewhere / "diffusers" / "train.sh").is_file()


_READS = ("/health", "/trainers", "/runs", "/run/x", "/run/x/lora", "/run/x/stream", "/openapi.json")


def test_a_rebound_host_reads_nothing(tmp_path: Path) -> None:
    """A page on a DNS name rebound to forge carries that name as Host: every read is refused, not only writes."""
    app = create_app(host="127.0.0.1", export_root=str(tmp_path), cors=True, trusted_hosts=["listed.example"])
    with TestClient(app) as client:
        for host in ("evil.example:8103", "forge.evil.example", ""):
            for path in _READS:
                resp = client.get(path, headers={"Host": host, "Origin": "http://localhost:3000"})
                assert (resp.status_code, resp.json()) == (403, {"detail": "untrusted Host"}), (host, path)
                # CORS stays outermost, so the studio can read why it was refused.
                assert resp.headers["access-control-allow-origin"] == "http://localhost:3000"
        for host in ("127.0.0.1:1", "[::1]:1", "localhost", "forge", "argus-forge:1", "listed.example"):
            assert client.get("/health", headers={"Host": host}).status_code == 200, host
        # Reached by its own name, but a page served from it is not trusted to write.
        same = {"Host": "forge:8103", "Origin": "http://forge:8103"}
        assert "cross-site" in client.post("/config", json={}, headers=same).json()["detail"]
