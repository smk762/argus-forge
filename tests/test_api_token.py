"""The service token (argus-cortex ADR-0012, forge ADR-0011).

Every request but a read needs ``Authorization: Bearer $ARGUS_FORGE_API_TOKEN``.
Unset, a server bound off loopback refuses those requests with 503 and one bound
on loopback runs open; set, it is required on loopback too. Demo-safe mode and
the cross-site guard still answer first.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest
from conftest import ExportFactory
from fastapi.routing import APIRoute
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from argus_forge.cli import app as cli_app
from argus_forge.models import API_TOKEN_ENV, RunRequest
from argus_forge.runner import child_env
from argus_forge.server import create_app

# Made up: a real token exported in the shell must never be what a failed assert prints.
TOKEN = "forge-test-token-not-real"
READS = {"GET", "HEAD", "OPTIONS"}
PAST_THE_TOKEN = {200, 202, 400, 404, 409, 422}


def _client(tmp_path: Path, host: str, **kwargs: object) -> TestClient:
    return TestClient(create_app(export_root=str(tmp_path), host=host, **kwargs))


@pytest.fixture
def lan(tmp_path: Path) -> Iterator[TestClient]:
    with _client(tmp_path, "0.0.0.0") as c:
        yield c


@pytest.fixture
def loopback(tmp_path: Path) -> Iterator[TestClient]:
    with _client(tmp_path, "127.0.0.1") as c:
        yield c


def _write_routes() -> list[tuple[str, str]]:
    """Every (method, path) the app serves that is not a read, path parameters filled in."""
    routes = []
    for route in create_app().routes:
        if isinstance(route, APIRoute):
            path = route.path.replace("{run_id}", "no-such-run")
            routes.extend((m, path) for m in sorted(route.methods - READS))
    return routes


def test_there_are_write_routes_to_check() -> None:
    assert {("POST", "/inspect"), ("POST", "/config"), ("POST", "/run"), ("POST", "/run/no-such-run/cancel")} <= set(
        _write_routes()
    )


@pytest.mark.parametrize(("method", "path"), _write_routes())
def test_every_write_route_is_503_off_loopback_without_a_token(lan: TestClient, method: str, path: str) -> None:
    resp = lan.request(method, path, json={})
    assert resp.status_code == 503
    assert API_TOKEN_ENV in resp.json()["detail"]


@pytest.mark.parametrize(("method", "path"), _write_routes())
def test_every_write_route_is_401_without_the_right_token(
    monkeypatch: pytest.MonkeyPatch, lan: TestClient, method: str, path: str
) -> None:
    monkeypatch.setenv(API_TOKEN_ENV, TOKEN)
    assert lan.request(method, path, json={}).status_code == 401
    wrong = lan.request(method, path, json={}, headers={"Authorization": "Bearer wrong"})
    assert wrong.status_code == 401
    assert wrong.headers["www-authenticate"] == "Bearer"


@pytest.mark.parametrize(("method", "path"), _write_routes())
def test_every_write_route_passes_with_the_token(
    monkeypatch: pytest.MonkeyPatch, lan: TestClient, method: str, path: str
) -> None:
    monkeypatch.setenv(API_TOKEN_ENV, TOKEN)
    resp = lan.request(method, path, json={}, headers={"Authorization": f"Bearer {TOKEN}"})
    assert resp.status_code in PAST_THE_TOKEN  # the handler's own answer, not the token's


def test_a_write_with_the_token_does_its_work(
    monkeypatch: pytest.MonkeyPatch, lan: TestClient, export_factory: ExportFactory
) -> None:
    monkeypatch.setenv(API_TOKEN_ENV, TOKEN)
    export = export_factory(n=3)
    resp = lan.post("/inspect", json={"export_dir": str(export)}, headers={"Authorization": f"Bearer {TOKEN}"})
    assert resp.status_code == 200
    assert resp.json()["image_count"] == 3


@pytest.mark.parametrize("path", ["/health", "/trainers", "/runs", "/openapi.json"])
def test_reads_stay_open_without_a_token(lan: TestClient, path: str) -> None:
    assert lan.get(path).status_code == 200


def test_loopback_runs_open_without_a_token(loopback: TestClient, export_factory: ExportFactory) -> None:
    """A local trainer on loopback keeps working with no setup."""
    export = export_factory(n=2)
    assert loopback.post("/inspect", json={"export_dir": str(export)}).status_code == 200
    assert loopback.get("/health").json()["api_token_required"] is False


@pytest.mark.parametrize("path", ["/run", "/config", "/inspect"])
def test_create_app_without_a_host_is_closed(tmp_path: Path, path: str) -> None:
    """An embedder or a direct uvicorn can't tell forge its bind, so the token is required: cortex's default."""
    with TestClient(create_app(export_root=str(tmp_path))) as c:
        resp = c.post(path, json={})
        assert resp.status_code == 503
        assert API_TOKEN_ENV in resp.json()["detail"]
        assert c.get("/health").json()["api_token_required"] is True


def test_a_set_token_is_required_on_loopback_too(
    monkeypatch: pytest.MonkeyPatch, loopback: TestClient, export_factory: ExportFactory
) -> None:
    """A same-host proxy makes every caller look loopback: setting the token closes it."""
    monkeypatch.setenv(API_TOKEN_ENV, TOKEN)
    export = export_factory(n=1)
    assert loopback.post("/inspect", json={"export_dir": str(export)}).status_code == 401
    assert loopback.get("/health").json()["api_token_required"] is True


def test_health_reports_the_token_off_loopback(lan: TestClient) -> None:
    assert lan.get("/health").json()["api_token_required"] is True


def test_readonly_still_refuses_run_with_the_token(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """The token is a layer on demo-safe mode, not a way past it."""
    monkeypatch.setenv(API_TOKEN_ENV, TOKEN)
    with _client(tmp_path, "0.0.0.0", allow_run=False) as c:
        resp = c.post("/run", json={}, headers={"Authorization": f"Bearer {TOKEN}"})
    assert resp.status_code == 403
    assert "training is disabled" in resp.json()["detail"]


def test_cross_site_write_is_refused_with_the_token(monkeypatch: pytest.MonkeyPatch, lan: TestClient) -> None:
    monkeypatch.setenv(API_TOKEN_ENV, TOKEN)
    resp = lan.post(
        "/inspect",
        json={},
        headers={"Authorization": f"Bearer {TOKEN}", "Origin": "https://evil.example"},
    )
    assert resp.status_code == 403


def test_the_trainer_never_sees_the_token(monkeypatch: pytest.MonkeyPatch) -> None:
    """A trainer runs third-party code: it must not be able to call forge's own API."""
    monkeypatch.setenv(API_TOKEN_ENV, TOKEN)
    env = child_env(RunRequest(export_dir="/x", trainer="kohya"))
    assert "PATH" in env  # a real environment, not an empty one that holds nothing at all
    assert API_TOKEN_ENV not in env
    assert not any(TOKEN in value for value in env.values())


def _serve(monkeypatch: pytest.MonkeyPatch, argv: list[str]) -> tuple[dict, str]:
    captured: dict = {}
    monkeypatch.setattr("argus_forge.server.create_app", lambda **kw: captured.update(kw) or object())
    monkeypatch.setattr("uvicorn.run", lambda *_, **__: None)
    result = CliRunner().invoke(cli_app, ["serve", *argv])
    assert result.exit_code == 0, result.output
    return captured, result.output


def test_serve_hands_create_app_the_bind_address(monkeypatch: pytest.MonkeyPatch) -> None:
    assert _serve(monkeypatch, [])[0]["host"] == "127.0.0.1"
    assert _serve(monkeypatch, ["--host", "0.0.0.0"])[0]["host"] == "0.0.0.0"


def test_serve_warns_off_loopback_without_a_token(monkeypatch: pytest.MonkeyPatch) -> None:
    assert API_TOKEN_ENV in _serve(monkeypatch, ["--host", "0.0.0.0"])[1]
    assert API_TOKEN_ENV not in _serve(monkeypatch, [])[1]
    monkeypatch.setenv(API_TOKEN_ENV, TOKEN)
    assert API_TOKEN_ENV not in _serve(monkeypatch, ["--host", "0.0.0.0"])[1]
