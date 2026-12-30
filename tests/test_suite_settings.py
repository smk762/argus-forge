"""The suite settings file (argus_cortex.settings) and the suite's /health contract.

Forge reads shared settings through cortex but never copies the suite file into
``os.environ``: the trainer inherits part of the server's environment, and the file is
where the suite's tokens live.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

import pytest
from argus_cortex import settings
from argus_cortex.service import ServiceHealth
from fastapi.testclient import TestClient

from argus_forge import gpu
from argus_forge.models import READONLY_ENV, RunRequest
from argus_forge.runner import child_env
from argus_forge.server.app import _suite_file_readonly_unparsed, create_app, env_readonly

SRC = Path(__file__).resolve().parent.parent / "src" / "argus_forge"
REPO = SRC.parent.parent

# Made-up names and values: a real variable may be exported in the shell.
FAKE_TOKEN = "not-a-real-token"


def _suite_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, text: str) -> Path:
    path = tmp_path / "suite.env"
    path.write_text(text, encoding="utf-8")
    path.chmod(0o600)
    monkeypatch.setenv("ARGUS_ENV_FILE", str(path))
    return path


def test_health_is_service_health_and_keeps_forges_fields(tmp_path: Path) -> None:
    with TestClient(create_app(host="127.0.0.1", export_root=str(tmp_path))) as client:
        resp = client.get("/health")
        assert resp.status_code == 200
        body = resp.json()
        health = ServiceHealth.model_validate(body)
        assert (health.service, health.status, health.read_only) == ("argus-forge", "ok", False)
        assert health.capability_names == ("training",)
        from argus_forge import __version__

        assert body["version"] == __version__
        # Forge's own fields, as clients read them.
        assert body["export_root"] == str(tmp_path.resolve())
        assert body["training"] == "enabled"
        assert client.get("/health?checks=0").status_code == 200


def test_readonly_health_says_so_in_both_forms(tmp_path: Path) -> None:
    with TestClient(create_app(host="127.0.0.1", export_root=str(tmp_path), allow_run=False)) as client:
        body = client.get("/health").json()
        health = ServiceHealth.model_validate(body)
        assert health.read_only is True
        assert health.capability_names == ()
        assert body["training"] == "disabled"
        assert body["status"] == "ok"


def test_trainer_gets_nothing_from_the_suite_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The broker token in the suite file reaches cortex's coordinator but never the trainer's environment."""
    _suite_file(
        tmp_path,
        monkeypatch,
        f"ARGUS_GPU_BROKER_TOKEN={FAKE_TOKEN}\nFORGE_TEST_SUITE_ONLY={FAKE_TOKEN}\nHF_TOKEN={FAKE_TOKEN}\n",
    )
    monkeypatch.delenv("HF_TOKEN", raising=False)
    assert settings.get("ARGUS_GPU_BROKER_TOKEN") == FAKE_TOKEN  # the file is read by this process
    create_app(host="127.0.0.1", export_root=str(tmp_path))  # building the app must not export the file either
    env = child_env(RunRequest(export_dir=str(tmp_path), trainer="kohya"))
    assert "ARGUS_GPU_BROKER_TOKEN" not in env
    assert "FORGE_TEST_SUITE_ONLY" not in env
    assert "HF_TOKEN" not in env
    assert FAKE_TOKEN not in env.values()


def test_forge_never_applies_the_suite_file_to_the_environment() -> None:
    """``settings.apply()`` copies every suite-file value, tokens included, into ``os.environ``, from which the
    trainer inherits what :func:`~argus_forge.runner.is_trainer_env` lists (``HF_TOKEN`` among it). Forge must not call it."""
    offenders = []
    for path in sorted(SRC.rglob("*.py")):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Attribute) and node.attr == "apply":
                offenders.append(f"{path.relative_to(SRC.parent)}:{node.lineno}")
            if isinstance(node, ast.ImportFrom) and any(a.name == "apply" for a in node.names):
                offenders.append(f"{path.relative_to(SRC.parent)}:{node.lineno}")
    assert not offenders, "forge calls an apply(): the suite file must never reach os.environ\n" + "\n".join(offenders)


@pytest.mark.parametrize(("value", "readonly"), [("1", True), ("y", True), ("enabled", True), ("0", False)])
def test_readonly_typo_in_the_suite_file_fails_safe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, value: str, readonly: bool
) -> None:
    """A set-but-unrecognised ``ARGUS_FORGE_READONLY`` keeps the guard on wherever it was set."""
    _suite_file(tmp_path, monkeypatch, f"{READONLY_ENV}={value}\n")
    assert env_readonly() is readonly


@pytest.mark.parametrize(
    "line", [f'{READONLY_ENV}="1', f"{READONLY_ENV}='0", f'export {READONLY_ENV}="0" trailing', f'{READONLY_ENV}="1"x']
)
def test_an_unparseable_readonly_line_in_the_suite_file_fails_safe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, line: str
) -> None:
    """A line cortex skips (no closing quote, text after it) must not read as unset and allow runs."""
    _suite_file(tmp_path, monkeypatch, f"OTHER=1\n{line}\n")
    assert env_readonly() is True
    monkeypatch.setenv(READONLY_ENV, "0")  # the environment still wins
    assert env_readonly() is False


def test_an_unparseable_readonly_line_is_found_after_a_form_feed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """parse_env does not split on \\x0b/\\x0c; using str.splitlines() would pick the wrong line."""
    _suite_file(tmp_path, monkeypatch, f'OTHER=1\x0cIGNORED=1\n{READONLY_ENV}="1\n')
    assert _suite_file_readonly_unparsed() is True
    assert env_readonly() is True


def test_an_unparseable_unrelated_line_leaves_readonly_alone(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _suite_file(tmp_path, monkeypatch, f'ARGUS_GPU_BROKER_URL="http://x\n{READONLY_ENV}_EXTRA="1\n')
    assert env_readonly() is False


def test_the_environment_wins_over_the_suite_file_for_readonly(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _suite_file(tmp_path, monkeypatch, f"{READONLY_ENV}=0\n")
    monkeypatch.setenv(READONLY_ENV, "1")
    assert env_readonly() is True


def test_gpu_device_is_read_through_the_suite_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    class _Lease:
        device = None

    _suite_file(tmp_path, monkeypatch, f"{gpu.DEVICE_ENV}=1\n")
    assert gpu._device(_Lease()) == 1  # type: ignore[arg-type]
    monkeypatch.setenv(gpu.DEVICE_ENV, "2")
    assert gpu._device(_Lease()) == 2  # type: ignore[arg-type]


def test_no_compose_file_mounts_the_suite_file() -> None:
    """The trainer runs in forge's container as the same user, so a mounted suite file would put the suite's
    tokens where trainer code can read them, whatever the environment filter does. No compose file mounts one, nor
    the /etc/argus directory that holds it."""
    files = sorted({*REPO.glob("*compose*.y*ml"), *REPO.glob("compose/**/*.y*ml"), *REPO.glob("deploy/**/*.y*ml")})
    assert any(f.name == "docker-compose.yaml" for f in files), "the compose scan is broken"
    offenders = []
    for path in files:
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            code = line.split("#", 1)[0]
            # /etc/argus is the directory cortex ADR-0009 mounts to hand containers the file.
            if re.search(r"suite\.env\b|ARGUS_SUITE_ENV|ARGUS_ENV_FILE|/etc/argus\b", code):
                offenders.append(f"{path.name}:{number}")
    assert not offenders, "a compose file gives the container the suite settings file:\n" + "\n".join(offenders)


@pytest.mark.parametrize("separator", ["\\x0c", "\\x0b", "\\x1c", "\\x85", "\\u2028"])
def test_a_line_break_parse_env_ignores_does_not_hide_a_bad_readonly_line(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, separator: str
) -> None:
    """A NUL makes cortex skip the line, so the flag reads as unset: the line must still be found."""
    _suite_file(tmp_path, monkeypatch, f"# a{separator.encode().decode('unicode_escape')}b\n{READONLY_ENV}=1\x00\n")
    assert env_readonly() is True
