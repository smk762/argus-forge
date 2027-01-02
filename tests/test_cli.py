from __future__ import annotations

import contextlib
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest
from argus_cortex.taxonomy import SPEECH_CATEGORIES, TARGET_CATEGORIES, TargetProfile
from conftest import ExportFactory, forge_stub
from pydantic import ValidationError
from typer.testing import CliRunner

from argus_forge.cli import _run_exit_status, app
from argus_forge.models import ARGUS_ROOT_ENV, CORS_ORIGINS_ENV, READONLY_ENV

runner = CliRunner()


def test_trainers_lists_all() -> None:
    result = runner.invoke(app, ["trainers"])
    assert result.exit_code == 0
    for trainer in ("kohya", "onetrainer", "diffusers"):
        assert trainer in result.output


def test_inspect(export_factory: ExportFactory) -> None:
    export = export_factory(n=27, captions=3)
    result = runner.invoke(app, ["inspect", str(export)])
    assert result.exit_code == 0
    assert "27 (3 captioned)" in result.output
    assert "manifest: v2.0" in result.output


def test_inspect_json(export_factory: ExportFactory) -> None:
    export = export_factory(n=5)
    result = runner.invoke(app, ["inspect", str(export), "--json"])
    assert result.exit_code == 0
    assert json.loads(result.output)["image_count"] == 5


def test_config_dry_run(export_factory: ExportFactory) -> None:
    export = export_factory(n=10)
    result = runner.invoke(app, ["config", str(export), "--trainer", "kohya", "--dry-run"])
    assert result.exit_code == 0
    assert "dataset.toml" in result.output
    assert not (export / "forge").exists()


def test_config_writes_and_reports(export_factory: ExportFactory) -> None:
    export = export_factory(n=10)
    result = runner.invoke(app, ["config", str(export), "--trainer", "kohya", "--trigger", "zxq"])
    assert result.exit_code == 0
    assert "wrote" in result.output
    assert (export / "forge/kohya/train.sh").exists()


def test_config_missing_dir_fails(tmp_path: Path) -> None:
    result = runner.invoke(app, ["config", str(tmp_path / "missing")])
    assert result.exit_code == 1
    assert "Error:" in result.output


def test_config_bad_trainer_fails(export_factory: ExportFactory) -> None:
    export = export_factory(n=3)
    result = runner.invoke(app, ["config", str(export), "--trainer", "nope"])
    assert result.exit_code == 1


def test_run_streams_output_and_exit_code(tmp_path: Path) -> None:
    export = forge_stub(tmp_path, "kohya", "echo training...\n")
    result = runner.invoke(app, ["run", str(export), "--trainer", "kohya"])
    assert result.exit_code == 0
    assert "training..." in result.output
    assert "finished (exit 0)" in result.output


def test_run_propagates_trainer_exit_code(tmp_path: Path) -> None:
    export = forge_stub(tmp_path, "kohya", "exit 5\n")
    result = runner.invoke(app, ["run", str(export), "--trainer", "kohya"])
    assert result.exit_code == 5


def test_run_dry_run_prints_command_without_executing(tmp_path: Path) -> None:
    sentinel = tmp_path / "ran"
    export = forge_stub(tmp_path, "kohya", f'touch "{sentinel}"\n')
    result = runner.invoke(app, ["run", str(export), "--trainer", "kohya", "--dry-run"])
    assert result.exit_code == 0
    assert "dry run" in result.output
    assert not sentinel.exists()


def test_run_missing_config_errors(tmp_path: Path) -> None:
    export = tmp_path / "exp"
    export.mkdir()
    result = runner.invoke(app, ["run", str(export), "--trainer", "kohya"])
    assert result.exit_code == 1
    assert "no forged config" in result.output


def test_run_bad_trainer_is_clean_error_not_traceback(tmp_path: Path) -> None:
    """An unknown --trainer must fail like `config` does (exit 1 + Error line),
    not leak an uncaught pydantic ValidationError traceback."""
    result = runner.invoke(app, ["run", str(tmp_path), "--trainer", "nope"])
    assert result.exit_code == 1
    assert "Error:" in result.output
    assert result.exception is None or isinstance(result.exception, SystemExit)


def test_run_signal_death_reports_128_plus_n(tmp_path: Path) -> None:
    """A trainer killed by a signal exits 128+N (SIGTERM -> 143), per shell
    convention, not a modulo-256 mangling of the negative return code."""
    export = forge_stub(tmp_path, "kohya", "kill -TERM $$\n")
    result = runner.invoke(app, ["run", str(export), "--trainer", "kohya"])
    assert result.exit_code == 143


def test_run_json_streams_ndjson_events(tmp_path: Path) -> None:
    export = forge_stub(tmp_path, "kohya", "echo hi\n")
    result = runner.invoke(app, ["run", str(export), "--trainer", "kohya", "--json"])
    assert result.exit_code == 0
    types = [json.loads(line)["type"] for line in result.output.splitlines() if line.strip().startswith("{")]
    assert types[0] == "start" and types[-1] == "exit"


@pytest.mark.parametrize("key", ["SD_SCRIPTS_DIR", "DIFFUSERS_SCRIPT", "HF_HOME"])
def test_run_env_flag_still_points_at_a_trainer_checkout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, key: str
) -> None:
    """POST /run refuses these keys, but the CLI is the user's own shell: --env sets them for the run."""
    monkeypatch.setenv(key, "/from/the/shell")  # also restores the variable after the CLI sets it
    export = forge_stub(tmp_path, "kohya", f'echo "at=${key} gpu=$CUDA_VISIBLE_DEVICES"\n')
    args = ["run", str(export), "--trainer", "kohya", "--env", f"{key}=/my/checkout", "--env", "CUDA_VISIBLE_DEVICES=7"]
    result = runner.invoke(app, args)
    assert result.exit_code == 0, result.output
    assert "at=/my/checkout gpu=7" in result.output


def test_run_pass_env_hands_the_trainer_a_named_shell_variable(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MY_TRAINER_FLAG", "on")
    export = forge_stub(tmp_path, "kohya", 'echo "flag=${MY_TRAINER_FLAG:-unset}"\n')
    args = ["run", str(export), "--trainer", "kohya"]
    assert "flag=unset" in runner.invoke(app, args).output
    result = runner.invoke(app, [*args, "--pass-env", "MY_TRAINER_FLAG"])
    assert result.exit_code == 0, result.output
    assert "flag=on" in result.output


@pytest.mark.parametrize(
    ("name", "expected_reason"),
    [
        ("ARGUS_ADMIN_TOKEN", "suite's own credentials"),
        ("FORGE_TEST_NOT_SET", "not set in this shell"),
    ],
)
def test_run_pass_env_refuses_a_suite_secret_or_an_unset_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str, expected_reason: str
) -> None:
    monkeypatch.setenv("ARGUS_ADMIN_TOKEN", "s3cret")
    monkeypatch.delenv("FORGE_TEST_NOT_SET", raising=False)
    export = forge_stub(tmp_path, "kohya", "echo ran\n")
    result = runner.invoke(app, ["run", str(export), "--trainer", "kohya", "--pass-env", name])
    assert result.exit_code == 1
    assert name in result.output and expected_reason in result.output and "ran\n" not in result.output


def test_run_exit_status_mapping() -> None:
    assert _run_exit_status(0, False) == 0
    assert _run_exit_status(3, False) == 3
    assert _run_exit_status(-9, False) == 137  # SIGKILL -> 128+9
    assert _run_exit_status(None, True) == 1  # errored, never exited
    assert _run_exit_status(None, False) == 0
    assert _run_exit_status(0, True) == 1  # error seen -> never report success


@pytest.mark.skipif(not hasattr(signal, "SIGTERM"), reason="POSIX SIGTERM required")
def test_run_sigterm_reaps_detached_trainer(tmp_path: Path) -> None:
    """SIGTERM to `argus-forge run` must unwind astream_run and reap the trainer process group."""
    pidfile = tmp_path / "trainer.pid"
    export = forge_stub(tmp_path, "kohya", f'echo $$ > "{pidfile}"\nexec sleep 60\n')
    proc = subprocess.Popen(
        [sys.executable, "-c", "from argus_forge.cli import app; app()", "run", str(export), "--trainer", "kohya"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    trainer_pid: int | None = None
    try:
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline:
            if pidfile.is_file() and (raw := pidfile.read_text(encoding="utf-8").strip()):
                trainer_pid = int(raw)
                break
            assert proc.poll() is None, f"CLI exited early: {proc.communicate()}"
            time.sleep(0.05)
        assert trainer_pid is not None, "trainer never wrote its pid"

        proc.send_signal(signal.SIGTERM)
        rc = proc.wait(timeout=10.0)
        assert rc == 128 + signal.SIGTERM

        with pytest.raises(ProcessLookupError):
            os.kill(trainer_pid, 0)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5.0)
        if trainer_pid is not None:
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.killpg(trainer_pid, signal.SIGKILL)


def test_schema_default_is_the_checkouts_file_from_any_cwd(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """`argus-forge schema --check` finds the committed schema when run outside the repo root."""
    monkeypatch.chdir(tmp_path)
    result = runner.invoke(app, ["schema", "--check"])
    assert result.exit_code == 0, result.output
    assert not (tmp_path / "schema").exists()


def test_schema_write_and_check(tmp_path: Path) -> None:
    out = tmp_path / "schema.json"
    assert runner.invoke(app, ["schema", "--output", str(out)]).exit_code == 0
    schema = json.loads(out.read_text())
    assert schema["title"] == "argus-forge wire contract"
    assert "ForgeResult" in schema["$defs"]
    env = schema["$defs"]["RunRequest"]["properties"]["env"]
    assert set(env["propertyNames"]["enum"]) == {
        "CUDA_VISIBLE_DEVICES",
        "HF_HUB_OFFLINE",
    }
    profile = schema["$defs"]["TargetProfile"]
    # Property-level default "sdxl" would fill a speech profile that omitted the key.
    assert "default" not in profile["properties"]["target_backend"]
    assert profile["then"]["properties"]["target_backend"]["default"] is None
    assert profile["else"]["properties"]["target_backend"]["default"] == "sdxl"
    # Each branch's defaults are what the server fills in for that modality.
    assert "default" not in profile["properties"]["target_category"]
    for branch, modality in (("then", "speech"), ("else", "image")):
        filled = TargetProfile(modality=modality)
        assert profile[branch]["properties"]["target_category"]["default"] == filled.target_category
    # The then-branch now enforces target_backend to be null or a known TTS family
    then_props = profile["then"]["properties"]["target_backend"]["anyOf"]
    then_types = [b.get("type") for b in then_props]
    assert "null" in then_types
    then_enum = [b.get("enum") for b in then_props if "enum" in b]
    assert ["qwen3-tts", "xtts-v2"] in then_enum
    # Each branch allows exactly the categories TargetProfile's validator accepts for that modality.
    for branch, modality in (("then", "speech"), ("else", "image")):
        accepted = []
        for category in (*TARGET_CATEGORIES, *SPEECH_CATEGORIES):
            with contextlib.suppress(ValidationError):
                TargetProfile(modality=modality, target_category=category)
                accepted.append(category)
        assert sorted(profile[branch]["properties"]["target_category"]["enum"]) == sorted(accepted)
    assert runner.invoke(app, ["schema", "--output", str(out), "--check"]).exit_code == 0
    config_sha256 = schema["$defs"]["RunState"]["properties"]["config_sha256"]
    assert "per-file" in config_sha256.get("description", "").lower()
    out.write_text("{}")
    assert runner.invoke(app, ["schema", "--output", str(out), "--check"]).exit_code == 1


# --- serve wiring: the flag/env seam between Typer and create_app ---


def _serve_kwargs(monkeypatch: pytest.MonkeyPatch, argv: list[str]) -> dict:
    """Invoke `serve` and capture the kwargs it hands create_app.

    The server tests call create_app directly, so without this the whole
    translation layer — flag precedence, env fallbacks, the warnings — is
    untested, which is exactly where its bugs live.
    """
    captured: dict = {}

    def fake_create_app(**kwargs: object) -> object:
        captured.update(kwargs)
        return object()

    monkeypatch.setattr("argus_forge.server.create_app", fake_create_app)
    monkeypatch.setattr("uvicorn.run", lambda *a, **k: None)
    result = runner.invoke(app, ["serve", *argv])
    assert result.exit_code == 0, result.output
    captured["_stderr"] = result.output
    return captured


def test_serve_passes_export_root(monkeypatch: pytest.MonkeyPatch) -> None:
    kwargs = _serve_kwargs(monkeypatch, ["--export-root", "/data/out"])
    assert kwargs["export_root"] == "/data/out"
    assert "No export root" not in kwargs["_stderr"]


def test_serve_warns_when_no_export_root(monkeypatch: pytest.MonkeyPatch) -> None:
    assert "No export root" in _serve_kwargs(monkeypatch, [])["_stderr"]


@pytest.mark.parametrize(("argv", "host"), [([], "127.0.0.1"), (["--host", "0.0.0.0"], "0.0.0.0")])
def test_serve_binds_loopback_unless_told_otherwise(
    monkeypatch: pytest.MonkeyPatch, argv: list[str], host: str
) -> None:
    """An enabled /run is unauthenticated code execution: every interface is an explicit opt-in."""
    bound: dict = {}
    monkeypatch.setattr("argus_forge.server.create_app", lambda **_: object())
    monkeypatch.setattr("uvicorn.run", lambda *_, **kw: bound.update(kw))
    result = runner.invoke(app, ["serve", *argv])
    assert result.exit_code == 0, result.output
    assert bound["host"] == host


def test_serve_token_warning_names_what_is_refused_and_what_stays_open(monkeypatch: pytest.MonkeyPatch) -> None:
    """The POST routes get the 503; the warning used to list them as the reads that don't."""
    warning = next(
        line for line in _serve_kwargs(monkeypatch, ["--host", "0.0.0.0"])["_stderr"].splitlines() if "503" in line
    )
    refused, open_ = warning.split("503")
    assert all(route in refused for route in ("/inspect", "/config", "/run")) and "read" not in refused.lower()
    assert "Reads" in open_ and not any(route in open_ for route in ("/inspect", "/config"))
    assert "503" not in _serve_kwargs(monkeypatch, [])["_stderr"]  # loopback is open without a token


def test_serve_export_root_env_silences_the_warning(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(ARGUS_ROOT_ENV, "/data/out")
    assert "No export root" not in _serve_kwargs(monkeypatch, [])["_stderr"]


def test_serve_cors_flags_are_forwarded(monkeypatch: pytest.MonkeyPatch) -> None:
    kwargs = _serve_kwargs(monkeypatch, ["--cors", "--cors-origin", "https://a.example", "--cors-any"])
    assert kwargs["cors"] is True
    assert kwargs["cors_origins"] == ["https://a.example"]
    assert kwargs["cors_allow_any"] is True


def test_serve_cors_warning_respects_the_env_var(monkeypatch: pytest.MonkeyPatch) -> None:
    """The warning must describe the app that actually gets built: with
    FORGE_CORS_ORIGINS set, create_app enables CORS, so claiming it is disabled
    sends the operator to debug a working config."""
    assert "CORS is disabled" in _serve_kwargs(monkeypatch, [])["_stderr"]
    monkeypatch.setenv(CORS_ORIGINS_ENV, "https://a.example")
    assert "CORS is disabled" not in _serve_kwargs(monkeypatch, [])["_stderr"]


def test_serve_no_run_flag(monkeypatch: pytest.MonkeyPatch) -> None:
    kwargs = _serve_kwargs(monkeypatch, ["--no-run"])
    assert kwargs["allow_run"] is False
    assert "Demo-safe mode" in kwargs["_stderr"]


def test_serve_readonly_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(READONLY_ENV, "1")
    assert _serve_kwargs(monkeypatch, [])["allow_run"] is False


def test_serve_readonly_env_off(monkeypatch: pytest.MonkeyPatch) -> None:
    """Both the image and the compose file default this to 1, so 0 is the
    explicit opt-out an operator sets once a trainer is mounted."""
    monkeypatch.setenv(READONLY_ENV, "0")
    assert _serve_kwargs(monkeypatch, [])["allow_run"] is True


def test_serve_fails_safe_on_a_typoed_readonly_value(monkeypatch: pytest.MonkeyPatch) -> None:
    """A mistyped protection flag must warn and keep the guard ON, not exit
    non-zero (under compose's `restart: unless-stopped` a hard exit is a crash
    loop) and not silently enable writes on an assumed-public host."""
    monkeypatch.setenv(READONLY_ENV, "enabled")
    kwargs = _serve_kwargs(monkeypatch, [])
    assert kwargs["allow_run"] is False
    assert "Demo-safe mode" in kwargs["_stderr"]


def test_run_json_exit_code_reflects_the_trainer(tmp_path: Path) -> None:
    """--json must not swallow the outcome: a failing trainer exits non-zero."""
    export = forge_stub(tmp_path, "kohya", "exit 5\n")
    result = runner.invoke(app, ["run", str(export), "--trainer", "kohya", "--json"])
    assert result.exit_code == 5


def test_run_json_signal_death_reports_128_plus_n(tmp_path: Path) -> None:
    export = forge_stub(tmp_path, "kohya", "kill -TERM $$\n")
    result = runner.invoke(app, ["run", str(export), "--trainer", "kohya", "--json"])
    assert result.exit_code == 143


def test_logs_never_reach_stdout_in_json_mode(tmp_path: Path) -> None:
    """Even with --verbose, logs go to stderr: every stdout line is an NDJSON event."""
    export = forge_stub(tmp_path, "kohya", "echo hi\n")
    result = runner.invoke(app, ["--verbose", "run", str(export), "--trainer", "kohya", "--json"])
    assert result.exit_code == 0
    lines = [line for line in result.stdout.splitlines() if line.strip()]
    assert lines
    for line in lines:
        json.loads(line)
    assert "run_start" in result.stderr


@pytest.mark.parametrize("flag", [["--repeats", "0"], ["--epochs", "-1"], ["--unet-lr", "0"]])
def test_config_bad_override_is_clean_error_not_traceback(export_factory: ExportFactory, flag: list[str]) -> None:
    export = export_factory(n=3)
    result = runner.invoke(app, ["config", str(export), "--dry-run", *flag])
    assert result.exit_code == 1
    assert "Error:" in result.output
    assert result.exception is None or isinstance(result.exception, SystemExit)
