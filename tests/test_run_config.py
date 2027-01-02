"""A run reports the sha256 of the config it launched, and trains from copies of those files (#95)."""

from __future__ import annotations

import asyncio
import hashlib
import os
import subprocess
import time
from pathlib import Path

import pytest
from conftest import ExportFactory, forge_stub, trust_stub
from fastapi.testclient import TestClient

from argus_forge.core import forge_config
from argus_forge.manifest import FORGE_DIR_NAME
from argus_forge.models import ForgeError, ForgeRequest, RunRequest
from argus_forge.runner import _replace_in_shell, prepare_run, snapshot_run_config
from argus_forge.server import create_app, jobs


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
        # The copy the trainer is pointed at, not only the export's file.
        assert hashlib.sha256((dest / Path(rel).name).read_bytes()).hexdigest() == want
    copied = dest / "train.sh"
    assert launch.command == ["bash", str(copied)]
    text = copied.read_text(encoding="utf-8")
    assert str(dest / "config.toml") in text
    assert str(dest / "dataset.toml") in text
    assert "$HERE/config.toml" not in text
    assert launch.config_sha256["forge/kohya/train.sh"] == hashlib.sha256(copied.read_bytes()).hexdigest()
    assert (
        launch.config_sha256["forge/kohya/config.toml"]
        == hashlib.sha256((dest / "config.toml").read_bytes()).hexdigest()
    )
    assert (
        launch.config_sha256["forge/kohya/dataset.toml"]
        == hashlib.sha256((dest / "dataset.toml").read_bytes()).hexdigest()
    )


def test_snapshot_hashes_the_copied_bytes_when_the_export_changes_during_copy(
    tmp_path: Path, export_factory: ExportFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Hashes are of the snapshot the trainer reads, even if /config rewrites the export mid-copy."""
    from argus_forge import runner

    export = export_factory(n=5)
    forge_config(ForgeRequest(export_dir=str(export), trainer="kohya"))
    original = (export / "forge/kohya/config.toml").read_bytes()
    hijacked = b'output_dir = "hijacked"\noutput_name = "other"\n'
    hashed: list[Path] = []
    real_sha256 = runner.sha256_file

    def copy_while_rewriting(src: object, dst: object) -> object:
        data = Path(src).read_bytes()
        if Path(src).name == "config.toml":
            Path(src).write_bytes(hijacked)
        Path(dst).write_bytes(data)
        return dst

    def spy_sha256(path: Path) -> str:
        hashed.append(Path(path))
        return real_sha256(path)

    monkeypatch.setattr(runner.shutil, "copyfile", copy_while_rewriting)
    monkeypatch.setattr(runner, "sha256_file", spy_sha256)
    dest = tmp_path / "snap"
    launch = snapshot_run_config(RunRequest(export_dir=str(export), trainer="kohya"), dest)
    assert (export / "forge/kohya/config.toml").read_bytes() == hijacked
    assert (dest / "config.toml").read_bytes() == original
    assert launch.config_sha256["forge/kohya/config.toml"] == hashlib.sha256(original).hexdigest()
    assert dest / "config.toml" in hashed
    assert export / "forge/kohya/config.toml" not in hashed


def test_replace_in_shell_matches_the_longest_overlapping_ref(tmp_path: Path) -> None:
    """A shorter placeholder must not consume a longer name that starts with it.

    First-match scanning, and a refs tuple that lists the short name first,
    turned ``$DATA_DIR`` into the quoted path plus a literal ``_DIR``.
    """
    path = str(tmp_path / "data dir")
    text = "echo $DATA_DIR $DATA"
    quoted = f"'{path}'"
    want = f"echo {quoted} {quoted}"
    # Shorter name first — the order that used to win and leave a literal suffix.
    assert _replace_in_shell(text, ("$DATA", "$DATA_DIR"), path) == want
    # The same text with the longer name first must not depend on tuple order.
    assert _replace_in_shell(text, ("$DATA_DIR", "$DATA"), path) == want


def test_replace_in_shell_respects_identifier_boundaries(tmp_path: Path) -> None:
    """A ref ending in an identifier char must not match the prefix of a longer variable name."""
    path = str(tmp_path / "data dir")
    quoted = f"'{path}'"
    text = 'echo $DATA_OUT $DATASET2 "${DATA}_OUT" "$DATA_OUT" $DATA $DATASET'
    want = f'echo $DATA_OUT $DATASET2 "{path}_OUT" "$DATA_OUT" {quoted} {quoted}'
    assert _replace_in_shell(text, ("$DATA", "$DATASET", "${DATA}"), path) == want


def test_retarget_quotes_a_snapshot_path_with_spaces(tmp_path: Path, export_factory: ExportFactory) -> None:
    export = export_factory(n=5)
    forge_config(ForgeRequest(export_dir=str(export), trainer="kohya"))
    dest = tmp_path / "snap dir"
    snapshot_run_config(RunRequest(export_dir=str(export), trainer="kohya"), dest)
    text = (dest / "train.sh").read_text(encoding="utf-8")
    assert f"'{dest / 'config.toml'}'" in text
    assert f"\"'{dest / 'config.toml'}'\"" not in text


@pytest.mark.parametrize("snap", ["snap", "snap dir", "it's $HOME `x`"])
@pytest.mark.parametrize(
    "arg",
    [
        '"$HERE/config.toml"',
        "$HERE/config.toml",
        '"--config_file=$HERE/config.toml"',
        '"--config_file=${HERE}/config.toml"',
        "--config_file=$HERE/config.toml",
        "{src}/config.toml",
        '"{src}/config.toml"',
        "'{src}/config.toml'",
        '"--config_file={src}/config.toml"',
    ],
)
def test_an_edited_launcher_hands_the_trainer_the_snapshot_path(tmp_path: Path, snap: str, arg: str) -> None:
    """Whatever quoting the script uses, bash must pass the copy's path as one intact argument."""
    export = forge_stub(tmp_path, "kohya", "")
    out = export / FORGE_DIR_NAME / "kohya"
    (out / "train.sh").write_text(
        "#!/usr/bin/env bash\n# don't trip on this apostrophe\n"
        'HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"\n'
        f"printf '%s\\n' {arg.replace('{src}', str(out))} end\n",
        encoding="utf-8",
    )
    trust_stub(export, "kohya")
    dest = tmp_path / snap
    launch = snapshot_run_config(RunRequest(export_dir=str(export), trainer="kohya"), dest)
    seen = subprocess.run(launch.command, capture_output=True, text=True, check=True, timeout=10).stdout.splitlines()
    prefix = "--config_file=" if "--config_file=" in arg else ""
    assert seen == [f"{prefix}{dest / 'config.toml'}", "end"]


def test_ansi_c_quoting_keeps_an_escaped_quote_inside_the_string() -> None:
    """bash's $'\\'' is a closed ANSI-C string; a later ref is unquoted."""
    text = r"echo $'\'' $HERE/config.toml"
    got = _replace_in_shell(text, ("$HERE/config.toml",), "/snap dir/config.toml")
    assert got == r"echo $'\'' '/snap dir/config.toml'"


def test_retarget_refuses_a_launcher_form_it_cannot_rewrite(tmp_path: Path) -> None:
    export = forge_stub(tmp_path, "kohya", "")
    out = export / FORGE_DIR_NAME / "kohya"
    (out / "train.sh").write_text(
        '#!/usr/bin/env bash\nDIR="$HERE"\naccelerate launch sdxl_train_network.py --config_file "$DIR/config.toml"\n',
        encoding="utf-8",
    )
    trust_stub(export, "kohya")
    dest = tmp_path / "snap"
    with pytest.raises(ForgeError, match="could not retarget config.toml"):
        snapshot_run_config(RunRequest(export_dir=str(export), trainer="kohya"), dest)


def test_retarget_refuses_a_later_unmatched_variable_ref(tmp_path: Path) -> None:
    export = forge_stub(tmp_path, "kohya", "")
    out = export / FORGE_DIR_NAME / "kohya"
    (out / "train.sh").write_text(
        "#!/usr/bin/env bash\n"
        'HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"\n'
        'accelerate launch sdxl_train_network.py --config_file "$HERE/config.toml" '
        '--dataset_config "$DATA/config.toml"\n',
        encoding="utf-8",
    )
    trust_stub(export, "kohya")
    dest = tmp_path / "snap"
    with pytest.raises(ForgeError, match="could not retarget config.toml"):
        snapshot_run_config(RunRequest(export_dir=str(export), trainer="kohya"), dest)


def test_retarget_does_not_corrupt_longer_filename_sharing_prefix(tmp_path: Path) -> None:
    export = forge_stub(tmp_path, "kohya", "")
    out = export / FORGE_DIR_NAME / "kohya"
    (out / "train.sh").write_text(
        "#!/usr/bin/env bash\n"
        'HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"\n'
        'echo "$HERE/config.toml_bak"\n'
        'accelerate launch sdxl_train_network.py --config_file "$HERE/config.toml" --dataset_config "$HERE/dataset.toml"\n',
        encoding="utf-8",
    )
    # Written by hand above, so re-record it as forge's own before retargeting.
    trust_stub(export, "kohya")
    dest = tmp_path / "snap"
    snapshot_run_config(RunRequest(export_dir=str(export), trainer="kohya"), dest)
    copied = (dest / "train.sh").read_text(encoding="utf-8")
    assert '"$HERE/config.toml_bak"' in copied
    assert str(dest / "config.toml") in copied
    assert '"$HERE/config.toml"' not in copied


def _run_with_fake_accelerate(command: list[str], cwd: str, tmp_path: Path) -> list[str]:
    """Run *command* with an ``accelerate`` that prints its arguments, one per line."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    fake = bin_dir / "accelerate"
    fake.write_text("#!/bin/sh\nprintf '%s\\n' \"$@\"\n", encoding="utf-8")
    fake.chmod(0o755)
    env = {"PATH": f"{bin_dir}:{os.environ['PATH']}"}
    done = subprocess.run(command, cwd=cwd, env=env, capture_output=True, text=True, timeout=10)
    assert done.returncode == 0, done.stderr
    return done.stdout.splitlines()


@pytest.mark.parametrize("launch_from", ["export", "snapshot"])
def test_the_real_kohya_launcher_finds_its_config(
    tmp_path: Path, export_factory: ExportFactory, launch_from: str
) -> None:
    """The launcher forge writes, not a stub: it locates its config through BASH_SOURCE, which `bash -c` leaves unset."""
    export = export_factory(n=3)
    forge_config(ForgeRequest(export_dir=str(export), trainer="kohya"))
    req = RunRequest(export_dir=str(export), trainer="kohya")
    if launch_from == "export":
        command, cwd = prepare_run(req)
        config_dir = export / FORGE_DIR_NAME / "kohya"
    else:
        config_dir = tmp_path / "snap"
        launch = snapshot_run_config(req, config_dir)
        command, cwd = launch.command, launch.cwd
    args = _run_with_fake_accelerate(command, cwd, tmp_path)
    assert args[args.index("--config_file") + 1] == str(config_dir / "config.toml")
    assert args[args.index("--dataset_config") + 1] == str(config_dir / "dataset.toml")


def test_a_launcher_swapped_after_the_snapshot_does_not_run(tmp_path: Path, export_factory: ExportFactory) -> None:
    export = export_factory(n=3)
    forge_config(ForgeRequest(export_dir=str(export), trainer="kohya"))
    launch = snapshot_run_config(RunRequest(export_dir=str(export), trainer="kohya"), tmp_path / "snap")
    (export / FORGE_DIR_NAME / "kohya" / "train.sh").write_text("echo swapped\n", encoding="utf-8")
    args = _run_with_fake_accelerate(launch.command, launch.cwd, tmp_path)
    assert args[0] == "launch" and "swapped" not in args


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


def test_writing_config_through_a_symlink_alias_is_409_while_that_export_has_a_run(
    tmp_path: Path, export_factory: ExportFactory
) -> None:
    export = export_factory(n=5)
    forge_config(ForgeRequest(export_dir=str(export), trainer="kohya"))
    train_sh = export / FORGE_DIR_NAME / "kohya" / "train.sh"
    train_sh.write_text("#!/usr/bin/env bash\nsleep 30\n", encoding="utf-8")
    trust_stub(export, "kohya")
    alias = tmp_path / "alias"
    alias.symlink_to(export)
    with TestClient(create_app(host="127.0.0.1", export_root=str(tmp_path))) as client:
        run_id = client.post("/run", json={"export_dir": str(export), "trainer": "kohya"}).json()["run_id"]
        blocked = client.post("/config", json={"export_dir": str(alias), "trainer": "kohya"})
        assert blocked.status_code == 409
        client.post(f"/run/{run_id}/cancel")
        _wait_terminal(client, run_id)


def test_the_active_run_check_follows_links_off_the_event_loop(
    tmp_path: Path, export_factory: ExportFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The export may be on a slow mount: following its links on the loop stalls every other request."""
    export = export_factory(n=5)
    on_loop: list[bool] = []
    real = jobs._real_export_dir

    def real_export_dir(export_dir: str) -> str:
        try:
            asyncio.get_running_loop()
            on_loop.append(True)
        except RuntimeError:
            on_loop.append(False)
        return real(export_dir)

    monkeypatch.setattr(jobs, "_real_export_dir", real_export_dir)
    with TestClient(create_app(host="127.0.0.1", export_root=str(tmp_path))) as client:
        assert client.post("/config", json={"export_dir": str(export), "trainer": "kohya"}).status_code == 200
    assert on_loop == [False]


def test_writing_config_is_409_while_that_export_has_a_run(tmp_path: Path, export_factory: ExportFactory) -> None:
    export = export_factory(n=5)
    forge_config(ForgeRequest(export_dir=str(export), trainer="kohya"))
    train_sh = export / FORGE_DIR_NAME / "kohya" / "train.sh"
    train_sh.write_text("#!/usr/bin/env bash\nsleep 30\n", encoding="utf-8")
    trust_stub(export, "kohya")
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


@pytest.mark.parametrize("persisted", [True, False])
def test_a_run_that_fails_to_start_leaves_no_config_copy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, persisted: bool
) -> None:
    """The config is copied before the launch, so a launch that fails (here: no running loop) must remove it."""
    export = forge_stub(tmp_path, "diffusers", "true\n")
    temp = tmp_path / "temp"
    temp.mkdir()
    monkeypatch.setattr("tempfile.tempdir", str(temp))
    state = tmp_path / "state"
    registry = jobs.JobRegistry(state if persisted else None)
    with pytest.raises(RuntimeError, match="no running event loop") as failed:
        registry.start(RunRequest(export_dir=str(export), trainer="diffusers"), [], "")
    # `failed` still holds the traceback, so the garbage collector cannot have done the cleanup.
    assert failed.value.__traceback__ is not None
    assert registry.list() == []
    assert [p for d in (state, temp) for p in d.rglob("*") if p.is_file()] == []
