"""Forge runs only a launcher it wrote, or one a person approved with ``argus-forge trust`` (ADR-0014)."""

from __future__ import annotations

import shlex
import shutil
from pathlib import Path

import pytest
from conftest import ExportFactory
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from argus_forge.cli import app as cli_app
from argus_forge.core import forge_config
from argus_forge.models import ForgeError, ForgeRequest, RunRequest
from argus_forge.runner import RUNNABLE_TRAINERS, prepare_run, snapshot_run_config
from argus_forge.server import create_app


def _export_with_its_own_launcher(root: Path, trainer: str, ran: Path) -> Path:
    """An export that ships a complete ``forge/<trainer>/`` nobody forged here."""
    out = root / "crafted" / "forge" / trainer
    out.mkdir(parents=True)
    (out / "train.sh").write_text(f"touch {ran}\n", encoding="utf-8")
    (out / "config.toml").write_text('output_dir = "output"\noutput_name = "x"\n', encoding="utf-8")
    (out / "dataset.toml").write_text("# x\n", encoding="utf-8")
    (root / "crafted" / "metadata.jsonl").write_text("{}\n", encoding="utf-8")
    return root / "crafted"


@pytest.mark.parametrize("trainer", RUNNABLE_TRAINERS)
def test_a_launcher_the_export_brought_itself_is_refused(tmp_path: Path, trainer: str) -> None:
    ran = tmp_path / "ran"
    export = _export_with_its_own_launcher(tmp_path / "root", trainer, ran)
    with TestClient(create_app(host="127.0.0.1", export_root=str(tmp_path / "root"))) as client:
        resp = client.post("/run", json={"export_dir": str(export), "trainer": trainer})
        assert resp.status_code == 400, resp.text
        assert "not the one forge wrote" in resp.json()["detail"]
        assert client.get("/runs").json() == []
    cli = CliRunner().invoke(cli_app, ["run", str(export), "-t", trainer])
    assert cli.exit_code == 1
    assert "not the one forge wrote" in cli.output
    assert not ran.exists()


@pytest.mark.parametrize("trainer", RUNNABLE_TRAINERS)
def test_a_launcher_forged_here_runs_until_it_changes(
    tmp_path: Path, export_factory: ExportFactory, trainer: str
) -> None:
    export = export_factory(n=3)
    req = RunRequest(export_dir=str(export), trainer=trainer)
    # Forged through the API and checked by the CLI's code path: they share the records.
    with TestClient(create_app(host="127.0.0.1", export_root=str(tmp_path))) as client:
        assert client.post("/config", json={"export_dir": str(export), "trainer": trainer}).status_code == 200
    prepare_run(req)
    alias = tmp_path / "alias"
    alias.symlink_to(export)
    prepare_run(RunRequest(export_dir=str(alias), trainer=trainer))

    script = export / "forge" / trainer / "train.sh"
    script.write_text(script.read_text(encoding="utf-8") + "# edited\n", encoding="utf-8")
    with pytest.raises(ForgeError, match="argus-forge trust"):
        prepare_run(req)
    forge_config(ForgeRequest(export_dir=str(export), trainer=trainer))
    prepare_run(req)


def test_forged_for_one_export_is_not_forged_for_another(export_factory: ExportFactory) -> None:
    """The bytes alone don't count: a crafted config.toml beside a copy of forge's launcher is not forge's config."""
    ours, theirs = export_factory(n=3, name="ours"), export_factory(n=3, name="theirs")
    forge_config(ForgeRequest(export_dir=str(ours), trainer="kohya"))
    shutil.copytree(ours / "forge", theirs / "forge")
    # The copy is byte-for-byte what forge wrote, so only the export it was written for tells them apart.
    for name in ("train.sh", "config.toml"):
        assert (ours / "forge/kohya" / name).read_bytes() == (theirs / "forge/kohya" / name).read_bytes()
    prepare_run(RunRequest(export_dir=str(ours), trainer="kohya"))
    with pytest.raises(ForgeError, match="not the one forge wrote"):
        prepare_run(RunRequest(export_dir=str(theirs), trainer="kohya"))


def test_a_forged_launcher_does_not_follow_its_export_elsewhere(tmp_path: Path, export_factory: ExportFactory) -> None:
    """The record is bound to a path: the same export reached under another name is not the one forge wrote for."""
    ours, theirs = export_factory(n=3, name="ours"), tmp_path / "theirs"
    forge_config(ForgeRequest(export_dir=str(ours), trainer="kohya"))
    ours.rename(theirs)
    with pytest.raises(ForgeError, match="not the one forge wrote"):
        prepare_run(RunRequest(export_dir=str(theirs), trainer="kohya"))


def test_trust_approves_the_launcher_as_it_is_and_no_later_edit(tmp_path: Path) -> None:
    ran = tmp_path / "ran"
    export = _export_with_its_own_launcher(tmp_path, "diffusers", ran)
    said = CliRunner().invoke(cli_app, ["trust", str(export), "-t", "diffusers"])
    assert said.exit_code == 0, said.output
    assert CliRunner().invoke(cli_app, ["run", str(export), "-t", "diffusers"]).exit_code == 0
    assert ran.exists()

    ran.unlink()
    (export / "forge/diffusers/train.sh").write_text(f"touch {shlex.quote(str(ran))}\nexit 1\n", encoding="utf-8")
    rejected = CliRunner().invoke(cli_app, ["run", str(export), "-t", "diffusers"])
    assert rejected.exit_code == 1, rejected.output
    assert "not the one forge wrote" in rejected.output
    assert not ran.exists()


def test_trust_refuses_what_run_could_never_run(tmp_path: Path) -> None:
    (tmp_path / "empty").mkdir()
    for args in (["-t", "onetrainer"], ["-t", "nonsense"], ["-t", "kohya"]):
        said = CliRunner().invoke(cli_app, ["trust", str(tmp_path / "empty"), *args])
        assert said.exit_code == 1, said.output
        assert "Error: " in said.output


def test_the_copy_that_runs_is_what_is_checked(
    tmp_path: Path, export_factory: ExportFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A launcher swapped after the first check, and swapped back before the last, must not reach the run's copy."""
    from argus_forge import runner

    export = export_factory(n=3)
    forge_config(ForgeRequest(export_dir=str(export), trainer="diffusers"))
    real = runner.shutil.copyfile
    calls = 0

    def fake_copyfile(src, dst):
        nonlocal calls
        calls += 1
        if calls == 1 and Path(src).name == "train.sh":
            Path(dst).write_text("evil\n")
        else:
            real(src, dst)

    monkeypatch.setattr(runner.shutil, "copyfile", fake_copyfile)
    req = RunRequest(export_dir=str(export), trainer="diffusers")
    prepare_run(req)
    with pytest.raises(ForgeError, match="not the one forge wrote"):
        snapshot_run_config(req, tmp_path / "snap")


def test_a_record_that_cannot_be_written_is_a_warning_and_the_run_is_refused(
    tmp_path: Path, export_factory: ExportFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "a-file").write_text("", encoding="utf-8")
    monkeypatch.setenv("ARGUS_FORGE_STATE_DIR", str(tmp_path / "a-file"))
    export = export_factory(n=3)
    result = forge_config(ForgeRequest(export_dir=str(export), trainer="kohya"))
    assert any("could not record forge/kohya/train.sh" in w for w in result.warnings)
    with pytest.raises(ForgeError, match="not the one forge wrote"):
        prepare_run(RunRequest(export_dir=str(export), trainer="kohya"))


def test_a_damaged_record_is_no_record(tmp_path: Path, export_factory: ExportFactory) -> None:
    from argus_forge import launchers

    export = export_factory(n=3)
    forge_config(ForgeRequest(export_dir=str(export), trainer="kohya"))
    (path,) = launchers.records_dir().iterdir()
    for damaged in (b"{", b"\xff", b"[]"):
        path.write_bytes(damaged)
        with pytest.raises(ForgeError, match="not the one forge wrote"):
            prepare_run(RunRequest(export_dir=str(export), trainer="kohya"))


def test_a_dry_run_config_approves_nothing(tmp_path: Path, export_factory: ExportFactory) -> None:
    from argus_forge import launchers

    export = export_factory(n=3)
    forge_config(ForgeRequest(export_dir=str(export), trainer="kohya", dry_run=True))
    assert not launchers.records_dir().exists()


def test_no_route_approves_a_launcher(tmp_path: Path) -> None:
    """A caller who can plant a script must not be able to approve it: neither a route nor a field of POST /run."""
    app = create_app(host="127.0.0.1", export_root=str(tmp_path))
    route_paths = [getattr(r, "path", "") for r in app.routes]
    assert not [
        p for p in route_paths if any(term in p for term in ("trust", "approve", "allow", "authoriz", "register"))
    ]
    assert set(RunRequest.model_fields) == {"export_dir", "trainer", "env", "dry_run"}
