"""A run's LoRA (RunState.lora, GET /run/{id}/lora) and run records that survive a restart (#52)."""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import stat
import threading
import time
from pathlib import Path

import pytest
from conftest import ExportFactory, forge_stub
from fastapi.testclient import TestClient

from argus_forge.core import forge_config
from argus_forge.emitters import LORA_LOCATORS
from argus_forge.manifest import FORGE_DIR_NAME
from argus_forge.models import ForgeError, ForgeRequest, RunRequest, RunState
from argus_forge.runner import RUNNABLE_TRAINERS, lora_artifact, prepare_run
from argus_forge.server import create_app
from argus_forge.server.jobs import INTERRUPTED_MESSAGE, Job, JobRegistry, RunStore

LORA_BYTES = b"not really a safetensors file\n" * 1000


def _kohya_run(tmp_path: Path, *, write_lora: bool = True, name: str = "me-lora") -> Path:
    """A forged kohya export whose train.sh writes a LoRA where config.toml says."""
    out_dir = tmp_path / "exp" / FORGE_DIR_NAME / "kohya" / "output"
    body = f"mkdir -p '{out_dir}'\nprintf %s '{LORA_BYTES.decode()}' > '{out_dir / name}.safetensors'\n"
    export = forge_stub(tmp_path, "kohya", body if write_lora else "echo trained nothing\n")
    (export / FORGE_DIR_NAME / "kohya" / "config.toml").write_text(
        f'output_dir = "{out_dir}"\noutput_name = "{name}"\n', encoding="utf-8"
    )
    return export


# --- where each trainer puts its LoRA ---


def test_every_runnable_trainer_has_a_lora_locator() -> None:
    assert set(LORA_LOCATORS) == set(RUNNABLE_TRAINERS)


@pytest.mark.parametrize(
    ("trainer", "expected"),
    [
        ("kohya", "forge/kohya/output/set-lora.safetensors"),
        ("diffusers", "forge/diffusers/output/pytorch_lora_weights.safetensors"),
    ],
)
def test_locator_reads_what_forge_rendered(export_factory: ExportFactory, trainer: str, expected: str) -> None:
    """The locators parse the real emitted files, so they can't drift from the emitters."""
    export = export_factory(n=5)
    forge_config(ForgeRequest(export_dir=str(export), trainer=trainer, output_name="set-lora"))
    found = LORA_LOCATORS[trainer](export / FORGE_DIR_NAME / trainer)
    assert found == export / expected


def test_kohya_locator_follows_a_hand_edited_config(tmp_path: Path) -> None:
    out = tmp_path / "forge" / "kohya"
    out.mkdir(parents=True)
    (out / "config.toml").write_text('output_dir = "/elsewhere"\noutput_name = "mine"\n', encoding="utf-8")
    assert LORA_LOCATORS["kohya"](out) == Path("/elsewhere/mine.safetensors")


@pytest.mark.parametrize("config", ["", 'output_dir = "/x"\n', "not = [toml"])
def test_kohya_locator_refuses_a_config_that_names_no_output(tmp_path: Path, config: str) -> None:
    (tmp_path / "config.toml").write_text(config, encoding="utf-8")
    with pytest.raises(ForgeError):
        LORA_LOCATORS["kohya"](tmp_path)


def test_diffusers_locator_takes_the_last_output_dir(tmp_path: Path) -> None:
    (tmp_path / "train.sh").write_text(
        "# --output_dir=/commented\naccelerate launch x.py \\\n  --output_dir=/first \\\n  --output_dir='/a b'\n",
        encoding="utf-8",
    )
    assert LORA_LOCATORS["diffusers"](tmp_path) == Path("/a b/pytorch_lora_weights.safetensors")


@pytest.mark.parametrize(
    "flags",
    [
        "--output_dir '/a b'",
        "--output_dir=/first \\\n  --output_dir '/a b'",
        "--output_dir /first --output_dir='/a b'",
        "--output_dir \\\n  '/a b'",
        "--output_dir='/a b' --output_dir --seed=42",
    ],
)
def test_diffusers_locator_reads_the_space_separated_form(tmp_path: Path, flags: str) -> None:
    (tmp_path / "train.sh").write_text(f"accelerate launch x.py {flags}\n", encoding="utf-8")
    assert LORA_LOCATORS["diffusers"](tmp_path) == Path("/a b/pytorch_lora_weights.safetensors")


def test_diffusers_locator_refuses_a_flag_without_a_value(tmp_path: Path) -> None:
    (tmp_path / "train.sh").write_text("accelerate launch x.py --output_dir\n", encoding="utf-8")
    with pytest.raises(ForgeError, match="passes no --output_dir"):
        LORA_LOCATORS["diffusers"](tmp_path)


def test_relative_diffusers_output_is_found_in_the_run_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    export = forge_stub(tmp_path, "diffusers", "accelerate launch x.py --output_dir=output\n")
    lora = export / "forge/diffusers/output/pytorch_lora_weights.safetensors"
    lora.parent.mkdir()
    lora.write_bytes(LORA_BYTES)
    monkeypatch.chdir(tmp_path)  # the server's own cwd must not matter
    req = RunRequest(export_dir=str(export), trainer="diffusers")
    assert prepare_run(req)[1] == str(lora.parent.parent)  # where the script, so the path, starts
    art = lora_artifact(req)
    assert art.path == str(lora)
    assert art.export_path == "forge/diffusers/output/pytorch_lora_weights.safetensors"


def test_relative_diffusers_output_with_config_snapshot_is_found_in_run_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Server runs read train.sh from a config snapshot, but the trainer's cwd is still forge/diffusers."""
    from argus_forge.runner import snapshot_run_config

    export = forge_stub(tmp_path, "diffusers", "accelerate launch x.py --output_dir=output\n")
    lora = export / "forge/diffusers/output/pytorch_lora_weights.safetensors"
    lora.parent.mkdir()
    lora.write_bytes(LORA_BYTES)
    monkeypatch.chdir(tmp_path)
    req = RunRequest(export_dir=str(export), trainer="diffusers")
    launch = snapshot_run_config(req, tmp_path / "snapshot")
    assert launch.cwd == str(export / "forge/diffusers")
    art = lora_artifact(req, config_dir=launch.config_dir, export_root=tmp_path)
    assert art.path == str(lora)
    assert art.export_path == "forge/diffusers/output/pytorch_lora_weights.safetensors"


def test_relative_diffusers_output_leaving_the_export_has_no_export_path(tmp_path: Path) -> None:
    export = forge_stub(tmp_path, "diffusers", "accelerate launch x.py --output_dir ../../../loras\n")
    lora = tmp_path / "loras" / "pytorch_lora_weights.safetensors"
    lora.parent.mkdir()
    lora.write_bytes(LORA_BYTES)
    art = lora_artifact(RunRequest(export_dir=str(export), trainer="diffusers"))
    assert art.path == str(lora) and art.export_path is None


def test_absolute_diffusers_output_leaving_the_export_has_no_export_path(tmp_path: Path) -> None:
    """An absolute --output_dir spelled through the export but leaving it with ".." is not inside it."""
    export = tmp_path / "exp"
    forge_stub(tmp_path, "diffusers", f"accelerate launch x.py --output_dir={export}/forge/../../loras\n")
    lora = tmp_path / "loras" / "pytorch_lora_weights.safetensors"
    lora.parent.mkdir()
    lora.write_bytes(LORA_BYTES)
    art = lora_artifact(RunRequest(export_dir=str(export), trainer="diffusers"))
    assert art.path == str(lora) and art.export_path is None


def test_absolute_diffusers_output_after_a_cd_is_still_followed(tmp_path: Path) -> None:
    """A cd moves where a relative path lands, never an absolute one."""
    export = tmp_path / "exp"
    out = export / "forge/diffusers/abs"
    forge_stub(tmp_path, "diffusers", f"cd /\naccelerate launch x.py --output_dir={out}\n")
    out.mkdir()
    (out / "pytorch_lora_weights.safetensors").write_bytes(LORA_BYTES)
    art = lora_artifact(RunRequest(export_dir=str(export), trainer="diffusers"))
    assert art.export_path == "forge/diffusers/abs/pytorch_lora_weights.safetensors"


@pytest.mark.parametrize(
    "body",
    [
        "cd ~/diffusers\naccelerate launch x.py --output_dir=output\n",
        "(cd /x && accelerate launch x.py --output_dir=output)\n",
        'accelerate launch x.py --output_dir="$OUT"\n',
        "accelerate launch x.py --output_dir ~/out\n",
        # Absolute-looking, but the shell decides where it lands.
        'accelerate launch x.py --output_dir="/runs/$RUN_ID"\n',
        "accelerate launch x.py --output_dir=/runs/`date +%s`\n",
    ],
)
def test_diffusers_output_only_the_shell_can_place_is_refused(tmp_path: Path, body: str) -> None:
    export = forge_stub(tmp_path, "diffusers", body)
    with pytest.raises(ForgeError, match="relative LoRA output"):
        lora_artifact(RunRequest(export_dir=str(export), trainer="diffusers"))


# --- finding and hashing it ---


def test_lora_artifact_hashes_the_file(tmp_path: Path) -> None:
    export = _kohya_run(tmp_path)
    lora = export / "forge/kohya/output/me-lora.safetensors"
    lora.parent.mkdir(parents=True)
    lora.write_bytes(LORA_BYTES)
    art = lora_artifact(RunRequest(export_dir=str(export), trainer="kohya"))
    assert art.path == str(lora)
    assert art.export_path == "forge/kohya/output/me-lora.safetensors"
    assert art.sha256 == hashlib.sha256(LORA_BYTES).hexdigest()
    assert art.size_bytes == len(LORA_BYTES)


def test_lora_artifact_outside_the_export_has_no_export_path(tmp_path: Path) -> None:
    export = forge_stub(tmp_path, "kohya", "true\n")
    elsewhere = tmp_path / "loras"
    elsewhere.mkdir()
    (elsewhere / "x.safetensors").write_bytes(b"x")
    (export / "forge/kohya/config.toml").write_text(f'output_dir = "{elsewhere}"\noutput_name = "x"\n')
    art = lora_artifact(RunRequest(export_dir=str(export), trainer="kohya"))
    assert art.export_path is None and art.path == str(elsewhere / "x.safetensors")


def test_lora_artifact_missing_file_says_where_it_looked(tmp_path: Path) -> None:
    export = _kohya_run(tmp_path)
    with pytest.raises(ForgeError, match="me-lora.safetensors"):
        lora_artifact(RunRequest(export_dir=str(export), trainer="kohya"))


# --- the job: lora set before `succeeded` ---


def _job(export: Path, store: RunStore | None = None, run_id: str = "a" * 32) -> Job:
    req = RunRequest(export_dir=str(export), trainer="kohya")
    command, cwd = prepare_run(req)
    return Job(run_id, req, command, cwd, store)


async def test_a_succeeded_run_carries_its_lora(tmp_path: Path) -> None:
    job = _job(_kohya_run(tmp_path))
    job._task = asyncio.create_task(job._drive())
    await asyncio.wait_for(job._task, timeout=10)
    state = job.state()
    assert state.status == "succeeded"
    assert state.lora is not None and state.lora.sha256 == hashlib.sha256(LORA_BYTES).hexdigest()


async def test_lora_is_set_before_the_run_turns_succeeded(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A poller reads status and lora from one RunState: `succeeded` must never come without its lora."""
    from argus_forge.server import jobs

    job = _job(_kohya_run(tmp_path))
    seen: list[str] = []
    real = jobs.lora_artifact

    def spy(req: RunRequest, **kw):  # noqa: ANN202 - test spy
        seen.append(job.status)
        return real(req, **kw)

    monkeypatch.setattr(jobs, "lora_artifact", spy)
    job._task = asyncio.create_task(job._drive())
    await asyncio.wait_for(job._task, timeout=10)
    assert seen == ["running"]
    assert job.status == "succeeded" and job.lora is not None


async def test_cancel_while_hashing_the_lora_keeps_a_succeeded_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The trainer already exited 0: a cancel during the hash must not rewrite that as cancelled."""
    from argus_forge.server import jobs

    hashing = threading.Event()
    release = threading.Event()
    real = jobs.lora_artifact

    def slow(req: RunRequest, **kw):  # noqa: ANN202 - test spy
        hashing.set()
        assert release.wait(5)
        return real(req, **kw)

    monkeypatch.setattr(jobs, "lora_artifact", slow)
    job = _job(_kohya_run(tmp_path))
    job._task = asyncio.create_task(job._drive())
    assert await asyncio.to_thread(hashing.wait, 5)
    cancel = asyncio.create_task(job.cancel())
    await asyncio.sleep(0.05)
    release.set()
    await asyncio.wait_for(cancel, timeout=10)
    await asyncio.wait_for(job._task, timeout=10)
    assert job.status == "succeeded" and job.lora is not None
    events = [ev async for ev in job.subscribe()]
    assert [ev.type for ev in events] == ["start", "exit"]
    assert events[-1].returncode == 0


async def test_a_run_that_left_no_lora_still_succeeds_and_says_so(tmp_path: Path) -> None:
    job = _job(_kohya_run(tmp_path, write_lora=False))
    job._task = asyncio.create_task(job._drive())
    await asyncio.wait_for(job._task, timeout=10)
    assert job.status == "succeeded" and job.lora is None
    assert job.message and "me-lora.safetensors" in job.message


async def test_a_failed_run_is_not_hashed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from argus_forge.server import jobs

    monkeypatch.setattr(jobs, "lora_artifact", lambda req, **_kw: pytest.fail("hashed a failed run"))
    job = _job(forge_stub(tmp_path, "kohya", "exit 2\n"))
    job._task = asyncio.create_task(job._drive())
    await asyncio.wait_for(job._task, timeout=10)
    assert job.status == "failed" and job.lora is None


# --- persistence ---


async def test_runs_survive_a_restart(tmp_path: Path) -> None:
    state_dir = tmp_path / "state"
    registry = JobRegistry(state_dir)
    export = _kohya_run(tmp_path)
    req = RunRequest(export_dir=str(export), trainer="kohya")
    job = registry.start(req, *prepare_run(req))
    assert job._task is not None
    await asyncio.wait_for(job._task, timeout=10)
    before = job.state()
    assert before.status == "succeeded" and before.lora is not None

    restored = JobRegistry(state_dir).get(job.run_id)
    assert restored is not None
    assert restored.state() == before
    events = [ev async for ev in restored.subscribe()]
    assert [ev.type for ev in events] == ["start", "exit"]
    assert events[0].command == before.command and events[1].returncode == 0


async def test_a_run_in_flight_at_a_crash_is_restored_failed(tmp_path: Path) -> None:
    store = RunStore(tmp_path / "state")
    job = _job(forge_stub(tmp_path, "kohya", "sleep 30\n"), store)
    job.save()  # what JobRegistry.start writes; the "crash" is never driving it

    restored = JobRegistry(tmp_path / "state").get(job.run_id)
    assert restored is not None and restored.finished
    assert restored.status == "failed" and restored.message == INTERRUPTED_MESSAGE
    assert [ev.type for ev in [ev async for ev in restored.subscribe()]] == ["start", "error"]
    # ...and saved that way, so the next restart doesn't have to correct it again.
    saved = RunState.model_validate_json((tmp_path / "state/runs" / f"{job.run_id}.json").read_bytes())
    assert saved.status == "failed"


async def test_a_cancelled_run_is_restored_cancelled(tmp_path: Path) -> None:
    registry = JobRegistry(tmp_path / "state")
    req = RunRequest(export_dir=str(forge_stub(tmp_path, "kohya", "sleep 30\n")), trainer="kohya")
    job = registry.start(req, *prepare_run(req))
    await asyncio.sleep(0.2)
    await registry.shutdown()  # a graceful stop cancels, then saves
    restored = JobRegistry(tmp_path / "state").get(job.run_id)
    assert restored is not None and restored.status == "cancelled"


def test_foreign_and_broken_records_are_skipped(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    runs.mkdir()
    (runs / "notes.json").write_text("{}")
    (runs / ("b" * 32 + ".json")).write_text("{not json")
    other = RunState(run_id="c" * 32, trainer="kohya", export_dir="/x", status="failed", started_at="t")
    (runs / ("d" * 32 + ".json")).write_text(other.model_dump_json())  # id doesn't match its file
    assert RunStore(tmp_path).load() == []


def test_a_record_is_fsynced_before_its_rename_and_the_rename_after(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Else a crash can persist the rename before the data, leaving an empty record that load() skips."""
    calls: list[str] = []
    real_fsync, real_replace = os.fsync, os.replace

    def fsync(fd: int) -> None:
        calls.append("fsync-dir" if stat.S_ISDIR(os.fstat(fd).st_mode) else "fsync-file")
        real_fsync(fd)

    def replace(src: object, dst: object) -> None:
        calls.append("replace")
        real_replace(src, dst)

    monkeypatch.setattr(os, "fsync", fsync)
    monkeypatch.setattr(os, "replace", replace)
    store = RunStore(tmp_path)
    state = RunState(run_id="f" * 32, trainer="kohya", export_dir="/x", status="failed", started_at="t")
    store.save(state)
    assert calls == ["fsync-file", "replace", "fsync-dir"]
    assert store.load() == [state]


async def test_an_unserializable_record_is_logged_not_raised(tmp_path: Path) -> None:
    """A path that isn't valid UTF-8 reaches the record as surrogates, which JSON can't encode."""
    job = _job(_kohya_run(tmp_path), RunStore(tmp_path / "state"))
    job.cwd = "/not-utf8-\udcff"
    job._finalize("failed")
    assert job.finished and job.status == "failed"


async def test_a_failed_save_still_releases_stream_viewers(tmp_path: Path) -> None:
    class BrokenStore(RunStore):
        def save(self, state: RunState) -> None:
            raise RuntimeError("store broke")

    job = _job(_kohya_run(tmp_path), BrokenStore(tmp_path / "state"))

    async def drain() -> list:
        return [ev async for ev in job.subscribe()]

    viewer = asyncio.create_task(drain())
    await asyncio.sleep(0)  # let it register and park
    assert job._subscribers
    with pytest.raises(RuntimeError, match="store broke"):
        job._finalize("failed")
    assert await asyncio.wait_for(viewer, timeout=5) == []
    assert not job._subscribers


async def test_eviction_deletes_the_record(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from argus_forge.server import jobs

    monkeypatch.setattr(jobs, "MAX_FINISHED_JOBS", 1)
    registry = JobRegistry(tmp_path / "state")
    ids = []
    for i in range(2):
        req = RunRequest(export_dir=str(forge_stub(tmp_path / str(i), "kohya", "true\n")), trainer="kohya")
        job = registry.start(req, *prepare_run(req))
        assert job._task is not None
        await asyncio.wait_for(job._task, timeout=10)
        ids.append(job.run_id)
    registry._evict()
    left = sorted(p.stem for p in (tmp_path / "state/runs").glob("*.json"))
    assert left == [ids[1]]


# --- the HTTP route ---


def _wait(client: TestClient, run_id: str) -> dict:
    for _ in range(300):
        body = client.get(f"/run/{run_id}").json()
        if body["status"] != "running":
            return body
        time.sleep(0.05)
    raise AssertionError("run never finished")


def test_lora_route(tmp_path: Path) -> None:
    export = _kohya_run(tmp_path)
    with TestClient(
        create_app(host="127.0.0.1", export_root=str(tmp_path), state_dir=str(tmp_path / "state"))
    ) as client:
        run_id = client.post("/run", json={"export_dir": str(export), "trainer": "kohya"}).json()["run_id"]
        state = _wait(client, run_id)
        resp = client.get(f"/run/{run_id}/lora")
        assert resp.status_code == 200
        assert resp.json() == state["lora"]
        assert resp.json()["export_path"] == "forge/kohya/output/me-lora.safetensors"
        assert client.get("/run/nope/lora").status_code == 404
    # A new app on the same state dir still answers for it.
    with TestClient(
        create_app(host="127.0.0.1", export_root=str(tmp_path), state_dir=str(tmp_path / "state"))
    ) as client:
        assert client.get(f"/run/{run_id}/lora").json() == state["lora"]


def test_lora_route_refuses_a_run_that_did_not_succeed(tmp_path: Path) -> None:
    export = forge_stub(tmp_path, "kohya", "exit 1\n")
    with TestClient(create_app(host="127.0.0.1", export_root=str(tmp_path))) as client:
        run_id = client.post("/run", json={"export_dir": str(export), "trainer": "kohya"}).json()["run_id"]
        _wait(client, run_id)
        resp = client.get(f"/run/{run_id}/lora")
        assert resp.status_code == 409 and "failed" in resp.json()["detail"]


def test_lora_route_404s_a_run_that_left_no_file(tmp_path: Path) -> None:
    export = _kohya_run(tmp_path, write_lora=False)
    with TestClient(create_app(host="127.0.0.1", export_root=str(tmp_path))) as client:
        run_id = client.post("/run", json={"export_dir": str(export), "trainer": "kohya"}).json()["run_id"]
        assert _wait(client, run_id)["status"] == "succeeded"
        resp = client.get(f"/run/{run_id}/lora")
        assert resp.status_code == 404 and "me-lora.safetensors" in resp.json()["detail"]


def test_state_dir_comes_from_the_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    store = RunStore(tmp_path / "state")
    state = RunState(run_id="e" * 32, trainer="kohya", export_dir="/x", status="failed", started_at="t", message="m")
    store.save(state)
    monkeypatch.setenv("ARGUS_FORGE_STATE_DIR", str(tmp_path / "state"))
    with TestClient(create_app(host="127.0.0.1", export_root=str(tmp_path))) as client:
        assert [r["run_id"] for r in client.get("/runs").json()] == [state.run_id]
        assert json.loads(client.get(f"/run/{state.run_id}").content)["message"] == "m"


@pytest.mark.parametrize("run_id", ["../../escaped", "../escaped", "A" * 32, "f" * 31, ""])
def test_store_confines_every_path_to_its_runs_dir(tmp_path: Path, run_id: str) -> None:
    """save and delete refuse a run id load would never read, so neither writes nor unlinks outside runs/."""
    store = RunStore(tmp_path / "a" / "b")  # records in a/b/runs/
    victims = [tmp_path / "a" / "escaped.json", tmp_path / "a" / "b" / "escaped.json"]
    for victim in victims:
        victim.parent.mkdir(parents=True, exist_ok=True)
        victim.write_text("{}", encoding="utf-8")
    store.save(RunState(run_id=run_id, trainer="kohya", export_dir="/x", status="failed", started_at="t"))
    assert [v.read_text(encoding="utf-8") for v in victims] == ["{}", "{}"]
    assert not store.dir.exists() or not any(store.dir.iterdir())
    store.delete(run_id)
    assert all(v.exists() for v in victims)


def test_concurrent_saves_of_one_run_never_share_a_temp_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Each save writes its own temp file, so one save's rename can't take another's half-written bytes."""
    temps: list[str] = []
    errors: list[BaseException] = []
    real_replace = os.replace
    ready = threading.Barrier(3)

    def replace(src: object, dst: object) -> None:
        temps.append(str(src))
        real_replace(src, dst)

    monkeypatch.setattr(os, "replace", replace)
    store = RunStore(tmp_path)
    states = [
        RunState(run_id="d" * 32, trainer="kohya", export_dir="/x", status="failed", started_at="t", message=f"m{i}")
        for i in range(3)
    ]

    def saver(state: RunState) -> None:
        try:
            ready.wait(5)
            store.save(state)
        except BaseException as exc:  # noqa: BLE001 - record what the worker thread raised
            errors.append(exc)

    threads = [threading.Thread(target=saver, args=(state,)) for state in states]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(5)
        assert not thread.is_alive()
    assert errors == []
    assert len(set(temps)) == 3
    loaded = store.load()
    assert len(loaded) == 1 and loaded[0] in states
    assert [p.name for p in store.dir.iterdir()] == [f"{'d' * 32}.json"]  # no temp file left behind


def test_load_removes_the_temp_files_a_killed_save_left(tmp_path: Path) -> None:
    store = RunStore(tmp_path)
    state = RunState(run_id="f" * 32, trainer="kohya", export_dir="/x", status="failed", started_at="t")
    store.save(state)
    left = store.dir / f".{state.run_id}.json.k3j2h1.tmp"
    left.write_text("{", encoding="utf-8")
    other = store.dir / ".notes.tmp"  # not a name save() makes
    other.write_text("keep", encoding="utf-8")
    assert RunStore(tmp_path).load() == [state]
    assert not left.exists()
    assert other.exists()


def test_delete_does_not_lose_to_an_in_flight_save(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """delete waits for the store lock, so a save that started first cannot resurrect the record."""
    store = RunStore(tmp_path)
    run_id = "e" * 32
    state = RunState(run_id=run_id, trainer="kohya", export_dir="/x", status="failed", started_at="t")
    store.save(state)
    started = threading.Event()
    release = threading.Event()
    real_replace = os.replace

    errors: list[BaseException] = []

    def blocked_replace(src: object, dst: object) -> None:
        started.set()
        if not release.wait(5):
            raise TimeoutError("save was not released")
        real_replace(src, dst)

    monkeypatch.setattr(os, "replace", blocked_replace)

    def saver() -> None:
        try:
            store.save(state)
        except BaseException as exc:  # noqa: BLE001 - record what the worker thread raised
            errors.append(exc)

    def deleter_run() -> None:
        try:
            store.delete(run_id)
        except BaseException as exc:  # noqa: BLE001 - record what the worker thread raised
            errors.append(exc)

    thread = threading.Thread(target=saver)
    thread.start()
    assert started.wait(5)
    deleter = threading.Thread(target=deleter_run)
    deleter.start()
    deleter.join(0.1)
    assert deleter.is_alive()  # delete must wait for the in-flight save's lock
    release.set()
    thread.join(5)
    deleter.join(5)
    assert not thread.is_alive() and not deleter.is_alive()
    assert errors == []
    assert store.load() == []


def test_lora_artifact_refuses_paths_outside_export_root(tmp_path: Path) -> None:
    root = tmp_path / "exports"
    root.mkdir()
    outside = tmp_path / "secret"
    outside.mkdir()
    secret = outside / "key.safetensors"
    secret.write_bytes(b"secret-material")

    export = forge_stub(root, "kohya", "true\n")
    (export / FORGE_DIR_NAME / "kohya" / "config.toml").write_text(
        f'output_dir = "{outside}"\noutput_name = "key"\n', encoding="utf-8"
    )
    with pytest.raises(ForgeError, match="escapes the export root"):
        lora_artifact(RunRequest(export_dir=str(export), trainer="kohya"), export_root=root)

    # A symlink inside the export pointing outside the root is also refused.
    link_dir = export / FORGE_DIR_NAME / "kohya" / "output"
    link_dir.mkdir(parents=True)
    (link_dir / "linked.safetensors").symlink_to(secret)
    (export / FORGE_DIR_NAME / "kohya" / "config.toml").write_text(
        f'output_dir = "{link_dir}"\noutput_name = "linked"\n', encoding="utf-8"
    )
    with pytest.raises(ForgeError, match="escapes the export root"):
        lora_artifact(RunRequest(export_dir=str(export), trainer="kohya"), export_root=root)


def test_server_run_does_not_hash_lora_outside_export_root(tmp_path: Path) -> None:
    """GET /run/{id}/lora must not act as a hash oracle for files outside --export-root."""
    root = tmp_path / "exports"
    root.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.safetensors").write_bytes(b"do-not-hash")

    export = forge_stub(root, "kohya", "exit 0\n")
    (export / FORGE_DIR_NAME / "kohya" / "config.toml").write_text(
        f'output_dir = "{outside}"\noutput_name = "secret"\n', encoding="utf-8"
    )
    with TestClient(create_app(host="127.0.0.1", export_root=str(root))) as client:
        started = client.post("/run", json={"export_dir": str(export), "trainer": "kohya"})
        assert started.status_code == 202
        run_id = started.json()["run_id"]
        for _ in range(200):
            state = client.get(f"/run/{run_id}").json()
            if state["status"] != "running":
                break
            time.sleep(0.05)
        assert state["status"] == "succeeded"
        assert state["lora"] is None
        assert "escapes the export root" in (state["message"] or "")
        assert client.get(f"/run/{run_id}/lora").status_code == 404
