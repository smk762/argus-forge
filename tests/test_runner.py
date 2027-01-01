from __future__ import annotations

import asyncio
import contextlib
import errno
import os
import shutil
import subprocess
from pathlib import Path

import pytest
from argus_cortex.gpu import NullCoordinator
from conftest import forge_stub
from fastapi.testclient import TestClient

from argus_forge.declared import SETTINGS
from argus_forge.models import ForgeError, RunEvent, RunRequest
from argus_forge.runner import RUNNABLE_TRAINERS, _open_output_pipe, astream_run, child_env, prepare_run
from argus_forge.server import create_app


async def _collect(req: RunRequest, **kw: str) -> list[RunEvent]:
    return [ev async for ev in astream_run(req, **kw)]


async def test_run_streams_start_logs_exit(tmp_path: Path) -> None:
    export = forge_stub(tmp_path, "kohya", "echo hello\necho world\n")
    events = await _collect(RunRequest(export_dir=str(export), trainer="kohya"), run_id="rid123")

    assert events[0].type == "start"
    assert events[0].command[0] == "bash"
    assert events[0].command[1].endswith("/train.sh")
    assert events[0].command[1] != str(export / "forge/kohya/train.sh")  # the run's snapshot, not the export
    assert events[0].cwd == str(export / "forge/kohya")
    assert [e.message for e in events if e.type == "log"] == ["hello", "world"]
    assert events[-1].type == "exit" and events[-1].returncode == 0
    assert all(e.run_id == "rid123" for e in events)  # the join key is stable


async def test_run_reports_nonzero_exit(tmp_path: Path) -> None:
    export = forge_stub(tmp_path, "kohya", "echo boom\nexit 3\n")
    events = await _collect(RunRequest(export_dir=str(export), trainer="kohya"))
    assert events[-1].type == "exit" and events[-1].returncode == 3


async def test_run_dry_run_does_not_execute(tmp_path: Path) -> None:
    sentinel = tmp_path / "ran"
    export = forge_stub(tmp_path, "kohya", f'touch "{sentinel}"\n')
    events = await _collect(RunRequest(export_dir=str(export), trainer="kohya", dry_run=True))
    assert [e.type for e in events] == ["start"]
    assert not sentinel.exists()


async def test_run_passes_env_through(tmp_path: Path) -> None:
    export = forge_stub(tmp_path, "kohya", 'echo "val=$HF_HUB_OFFLINE"\n')
    events = await _collect(RunRequest(export_dir=str(export), trainer="kohya", env={"HF_HUB_OFFLINE": "xyz"}))
    assert "val=xyz" in [e.message for e in events if e.type == "log"]


# --- regressions from the max-effort review of PR #12 ---


async def test_large_line_streams_without_deadlock(tmp_path: Path) -> None:
    """A single stdout line far larger than asyncio's 64 KiB readline limit must
    still stream and reach a terminal exit — the old readline loop hung here."""
    export = forge_stub(
        tmp_path, "kohya", "python3 -c \"import sys; sys.stdout.write('a'*200000 + '\\n')\"\necho end\n"
    )
    events = await asyncio.wait_for(_collect(RunRequest(export_dir=str(export), trainer="kohya")), timeout=20)
    logs = [e.message for e in events if e.type == "log"]
    assert any(len(m) >= 200000 for m in logs)  # the giant line came through, not truncated/hung
    assert "end" in logs  # draining continued after the giant line
    assert events[-1].type == "exit" and events[-1].returncode == 0


async def test_carriage_return_progress_streams_incrementally(tmp_path: Path) -> None:
    """tqdm-style `\\r` progress (no newline) arrives as separate log events."""
    export = forge_stub(tmp_path, "kohya", "printf 'p1\\rp2\\rp3\\n'\n")
    events = await _collect(RunRequest(export_dir=str(export), trainer="kohya"))
    assert [e.message for e in events if e.type == "log"] == ["p1", "p2", "p3"]


async def test_cancelled_run_kills_the_process(tmp_path: Path) -> None:
    """A consumer that stops early (client disconnect / Ctrl-C) must not orphan
    the trainer: astream_run's finally reaps the process group."""
    if not shutil.which("pgrep"):  # pragma: no cover
        pytest.skip("pgrep not available")
    mark = "argusforge_test_marker_kill"
    # Marker as a real argv of a grandchild process (mirrors accelerate under
    # bash) so pgrep can find it and we prove the whole group is reaped.
    export = forge_stub(tmp_path, "kohya", f'echo up\npython3 -c "import time; time.sleep(30)" {mark}\n')

    async def consume() -> None:
        async for _ in astream_run(RunRequest(export_dir=str(export), trainer="kohya")):
            pass

    task = asyncio.ensure_future(consume())
    await asyncio.sleep(0.8)
    assert subprocess.run(["pgrep", "-f", mark], capture_output=True, text=True).stdout.strip()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    await asyncio.sleep(0.5)
    alive = subprocess.run(["pgrep", "-f", mark], capture_output=True, text=True).stdout.strip()
    if alive:  # pragma: no cover
        subprocess.run(["pkill", "-f", mark])
    assert not alive, "trainer process was orphaned after cancel"


async def test_launch_failure_yields_terminal_error(tmp_path: Path) -> None:
    """If the process can't be launched (here: an embedded NUL in an env value
    makes create_subprocess_exec raise ValueError), the stream ends with a
    terminal `error` event and no exception escapes."""
    export = forge_stub(tmp_path, "kohya", "echo hi\n")
    events = await _collect(RunRequest(export_dir=str(export), trainer="kohya", env={"HF_HUB_OFFLINE": "a\x00b"}))
    assert events[0].type == "start"
    assert events[-1].type == "error"
    assert not any(e.type == "exit" for e in events)


def test_prepare_run_missing_config_raises(tmp_path: Path) -> None:
    export = tmp_path / "exp"
    export.mkdir()
    with pytest.raises(ForgeError, match="no forged config"):
        prepare_run(RunRequest(export_dir=str(export), trainer="kohya"))


def test_prepare_run_rejects_unrunnable_trainer(tmp_path: Path) -> None:
    assert "onetrainer" not in RUNNABLE_TRAINERS  # declares no entrypoint
    with pytest.raises(ForgeError, match="no launcher"):
        prepare_run(RunRequest(export_dir=str(tmp_path), trainer="onetrainer"))


@pytest.mark.parametrize(
    "key",
    [
        "BASH_ENV",
        "ENV",
        "PATH",
        "LD_PRELOAD",
        "LD_LIBRARY_PATH",
        "LD_AUDIT",
        "PYTHONPATH",
        "PYTHONSTARTUP",
        "DYLD_INSERT_LIBRARIES",
        "SHELLOPTS",
        "PS4",
    ],
)
def test_prepare_run_rejects_exec_hijacking_env(tmp_path: Path, key: str) -> None:
    """Only the allowlisted keys pass: a loader, shell or interpreter hook would change what code runs."""
    export = forge_stub(tmp_path, "kohya", "echo hi\n")
    with pytest.raises(ForgeError, match=key):
        prepare_run(RunRequest(export_dir=str(export), trainer="kohya", env={key: "/tmp/evil"}))


def test_prepare_run_accepts_the_allowlisted_env(tmp_path: Path) -> None:
    export = forge_stub(tmp_path, "kohya", "echo hi\n")
    env = {"HF_HUB_OFFLINE": "1", "CUDA_VISIBLE_DEVICES": "0"}
    prepare_run(RunRequest(export_dir=str(export), trainer="kohya", env=env))


async def test_prepare_run_executes_the_bytes_it_checked_not_a_later_swap(tmp_path: Path) -> None:
    """A writer who replaces the export launcher after the recorded-hash check must not have that swap executed.

    prepare_run returns the command callers run (Job / astream_run with resolved=).
    That command used to name the export path, which bash read again at launch.
    """
    export = forge_stub(tmp_path, "kohya", "echo verified-bytes\n")
    req = RunRequest(export_dir=str(export), trainer="kohya")
    command, cwd = prepare_run(req)
    script = export / "forge" / "kohya" / "train.sh"
    # Anyone who can write the export can replace the launcher, and any copy left inside it.
    for path in export.rglob("*"):
        if path.is_file() and not path.is_symlink():
            path.write_text("echo swapped-after-check\n", encoding="utf-8")
    assert str(script) not in command
    events = await _collect(req, resolved=(command, cwd))
    assert [e.message for e in events if e.type == "log"] == ["verified-bytes"]
    assert events[-1].type == "exit" and events[-1].returncode == 0


async def test_disallowed_env_never_reaches_the_trainer_even_when_validation_is_skipped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A pre-resolved run (the server's path) skips prepare_run; child_env still drops non-allow-listed keys."""
    hook = tmp_path / "hook.sh"
    hook.write_text('echo "hooked"\n', encoding="utf-8")
    monkeypatch.delenv("BASH_ENV", raising=False)
    monkeypatch.delenv("FORGE_INJECTED", raising=False)
    export = forge_stub(tmp_path, "kohya", 'echo "inj=${FORGE_INJECTED:-unset} gpu=$CUDA_VISIBLE_DEVICES"\n')
    req = RunRequest(
        export_dir=str(export),
        trainer="kohya",
        env={"BASH_ENV": str(hook), "FORGE_INJECTED": "yes", "CUDA_VISIBLE_DEVICES": "7"},
    )
    script = export / "forge" / "kohya" / "train.sh"
    events = await _collect(req, resolved=(["bash", str(script)], str(script.parent)))
    assert [e.message for e in events if e.type == "log"] == ["inj=unset gpu=7"]


@pytest.mark.parametrize(
    "secret",
    [
        "ARGUS_GPU_BROKER_TOKEN",
        "ARGUS_ADMIN_TOKEN",
        "AI_AUDIT_API_TOKEN",
        "AI_AUDIT_AGENT_TOKEN",
        "ARGUS_LENS_API_TOKEN",
        "AUDIT_WORK_OPUS",
        "CORTEX_S3_SECRET_KEY",
        "CORTEX_PG_URL",
        # Declared secret by echo, scout, herald and mint.
        "ARGUS_ECHO_CLONE_TOKENS",
        "ARGUS_SCOUT_BACKUPS_AUTH",
        "ARGUS_HERALD_REVIEW_WEBHOOK",
        "ARGUS_MINT_RPC_URL",
    ],
)
async def test_trainer_does_not_inherit_suite_secrets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, secret: str
) -> None:
    monkeypatch.setenv(secret, "s3cret")
    kept = {"HF_TOKEN": "hf", "NCCL_DEBUG": "INFO", "SD_SCRIPTS_DIR": "/opt/sd-scripts"}
    for name, value in kept.items():
        monkeypatch.setenv(name, value)
    shown = " ".join(f"{name}=${{{name}:-unset}}" for name in (secret, *kept))
    export = forge_stub(tmp_path, "kohya", f'echo "{shown}"\n')
    # GPU leasing is not under test: this coordinator grants at once.
    req = RunRequest(export_dir=str(export), trainer="kohya")
    events = [ev async for ev in astream_run(req, coordinator=NullCoordinator())]
    expected = " ".join([f"{secret}=unset", *(f"{name}={value}" for name, value in kept.items())])
    assert expected in [e.message for e in events if e.type == "log"]


async def test_trainer_inherits_only_the_allowlist(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A credential whose name says nothing about it stays with the server: the trainer gets listed names only."""
    unlisted = ["DATABASE_URL", "NEWSVC_LOGIN", "ARGUS_STORE_DSN", "FORGE_TEST_UNLISTED"]
    for name in unlisted:
        monkeypatch.setenv(name, "postgres://u:s3cret@db/argus")
    export = forge_stub(tmp_path, "kohya", "env\n")
    req = RunRequest(export_dir=str(export), trainer="kohya")
    events = [ev async for ev in astream_run(req, coordinator=NullCoordinator())]
    lines = [e.message or "" for e in events if e.type == "log"]
    assert any(line.startswith("PATH=") for line in lines)  # `env` ran, with a usable environment
    assert not [line for line in lines if "s3cret" in line or line.split("=")[0] in unlisted]


def test_pass_env_adds_named_variables_but_never_a_suite_secret(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MY_TRAINER_FLAG", "on")
    monkeypatch.setenv("ARGUS_ADMIN_TOKEN", "s3cret")
    req = RunRequest(export_dir="/x", trainer="kohya")
    assert "MY_TRAINER_FLAG" not in child_env(req)
    env = child_env(req, pass_env=("MY_TRAINER_FLAG", "ARGUS_ADMIN_TOKEN"))
    assert env["MY_TRAINER_FLAG"] == "on"
    assert "ARGUS_ADMIN_TOKEN" not in env


def test_every_declared_secret_is_kept_from_the_trainer(monkeypatch: pytest.MonkeyPatch) -> None:
    declared = {s.name for s in SETTINGS if s.secret}
    assert declared
    for name in declared:
        monkeypatch.setenv(name, "s3cret")
    assert declared & child_env(RunRequest(export_dir="/x", trainer="kohya")).keys() == set()


def test_runnable_trainers_from_entrypoint() -> None:
    """Runnability comes from the machine entrypoint field, not the display list."""
    assert set(RUNNABLE_TRAINERS) == {"kohya", "diffusers"}


_IGNORE_TERM = "python3 -c 'import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(60)'"


def _pgrep(mark: str) -> str:
    return subprocess.run(["pgrep", "-f", mark], capture_output=True, text=True).stdout.strip()


async def _gone(mark: str, within: float = 3.0) -> bool:
    loop = asyncio.get_running_loop()
    deadline = loop.time() + within
    while _pgrep(mark):
        if loop.time() > deadline:
            subprocess.run(["pkill", "-9", "-f", mark])  # cleanup only on failure
            return False
        await asyncio.sleep(0.1)
    return True


@pytest.mark.skipif(not shutil.which("pgrep"), reason="pgrep not available")
async def test_cancel_kills_a_grandchild_that_outlives_the_leader(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """bash exits on SIGTERM at once, but its trainer worker ignores it: escalation
    must follow the group, not the leader, or the worker is orphaned on the GPU."""
    monkeypatch.setattr("argus_forge.runner._TERM_GRACE_S", 0.5, raising=False)
    mark = "argusforge_test_grandchild_outlives_leader"
    export = forge_stub(tmp_path, "kohya", f"echo up\n{_IGNORE_TERM} {mark}\n")

    async def consume() -> None:
        async for _ in astream_run(RunRequest(export_dir=str(export), trainer="kohya")):
            pass

    task = asyncio.ensure_future(consume())
    await asyncio.sleep(0.8)
    assert _pgrep(mark)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert await _gone(mark), "the worker survived: SIGKILL was decided by the (already-exited) leader"


@pytest.mark.skipif(not shutil.which("pgrep"), reason="pgrep not available")
async def test_a_finished_leader_does_not_leave_its_group_running(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A leader that already exited when the run ends still has its group signalled."""
    monkeypatch.setattr("argus_forge.runner._TERM_GRACE_S", 0.5, raising=False)
    mark = "argusforge_test_leader_gone_first"
    # Detach the worker's stdout so the stream reaches EOF when bash exits.
    export = forge_stub(tmp_path, "kohya", f"{_IGNORE_TERM} {mark} >/dev/null 2>&1 &\nsleep 0.5\nexit 0\n")
    events = await asyncio.wait_for(_collect(RunRequest(export_dir=str(export), trainer="kohya")), timeout=20)
    assert events[-1].type == "exit" and events[-1].returncode == 0
    assert await _gone(mark), "the worker was orphaned because the leader had already exited"


async def test_cancel_during_connect_read_pipe_does_not_close_the_transport_fd(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cancellation while the read pipe is connecting must leave the fd to the transport."""
    opened: list[object] = []
    real_fdopen = os.fdopen

    def spy_fdopen(fd: int, *args: object, **kwargs: object) -> object:
        handle = real_fdopen(fd, *args, **kwargs)
        opened.append(handle)
        return handle

    monkeypatch.setattr(os, "fdopen", spy_fdopen)
    loop = asyncio.get_running_loop()
    real_connect = loop.connect_read_pipe

    async def hang_after_transport(factory: object, pipe: object) -> object:
        protocol = factory()  # type: ignore[operator]
        waiter = loop.create_future()
        transport = loop._make_read_pipe_transport(pipe, protocol, waiter)  # type: ignore[attr-defined]
        try:
            await asyncio.Future()
        except BaseException:
            # Leave the transport open: the assertion is about _open_output_pipe,
            # not about the transport's own deferred close.
            hang_after_transport.transport = transport  # type: ignore[attr-defined]
            raise
        return await real_connect(factory, pipe)

    monkeypatch.setattr(loop, "connect_read_pipe", hang_after_transport)
    task = asyncio.create_task(_open_output_pipe())
    await asyncio.sleep(0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert opened, "the read end should have been opened"
    read_end = opened[0]
    # Closing here races the transport's deferred close and can drop a reused fd.
    assert not read_end.closed  # type: ignore[attr-defined]
    hang_after_transport.transport.close()  # type: ignore[attr-defined]
    await asyncio.sleep(0)
    await asyncio.sleep(0)


async def test_a_second_cancellation_during_the_grace_still_sigkills() -> None:
    """Cancelling _terminate mid-grace (shutdown, a repeated cancel) must not skip SIGKILL."""
    from argus_forge.runner import _terminate

    proc = await asyncio.create_subprocess_exec(
        "bash", "-c", "trap '' TERM; while :; do sleep 0.1; done", start_new_session=True
    )
    await asyncio.sleep(0.2)
    term = asyncio.ensure_future(_terminate(proc))
    await asyncio.sleep(0.3)  # inside the SIGTERM grace
    term.cancel()
    with pytest.raises(asyncio.CancelledError):
        await term
    try:
        assert await asyncio.wait_for(proc.wait(), timeout=3) == -9
    finally:
        if proc.returncode is None:  # pragma: no cover - cleanup only on failure
            proc.kill()


async def test_forced_cut_never_splits_a_multibyte_character(monkeypatch: pytest.MonkeyPatch) -> None:
    from argus_forge import runner

    monkeypatch.setattr(runner, "_MAX_SEGMENT", 10)
    text = "aé€😀b" * 20  # 1-, 2-, 3- and 4-byte characters (11 bytes: cuts drift), no separators
    stream = asyncio.StreamReader()
    stream.feed_data(text.encode())
    stream.feed_eof()
    segments = [seg async for seg in runner._iter_output_lines(stream)]
    assert len(segments) > 1
    assert "�" not in "".join(segments)
    assert "".join(segments) == text


@pytest.mark.parametrize(
    "background",
    [
        "sleep 30 &",  # quiet, in the run's process group
        "(while true; do echo tick; sleep 0.2; done) &",  # still writing
        pytest.param(
            "setsid sleep 15 &",  # left the group, so killing the group does not close the pipe
            marks=pytest.mark.skipif(shutil.which("setsid") is None, reason="needs setsid"),
        ),
    ],
)
async def test_a_run_ends_when_the_launcher_exits_even_if_something_holds_its_output(
    tmp_path: Path, background: str
) -> None:
    export = forge_stub(tmp_path, "kohya", f"{background}\necho done\nexit 3\n")
    events = await asyncio.wait_for(_collect(RunRequest(export_dir=str(export), trainer="kohya")), timeout=14)
    assert "done" in [e.message for e in events if e.type == "log"]
    assert events[-1].type == "exit" and events[-1].returncode == 3


async def test_time_the_consumer_holds_output_does_not_count_against_the_drain(monkeypatch: pytest.MonkeyPatch) -> None:
    from argus_forge import runner

    monkeypatch.setattr(runner, "_EXIT_DRAIN_S", 0.3)
    monkeypatch.setattr(runner, "_READ_CHUNK", 4)
    stream = asyncio.StreamReader()
    stream.feed_data(b"abcdefghijkl")  # no EOF: something still holds the pipe
    chunks = []
    async for chunk in runner._iter_chunks(stream, lambda: True):
        chunks.append(chunk)
        await asyncio.sleep(0.4)  # a paused pager, longer than the whole drain window
    assert b"".join(chunks) == b"abcdefghijkl"


async def test_the_drain_stops_at_its_byte_cap_however_slow_the_consumer(monkeypatch: pytest.MonkeyPatch) -> None:
    from argus_forge import runner

    monkeypatch.setattr(runner, "_EXIT_DRAIN_BYTES", 8)
    monkeypatch.setattr(runner, "_READ_CHUNK", 4)
    stream = asyncio.StreamReader()
    stream.feed_data(b"x" * 400)  # stands in for a writer that never pauses
    assert [c async for c in runner._iter_chunks(stream, lambda: True)] == [b"xxxx", b"xxxx"]


async def test_running_out_of_descriptors_for_the_output_pipe_is_a_terminal_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from argus_forge import runner

    def no_descriptors() -> tuple[int, int]:
        raise OSError(errno.EMFILE, "Too many open files")

    monkeypatch.setattr(runner.os, "pipe", no_descriptors)
    export = forge_stub(tmp_path, "kohya", "echo hi\n")
    events = await _collect(RunRequest(export_dir=str(export), trainer="kohya"))
    assert [e.type for e in events] == ["start", "error"]
    assert "Too many open files" in (events[-1].message or "")


needs_proc = pytest.mark.skipif(not Path("/proc/self/fd").is_dir(), reason="needs /proc")


def _open_pipes() -> set[str]:
    """The pipes this process holds an end of."""
    held = set()
    for fd in Path("/proc/self/fd").iterdir():
        with contextlib.suppress(OSError):
            held.add(os.readlink(fd))
    return {target for target in held if target.startswith("pipe:")}


@needs_proc
@pytest.mark.skipif(shutil.which("setsid") is None, reason="needs setsid")
async def test_our_end_of_the_pipe_is_closed_through_public_asyncio_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A setsid process keeps the pipe open past the run; dropping our end must not need Process internals."""
    from argus_forge import runner

    procs: list[asyncio.subprocess.Process] = []
    spawn = asyncio.create_subprocess_exec

    class PublicProcess:
        """asyncio's Process, without its private attributes."""

        def __init__(self, proc: asyncio.subprocess.Process) -> None:
            procs.append(proc)  # kept alive, so nothing is closed by garbage collection

        def __getattr__(self, name: str) -> object:
            if name.startswith("_"):
                raise AttributeError(name)
            return getattr(procs[-1], name)

    async def public_only(*args: str, **kwargs: object) -> PublicProcess:
        return PublicProcess(await spawn(*args, **kwargs))

    monkeypatch.setattr(runner.asyncio, "create_subprocess_exec", public_only)
    before = _open_pipes()
    command = ["bash", "-c", "setsid sleep 5 & echo done"]
    events = [e async for e in runner._run_process(command, str(tmp_path), {"PATH": os.environ["PATH"]}, "r1")]
    assert [e.message for e in events if e.type == "log"] == ["done"] and events[-1].returncode == 0
    await asyncio.sleep(0)  # a transport closes its file on the next loop turn
    assert _open_pipes() == before


@needs_proc
async def test_a_second_cancel_still_closes_our_end_of_the_pipe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from argus_forge import runner

    procs: list[asyncio.subprocess.Process] = []
    spawn = asyncio.create_subprocess_exec

    async def recording(*args: str, **kwargs: object) -> asyncio.subprocess.Process:
        procs.append(await spawn(*args, **kwargs))
        return procs[-1]

    monkeypatch.setattr(runner.asyncio, "create_subprocess_exec", recording)
    ready = asyncio.Event()
    before = _open_pipes()

    async def consume() -> None:
        command = ["bash", "-c", "trap '' TERM; echo ready; sleep 30"]
        async for _ in runner._run_process(command, str(tmp_path), {"PATH": os.environ["PATH"]}, "r1"):
            ready.set()

    task = asyncio.create_task(consume())
    await asyncio.wait_for(ready.wait(), timeout=10)
    task.cancel()
    await asyncio.sleep(0.2)  # inside the SIGTERM grace
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task, timeout=10)
    await asyncio.wait_for(procs[0].wait(), timeout=10)
    assert _open_pipes() == before


@pytest.mark.parametrize("link", ["forge", "forge/diffusers", "forge/diffusers/train.sh"])
def test_a_launcher_linked_from_outside_the_export_is_refused(tmp_path: Path, link: str) -> None:
    """The export's contents are untrusted: a link in it must not choose the script /run executes."""
    export = forge_stub(tmp_path / "root", "diffusers", "true\n")
    ran = tmp_path / "ran"
    planted = export / link
    outside = tmp_path / "outside"
    shutil.move(planted, outside)
    script = outside if outside.is_file() else next(outside.rglob("train.sh"))
    script.write_text(f"touch {ran}\n", encoding="utf-8")
    planted.symlink_to(outside)
    req = RunRequest(export_dir=str(export), trainer="diffusers")
    with pytest.raises(ForgeError, match="is not under"):
        prepare_run(req)
    app = create_app(host="127.0.0.1", export_root=str(tmp_path / "root"))
    with TestClient(app, raise_server_exceptions=False) as client:
        resp = client.post("/run", json={"export_dir": str(export), "trainer": "diffusers"})
        assert resp.status_code == 400, resp.text
        assert client.get("/runs").json() == []
    assert not ran.exists()
