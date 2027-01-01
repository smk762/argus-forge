"""Model-based test of the run registry (``argus_forge.server.jobs``): hypothesis runs random sequences of
starts, log lines, exits, errors, cancels, viewers and restarts against a small model of what each should do,
and checks the registry, the saved records and every viewer's stream against the model after each step.

Nothing trains: ``astream_run`` is replaced by a stream the test feeds, so a "trainer" logs and exits when a
rule says so. The event window and the number of finished runs kept are shrunk, so both bounds are reached
within a few steps.

Example tests cover the known paths one by one; this checks that no order of them breaks the rules:
- a run that was still running when the server went away is restored ``failed``; a graceful stop saves it
  ``cancelled``
- a terminal status, its return code and its end time never change (a late or repeated cancel included)
- after every start and every restore at most ``MAX_FINISHED_JOBS`` finished runs are kept, the most recently
  ended ones, and a running one is never dropped
- a viewer gets ``start`` first and exactly once, then events in the order they were published with none
  repeated, however far behind it reads, and its stream ends when the run does
- with a state dir, the saved records always equal the registry
"""

from __future__ import annotations

import asyncio
import shutil
import sys
import tempfile
import threading
from collections.abc import AsyncIterator, Coroutine
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from conftest import trust_stub
from hypothesis import settings
from hypothesis import strategies as st
from hypothesis.stateful import (
    RuleBasedStateMachine,
    initialize,
    invariant,
    precondition,
    rule,
    run_state_machine_as_test,
)

from argus_forge.models import RunArtifact, RunEvent, RunRequest
from argus_forge.server import jobs
from argus_forge.server.jobs import INTERRUPTED_MESSAGE, Job, JobRegistry, RunStore

WINDOW = 4  # events a run keeps for viewers (MAX_BUFFERED_EVENTS, shrunk)
KEPT = 3  # finished runs the registry keeps (MAX_FINISHED_JOBS, shrunk)
# The model's own copy of the rule, not the code's constant: every status but this one is final.
RUNNING = "running"
CANCEL_MESSAGE = "run cancelled"
LORA = RunArtifact(path="/model/out.safetensors", sha256="0" * 64, size_bytes=1)

Shape = tuple[str, str | None, int | None]  # an event as the model keeps it: type, message, returncode
START: Shape = ("start", None, None)
PARK, END = "park", "end"


@dataclass(eq=False)
class _Run:
    job: Job
    dry: bool
    events: list[Shape] = field(default_factory=list)  # everything published, in order
    stepped: bool = False  # whether its task has taken a first step (and so published `start`)
    status: str = RUNNING
    returncode: int | None = None
    message: str | None = None
    ended_at: str | None = None
    has_lora: bool = False

    @property
    def run_id(self) -> str:
        return self.job.run_id


@dataclass(eq=False)
class _View:
    run: _Run
    stream: AsyncIterator[RunEvent]
    pos: int | None = None  # index of the next event to read; None until the first pull
    sent_start: bool = False
    got: list[int] = field(default_factory=list)  # index of each event received
    pending: asyncio.Task[RunEvent] | None = None  # a pull parked at the head of the stream
    ended: bool = False


def _shape(ev: RunEvent) -> Shape:
    return (ev.type, ev.message, ev.returncode)


class RunsModel(RuleBasedStateMachine):
    base: Path  # set by the test: where each example's export and state dirs go

    def __init__(self) -> None:
        super().__init__()
        self.loop = asyncio.new_event_loop()
        self.tmp = Path(tempfile.mkdtemp(prefix="runs-model-", dir=self.base))
        self.export = self.tmp / "exp"
        kohya = self.export / "forge" / "kohya"
        kohya.mkdir(parents=True)
        (kohya / "train.sh").write_text("#!/usr/bin/env bash\nexit 0\n", encoding="utf-8")
        (kohya / "config.toml").write_text('output_dir = "output"\noutput_name = "stub"\n', encoding="utf-8")
        (kohya / "dataset.toml").write_text("# stub dataset\n", encoding="utf-8")
        trust_stub(self.export, "kohya")
        self.patch = pytest.MonkeyPatch()
        self.patch.setattr(jobs, "astream_run", self._stream)
        # The LoRA is hashed between a run's `exit` event and its final status; a rule can hold it there.
        self.lora_ready = threading.Event()
        self.lora_ready.set()
        self.patch.setattr(jobs, "lora_artifact", lambda _req, **_kw: LORA if self.lora_ready.wait(5) else None)
        self.patch.setattr(jobs, "MAX_BUFFERED_EVENTS", WINDOW)
        self.patch.setattr(jobs, "MAX_FINISHED_JOBS", KEPT)
        self.feeds: dict[str, asyncio.Queue[tuple[str, Any]]] = {}
        self.runs: list[_Run] = []
        self.views: list[_View] = []
        self.state_dir: Path | None = None
        self.registry = JobRegistry(None)
        self.generation = 0
        self.lines = 0
        self.ended_since_trim = 0

    def teardown(self) -> None:
        self.lora_ready.set()
        try:
            # Whatever state a failed example left: end every task, then every stream still open.
            async def stop() -> None:
                tasks = asyncio.all_tasks() - {asyncio.current_task()}
                for task in tasks:
                    task.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)

            self.loop.run_until_complete(stop())
            self.loop.run_until_complete(self.loop.shutdown_asyncgens())
        finally:
            self.loop.close()
            self.patch.undo()
            shutil.rmtree(self.tmp, ignore_errors=True)

    # --- the fake trainer and the loop ---

    async def _stream(
        self, req: RunRequest, *, run_id: str, resolved: tuple[list[str], str], **_: object
    ) -> AsyncIterator[RunEvent]:
        """Stands in for ``runner.astream_run``: ``start``, then whatever the rules feed it. No process."""
        command, cwd = resolved
        yield RunEvent(run_id=run_id, type="start", command=command, cwd=cwd)
        if req.dry_run:
            return
        feed = self.feeds[run_id]
        while True:
            kind, value = await feed.get()
            if kind == "log":
                yield RunEvent(run_id=run_id, type="log", message=value)
            elif kind == "exit":
                yield RunEvent(run_id=run_id, type="exit", returncode=value)
                return
            else:
                yield RunEvent(run_id=run_id, type="error", message=value)
                return

    def run(self, coro: Coroutine[Any, Any, Any]) -> Any:
        return self.loop.run_until_complete(asyncio.wait_for(coro, timeout=5))

    async def _turn(self) -> None:
        for _ in range(6):
            await asyncio.sleep(0)

    async def _until_ended(self, job: Job) -> None:
        for _ in range(5000):
            if job.finished:
                return
            await asyncio.sleep(0.001)
        raise AssertionError(f"run {job.run_id} never ended")

    def _ended(self, run: _Run, status: str) -> None:
        run.status = status
        run.ended_at = run.job.ended_at
        assert run.ended_at is not None
        self.ended_since_trim += 1

    def _settle(self) -> None:
        """Let every task run until it waits, then bring the model and the parked viewers up to date."""
        self.run(self._turn())
        for run in self.runs:
            if not run.stepped and run.status == RUNNING:
                run.stepped = True
                run.events.append(START)
                if run.dry:  # a dry run ends straight after `start`, with no terminal event
                    self.run(self._until_ended(run.job))
                    self._ended(run, "succeeded")
        self.run(self._turn())
        for view in self.views:
            if view.pending is None:
                continue
            want = self._next(view, peek=True)
            if want == PARK:
                assert not view.pending.done(), "a viewer was handed something the run never published"
                continue
            assert view.pending.done(), "a parked viewer was not woken"
            task, view.pending = view.pending, None
            if want == END:
                assert isinstance(task.exception(), StopAsyncIteration)
                view.ended = True
            else:
                self._received(view, task.result())

    # --- the viewer model: a cursor over the run's events, bounded by the window ---

    def _next(self, view: _View, *, peek: bool = False) -> Shape | str:
        """What *view*'s next pull must give: an event, END, or PARK (nothing to read yet)."""
        events = view.run.events
        oldest = max(0, len(events) - WINDOW)
        pos = oldest if view.pos is None else view.pos
        if pos >= len(events):
            if not peek:
                view.pos = pos
            return PARK if view.run.status == RUNNING else END
        pos = max(pos, oldest)  # fell out of the window: resume at its oldest event
        if not view.sent_start and pos > 0:
            index, after = 0, pos  # `start` is kept aside and handed over first, once
        else:
            index, after = pos, pos + 1
        if not peek:
            view.pos, view.sent_start = after, True
            view.got.append(index)
        return events[index]

    def _received(self, view: _View, ev: RunEvent) -> None:
        want = self._next(view)
        assert _shape(ev) == want, f"viewer got {_shape(ev)}, expected {want}"
        assert ev.run_id == view.run.run_id

    def _drop(self, view: _View) -> None:
        if view.pending is not None and not view.pending.done():
            view.pending.cancel()
            self.loop.run_until_complete(asyncio.gather(view.pending, return_exceptions=True))
        view.pending = None
        self.loop.run_until_complete(view.stream.aclose())

    # --- eviction ---

    def _check_trim(self) -> None:
        """After a start or a restore: at most KEPT finished runs, the most recently ended, and no running one gone."""
        gone = [run for run in self.runs if self.registry.get(run.run_id) is None]
        ended = [run for run in self.runs if run.status != RUNNING]
        kept = [run for run in ended if run not in gone]
        assert all(run.status != RUNNING for run in gone), "a running run was dropped"
        assert len(kept) == min(len(ended), KEPT)
        if gone and kept:

            def when(run: _Run) -> datetime:
                return datetime.fromisoformat(run.ended_at or "")

            assert max(map(when, gone)) <= min(map(when, kept)), "a run was dropped ahead of an older one"
        if self.state_dir is not None:
            for run in gone:
                assert not (self.state_dir / "runs" / f"{run.run_id}.json").exists()
        self.runs = [run for run in self.runs if run not in gone]
        self.ended_since_trim = 0

    # --- rules ---

    @initialize(keep_records=st.booleans())
    def boot(self, keep_records: bool) -> None:
        if keep_records:
            self.state_dir = self.tmp / "state-0"
            self.registry = JobRegistry(self.state_dir)

    @rule(dry=st.booleans(), cancel_at_once=st.booleans(), viewers=st.integers(min_value=0, max_value=2))
    def start(self, dry: bool, cancel_at_once: bool, viewers: int) -> None:
        self._settle()
        req = RunRequest(export_dir=str(self.export), trainer="kohya", dry_run=dry)

        async def go() -> Job:
            job = self.registry.start(req, ["bash", "train.sh"], str(self.export))
            self.feeds[job.run_id] = asyncio.Queue()
            # The only moment a dry run is still running (it ends at its first step, before any invariant is
            # checked), so the only place to see that it holds no slot while a real run does.
            assert (job in self.registry.active_runs()) == (not dry)
            if cancel_at_once:  # no await since start(): the run's task has not taken its first step
                await job.cancel()
            return job

        run = _Run(self.run(go()), dry)
        self.runs.append(run)
        self._check_trim()  # start() trims while the new run is still running, whatever happens to it next
        if cancel_at_once:
            run.stepped = True  # cancelled before it ever ran: nothing was published, and nothing will be
            self._ended(run, "cancelled")
        self._settle()
        for _ in range(viewers):  # most runs are watched from the start, as POST /run's own stream does
            self.views.append(_View(run, run.job.subscribe()))
            self._pull(self.views[-1], 1)
        self._settle()

    @precondition(lambda self: any(run.status == RUNNING for run in self.runs))
    @rule(pick=st.integers(min_value=0), burst=st.integers(min_value=1, max_value=WINDOW + 2), join=st.booleans())
    def log(self, pick: int, burst: int, join: bool) -> None:
        self._settle()
        live = [run for run in self.runs if run.status == RUNNING]
        if not live:
            return
        run = live[pick % len(live)]
        for _ in range(burst):  # more than the window in one go drops a slow viewer's oldest events
            self.lines += 1
            self.feeds[run.run_id].put_nowait(("log", f"line {self.lines}"))
            run.events.append(("log", f"line {self.lines}", None))
        self._settle()
        if join:  # a viewer arriving now, perhaps after `start` has left the window
            self.views.append(_View(run, run.job.subscribe()))
            self._pull(self.views[-1], 2)
            self._settle()

    @precondition(lambda self: any(run.status == RUNNING for run in self.runs))
    @rule(pick=st.integers(min_value=0), how=st.sampled_from([0, 0, 3, "error"]), slow_lora=st.booleans())
    def end(self, pick: int, how: int | str, slow_lora: bool) -> None:
        self._settle()
        live = [run for run in self.runs if run.status == RUNNING]
        if not live:
            return
        run = live[pick % len(live)]
        if how == "error":
            run.message = "could not launch the trainer"
            self.feeds[run.run_id].put_nowait(("error", run.message))
            run.events.append(("error", run.message, None))
        else:
            self.feeds[run.run_id].put_nowait(("exit", how))
            run.events.append(("exit", None, how))
            if how == 0 and slow_lora:
                # The trainer has exited and its LoRA is still being hashed: viewers read up to `exit` and
                # wait there, and the run is not `succeeded` (nor anything final) until the LoRA is set.
                self.lora_ready.clear()
                self._settle()
                for view in self.views:
                    self._pull(view, WINDOW + 1)
                self._settle()
                assert run.job.status == RUNNING and run.job.lora is None and run.job.returncode == 0
                self.lora_ready.set()
            run.returncode, run.has_lora = how, how == 0
        self.run(self._until_ended(run.job))
        self._ended(run, "succeeded" if how == 0 else "failed")
        self._settle()

    @precondition(lambda self: self.runs)
    @rule(pick=st.integers(min_value=0), twice=st.booleans())
    def cancel(self, pick: int, twice: bool) -> None:
        self._settle()
        run = self.runs[pick % len(self.runs)]

        async def go() -> None:
            await asyncio.gather(*(run.job.cancel() for _ in range(2 if twice else 1)))

        self.run(go())
        if run.status == RUNNING:
            run.message = CANCEL_MESSAGE
            run.events.append(("cancelled", CANCEL_MESSAGE, None))
            self._ended(run, "cancelled")
        self._settle()

    @precondition(lambda self: self.runs)
    @rule(pick=st.integers(min_value=0))
    def watch(self, pick: int) -> None:
        run = self.runs[pick % len(self.runs)]
        self.views.append(_View(run, run.job.subscribe()))

    @precondition(lambda self: self.views)
    @rule(pick=st.integers(min_value=0), pulls=st.integers(min_value=1, max_value=WINDOW + 3))
    def read(self, pick: int, pulls: int) -> None:
        self._settle()
        self._pull(self.views[pick % len(self.views)], pulls)
        self._settle()

    @precondition(lambda self: self.views)
    @rule(pulls=st.integers(min_value=1, max_value=2))
    def everyone_reads(self, pulls: int) -> None:
        self._settle()
        for view in self.views:
            self._pull(view, pulls)
        self._settle()

    def _pull(self, view: _View, pulls: int) -> None:
        for _ in range(pulls):
            if view.ended or view.pending is not None:
                break
            want = self._next(view, peek=True)
            if want == PARK:
                self._next(view)  # the pull starts here, so this is where its cursor is set
                view.pending = self.loop.create_task(view.stream.__anext__())
            elif want == END:
                with pytest.raises(StopAsyncIteration):
                    self.run(view.stream.__anext__())
                view.ended = True
            else:
                self._received(view, self.run(view.stream.__anext__()))

    @precondition(lambda self: any(view.run.status == RUNNING for view in self.views))
    @rule(pick=st.integers(min_value=0), extra=st.integers(min_value=1, max_value=3), pulls=st.integers(1, 3))
    def fall_behind(self, pick: int, extra: int, pulls: int) -> None:
        """A viewer that stops reading while the run logs more than the window holds, then reads again."""
        self._settle()
        behind = [view for view in self.views if view.run.status == RUNNING]
        if not behind:
            return
        view = behind[pick % len(behind)]
        for _ in range(WINDOW + extra):
            self.lines += 1
            self.feeds[view.run.run_id].put_nowait(("log", f"line {self.lines}"))
            view.run.events.append(("log", f"line {self.lines}", None))
        self._settle()
        self._pull(view, pulls)
        self._settle()

    @precondition(lambda self: self.views)
    @rule(pick=st.integers(min_value=0))
    def stop_watching(self, pick: int) -> None:
        self._settle()
        self._drop(self.views.pop(pick % len(self.views)))

    @rule(graceful=st.booleans())
    def restart(self, graceful: bool) -> None:
        self._settle()
        old, old_dir = self.registry, self.state_dir
        for view in self.views:
            self._drop(view)
        self.views = []
        if graceful:
            self.run(old.shutdown())
            for run in self.runs:
                if run.status == RUNNING:
                    run.message = CANCEL_MESSAGE
                    run.events.append(("cancelled", CANCEL_MESSAGE, None))
                    self._ended(run, "cancelled")
        elif old_dir is not None:
            # A crash: the new process reads the records as they are, and nothing of the old one runs again.
            # The old runs are stopped afterwards, writing to the directory the new registry no longer reads.
            self.generation += 1
            self.state_dir = self.tmp / f"state-{self.generation}"
            if old_dir.is_dir():  # made by the first save
                shutil.copytree(old_dir, self.state_dir)
        restored_at = datetime.now(UTC).isoformat()
        self.registry = JobRegistry(self.state_dir)
        before, self.runs = self.runs, []
        for was in before if self.state_dir is not None else []:  # no state dir: nothing survives a restart
            job = self.registry.get(was.run_id)
            if job is None:
                # For _check_trim to judge: it must have been dropped as one too many. One that was in flight
                # was closed as failed first, no earlier than this restore began.
                if was.status == RUNNING:
                    was.status, was.ended_at = "failed", restored_at
                self.runs.append(was)
                continue
            run = _Run(job, was.dry, [START], True, was.status, was.returncode, was.message, was.ended_at, was.has_lora)
            if was.status == RUNNING:
                # In flight when the server went away: its outcome is unknown, so it is failed, never running.
                run.status, run.message, run.ended_at = "failed", INTERRUPTED_MESSAGE, job.ended_at
                run.events.append(("error", INTERRUPTED_MESSAGE, None))
            elif was.status == "cancelled":
                run.events.append(("cancelled", was.message, None))
            elif was.returncode is not None:
                run.events.append(("exit", None, was.returncode))
            elif was.status == "failed":
                run.events.append(("error", was.message, None))
            assert job.started_at == was.job.started_at
            self.runs.append(run)
        self._check_trim()
        if not graceful:
            self.run(old.shutdown())
            if old_dir is not None:
                shutil.rmtree(old_dir, ignore_errors=True)

    # --- invariants ---

    @invariant()
    def the_registry_matches_the_model(self) -> None:
        assert {job.run_id for job in self.registry.list()} == {run.run_id for run in self.runs}
        for run in self.runs:
            job = self.registry.get(run.run_id)
            assert job is run.job
            assert job.status == run.status, run.run_id
            assert job.finished == (run.status != RUNNING)
            # A final status, its return code and its end time stay as they were first seen.
            assert job.ended_at == run.ended_at and job.returncode == run.returncode and job.message == run.message
            # A poller that sees `succeeded` sees the LoRA too.
            assert (job.lora is not None) == run.has_lora

    @invariant()
    def finished_runs_are_bounded(self) -> None:
        ended = sum(1 for job in self.registry.list() if job.finished)
        # Trimmed to KEPT at each start and restore; in between, only runs that ended since can add to it.
        assert ended <= KEPT + self.ended_since_trim

    @invariant()
    def only_real_running_runs_hold_a_slot(self) -> None:
        holding = {job.run_id for job in self.registry.active_runs()}
        assert holding == {run.run_id for run in self.runs if run.status == RUNNING and not run.dry}

    @invariant()
    def the_saved_records_match_the_registry(self) -> None:
        if self.state_dir is None:
            return
        saved = {state.run_id: state for state in RunStore(self.state_dir).load()}
        assert saved == {run.run_id: run.job.state() for run in self.runs}

    @invariant()
    def every_viewer_saw_start_first_once_then_events_in_order(self) -> None:
        for view in self.views:
            if view.got:
                assert view.got[0] == 0 and view.got == sorted(set(view.got))


_NO_BASE = object()


@pytest.mark.parametrize("had_base", [False, True], ids=["no-base-before", "base-before"])
@pytest.mark.parametrize("fails", [False, True], ids=["run-ok", "run-raises"])
def test_runs_model_does_not_leave_its_base_directory_set(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, had_base: bool, fails: bool
) -> None:
    # Run the real test body with the state machine stubbed out: no example runs, and the stub can fail.
    before: object = tmp_path / "before" if had_base else _NO_BASE
    if had_base:
        monkeypatch.setattr(RunsModel, "base", before, raising=False)
    else:
        monkeypatch.delattr(RunsModel, "base", raising=False)
    seen: list[object] = []

    def fake_run(machine: type[RuleBasedStateMachine], *, settings: object) -> None:
        seen.append(getattr(machine, "base", None))
        if fails:
            raise RuntimeError("stub failure")

    monkeypatch.setattr(sys.modules[__name__], "run_state_machine_as_test", fake_run)
    if fails:
        with pytest.raises(RuntimeError, match="stub failure"):
            test_no_sequence_of_run_events_breaks_the_registry(tmp_path)
    else:
        test_no_sequence_of_run_events_breaks_the_registry(tmp_path)
    assert seen == [tmp_path], "the base directory must be set while the state machine runs"
    assert RunsModel.__dict__.get("base", _NO_BASE) is before, "RunsModel.base must be restored afterwards"


def test_no_sequence_of_run_events_breaks_the_registry(tmp_path: Path) -> None:
    previous = getattr(RunsModel, "base", None)
    RunsModel.base = tmp_path
    # An example is cheap (no process, no HTTP), and a rare interleaving needs many: 300, or 1500 under `deep`.
    examples = max(300, settings.default.max_examples // 2)
    try:
        run_state_machine_as_test(
            RunsModel, settings=settings(max_examples=examples, stateful_step_count=30, deadline=None)
        )
    finally:
        if previous is None:
            del RunsModel.base
        else:
            RunsModel.base = previous
