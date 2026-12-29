"""Model-based test of ``Idempotency-Key`` on ``POST /run``: hypothesis runs random sequences of keyed and
unkeyed requests, runs ending, time passing and restarts against a small model of what each should answer,
and checks the server's records (in memory and in the state directory) against the model after each step.

The clock is the test's own (the store's ``clock`` argument), so a day passes in one step. Nothing trains:
``astream_run`` is replaced by a stream that ends when a rule says so.

Example tests cover the known paths one by one; this checks that no order of them breaks the rules:
- the same key with the same request returns the run the first request started, and says it is a replay
- the same key with a different request is a 409 and starts nothing
- a key is remembered for the retention window, and for as long as its run is active however long that is
- an expired key whose run has ended is forgotten at the next keyed request, and may then start a new run
- a request refused because another run is active records no key
- the records survive a restart: what a fresh store loads from the state directory is what the server holds
"""

from __future__ import annotations

import asyncio
import shutil
import tempfile
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from conftest import forge_stub
from fastapi.testclient import TestClient
from hypothesis import settings
from hypothesis import strategies as st
from hypothesis.stateful import RuleBasedStateMachine, invariant, precondition, rule, run_state_machine_as_test

from argus_forge.models import RunEvent, RunRequest
from argus_forge.server import app as app_module
from argus_forge.server import create_app, jobs
from argus_forge.server.idempotency import IdempotencyStore, key_hash

KEY_HEADER = "Idempotency-Key"
REPLAYED = "idempotent-replayed"
RETENTION_S = 100.0
KEYS = ("key-a", "key-b", "key-c")
# Three requests that differ, so three fingerprints; `respelled` sends one with its keys in another order. Two
# `env` keys, because only the order inside `env` reaches the fingerprint (the fields come out in the model's order).
BODIES = (
    {},
    {"env": {"CUDA_VISIBLE_DEVICES": "0", "HF_HUB_OFFLINE": "1"}},
    {"env": {"CUDA_VISIBLE_DEVICES": "1", "HF_HUB_OFFLINE": "1"}},
)
START_OF_TIME = datetime(2026, 1, 1, tzinfo=UTC)

keys = st.sampled_from(KEYS)
bodies = st.integers(min_value=0, max_value=len(BODIES) - 1)


@dataclass
class _Record:
    """What the model remembers for a key: the request it came with, the run it started, and when."""

    body: int
    run_id: str
    created: datetime


class IdempotentRuns(RuleBasedStateMachine):
    base: Path  # set by the test: where each example's export and state dirs go

    def __init__(self) -> None:
        super().__init__()
        self.tmp = Path(tempfile.mkdtemp(prefix="idempotency-model-", dir=self.base))
        self.export = forge_stub(self.tmp, "kohya", "exit 0\n")  # never executed: the stream below stands in
        self.state_dir = self.tmp / "state"
        self.now = START_OF_TIME
        self.outcome: dict[str, int] = {}  # run id -> the return code its "trainer" should exit with
        self.records: dict[str, _Record] = {}
        self.status: dict[str, str] = {}  # run id -> status, for every run the server should still know
        self.patch = pytest.MonkeyPatch()
        self.patch.setattr(jobs, "astream_run", self._stream)
        # create_app builds its own store; hand it the test's clock through the store's own argument.
        self.patch.setattr(
            app_module,
            "IdempotencyStore",
            lambda state_dir, retention_s: IdempotencyStore(state_dir, retention_s, clock=lambda: self.now),
        )
        self.client: TestClient | None = None
        self._boot()

    def _boot(self) -> None:
        app = create_app(
            host="127.0.0.1",
            export_root=str(self.tmp),
            state_dir=str(self.state_dir),
            idempotency_retention_s=RETENTION_S,
        )
        self.client = TestClient(app)
        self.client.__enter__()

    def _halt(self) -> None:
        if self.client is not None:
            client, self.client = self.client, None
            client.__exit__(None, None, None)

    def teardown(self) -> None:
        try:
            self._halt()
        finally:
            self.patch.undo()
            shutil.rmtree(self.tmp, ignore_errors=True)

    async def _stream(
        self, req: RunRequest, *, run_id: str, resolved: tuple[list[str], str], **_: object
    ) -> AsyncIterator[RunEvent]:
        """Stands in for ``runner.astream_run``: ``start``, then ``exit`` once a rule sets the outcome. No process."""
        command, cwd = resolved
        yield RunEvent(run_id=run_id, type="start", command=command, cwd=cwd)
        while run_id not in self.outcome:
            await asyncio.sleep(0.001)
        yield RunEvent(run_id=run_id, type="exit", returncode=self.outcome[run_id])

    # --- the model ---

    def _active(self) -> str | None:
        return next((run_id for run_id, status in self.status.items() if status == "running"), None)

    def _expired(self, record: _Record) -> bool:
        return self.now - record.created > timedelta(seconds=RETENTION_S)

    def _forget_expired(self) -> None:
        """What every keyed request does first: forget each expired key whose run is no longer active."""
        for key in [
            k for k, rec in self.records.items() if self._expired(rec) and self.status[rec.run_id] != "running"
        ]:
            del self.records[key]

    def _body(self, body: int, *, respelled: bool = False) -> dict:
        full = {"export_dir": str(self.export), "trainer": "kohya", **BODIES[body]}
        if not respelled:
            return full
        return {
            name: dict(reversed(value.items())) if isinstance(value, dict) else value
            for name, value in reversed(full.items())
        }

    def _wait_until_ended(self, run_id: str) -> str:
        assert self.client is not None
        for _ in range(4000):
            status = self.client.get(f"/run/{run_id}").json()["status"]
            if status != "running":
                return status
            time.sleep(0.002)
        raise AssertionError(f"run {run_id} never ended")

    # --- rules ---

    @rule(key=keys, body=bodies, respelled=st.booleans())
    def post_with_a_key(self, key: str, body: int, respelled: bool) -> None:
        assert self.client is not None
        self._forget_expired()
        known = self.records.get(key)
        blocker = self._active()
        resp = self.client.post("/run", json=self._body(body, respelled=respelled), headers={KEY_HEADER: key})
        if known is not None and known.body != body:
            # Used before for a different request: refused, with no code (that is the active-run 409's).
            assert resp.status_code == 409 and "code" not in resp.json(), resp.text
            assert REPLAYED not in resp.headers
        elif known is not None:
            # A retry: the run the first request started, as it is now, whatever else is running.
            assert resp.status_code == 202, resp.text
            assert resp.headers[REPLAYED] == "true"
            assert resp.json()["run_id"] == known.run_id
            assert resp.json()["status"] == self.status[known.run_id]
        elif blocker is not None:
            # A new key while another run is active: refused, and the key is not recorded.
            assert resp.status_code == 409 and resp.json()["code"] == "run_active", resp.text
            assert resp.json()["active_run"]["run_id"] == blocker
        else:
            assert resp.status_code == 202 and REPLAYED not in resp.headers, resp.text
            run_id = resp.json()["run_id"]
            assert run_id not in self.status, "a new key was answered with an old run"
            self.status[run_id] = "running"
            self.records[key] = _Record(body, run_id, self.now)

    @rule(body=bodies)
    def post_without_a_key(self, body: int) -> None:
        assert self.client is not None
        blocker = self._active()
        resp = self.client.post("/run", json=self._body(body))
        assert REPLAYED not in resp.headers
        if blocker is not None:
            assert resp.status_code == 409 and resp.json()["code"] == "run_active", resp.text
        else:
            assert resp.status_code == 202, resp.text
            assert resp.json()["run_id"] not in self.status
            self.status[resp.json()["run_id"]] = "running"

    @precondition(lambda self: self._active() is not None)
    @rule(returncode=st.sampled_from([0, 3]))
    def the_run_ends(self, returncode: int) -> None:
        run_id = self._active()
        assert run_id is not None
        self.outcome[run_id] = returncode
        self.status[run_id] = "succeeded" if returncode == 0 else "failed"
        assert self._wait_until_ended(run_id) == self.status[run_id]

    @precondition(lambda self: self._active() is not None)
    @rule()
    def the_run_is_cancelled(self) -> None:
        assert self.client is not None
        run_id = self._active()
        assert self.client.post(f"/run/{run_id}/cancel").json()["status"] == "cancelled"
        self.status[run_id] = "cancelled"

    @rule(seconds=st.sampled_from([1.0, RETENTION_S / 2, RETENTION_S, RETENTION_S + 1, 10 * RETENTION_S]))
    def time_passes(self, seconds: float) -> None:
        self.now += timedelta(seconds=seconds)

    @rule()
    def restart(self) -> None:
        # A graceful stop cancels the active run and saves it that way; keys and runs are read back from disk.
        self._halt()
        for run_id, status in self.status.items():
            if status == "running":
                self.status[run_id] = "cancelled"
        self._boot()

    # --- invariants ---

    @invariant()
    def the_runs_match_the_model(self) -> None:
        assert self.client is not None
        assert {run["run_id"]: run["status"] for run in self.client.get("/runs").json()} == self.status
        assert sum(1 for status in self.status.values() if status == "running") <= 1

    @invariant()
    def the_saved_keys_match_the_model(self) -> None:
        # Between keyed requests nothing is forgotten, so the model's records are exactly what is on disk. A
        # fresh store, loaded the way a restart loads it, must hold those and nothing else.
        loaded = IdempotencyStore(self.state_dir, RETENTION_S, clock=lambda: self.now)
        saved = {path.stem for path in (self.state_dir / "idempotency").glob("*.json")}
        assert saved == {key_hash(key) for key in self.records}
        for key in KEYS:
            record, want = loaded.get(key_hash(key)), self.records.get(key)
            if want is None:
                assert record is None
                continue
            assert record is not None and record.run_id == want.run_id
            assert datetime.fromisoformat(record.created_at) == want.created
            assert loaded.expired(record) == self._expired(want)


def test_no_sequence_of_requests_starts_a_second_run_for_a_key(tmp_path: Path) -> None:
    IdempotentRuns.base = tmp_path
    examples = max(100, settings.default.max_examples // 10)  # each step is an HTTP request; `deep` hunts with 300
    run_state_machine_as_test(
        IdempotentRuns, settings=settings(max_examples=examples, stateful_step_count=25, deadline=None)
    )
