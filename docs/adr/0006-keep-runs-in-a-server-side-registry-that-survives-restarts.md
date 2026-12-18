---
status: proposed
date: 2026-07-06
deciders: [smk762]
supersedes: []
superseded-by: []
tags: [server, runs, persistence]
---

# 0006. Keep runs in a server-side registry that outlives the connection and survives restarts

## Context and problem

The first `POST /run` streamed the trainer's NDJSON events inline, and a run lived only as long as the HTTP
connection that started it; a disconnect killed the trainer (smk762/argus-forge#12, #13). Training takes hours, so a
closed tab or a page refresh ended it, and there was no way to query a run's status, reconnect to its stream, or
cancel it deliberately (smk762/argus-forge#13). The `run_id` was advertised as the join key for argus-proof, but
nothing server-side recorded it: "A join key with no record to join against is half a contract"
(smk762/argus-forge#13).

The registry that fixed this was in memory, so a restart forgot every run (smk762/argus-forge#14, "Deferred";
smk762/argus-forge#52).

## Decision drivers

- argus-proof needs a run's terminal status and return code by `run_id` after the stream is gone
  (smk762/argus-forge#13, "Why").
- A long run has to survive a dropped connection and be re-attachable from the UI (smk762/argus-forge#13).
- A run must still be stoppable on purpose, and a cancelled run must not leave a trainer on the GPU
  (smk762/argus-forge#13; smk762/argus-forge#51, "Stopping trainers").
- A restart lost runs that callers such as argus-mint depended on (smk762/argus-forge#52).

## Considered options

1. **`POST /run` starts a background job and returns its `RunState` (202); viewers attach with
   `GET /run/{id}/stream`.** Chosen; it also makes the behaviour testable, because TestClient cannot exercise a
   mid-stream disconnect (smk762/argus-forge#14, "Design decision").
2. **`POST /run` keeps streaming inline as an attached viewer, but the run no longer dies with it.** Proposed in
   smk762/argus-forge#13, "Proposed shape"; #14 chose option 1 instead.
3. **Persist only terminal metadata to `forge/<trainer>/run.json` beside the export.** Offered as optional in
   smk762/argus-forge#13. What shipped instead is a server state dir (smk762/argus-forge#55); why is not recorded.

## Decision

- `server/jobs.py` `JobRegistry` holds a `Job` per run. Each `Job` drives `runner.astream_run` on a background task,
  fans events to a bounded buffer and live subscribers, and cancels by killing the trainer's process group
  (smk762/argus-forge#14, #51). A client going away drops a viewer, never the run (README.md "Server (argus-studio
  integration)").
- Routes: `POST /run`, `GET /runs`, `GET /run/{id}`, `GET /run/{id}/stream`, `POST /run/{id}/cancel`, and
  `GET /run/{id}/lora` (smk762/argus-forge#14, #55).
- With `--state-dir` or `ARGUS_FORGE_STATE_DIR`, `RunStore` saves each `RunState` as `runs/<run_id>.json` on start and
  finish, atomically, and reloads them at startup, keeping the newest 64 finished runs (smk762/argus-forge#55). The
  record is fsynced before its rename and the directory after (commit b04422b). The image sets the state dir and the
  compose file mounts a volume there. Unset, runs are in memory only (smk762/argus-forge#55).
- A record still `running` at startup is restored as `failed`, with a message saying its outcome is unknown
  (`Job.restore`; smk762/argus-forge#55).
- The CLI's `argus-forge run` streams in the foreground and does not use the registry (smk762/argus-forge#14).
- Checked by `test_lora::test_runs_survive_a_restart`, `::test_a_run_in_flight_at_a_crash_is_restored_failed`,
  `::test_a_record_is_fsynced_before_its_rename_and_the_rename_after`,
  `test_runner::test_cancelled_run_kills_the_process` and `test_jobs::test_double_cancel_does_not_orphan_the_trainer`
  (INVARIANTS.md).

## Consequences

- Good: a run's status, return code and LoRA can be fetched by `run_id` after the connection, or the server, has gone.
- Bad: the event log is not saved; a restored run's stream replays only `start` and its terminal event
  (smk762/argus-forge#55).
- Bad: a run in flight at a crash is reported `failed`, with its outcome unknown (smk762/argus-forge#55). Because
  the trainer runs in its own session, a restart may leave it running detached (smk762/argus-forge#14, "Deferred");
  the sources don't say whether anything has closed that since.
- Bad: the CLI management commands proposed in smk762/argus-forge#13 (`runs`, `--attach`, `--cancel`) were deferred
  (smk762/argus-forge#14).

## When to revisit

Not recorded.

## Sources

- smk762/argus-forge#12 (2026-07-06), the `run` verb.
- smk762/argus-forge#13 (2026-07-06), the registry issue and its proposed shape.
- smk762/argus-forge#14 (2026-07-21), the registry, "Design decision" and "Deferred".
- smk762/argus-forge#51 (2026-11-18), "Stopping trainers".
- smk762/argus-forge#52, smk762/argus-forge#55 (2026-11-20), the state dir and crash restore.
- Commit b04422b, "fix(jobs): fsync a run record before its rename and the directory after".
- README.md "Server (argus-studio integration)"; INVARIANTS.md (cancel, restart and `lora` rows).
- `src/argus_forge/server/jobs.py` `JobRegistry`, `Job`, `Job.restore`, `RunStore`.
