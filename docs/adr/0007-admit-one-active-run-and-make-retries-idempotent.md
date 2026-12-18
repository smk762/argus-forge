---
status: proposed
date: 2026-11-22
deciders: [smk762]
supersedes: []
superseded-by: []
tags: [server, runs, gpu, wire]
---

# 0007. Admit one active run at a time, and make a retried `POST /run` idempotent

## Context and problem

Two ways to start a duplicate training run, each holding the GPU for hours:

- A client that retries `POST /run` after a dropped connection (the run started, the 202 never arrived) starts a
  second run (smk762/argus-forge#61).
- Forge started every `POST /run` it received, so two clients (two studio tabs, a script and a tab) could start two
  runs that then fight over one GPU (smk762/argus-forge#62).

## Decision drivers

- Studio's "is a run going?" pre-check is check-then-act and cannot close the race (smk762/argus-forge#62).
- Two separate confirmations carry two different `Idempotency-Key`s, so idempotency alone does not stop the second
  case (smk762/argus-forge#62).
- A run queued for its argus-iris `train` lease must count as active, "otherwise the broker queue fills" (the
  owner's decision; smk762/argus-forge#62).
- Without the header, `POST /run` had to behave exactly as before (smk762/argus-forge#61).

## Considered options

1. **An optional `Idempotency-Key` plus a one-active-run rule, both enforced in the server.** Chosen
   (smk762/argus-forge#61, #62).
2. **Rely on studio's pre-check.** Rejected: check-then-act (smk762/argus-forge#62).
3. **An optional single-flight guard that rejects or queues a second run.** Proposed in smk762/argus-forge#13; #62
   rejects. Why rejecting was chosen over queueing is not recorded.

## Decision

- **Idempotency** (`server/idempotency.py`, smk762/argus-forge#61). A key (1-200 printable ASCII) maps to a run and
  a fingerprint, the sha256 of the validated `RunRequest` with sorted keys. The same key and body returns that run,
  as it is now, with `Idempotent-Replayed: true`; the same key with another body, or a key whose run was evicted, is
  409; a malformed key is 422 and is not echoed. Check-and-create runs under a per-key lock. With a state dir a key is
  stored as its sha256, never raw, under `<state_dir>/idempotency/`. Keys expire after
  `ARGUS_FORGE_IDEMPOTENCY_RETENTION_S` (default 24 h), never while their run is active. Keys are global to the server.
- **One active run** (smk762/argus-forge#62). `models.ACTIVE_RUN_STATUSES = {"running"}` and `run_is_active` define
  active once; a run is `running` from creation, including while queued for its lease, until it ends. One app-wide
  lock covers every `POST /run`: check for an active run, validate, create. A refusal is a 409 `RunActiveError` with
  `code: "run_active"` and the blocking `active_run`.
- **Order.** The key is looked up first, so a replay of the active run's own key is a 202, never a 409 about itself. A
  refused request records no key. Lock order is key lock, then admission lock (smk762/argus-forge#62).
- A dry run takes no lease and is exempt both ways (`Job.holds_a_slot`). `ARGUS_FORGE_MAX_ACTIVE_RUNS` (default 1)
  raises the limit for a broker that can place several runs (smk762/argus-forge#62). A run in flight at a crash is
  restored `failed`, so it cannot block new runs (ADR-0006).
- Checked by the `test_idempotency` and `test_one_active_run` cases INVARIANTS.md lists for these two rows.

## Consequences

- Good: a retry never starts a second run, and concurrent requests start exactly one, keyed or not
  (smk762/argus-forge#61, #62).
- Bad: forge has no user identity, so two clients that send the same key share it (smk762/argus-forge#61).
- Bad: a client has to tell the two 409s apart by `code`; argus-studio mapped any 409 from `POST /run` to a key
  conflict and needed a follow-up (smk762/argus-forge#62, "Studio follow-up").
- `ActiveRun` and `RunActiveError` were added to the wire schema, additively (smk762/argus-forge#62).

## When to revisit

Not recorded.

## Sources

- smk762/argus-forge#13 (2026-07-06), the optional single-flight guard.
- smk762/argus-forge#61 (2026-11-22), `Idempotency-Key`.
- smk762/argus-forge#62 (2026-11-22), one active run.
- README.md "Server (argus-studio integration)"; INVARIANTS.md (idempotency and one-active-run rows).
- `src/argus_forge/server/idempotency.py`; `src/argus_forge/server/app.py` `run`; `src/argus_forge/models.py`
  `ACTIVE_RUN_STATUSES`, `run_is_active`; `src/argus_forge/server/jobs.py` `Job.holds_a_slot`.
