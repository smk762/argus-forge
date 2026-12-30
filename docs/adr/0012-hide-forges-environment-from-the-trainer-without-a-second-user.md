---
status: proposed
date: 2026-12-30
deciders: [smk762]
supersedes: []
superseded-by: []
tags: [security, runner, containers]
---

# 0012. Hide forge's environment from the trainer without a second user

## Context and problem

[ADR-0003](0003-give-the-trainer-an-allowlisted-env-and-never-the-suite-tokens.md) limits what the trainer inherits.
The trainer still runs as forge's user, and Linux lets a process read `/proc/<pid>/environ` of another process of its
user. Trainer code could read the service token and the broker token there, from forge's process or from the
container's init, PID 1, which holds the same environment (smk762/argus-forge#168).

## Decision drivers

- ADR-0003 puts forge's tokens in its environment, so that they aren't in a file the trainer can read.
- The image runs unprivileged (`test_container`), so forge can't switch user.
- The trainer needs the GPU, and writes into the export directory as uid 1000 (Dockerfile, comment on `useradd`).

## Considered options

1. **Make the processes that hold the tokens unreadable.** Chosen.
2. **Run the trainer as a second user, or in its own container.** Stronger, and not taken now: forge would need root
   or the docker socket, plus a plan for GPU access and for ownership of the export directory.
3. **Take the tokens out of forge's environment.** Rejected: it reopens ADR-0003, whose reason still holds.
4. **Accept and document the gap.** Rejected, since option 1 is small.

## Decision

- `runner` calls `shield.hide_environ()` before it starts a trainer. The process becomes non-dumpable
  (`prctl(PR_SET_DUMPABLE, 0)`), so its user can't read its environment or memory, or attach a debugger.
- The image starts `tini` with mode 0711. The kernel makes a program its user can't read non-dumpable. It is started
  through `env`: measured on docker 29.1, a `tini` that docker starts directly stays readable.
- No compose file or documented command adds docker's own init, which would be PID 1 and readable.
- `shield.exposed_ancestors` looks for a readable parent that holds a suite secret. Forge logs
  `run_parent_exposes_secrets` with the names, and runs anyway: on a host that parent is often the user's own shell.
- The image sets `PYTHONNOUSERSITE=1`: the trainer can write to `HOME`, and forge would import what it left there at
  the next restart.

## Consequences

- Good: in the container, trainer code can't read forge's tokens from `/proc`, and nothing about GPUs or file
  ownership changes.
- Bad: this is not a sandbox. The trainer can still signal forge and write wherever forge can. A process docker
  starts in the container (`docker exec`, or a healthcheck) gets the container's environment and is readable while it
  runs, so don't give an armed forge a healthcheck that runs inside it.
- Bad: on a bare host the trainer can read the user's files, the suite settings file included.
- Bad: forge leaves no core dump, and `py-spy` or `gdb` needs root, once a run has started.
- A deployment that keeps `init: true` is still exposed until it is removed; the log line says so.

## When to revisit

If forge runs trainers its operator doesn't trust, or something else gives the trainer its own container: take option 2.

## Sources

- smk762/argus-forge#168, the gap and the options.
- `src/argus_forge/shield.py`; `src/argus_forge/runner.py` `_shield_secrets`; `Dockerfile`; `docker-compose.yaml`.
- `prctl(2)` `PR_SET_DUMPABLE`; `proc(5)`; `ptrace(2)` "Ptrace access mode checking".
