---
status: proposed
date: 2026-11-17
deciders: [smk762]
supersedes: []
superseded-by: []
tags: [security, runner, settings, containers]
---

# 0003. Give the trainer an allowlisted env and never the suite's tokens; never give forge's container the suite file

## Context and problem

`POST /run` runs a forged `train.sh` as forge's own user, in forge's own container (CLAUDE.md "Facts the code doesn't
make obvious"). When this was decided the route had no auth, so it was unauthenticated code execution for anyone who
could reach the port. This ADR never closed that: it limits what a run inherits, not who may start one.
[ADR-0011](0011-require-a-service-token-for-every-write-route-off-loopback.md) does, with a service token on every
write route; a loopback-bound server with no token set still runs open.

A request's `env` was filtered by a blocklist (`BASH_ENV`, `ENV`, `LD_PRELOAD`, `LD_AUDIT`, `PATH`) that let through
`LD_LIBRARY_PATH`, `PYTHONPATH`, `PYTHONSTARTUP`, `DYLD_*`, `SHELLOPTS`/`PS4` and others, each of which changes what
code runs (smk762/argus-forge#49). The trainer also inherited the server's whole environment, including the suite's tokens (smk762/argus-forge#49).

The suite settings file holds those tokens too. Cortex ADR-0009 has containers read it from a read-only `/etc/argus`
directory mount with `group_add`. In forge the trainer shares the container and runs arbitrary `train.sh`, so a
mounted file puts the tokens where trainer code can read them, whatever the environment filter does (commit 4f1bafa;
smk762/argus-forge#74, latest comment).

## Decision drivers

- An auditor found both gaps, rated HIGH (smk762/argus-forge#49).
- The trainer needs most of the server's environment: `PATH`, CUDA, `HF_TOKEN` (smk762/argus-forge#49).
- A CLI user who needs another variable can set it in their own shell, and the run inherits it
  (smk762/argus-forge#49; `models.py`, comment on `RUN_ENV_KEYS`).
- Mounting the `/etc/argus` directory instead of the file hands the container the same tokens
  (smk762/argus-forge#74, latest comment).

## Considered options

1. **Allowlist the request's env; drop the suite tokens from the child; never apply or mount the suite file.** Chosen
   (smk762/argus-forge#49, #66; commit 4f1bafa).
2. **A blocklist of dangerous keys.** Rejected: the existing one let loader and interpreter hooks through
   (smk762/argus-forge#49).
3. **Mount the suite file per cortex ADR-0009 (smk762/argus-forge#74).** Declined for forge: the trainer could read
   the tokens off disk (smk762/argus-forge#74, latest comment).

## Decision

- A request's `env` may set only `models.RUN_ENV_KEYS` (`CUDA_VISIBLE_DEVICES`,
  `HF_HUB_OFFLINE`). `runner.prepare_run` refuses any other key with a `ForgeError`: a 400 from the server, a
  non-zero exit from the CLI (smk762/argus-forge#49).
- `runner.child_env` removes the suite's credentials from the trainer's environment and keeps the rest
  (smk762/argus-forge#49). `runner.is_suite_secret` recognises them by name: a suite prefix (`ARGUS_`, `AI_AUDIT_`,
  `AUDIT_`, `CORTEX_`) with `TOKEN`, `SECRET`, `KEY`, `PASSWORD`, `CREDENTIAL`, `AUTH` or `WEBHOOK` (or its plural),
  plus `AUDIT_WORK_*`, `CORTEX_PG_URL` and `ARGUS_MINT_RPC_URL`. It was a list of names at first, which a new
  token would have slipped past. An allowlist of trainer variables was not taken: a CLI user's own variables must
  still reach the run.
- Forge never calls `argus_cortex.settings.apply()`, so nothing from the suite file reaches `os.environ` or the
  trainer. Run directly on a host, `serve` still reads `ARGUS_GPU_*` and `ARGUS_FORGE_READONLY` from the file through
  cortex (smk762/argus-forge#66).
- No compose file gives forge's container the suite file. The container gets the broker URL and token (and `HF_TOKEN`
  where needed) through its own environment (smk762/argus-forge#66; commit 4f1bafa).
- This is a deliberate exception to cortex ADR-0009 for forge (smk762/argus-forge#74, latest comment).
- Checked by `test_runner::test_prepare_run_rejects_exec_hijacking_env`,
  `::test_trainer_does_not_inherit_suite_secrets`, `::test_every_declared_secret_is_kept_from_the_trainer`,
  `test_server::test_run_blocked_env_is_400`,
  `test_suite_settings::test_forge_never_applies_the_suite_file_to_the_environment`,
  `::test_trainer_gets_nothing_from_the_suite_file` and `::test_no_compose_file_mounts_the_suite_file`
  (INVARIANTS.md).

## Consequences

- Good: a request cannot hook the loader, shell or interpreter, and trainer code cannot read the suite's tokens from
  its environment or from disk. The environment half holds for credentials named as the suite names them; one under
  another name is passed on.
- Bad: forge's container does not get what the shared file gives other containers, such as a rotated token
  reaching a running container (cortex ADR-0009, "Consequences"); its tokens are set in its own environment
  (smk762/argus-forge#66).
- Bad: the trainer still inherits the rest of the server's environment, including `HF_TOKEN`, on purpose
  (smk762/argus-forge#49).
- `test_no_compose_file_mounts_the_suite_file` also refuses a mount of the `/etc/argus` directory, which would
  hand the container the file as ADR-0009 does (smk762/argus-forge#74, latest comment).
- `SD_SCRIPTS_DIR` and `DIFFUSERS_SCRIPT` (`models.TRAINER_SCRIPT_ENV_KEYS`) name the code a run executes, so a request
  may not set them: they come from the server's own environment, or from the CLI user's shell or `--env`. #49 left them
  request-settable as "a separate change"; `test_server::test_run_refuses_a_caller_chosen_trainer_script` holds it now.
- `HF_HOME` is in the same set. `accelerate launch` reads `$HF_HOME/accelerate/default_config.yaml`, and a
  `training_script` there replaces the forged one. A client that chose a model cache per request can't any more.

## When to revisit

If cortex's rollout needs every service to mount the suite file, forge should be listed as the exception in cortex
ADR-0009 (smk762/argus-forge#74, latest comment). Otherwise not recorded.

## Sources

- smk762/argus-forge#49 (2026-11-17), the env allowlist and token drop.
- smk762/argus-forge#66 (2026-11-23), suite settings adopted without `settings.apply()`.
- Commit 4f1bafa, "Do not give forge's container the suite settings file."
- smk762/argus-forge#74 and its latest comment (2026-12-05), declining the ADR-0009 mount.
- argus-cortex `docs/adr/0009-containers-read-a-root-owned-group-readable-suite-file.md`.
- CLAUDE.md "Facts the code doesn't make obvious"; INVARIANTS.md (env and suite-file rows).
- `src/argus_forge/models.py` `RUN_ENV_KEYS`; `src/argus_forge/runner.py` `child_env`, `prepare_run`,
  `is_suite_secret`; `tests/test_suite_settings.py`.
