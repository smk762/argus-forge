---
status: proposed
date: 2026-12-31
deciders: [smk762]
supersedes: []
superseded-by: []
tags: [security, runner]
---

# 0014. Run only a launcher forge wrote, or one a person approved

## Context and problem

A run executes `forge/<trainer>/train.sh` from the export. An export's contents are untrusted: it may be a download, or
come from another machine. `runner.prepare_run` checked that the script existed and was no link out of the export, but not
where it came from. So an export that shipped its own `forge/kohya/train.sh` had it executed as soon as someone started
a run on it without forging first. The ai-code-auditor reported it (pack `pack-argus-forge-52b29823f2`).

## Decision drivers

- `POST /run` is code execution for whoever holds the token (ADR-0011). That person chose to train on an export, not to
  run a script that came with it.
- Editing `train.sh` by hand is supported, and has to stay possible.
- `config` and `run` are separate processes, and either may be the CLI or the server.

## Considered options

1. **Record the launcher's sha256 outside the export when forge writes it, refuse any other, and let a person approve an
   edited one.**
2. **Keep running whatever is there**, and rely on the documented rule that `/run` is shell access. Rejected: the rule
   covers who may start a run, not who wrote the script.
3. **Never run a script from the export; build the command from forge's own templates.** Rejected: hand-edited launchers
   would stop working.
4. **A field on `POST /run` that allows an edited launcher.** Rejected: a caller who planted a script could approve it,
   and the approval would cover any script, not the one that was read.

## Decision

`forge_config` records the sha256 of the launcher it writes, per export and trainer, through `launchers.record`.
`prepare_run` refuses a launcher that doesn't match, and `snapshot_run_config` checks the run's own copy again before it
starts. `argus-forge trust` records the launcher as it is now; no HTTP route does.

The records are in `$ARGUS_FORGE_STATE_DIR/launchers`, else in the user's XDG state directory. `serve --state-dir`
doesn't move them, because the CLI could not know that value.

## Consequences

- Good: an export can't bring the script a run executes, and a launcher changed after forging is noticed.
- Bad: an export forged before this, moved, or forged on another machine needs one more `config` or `trust`. So does
  each edit.
- Bad: only the launcher is checked. A changed `config.toml` can still name another checkpoint or network module, which
  kohya loads.
- Bad: trainer code runs as forge's user, so once run it can write records itself.

## When to revisit

If the trainer gets a user of its own, or if the other config files should be held to the same rule.

## Sources

- `pack-argus-forge-52b29823f2`, and the earlier `pack-argus-forge-bfab432d2a` (argus-forge#164), which refused links
  out of the export and left hand-edited launchers alone.
- ADR-0003, ADR-0011, `README.md` "CLI".
