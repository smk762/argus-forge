---
status: proposed
date: 2026-07-20
deciders: [smk762]
supersedes: []
superseded-by: []
tags: [security, server, demo]
---

# 0002. Demo-safe mode refuses `/run` before validating, refuses a writing `/config`, and fails safe

## Context and problem

`POST /run` is real code execution on the host, and the public demo host is GPU-less by design, so it could not train
even if it should (smk762/argus-forge#18, "#16 — demo-safe mode"). The demo still needs config preview, which is
the demoable part (smk762/argus-forge#16).

The first version kept `/config` working on such a host by forcing a dry run with a warning. A caller could mistake
that preview for a write and go on to train from it (README.md "Demo-safe mode (no training)";
smk762/argus-forge#52), and with no auth an ordinary request could otherwise overwrite the curator's
`metadata.jsonl` and leave an executable `train.sh` on shared storage (README.md "Demo-safe mode (no training)").

## Decision drivers

- On a host that cannot train, "a well-formed request deserves the same answer as a broken one, and a 400 would
  wrongly imply it could have worked" (smk762/argus-forge#18).
- A frontend needs to know up front so it can disable its train button (smk762/argus-forge#18; argus-studio#59).
- `ARGUS_FORGE_READONLY` is a protection flag: an operator who writes `=y` or `=enabled` is asking for the guard, and
  treating a typo as "off" would enable training on an unauthenticated host. A hard exit is no better, because under
  compose's `restart: unless-stopped` it is a crash loop (`tests/test_server.py`
  `test_unrecognised_readonly_value_fails_safe_not_fatal`, docstring, added in smk762/argus-forge#18).

## Considered options

1. **403 on `/run` before validation; a writing `/config` is a 403.** Chosen (smk762/argus-forge#18 for `/run`,
   smk762/argus-forge#55 for `/config`).
2. **A 403 or a 501 on `/run`.** Both were offered in smk762/argus-forge#16; 403 shipped. Why 501 was not chosen is
   not recorded.
3. **Keep `/config` working on a demo host by forcing a dry run with a warning.** Shipped in smk762/argus-forge#18,
   then replaced: a caller could mistake the preview for a write (smk762/argus-forge#52, #55).

## Decision

- `serve --no-run` or `ARGUS_FORGE_READONLY=1` turns demo-safe mode on. `/inspect` and a `dry_run: true` `/config`
  keep working (README.md "Demo-safe mode (no training)").
- Every state-changing request to `/run` or a path under `/run/` is refused with 403 by middleware, before the body is
  validated, so `/run` routes added later are covered without a per-route guard (README.md "Demo-safe mode";
  `server/app.py` `_refuse_training`).
- A `/config` with `dry_run` false or omitted is a 403, before forge looks at the export dir (smk762/argus-forge#55).
- `env_readonly()` in `server/app.py` fails safe: only an explicit `0`/`false`/`no`/`off` turns the mode off; any
  other value warns and keeps it on. It reads the raw value from the suite settings file too, so a typo there also
  fails safe (smk762/argus-forge#66).
- `GET /health` reports `training: enabled | disabled` (smk762/argus-forge#18), and both published images turn the
  mode on by default (README.md "Demo-safe mode (no training)").
- Checked by `test_server::test_readonly_refuses_run_before_validating`, `::test_readonly_config_write_is_refused`,
  `::test_unrecognised_readonly_value_fails_safe_not_fatal`, and
  `test_rules::test_every_write_route_is_refused_or_known_safe_under_readonly` (INVARIANTS.md).

## Consequences

- Good: forge can join a public demo with configs only, and arming `/run` is always an explicit choice.
- Bad: callers that relied on the forced dry run broke; argus-studio already sent `dry_run: !willWrite`
  (smk762/argus-forge#55).
- Bad: reads under `/run` are not refused; on a demo host they list only runs restored from a state dir (README.md
  "Demo-safe mode (no training)").

## When to revisit

Not recorded.

## Sources

- smk762/argus-forge#16 (2026-07-20), the ask.
- smk762/argus-forge#18 (2026-07-22), "#16 — demo-safe mode", and its test
  `test_unrecognised_readonly_value_fails_safe_not_fatal`.
- smk762/argus-forge#52, smk762/argus-forge#55 (2026-11-20), the writing-`/config` refusal.
- smk762/argus-forge#66 (2026-11-23), the flag read through the suite settings file.
- README.md "Demo-safe mode (no training)"; INVARIANTS.md (read-only rows).
- `src/argus_forge/server/app.py` `env_readonly`, `_refuse_training`.
