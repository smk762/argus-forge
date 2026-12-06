---
status: proposed
date: 2026-12-06
deciders: [smk762]
supersedes: []
superseded-by: []
tags: [security, server, deployment]
---

# 0010. Bind forge to loopback by default; every interface is an explicit opt-in

## Context and problem

Forge has no authentication, and an enabled `POST /run` executes a forged script on the host (CLAUDE.md "Facts the
code doesn't make obvious"; README.md "Server (argus-studio integration)"). Until this change `argus-forge serve`
listened on `0.0.0.0` by default with `/run` enabled. The compose file also published the port with no host address,
so Docker bound it on every interface. Demo-safe mode ([ADR-0002](0002-demo-safe-mode-refuses-run-before-validating-and-fails-safe.md))
was the only guard. Anyone who set `ARGUS_FORGE_READONLY=0` to train, or ran the bare CLI on a LAN, exposed
unauthenticated code execution to the whole network. An audit raised both defaults (ai-code-auditor packs
`pack-argus-forge-ee0df583e5`, `pack-argus-forge-0af1efc665`).

## Decision drivers

- Reaching an enabled `/run` is shell access, so exposure has to be a deliberate act, not a default (README.md
  "Demo-safe mode (no training)").
- The README already told users to pass `--host 127.0.0.1` "unless the network is trusted", and its train-image
  example already published on `127.0.0.1`. The safe form was the recommended one but not the default.
- Inside a container, loopback can't be reached through a published port, so the image has to keep listening on
  every interface. Exposure is then decided by the port mapping.

## Considered options

1. **Default `serve` to `127.0.0.1`, have the image's `CMD` pass `--host 0.0.0.0`, and publish compose's port on
   `${FORGE_BIND:-127.0.0.1}`.** Chosen.
2. **Default `serve` to read-only (no `/run`) instead.** Offered by the audit. Rejected: the CLI is your own shell
   (CLAUDE.md "The CLI is deliberately unconstrained"), and a local trainer workflow needs `/run` on loopback.
3. **Leave the defaults and rely on demo-safe mode plus documentation.** The previous state, which the audit found
   fails open as soon as an operator arms `/run`.

## Decision

- `argus-forge serve` binds `127.0.0.1` unless `--host` says otherwise (`cli.py` `serve`;
  `test_cli::test_serve_binds_loopback_unless_told_otherwise`).
- The image's `CMD` passes `--host 0.0.0.0` (`Dockerfile`;
  `test_container::test_the_image_listens_on_every_interface_inside_the_container`).
- `docker-compose.yaml` publishes on `${FORGE_BIND:-127.0.0.1}:${FORGE_PORT:-8103}:8103`. `FORGE_BIND=0.0.0.0` in
  `.env` opts in to LAN access (`test_container::test_compose_publishes_on_loopback_unless_told_otherwise`).
- README examples publish `docker run` ports on `127.0.0.1`.

## Consequences

- Good: arming `/run` (`ARGUS_FORGE_READONLY=0`) no longer exposes it to the network on its own. Exposure takes a
  second, separate opt-in.
- Good: containers on the compose network still reach `argus-forge:8103`, because the bind only affects the host side.
- Bad: a host that served the LAN from the bare CLI, or from compose without a host address, must now set `--host
  0.0.0.0` or `FORGE_BIND=0.0.0.0`. This behaviour change is called out in CHANGELOG.md [Unreleased].

## When to revisit

If forge gains authentication on `/run` and `/config`, the bind default could relax.

## Sources

- smk762/argus-forge PR "fix: audit packs — loopback serve/compose, fail-safe READONLY, RunStore confinement" (#86)
- README.md "Server (argus-studio integration)", "Demo-safe mode (no training)", "Training image (`-train`)"
- CLAUDE.md "Facts the code doesn't make obvious"
