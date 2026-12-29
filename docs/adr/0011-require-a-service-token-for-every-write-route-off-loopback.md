---
status: proposed
date: 2026-12-09
deciders: [smk762]
supersedes: []
superseded-by: []
tags: [security, server, deployment, auth]
---

# 0011. Require a service token for every write route, and on loopback once it is set

## Context and problem

`POST /run` executes a forged `train.sh` on the host, and until this change forge had no authentication on any route
(CLAUDE.md "Facts the code doesn't make obvious"). [ADR-0010](0010-bind-loopback-by-default-and-make-every-interface-an-opt-in.md)
made exposure an opt-in by binding loopback, and named the next step: "If forge gains authentication on `/run` and
`/config`, the bind default could relax". Two gaps stayed open. The image binds `0.0.0.0` inside its container, so
every container on the compose network reaches an armed `/run` with no credential, whatever `FORGE_BIND` says. And an
operator who sets `--host 0.0.0.0` or `FORGE_BIND=0.0.0.0` exposes it to the whole LAN.

argus-cortex 0.20 lifted lens's token design into a shared paved road (cortex ADR-0012, "Services bind loopback by
default; write routes need a service token off loopback"): `server.DEFAULT_BIND`, `is_loopback_host`, an app-wide
`api_token` dependency and `api_token_required` for `/health`.

## Decision drivers

- Reaching an armed `/run` is shell access on the host (README.md "Demo-safe mode (no training)").
- A local trainer on loopback has to keep working with no setup (ADR-0010 "Considered options", option 2's rejection;
  cortex ADR-0012 "Decision drivers").
- Inside a container loopback is unreachable through a published port, so the image binds `0.0.0.0` (ADR-0010).
- Shared code lives in cortex: import it, don't copy it (SUITE.md "Shared rules"; `test_rules::test_forge_does_not_reimplement_cortex`).
- The trainer runs third-party code and never gets the suite's tokens (ADR-0003).

## Considered options

1. **Cortex's `api_token(ARGUS_FORGE_API_TOKEN, open_without_token=is_loopback_host(host))` on the whole app.**
   Chosen: the suite road, unchanged.
2. **The same, with `open_without_token=False`** (always closed, loopback included), which cortex ADR-0012
   "Consequences" offers a service whose writes are as dangerous as `/run`. Not chosen for now: every local `serve`
   would need a token before studio on the same machine could forge a config. The maintainer confirmed that on
   2026-12-29; it stays a one-argument change.
3. **Gate only `/run` and `/config`**, the routes ADR-0010 names. Rejected: a per-route list misses a route added later,
   and `/inspect` reads any directory under the export root.
4. **Keep loopback-only binding and no token** (ADR-0010 as it stands). Rejected for the container gap above.

## Decision

- Every request but a read (`GET`, `HEAD`, `OPTIONS`) needs `Authorization: Bearer $ARGUS_FORGE_API_TOKEN`: today
  `POST /inspect`, `POST /config`, `POST /run` and `POST /run/{id}/cancel`. It is one app-wide dependency
  (`server/app.py` `create_app`), so a route added later is covered without being named. Nothing is exempt: forge has
  no `/admin/unload`.
- `create_app(host=...)` takes the bind address and passes `is_loopback_host(host)` as `open_without_token`. With no
  `host` (an embedder, or `uvicorn` run on the factory directly) the app cannot know its bind, so it is closed, as
  cortex's `api_token` defaults. `serve` always hands it `--host`, whose default is now cortex's `DEFAULT_BIND`
  rather than forge's own literal, and the image's `CMD` passes `--host 0.0.0.0`. With the token unset, a loopback-bound server is open and any other is `503`; with it set, it is
  required everywhere, loopback included. A missing or wrong token is `401`.
- The variable is `ARGUS_FORGE_API_TOKEN` (`peers.peer_token_env("forge")`), read through cortex's settings on every
  request, so the suite file works on a host and rotation needs no restart. Forge declares no `Setting`s, so it is
  passed by name.
- The trainer never sees it: `runner.SECRET_ENV_KEYS` drops it from the trainer's environment (ADR-0003).
- Demo-safe mode ([ADR-0002](0002-demo-safe-mode-refuses-run-before-validating-and-fails-safe.md)) and the
  cross-site `WriteGuard` stay as they are. Both are middleware, so they answer before the token check: a demo host
  still refuses `/run` with `403` to a caller holding the token.
- `GET /health` reports `api_token_required`. `serve` warns at startup when it binds off loopback with no token.
- Compose passes `ARGUS_FORGE_API_TOKEN` from `.env`; `.env.example` documents it.
- The bind defaults of ADR-0010 stay: loopback for `serve` and for compose's published port. The token is a second
  layer, not a reason to relax them.
- Checked by `tests/test_api_token.py` (INVARIANTS.md row).

## Consequences

- Good: an armed `/run` in a compose deployment is no longer open to every container on the network, and LAN writes
  are closed until the operator sets a token. Reads (`GET`, `HEAD`, `OPTIONS`) stay open on a LAN bind with no token:
  `GET /runs`, `GET /run/{id}`, `GET /run/{id}/lora`, `GET /run/{id}/stream` and `GET /trainers` can be read by anyone
  who can reach the port. That is the cortex read-list, recorded here rather than implied by "LAN bind is closed".
- Bad, and accepted by the maintainer on 2026-12-29: what those reads give anyone on the LAN, token set or not.
  - `GET /runs` and `GET /run/{id}`: each run's id, export directory, launch command, working directory, times, status
    and failure message, plus the sha256 of each config file.
  - `GET /run/{id}/lora` (also on `RunState.lora`): the LoRA's absolute path, sha256 and size. Not its weights: no route
    serves the file.
  - `GET /run/{id}/stream`: every line the trainer prints, which forge does not filter.

  An operator who doesn't want that keeps the loopback bind, or puts a proxy that authenticates reads in front.
- Good: forge's token code is cortex's, so the read list, the fail-closed default and the token-on-loopback rule
  match lens and every later service.
- Bad (**breaking**): every compose or image deployment refuses `/inspect`, `/config` and `/run` with `503` until
  `ARGUS_FORGE_API_TOKEN` is set, and its callers break until they send it: argus-studio (`forgeApi.ts`: `/inspect`,
  `/config`, `/run`, `/run/{id}/cancel`) and argus-mint (`training_clients.py`: `/config`, `/run`).
- Bad: a public, demo-safe forge (argus-halo's demo) loses anonymous `/inspect` and dry-run `/config` unless its
  frontend holds the token. Exempting those two under demo-safe mode is possible later (`exempt_paths`) but is not
  done here.
- Neutral: on loopback with no token set, a same-host reverse proxy or tunnel makes every caller look loopback and
  open (cortex ADR-0012 "Consequences"). Setting the token closes it; option 2 would close it by default. The maintainer
  accepted this on 2026-12-29.

## When to revisit

If a loopback forge behind a proxy is found open in practice. If a run's logs or paths turn out to be sensitive on a
LAN bind. If the public demo needs anonymous config preview again. If the suite moves to per-caller credentials.

## Sources

- argus-cortex `docs/adr/0012-services-bind-loopback-by-default-write-routes-need-a-service-token-off-loopback.md`,
  `docs/paved-roads.md` §3a, `src/argus_cortex/server.py` (argus-cortex 0.20.0).
- [ADR-0010](0010-bind-loopback-by-default-and-make-every-interface-an-opt-in.md) "When to revisit".
- [ADR-0002](0002-demo-safe-mode-refuses-run-before-validating-and-fails-safe.md),
  [ADR-0003](0003-give-the-trainer-an-allowlisted-env-and-never-the-suite-tokens.md).
- argus-lens ADR-0020 (smk762/argus-lens#242), the design cortex lifted.
