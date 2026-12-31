---
status: proposed
date: 2026-12-31
deciders: [smk762]
supersedes: []
superseded-by: []
tags: [security, server, dns-rebinding]
---

# 0013. Refuse an unlisted Host on every request, and trust forge's own service names

## Context and problem

Forge's write guards check the unsafe methods only, and its reads need no token. A page loaded from a DNS name rebound to
forge's address is same-origin with it, so it could read `/runs`, a run's log stream and the export root's path.

argus-cortex has `HostGuard` for this (its ADR-0016). On its own it accepts an IP address, `localhost` and listed names.
argus-studio's compose file reaches forge at `argus-forge:8103` and doesn't list that name.

## Decision drivers

- Reads need the same protection as writes (argus-cortex ADR-0016).
- The suite's compose deployments must keep working when they raise forge's image.

## Considered options

1. **`HostGuard`, trusting `ARGUS_FORGE_TRUSTED_HOSTS` plus `forge` and `argus-forge`.** Chosen; argus-puppet does the
   same (its ADR-0014).
2. **`HostGuard` with the listed names only.** Rejected: argus-studio would get `403` until it was configured.

## Decision

`create_app` adds `HostGuard` with the configured trusted hosts and `OWN_HOSTS`. The two built-in names are trusted for
the `Host` check only, not by `cross_site_refuse`.

## Consequences

- Good: a rebound public name reads nothing. A single-label name has no public DNS record to rebind.
- Bad: a caller that uses another name (a machine name, a proxy's name, `host.docker.internal`, a generated container
  name) gets `403` until it is listed. The release note says so.
- Bad: a local resolver can answer for `forge` or `argus-forge`, and both are trusted outside a container network too.

## When to revisit

When cortex's `HostGuard` learns a service's own peer name by itself.

## Sources

- argus-cortex#447; argus-cortex ADR-0016; argus-puppet ADR-0014.
- argus-studio `compose.yaml`; argus-halo `stack/demo/compose.yaml`, which lists its public domain.
