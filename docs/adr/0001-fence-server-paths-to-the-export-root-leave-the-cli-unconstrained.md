---
status: proposed
date: 2026-07-22
deciders: [smk762]
supersedes: []
superseded-by: []
tags: [security, server, paths]
---

# 0001. Fence the server's paths to `--export-root`; leave the CLI unconstrained

## Context and problem

The server took a request's `export_dir` at face value, so `POST /config` would forge a tree into any directory a
caller named (smk762/argus-forge#18, "Path containment"). Forge has no authentication, and every endpoint that does
anything is a POST, so anyone who can reach the port could write wherever the server's user can (README.md "Server
(argus-studio integration)"). The manifest's `abs_path` caption sources raise the same question: forge copies a
sidecar from that path into the dataset (README.md "Server (argus-studio integration)").

The CLI takes the same arguments, but its caller is the operator at their own shell, not a request
(smk762/argus-forge#18; CLAUDE.md "Facts the code doesn't make obvious").

## Decision drivers

- The same class of bug had been closed in argus-curator before its own deploy, and forge was fixed "the same way so
  the suite stays consistent" (smk762/argus-forge#18).
- An outside path must not be probed for existence: "Containment is checked before existence, so an outside path is
  refused for being outside rather than probed for whether it exists" (smk762/argus-forge#18). The refused-caption
  count had the same leak and was fixed later (smk762/argus-forge#51, "Manifest and captions").
- The studio UI echoes back the absolute `export_dir` forge reported, so an absolute path inside the root has to be
  accepted (smk762/argus-forge#18).
- `path_map` prefixes (smk762/argus-forge#6) are matched against the caller's spelling of the path, so the path handed
  to the emitters must keep it even when containment is decided on the resolved path (README.md "Server (argus-studio
  integration)").

## Considered options

1. **Resolve every `export_dir` and caption source under a configured root; unconfigured means closed.** Chosen
   (smk762/argus-forge#18).

No alternatives are recorded.

## Decision

- The server needs `--export-root` (or `ARGUS_FORGE_EXPORT_ROOT`; `FORGE_EXPORT_PATH` is a legacy alias). Until it is
  set, `/inspect`, `/config` and `/run` refuse with 400 (README.md "Server (argus-studio integration)").
- `server/app.py` `_resolve_within` decides containment on the fully resolved, absolutised path, so a symlink out of
  the root is refused rather than followed, and the root itself is not a valid `export_dir`. It returns the caller's
  spelling for the emitters.
- `core.collect_captions` refuses a manifest caption source outside the root before any existence check, and counts
  every such row as refused whether or not a file exists there (smk762/argus-forge#51).
- The CLI passes no root: it is unconstrained by design (CLAUDE.md "Facts the code doesn't make obvious";
  `core.forge_config`, `caption_source_root=None`).
- Checked by `test_server::test_traversal_escape_is_refused`, `::test_symlink_plus_dotdot_cannot_escape_the_root`,
  `::test_absolute_path_outside_the_root_is_refused` and `::test_caption_sources_outside_the_root_are_refused`
  (INVARIANTS.md).

## Consequences

- Good: a caller cannot write outside the shared export volume, or copy a sidecar into a dataset from outside it.
- Bad: API callers must send a root-relative path (or an absolute one inside the root) and the server must be given a
  root; the change was made before 0.1.0, so it broke no release (smk762/argus-forge#18, "Reviewer notes").
- Bad: a refused caption count no longer tells a caller which outside files exist, which also means it counts rows
  with no sidecar (smk762/argus-forge#51, "Behaviour changes to note").
- The fence covers paths only. `POST /run` is still code execution on the host with no auth (CLAUDE.md "Facts the
  code doesn't make obvious"); see ADR-0002 for the mode that turns it off.

## When to revisit

Not recorded.

## Sources

- smk762/argus-forge#18 (2026-07-22), "Path containment" and "Reviewer notes".
- smk762/argus-forge#6 (2026-07-05), `path_map`.
- smk762/argus-forge#51 (2026-11-18), "Manifest and captions", "Behaviour changes to note".
- README.md "Server (argus-studio integration)".
- CLAUDE.md "Facts the code doesn't make obvious"; INVARIANTS.md (export-root row).
- `src/argus_forge/server/app.py` `_resolve_within`; `src/argus_forge/core.py` `collect_captions`, `forge_config`.
