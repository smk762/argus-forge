# CLAUDE.md — argus-forge

This file holds only what no check catches. Rules a check enforces are in [INVARIANTS.md](INVARIANTS.md): a failing
test there names its row. How a module works is in its docstring. Human-facing usage is in [README.md](README.md).

## What this is

The **training bridge** in the Argus suite: it turns a curated dataset export (images + `manifest.jsonl` + `.txt` caption sidecars) into **runnable** LoRA training configs for kohya_ss, OneTrainer, and diffusers.

```
argus-quarry -> argus-curator -> argus-lens -> argus-forge -> your trainer -> argus-proof
  acquire        curate/export    caption       configs        LoRA           validate
```

The hard part is not rendering TOML — it is being faithful to what the curator exported and what a trainer will actually read (caption pairing, kohya's non-recursive globs, container↔host path translation, base-checkpoint resolution). Read [README.md](README.md) for the *why* behind each of those; it is unusually detailed and is the source of truth for behaviour.

## Argus suite
<!-- argus-suite: keep this block; argus-ci checks for it -->
This repo is part of the Argus suite. The suite map below lists every sibling and what it owns; check it before
building something a sibling may already do. **On every release, update this repo's row and capabilities in
argus-cortex's SUITE.md** (a PR to argus-cortex in the same release).

@../argus-core/SUITE.md

Not checked out? Read https://github.com/smk762/argus-cortex/blob/main/SUITE.md

## Must never happen (gaps)

Rules a check enforces are in [INVARIANTS.md](INVARIANTS.md). The row below stays here because half its check lives
in another repo (argus-studio's `forgeParity.test.ts`), which this repo's CI can't see fail. A rule about code shape
across the suite (a banned import or API) belongs in argus-ci's `suite-rules/` catalogue rather than a test here.

| Never | Enforced by |
|---|---|
| Let heuristics or the kohya emitter drift from argus-studio's twins (`types.ts` `suggestTrainingParams` / `datasetSizeStatus`, `forgeDemo.ts`) | **Partial**: `test_studio_parity::test_parity_fixture_is_current` keeps `schema/forge-parity.json` in step with the code; argus-studio pins that file and `forgeParity.test.ts` checks its twins against it (its daily wire-drift job re-pulls it from `dev`). Regenerate with `UPDATE_PARITY=1` and change studio's twins along with it |

## Facts the code doesn't make obvious

- `models.py` is the API contract: `wire_schema()` backs `argus-forge schema` and the committed schema. Regenerate
  with `argus-forge schema`, which writes the file itself; don't redirect stdout into it.
- Versioning is git-tag-derived (`hatch-vcs`): `src/argus_forge/_version.py` is generated and gitignored. Tag `vX.Y.Z`
  to release.
- The **CLI is deliberately unconstrained**: no export-root fence, no read-only mode. It is your own shell. One check
  does apply to it: `run` refuses a `train.sh` forge didn't write until you `trust` it (ADR-0014).
- `POST /run` is real code execution on the host: treat holding `ARGUS_FORGE_API_TOKEN` (or reaching a loopback-bound
  `serve` with none set) as shell access. Every non-read route needs that token, one app-wide argus-cortex
  `api_token` dependency (ADR-0011); demo-safe mode and the cross-site guard are separate layers.
- Lens writes `.txt` next to *source* images; forge copies them next to the *exported* copies.
- The suite settings file is read through cortex (`ARGUS_GPU_*`, and `ARGUS_FORGE_READONLY` with its fail-safe
  rule) when forge runs directly on a host; the container is never given the file. Tests never see a developer's file: `tests/conftest.py` sets `ARGUS_ENV_FILE=off`.
- Shared suite code (taxonomy, wire-schema building, the server write-guard and env-flag helpers) lives in
  **argus-cortex** (`argus-cortex[server]`).
- Run one test: `uv run --no-sync pytest tests/test_heuristics.py::test_category_bias -q`. `make help` lists the rest; ruff is pinned
  (line length 120).
- `structlog` for logging; Pydantic v2; async server and runner (`pytest asyncio_mode = auto`).

## Branches

`dev` is the default branch and the base for every PR. Cut feature branches from `origin/dev` and bring them up to date by merging `origin/dev`, never `main`. Never push work to `main` or open a PR against it, except the release PR from `dev`: `main` must never be ahead of `dev`, with one exception. A release fast-forwards `main` to a `dev` commit that passed CI (`git push origin origin/dev:main`), then tags it. If `main` is protected, the release is a reviewed PR from `dev` into `main`, and merging it leaves a merge commit on `main` alone. That merge commit is the one exception to the rule: it leaves `main` one commit ahead of `dev` with an identical tree. Leave it there and don't merge `main` back into `dev`. Anything else on `main` that `dev` lacks is a mistake (`git diff origin/dev origin/main` must be empty). Once `main` carries such a commit it can't be fast-forwarded, so later releases are PRs too.

## CI / release

CI runs via the shared [`argus-ci`](https://github.com/smk762/argus-ci) reusable workflow plus `argus-forge schema --check`. Import contracts in `.importlinter` run through argus-ci's `import-contracts` workflow (`make contracts` locally). Release publishes to PyPI (OIDC trusted publishing) + GHCR on `v*` tags. This repo is scaffolded from [`argus-pkg-template`](https://github.com/smk762/argus-pkg-template) — run `copier update` to pull tooling changes.
