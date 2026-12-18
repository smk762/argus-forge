---
status: proposed
date: 2026-11-17
deciders: [smk762]
supersedes: []
superseded-by: []
tags: [parity, studio, heuristics, kohya, wire]
---

# 0008. Keep heuristics and the kohya emitter in parity with argus-studio through a committed fixture

## Context and problem

`heuristics.py` is a port of `suggestTrainingParams` and `DATASET_SIZE_GUIDE` in argus-studio's `types.ts`, and the
kohya emitter has a hand-maintained twin in studio's demo mode, `forgeDemo.ts` (smk762/argus-forge#45). Forge pinned
itself to a hardcoded table and to checked-in kohya goldens (`tests/golden/kohya/`, from smk762/argus-forge#6), but
neither check read studio's code, so either side could drift alone (smk762/argus-forge#45). It did: the `concept`
category shipped in forge 0.2.0 while studio's `types.ts` still lacked it (smk762/argus-forge#45), and the fixture
found studio's `datasetSizeStatus` splitting "good" into two hints that forge did not (smk762/argus-forge#48, "A real
drift this found").

## Decision drivers

- Each repo's CI should be about its own code (smk762/argus-forge#45).
- Studio already pins forge's wire schema and re-pulls it daily, so a fixture can ride the same mechanism
  (smk762/argus-forge#48).

## Considered options

1. **Forge exports the cases as a JSON fixture; studio's tests check its twins against it, pinned.** Chosen
   (smk762/argus-forge#45 option 1; smk762/argus-forge#48).
2. **Forge CI checks out argus-studio and evaluates `types.ts`.** Rejected: more coupled, and a studio change fails
   forge's CI (smk762/argus-forge#45).
3. **Studio fetches the numbers from `POST /inspect` and drops the twin outside demo mode.** Listed in
   smk762/argus-forge#45; why it was not chosen is not recorded.

## Decision

- `schema/forge-parity.json` records what forge's code returns: `suggest_training_params` and `dataset_size_status`
  for every category over a grid of counts at each size-guide edge, the kohya `dataset.toml` and `config.toml` for
  each category at three sizes (stored parsed, so formatting may differ but values may not), and the labels and size
  guides (smk762/argus-forge#48).
- `test_studio_parity::test_parity_fixture_is_current` fails when the fixture no longer matches the code; regenerate
  with `UPDATE_PARITY=1` and change studio's twins with it (smk762/argus-forge#48; INVARIANTS.md).
- argus-studio pins the file as a `kind: "fixture"` pin, and `forgeParity.test.ts` checks its twins against it. Its
  daily wire-drift job re-pulls pins behind forge's `dev`, so a forge change arrives as a sync PR or a "Wire schema
  sync blocked" issue (smk762/argus-forge#48).

## Consequences

- Good: drift on either side fails a test, without either CI depending on the other repo's code.
- Bad: a change to the heuristics or the kohya emitter is a two-repo change. smk762/argus-forge#59 kept pose-balanced
  repeats out of scope partly for this reason.

## When to revisit

Not recorded.

## Sources

- smk762/argus-forge#45 (2026-11-17), the gap and the three options.
- smk762/argus-forge#48 (2026-11-17), the fixture, the studio side and the drift it found.
- smk762/argus-forge#6, the kohya goldens.
- smk762/argus-forge#59, "Warning only".
- INVARIANTS.md (studio parity row).
- `schema/forge-parity.json`; `tests/test_studio_parity.py`; `src/argus_forge/heuristics.py`.
