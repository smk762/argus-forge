---
status: proposed
date: 2026-07-05
deciders: [smk762]
supersedes: []
superseded-by: []
tags: [emitters, kohya]
---

# 0004. Give kohya one subset per image directory

## Context and problem

The kohya emitter pointed its single `[[datasets.subsets]]` `image_dir` at the export root, but kohya sd-scripts'
subset image glob does not recurse (smk762/argus-forge#1). Curator's default `preserve_structure: true` export puts
images under subdirectories, so the config loaded zero images. Forge counted images recursively, so it reported
success with the right count and no warning. `train.sh` then aborted with "No data found", or trained on whatever
stray images sat at the export root (smk762/argus-forge#1).

OneTrainer (`include_subdirectories: True`) and diffusers (`metadata.jsonl` with subdirectory-relative paths) were not
affected. kohya was, and it is the default trainer in the studio UI (smk762/argus-forge#1).

## Decision drivers

- The emitter "should be correct regardless of who calls it": argus-studio had shipped a UI hint for kohya with
  preserved structure, which only covers studio's callers (smk762/argus-forge#1).

## Considered options

1. **One `[[datasets.subsets]]` per image-bearing directory, each with the shared `num_repeats` and
   `class_tokens`.** Chosen: "the real fix" (smk762/argus-forge#1; smk762/argus-forge#6).
2. **A top-level image count for kohya that warns or errors when it differs from the recursive count.** Rejected as
   "a cheap stopgap" (smk762/argus-forge#1).

## Decision

`emitters/kohya.py` emits one subset per distinct parent directory of the export's images, sorted. A flat export still
gets the single root subset it always did (smk762/argus-forge#6). The emitted README says how many subsets there are
and why ("kohya doesn't recurse, so each image directory gets its own"; `emitters/kohya.py`). Checked by
`test_emitters::test_kohya_nested_export_gets_subset_per_directory` (INVARIANTS.md).

## Consequences

- Good: a structure-preserving export trains on all its images.
- Bad: kohya repeats are per directory, so balancing repeats by anything finer (such as pose) would mean
  restructuring subsets; smk762/argus-forge#59 left pose-balanced repeats out of scope for that reason.
- The emitter is mirrored by argus-studio's demo twin, so a change here moves the parity fixture too (ADR-0008).

## When to revisit

Not recorded.

## Sources

- smk762/argus-forge#1 (2026-07-05), the problem, evidence and the two suggested fixes.
- smk762/argus-forge#6 (2026-07-05), "#1 — kohya: nested exports render configs that train zero images".
- smk762/argus-forge#59, "Warning only" (repeats are per directory).
- CLAUDE.md "Facts the code doesn't make obvious"; INVARIANTS.md (kohya row).
- `src/argus_forge/emitters/kohya.py`.
