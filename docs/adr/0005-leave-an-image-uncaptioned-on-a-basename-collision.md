---
status: proposed
date: 2026-07-05
deciders: [smk762]
supersedes: []
superseded-by: []
tags: [captions, manifest]
---

# 0005. Leave an image uncaptioned on a basename collision

## Context and problem

When a flattened curator export collides on basenames, two or more manifest rows resolve to the same exported file
(smk762/argus-forge#2). Curator overwrites silently, so the last row's pixels survive on disk, while forge's
`collect_captions` copied the first row's sidecar and skipped the rest. The trainer saw image B with image A's
caption, and the only signal was a generic count warning (smk762/argus-forge#2).

## Decision drivers

- The root cause is curator's silent last-write-wins flatten (argus-curator#1), but forge "should still guard,
  since it consumes third-party export dirs too" (smk762/argus-forge#2).

## Considered options

1. **Warn loudly, naming the colliding `rel_path`s, and skip the caption for that file.** Chosen: "better uncaptioned
   than captioned with the wrong row's text" (smk762/argus-forge#6).
2. **Refuse the forge.** Offered as an alternative in smk762/argus-forge#2 ("emit a loud warning (or refuse)"). Why it
   was not chosen is not recorded.

## Decision

`manifest.exported_collisions()` finds files that two or more manifest rows resolve to. For each, forge emits a
warning naming the colliding `rel_path`s and copies no caption sidecar to that file (smk762/argus-forge#6). Checked by
`test_emitters::test_basename_collision_warns_and_skips_caption` (INVARIANTS.md).

## Consequences

- Good: a caption is never paired with the wrong image.
- Bad: the colliding image trains uncaptioned unless the user fixes the export; the warning is the only prompt to do
  so (smk762/argus-forge#6).

## When to revisit

Not recorded.

## Sources

- smk762/argus-forge#2 (2026-07-05), the problem, evidence and suggested fix.
- smk762/argus-forge#6 (2026-07-05), "#2 — collect_captions: basename collisions mispair captions".
- INVARIANTS.md (basename-collision row).
- `src/argus_forge/manifest.py` `exported_collisions`; `src/argus_forge/core.py` `collect_captions`.
