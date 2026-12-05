---
status: proposed
date: 2026-11-21
deciders: [smk762]
supersedes: []
superseded-by: []
tags: [manifest, pose, boundaries]
---

# 0009. Read pose dominance from curator's manifest only; never compute pose or call argus-puppet

## Context and problem

A LoRA trained on a set where most images share one body pose tends to produce outputs that collapse onto that pose
(smk762/argus-forge#59, "Why"). Curator's manifest 2.7 records argus-puppet's pose for each row (`pose_cluster`, and
`pose_labels` with `stance`, `arms`, `facing`), so forge can warn before training (smk762/argus-forge#59; the fields
come from argus-curator#221, as part of argus-puppet#1).

## Decision drivers

- One answer across the suite: the 0.75 share is argus-puppet's and argus-proof's collapse cut-off
  (smk762/argus-forge#59).
- Pose-balanced repeats would mean restructuring kohya subsets, because kohya repeats are per directory, and both
  the heuristics and the kohya emitter must match argus-studio's twins (smk762/argus-forge#59, "Warning only";
  ADR-0004, ADR-0008).

## Considered options

1. **A warning that counts only the ids and labels curator wrote.** Chosen (smk762/argus-forge#59).
2. **Pose-balanced repeats.** Out of scope: a separate, larger change (smk762/argus-forge#59, "Warning only").

No other options are recorded.

## Decision

- `ManifestRow` reads the optional `pose_cluster` and `pose_labels`; both are null on older manifests, and label
  values are plain strings so new values still parse (smk762/argus-forge#59).
- `pose.pose_dominance_warning(rows)` looks at rows whose image is on disk. When at least `POSE_MIN_CLUSTERED` (10)
  have a cluster and the most common cluster holds at least `POSE_DOMINANCE_SHARE` (0.75) of them, `forge_config`
  adds one entry to `ForgeResult.warnings`, and notes how many images had no measured pose when that is a quarter
  or more (smk762/argus-forge#59).
- Forge never measures or compares poses and never calls argus-puppet. It compares the cluster ids as given; they were
  formed over curator's whole scan, not the export (smk762/argus-forge#59).
- Repeats, heuristics, emitters and `schema/forge-parity.json` are unchanged by it (smk762/argus-forge#59).
- Checked by `test_rules::test_forge_does_not_compute_pose_metrics_or_call_puppet`: no puppet, numeric-stack or
  HTTP-client import, and no puppet endpoint or setting named (INVARIANTS.md).

## Consequences

- Good: forge stays a reader of curator's export, and the suite gives one pose answer.
- Bad: the 0.75 cut-off is marked in code as uncalibrated on real sets (smk762/argus-forge#59).
- Bad: a manifest older than 2.7 gets no warning, rows with no measured pose are not counted, and the warning only
  advises; it does not rebalance the set (smk762/argus-forge#59).

## When to revisit

Not recorded.

## Sources

- smk762/argus-forge#59 (2026-11-21), "What", "Why", "Warning only".
- INVARIANTS.md (pose row).
- `src/argus_forge/pose.py`; `tests/test_rules.py`; `tests/test_pose.py`.
