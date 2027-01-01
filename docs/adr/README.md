# Architecture decision records

argus-forge's own decisions, one per file, in the MADR format that the suite's
[ADR-0001](https://github.com/smk762/argus-cortex/blob/dev/docs/adr/0001-record-architecture-decisions.md) sets out.
Suite-wide decisions live in [argus-cortex's `docs/adr/`](https://github.com/smk762/argus-cortex/tree/dev/docs/adr).
SUITE.md's "ADRs" section says when a change needs one.

Start a new record from [`0000-template.md`](0000-template.md) with the next free number, and add it to this table. An
accepted ADR is never edited: a change of mind is a new ADR that supersedes it, and only the old one's `status` and
`superseded-by` change.

| ADR | Title | Status | Date |
|---|---|---|---|
| [0001](0001-fence-server-paths-to-the-export-root-leave-the-cli-unconstrained.md) | Fence the server's paths to `--export-root`; leave the CLI unconstrained | proposed | 2026-07-22 |
| [0002](0002-demo-safe-mode-refuses-run-before-validating-and-fails-safe.md) | Demo-safe mode refuses `/run` before validating, refuses a writing `/config`, and fails safe | proposed | 2026-07-20 |
| [0003](0003-give-the-trainer-an-allowlisted-env-and-never-the-suite-tokens.md) | Give the trainer an allowlisted env and never the suite's tokens; never give forge's container the suite file | proposed | 2026-11-17 |
| [0004](0004-give-kohya-one-subset-per-image-directory.md) | Give kohya one subset per image directory | proposed | 2026-07-05 |
| [0005](0005-leave-an-image-uncaptioned-on-a-basename-collision.md) | Leave an image uncaptioned on a basename collision | proposed | 2026-07-05 |
| [0006](0006-keep-runs-in-a-server-side-registry-that-survives-restarts.md) | Keep runs in a server-side registry that outlives the connection and survives restarts | proposed | 2026-07-06 |
| [0007](0007-admit-one-active-run-and-make-retries-idempotent.md) | Admit one active run at a time, and make a retried `POST /run` idempotent | proposed | 2026-11-22 |
| [0008](0008-keep-studio-parity-through-a-committed-fixture.md) | Keep heuristics and the kohya emitter in parity with argus-studio through a committed fixture | proposed | 2026-11-17 |
| [0009](0009-read-pose-dominance-from-curators-manifest-only.md) | Read pose dominance from curator's manifest only; never compute pose or call argus-puppet | proposed | 2026-11-21 |
| [0010](0010-bind-loopback-by-default-and-make-every-interface-an-opt-in.md) | Bind forge to loopback by default; every interface is an explicit opt-in | proposed | 2026-12-06 |
| [0011](0011-require-a-service-token-for-every-write-route-off-loopback.md) | Require a service token for every write route, and on loopback once it is set | proposed | 2026-12-09 |
| [0012](0012-hide-forges-environment-from-the-trainer-without-a-second-user.md) | Hide forge's environment from the trainer without a second user | proposed | 2026-12-30 |
| [0013](0013-refuse-an-unlisted-host-on-every-request.md) | Refuse an unlisted Host on every request, and trust forge's own service names | proposed | 2026-12-31 |
| [0014](0014-run-only-a-launcher-forge-wrote-or-a-person-approved.md) | Run only a launcher forge wrote, or one a person approved | proposed | 2026-12-31 |

`0000-template.md` is the template, not a decision.
