"""Every variable forge reads, declared once (cortex ADR-0010). ``.env.example`` is generated from :data:`SETTINGS`,
and CI fails when the two differ::

    python -m argus_cortex.settings --env-example argus_forge.declared:SETTINGS

Forge's own variables are ``ARGUS_FORGE_<NAME>``; the ``FORGE_*`` names they had before are still read, with a
deprecation warning. Each value comes from the process environment, else the Argus suite file (outside the
container, where the suite file is not mounted). What keeps its name:

* cortex's (``ARGUS_GPU_*``), which every GPU service shares;
* what docker-compose reads, not forge (``FORGE_PORT``, ``FORGE_BIND``, ``FORGE_OUTPUT_PATH``, ``FORGE_VERSION``,
  ``FORGE_BUILD_TARGET``).
"""

from __future__ import annotations

from argus_cortex.peers import peer_token_env
from argus_cortex.settings import Setting, service_env

_SERVER = "Server"
_DEMO = "Demo-safe mode"
_IMAGE = "Training image"
_GPU = "GPU lease (training)"
_BROKER = "argus-iris GPU broker"
_BROWSER = "Browser access"
_PATHS = "Container <-> host paths"


def _forge(name: str, help: str, *aliases: str, **kw) -> Setting:  # noqa: A002, ANN003 - Setting's own field names
    return Setting(service_env("forge", name), help, aliases=aliases, **kw)


# ── Server ───────────────────────────────────────────────────────────
PORT = Setting(
    "FORGE_PORT",
    "Docker: the host port for the argus-forge FastAPI server, read by docker-compose.yaml, not by forge (peer to\n"
    "lens :8100, curator :8101, quarry :8102).",
    default="8103",
    section=_SERVER,
)
BIND = Setting(
    "FORGE_BIND",
    "Docker: the host address the port is published on, read by docker-compose.yaml, not by forge. Loopback by\n"
    "default: with ARGUS_FORGE_READONLY=0 a run is code execution on the host. 0.0.0.0 publishes it on every\n"
    "interface (only on a trusted network).",
    default="127.0.0.1",
    section=_SERVER,
)
API_TOKEN = Setting(
    peer_token_env("forge"),  # ARGUS_FORGE_API_TOKEN: one suite-file line configures forge and its callers
    "Service token (Authorization: Bearer) every request but a read needs: /inspect, /config, /run,\n"
    "/run/{id}/cancel. The container binds 0.0.0.0 inside, so compose needs it even with FORGE_BIND=127.0.0.1:\n"
    "unset, those requests are refused with 503. Run directly on a host with the default loopback bind,\n"
    "`argus-forge serve` stays open without one; once set, it is required on loopback too. Give callers\n"
    "(argus-studio, argus-mint) the same value. Secret: host .env only, e.g. `openssl rand -hex 32`.",
    secret=True,
    section=_SERVER,
)
OUTPUT_PATH = Setting(
    "FORGE_OUTPUT_PATH",
    "Docker: the host directory holding the curator's exports, read by docker-compose.yaml, not by forge. Mounted\n"
    "at /data/out, the containment root for every request path: forge refuses an export_dir that does not resolve\n"
    "under it.",
    default="./out",
    section=_SERVER,
)
EXPORT_ROOT = _forge(
    "EXPORT_ROOT",
    "Containment root for request-supplied paths; `--export-root` overrides it. Unset: no containment root.",
    "FORGE_EXPORT_PATH",
    example="/data/out",
    section=_SERVER,
)
STATE_DIR = _forge(
    "STATE_DIR",
    "Directory the server keeps run records in (one JSON file per run), so a restart doesn't forget them.\n"
    "Unset: runs are kept in memory only. The record of which train.sh forge wrote is kept here too, by the CLI and\n"
    "the server; unset, in ~/.local/state/argus-forge. Give both the same value.",
    section=_SERVER,
)
IDEMPOTENCY_RETENTION_S = _forge(
    "IDEMPOTENCY_RETENTION_S",
    "Seconds a POST /run Idempotency-Key is remembered; a key whose run is still active is kept regardless.\n"
    "Unset: 86400 (24 h).",
    section=_SERVER,
)
MAX_ACTIVE_RUNS = _forge(
    "MAX_ACTIVE_RUNS",
    "How many runs may be active (queued for a GPU lease, or running) at once. Unset: 1, so a second POST /run\n"
    "is a 409 while one is active. Above 1, a second run of the same export and trainer is still a 409.",
    section=_SERVER,
)

# ── Demo-safe mode ───────────────────────────────────────────────────
READONLY = _forge(
    "READONLY",
    "1 = render configs but never train and never write: POST /run is refused with 403, and so is a POST /config\n"
    "that isn't a dry run. The compose default is 1: the default image ships no trainer, and the port may be published on\n"
    "0.0.0.0 (FORGE_BIND), where a run is real code execution on the host. The train image keeps the same default.\n"
    "Set to 0 only on a trusted host with a trainer (the train image, or one you mounted). A value forge can't\n"
    "parse keeps it on. docker-compose.yaml passes 1 when this is unset; run directly, unset allows runs.",
    example="1",
    section=_DEMO,
)

# ── Training image ───────────────────────────────────────────────────
BUILD_TARGET = Setting(
    "FORGE_BUILD_TARGET",
    "Docker: the build target for the local compose build, read by docker-compose.yaml, not by forge. `runtime`\n"
    "(default) is the thin config-renderer; `train` bakes in torch + accelerate + kohya sd-scripts (multi-GB build)\n"
    "so POST /run can go live. The published equivalent is ghcr.io/smk762/argus-forge:<version>-train. Live runs\n"
    "additionally need ARGUS_FORGE_READONLY=0 and the GPU passed through (see docker-compose.yaml).",
    default="runtime",
    example="train",
    section=_IMAGE,
)
VERSION = Setting(
    "FORGE_VERSION",
    "Docker: the version stamped into the image and reported by /health, read by docker-compose.yaml, not by\n"
    "forge. Leave unset for local builds; release images get the tag from CI.",
    example="0.1.0",
    section=_IMAGE,
)

# ── GPU lease: cortex's names, shared by every GPU service ───────────
GPU_COORDINATOR = Setting(
    "ARGUS_GPU_COORDINATOR",
    "Every run (POST /run, `argus-forge run`) holds one GPU lease for the whole of train.sh. Unset: argus-iris\n"
    "when ARGUS_GPU_BROKER_URL is set, else none (start at once). Set it only to override: none | lease = the\n"
    "host-wide lock file, started once the card has room.",
    section=_GPU,
)
GPU_LOCK_DIR = Setting(
    "ARGUS_GPU_LOCK_DIR",
    "Docker: the host directory holding the shared lease lock, mounted by every argus GPU service on this host\n"
    "(argus-lens and argus-curator use the same default). Read by docker-compose.yaml, not by forge. root:argus\n"
    "2770, made at boot by the tmpfiles.d line `d /run/argus-gpu 2770 root argus -` in\n"
    "/etc/tmpfiles.d/argus-gpu.conf, then: sudo systemd-tmpfiles --create",
    default="/run/argus-gpu",
    section=_GPU,
)
GPU_LEASE_TIMEOUT_S = Setting(
    "ARGUS_GPU_LEASE_TIMEOUT_S",
    "How long a run waits for its lease before failing with an error event, in seconds. Raise it to queue a run\n"
    "for a later window. Unset: 300.",
    section=_GPU,
)
GPU_VRAM_MB = _forge(
    "GPU_VRAM_MB",
    "The lease's footprint in MiB. Unset: 22000, the whole of a 24 GiB card less iris's headroom, so nothing else\n"
    "runs beside training.",
    "FORGE_GPU_VRAM_MB",
    section=_GPU,
)
GPU_DEVICE = Setting(
    "ARGUS_GPU_DEVICE",
    "The GPU index a lease is taken on, as cortex's coordinator reads it. Unset: 0.",
    section=_GPU,
)

# ── argus-iris GPU broker: cortex's names, shared by every GPU service
GPU_BROKER_URL = Setting(
    "ARGUS_GPU_BROKER_URL",
    "The URL and the token are all forge needs: iris decides when a run starts and evicts idle models first (the\n"
    "operator's schedule window for argus-forge in iris's policy file sets the run's priority). The tenant comes\n"
    "from the image's /app/gpu-tenant.yaml; `serve` registers it with iris at startup. Where iris listens, e.g.\n"
    "http://<GPU_HOST>:8120. Empty: no broker.",
    section=_BROKER,
)
GPU_BROKER_TOKEN = Setting(
    "ARGUS_GPU_BROKER_TOKEN",
    "Shared caller token (Authorization: Bearer). Secret: host .env only.",
    secret=True,
    section=_BROKER,
)
GPU_BROKER_FALLBACK = Setting(
    "ARGUS_GPU_BROKER_FALLBACK",
    "What a run does when iris can't be reached: `lease` (the host-wide lock file) or `none`. Unset: lease.",
    section=_BROKER,
)

# ── Browser access ───────────────────────────────────────────────────
CORS_ORIGINS = _forge(
    "CORS_ORIGINS",
    "Comma-separated origins allowed to call the API, *in addition to* the localhost:3000 studio frontend the\n"
    "image's --cors already allows.",
    "FORGE_CORS_ORIGINS",
    example="https://studio.example.com",
    section=_BROWSER,
)
TRUSTED_HOSTS = _forge(
    "TRUSTED_HOSTS",
    "Host names (no port) this server is reached by, comma-separated, e.g. morpheus. A request under any other name\n"
    "is a 403, reads included (DNS-rebinding guard). An IP, localhost, forge and argus-forge need no entry; a page\n"
    "served from forge itself (/docs) under forge or argus-forge needs one to write.",
    "FORGE_TRUSTED_HOSTS",
    section=_BROWSER,
)

# ── Container <-> host paths ─────────────────────────────────────────
PATH_MAP = _forge(
    "PATH_MAP",
    "Rewrite the container paths forge renders into the host paths the trainer will actually open, as\n"
    "container=host (comma-separated for several). Needed when forge runs in this container but the trainer runs\n"
    "on the host. A request's own path_map wins over it.",
    "FORGE_PATH_MAP",
    example="/data/out=/home/me/argus/out",
    section=_PATHS,
)

SETTINGS: tuple[Setting, ...] = (
    PORT,
    BIND,
    API_TOKEN,
    OUTPUT_PATH,
    EXPORT_ROOT,
    STATE_DIR,
    IDEMPOTENCY_RETENTION_S,
    MAX_ACTIVE_RUNS,
    READONLY,
    BUILD_TARGET,
    VERSION,
    GPU_COORDINATOR,
    GPU_LOCK_DIR,
    GPU_LEASE_TIMEOUT_S,
    GPU_VRAM_MB,
    GPU_DEVICE,
    GPU_BROKER_URL,
    GPU_BROKER_TOKEN,
    GPU_BROKER_FALLBACK,
    CORS_ORIGINS,
    TRUSTED_HOSTS,
    PATH_MAP,
)
