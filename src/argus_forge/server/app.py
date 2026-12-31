"""FastAPI micro-server for argus-forge (peer to argus-curator on :8103).

Routes:

    GET  /health           -> argus-cortex ServiceHealth + {export_root, training, api_token_required}
    GET  /trainers         -> list[TrainerInfo]
    POST /inspect          -> DatasetInfo    (read-only look at an export dir)
    POST /config           -> ForgeResult    (render configs; dry_run for preview;
                                               409 while that export has a run in progress)
    POST /run              -> RunState        (start a background run, return its id;
                                               an Idempotency-Key header makes a retry safe)
    GET  /runs             -> list[RunState]  (registry of tracked runs)
    GET  /run/{id}         -> RunState        (status; poll for terminal result)
    GET  /run/{id}/lora    -> RunArtifact     (a succeeded run's LoRA: path, sha256, size)
    GET  /run/{id}/stream  -> NDJSON stream   (attach: retained + live events)
    POST /run/{id}/cancel  -> RunState        (stop the run's process group)

Config generation is filesystem work on the shared dataset volume, and a
request's ``export_dir`` is **untrusted**: it must name a directory *strictly
under* the configured export root (``--export-root`` /
``ARGUS_FORGE_EXPORT_ROOT`` / ``FORGE_EXPORT_PATH``), and the endpoints refuse
outright when no root is configured. Without that fence, ``POST /config`` writes
a ``forge/`` tree into any directory the caller names. The CLI stays
unconstrained by design — it is the operator's own shell.

Containment is decided on the fully symlink-resolved path, so a symlink out of
the root cannot be followed; but the path handed downstream keeps the caller's
spelling, because :func:`argus_forge.manifest.resolve_export_dir` owns that
policy ("absolute but NOT symlink-resolved") and ``path_map`` prefixes are
matched against it. Manifest ``abs_path`` caption sources are fenced too — see
``export_root`` on :func:`~argus_forge.core.forge_config`.

A ``POST /run`` carrying an ``Idempotency-Key`` header is safe to retry: the
same key with the same body returns the run the first request started (with
``Idempotent-Replayed: true``), the same key with a different body is a 409, and
no second run starts either way (see :mod:`argus_forge.server.idempotency`).

One run at a time: while a run is active — queued for its GPU lease or running
(:func:`argus_forge.models.run_is_active`) — another ``POST /run`` is a 409
:class:`~argus_forge.models.RunActiveError` (``code: run_active``, naming the
active run) and creates nothing, so two clients (two studio tabs) cannot start
two runs. The check and the creation are one critical section across every
request, keyed or not. A replay of a key's own run is answered before the check,
so a client retrying its own request is never refused because of its own run. A
dry run is exempt (it takes no lease and starts no process).
``ARGUS_FORGE_MAX_ACTIVE_RUNS`` raises the limit for a host whose GPU broker can
place several runs at once.

``POST /run`` shells out to a script forge generated (see
:mod:`argus_forge.runner`) on a background job that outlives the request (see
:mod:`argus_forge.server.jobs`): it returns the run's id immediately, and progress is
watched (and re-watched) via ``GET /run/{id}/stream``.

Because a run is real code execution on the host (see the trust note in
:mod:`argus_forge.runner`), a host that should render configs but never train —
a public demo, a GPU-less box — starts the app with ``allow_run=False``. That
mode refuses every ``/run`` route with 403 *before* the body is validated (a
:class:`WriteGuard`, so a route added later is covered without a guard to
forget), and refuses a ``POST /config`` that asks to write (``dry_run`` false or
omitted) with the same 403: an unauthenticated public host renders configs but
never writes to the shared volume, and a caller that wanted a write is told so
rather than handed a preview it could mistake for one. The mode is
advertised on ``GET /health`` as ``training``, so a frontend can disable its
train button rather than discovering the 403 by clicking it.

Every request but a read (``GET``, ``HEAD``, ``OPTIONS``) needs
``Authorization: Bearer $ARGUS_FORGE_API_TOKEN`` (argus-cortex's
:func:`~argus_cortex.server.api_token`, one app-wide dependency, so a route
added later is covered without being named): ``/inspect``, ``/config``, ``/run``
and ``/run/{id}/cancel`` today. Once the token is set it is required on loopback
too; with none set a write is ``503``, unless the app was told it binds
loopback (*host*; ``serve`` passes its ``--host``, ``127.0.0.1`` by default),
where a local trainer keeps working with no setup. Without *host* it is closed.
Demo-safe mode and the cross-site guard are middleware, so they answer first;
the token is a separate layer, not a replacement. ``GET /health`` reports
``api_token_required``.
"""

from __future__ import annotations

import asyncio
import os
import re
from collections.abc import AsyncIterator, Iterable
from contextlib import asynccontextmanager
from pathlib import Path

import structlog
from argus_cortex.fs import PathRefused, safe_join

try:
    from argus_cortex import settings as suite_settings
    from argus_cortex.server import (
        FALSY,
        TRUTHY,
        HostGuard,
        WriteGuard,
        api_token,
        api_token_required,
        cross_site_refuse,
        env_flag,
        is_loopback_host,
    )
    from argus_cortex.service import install_health
    from fastapi import Depends, FastAPI, Header, HTTPException, Response
    from fastapi.responses import JSONResponse, StreamingResponse
    from starlette.datastructures import Headers
    from starlette.types import Scope
except ImportError as exc:  # pragma: no cover
    raise ImportError("Server requires: pip install argus-forge[server]") from exc

from argus_forge import __version__, gpu
from argus_forge.core import forge_config
from argus_forge.declared import CORS_ORIGINS, EXPORT_ROOT, MAX_ACTIVE_RUNS, READONLY, STATE_DIR, TRUSTED_HOSTS
from argus_forge.emitters import TRAINER_INFO
from argus_forge.manifest import inspect_export, resolve_export_dir
from argus_forge.models import (
    API_TOKEN_ENV,
    ARGUS_ROOT_ENV,
    MAX_ACTIVE_RUNS_ENV,
    READONLY_ENV,
    ActiveRun,
    DatasetInfo,
    ForgeError,
    ForgeRequest,
    ForgeResult,
    InspectRequest,
    RunActiveError,
    RunArtifact,
    RunEvent,
    RunRequest,
    RunState,
    TrainerInfo,
)
from argus_forge.runner import prepare_run
from argus_forge.server.idempotency import (
    IDEMPOTENCY_KEY_HEADER,
    INVALID_KEY_DETAIL,
    REPLAYED_HEADER,
    IdempotencyStore,
    env_retention_s,
    key_hash,
    request_fingerprint,
    valid_key,
)
from argus_forge.server.jobs import Job, JobRegistry

logger = structlog.get_logger()

# Browser origins allowed by a bare --cors: the argus-studio dev frontend.
_LOCALHOST_ORIGINS = ["http://localhost:3000", "http://127.0.0.1:3000"]


def _normalize_origin(origin: str) -> str:
    """An ``Origin`` header value in the form browsers actually send it.

    Trailing slashes and surrounding whitespace are a common way to write an
    allow-list entry that can never match, since Starlette and the write guard
    both compare the header verbatim.
    """
    return origin.strip().rstrip("/")


def _dedupe(origins: Iterable[str]) -> list[str]:
    """*origins* with duplicates dropped, first occurrence winning."""
    seen: set[str] = set()
    out: list[str] = []
    for origin in origins:
        if origin and origin not in seen:
            seen.add(origin)
            out.append(origin)
    return out


def _resolve_within(root: Path, resolved_root: Path, requested: str) -> Path:
    """*requested* as a path under *root*, refusing traversal escapes.

    ``requested`` is canonically relative to the root; an absolute path is
    tolerated when it lies inside the root, since the studio UI echoes back the
    absolute ``export_dir`` forge itself reported.

    Containment is decided on the fully resolved path (*resolved_root* is the
    root's own realpath), so a symlink pointing out of the root is refused
    rather than followed. The value *returned* keeps the caller's spelling —
    only made absolute — because :func:`resolve_export_dir` owns that policy and
    ``path_map`` prefixes are matched against the un-dereferenced form.

    The check is run on the *absolutised* candidate, i.e. on exactly the path
    this function returns and every caller then opens. Resolving the raw
    candidate instead would validate a different file: ``os.path.abspath``
    cancels ``..`` lexically while ``resolve()`` cancels it against the symlink's
    *target*, so for a root containing ``d -> <root>/x/y`` the request
    ``d/../../evil`` resolves to ``<root>/evil`` (inside, so it would pass) yet
    abspaths to ``<root>/../evil`` (outside, and that is the path actually used).
    Deciding on the returned form keeps "checked" and "used" the same file.
    """
    candidate = Path(requested) if os.path.isabs(requested) else root / requested
    absolute = Path(os.path.abspath(candidate))
    try:
        # Rooted at "/", safe_join can only refuse what it cannot resolve: a NUL,
        # a backslash, an unreadable component, or a symlink loop (which
        # Path.resolve() stopped raising for in 3.13). Containment is decided
        # below, against the export root, so forge keeps its own messages.
        probe = safe_join("/", absolute, allow_absolute=True, allow_root=True)
    except PathRefused as exc:
        raise HTTPException(status_code=400, detail=f"malformed path: {requested}") from exc
    if probe == resolved_root:
        # An empty or "." export_dir lands here. Treating it as "the whole
        # shared volume is one dataset" would merge every sibling export and
        # write a forge/ tree at the root, so it is a request error.
        raise HTTPException(
            status_code=400,
            detail="export_dir must name a directory under the export root, not the root itself",
        )
    if resolved_root not in probe.parents:
        raise HTTPException(status_code=400, detail=f"path escapes the export root: {requested}")
    return absolute


class NDJSONResponse(StreamingResponse):
    """StreamingResponse fixed to NDJSON, so the route's OpenAPI advertises
    ``application/x-ndjson`` instead of the default (misleading) JSON."""

    media_type = "application/x-ndjson"


async def _ndjson(events: AsyncIterator[RunEvent]) -> AsyncIterator[str]:
    async for event in events:
        yield event.model_dump_json() + "\n"


def _stream(job: Job) -> NDJSONResponse:
    """An NDJSON view of *job* — retained events, then live ones — tagged with its run id."""
    return NDJSONResponse(_ndjson(job.subscribe()), headers={"X-Training-Run-Id": job.run_id})


TRAINING_DISABLED_DETAIL = (
    "training is disabled on this host — POST /config still renders configs (dry-run) to run elsewhere"
)
CONFIG_WRITE_DISABLED_DETAIL = (
    "training is disabled on this host, so POST /config writes nothing — "
    'send "dry_run": true to render the configs without writing them'
)


def env_readonly() -> bool:
    """Whether demo-safe mode is on, per ``ARGUS_FORGE_READONLY``.

    This is a *protection* flag, so it fails **safe**: a set-but-unrecognised
    value (a typo like ``=y`` or ``=enabled``) keeps the guard on rather than
    silently enabling training and writes on a host that is unauthenticated and
    public by assumption. ``env_flag`` raises on such a value (argus-cortex 0.21),
    so it is checked here first.
    Unset, or an explicit falsy value (``0``/``false``/``no``/``off``), allows
    runs. Never fatal — under compose's ``restart: unless-stopped`` a hard exit
    would be a crash loop.
    """
    # Read where env_flag reads (the environment, then the suite file), so a typo
    # in either place fails safe rather than only one in the environment.
    raw = (READONLY.get() or "").strip().lower()
    if raw and raw not in FALSY and raw not in TRUTHY:
        logger.warning("readonly_unrecognised_value", env=READONLY_ENV, readonly=True, use="1 or 0")
        return True
    on = env_flag(READONLY)
    # A suite-file line cortex can't parse (an unclosed quote) reads as unset, which
    # would allow runs: the same typo, one step earlier, so it fails safe too. The
    # environment still wins: this applies only when it leaves the flag unset.
    if not READONLY.get() and _suite_file_readonly_unparsed():
        logger.warning("readonly_unparseable_in_suite_file", env=READONLY_ENV, readonly=True)
        return True
    return on


def _suite_file_readonly_unparsed() -> bool:
    """Whether the suite file cortex reads has an ``ARGUS_FORGE_READONLY`` line it skipped as unparseable."""
    path = suite_settings.suite_file()
    if path is None:
        return False
    try:
        suite_settings.read_suite_file(path)  # the same owner-only checks: a refused file is no file
        text = path.read_text(encoding="utf-8-sig")
    except (OSError, ValueError):  # SettingsRefused and UnicodeDecodeError are ValueErrors
        return False
    # Number lines as parse_env does (read_text already made every line ending "\n"). splitlines() also breaks on
    # form feeds and Unicode separators, which would look up the wrong line and miss the flag.
    lines = text.split("\n")
    _, bad = suite_settings.parse_env(text)
    named = re.compile(rf"\s*(?:export\s+)?{READONLY_ENV}\s*=")
    return any(0 < n <= len(lines) and named.match(lines[n - 1]) for n in bad)


DEFAULT_MAX_ACTIVE_RUNS = 1


def env_max_active_runs() -> int:
    """How many runs may be active at once, per ``ARGUS_FORGE_MAX_ACTIVE_RUNS`` (default 1).

    Unset, unparseable or below 1 falls back to the default (with a warning for
    the latter two): never fatal, like the other deployment knobs, and never
    looser than the default by accident.
    """
    raw = MAX_ACTIVE_RUNS.get() or ""
    if not raw:
        return DEFAULT_MAX_ACTIVE_RUNS
    try:
        value = int(raw)
    except ValueError:
        value = 0
    if value < 1:
        logger.warning("max_active_runs_invalid", env=MAX_ACTIVE_RUNS_ENV, default=DEFAULT_MAX_ACTIVE_RUNS)
        return DEFAULT_MAX_ACTIVE_RUNS
    return value


class _RunActive(Exception):
    """Raised inside ``POST /run`` when an active run blocks a new one; answered as a 409 RunActiveError.

    Either the active-run limit is reached, or (*same_output*) *blocking* already
    trains this export with this trainer, so both would write the same files.
    """

    def __init__(self, blocking: Job, limit: int, *, same_output: bool = False) -> None:
        self.blocking = blocking
        self.limit = limit
        self.same_output = same_output


def _run_active_response(exc: _RunActive) -> JSONResponse:
    job = exc.blocking
    if exc.limit == 1:
        detail = f"a run is already active (run {job.run_id}, {_describe(job)}); wait for it to finish or cancel it"
    elif exc.same_output:
        detail = (
            f"run {job.run_id} is already active for this export and trainer ({_describe(job)}), and both would "
            "write the same output; wait for it to finish or cancel it"
        )
    else:
        detail = (
            f"{exc.limit} runs are already active, the most this server allows (oldest: run {job.run_id}, "
            f"{_describe(job)}); wait for one to finish or cancel it"
        )
    body = RunActiveError(
        detail=detail,
        active_run=ActiveRun(run_id=job.run_id, status=job.status),
    )
    return JSONResponse(status_code=409, content=body.model_dump(mode="json"))


def _describe(job: Job) -> str:
    """The run's status for a person: ``running`` covers a run still queued for its GPU lease."""
    return "queued or running" if job.status == "running" else job.status


def _refuse_training(scope: Scope, headers: Headers) -> str | None:
    """Refuse every unsafe method on a ``/run`` route (demo-safe mode).

    Path-based rather than per-route, so a ``/run`` endpoint added later is
    covered without a guard to forget, and so the refusal lands *before* the
    body is validated — on such a host a malformed request deserves the same
    answer as a well-formed one, and a 422 would imply it could have worked.
    """
    path = scope.get("path", "")
    if path == "/run" or path.startswith("/run/"):
        return TRAINING_DISABLED_DETAIL
    return None


# The names the suite's own containers reach forge by: its ``argus.peer`` name and its compose service name. No public
# DNS record can hold a single-label name, so a rebound page can't carry one. Trusted for the Host check only: a page
# served from one of them still can't write unless ARGUS_FORGE_TRUSTED_HOSTS lists it.
OWN_HOSTS = ("forge", "argus-forge")


def create_app(
    cors: bool = False,
    cors_origins: list[str] | None = None,
    cors_allow_any: bool = False,
    export_root: str | None = None,
    allow_run: bool | None = None,
    trusted_hosts: list[str] | None = None,
    state_dir: str | None = None,
    idempotency_retention_s: float | None = None,
    max_active_runs: int | None = None,
    host: str | None = None,
) -> FastAPI:
    """Create the forge FastAPI application.

    Request-supplied ``export_dir`` values are untrusted: they must name a
    directory under *export_root*, and the endpoints refuse outright when it is
    not configured. *export_root* falls back to ``ARGUS_FORGE_EXPORT_ROOT`` then
    ``FORGE_EXPORT_PATH``.

    CORS: *cors* allows the localhost studio frontend, *cors_origins* names
    additional origins (defaulting to ``FORGE_CORS_ORIGINS``), and
    *cors_allow_any* — or a literal ``"*"`` among the origins — grants
    credential-less reads to anyone. Named origins keep their cross-site write
    grant even alongside the wildcard, so a public demo can still drive its own
    frontend.

    *allow_run* defaults to ``ARGUS_FORGE_READONLY``. With ``allow_run=False``
    (demo-safe mode) the app renders configs but never trains or writes: every
    ``/run`` route is 403, so is a ``POST /config`` that is not a ``dry_run``,
    and ``GET /health`` reports ``training: disabled``.

    *state_dir* (default ``ARGUS_FORGE_STATE_DIR``) keeps run records on disk so
    a restart doesn't forget them (see :class:`~argus_forge.server.jobs.RunStore`);
    unset, runs live in memory only. ``POST /run`` ``Idempotency-Key`` records are
    kept beside them (``<state_dir>/idempotency``), for *idempotency_retention_s*
    seconds (default ``ARGUS_FORGE_IDEMPOTENCY_RETENTION_S``, else 24 h).

    *max_active_runs* (default ``ARGUS_FORGE_MAX_ACTIVE_RUNS``, else 1) caps the
    runs active at once — queued for a GPU lease or running; ``POST /run`` past
    it is a 409 :class:`~argus_forge.models.RunActiveError`. So is a second run
    of one export with one trainer below it: both would write the same output.

    *trusted_hosts* (default ``FORGE_TRUSTED_HOSTS``) names the hosts this server
    is reached by, so a page it serves itself (``/docs``) can write when it is
    reached by a DNS name; IP literals and ``localhost`` need no entry. Every
    request, reads included, under a ``Host`` that is none of these, ``forge`` or
    ``argus-forge`` is a 403 ``untrusted Host`` (ADR 0013).

    *host* is the address the server binds (``serve --host``). Every request but
    a read needs ``Authorization: Bearer $ARGUS_FORGE_API_TOKEN``; with the token
    unset, that is a 503 unless *host* names a loopback address (argus-cortex
    ADR-0012). Not passed, the app cannot know its bind (an embedder, a direct
    ``uvicorn``), so it is closed: cortex's default.
    """
    raw_root = export_root or EXPORT_ROOT.get()
    root = Path(raw_root) if raw_root else None
    # Resolved once: it cannot change for the life of the app, and doing it per
    # request would put a realpath walk on the event loop (including on /health,
    # which a liveness probe hits constantly). A root that cannot be resolved at
    # all — a symlink loop, an unreadable parent — leaves the API closed rather
    # than raising out of /health.
    resolved_root: Path | None = None
    root_error: str | None = None
    if root is None:
        root_error = f"no export root configured (set {ARGUS_ROOT_ENV} or pass --export-root)"
    else:
        try:
            resolved_root = root.resolve()
        except (ValueError, OSError, RuntimeError):
            root_error = f"export root cannot be resolved: {raw_root}"

    raw_state = state_dir or STATE_DIR.get() or None
    registry = JobRegistry(Path(raw_state) if raw_state else None, export_root=resolved_root)
    idempotency = IdempotencyStore(
        Path(raw_state) if raw_state else None,
        retention_s=idempotency_retention_s if idempotency_retention_s is not None else env_retention_s(),
    )

    if allow_run is None:
        allow_run = not env_readonly()
    run_limit = max_active_runs if max_active_runs is not None else env_max_active_runs()
    if run_limit < 1:
        raise ValueError("max_active_runs must be >= 1")
    # One lock for every POST /run, keyed or not: the active-run check and the
    # run's creation happen under it, so concurrent requests cannot all see
    # "nothing active" and each start a run.
    admission = asyncio.Lock()

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        # Register argus-forge with the GPU broker now rather than at the first
        # run (nothing without ARGUS_GPU_BROKER_URL; never waits on the broker).
        # On shutdown, cancel every in-flight run so no trainer is left without
        # an owner in this process, then sign off with the broker.
        async with gpu.keep_registered():
            try:
                yield
            finally:
                await registry.shutdown()

    # Every route but a read needs the service token, /run (code execution on
    # the host) and /config included. Without a token only a loopback-bound
    # server runs open; once one is set it is required on loopback too.
    # No host given: closed, as cortex's api_token defaults.
    open_without_token = host is not None and is_loopback_host(host)
    app = FastAPI(
        title="Argus Forge",
        description="Training bridge: curated exports in, ready-to-run LoRA training configs out.",
        version=__version__,
        lifespan=lifespan,
        dependencies=[Depends(api_token(API_TOKEN_ENV, open_without_token=open_without_token))],
    )

    @app.exception_handler(_RunActive)
    async def run_active_handler(_request: object, exc: _RunActive) -> JSONResponse:
        return _run_active_response(exc)

    raw_origins = cors_origins if cors_origins is not None else (CORS_ORIGINS.get() or "").split(",")
    origins = _dedupe(_normalize_origin(o) for o in raw_origins)

    # A literal wildcard is only honoured by browsers without credentials; with
    # allow_credentials=True Starlette reflects any Origin back, which defeats
    # the allow-list entirely. An explicit "*" in the allow-list means the same
    # thing as --cors-any, so it takes the same safe path rather than silently
    # becoming origin reflection.
    wildcard = cors_allow_any or "*" in origins
    cors_enabled = bool(cors or origins or cors_allow_any)
    # Origins the operator actually named. --cors-origin *adds* to the localhost
    # dev frontend rather than replacing it, so the defaults ride along whenever
    # CORS is on at all — naming a production origin must not silently cost you
    # the studio frontend you were already developing against. The wildcard does
    # not erase this list either: it grants anonymous reads to everyone while the
    # named origins keep the cross-site write grant they were given explicitly.
    named = _dedupe([*(_LOCALHOST_ORIGINS if cors_enabled else []), *(o for o in origins if o != "*")])

    # Demo-safe mode: refuse every /run route before the body is validated.
    # Registered first so it is the innermost guard — a hostile cross-origin
    # caller is told it is cross-origin, not what this host can do.
    if not allow_run:
        app.add_middleware(WriteGuard, refuse=_refuse_training)

    # CORS is not a write boundary — see cross_site_refuse for why an unauthed
    # LAN/localhost server must gate unsafe methods on Origin itself. Registered
    # before CORSMiddleware so CORS ends up the outer layer (add_middleware
    # inserts at 0) and can still annotate a refused write, so the caller sees a
    # readable 403 rather than an opaque CORS error.
    raw_hosts = trusted_hosts if trusted_hosts is not None else (TRUSTED_HOSTS.get() or "").split(",")
    hosts = [h for h in raw_hosts if h.strip()]
    app.add_middleware(WriteGuard, refuse=cross_site_refuse(named, trusted_hosts=hosts))
    # Reads too: a page on a DNS name rebound to this machine could otherwise read every run and its log.
    app.add_middleware(HostGuard, trusted_hosts=(*hosts, *OWN_HOSTS))

    if cors_enabled:
        from fastapi.middleware.cors import CORSMiddleware

        app.add_middleware(
            CORSMiddleware,
            allow_origins=["*"] if wildcard else named,
            allow_credentials=not wildcard,
            allow_methods=["*"],
            allow_headers=["*"],
            # Non-simple headers are hidden from cross-origin JS unless exposed;
            # the run-id join key rides here on GET /run/{id}/stream.
            # Idempotent-Replayed tells a retrying POST /run it got an earlier run back.
            expose_headers=["X-Training-Run-Id", REPLAYED_HEADER],
        )

    # What /health advertises. Two things it must NOT do: claim a root that no
    # request can actually use, and hand back a spelling that defeats path_map.
    #
    # `resolve()` is non-strict, so an unmounted volume (the published image run
    # without -v, the commonest misconfiguration) resolves fine — health would
    # answer "ok" with a root while every /inspect, /config and /run 400s on
    # "not a directory". One is_dir() at startup, off the request path, keeps the
    # probe honest. It is deliberately a snapshot: a volume mounted later still
    # works, because _fenced re-checks per request; health merely under-reports.
    #
    # The spelling is the *un-dereferenced* absolute form, the same policy
    # resolve_export_dir owns and that /inspect returns, because path_map
    # prefixes are matched against it — reporting the realpath of a symlinked
    # root (/data/out -> /mnt/big/out) would make a client that echoes this value
    # back silently lose every rewrite.
    health_root: str | None = None
    if root is not None and resolved_root is not None and root.is_dir():
        health_root = str(Path(os.path.abspath(root)))

    def _fenced(export_dir: str) -> Path:
        """A request's ``export_dir``, proven to lie under the export root.

        Called from inside the ``asyncio.to_thread`` hop, like every other
        filesystem touch in this module — ``resolve()``/``is_dir()`` are
        blocking syscalls and the export root is by design a shared (often
        network-mounted) volume.
        """
        if root is None or resolved_root is None:
            raise HTTPException(status_code=400, detail=root_error)
        if not root.is_dir():
            raise HTTPException(status_code=400, detail=f"export root is not a directory: {raw_root}")
        return _resolve_within(root, resolved_root, export_dir)

    # argus-cortex's ServiceHealth (the suite's one /health shape) plus forge's own
    # fields, which keep their names and meaning. The extras are fixed for the
    # life of the app, so they are built once rather than stat'ing the export
    # root on every liveness probe. No dependency checks and no readiness: forge
    # has no loading phase and probes nothing per request, so the route is always
    # 200 with status "ok", as before. Registered outside the OpenAPI document.
    health_extra = {
        "export_root": health_root,
        # Lets a client disable its train affordance up front instead of
        # learning about demo-safe mode from a 403.
        "training": "enabled" if allow_run else "disabled",
    }
    install_health(
        app,
        service="argus-forge",
        # The package's own version, not the installed distribution's: the image
        # is built with VERSION handed in, and /health reports it verbatim.
        version=__version__,
        capabilities=["training"] if allow_run else [],
        read_only=not allow_run,
        # api_token_required is read per call: the token is read per request too,
        # so setting or rotating it needs no restart.
        extra=lambda: {
            **health_extra,
            "api_token_required": api_token_required(API_TOKEN_ENV, open_without_token),
        },
    )

    @app.get("/trainers", response_model=list[TrainerInfo])
    async def trainers() -> list[TrainerInfo]:
        return list(TRAINER_INFO.values())

    @app.post("/inspect", response_model=DatasetInfo)
    async def inspect(req: InspectRequest) -> DatasetInfo:
        def work() -> DatasetInfo:
            info, _ = inspect_export(resolve_export_dir(str(_fenced(req.export_dir))), req.category, resolved_root)
            return info

        try:
            return await asyncio.to_thread(work)
        except ForgeError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    TRAINING_DISABLED = {403: {"description": "training is disabled on this host"}}

    CONFIG_RESPONSES = {
        **TRAINING_DISABLED,
        409: {"description": "this export has a run in progress; wait for it to finish before rewriting its config"},
    }

    @app.post("/config", response_model=ForgeResult, responses=CONFIG_RESPONSES)
    async def config(req: ForgeRequest) -> ForgeResult:
        if not allow_run and not req.dry_run:
            # A demo-safe host is unauthenticated and publicly reachable by
            # assumption, and a non-dry /config overwrites the curator's
            # metadata.jsonl and plants an executable train.sh on the shared
            # volume. Refused rather than quietly rendered as a dry run: a 200
            # here reads as "written" to a caller that goes on to train (#52).
            # Before the containment check, so nothing on disk is probed.
            raise HTTPException(status_code=403, detail=CONFIG_WRITE_DISABLED_DETAIL)

        def work(fenced: str | None = None) -> ForgeResult:
            # Rewrite to the containment-checked path, so everything downstream
            # (emitters, caption collection, the forge/ tree) inherits the
            # fence. export_root fences the *other* untrusted paths a
            # request reaches: the manifest's abs_path caption sources, and any
            # symlink in the export that a read or write would follow. It is a
            # server-side argument, never a request field, so no caller can widen
            # its own fence.
            fenced = fenced or str(_fenced(req.export_dir))
            return forge_config(
                req.model_copy(update={"export_dir": fenced}),
                export_root=str(resolved_root),
            )

        async def write(fenced: str | None = None) -> ForgeResult:
            try:
                return await asyncio.to_thread(work, fenced)
            except ForgeError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            except HTTPException:
                # A containment refusal is already the right status; do not let the
                # catch-all below relabel it as a 500.
                raise
            except Exception as exc:
                raise HTTPException(status_code=500, detail=f"forge failed: {exc}") from exc

        if req.dry_run:
            return await write()

        # A writing /config for an export whose trainer is running would change
        # files mint still reads back, and diffusers' metadata.jsonl which the
        # trainer keeps reading. Hold the same lock as POST /run so a write
        # cannot land between a run's snapshot and its start.
        async with admission:
            # Off the loop (the root may be a slow mount), and once: the run check and the write use one result.
            fenced = str(await asyncio.to_thread(_fenced, req.export_dir))
            holder = await asyncio.to_thread(registry.active_run_for_export, fenced)
            if holder is not None:
                raise HTTPException(
                    status_code=409,
                    detail=(
                        f"export {holder.export_dir} has run {holder.run_id} in progress; "
                        "wait for it to finish before rewriting its config"
                    ),
                )
            return await write(fenced)

    RUN_RESPONSES = {
        **TRAINING_DISABLED,
        409: {
            "model": RunActiveError,
            "description": "a run is already active (queued for its GPU lease, or running), or one already trains this "
            "export with this trainer: the body is a "
            "RunActiveError with code run_active. Or the Idempotency-Key was already used with a different "
            "request body, or the run it started is no longer retained: a plain {detail} with no code",
        },
        422: {"description": "invalid request body, or an invalid Idempotency-Key header"},
    }

    @app.post("/run", response_model=RunState, status_code=202, responses=RUN_RESPONSES)
    async def run(
        req: RunRequest,
        response: Response,
        idempotency_key: str | None = Header(
            default=None,
            alias=IDEMPOTENCY_KEY_HEADER,
            description="Optional, 1-200 printable ASCII characters. A retry with the same key and body returns "
            "the run the first request started (Idempotent-Replayed: true) instead of starting another. "
            "Keys are global to this server and remembered for ARGUS_FORGE_IDEMPOTENCY_RETENTION_S seconds "
            "(default 24 h), or for as long as their run is active.",
        ),
    ) -> RunState:
        # Demo-safe mode never reaches here: the WriteGuard above refuses every
        # /run route before the body is validated.
        async def start() -> Job:
            def work() -> tuple[RunRequest, list[str], str]:
                fenced = req.model_copy(update={"export_dir": str(_fenced(req.export_dir))})
                command, cwd = prepare_run(fenced)
                return fenced, command, cwd

            # One critical section across every request: check, validate, create.
            # The check comes first, so a request that would be refused touches
            # nothing on disk; it holds across the validation's await, which is
            # exactly the window two concurrent requests would otherwise both
            # pass the check in.
            async with admission:
                active: list[Job] = []
                if not req.dry_run:  # a dry run takes no lease and starts no process
                    active = registry.active_runs()
                    if len(active) >= run_limit:
                        raise _RunActive(active[0], run_limit)
                # Validate (off the event loop) so a missing/invalid config is a
                # 400. The run then executes on a background job that outlives this
                # request; the caller gets its id back and watches via GET /run/{id}/stream.
                try:
                    fenced, command, cwd = await asyncio.to_thread(work)
                    if active:  # below a raised limit: the config snapshot still names the export's one output dir
                        holder = await asyncio.to_thread(
                            registry.active_run_for_export, fenced.export_dir, fenced.trainer
                        )
                        if holder is not None:
                            raise _RunActive(holder, run_limit, same_output=True)
                    return registry.start(fenced, command, cwd)
                except ForgeError as exc:
                    raise HTTPException(status_code=400, detail=str(exc)) from exc

        if idempotency_key is None:
            return (await start()).state()

        if not valid_key(idempotency_key):
            raise HTTPException(status_code=422, detail=INVALID_KEY_DETAIL)  # never echo the value
        khash = key_hash(idempotency_key)
        fingerprint = request_fingerprint(req)

        def active(run_id: str) -> bool:
            job = registry.get(run_id)
            return job is not None and job.active

        await idempotency.prune(active)
        # Check-and-create under the key's lock, so concurrent requests with one
        # new key start exactly one run between them. The replay and key-clash
        # answers come before start()'s active-run check: a client retrying its
        # own request gets its own run back, never a 409 about it. A request the
        # active-run check refuses raises out of start() before the key is
        # recorded, so the same key starts a run once nothing is active.
        async with idempotency.hold(khash):
            record = idempotency.get(khash)
            if record is not None and idempotency.expired(record) and not active(record.run_id):
                record = None  # expired but not yet pruned: the key is free again
            if record is not None:
                if record.fingerprint != fingerprint:
                    raise HTTPException(
                        status_code=409,
                        detail=f"this {IDEMPOTENCY_KEY_HEADER} was already used for a different request "
                        f"(run {record.run_id}); send a new key to start another run",
                    )
                job = registry.get(record.run_id)
                if job is None:
                    raise HTTPException(
                        status_code=409,
                        detail=f"this {IDEMPOTENCY_KEY_HEADER} started run {record.run_id}, "
                        "which this server no longer retains; send a new key to start another run",
                    )
                response.headers[REPLAYED_HEADER] = "true"
                return job.state()
            job = await start()
            record = idempotency.new_record(khash, job.run_id, fingerprint)
            idempotency.put(record)
            await asyncio.to_thread(idempotency.save, record)
            return job.state()

    @app.get("/runs", response_model=list[RunState])
    async def runs() -> list[RunState]:
        return [job.state() for job in registry.list()]

    def _require_job(run_id: str) -> Job:
        """Resolve a run by id or 404 — shared by the three /run/{id} endpoints."""
        job = registry.get(run_id)
        if job is None:
            raise HTTPException(status_code=404, detail=f"no such run: {run_id}")
        return job

    NOT_FOUND = {404: {"description": "no such run"}}

    @app.get("/run/{run_id}", response_model=RunState, responses=NOT_FOUND)
    async def run_status(job: Job = Depends(_require_job)) -> RunState:
        return job.state()

    LORA_RESPONSES = {
        404: {"description": "no such run, or the run left no LoRA where its config says"},
        409: {"description": "the run has not succeeded (still running, failed, or cancelled)"},
    }

    @app.get("/run/{run_id}/lora", response_model=RunArtifact, responses=LORA_RESPONSES)
    async def run_lora(job: Job = Depends(_require_job)) -> RunArtifact:
        """The LoRA a succeeded run trained: its path, sha256 and size (also on ``RunState.lora``)."""
        if job.status != "succeeded":
            raise HTTPException(status_code=409, detail=f"run {job.run_id} is {job.status}, not succeeded")
        if job.lora is None:
            detail = "a dry run trains nothing" if job.req.dry_run else (job.message or "no LoRA was found")
            raise HTTPException(status_code=404, detail=f"run {job.run_id} has no LoRA: {detail}")
        return job.lora

    @app.get("/run/{run_id}/stream", response_class=NDJSONResponse, responses=NOT_FOUND)
    async def run_stream(job: Job = Depends(_require_job)) -> NDJSONResponse:
        return _stream(job)

    @app.post("/run/{run_id}/cancel", response_model=RunState, responses=NOT_FOUND)
    async def run_cancel(job: Job = Depends(_require_job)) -> RunState:
        await job.cancel()
        return job.state()

    return app
