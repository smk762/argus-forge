"""argus-forge CLI — ``config``, ``run``, ``inspect``, ``trainers``, ``schema``, ``serve``."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
import signal
import sys
from pathlib import Path

import structlog

from argus_forge.models import TARGET_CATEGORIES

try:
    import typer
    from typer import Argument, Option
except ImportError as _exc:  # pragma: no cover
    print("CLI requires: pip install argus-forge[cli]", file=sys.stderr)
    raise SystemExit(1) from _exc

app = typer.Typer(
    name="argus-forge",
    help="Training bridge: turn curated dataset exports into ready-to-run LoRA training configs.",
    no_args_is_help=True,
)


@app.callback()
def _cli(verbose: bool = Option(False, "--verbose", "-v", help="Show info/debug logs")) -> None:
    """Keep stdout clean for --json output; ``serve`` re-enables info logs."""
    level = logging.DEBUG if verbose else logging.WARNING
    _configure_logging(level)


def _configure_logging(level: int) -> None:
    """Logs go to stderr at *level*: stdout carries only the command's output, so a
    warning (or a --verbose info line) can never corrupt a --json document."""
    structlog.configure(
        wrapper_class=structlog.make_filtering_bound_logger(level),
        # Resolve sys.stderr per logger, not once: a captured stream (a test runner's)
        # can be closed by the time a later log line is written.
        logger_factory=lambda *_: structlog.PrintLogger(sys.stderr),
    )


@app.command()
def config(
    export_dir: Path = Argument(..., help="Curator export dir (images + manifest.jsonl + .txt sidecars)"),
    trainer: str = Option("kohya", "--trainer", "-t", help="kohya | onetrainer | diffusers"),
    base_model: str | None = Option(None, "--base-model", help="Checkpoint/repo (default: manifest, else SDXL base)"),
    trigger: str | None = Option(None, "--trigger", help="Concept token (default: slug of the export dir name)"),
    output_name: str | None = Option(None, "--output-name", help="LoRA filename stem (default: <dir>-lora)"),
    category: str | None = Option(
        None, "--category", help=f"Override manifest category: {'|'.join(TARGET_CATEGORIES)}"
    ),
    repeats: int | None = Option(None, "--repeats", help="Override per-image repeats"),
    epochs: int | None = Option(None, "--epochs", help="Override epochs"),
    network_dim: int | None = Option(None, "--network-dim", help="Override LoRA rank"),
    network_alpha: int | None = Option(None, "--network-alpha", help="Override LoRA alpha"),
    unet_lr: float | None = Option(None, "--unet-lr", help="Override UNet learning rate"),
    text_encoder_lr: float | None = Option(None, "--text-encoder-lr", help="Override text-encoder learning rate"),
    optimizer: str | None = Option(None, "--optimizer", help="Override optimizer (kohya name, e.g. AdamW8bit)"),
    scheduler: str | None = Option(None, "--scheduler", help="Override LR scheduler"),
    resolution: int | None = Option(None, "--resolution", help="Override training resolution"),
    batch_size: int | None = Option(None, "--batch-size", help="Override batch size"),
    precision: str | None = Option(None, "--precision", help="Override mixed precision (bf16/fp16)"),
    collect_captions: bool = Option(
        True,
        "--collect-captions/--no-collect-captions",
        help="Copy .txt sidecars from manifest source paths into the export",
    ),
    path_map: list[str] = Option(
        [],
        "--path-map",
        help="Rewrite a path prefix in emitted configs, as CONTAINER=HOST (one entry per flag; also FORGE_PATH_MAP env)",
    ),
    dry_run: bool = Option(False, "--dry-run", help="Print rendered files without writing anything"),
    as_json: bool = Option(False, "--json", help="Print the full ForgeResult as JSON"),
) -> None:
    """Emit a ready-to-run training config for a curated export."""
    from argus_forge.core import forge_config, path_map_entry
    from argus_forge.emitters.base import map_path
    from argus_forge.models import ForgeError, ForgeRequest, ParamOverrides

    try:
        # Inside the try: an out-of-range override (--repeats 0) is a clean error, not a traceback.
        overrides = ParamOverrides(
            repeats=repeats,
            epochs=epochs,
            network_dim=network_dim,
            network_alpha=network_alpha,
            unet_lr=unet_lr,
            text_encoder_lr=text_encoder_lr,
            optimizer=optimizer,
            scheduler=scheduler,
            resolution=resolution,
            batch_size=batch_size,
            precision=precision,
        )
        req = ForgeRequest(
            export_dir=str(export_dir),
            trainer=trainer,  # type: ignore[arg-type]  (pydantic validates the literal)
            base_model=base_model,
            trigger=trigger,
            output_name=output_name,
            category=category,  # type: ignore[arg-type]
            overrides=overrides,
            collect_captions=collect_captions,
            # One entry per flag, parsed individually — paths may contain commas.
            path_map=dict(path_map_entry(entry, source="--path-map") for entry in path_map),
            dry_run=dry_run,
        )
        result = forge_config(req)
    except (ForgeError, ValueError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(1) from exc

    if as_json:
        typer.echo(result.model_dump_json(indent=2))
        return

    p = result.params
    typer.echo(f"Forged {result.trainer} config for {result.export_dir}")
    typer.echo(
        f"  {p.images} images x {p.repeats} repeats x {p.epochs} epochs "
        f"= {p.total_steps} samples ({p.optimizer_steps} steps @ batch {p.batch_size})"
    )
    typer.echo(f"  dim/alpha {p.network_dim}/{p.network_alpha} · lr {p.unet_lr}/{p.text_encoder_lr} · {p.precision}")
    typer.echo(f"  base model: {result.base_model}")
    typer.echo(f"  trigger:    {result.trigger}")
    if result.captions_collected:
        typer.echo(f"  captions collected from sources: {result.captions_collected}")
    for w in result.warnings:
        typer.echo(f"  ! {w}")
    typer.echo("")
    if dry_run:
        for f in result.files:
            typer.echo(f"----- {f.name} -----")
            typer.echo(f.content)
    else:
        for f in result.files:
            typer.echo(f"  wrote {f.path}")
        run_hint = next((f.path for f in result.files if f.name.endswith("train.sh")), None)
        if run_hint:
            # The next step runs where the *mapped* paths live, so hint with those
            # even though the "wrote" lines above are forge's own (real) locations.
            from argus_forge.core import resolve_path_map

            effective_map = resolve_path_map(req.path_map)
            typer.echo(
                f"\nNext: review {map_path(result.out_dir, effective_map)}/README.md, "
                f"then run {map_path(run_hint, effective_map)}"
            )


def _run_exit_status(returncode: int | None, error_seen: bool) -> int:
    """The CLI's own exit code for a run: the trainer's return code (128+N for a
    signal death, per shell convention), or 1 if the run errored without a clean
    exit. Keeps a signal-killed or errored run from ever reporting success."""
    if returncode is None:
        return 1 if error_seen else 0
    if returncode < 0:  # killed by signal -N
        return 128 + (-returncode)
    return returncode or (1 if error_seen else 0)


@app.command()
def run(
    export_dir: Path = Argument(..., help="Forged export dir (contains forge/<trainer>/train.sh)"),
    trainer: str = Option("kohya", "--trainer", "-t", help="kohya | diffusers (onetrainer has no train.sh)"),
    env: list[str] = Option(
        [],
        "--env",
        help="Extra env for the trainer as KEY=VALUE (e.g. SD_SCRIPTS_DIR=~/kohya-ss/sd-scripts); one per flag",
    ),
    pass_env: list[str] = Option(
        [],
        "--pass-env",
        help="Name of a variable in your shell to pass on to the trainer, which inherits only those it is known to use "
        "(PATH, CUDA_*, HF_*, ...); one per flag",
    ),
    dry_run: bool = Option(False, "--dry-run", help="Print the command that would run, without executing it"),
    as_json: bool = Option(False, "--json", help="Stream raw NDJSON RunEvents instead of human-readable output"),
) -> None:
    """Run a forged training config: shell out to the trainer, streaming progress."""
    from argus_forge.models import TRAINER_SCRIPT_ENV_KEYS, ForgeError, RunRequest
    from argus_forge.runner import astream_run, is_suite_secret

    env_map: dict[str, str] = {}
    for item in env:
        key, sep, val = item.partition("=")
        if not sep or not key:
            typer.echo(f"Error: --env expects KEY=VALUE, got {item!r}", err=True)
            raise typer.Exit(1)
        env_map[key] = val
    for name in pass_env:
        if is_suite_secret(name):
            typer.echo(f"Error: --pass-env {name}: the trainer never gets the suite's own credentials", err=True)
            raise typer.Exit(1)
        if name not in os.environ:
            typer.echo(f"Error: --pass-env {name}: not set in this shell", err=True)
            raise typer.Exit(1)
    # A request may not say which trainer code runs, but this is the user's own
    # shell: --env sets these as `KEY=VALUE argus-forge run` would.
    own_env = {k: env_map.pop(k) for k in TRAINER_SCRIPT_ENV_KEYS if k in env_map}

    try:
        req = RunRequest(
            export_dir=str(export_dir),
            trainer=trainer,  # type: ignore[arg-type]  (pydantic validates the literal)
            env=env_map,
            dry_run=dry_run,
        )
    except ValueError as exc:  # pydantic ValidationError, e.g. an unknown --trainer
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(1) from exc
    os.environ.update(own_env)

    async def drive() -> int:
        returncode: int | None = None
        error_seen = False
        terminated_by: int | None = None
        loop = asyncio.get_running_loop()
        task = asyncio.current_task()

        def _on_sigterm() -> None:
            nonlocal terminated_by
            if terminated_by is not None:
                return
            terminated_by = signal.SIGTERM
            if task is not None:
                task.cancel()

        sigterm_registered = False
        if hasattr(signal, "SIGTERM"):
            with contextlib.suppress(NotImplementedError, RuntimeError, ValueError):
                loop.add_signal_handler(signal.SIGTERM, _on_sigterm)
                sigterm_registered = True
        try:
            async with contextlib.aclosing(astream_run(req, pass_env=pass_env)) as events:
                async for ev in events:
                    # Record the outcome before choosing an output format: --json must exit
                    # with the same status as the human-readable run.
                    if ev.type == "exit":
                        returncode = ev.returncode
                    elif ev.type == "error":
                        error_seen = True
                    if as_json:
                        typer.echo(ev.model_dump_json())
                        continue
                    if ev.type == "start":
                        typer.echo(f"▶ run {ev.run_id}: {' '.join(ev.command or [])} (cwd {ev.cwd})")
                        if dry_run:
                            typer.echo("  dry run — not executing")
                    elif ev.type == "log":
                        typer.echo(ev.message or "")
                    elif ev.type == "exit":
                        typer.echo(f"{'✔' if returncode == 0 else '✗'} run {ev.run_id} finished (exit {returncode})")
                    elif ev.type == "error":
                        typer.echo(f"Error: {ev.message}", err=True)
        except asyncio.CancelledError:
            if terminated_by is not None:
                return 128 + terminated_by
            raise
        finally:
            if sigterm_registered:
                loop.remove_signal_handler(signal.SIGTERM)
        return _run_exit_status(returncode, error_seen)

    try:
        exit_code = asyncio.run(drive())
    except ForgeError as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(1) from exc
    raise typer.Exit(exit_code)


@app.command()
def trust(
    export_dir: Path = Argument(..., help="Forged export dir whose launcher you edited"),
    trainer: str = Option("kohya", "--trainer", "-t", help="kohya | diffusers (onetrainer has no train.sh)"),
) -> None:
    """Approve an export's train.sh as it is now, so forge runs it. Read it first: a run executes it as you."""
    from argus_forge.models import ForgeError
    from argus_forge.runner import RUNNABLE_TRAINERS, trust_launcher

    if trainer not in RUNNABLE_TRAINERS:
        typer.echo(f"Error: trainer {trainer!r} has no launcher (runnable: {', '.join(RUNNABLE_TRAINERS)})", err=True)
        raise typer.Exit(1)
    try:
        script, digest = trust_launcher(str(export_dir), trainer)  # type: ignore[arg-type]  (checked above)
    except (ForgeError, OSError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(1) from exc
    typer.echo(f"Trusted {script} (sha256 {digest}). Edit it again and forge refuses it until you trust it again.")


@app.command()
def inspect(
    export_dir: Path = Argument(..., help="Curator export dir to inspect"),
    category: str | None = Option(
        None, "--category", help=f"Override manifest category: {'|'.join(TARGET_CATEGORIES)}"
    ),
    as_json: bool = Option(False, "--json", help="Print DatasetInfo (SpeechDataset for a speech export) as JSON"),
    held_out: Path | None = Option(
        None, "--held-out", help="Speech: the held-out export of the same split (refused if it shares a speaker)"
    ),
) -> None:
    """Summarise an export dir: images, captions, manifest, suggested params (or a speech export's clips)."""
    from argus_forge.manifest import inspect_export
    from argus_forge.models import ForgeError
    from argus_forge.speech import is_speech_export

    if is_speech_export(export_dir) or held_out is not None:
        _inspect_speech(export_dir, held_out, as_json)
        return

    try:
        info, _ = inspect_export(export_dir, category=category)  # type: ignore[arg-type]
    except ForgeError as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(1) from exc

    if as_json:
        typer.echo(info.model_dump_json(indent=2))
        return

    typer.echo(f"Export: {info.export_dir}")
    typer.echo(f"  images:   {info.image_count} ({info.caption_count} captioned)")
    if info.manifest_present:
        typer.echo(f"  manifest: v{info.manifest_version}, {info.manifest_rows} rows, {info.missing_from_disk} missing")
    else:
        typer.echo("  manifest: none (bare folder mode)")
    tp = info.target_profile
    typer.echo(f"  profile:  {tp.target_category} / {tp.target_style} / {tp.target_backend or '-'}")
    typer.echo(f"  size:     [{info.size_hint.tone}] {info.size_hint.text}")
    p = info.suggested
    typer.echo(
        f"  suggest:  {p.repeats} repeats x {p.epochs} epochs = {p.total_steps} samples, "
        f"dim/alpha {p.network_dim}/{p.network_alpha}, lr {p.unet_lr}/{p.text_encoder_lr}"
    )


def _inspect_speech(export_dir: Path, held_out: Path | None, as_json: bool) -> None:
    from argus_forge.models import ForgeError
    from argus_forge.speech import read_speech_export

    try:
        ds = read_speech_export(export_dir, held_out_dir=held_out)
    except ForgeError as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(1) from exc
    if as_json:
        typer.echo(ds.model_dump_json(indent=2))
        return
    typer.echo(f"Speech export: {ds.export_dir}")
    typer.echo(f"  manifest: speech v{ds.speech_manifest_version}, {ds.missing_from_disk} missing")
    typer.echo(f"  train:    {len(ds.clips)} clips, {ds.hours:.2f} h, {len(ds.speakers)} speakers")
    typer.echo(f"  held out: {len(ds.held_out)} clips")
    typer.echo(f"  language: {', '.join(ds.languages) or '-'}")
    tp = ds.target_profile
    typer.echo(f"  profile:  {tp.target_category} / {tp.target_backend or '-'}")
    for src in ds.sources:
        typer.echo(f"  source:   {src.corpus} ({src.license or 'no licence'}, {src.provenance.kind}) x{src.clips}")
    if ds.transcript_edits:
        typer.echo(f"  note:     {ds.transcript_edits} transcript(s) edited since export; the .txt wins")
    typer.echo("  emit:     no speech trainer yet (XTTS-v2 is argus-forge#56)")


@app.command()
def trainers() -> None:
    """List supported trainers and what forge emits for each."""
    from argus_forge.emitters import TRAINER_INFO

    for info in TRAINER_INFO.values():
        typer.echo(f"{info.id:12s} {info.label}")
        typer.echo(f"{'':12s}   files: {', '.join(info.files)}")
        typer.echo(f"{'':12s}   {info.notes}")


SCHEMA_REL_PATH = Path("schema/forge-wire.schema.json")


def default_schema_path() -> Path:
    """The committed wire schema of the checkout this module runs from, whatever the cwd.

    The schema is not package data: it lives at the repo root, two levels above
    ``src/argus_forge/``. Without a ``schema/`` dir there (an installed wheel),
    it falls back to ``schema/forge-wire.schema.json`` under the cwd.
    """
    repo_schema = Path(__file__).resolve().parents[2] / SCHEMA_REL_PATH
    return repo_schema if repo_schema.parent.is_dir() else SCHEMA_REL_PATH


@app.command()
def schema(
    output: Path | None = Option(
        None, "--output", "-o", help=f"Where to write the JSON Schema [default: the checkout's {SCHEMA_REL_PATH}]"
    ),
    check: bool = Option(False, "--check", help="Exit non-zero if the committed schema is stale (for CI)"),
) -> None:
    """Emit the wire-contract JSON Schema consumers codegen against."""
    from argus_cortex.wire import sync_schema

    from argus_forge.models import render_wire_schema

    if output is None:
        output = default_schema_path()

    result = sync_schema(render_wire_schema(), output, check=check, command="argus-forge schema")
    typer.echo(result.message, err=not result.ok)
    if not result.ok:
        raise typer.Exit(1)


@app.command()
def serve(
    port: int = Option(8103, "--port", "-p", help="Port to listen on"),
    host: str | None = Option(
        None,
        "--host",
        help="Host to bind to; loopback by default (0.0.0.0 for every interface: then every write needs "
        "ARGUS_FORGE_API_TOKEN)",
        show_default=False,
    ),
    cors: bool = Option(False, "--cors", help="Enable CORS for the localhost:3000 studio frontend"),
    cors_origin: list[str] = Option(
        [], "--cors-origin", help="Allowed CORS origin (repeatable; implies CORS; or FORGE_CORS_ORIGINS)"
    ),
    cors_any: bool = Option(
        False,
        "--cors-any",
        help="Allow ANY origin, credential-less (public demos; pair with --cors-origin to let your own frontend write)",
    ),
    export_root: str | None = Option(
        None,
        "--export-root",
        help="Contain request export_dir paths under this directory (or ARGUS_FORGE_EXPORT_ROOT); required by the API",
    ),
    no_run: bool = Option(
        False,
        "--no-run",
        help="Demo-safe mode: /run and a non-dry /config are refused with 403. Or ARGUS_FORGE_READONLY=1.",
    ),
    state_dir: str | None = Option(
        None,
        "--state-dir",
        help="Keep run records here so a restart doesn't forget them (or ARGUS_FORGE_STATE_DIR); unset: in memory",
    ),
) -> None:
    """Start the argus-forge micro-server (FastAPI) on :8103."""
    try:
        import uvicorn
    except ImportError as _exc:  # pragma: no cover
        typer.echo("Server requires: pip install argus-forge[server]", err=True)
        raise typer.Exit(1) from _exc

    from argus_cortex.server import DEFAULT_BIND, is_loopback_host

    from argus_forge.core import env_path_map
    from argus_forge.declared import API_TOKEN, CORS_ORIGINS, EXPORT_ROOT
    from argus_forge.models import API_TOKEN_ENV, ARGUS_ROOT_ENV, CORS_ORIGINS_ENV, ForgeError
    from argus_forge.server import create_app, env_readonly

    # argus-cortex's DEFAULT_BIND (loopback), resolved here rather than as the
    # option's default so importing the CLI never needs the server extra.
    host = host or DEFAULT_BIND

    _configure_logging(logging.INFO)
    try:
        env_path_map()  # fail fast at startup, not as a 400 on every /config
    except ForgeError as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(1) from exc

    # These warnings must describe the app create_app will actually build, so
    # they resolve the same env fallbacks it does — a warning that contradicts
    # the running server sends the operator to debug a working config.
    resolved_root = export_root or EXPORT_ROOT.get()
    # Normalised the way create_app normalises them, so a value that only *looks*
    # like an origin list (",", whitespace) is correctly reported as no CORS at
    # all rather than silently suppressing the warning for a server that has none.
    env_origins = [o for o in (CORS_ORIGINS.get() or "").split(",") if o.strip().rstrip("/")]
    cors_on = bool(cors or cors_origin or cors_any or env_origins)
    readonly = no_run or env_readonly()

    if not cors_on:
        typer.echo(
            "CORS is disabled — browser clients (e.g. the argus-studio frontend on :3000) "
            f"will fail with 'Failed to fetch'; pass --cors (or set {CORS_ORIGINS_ENV}) to allow them.",
            err=True,
        )
    if readonly:
        typer.echo(
            "Demo-safe mode: /run, and a /config that isn't a dry run, are refused with 403 (nothing is written).",
            err=True,
        )
    if not is_loopback_host(host) and not API_TOKEN.get():
        typer.echo(
            f"Bound off loopback with no {API_TOKEN_ENV}: /inspect, /config, /run and its cancel are refused with 503 "
            "until it is set. Reads (GET /runs, /run/{id}, /trainers, /health) stay open.",
            err=True,
        )
    if not resolved_root:
        typer.echo(
            "No export root — /inspect, /config and /run will refuse every request with a 400. "
            f"Pass --export-root (or set {ARGUS_ROOT_ENV}) to the dir holding curator exports.",
            err=True,
        )
    application = create_app(
        cors=cors,
        cors_origins=list(cors_origin) or None,
        cors_allow_any=cors_any,
        export_root=export_root,
        allow_run=not readonly,
        state_dir=state_dir,
        host=host,
    )
    uvicorn.run(application, host=host, port=port)


if __name__ == "__main__":
    app()
