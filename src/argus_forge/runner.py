"""Job-runner mode: shell out to the forged trainer and stream progress.

``argus-forge config`` writes a runnable launcher (``train.sh``) under
``<export_dir>/forge/<trainer>/``; this module executes it and streams the
trainer's output as :class:`RunEvent` NDJSON lines. The CLI ``run`` verb and the
server's ``POST /run`` are thin shells around :func:`astream_run`.

Trust model: ``/run`` executes a script forge generated, on the shared dataset
volume — the single-user LAN assumption of ``/config``. A launcher forge did not
write, and nobody approved, is refused (:mod:`argus_forge.launchers`). But note this is *not*
sandboxed: a trainer script runs real code, so treat reaching the port as
equivalent to shell access on the host.
A request's env may set only :data:`~argus_forge.models.RUN_ENV_KEYS` (which
GPU, and whether to download): every loader, shell and interpreter hook is
refused, and so is anything that chooses the trainer code
(:data:`~argus_forge.models.TRAINER_SCRIPT_ENV_KEYS`), which only the running
process's own environment may set. From that environment the child inherits only the
variables a trainer uses (:func:`is_trainer_env`), plus those a CLI user names with
``--pass-env``. Forge's own environment is closed to it as well (:mod:`argus_forge.shield`).
This is defence-in-depth, not a sandbox.

The suite settings file (:mod:`argus_cortex.settings`) is read inside this
process and never copied into ``os.environ`` (forge does not call
``settings.apply()``), so nothing in it, tokens included, reaches the child's
environment; ``tests/test_suite_settings.py`` holds that. Forge's container is
not given the file at all (no compose file mounts it): the trainer could read it
from disk.
"""

from __future__ import annotations

import asyncio
import contextlib
import os
import re
import shlex
import shutil
import signal
import tempfile
import uuid
from collections.abc import AsyncIterator, Callable, Collection
from dataclasses import dataclass
from pathlib import Path

import structlog
from argus_cortex.fs import PathRefused, safe_join
from argus_cortex.gpu import GpuCoordinator
from argus_cortex.hashing import sha256_file, sha256_hex

from argus_forge import gpu, launchers, shield
from argus_forge.emitters import LORA_LOCATORS, TRAINER_INFO
from argus_forge.manifest import FORGE_DIR_NAME, resolve_export_dir
from argus_forge.models import (
    RUN_ENV_KEYS,
    TRAINER_SCRIPT_ENV_KEYS,
    ForgeError,
    RunArtifact,
    RunEvent,
    RunRequest,
    TrainerId,
)

logger = structlog.get_logger()

# Trainers forge can run: those that declare a launcher entrypoint. Derived from
# the machine field TrainerInfo.entrypoint (not the human ``files`` list), so a
# new runnable trainer only needs to set entrypoint and relabelling ``files``
# can't silently break runnability.
RUNNABLE_TRAINERS: tuple[str, ...] = tuple(t for t, info in TRAINER_INFO.items() if info.entrypoint)

# What the trainer inherits from the environment of the process that runs it. A
# trainer script runs third-party code (sd-scripts, pip packages), so it gets the
# variables named here and nothing else: a credential under any other name stays
# with forge. HF_TOKEN (gated models) and WANDB_API_KEY (its own logging) are the
# trainer's, and come in through their prefixes.
_TRAINER_ENV_NAMES: frozenset[str] = (
    frozenset(
        {
            # The process: shell, user, locale, temporary and cache directories.
            *("PATH", "HOME", "USER", "LOGNAME", "SHELL", "TERM", "COLUMNS", "LINES", "TZ", "LANG", "LANGUAGE"),
            *("TMPDIR", "TMP", "TEMP", "XDG_CACHE_HOME"),
            # Loader, compiler and Python set-up, as the owner of the process chose it (a request may set none of it).
            *("LD_LIBRARY_PATH", "LD_PRELOAD", "LIBRARY_PATH", "CPATH", "CC", "CXX", "VIRTUAL_ENV", "PYTHONPATH"),
            *("PYTHONHOME", "PYTHONUNBUFFERED", "PYTHONIOENCODING", "PYTHONUTF8", "PYTHONWARNINGS", "PYTHONHASHSEED"),
            *("PYTHONDONTWRITEBYTECODE", "PYTHONNOUSERSITE", "PYTHONFAULTHANDLER"),
            # Downloads: proxies and CA bundles.
            *("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "NO_PROXY", "http_proxy", "https_proxy", "all_proxy"),
            *("no_proxy", "SSL_CERT_FILE", "SSL_CERT_DIR", "REQUESTS_CA_BUNDLE", "CURL_CA_BUNDLE"),
            # Distributed launch, and libraries with a single knob.
            *("MASTER_ADDR", "MASTER_PORT", "RANK", "LOCAL_RANK", "WORLD_SIZE", "TOKENIZERS_PARALLELISM"),
            "BNB_CUDA_VERSION",
        }
    )
    | RUN_ENV_KEYS
    | TRAINER_SCRIPT_ENV_KEYS
)
_TRAINER_ENV_PREFIXES: tuple[str, ...] = (
    *("LC_", "CONDA_"),
    *("CUDA_", "NVIDIA_", "NCCL_", "HIP_", "HSA_", "ROCR_"),
    *("OMP_", "KMP_", "MKL_", "OPENBLAS_", "NUMEXPR_"),
    *("TORCH_", "PYTORCH_", "HF_", "HUGGINGFACE_", "TRANSFORMERS_", "DIFFUSERS_", "ACCELERATE_", "XFORMERS_"),
    "WANDB_",
)

# The suite's own credentials, which even a CLI user's ``--pass-env`` may not
# hand over. Matched by how the suite names a credential; the audit's work
# tokens (AUDIT_WORK_*), and the store's database URL and mint's RPC URL, which
# can hold a password or a key, carry no such word.
_SUITE_SECRET = re.compile(
    r"(ARGUS|AI_AUDIT|AUDIT|CORTEX)_(\w+_)?(TOKEN|SECRET|KEY|PASSWORD|CREDENTIAL|AUTH|WEBHOOK)S?(_\w+)?"
    r"|AUDIT_WORK_\w+|CORTEX_PG_URL|ARGUS_MINT_RPC_URL"
)


def is_suite_secret(name: str) -> bool:
    """Whether the variable *name* holds one of the suite's own credentials."""
    return _SUITE_SECRET.fullmatch(name) is not None


def is_trainer_env(name: str) -> bool:
    """Whether the trainer inherits the variable *name* without being asked to."""
    return name in _TRAINER_ENV_NAMES or name.startswith(_TRAINER_ENV_PREFIXES)


def child_env(req: RunRequest, pass_env: Collection[str] = ()) -> dict[str, str]:
    """The trainer's environment: what :func:`is_trainer_env` lists from this process's own, plus the request's keys.

    *pass_env* names further variables of this process to pass on: the CLI user's
    ``--pass-env``, which no request can set. A suite credential
    (:func:`is_suite_secret`) is not passed on even then.
    The request's allow-list is enforced here as well as in :func:`prepare_run`, because a
    caller that passes ``resolved=`` to :func:`astream_run` skips that check: a
    request key outside :data:`RUN_ENV_KEYS` never reaches the trainer.
    """
    base = {k: v for k, v in os.environ.items() if is_trainer_env(k) or (k in pass_env and not is_suite_secret(k))}
    dropped = sorted(k for k in req.env if k not in RUN_ENV_KEYS)
    if dropped:
        logger.warning("run_env_keys_dropped", keys=dropped)
    return {**base, **{k: v for k, v in req.env.items() if k in RUN_ENV_KEYS}}


# Bytes read per stdout pull. Reading in chunks (not readline) means no single
# line can exceed a buffer limit, and carriage-return progress bars stream.
_READ_CHUNK = 8192
# A run of output with no newline/carriage-return longer than this is force-cut
# into a log event so a pathological separator-less stream can't grow unbounded.
_MAX_SEGMENT = 1 << 20


def new_run_id() -> str:
    """A fresh training_run_id — the join key for a run's events and eval results."""
    return uuid.uuid4().hex


def _launcher(export_dir: Path, trainer: TrainerId) -> Path:
    """The launcher forged for *trainer* in *export_dir*. :class:`ForgeError` if it has none, or it is a link out."""
    entrypoint = TRAINER_INFO[trainer].entrypoint
    if not entrypoint:
        raise ForgeError(f"trainer {trainer!r} has no launcher to run (runnable: {', '.join(RUNNABLE_TRAINERS)})")
    script = export_dir / FORGE_DIR_NAME / trainer / entrypoint
    # The export's contents are untrusted: a link in it must not choose a script from elsewhere on the host.
    _under(export_dir, f"{FORGE_DIR_NAME}/{trainer}/{entrypoint}")
    if not script.is_file():
        raise ForgeError(
            f"no forged config to run at {script} — run `argus-forge config {export_dir} --trainer {trainer}` first"
        )
    return script


def _require_recorded(export_dir: Path, trainer: TrainerId, launcher: bytes) -> None:
    """Refuse *launcher* unless forge wrote it for this export, or someone approved it (:mod:`argus_forge.launchers`)."""
    if not launchers.is_recorded(export_dir, trainer, launcher):
        raise ForgeError(
            f"refusing to run the {trainer} launcher in {export_dir}: it is not the one forge wrote (forge has no record "
            f"of it in {launchers.records_dir()}, or it changed since). Write a new one with `argus-forge config "
            f"{export_dir} --trainer {trainer}`, or read it and approve it as it is with `argus-forge trust {export_dir} "
            f"--trainer {trainer}`"
        )


def trust_launcher(export_dir: str, trainer: TrainerId) -> tuple[Path, str]:
    """Approve the launcher now in *export_dir* as it is, for this and later runs; its path and sha256.

    For the CLI only: an HTTP caller must not be able to approve a script it planted.
    """
    root = resolve_export_dir(export_dir)
    script = _launcher(root, trainer)
    content = script.read_bytes()
    launchers.record(root, trainer, content)
    return script, sha256_hex(content)


def prepare_run(req: RunRequest) -> tuple[list[str], str]:
    """Validate *req* and return the ``(command, cwd)`` to launch.

    Raises :class:`ForgeError` if the trainer has no launcher, if the caller-
    supplied env contains a blocked key, if the launcher is a link out of the
    export or not one forge wrote, or if the config has not been forged yet — call this *before*
    streaming so a caller can surface the failure up front (a 400, a non-zero
    exit) instead of mid-stream.

    The command runs the launcher bytes that were checked, not the export path.
    Bash must not open that path again: a writer there could swap the script
    after the check and have the run execute unrecorded code.
    """
    if req.trainer not in RUNNABLE_TRAINERS:
        raise ForgeError(f"trainer {req.trainer!r} has no launcher to run (runnable: {', '.join(RUNNABLE_TRAINERS)})")
    refused = sorted(k for k in req.env if k not in RUN_ENV_KEYS)
    if refused:
        message = f"env may not set {', '.join(refused)}: a run's env may set only {', '.join(sorted(RUN_ENV_KEYS))}"
        if own := [k for k in refused if k in TRAINER_SCRIPT_ENV_KEYS]:
            message += f"; set {', '.join(own)} in forge's own environment"
        raise ForgeError(message)
    export_dir = resolve_export_dir(req.export_dir)
    script = _launcher(export_dir, req.trainer)
    content = script.read_bytes()
    _require_recorded(export_dir, req.trainer, content)
    return _command_for_verified_bytes(content), str(script.parent)


def _command_for_verified_bytes(content: bytes) -> list[str]:
    """A bash command that executes *content* and does not name a path to read again.

    The script is an argument of ``bash -c``, so it is the bytes just checked
    against forge's record. Returning the export path would let a later write
    there change what bash executes.
    """
    try:
        text = content.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ForgeError("refusing to run a launcher that is not UTF-8 text") from exc
    if "\0" in text:
        raise ForgeError("refusing to run a launcher that contains a NUL byte")
    return ["bash", "-c", text]


# Config files a runnable trainer reads, by name relative to the export. Hashed
# at launch onto RunState.config_sha256. kohya's trainer reads the two TOML
# files; train.sh is the launcher that points at them. diffusers inlines its
# flags in train.sh and reads metadata.jsonl from the dataset root.
RUN_CONFIG_FILES: dict[str, tuple[str, ...]] = {
    "kohya": (
        "forge/kohya/config.toml",
        "forge/kohya/dataset.toml",
        "forge/kohya/train.sh",
    ),
    "diffusers": ("forge/diffusers/train.sh", "metadata.jsonl"),
}

# Files copied into the run's own directory so a later /config cannot change
# what a live trainer reads. metadata.jsonl stays at the dataset root (the
# imagefolder loader wants it beside the images); a writing /config for that
# export is refused while the run is active instead.
_SNAPSHOT_COPIES: dict[str, tuple[str, ...]] = {
    "kohya": ("config.toml", "dataset.toml", "train.sh"),
    "diffusers": ("train.sh",),
}


@dataclass(frozen=True)
class RunLaunch:
    """The command a run executes, and the hashes of the config it was bound to."""

    command: list[str]
    cwd: str
    config_sha256: dict[str, str]
    config_dir: Path


def _under(root: Path, rel: str) -> Path:
    """*rel* under *root*, refused if it would leave *root*."""
    try:
        return safe_join(root, rel)
    except PathRefused as exc:
        raise ForgeError(f"config path {rel!r} is not under {root}: {exc}") from exc


def _require_config_file(path: Path, export_dir: Path) -> None:
    if not path.is_file():
        raise ForgeError(f"no forged config to run at {path} — run `argus-forge config {export_dir}` first")


_SHELL_IDENT_CHARS = frozenset("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_")


def _ref_at(text: str, ref: str, i: int) -> bool:
    """Whether *ref* stands at *i* in *text*, and not as the start of a longer name ($DATA in $DATA_DIR)."""
    end = i + len(ref)
    return text.startswith(ref, i) and not (
        ref and ref[-1] in _SHELL_IDENT_CHARS and end < len(text) and text[end] in _SHELL_IDENT_CHARS
    )


def _names_ref(text: str, ref: str) -> bool:
    """Whether *text* names *ref* anywhere, by the same boundary rule :func:`_replace_in_shell` rewrites with."""
    return any(_ref_at(text, ref, m.start()) for m in re.finditer(re.escape(ref), text))


def _replace_in_shell(text: str, refs: tuple[str, ...], path: str) -> str:
    """Bash source *text* with each of *refs* replaced by *path*, quoted for where it stands.

    A bare word takes a ``shlex.quote`` token, but inside double quotes that
    token's own quotes would be literal, so there the path is escaped instead.
    Comments are copied as they are, so an apostrophe in one opens no quote.
    """
    quoted = {
        "": shlex.quote(path),
        '"': re.sub(r'([\\"$`])', r"\\\1", path),
        "'": path.replace("'", "'\\''"),
        "$'": path.replace("\\", "\\\\").replace("'", "\\'"),
    }
    out: list[str] = []
    quote = ""  # the quote character we are inside, if any
    # Longest first: a shorter name must not consume a longer one that starts
    # with it ($DATA vs $DATA_DIR), and the result must not depend on tuple order.
    refs = tuple(sorted(refs, key=len, reverse=True))
    i = 0
    while i < len(text):
        ref = next((r for r in refs if _ref_at(text, r, i)), None)
        if ref is not None:
            out.append(quoted[quote])
            i += len(ref)
            continue
        char = text[i]
        step = 1
        if not quote and text.startswith("$'", i):
            quote = "$'"
            step = 2
        elif char == "\\" and quote != "'":
            # ANSI-C $'...' honours backslash escapes, including \'.
            step = 2
        elif (quote == "$'" and char == "'") or char == quote:
            quote = ""
        elif not quote and char in "\"'":
            quote = char
        elif not quote and char == "#" and (i == 0 or text[i - 1] in " \t\n;&|("):
            end = text.find("\n", i)
            step = (end if end >= 0 else len(text)) - i
        out.append(text[i : i + step])
        i += step
    return "".join(out)


def _retarget_kohya_launcher(script: Path, src_out: Path, dest: Path) -> None:
    """Point a copied kohya train.sh at the snapshot's config.toml and dataset.toml."""
    text = script.read_text(encoding="utf-8")
    original = text
    for name in ("config.toml", "dataset.toml"):
        path = str(dest / name)
        refs = (f"$HERE/{name}", f"${{HERE}}/{name}", str(src_out / name))
        replaced = 0
        for whole in (f'"$HERE/{name}"', f"'$HERE/{name}'", f'"${{HERE}}/{name}"'):
            n = text.count(whole)
            if n:
                text = text.replace(whole, shlex.quote(path))
                replaced += n
        rewritten = _replace_in_shell(text, refs, path)
        if rewritten != text:
            replaced += 1
        text = rewritten
        leftover = [ref for ref in refs if _names_ref(text, ref)]
        mentioned = any(_names_ref(original, ref) for ref in refs)
        allowed = {f"$HERE/{name}", f"${{HERE}}/{name}"}
        unknown_var = any(
            match.group(0) not in allowed
            for match in re.finditer(rf"\$\{{?[A-Za-z_][A-Za-z0-9_]*\}}?/{re.escape(name)}", text)
        )
        if leftover or (mentioned and replaced == 0) or unknown_var:
            raise ForgeError(f"could not retarget {name} in {script.name}: the launcher still names the export copy")
    script.write_text(text, encoding="utf-8")


def snapshot_run_config(req: RunRequest, dest: Path) -> RunLaunch:
    """Copy the config *req* would run into *dest*, hash those bytes, and return the launch.

    The trainer is pointed at the copies, so a later ``/config`` that rewrites
    the export cannot change a run already started. Hashes are of the bytes the
    trainer will read (the copies; for diffusers, ``metadata.jsonl`` is hashed
    in place). Raises :class:`ForgeError` when a required file is missing, or the
    launcher is not one forge wrote.
    """
    files = RUN_CONFIG_FILES.get(req.trainer)
    copies = _SNAPSHOT_COPIES.get(req.trainer)
    if files is None or copies is None:
        raise ForgeError(f"trainer {req.trainer!r} has no launcher to run (runnable: {', '.join(RUNNABLE_TRAINERS)})")
    export_dir = resolve_export_dir(req.export_dir)
    src_out = _under(export_dir, f"{FORGE_DIR_NAME}/{req.trainer}")
    dest.mkdir(parents=True, exist_ok=True)
    hashes: dict[str, str] = {}
    for rel in files:
        src = _under(export_dir, rel)
        _require_config_file(src, export_dir)
    for name in copies:
        src = _under(src_out, name)
        target = _under(dest, name)
        shutil.copyfile(src, target)
        if name.endswith(".sh"):
            target.chmod(target.stat().st_mode | 0o111)
    # The copy is what runs, so the copy is what is checked, before forge rewrites it: the export's may change meanwhile.
    _require_recorded(export_dir, req.trainer, (dest / "train.sh").read_bytes())
    if req.trainer == "kohya":
        _retarget_kohya_launcher(dest / "train.sh", src_out, dest)
    for rel in files:
        copied_name = Path(rel).name
        snapshot = dest / copied_name
        # Copied files are hashed from the snapshot the trainer reads; files left
        # in place (diffusers metadata.jsonl) are hashed at the export path.
        hashes[rel] = sha256_file(snapshot if copied_name in copies else _under(export_dir, rel))
    _, cwd = prepare_run(req)
    return RunLaunch(command=["bash", str(dest / "train.sh")], cwd=cwd, config_sha256=hashes, config_dir=dest)


def lora_artifact(req: RunRequest, *, config_dir: Path | None = None, export_root: Path | None = None) -> RunArtifact:
    """The LoRA a finished run of *req* left behind: where, its sha256 and size.

    The location is read from the config forged for ``req.trainer`` (see
    :data:`~argus_forge.emitters.LORA_LOCATORS`), i.e. the same file the trainer
    read. *config_dir* is the run's snapshot of that config when the run bound
    one; otherwise the export's ``forge/<trainer>`` directory. When *export_root*
    is set (every server call), the resolved output path must stay under it so
    a forged config cannot turn ``GET /run/{id}/lora`` into an arbitrary-file
    hash oracle; symlinks pointing outside *export_root* are refused. Blocking
    (it hashes a file of hundreds of MB), so async callers hop to a thread.
    Raises :class:`ForgeError` when the config names no output, the output
    escapes *export_root*, or the file is not there.
    """
    locate = LORA_LOCATORS.get(req.trainer)
    if locate is None:
        raise ForgeError(f"trainer {req.trainer!r} has no known LoRA output")
    export_dir = resolve_export_dir(req.export_dir)
    run_out_dir = export_dir / FORGE_DIR_NAME / req.trainer
    path = locate(config_dir if config_dir is not None else run_out_dir, work_dir=run_out_dir)
    if not path.is_absolute():
        # Relative to the trainer's own cwd (its checkout), which forge doesn't know.
        raise ForgeError(f"the forged config names a relative LoRA output ({path}); forge cannot tell where it is")
    target = path
    if export_root is not None:
        try:
            target = safe_join(export_root, path, allow_absolute=True)
        except PathRefused as exc:
            raise ForgeError(f"the forged config's LoRA output ({path}) escapes the export root") from exc
    try:
        digest = sha256_file(target)
        size = target.stat().st_size
    except FileNotFoundError as exc:
        raise ForgeError(f"no LoRA at {path}, where the forged config says the trainer writes it") from exc
    except OSError as exc:
        raise ForgeError(f"cannot read the LoRA at {path}: {exc}") from exc
    try:
        export_path: str | None = path.relative_to(export_dir).as_posix()
    except ValueError:
        export_path = None
    return RunArtifact(path=str(path), export_path=export_path, sha256=digest, size_bytes=size)


# How long output is still read once the trainer's launcher has exited but something it
# started keeps the pipe open: until it is quiet for the first, and never past the second or the byte cap. Time the
# consumer holds a chunk doesn't count towards either, so a paused reader doesn't lose the end of the output.
_EXIT_QUIET_S = 1.0
_EXIT_DRAIN_S = 10.0
_EXIT_DRAIN_BYTES = 16 << 20
_EXIT_POLL_S = 0.1


async def _iter_chunks(stream: asyncio.StreamReader, exited: Callable[[], bool]) -> AsyncIterator[bytes]:
    """Chunks of *stream* until EOF, or until a while after *exited* turns true.

    A background process that inherited the pipe keeps EOF from ever arriving, so
    the launcher's exit has to end the read, or the run never does.
    """
    loop = asyncio.get_running_loop()
    deadline: float | None = None
    quiet = 0.0
    drained = 0  # bytes read since the exit; bounds a fast writer behind a slow consumer
    while True:
        if deadline is None and exited():
            deadline = loop.time() + _EXIT_DRAIN_S
        if deadline is not None and (loop.time() >= deadline or drained >= _EXIT_DRAIN_BYTES):
            break
        try:
            chunk = await asyncio.wait_for(stream.read(_READ_CHUNK), _EXIT_POLL_S)
        except TimeoutError:
            if deadline is not None:
                quiet += _EXIT_POLL_S
                if quiet >= _EXIT_QUIET_S:
                    break
            continue
        if not chunk:
            return
        quiet = 0.0
        if deadline is not None:
            drained += len(chunk)
        held_from = loop.time()
        yield chunk
        if deadline is not None:
            deadline += loop.time() - held_from
    logger.warning("run_output_left_open")


async def _iter_output_lines(
    stream: asyncio.StreamReader, exited: Callable[[], bool] = lambda: False
) -> AsyncIterator[str]:
    """Yield output split on newline OR carriage return, reading in chunks.

    Chunked (not readline) so no line-length limit applies and ``\\r`` progress
    bars stream incrementally; CR/LF are single ASCII bytes that never appear
    inside a UTF-8 multibyte sequence, so splitting on them at the byte level is
    safe. A forced cut (see ``_MAX_SEGMENT``) is moved back to a character
    boundary so it cannot split a multibyte sequence. Empty segments (a bare ``\\r\\n`` boundary, trailing separators) are
    skipped. The stream is drained to EOF, so the child can't wedge on a full pipe;
    only once *exited* is true may it stop short (see :func:`_iter_chunks`).
    """
    buf = bytearray()
    async for chunk in _iter_chunks(stream, exited):
        buf.extend(chunk)
        while True:
            idx = _first_separator(buf)
            if idx < 0:
                if len(buf) >= _MAX_SEGMENT:  # bound memory on separator-less output
                    cut = _char_boundary(buf, _MAX_SEGMENT)
                    yield bytes(buf[:cut]).decode("utf-8", "replace")
                    del buf[:cut]
                    continue
                break
            if idx > 0:  # skip empties from adjacent separators
                yield bytes(buf[:idx]).decode("utf-8", "replace")
            del buf[: idx + 1]
    if buf:
        yield bytes(buf).decode("utf-8", "replace")


def _char_boundary(buf: bytearray, cut: int) -> int:
    """*cut* moved back (at most 3 bytes) so it doesn't land inside a UTF-8 sequence.

    A byte of the form ``10xxxxxx`` continues the previous character; cutting
    before one would decode both halves as U+FFFD. Invalid UTF-8 (a longer run
    of continuation bytes) is cut at *cut* as before.
    """
    for back in range(4):
        i = cut - back
        if i <= 0:
            break
        if i >= len(buf) or (buf[i] & 0xC0) != 0x80:
            return i
    return cut


def _first_separator(buf: bytearray) -> int:
    """Index of the first CR or LF in *buf*, or -1."""
    cr = buf.find(b"\r")
    lf = buf.find(b"\n")
    if cr < 0:
        return lf
    if lf < 0:
        return cr
    return min(cr, lf)


# How long a run's process group gets after SIGTERM before SIGKILL.
_TERM_GRACE_S = 5.0
_GROUP_POLL_S = 0.05


async def _terminate(proc: asyncio.subprocess.Process) -> None:
    """Stop the child's process group so a cancelled/failed run leaves nothing
    orphaned (``accelerate`` is a grandchild of ``bash``; the child is a group
    leader via ``start_new_session``, so its pgid is its pid — recorded at spawn,
    not looked up from the leader, which may already be reaped).

    Escalation is decided by the *group*, not the leader: bash typically exits on
    SIGTERM at once while its trainer workers linger, and a leader that already
    exited can leave workers behind. SIGTERM is sent synchronously so it fires
    even while the surrounding task is being cancelled; SIGKILL follows in a
    ``finally`` if anything in the group outlives the grace, so a second
    cancellation arriving during the grace cannot skip it."""
    pgid = proc.pid
    if not _signal_group(pgid, signal.SIGTERM):
        return  # nothing left in the group
    try:
        loop = asyncio.get_running_loop()
        deadline = loop.time() + _TERM_GRACE_S
        while _signal_group(pgid, 0) and loop.time() < deadline:
            if proc.returncode is None:
                # Wake on the leader's exit, but keep polling the group after it.
                with contextlib.suppress(TimeoutError):
                    await asyncio.wait_for(asyncio.shield(proc.wait()), timeout=_GROUP_POLL_S)
            else:
                await asyncio.sleep(_GROUP_POLL_S)
    finally:
        _signal_group(pgid, signal.SIGKILL)


def _signal_group(pgid: int, sig: int) -> bool:
    """Send *sig* to process group *pgid*; False if the group no longer exists."""
    try:
        os.killpg(pgid, sig)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


class _RunFailed(Exception):
    """Raised inside the GPU lease so the coordinator records a failed (or OOM) run, then swallowed."""


# Trainer output that means the card ran out of memory; the broker learns from an `oom` release.
_OOM_MARKERS = ("CUDA out of memory", "OutOfMemoryError", "CUBLAS_STATUS_ALLOC_FAILED")


async def astream_run(
    req: RunRequest,
    *,
    run_id: str | None = None,
    resolved: tuple[list[str], str] | None = None,
    coordinator: GpuCoordinator | None = None,
    pass_env: Collection[str] = (),
) -> AsyncIterator[RunEvent]:
    """Launch the forged trainer and yield its lifecycle + log events.

    Emits ``start`` (the resolved command), then one ``log`` per output line,
    then a terminal event: ``error`` if the GPU lease was not granted or the
    process could not be launched, else ``exit`` with the return code.
    ``dry_run`` stops after ``start``. Every path ends in exactly one terminal
    event, and the child's process group is always reaped (finally), even on
    cancellation / consumer disconnect.

    The trainer runs under a GPU lease from *coordinator* (default: the
    environment's, see :mod:`argus_forge.gpu`; ``none`` when unset, which
    grants at once). The lease is released *before* the terminal event is
    yielded, so whoever acts on ``exit`` (an argus-proof eval) finds the GPU free.

    *resolved* is a pre-computed ``(command, cwd)`` (from :func:`prepare_run`,
    or from :func:`snapshot_run_config` on the server) the caller threads in to
    avoid re-validating; the CLI passes None and this function snapshots itself.
    *pass_env* is the CLI user's ``--pass-env`` (see :func:`child_env`).
    """
    run_id = run_id or new_run_id()
    own_snapshot: Path | None = None
    try:
        if resolved is not None:
            command, cwd = resolved
        else:
            prepare_run(req)
            own_snapshot = Path(tempfile.mkdtemp(prefix=f"argus-forge-{run_id}-"))
            launch = snapshot_run_config(req, own_snapshot)
            command, cwd = launch.command, launch.cwd

        yield RunEvent(run_id=run_id, type="start", command=command, cwd=cwd)
        if req.dry_run:
            return

        try:
            coord = coordinator if coordinator is not None else gpu.coordinator()
        except gpu.LeaseNotGranted as exc:
            yield RunEvent(run_id=run_id, type="error", message=f"GPU lease not granted: {exc}")
            return
        gated = coord.name != "none"
        if gated:
            yield RunEvent(run_id=run_id, type="log", message=f"[argus-forge] waiting for a GPU lease ({coord.name})")

        terminal: RunEvent | None = None
        try:
            async with gpu.lease_training(coord, run_id) as lease:
                if gated:
                    where = f" on {lease.node}" if lease.node else ""
                    yield RunEvent(
                        run_id=run_id, type="log", message=f"[argus-forge] GPU lease granted via {lease.via}{where}"
                    )
                oom = False
                async with contextlib.aclosing(_run_process(command, cwd, child_env(req, pass_env), run_id)) as events:
                    async for ev in events:
                        if ev.type == "log":
                            oom = oom or any(m in (ev.message or "") for m in _OOM_MARKERS)
                            yield ev
                        else:
                            terminal = ev
                if terminal is not None and (terminal.type == "error" or terminal.returncode != 0):
                    why = "out of memory" if oom else (terminal.message or f"exit {terminal.returncode}")
                    raise _RunFailed(why)
        except gpu.LeaseNotGranted as exc:
            terminal = RunEvent(run_id=run_id, type="error", message=f"GPU lease not granted: {exc}")
        except _RunFailed:
            pass
        if terminal is not None:
            yield terminal
    finally:
        if own_snapshot is not None:
            shutil.rmtree(own_snapshot, ignore_errors=True)


async def _open_output_pipe() -> tuple[asyncio.StreamReader, asyncio.ReadTransport, int]:
    """A pipe for a child's output: its reader, the transport that closes our end, and the child's write end."""
    read_fd, write_fd = os.pipe()
    read_end = os.fdopen(read_fd, "rb", buffering=0)
    output = asyncio.StreamReader()
    pipe: asyncio.ReadTransport | None = None
    try:
        pipe, _ = await asyncio.get_running_loop().connect_read_pipe(
            lambda: asyncio.StreamReaderProtocol(output), read_end
        )
    except BaseException:
        # Once connect_read_pipe has built the transport it owns read_end and
        # closes it on the next loop tick. Closing the fd here races that and
        # can drop a reused descriptor. The transport sets the pipe non-blocking
        # as soon as it takes the fd, so a still-blocking end was never taken.
        if pipe is not None:
            pipe.close()
        else:
            with contextlib.suppress(OSError, ValueError):
                if not read_end.closed and os.get_blocking(read_end.fileno()):
                    read_end.close()
        with contextlib.suppress(OSError):
            os.close(write_fd)
        raise
    return output, pipe, write_fd


def _shield_secrets(run_id: str) -> None:
    """Close this process's environment to the trainer about to start, and warn of what forge can't close."""
    if not shield.hide_environ():
        logger.warning("run_environ_not_hidden", run_id=run_id)
    for pid, names in shield.exposed_ancestors(is_suite_secret).items():
        logger.warning(
            "run_parent_exposes_secrets",
            run_id=run_id,
            pid=pid,
            names=names,
            hint="the trainer can read them from /proc; in a container, drop docker's --init / `init: true`",
        )


async def _run_process(command: list[str], cwd: str, env: dict[str, str], run_id: str) -> AsyncIterator[RunEvent]:
    """Run *command* and yield one ``log`` per output line, then ``exit`` (or ``error`` if it could not launch)."""
    logger.info("run_start", run_id=run_id, command=command, cwd=cwd)
    _shield_secrets(run_id)
    # Our own pipe rather than stdout=PIPE: a process that left the group (setsid) can hold the write end past the
    # run, and asyncio's Process has no public way to drop the read end.
    try:
        output, pipe, write_fd = await _open_output_pipe()
    except OSError as exc:  # out of file descriptors
        yield RunEvent(run_id=run_id, type="error", message=f"failed to launch {command[0]}: {exc}")
        return
    try:
        try:
            proc = await asyncio.create_subprocess_exec(
                *command,
                cwd=cwd,
                env=env,
                stdout=write_fd,
                stderr=asyncio.subprocess.STDOUT,
                start_new_session=True,  # own process group so we can reap grandchildren
            )
        except (OSError, ValueError) as exc:  # bash off PATH, bad cwd, NUL in an env value
            yield RunEvent(run_id=run_id, type="error", message=f"failed to launch {command[0]}: {exc}")
            return
        finally:
            os.close(write_fd)  # the child has its own copy; ours would keep EOF from ever arriving

        try:
            async for line in _iter_output_lines(output, lambda: proc.returncode is not None):
                yield RunEvent(run_id=run_id, type="log", message=line)
            returncode = await proc.wait()
            logger.info("run_done", run_id=run_id, returncode=returncode)
            yield RunEvent(run_id=run_id, type="exit", returncode=returncode)
        finally:
            await _terminate(proc)
    finally:
        pipe.close()  # even if a second cancellation cut the grace short
