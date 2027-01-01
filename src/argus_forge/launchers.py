"""Which launcher forge may run: the bytes it wrote, or the bytes a person approved.

An export's contents are untrusted, and a run executes ``forge/<trainer>/train.sh`` from it. So ``argus-forge config``
and ``POST /config`` record the sha256 of the launcher they write, and :mod:`argus_forge.runner` refuses any other.
Someone who edited theirs approves the edit with ``argus-forge trust``, which records the edited file's sha256: a later
change is refused again. No HTTP route approves one (ADR-0014).

One JSON file per export and trainer, never inside the export: an export that brings its own record proves nothing.
The CLI and the server must look in one place, so it comes from the environment alone (:func:`records_dir`), not from
``serve --state-dir``.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import structlog
from argus_cortex.fs import write_atomic
from argus_cortex.hashing import sha256_hex

from argus_forge.declared import STATE_DIR

logger = structlog.get_logger()


def records_dir() -> Path:
    """``$ARGUS_FORGE_STATE_DIR/launchers``, else ``argus-forge/launchers`` in the user's XDG state directory."""
    if state := STATE_DIR.get():
        return Path(state).expanduser() / "launchers"
    xdg = Path(os.environ.get("XDG_STATE_HOME", ""))
    base = xdg if xdg.is_absolute() else Path.home() / ".local" / "state"  # the XDG spec ignores a relative one
    return base / "argus-forge" / "launchers"


def _record_path(export_dir: Path, trainer: str) -> Path:
    # Links resolved: an export reached by another spelling is the same export.
    key = os.fsencode(os.path.realpath(export_dir)) + b"\n" + trainer.encode()
    return records_dir() / f"{sha256_hex(key)}.json"


def record(export_dir: Path, trainer: str, launcher: bytes) -> None:
    """Let the runner run exactly *launcher* for *export_dir* and *trainer*. Raises :class:`OSError` if it can't."""
    path = _record_path(export_dir, trainer)
    path.parent.mkdir(parents=True, exist_ok=True)
    body = {"export_dir": os.path.realpath(export_dir), "trainer": trainer, "sha256": sha256_hex(launcher)}
    write_atomic(path, json.dumps(body))


def is_recorded(export_dir: Path, trainer: str, launcher: bytes) -> bool:
    """Whether *launcher* is what was last recorded for *export_dir* and *trainer*. An unreadable record is none."""
    path = _record_path(export_dir, trainer)
    try:
        known = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return False
    except (OSError, ValueError) as exc:
        logger.warning("launcher_record_unreadable", path=str(path), error=type(exc).__name__)
        return False
    return isinstance(known, dict) and known.get("sha256") == sha256_hex(launcher)
