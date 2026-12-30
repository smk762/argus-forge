"""Keep the trainer from reading forge's environment out of ``/proc``.

The trainer runs as forge's own user, so filtering what it inherits
(:func:`argus_forge.runner.child_env`) is not enough: Linux lets a process read
``/proc/<pid>/environ`` of any other process of its user, unless that process is
non-dumpable. :func:`hide_environ` makes this one so, which also refuses reads of
its memory and a debugger. ``execve`` resets the flag, so the trainer is unaffected.

It covers this process only. Whatever started forge can hold the same secrets (a
container's init, a shell that exported them); :func:`exposed_ancestors` finds
those. The image starts its own init so that it can't be read either (ADR-0012).
"""

from __future__ import annotations

import ctypes
import os
import re
import sys
from collections.abc import Callable
from pathlib import Path

_PR_SET_DUMPABLE = 4  # linux/prctl.h


def hide_environ() -> bool:
    """Make this process non-dumpable, for the rest of its life. False where that isn't possible (not Linux)."""
    if not sys.platform.startswith("linux"):
        return False
    try:
        # Variadic, and each argument is an unsigned long: a bare int would leave the upper half undefined.
        zero = ctypes.c_ulong(0)
        return ctypes.CDLL(None).prctl(_PR_SET_DUMPABLE, zero, zero, zero, zero) == 0
    except (OSError, AttributeError):
        return False


def exposed_ancestors(is_secret: Callable[[str], bool]) -> dict[int, list[str]]:
    """The processes above this one whose environment the trainer could read a secret from: pid to variable names.

    An empty value is no secret. Only names are returned, never a value.
    """
    found: dict[int, list[str]] = {}
    pid = os.getppid()
    while pid > 0:
        proc = Path("/proc") / str(pid)
        try:
            environ = (proc / "environ").read_bytes()
        except OSError:  # unreadable to us, so to the trainer too; or gone; or no /proc
            environ = b""
        pairs = (os.fsdecode(entry).partition("=") for entry in environ.split(b"\0"))
        names = sorted({name for name, _, value in pairs if value and is_secret(name)})
        if names:
            found[pid] = names
        try:
            parent = re.search(r"^PPid:\s*(\d+)", (proc / "status").read_text(errors="replace"), re.MULTILINE)
        except OSError:
            break
        pid = int(parent[1]) if parent else 0
    return found
