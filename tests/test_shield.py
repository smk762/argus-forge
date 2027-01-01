"""The trainer runs as forge's user, and must not read forge's environment from /proc (#168, ADR-0012).

Each case runs forge in a process of its own: non-dumpable is for life, and would stick to the test run.
"""

from __future__ import annotations

import os
import subprocess
import sys

import pytest
from conftest import ExportFactory, trust_stub

from argus_forge.core import forge_config
from argus_forge.models import ForgeRequest

pytestmark = pytest.mark.skipif(not sys.platform.startswith("linux"), reason="needs Linux /proc")

_RUN = """
import asyncio, sys
from argus_forge.models import RunRequest
from argus_forge.runner import astream_run

async def main():
    async for ev in astream_run(RunRequest(export_dir=sys.argv[1], trainer="kohya")):
        print(ev.type, ev.returncode, ev.message)

asyncio.run(main())
"""


def _env(**extra: str) -> dict[str, str]:
    """The test's environment, less anything that would send the run to a real broker."""
    return {k: v for k, v in os.environ.items() if not k.startswith("ARGUS_GPU_")} | {"ARGUS_ENV_FILE": "off"} | extra


def test_the_trainer_cannot_read_forges_environment(export_factory: ExportFactory) -> None:
    export = export_factory(n=2)
    forge_config(ForgeRequest(export_dir=str(export), trainer="kohya"))
    (export / "forge/kohya/train.sh").write_text(
        'cat "/proc/$$/environ" > /dev/null && echo OWN_READABLE\n'
        'if cat "/proc/$PPID/environ" 2>/dev/null; then echo LEAKED; else echo REFUSED; fi\n',
        encoding="utf-8",
    )
    trust_stub(export, "kohya")
    done = subprocess.run(
        [sys.executable, "-c", _RUN, str(export)],
        env=_env(ARGUS_FORGE_API_TOKEN="s3cret-value"),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert "exit 0" in done.stdout, done.stdout + done.stderr
    assert "OWN_READABLE" in done.stdout  # the trainer's own /proc entry still works
    assert "REFUSED" in done.stdout
    assert "s3cret-value" not in done.stdout


@pytest.mark.parametrize(("value", "reported"), [("s3cret-value", True), ("", False)])
def test_a_parent_holding_a_secret_is_reported_by_name_only(
    export_factory: ExportFactory, value: str, reported: bool
) -> None:
    """Docker's init, or a shell that exported a token: forge can't hide it, so it says so."""
    export = export_factory(n=2)
    forge_config(ForgeRequest(export_dir=str(export), trainer="kohya"))
    (export / "forge/kohya/train.sh").write_text("true\n", encoding="utf-8")
    trust_stub(export, "kohya")
    # `; exit` keeps the shell as a parent: with one command it would exec python in its own place.
    done = subprocess.run(
        ["sh", "-c", '"$@"; exit $?', "sh", sys.executable, "-c", _RUN, str(export)],
        env=_env(ARGUS_FORGE_API_TOKEN=value),
        capture_output=True,
        text=True,
        timeout=60,
    )
    output = done.stdout + done.stderr
    assert "exit 0" in done.stdout, output
    assert ("run_parent_exposes_secrets" in output and "ARGUS_FORGE_API_TOKEN" in output) is reported
    assert "s3cret-value" not in output
