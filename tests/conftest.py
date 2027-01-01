from __future__ import annotations

import base64
import json
import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

import fastapi.testclient as _fastapi_testclient
import pytest
from hypothesis import settings as _hyp

from argus_forge.models import MAJORS_REQUIRING_EXPORTED_PATH, SERVER_ENV_VARS, manifest_major

# A real 1x1 transparent PNG. Forge never decodes images (it only matches
# extensions), but a valid file keeps fixtures honest.
PNG_1PX = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNkYAAAAAYAAjCB0C8AAAAASUVORK5CYII="
)

ExportFactory = Callable[..., Path]

# The server refuses a DNS Host (ADR 0013). Starlette's default Host, "testserver", is one; a test that needs a name
# passes base_url or a Host header itself.
_TestClient = _fastapi_testclient.TestClient


class _LoopbackTestClient(_TestClient):
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        kwargs.setdefault("base_url", "http://127.0.0.1")
        super().__init__(*args, **kwargs)


_fastapi_testclient.TestClient = _LoopbackTestClient  # type: ignore[misc]

# Property tests (hypothesis): CI runs a fixed set of examples, so a red run is the same run on a re-try and a
# green one doesn't hide a flake behind luck; a local run explores new ones. HYPOTHESIS_PROFILE=deep hunts
# (thousands of examples per test) when a path check, an emitter helper or the run lifecycle changes.
_hyp.register_profile("ci", derandomize=True, deadline=None, print_blob=True, database=None)
_hyp.register_profile("dev", deadline=None)
_hyp.register_profile("deep", deadline=None, max_examples=3000)
_hyp.load_profile(os.environ.get("HYPOTHESIS_PROFILE") or ("ci" if os.environ.get("CI") else "dev"))


@pytest.fixture(autouse=True)
def _isolate_server_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Clear every env var forge_config and create_app read.

    A value exported in the developer's shell (as the README suggests for
    ``serve``) must not leak into tests — otherwise the containment and CORS
    tests, which exist to prove the security properties, pass or fail on the
    ambient environment rather than on the code.
    """
    for name in SERVER_ENV_VARS:
        monkeypatch.delenv(name, raising=False)


@pytest.fixture(autouse=True)
def _no_suite_file(monkeypatch: pytest.MonkeyPatch) -> None:
    """Never read a developer's suite settings file (``~/.config/argus/suite.env``): it holds real tokens."""
    monkeypatch.setenv("ARGUS_ENV_FILE", "off")


@pytest.fixture(autouse=True)
def _own_launcher_records(monkeypatch: pytest.MonkeyPatch, tmp_path_factory: pytest.TempPathFactory) -> None:
    """Launcher records (argus_forge.launchers) go to a directory of the test's own, never the developer's."""
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path_factory.mktemp("xdg-state")))


@pytest.fixture(autouse=True)
def _isolate_gpu_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """No GPU coordinator unless a test asks for one: a broker URL in the shell must not gate test runs."""
    from argus_forge import gpu

    for name in list(os.environ):
        if name.startswith("ARGUS_GPU_") or name == gpu.VRAM_ENV:
            monkeypatch.delenv(name, raising=False)
    gpu._cached_coordinator.cache_clear()


@pytest.fixture
def export_factory(tmp_path: Path) -> ExportFactory:
    """Build a curator-shaped export dir: images, optional sidecars, manifest.

    ``captions`` sidecars are written next to the *exported* images;
    ``source_captions`` next to the *source* images only (exercising the
    collect-captions gap that argus-lens leaves).
    """

    def make(
        n: int = 20,
        captions: int = 0,
        source_captions: int = 0,
        manifest: bool = True,
        category: str = "identity",
        checkpoint: str | None = None,
        preserve_structure: bool = False,
        manifest_version: str = "2.0",
        name: str = "myset",
    ) -> Path:
        export = tmp_path / name
        export.mkdir(parents=True, exist_ok=True)
        source = tmp_path / "source"
        source.mkdir(exist_ok=True)

        rows = []
        for i in range(n):
            rel = f"sub/img_{i:03d}.png" if preserve_structure else f"img_{i:03d}.png"
            src = source / f"img_{i:03d}.png"
            src.write_bytes(PNG_1PX)
            if i < source_captions:
                src.with_suffix(".txt").write_text(f"source caption {i}", encoding="utf-8")

            dest = export / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(PNG_1PX)
            if i < captions:
                dest.with_suffix(".txt").write_text(f"caption {i}", encoding="utf-8")

            row = {
                "manifest_version": manifest_version,
                "rel_path": rel,
                "abs_path": str(src),
                "target_profile": {
                    "target_style": "photo",
                    "target_backend": "sdxl",
                    "checkpoint": checkpoint,
                    "target_category": category,
                },
                "primary_face_cluster": None,
                "primary_face_pose": None,
                "score": 0.9,
                "similar_group": i,
            }
            # Majors that require it carry the real destination; 1.x predates it.
            # Uses the same rule as production so the fixture can't drift from it.
            if manifest_major(manifest_version) in MAJORS_REQUIRING_EXPORTED_PATH:
                row["exported_path"] = rel
            rows.append(row)

        if manifest:
            lines = "\n".join(json.dumps(r) for r in rows)
            (export / "manifest.jsonl").write_text(lines + "\n", encoding="utf-8")
        return export

    return make


def decollided_export(tmp_path: Path, with_source_captions: bool = False) -> Path:
    """A manifest-2.x flattened export the curator had to de-collide.

    Two selections shared a basename, so rel_paths ``a/IMG_0001.png`` and
    ``b/IMG_0001.png`` land at *distinct* ``exported_path`` destinations
    ``IMG_0001.png`` and ``IMG_0001-9fc3d2.png``. This is the shape where
    exported_path resolution diverges from the rel_path probe (the whole point
    of manifest 2.x), which ``export_factory`` — writing exported_path == rel_path
    — cannot express, so the resolver and emitter tests both build it here.
    """
    export = tmp_path / "flat2"
    export.mkdir()
    rows = []
    for sub, exported, caption in (
        ("a", "IMG_0001.png", "caption a"),
        ("b", "IMG_0001-9fc3d2.png", "caption b"),
    ):
        (export / exported).write_bytes(PNG_1PX)
        src = tmp_path / "sources" / sub / "IMG_0001.png"
        if with_source_captions:
            src.parent.mkdir(parents=True, exist_ok=True)
            src.write_bytes(PNG_1PX)
            src.with_suffix(".txt").write_text(caption, encoding="utf-8")
        rows.append(
            {
                "manifest_version": "2.0",
                "rel_path": f"{sub}/IMG_0001.png",
                "abs_path": str(src),
                "exported_path": exported,
            }
        )
    (export / "manifest.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return export


def forge_stub(tmp_path: Path, trainer: str, body: str) -> Path:
    """A minimal forged export for the runner tests: ``forge/<trainer>/train.sh``
    containing *body* (a trivial runnable bash stub, not a real accelerate line).
    Returns the export dir. Shared so the runner/CLI/server tests can't drift on
    the ``forge/<trainer>/train.sh`` layout convention."""
    out = tmp_path / "exp" / "forge" / trainer
    out.mkdir(parents=True)
    (out / "train.sh").write_text("#!/usr/bin/env bash\n" + body, encoding="utf-8")
    if trainer == "kohya":
        # snapshot_run_config binds a kohya run to these two files as well as train.sh.
        (out / "config.toml").write_text('output_dir = "output"\noutput_name = "stub"\n', encoding="utf-8")
        (out / "dataset.toml").write_text("# stub dataset\n", encoding="utf-8")
    elif trainer == "diffusers":
        (tmp_path / "exp" / "metadata.jsonl").write_text("{}\n", encoding="utf-8")
    trust_stub(tmp_path / "exp", trainer)
    return tmp_path / "exp"


def trust_stub(export: Path, trainer: str) -> None:
    """Record *export*'s launcher as forge's own, as ``config`` would: a test that writes one by hand calls this."""
    from argus_forge import launchers

    launchers.record(export, trainer, (export / "forge" / trainer / "train.sh").read_bytes())
