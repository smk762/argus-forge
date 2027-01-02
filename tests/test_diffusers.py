"""diffusers.lora_file: where a forged (or hand-edited) train.sh writes its LoRA."""

from __future__ import annotations

import json
from pathlib import Path

from conftest import ExportFactory

from argus_forge.core import forge_config
from argus_forge.emitters import diffusers
from argus_forge.models import ForgeRequest


def _script(tmp_path: Path, body: str) -> Path:
    (tmp_path / "train.sh").write_text(body, encoding="utf-8")
    return tmp_path


def test_output_dir_on_a_continued_line_is_found(tmp_path: Path) -> None:
    """A hand-edited script that adds a flag after --output_dir leaves that flag on a ` \\` line."""
    out = _script(
        tmp_path,
        'accelerate launch "$SCRIPT" \\\n  --output_dir=/runs/new \\\n  --seed=7\n',
    )
    assert diffusers.lora_file(out) == Path("/runs/new") / diffusers.LORA_FILENAME


def test_last_output_dir_wins_across_continued_lines(tmp_path: Path) -> None:
    out = _script(
        tmp_path,
        "accelerate launch train.py \\\n  --output_dir=/runs/old \\\n  --output_dir=/runs/new \\\n  --seed=7\n",
    )
    assert diffusers.lora_file(out) == Path("/runs/new") / diffusers.LORA_FILENAME


def test_an_absolute_output_dir_has_its_dotdots_collapsed(tmp_path: Path) -> None:
    """A path that leaves the export must not start lexically with it (callers check containment by prefix)."""
    export = tmp_path / "export"
    out = _script(tmp_path, f"accelerate launch train.py --output_dir={export}/run1/../../../home/u/.ssh\n")
    found = diffusers.lora_file(out)
    assert found == tmp_path.parent / "home" / "u" / ".ssh" / diffusers.LORA_FILENAME
    assert ".." not in found.parts
    assert not found.is_relative_to(export)


def test_an_absolute_output_dir_needing_the_shell_is_returned_relative(tmp_path: Path) -> None:
    """``/data/runs/$RUN_ID`` is not a path forge can find: it comes back relative, for the caller to refuse."""
    out = _script(tmp_path, 'accelerate launch train.py --output_dir="/data/runs/$RUN_ID"\n')
    found = diffusers.lora_file(out)
    assert not found.is_absolute()
    assert found == Path("data/runs/$RUN_ID") / diffusers.LORA_FILENAME


def test_a_cd_leaves_an_absolute_output_dir_where_it_is_but_refuses_a_relative_one(tmp_path: Path) -> None:
    out = _script(tmp_path, "cd /elsewhere\naccelerate launch train.py --output_dir=/runs/new\n")
    assert diffusers.lora_file(out) == Path("/runs/new") / diffusers.LORA_FILENAME
    out = _script(tmp_path, "cd /elsewhere\naccelerate launch train.py --output_dir=runs/new\n")
    assert not diffusers.lora_file(out).is_absolute()


def test_dry_run_previews_source_captions_that_a_real_run_would_collect(export_factory: ExportFactory) -> None:
    export = export_factory(n=3, captions=1, source_captions=2)
    result = forge_config(ForgeRequest(export_dir=str(export), trainer="diffusers", dry_run=True))
    meta = next(f for f in result.files if f.name == "metadata.jsonl")
    rows = {r["file_name"]: r["text"] for r in map(json.loads, meta.content.splitlines())}
    assert rows["img_000.png"] == "caption 0"
    assert rows["img_001.png"] == "source caption 1"
    assert rows["img_002.png"] == "a photo of myset"
    assert not (export / "img_001.txt").exists()


def test_non_utf8_sidecar_warns_and_falls_back_instead_of_aborting(export_factory: ExportFactory) -> None:
    export = export_factory(n=2, captions=2)
    (export / "img_001.txt").write_bytes(b"\xff\xfe invalid utf-8")
    result = forge_config(ForgeRequest(export_dir=str(export), trainer="diffusers"))
    meta = next(f for f in result.files if f.name == "metadata.jsonl")
    rows = {r["file_name"]: r["text"] for r in map(json.loads, meta.content.splitlines())}
    assert rows["img_000.png"] == "caption 0"
    assert rows["img_001.png"] == "a photo of myset"
    assert any("img_001.txt" in w and "UTF-8" in w for w in result.warnings)
