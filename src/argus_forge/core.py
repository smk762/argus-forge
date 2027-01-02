"""Forge orchestration: inspect -> resolve params -> emit -> write.

The one entry point is :func:`forge_config`; the CLI and the HTTP server are
thin shells around it.
"""

from __future__ import annotations

import re
import shutil
from pathlib import Path

import structlog
from argus_cortex.fs import is_within

from argus_forge import launchers
from argus_forge.declared import PATH_MAP
from argus_forge.emitters import EMITTERS, TRAINER_INFO, EmitContext
from argus_forge.emitters.base import map_path_matched
from argus_forge.heuristics import apply_overrides
from argus_forge.manifest import (
    FORGE_DIR_NAME,
    caption_path,
    caption_sidecar_collisions,
    exported_collisions,
    resolve_export_dir,
    resolve_rows,
    scan_export,
)
from argus_forge.models import (
    PATH_MAP_ENV,
    SUPPORTED_EXTS,
    ForgeError,
    ForgeRequest,
    ForgeResult,
    ManifestRow,
)
from argus_forge.pose import pose_dominance_warning

logger = structlog.get_logger()

# Fallback base checkpoints per target_backend when the manifest carries none.
DEFAULT_BASE_MODELS = {
    "sdxl": "stabilityai/stable-diffusion-xl-base-1.0",
}


def slugify(name: str) -> str:
    """Directory name -> a safe trigger/output token (``My Set!`` -> ``my_set``)."""
    slug = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")
    return slug or "dataset"


def normalize_path_pair(src: str, dst: str, source: str = "path_map") -> tuple[str, str]:
    """Validate and normalize one ``container -> host`` prefix mapping.

    Prefixes are compared without trailing slashes so ``/data/out`` and
    ``/data/out/`` are the same key everywhere (merge, override, longest-match).
    """
    src, dst = src.strip(), dst.strip()
    if not src or not dst:
        raise ForgeError(f"{source}: bad entry {src!r} -> {dst!r} — expected 'container/prefix=host/prefix'")
    src = src.rstrip("/")
    if not src:
        raise ForgeError(f"{source}: cannot remap the filesystem root ('/')")
    return src, dst.rstrip("/") or "/"


def path_map_entry(pair: str, source: str = "path_map") -> tuple[str, str]:
    """Parse a single ``container=host`` string (one --path-map flag value).

    Not comma-split, so paths containing a comma work — pass one flag per entry.
    """
    src, sep, dst = pair.partition("=")
    if not sep:
        raise ForgeError(f"{source}: bad entry {pair.strip()!r} — expected 'container/prefix=host/prefix'")
    return normalize_path_pair(src, dst, source)


def parse_path_map(spec: str, source: str = "path_map") -> dict[str, str]:
    """Parse the comma-separated ``container=host[,...]`` env-var form."""
    return dict(path_map_entry(pair, source) for pair in spec.split(",") if pair.strip())


def env_path_map() -> dict[str, str]:
    """The ARGUS_FORGE_PATH_MAP default map; raises ForgeError if it is malformed."""
    return parse_path_map(PATH_MAP.get() or "", source=f"{PATH_MAP_ENV} env var")


def resolve_path_map(req_map: dict[str, str]) -> dict[str, str]:
    """The request's path_map merged over the ARGUS_FORGE_PATH_MAP env default.

    Request entries are validated and normalized like env entries, so a
    trailing-slash spelling can neither dodge validation nor dodge being
    overridden.
    """
    merged = env_path_map()
    merged.update(normalize_path_pair(src, dst) for src, dst in req_map.items())
    return merged


def collect_captions(
    export_dir: Path,
    rows: list[ManifestRow],
    dry_run: bool,
    resolved: list[Path | None] | None = None,
    skip: set[Path] | None = None,
    source_root: Path | None = None,
    pending: dict[Path, Path] | None = None,
) -> tuple[int, int]:
    """Copy ``.txt`` sidecars written next to the *source* images into the export.

    argus-lens captions the manifest's ``abs_path`` entries, so sidecars land
    beside the originals — not beside the exported copies trainers read. This
    closes that gap. Existing sidecars in the export are never overwritten,
    and files in *skip* (basename collisions — see :func:`exported_collisions`
    — and stem collisions that share one ``.txt`` — see
    :func:`caption_sidecar_collisions`) are left uncaptioned rather than
    paired with a caption that may describe different pixels. *resolved* is
    :func:`resolve_rows` output, passable to avoid re-stat()ing every row.

    ``abs_path`` is manifest-supplied, so on a server it is exactly as untrusted
    as the request that named the export dir: *source_root* fences it, and a
    sidecar outside that root is refused rather than copied into the shared
    volume (and, for trainers that inline captions, echoed back to the caller).
    None means unconstrained — the CLI, which is the operator's own shell.

    Returns ``(copied, refused)``.
    """
    if resolved is None:
        resolved = resolve_rows(export_dir, rows)
    root = source_root.resolve() if source_root else None
    copied = 0
    refused = 0
    for row, dest_img in zip(rows, resolved, strict=True):
        if dest_img is None or (skip and dest_img in skip):
            continue
        # abs_path is manifest-supplied and only ``exported_path`` is validated,
        # so it can be empty or "/" — both of which name no file and make
        # with_suffix() raise ValueError. A row with no readable source path
        # simply has no sidecar to collect; it must not become a 500.
        try:
            src_caption = caption_path(Path(row.abs_path))
        except ValueError:
            continue
        # Fence before any probe of the untrusted path: checking existence first
        # would let the refused count reveal whether a file exists outside the root.
        if root is not None and not is_within(root, src_caption):
            refused += 1
            continue
        if not src_caption.is_file():
            continue
        dest_caption = caption_path(dest_img)
        # A dangling link doesn't "exist", but copying onto it would create its target, wherever that is.
        if dest_caption.exists() or dest_caption.is_symlink():
            continue
        if not dry_run:
            shutil.copy2(src_caption, dest_caption)
        elif pending is not None:
            pending[dest_img] = src_caption
        copied += 1
    return copied, refused


def forge_config(req: ForgeRequest, *, export_root: str | None = None) -> ForgeResult:
    """Render (and unless ``dry_run``, write) trainer configs for an export dir.

    *export_root* fences what the export's own contents can point at: the
    manifest itself, its ``abs_path`` caption sources (see :func:`collect_captions`), a
    ``.txt`` sidecar an emitter inlines, and the files written here. A symlink
    out of it is not followed. It is a caller-side argument rather than a request
    field precisely because it is a security boundary: the server passes its
    export root, the CLI passes None (unconstrained — it is the operator's own
    shell), and no HTTP caller can name it and thereby widen its own fence.
    """
    export_dir = resolve_export_dir(req.export_dir)
    if req.trainer not in EMITTERS:
        raise ForgeError(f"unknown trainer: {req.trainer} (expected one of {', '.join(EMITTERS)})")

    path_map = resolve_path_map(req.path_map)
    root = Path(export_root) if export_root else None

    # One scan up front; reuse its resolved list and image list below instead of
    # re-walking the tree and re-stat()ing every row.
    info, rows, resolved, images = scan_export(export_dir, category=req.category, export_root=root)
    if info.image_count == 0:
        raise ForgeError(f"no images found under {export_dir} (supported: {', '.join(sorted(SUPPORTED_EXTS))})")

    warnings: list[str] = []
    if info.missing_from_disk:
        warnings.append(f"{info.missing_from_disk}/{info.manifest_rows} manifest rows have no exported image on disk")
    if info.manifest_present and info.manifest_rows != info.image_count:
        warnings.append(
            f"manifest lists {info.manifest_rows} images but {info.image_count} were found — forging for what's on disk"
        )

    # Curator 2.7+ rows carry puppet's pose cluster: warn when one pose dominates the
    # images actually being trained (rows whose file is on disk). Warning only.
    pose_note = pose_dominance_warning(row for row, dest in zip(rows, resolved, strict=True) if dest is not None)
    if pose_note:
        warnings.append(pose_note)

    collisions = exported_collisions(rows, resolved)
    for dest, rels in sorted(collisions.items()):
        try:
            shown = str(dest.relative_to(export_dir))
        except ValueError:  # a row's rel_path escaped the export dir
            shown = str(dest)
        note = f"basename collision: {', '.join(rels)} all resolve to {shown} — "
        note += "the pixels on disk could belong to any of them, so caption pairing is ambiguous "
        note += "(skipped caption collection for it"
        if caption_path(dest).exists():
            note += f"; the existing {caption_path(dest).name} may be mispaired — verify or delete it"
        note += "); re-export so selections land at distinct paths (argus-curator 2.x de-collides shared basenames; a 1.x export can preserve folder structure)"
        warnings.append(note)

    sidecar_collisions = caption_sidecar_collisions(resolved)
    skip_captions = set(collisions)
    for sidecar, colliding_images in sorted(sidecar_collisions.items()):
        skip_captions.update(colliding_images)
        shown_images = []
        for dest in colliding_images:
            try:
                shown_images.append(str(dest.relative_to(export_dir)))
            except ValueError:
                shown_images.append(str(dest))
        try:
            shown_sidecar = str(sidecar.relative_to(export_dir))
        except ValueError:
            shown_sidecar = str(sidecar)
        note = f"caption sidecar collision: {', '.join(shown_images)} share {shown_sidecar} — "
        note += "one .txt cannot describe every image with that stem, so caption pairing is ambiguous "
        note += "(skipped caption collection for them"
        if sidecar.exists():
            note += f"; the existing {sidecar.name} may be mispaired — verify or delete it"
        note += "); re-export so each image has a distinct stem"
        warnings.append(note)

    captions_collected = 0
    pending_captions: dict[Path, Path] = {}
    if req.collect_captions and rows:
        captions_collected, captions_refused = collect_captions(
            export_dir,
            rows,
            dry_run=req.dry_run,
            resolved=resolved,
            skip=skip_captions,
            source_root=root,
            pending=pending_captions if req.dry_run else None,
        )
        if captions_collected and req.dry_run:
            warnings.append(f"dry run: {captions_collected} caption sidecars would be collected from sources")
        if captions_refused:
            warnings.append(
                f"{captions_refused} caption source(s) skipped: the manifest's abs_path points outside "
                "the export root, and forge will not read files from outside it into the dataset"
            )

    # Collection only adds sidecars next to already-counted images, so refresh
    # the caption count in place rather than re-parsing the manifest and
    # re-walking the whole export dir.
    if captions_collected and not req.dry_run:
        info = info.model_copy(update={"caption_count": info.caption_count + captions_collected})

    # A dry run collects nothing, but the run it previews would: warn on that count.
    if info.caption_count + (captions_collected if req.dry_run else 0) == 0:
        warnings.append("no .txt captions found — images will train on the trigger phrase alone")

    profile = info.target_profile
    backend = (profile.target_backend or "sdxl").lower()
    base_model = req.base_model or profile.checkpoint or DEFAULT_BASE_MODELS.get(backend)
    if base_model is None:
        base_model = DEFAULT_BASE_MODELS["sdxl"]
        warnings.append(
            f"no default base model for backend {backend!r} — wrote the SDXL base; override with base_model"
        )
    if backend != "sdxl":
        warnings.append(f"heuristics are tuned for SDXL; manifest targets {backend!r} — review lr/resolution")

    # A checkpoint from the manifest is a container path like everything else;
    # HF repo ids ("stabilityai/...") are not absolute and are left alone.
    base_model_mapped = False
    if base_model.startswith("/"):
        base_model, base_model_mapped = map_path_matched(base_model, path_map)

    trigger = req.trigger or slugify(export_dir.name)
    output_name = req.output_name or f"{slugify(export_dir.name)}-lora"
    params = apply_overrides(info.suggested, req.overrides)

    ctx = EmitContext(
        export_dir=export_dir,
        out_rel=f"{FORGE_DIR_NAME}/{req.trainer}",
        params=params,
        profile=profile,
        base_model=base_model,
        trigger=trigger,
        output_name=output_name,
        images=images,
        warnings=warnings,
        path_map=path_map,
        read_root=root,
        pending_captions=pending_captions,
    )
    if base_model_mapped:
        ctx.map_hits += 1  # count it so path_note() reports the remap honestly
    files = EMITTERS[req.trainer](ctx)

    if root is not None:
        # Every target before the first write, so a refusal leaves no half-written config.
        outside = [f.name for f in files if not is_within(root, export_dir / f.name)]
        if outside:
            why = f"{', '.join(outside)}: a symlink in the export leads outside the export root"
            if not req.dry_run:
                raise ForgeError(f"refusing to write {why}")
            warnings.append(f"dry run: a real write would be refused for {why}")

    if not req.dry_run:
        for f in files:
            target = export_dir / f.name
            if f.name == "metadata.jsonl" and target.exists():
                warnings.append("overwrote existing metadata.jsonl at the dataset root")
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(f.content, encoding="utf-8")
            if f.name.endswith(".sh"):
                target.chmod(target.stat().st_mode | 0o111)
            f.path = str(target)
            if target.name == TRAINER_INFO[req.trainer].entrypoint:
                try:
                    launchers.record(export_dir, req.trainer, f.content.encode("utf-8"))
                except OSError as exc:
                    warnings.append(
                        f"could not record {f.name} in {launchers.records_dir()} ({type(exc).__name__}): forge will "
                        "refuse to run it. Point ARGUS_FORGE_STATE_DIR at a writable directory and forge the config again"
                    )

    logger.info(
        "forge_done",
        export_dir=str(export_dir),
        trainer=req.trainer,
        files=[f.name for f in files],
        dry_run=req.dry_run,
        captions_collected=captions_collected,
    )

    return ForgeResult(
        trainer=req.trainer,
        export_dir=str(export_dir),
        out_dir=str(export_dir / FORGE_DIR_NAME / req.trainer),
        files=files,
        params=params,
        dataset=info,
        base_model=base_model,
        trigger=trigger,
        output_name=output_name,
        captions_collected=captions_collected,
        warnings=warnings,
    )
