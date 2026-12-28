"""Property tests for code with a wide input space: manifest paths, TOML output, path maps, the server's
export-dir check, the training heuristics and the log splitter. Example tests pin the cases someone thought of;
these generate the rest.

Where there is a second implementation to compare against (``posixpath`` / ``ntpath``, ``tomllib``, a walk of the
tree one component at a time, integer arithmetic), the property is agreement with it. Elsewhere it is what must
hold for any input: only the documented exception is raised, a second application changes nothing.

``HYPOTHESIS_PROFILE=deep`` runs thousands of examples per test (see ``conftest.py``).
"""

from __future__ import annotations

import math
import ntpath
import os
import posixpath
import tomllib
from pathlib import Path

import pytest
from fastapi import HTTPException
from hypothesis import HealthCheck, assume, example, given, settings
from hypothesis import strategies as st
from pydantic import ValidationError

from argus_forge.core import normalize_path_pair, parse_path_map
from argus_forge.emitters.base import map_path_matched, toml_lines, toml_value
from argus_forge.heuristics import (
    DATASET_SIZE_GUIDE,
    TRAINING_BIAS,
    apply_overrides,
    dataset_size_status,
    suggest_training_params,
)
from argus_forge.models import ForgeError, ManifestRow, ParamOverrides, check_inside_export_root
from argus_forge.runner import _char_boundary
from argus_forge.server.app import _resolve_within

tmp_ok = settings(suppress_health_check=[HealthCheck.function_scoped_fixture], deadline=None)
utf8_text = st.text(st.characters(codec="utf-8"), max_size=60)


# ── manifest paths ──────────────────────────────────────────────────────────

PATH_SEGMENTS = st.sampled_from(
    ["a", "b.png", "sub", ".", "..", "", " ", "...", ".hidden", "C:", "c:x", "\\", "..\\x", "\\\\host\\share", "~"]
)
manifest_paths = st.one_of(
    st.lists(PATH_SEGMENTS, max_size=6).map("/".join),
    st.lists(PATH_SEGMENTS, max_size=6).map(lambda segs: "/" + "/".join(segs)),
    st.text(max_size=20),
)
SAFE_SEGMENTS = st.sampled_from(["a", "b.png", "sub", "IMG_0001-9fc3d2.png", "...", ".hidden", "x y"])
POSIX_ROOT, WINDOWS_ROOT = "/export/root", "C:\\export\\root"


def _refused(value: str) -> bool:
    try:
        check_inside_export_root("exported_path", value)
    except ValueError:  # anything else fails the test: a refusal is a ValueError and nothing but
        return True
    return False


@given(manifest_paths)
@example("C:x.png")
@example("a/../../b")
@example("./")
@example("\\\\host\\share\\x")
def test_an_accepted_manifest_path_lands_strictly_under_the_export_root(value: str) -> None:
    if _refused(value):
        return
    # posixpath: the server joins it onto the export dir.
    joined = posixpath.normpath(posixpath.join(POSIX_ROOT, value))
    assert joined.startswith(POSIX_ROOT + "/"), joined
    assert ".." not in value.split("/")
    # ntpath: the same text on a Windows host names no drive or root and stays under the root there too.
    assert ntpath.splitdrive(value)[0] == "" and not ntpath.isabs(value) and "\\" not in value
    assert ntpath.normpath(ntpath.join(WINDOWS_ROOT, value)).startswith(WINDOWS_ROOT + "\\")


@given(st.lists(SAFE_SEGMENTS, min_size=1, max_size=5).map("/".join))
def test_a_plain_relative_manifest_path_is_accepted(value: str) -> None:
    # The other half of the check: it must not get its safety by refusing everything.
    assert not _refused(value)
    assert not _refused("./" + value) and not _refused(value + "/")


@given(manifest_paths, st.sampled_from(["1.0", "2.0", "2.7"]))
def test_a_manifest_row_applies_the_same_path_check(value: str, version: str) -> None:
    row = {"manifest_version": version, "rel_path": "a.png", "abs_path": "/src/a.png"}
    try:
        ManifestRow(**row, exported_path=value)
    except ValidationError:
        assert _refused(value)
    else:
        assert not _refused(value)
    # No exported_path at all: fine on 1.x, which predates it, and refused on 2.x.
    if version.startswith("2"):
        with pytest.raises(ValidationError):
            ManifestRow(**row)
    else:
        assert ManifestRow(**row).exported_path is None


# ── TOML values ─────────────────────────────────────────────────────────────

toml_scalars = st.one_of(
    st.booleans(),
    st.integers(min_value=-(2**63), max_value=2**63 - 1),
    st.floats(),
    utf8_text,
)
toml_values = st.one_of(toml_scalars, st.lists(toml_scalars, max_size=6), st.lists(toml_scalars, max_size=6).map(tuple))
not_toml = st.one_of(
    st.none(),
    st.binary(max_size=8),
    st.dictionaries(st.text(max_size=3), st.integers(), max_size=2),
    st.frozensets(st.integers(), max_size=2),
    st.complex_numbers(),
    st.integers(min_value=2**63),
    st.integers(max_value=-(2**63) - 1),
    st.text(st.characters(categories=["Cs"]), min_size=1, max_size=4),
)


def _same(got: object, want: object) -> bool:
    """Equal in type and value: ``True`` is not ``1``, ``-0.0`` is not ``0.0``, a NaN matches a NaN."""
    if isinstance(want, list | tuple):
        return type(got) is type(want) and len(got) == len(want) and all(map(_same, got, want))
    if type(got) is not type(want):
        return False
    if isinstance(want, float):
        if math.isnan(want):
            return math.isnan(got)
        return got == want and math.copysign(1.0, got) == math.copysign(1.0, want)
    return got == want


def test_same_requires_matching_sequence_types() -> None:
    assert _same((1, 2), (1, 2))
    assert _same([1, 2], [1, 2])
    assert not _same([1, 2], (1, 2))
    assert not _same((1, 2), [1, 2])


@given(toml_values)
@example("\x7f")
@example("\U0001f4c1 /mnt/host")
@example(-0.0)
@example(1e22)
@example(float("-inf"))
@example([True, 1, 1.0, "1"])
def test_a_toml_value_reads_back_as_what_was_written(value: object) -> None:
    # TOML has arrays, not tuples: a tuple is written as an array and read back as a list.
    want = list(value) if isinstance(value, tuple) else value
    assert _same(tomllib.loads(f"k = {toml_value(value)}")["k"], want)


@given(st.text(st.characters(), max_size=60))
def test_no_string_renders_as_toml_that_cannot_be_parsed(value: str) -> None:
    try:
        rendered = toml_value(value)
    except ValueError:
        # Refused only for a character no TOML string can hold.
        assert any(0xD800 <= ord(ch) <= 0xDFFF for ch in value)
        return
    assert tomllib.loads(f"k = {rendered}")["k"] == value
    assert "\n" not in rendered


@given(st.one_of(not_toml, st.lists(not_toml, min_size=1, max_size=3)))
def test_an_unsupported_toml_value_raises_only_value_or_type_error(value: object) -> None:
    with pytest.raises((ValueError, TypeError)):
        toml_value(value)


BARE_KEYS = st.text("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-", min_size=1, max_size=8)


@given(st.dictionaries(BARE_KEYS, toml_values, max_size=6), st.booleans())
def test_toml_lines_read_back_as_the_pairs_written(pairs: dict[str, object], in_table: bool) -> None:
    items: list[tuple[str, object] | str] = ["# a comment passes through", *pairs.items()]
    if in_table:
        items.insert(1, "[section]")
    text = toml_lines(items)
    assert text.endswith("\n") and text.count("\n") == len(items)
    parsed = tomllib.loads(text)
    got = parsed.get("section", {}) if in_table else parsed
    assert got.keys() == pairs.keys()
    assert all(_same(got[key], list(value) if isinstance(value, tuple) else value) for key, value in pairs.items())


# ── path maps ───────────────────────────────────────────────────────────────

MAP_SEGMENTS = st.sampled_from(["data", "out", "output", "o", "mnt", "x y", "a.b", "é"])
clean_paths = st.lists(MAP_SEGMENTS, min_size=1, max_size=5).map(lambda segs: "/" + "/".join(segs))
map_targets = st.one_of(clean_paths, st.just("/"), st.lists(MAP_SEGMENTS, min_size=1, max_size=3).map("/".join))


@st.composite
def path_and_map(draw: st.DrawFn) -> tuple[str, dict[str, str]]:
    """A path with a map whose keys are mostly its own prefixes, exact or one component off."""
    path = draw(clean_paths)
    if draw(st.booleans()):
        path += "/"
    parts = path.rstrip("/").split("/")
    prefixes = st.integers(min_value=2, max_value=len(parts)).map(lambda n: "/".join(parts[:n]))
    # Keys as the callers pass them (normalised): never blank, never with a trailing slash.
    near_misses = prefixes.flatmap(lambda p: st.sampled_from([p + "put", p[:-1], p + "/x"])).filter(
        lambda p: p.strip("/") != "" and not p.endswith("/")
    )
    keys = st.lists(st.one_of(prefixes, near_misses, clean_paths), max_size=5, unique=True)
    return path, {key: draw(map_targets) for key in draw(keys)}


def _mapped_by_components(path: str, path_map: dict[str, str]) -> tuple[str, bool]:
    """The rule restated on whole components: the key that covers the most leading components wins."""
    parts = path.split("/")
    best: list[str] | None = None
    for src in path_map:
        key = src.split("/")
        if parts[: len(key)] == key and (best is None or len(key) > len(best)):
            best = key
    if best is None:
        return path, False
    target, rest = path_map["/".join(best)], parts[len(best) :]
    return ("/".join([target.rstrip("/"), *rest]) if rest else target), True


@given(path_and_map())
@example(("/data/output/x", {"/data/out": "/mnt"}))
@example(("/data/out/x", {"/data": "/a", "/data/out": "/b"}))
@example(("/data/out/x", {"/data/out": "/"}))
@example(("/data/out/", {"/data/out": "/mnt/host"}))
def test_a_path_map_rewrites_whole_components_and_the_longest_key_wins(case: tuple[str, dict[str, str]]) -> None:
    path, path_map = case
    got, matched = map_path_matched(path, path_map)
    assert (got, matched) == _mapped_by_components(path, path_map)
    # A rewrite happens only at a component boundary: /data/out never matches /data/output.
    assert matched == any(path == key or path.startswith(key + "/") for key in path_map)
    if not matched:
        assert got == path
    assert map_path_matched(Path(path), path_map) == map_path_matched(str(Path(path)), path_map)


@given(path_and_map())
def test_an_identity_path_map_changes_nothing_and_still_reports_the_match(case: tuple[str, dict[str, str]]) -> None:
    path, path_map = case
    identity = {key: key for key in path_map}
    covered = any(path == key or path.startswith(key + "/") for key in identity)
    assert map_path_matched(path, identity) == (path, covered)


@given(path_and_map(), st.booleans(), st.booleans())
@example(("/data/out/a", {"/data/out": "/mnt/x"}), True, True)
@example(("/a", {"/": "/mnt/x"}), False, True)
def test_a_path_map_never_adds_a_doubled_slash(
    case: tuple[str, dict[str, str]], key_slash: bool, to_slash: bool
) -> None:
    # Keys and targets a caller did not normalise (a trailing slash on either) are tolerated. The path and the
    # targets here hold no `//` of their own, so any in the output would come from the join.
    path, path_map = case
    raw = {key + ("/" if key_slash else ""): to.rstrip("/") + ("/" if to_slash else "") for key, to in path_map.items()}
    assume(all(to for to in raw.values()))
    got, matched = map_path_matched(path, raw)
    assert "//" not in got
    if "/" not in raw:  # the root as a key covers every absolute path; the component rule above has no such key
        assert matched == _mapped_by_components(path, path_map)[1]


pair_text = st.text(st.sampled_from(list("/ ab=,.:é\t")), max_size=10)


@given(pair_text, pair_text)
def test_a_normalised_path_pair_has_no_trailing_slash_and_only_forge_error_is_raised(src: str, dst: str) -> None:
    try:
        key, target = normalize_path_pair(src, dst)
    except ForgeError:
        # Refused only when a side is blank or the key is the filesystem root.
        assert not src.strip().rstrip("/") or not dst.strip()
        return
    assert key and not key.endswith("/")
    assert target == "/" or (target and not target.endswith("/"))
    assert key == src.strip().rstrip("/") and target.rstrip("/") == dst.strip().rstrip("/")
    # A trailing-slash spelling of the same pair is the same pair.
    assert normalize_path_pair(key + "/", target + "/") == (key, target)


@given(st.dictionaries(pair_text, pair_text, max_size=4), st.sampled_from(["", " ", "\t"]), st.booleans())
@example({"/data/out": "/home/you/out"}, " ", True)
@example({"/data": "/"}, "", False)
@example({"/a": "/b=c"}, "", False)
@example({"/ /": ":"}, "", False)
def test_parse_path_map_round_trips_normalised_pairs(raw: dict[str, str], pad: str, trailing_comma: bool) -> None:
    pairs: dict[str, str] = {}
    for src, dst in raw.items():
        try:
            key, target = normalize_path_pair(src, dst)
            # A pair that normalising changes again, or then refuses (whitespace left at an end once a slash is
            # stripped), is not a normalised pair.
            settled = normalize_path_pair(key, target) == (key, target)
        except ForgeError:
            continue
        # The comma-separated form cannot carry a comma, or a `=` in a key.
        if not settled or "," in key + target or "=" in key:
            continue
        pairs[key] = target
    spec = ",".join(f"{pad}{key}{pad}={pad}{target}{pad}" for key, target in pairs.items())
    if trailing_comma:
        spec += ", ,"
    assert parse_path_map(spec) == pairs


@given(st.text(st.sampled_from(list("/ ab=,.:é\t\n")), max_size=30))
def test_parse_path_map_gives_normalised_pairs_or_a_forge_error(spec: str) -> None:
    try:
        parsed = parse_path_map(spec)
    except ForgeError:
        return
    for key, target in parsed.items():
        assert key and not key.endswith("/") and target
        assert target == "/" or not target.endswith("/")


# ── export directory ────────────────────────────────────────────────────────

LONG_NAME = "n" * 300
# A step through a link and back out of it is the interesting kind of path, so those come ready-made.
DIR_SEGMENTS = st.sampled_from(
    ["a", "b", "new", "f", "in", "back", "up", "loop", "out", "..", ".", "", "\\", "x\x00y", LONG_NAME]
    + ["in/..", "out/..", "loop/..", "back/..", "up/..", "in/../..", "a/back", "a/b/up"]
)
export_requests = st.builds(
    lambda prefix, segs: prefix + "/".join(segs),
    st.sampled_from(["", "", "/", "{root}/", "{rootlink}/", "{outside}/", "{root}/../"]),
    st.lists(DIR_SEGMENTS, max_size=6),
)


def _export_tree(tmp_path: Path) -> Path:
    """An export root with directories, links that stay inside it, a link to itself and links that leave it."""
    root = tmp_path / "root"
    if not root.is_dir():
        (root / "a" / "b").mkdir(parents=True)
        (tmp_path / "outside" / "f").mkdir(parents=True)
        (tmp_path / "rootlink").symlink_to(root)
        (root / "in").symlink_to("a/b")
        (root / "a" / "back").symlink_to("..")
        (root / "a" / "b" / "up").symlink_to("../../..")
        (root / "loop").symlink_to("loop")
        (root / "out").symlink_to("../outside")
    return root


def _follow(path: str) -> str | None:
    """Where an absolute *path* leads, following one link at a time; None when the links never end.

    Its own walk on purpose (``islink`` / ``readlink`` per component), so the check is not compared with the
    library call it is built on.
    """
    todo = [seg for seg in path.split("/") if seg]
    done: list[str] = []
    hops = 0
    while todo:
        seg = todo.pop(0)
        if seg == ".":
            continue
        if seg == "..":
            del done[-1:]
            continue
        here = "/" + "/".join([*done, seg])
        if os.path.islink(here):
            hops += 1
            if hops > 40:
                return None
            target = os.readlink(here)
            if target.startswith("/"):
                done = []
            todo = [part for part in target.split("/") if part] + todo
            continue
        done.append(seg)
    return "/" + "/".join(done)


@tmp_ok
@given(requested=export_requests, root_is_a_link=st.booleans())
@example(requested="loop/../out", root_is_a_link=False)
@example(requested="loop/../out/f", root_is_a_link=False)
@example(requested="loop/../out", root_is_a_link=True)
@example(requested="out/f", root_is_a_link=False)
@example(requested="out/../a", root_is_a_link=False)
@example(requested="in/../../outside", root_is_a_link=False)
@example(requested="a/b/up/outside", root_is_a_link=False)
@example(requested="a/back", root_is_a_link=False)
@example(requested="a/back/a", root_is_a_link=False)
@example(requested="a/\\/..", root_is_a_link=False)
@example(requested="a/\\", root_is_a_link=False)
@example(requested="", root_is_a_link=False)
@example(requested=".", root_is_a_link=False)
@example(requested="{root}/in/new", root_is_a_link=False)
@example(requested="{rootlink}/a", root_is_a_link=False)
def test_an_export_dir_is_refused_or_resolves_strictly_inside_the_root(
    tmp_path: Path, requested: str, root_is_a_link: bool
) -> None:
    real_root = _export_tree(tmp_path)
    root = tmp_path / "rootlink" if root_is_a_link else real_root
    resolved_root = root.resolve()
    assert resolved_root == real_root.resolve()
    for name in ("root", "rootlink", "outside"):
        requested = requested.replace("{" + name + "}", str(tmp_path / name))

    absolute = os.path.abspath(requested if os.path.isabs(requested) else os.path.join(root, requested))
    leads_to = _follow(absolute)
    inside = leads_to is not None and leads_to.startswith(str(resolved_root) + "/")
    # Judged on the absolute path, the one that is returned and used: a NUL or a backslash left in it is refused,
    # one in a component that `..` cancelled is gone.
    want_accepted = inside and "\x00" not in absolute and "\\" not in absolute

    try:
        got = _resolve_within(root, resolved_root, requested)
    except HTTPException as exc:  # anything else fails the test: a refusal is a 400 and nothing but
        assert exc.status_code == 400
        assert not want_accepted, f"refused a directory inside the root: {requested!r}"
        return
    # Accepted: the caller's spelling made absolute, and it leads strictly inside the root (never to the root).
    assert want_accepted, f"accepted {requested!r}, which leads to {leads_to!r}"
    assert str(got) == absolute
    assert os.path.realpath(got) == leads_to


# ── training heuristics ─────────────────────────────────────────────────────

categories = st.sampled_from(sorted(TRAINING_BIAS))
counts = st.integers(min_value=0, max_value=10**6)
# Counts on and either side of every category's `low` and `hi`: a draw from a million rarely lands on one, and an
# off-by-one in the tone lives nowhere else.
guide_edges = sorted({n + d for g in DATASET_SIZE_GUIDE.values() for n in (g.low, g.hi) for d in (-1, 0, 1)})
counts_near_the_guide = st.one_of(st.sampled_from(guide_edges), counts)
big = st.integers(min_value=1, max_value=10**9)
overrides = st.builds(
    ParamOverrides,
    repeats=st.none() | big,
    epochs=st.none() | big,
    network_dim=st.none() | st.integers(1, 256),
    network_alpha=st.none() | st.integers(1, 256),
    unet_lr=st.none() | st.floats(min_value=1e-9, max_value=1.0),
    text_encoder_lr=st.none() | st.floats(min_value=1e-9, max_value=1.0),
    optimizer=st.none() | st.sampled_from(["AdamW8bit", "Prodigy"]),
    scheduler=st.none() | st.sampled_from(["cosine", "constant"]),
    resolution=st.none() | st.integers(64, 4096),
    batch_size=st.none() | big,
    precision=st.none() | st.sampled_from(["bf16", "fp16"]),
)


def _steps_add_up(params: object) -> None:
    total = params.images * params.repeats * params.epochs
    assert params.total_steps == total
    # Whole-number arithmetic, so the expected value is exact however large the run.
    assert params.optimizer_steps == -(-total // params.batch_size)


@given(counts, categories)
@example(60, "identity")  # 1500 / (60 x 10) is exactly 2.5: rounds half up, as the UI's Math.round does
def test_suggested_steps_are_images_times_repeats_times_epochs(count: int, category: str) -> None:
    params = suggest_training_params(count, category)
    assert params.images == count and params.repeats >= 1 and params.epochs >= 1
    # Repeats land the run near the category's target: target / (images x epochs), rounded half up, in whole numbers.
    target, per_repeat = TRAINING_BIAS[category].target_steps, max(1, count) * params.epochs
    assert params.repeats == max(1, (2 * target + per_repeat) // (2 * per_repeat))
    _steps_add_up(params)


@given(counts, counts, categories)
def test_suggested_repeats_never_rise_as_the_set_grows(a: int, b: int, category: str) -> None:
    small, large = sorted((a, b))
    assert suggest_training_params(small, category).repeats >= suggest_training_params(large, category).repeats >= 1


@given(counts, categories, overrides)
@example(1, "identity", ParamOverrides(repeats=3, epochs=3002399751580331, batch_size=2))
def test_applying_overrides_twice_equals_applying_them_once(count: int, category: str, over: ParamOverrides) -> None:
    base = suggest_training_params(count, category)
    once = apply_overrides(base, over)
    assert apply_overrides(once, over) == once
    _steps_add_up(once)
    asked = over.model_dump(exclude_none=True)
    for name, value in once.model_dump().items():
        if name in asked:
            assert value == asked[name], name
        elif name not in ("total_steps", "optimizer_steps"):
            assert value == getattr(base, name), name
    if not asked:
        assert once == base


@given(counts_near_the_guide, counts_near_the_guide, categories)
def test_the_dataset_size_tone_follows_the_guide_and_only_rises_with_the_count(a: int, b: int, category: str) -> None:
    guide = DATASET_SIZE_GUIDE[category]
    order = ["empty", "low", "good", "high"]
    small, large = sorted((a, b))
    for count in (small, large):
        hint = dataset_size_status(count, category)
        want = "empty" if count == 0 else "low" if count < guide.low else "high" if count > guide.hi else "good"
        assert hint.tone == want
        assert count == 0 or hint.text.startswith(f"{count} selected")
        assert guide.ideal in hint.text
    tones = [dataset_size_status(count, category).tone for count in (small, large)]
    assert order.index(tones[0]) <= order.index(tones[1])


# ── log splitting ───────────────────────────────────────────────────────────


@given(st.text(st.characters(codec="utf-8"), min_size=1, max_size=40), st.integers(min_value=0, max_value=200))
@example("\U0001f4c1", 2)
@example("a\U0001f4c1b", 3)
@example("\u00e9\u20ac\U0001f4c1", 8)
def test_a_forced_cut_never_splits_a_character(text: str, where: int) -> None:
    raw = text.encode("utf-8")
    cut = 1 + where % (len(raw) + 2)  # anywhere from the first byte to just past the end
    at = _char_boundary(bytearray(raw), cut)
    # Moved back at most three bytes and never to zero: the caller emits buf[:at], and must make progress.
    assert 0 < at <= cut and cut - at <= 3
    if cut >= len(text[0].encode("utf-8")):
        # Some character ends at or before the cut, so both halves decode on their own (strictly) and join up.
        assert raw[:at].decode("utf-8") + raw[at:].decode("utf-8") == text
    else:
        # The cut is inside the very first character: there is no earlier boundary to move to, so it stays.
        assert at == cut


@given(st.binary(max_size=40), st.integers(min_value=-2, max_value=45))
def test_a_forced_cut_on_any_bytes_stays_in_range(raw: bytes, cut: int) -> None:
    at = _char_boundary(bytearray(raw), cut)
    assert cut - 3 <= at <= cut
    assert at > 0 or cut <= 0
