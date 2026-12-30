"""Both published images run unprivileged: an armed /run executes a forged script, so it must not be root."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
PUBLISHED = ("runtime", "train", "runtime-base")


@dataclass
class _Stage:
    alias: str | None
    user: str | None
    instructions: list[tuple[str, str]] = field(default_factory=list)


def _instructions(text: str) -> list[tuple[str, str]]:
    """(INSTRUCTION, args) per Dockerfile instruction: comments dropped, `\\` continuations joined."""
    out: list[tuple[str, str]] = []
    pending = ""
    for raw in text.splitlines():
        line = raw.strip()
        if not pending and (not line or line.startswith("#")):
            continue
        # A comment or blank line inside a continuation is skipped: it neither joins nor ends it.
        if pending and (not line or line.startswith("#")):
            continue
        if line.endswith("\\"):
            pending += line[:-1] + " "
            continue
        pending += line
        word, _, args = pending.partition(" ")
        out.append((word.upper(), args.strip()))
        pending = ""
    return out


def _stages(text: str) -> list[_Stage]:
    """Every FROM in order. A stage inherits USER only from an earlier stage its FROM names by alias."""
    stages: list[_Stage] = []
    by_alias: dict[str, _Stage] = {}
    for word, args in _instructions(text):
        if word == "FROM":
            tokens = [t for t in args.split() if not t.startswith("--")]  # --platform=... and friends
            image = tokens[0]
            alias = tokens[2] if len(tokens) >= 3 and tokens[1].lower() == "as" else None
            parent = by_alias.get(image.lower())
            stage = _Stage(alias=alias, user=parent.user if parent else None)
            stages.append(stage)
            if alias:
                by_alias[alias.lower()] = stage
        elif stages:
            stages[-1].instructions.append((word, args))
            if word == "USER":
                stages[-1].user = args.split()[0] if args.split() else ""
    return stages


def _stage_users(text: str) -> dict[str, str | None]:
    """Each named stage's effective USER, inherited from its parent stage when it sets none."""
    return {s.alias: s.user for s in _stages(text) if s.alias}


def _dockerfile() -> str:
    return (ROOT / "Dockerfile").read_text(encoding="utf-8")


def _non_root(user: str | None) -> bool:
    """A USER that names a concrete, unprivileged account: not empty, not an unresolved ``$ARG``, not root/uid 0."""
    if not user:
        return False
    name = user.split(":")[0]
    if not name or name.startswith("$") or name == "root":
        return False
    return not (name.isdigit() and int(name) == 0)


def test_every_published_image_runs_as_a_non_root_user() -> None:
    users = _stage_users(_dockerfile())
    for stage in PUBLISHED:
        assert _non_root(users[stage]), f"stage {stage} ends on USER {users[stage]!r}, so it runs as root"


@pytest.mark.parametrize("user", [None, "", "root", "0", "root:root", "0:0", "00", "$APP_USER", "${APP_USER}"])
def test_non_root_rejects_missing_empty_root_and_unresolved_users(user: str | None) -> None:
    assert not _non_root(user)


@pytest.mark.parametrize("user", ["forge", "1000", "forge:forge", "1000:1000"])
def test_non_root_accepts_a_named_or_numeric_user(user: str) -> None:
    assert _non_root(user)


def test_stage_parser_handles_platform_flags_case_and_unaliased_stages() -> None:
    text = """\
# USER root
from python:3.11-slim
user builder
FROM python:3.11-slim
FROM --platform=$BUILDPLATFORM python:3.11-slim AS base
user app
FROM base as final
FROM python:3.11-slim AS other
"""
    stages = _stages(text)
    assert [s.user for s in stages] == ["builder", None, "app", "app", None]
    assert _stage_users(text) == {"base": "app", "final": "app", "other": None}


def test_the_image_user_is_uid_1000_and_owns_the_state_dir_and_export_root() -> None:
    (base,) = [s for s in _stages(_dockerfile()) if s.alias == "runtime-base"]
    assert base.user == "forge"
    runs = [args for word, args in base.instructions if word == "RUN"]
    assert any(
        re.search(r"\buseradd --uid 1000 --gid 1000 [^&;]*--home-dir /home/forge [^&;]*\sforge(?:\s|$)", r)
        for r in runs
    )
    assert any(re.search(r"\bchown -R forge:forge .*/var/lib/argus-forge /data/out\b", r) for r in runs)
    assert ("ENV", "HOME=/home/forge") in base.instructions


_ROOT_PATH = re.compile(r"(?<![\w.])/root(?=$|[/\s\"'])", re.MULTILINE)


def test_nothing_points_a_cache_at_root_home() -> None:
    """A /root path is unwritable by the unprivileged user: the cache would be lost or the run would fail."""
    for name in ("docker-compose.yaml", "README.md", ".env.example"):
        assert not _ROOT_PATH.search((ROOT / name).read_text(encoding="utf-8")), f"{name} names a path under /root"
    # Build-time cache mounts run as root and are fine; what the running image sees is not.
    for stage in _stages(_dockerfile()):
        for word, args in stage.instructions:
            if word in ("ENV", "VOLUME", "WORKDIR", "CMD", "ENTRYPOINT"):
                assert not _ROOT_PATH.search(args), f"Dockerfile {word} {args} names a path under /root"


@pytest.mark.parametrize("path", ["/root", "/root/.cache", '"/root"', "HF_HOME=/root"])
def test_root_path_pattern_catches_bare_and_quoted_root(path: str) -> None:
    assert _ROOT_PATH.search(path)


def test_remote_adds_are_checksummed() -> None:
    """A commit SHA in a URL doesn't authenticate the bytes served for it: every remote ADD pins a sha256."""
    remote = [args for word, args in _instructions(_dockerfile()) if word == "ADD" and "://" in args]
    assert remote, "expected the sd-scripts tarball ADD"
    for args in remote:
        assert re.search(r"--checksum=sha256:\S+", args), f"ADD {args} has no --checksum"


def test_compose_publishes_on_loopback_unless_told_otherwise() -> None:
    """With READONLY=0, a port on every interface is unauthenticated code execution for the whole LAN."""
    import yaml

    ports = yaml.safe_load((ROOT / "docker-compose.yaml").read_text(encoding="utf-8"))["services"]["argus-forge"][
        "ports"
    ]
    assert ports == ["${FORGE_BIND:-127.0.0.1}:${FORGE_PORT:-8103}:8103"]


def test_the_image_listens_on_every_interface_inside_the_container() -> None:
    """serve defaults to loopback, which inside a container no published port can reach."""
    (cmd,) = [args for word, args in _instructions(_dockerfile()) if word == "CMD"]
    assert '"--host", "0.0.0.0"' in cmd


def test_the_image_starts_an_init_the_trainer_cannot_read() -> None:
    """PID 1 holds the tokens. Its mode hides it, but only when `env` execs it rather than docker (ADR-0012)."""
    stages = _stages(_dockerfile())
    entrypoints = [(s.alias, args) for s in stages for word, args in s.instructions if word == "ENTRYPOINT"]
    assert entrypoints == [("runtime-base", '["/usr/bin/env", "/usr/bin/tini", "-s", "--"]')]
    (base,) = [s for s in stages if s.alias == "runtime-base"]
    assert any(word == "RUN" and "chmod 0711 /usr/bin/tini" in args for word, args in base.instructions)
    assert ("ENV", "PYTHONNOUSERSITE=1") in base.instructions


def test_nothing_adds_dockers_own_init() -> None:
    """It would be PID 1, with an environment the trainer can read."""
    import yaml

    services = yaml.safe_load((ROOT / "docker-compose.yaml").read_text(encoding="utf-8"))["services"]
    assert not [name for name, service in services.items() if service.get("init")]
    commands = re.findall(r"docker run(?:[^\n]*\\\n)*[^\n]*", (ROOT / "README.md").read_text(encoding="utf-8"))
    assert commands
    assert not [c for c in commands if "--init" in c]


def test_a_blank_line_or_comment_does_not_end_a_continuation() -> None:
    text = "RUN one \\\n\n    # why\n    && two\nUSER forge\n"
    words = [(word, args.split()) for word, args in _instructions(text)]
    assert words == [("RUN", ["one", "&&", "two"]), ("USER", ["forge"])]
