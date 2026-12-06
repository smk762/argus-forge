"""Both published images run unprivileged: an armed /run executes a forged script, so it must not be root."""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _stage_users() -> dict[str, str | None]:
    """Each stage's effective USER, inherited from its parent stage when it sets none."""
    users: dict[str, str | None] = {}
    current: str | None = None
    for line in (ROOT / "Dockerfile").read_text().splitlines():
        if m := re.match(r"FROM\s+(\S+)(?:\s+AS\s+(\S+))?\s*$", line, flags=re.IGNORECASE):
            parent, current = m.group(1), m.group(2) or m.group(1)
            users[current] = users.get(parent)
        elif (m := re.match(r"USER\s+(\S+)", line)) and current is not None:
            users[current] = m.group(1)
    return users


def test_every_published_image_runs_as_a_non_root_user() -> None:
    users = _stage_users()
    for stage in ("runtime", "train", "runtime-base"):
        user = users[stage]
        assert user is not None, f"stage {stage} sets no USER, so it runs as root"
        assert user.split(":")[0] not in ("root", "0"), f"stage {stage} ends on USER {user}"


def test_the_image_user_is_uid_1000_and_owns_the_state_dir_and_export_root() -> None:
    text = (ROOT / "Dockerfile").read_text()
    assert _stage_users()["runtime"] == "forge"
    assert re.search(r"useradd --uid 1000 --gid 1000 .*--home-dir /home/forge", text)
    assert "ENV HOME=/home/forge" in text
    assert re.search(r"chown -R forge:forge .*/var/lib/argus-forge /data/out", text)


def test_nothing_points_a_cache_at_root_home() -> None:
    """A /root path is unwritable by the unprivileged user: the cache would be lost or the run would fail."""
    for name in ("docker-compose.yaml", "README.md"):
        assert "/root/" not in (ROOT / name).read_text(), f"{name} still names a path under /root"
