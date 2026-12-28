"""The CI workflows: a read-only token for ci.yml, and no push to dev or main left without a finished run."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

WORKFLOWS = Path(__file__).resolve().parent.parent / ".github" / "workflows"


def _load(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def _ci() -> dict:
    return _load(WORKFLOWS / "ci.yml")


def _runs_on_a_branch_push(workflow: dict) -> bool:
    on = workflow[True]  # YAML 1.1 reads the `on:` key as a boolean
    if not isinstance(on, dict):
        return "push" in ([on] if isinstance(on, str) else on)
    if "push" not in on:
        return False
    filters = set(on["push"] or {})
    # A tag filter with no branch filter keeps branch pushes out, whatever else (`paths`) sits beside it.
    return bool(filters & {"branches", "branches-ignore"}) or not filters & {"tags", "tags-ignore"}


def _reached_by_a_branch_push(workflows: dict[str, dict]) -> dict[str, dict]:
    """The workflows a branch push runs, including the local reusable ones they call."""
    reached = [name for name, workflow in workflows.items() if _runs_on_a_branch_push(workflow)]
    for name in reached:  # grows while it is walked, so a callee's own calls are followed
        for job in workflows[name]["jobs"].values():
            uses = job.get("uses", "")
            if uses.startswith("./") and (called := Path(uses).name) not in reached:
                reached.append(called)
    return {name: workflows[name] for name in reached}


def _concurrency_blocks(workflows: dict[str, dict]) -> list[str]:
    """Where a branch push meets a `concurrency` block, other than ci.yml's top level."""
    reached = _reached_by_a_branch_push(workflows)
    found = [name for name, workflow in reached.items() if name != "ci.yml" and "concurrency" in workflow]
    return found + [
        f"{name}:{job}"
        for name, workflow in reached.items()
        for job, body in workflow["jobs"].items()
        if "concurrency" in body
    ]


def test_ci_runs_with_a_read_only_token() -> None:
    workflow = _ci()
    assert workflow["permissions"] == {"contents": "read"}
    assert not [name for name, job in workflow["jobs"].items() if "permissions" in job]  # no job widens it


def test_ci_cancels_only_a_pull_requests_superseded_run() -> None:
    concurrency = _ci()["concurrency"]
    assert concurrency["cancel-in-progress"] == "${{ github.event_name == 'pull_request' }}"
    # A push needs a group of its own too: GitHub drops a queued run that shares one, whatever the flag says.
    assert concurrency["group"] == "ci-${{ github.ref }}-${{ github.event_name != 'pull_request' && github.sha || '' }}"


def test_no_other_concurrency_reaches_a_branch_push() -> None:
    workflows = {path.name: _load(path) for path in sorted(WORKFLOWS.glob("*.y*ml"))}
    reached = _reached_by_a_branch_push(workflows)
    assert "ci.yml" in reached and len(reached) > 1  # the filter still finds the branch workflows
    assert _concurrency_blocks(workflows) == []  # ci.yml's top-level block, checked above, is the only one


@pytest.mark.parametrize(
    ("push", "runs"),
    [
        (None, True),
        ({"paths": ["src/**"]}, True),
        ({"branches": ["dev"], "tags": ["v*"]}, True),
        ({"branches-ignore": ["x"]}, True),
        ({"tags": ["v*"]}, False),
        ({"tags-ignore": ["v0*"]}, False),
        ({"tags": ["v*"], "paths": ["src/**"]}, False),
    ],
)
def test_only_a_push_filter_that_admits_branches_counts(push: dict | None, runs: bool) -> None:
    assert _runs_on_a_branch_push({True: {"push": push}}) is runs


def test_concurrency_in_a_called_local_workflow_is_found() -> None:
    def called(path: str) -> dict:
        return {True: {"workflow_call": None}, "jobs": {"call": {"uses": f"./.github/workflows/{path}"}}}

    workflows = {
        "ci.yml": {True: {"push": None}, "jobs": {"a": {"uses": "./.github/workflows/outer.yml"}}},
        "outer.yml": called("inner.yml"),
        "inner.yml": {True: {"workflow_call": None}, "concurrency": "x", "jobs": {"b": {"concurrency": "y"}}},
        "uncalled.yml": {True: {"workflow_call": None}, "concurrency": "z", "jobs": {}},
    }
    assert _concurrency_blocks(workflows) == ["inner.yml", "inner.yml:b"]
