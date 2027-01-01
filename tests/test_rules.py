"""Checks behind INVARIANTS.md's table that no single feature test owns.

Each test guards a rule about the *shape* of the code, so that a change which
breaks the rule fails here rather than relying on someone remembering it in review.
"""

from __future__ import annotations

import ast
import configparser
import importlib
import pkgutil
import re
from pathlib import Path

import argus_cortex
import yaml
from fastapi.routing import APIRoute
from fastapi.testclient import TestClient

from argus_forge.server import create_app
from argus_forge.server.app import TRAINING_DISABLED_DETAIL

SRC = Path(__file__).resolve().parent.parent / "src" / "argus_forge"
REPO = SRC.parent.parent
UNSAFE = {"POST", "PUT", "PATCH", "DELETE"}

# Write-method routes that stay open in read-only mode, each with the reason it
# writes nothing there. Anything else that takes an unsafe method must live
# under /run, where the read-only middleware refuses it by path.
READONLY_OPEN_WRITES: dict[str, str] = {
    "/inspect": "reads the export, writes nothing",
    "/config": "forced to dry_run: renders and returns files, writes nothing",
}


def _write_routes(app) -> list[APIRoute]:
    return [r for r in app.routes if isinstance(r, APIRoute) and r.methods & UNSAFE]


def test_adr_0011_records_that_lan_reads_stay_open() -> None:
    text = (REPO / "docs/adr/0011-require-a-service-token-for-every-write-route-off-loopback.md").read_text(
        encoding="utf-8"
    )
    assert "LAN writes" in text
    assert "Reads" in text and "stay open" in text


def test_readme_hf_home_refusal_and_inheritance_agree() -> None:
    """README must state that HF_HOME refusal applies only to POST /run env, not forge's own env, and document HF_*."""
    from argus_forge.models import RUN_ENV_KEYS, TRAINER_SCRIPT_ENV_KEYS
    from argus_forge.runner import is_trainer_env

    assert "HF_HOME" in TRAINER_SCRIPT_ENV_KEYS
    assert "HF_HOME" not in RUN_ENV_KEYS
    assert is_trainer_env("HF_HOME")
    assert {k for k in RUN_ENV_KEYS if k.startswith("HF_")} == {"HF_HUB_OFFLINE"}

    text = (REPO / "README.md").read_text(encoding="utf-8")
    assert "request-supplied `env` on `POST /run`" in text
    assert "HF_HUB_OFFLINE" in text
    assert "every `HF_*` variable" in text
    assert "must be trusted" in text


def test_release_publish_skips_an_already_uploaded_version() -> None:
    workflow = yaml.safe_load((REPO / ".github/workflows/release.yml").read_text(encoding="utf-8"))
    skips = {
        name: step.get("with", {}).get("skip-existing")
        for name, job in workflow["jobs"].items()
        for step in job.get("steps", ())
        if "pypa/gh-action-pypi-publish" in step.get("uses", "")
    }
    assert skips == {"publish-testpypi": True, "publish-pypi": True}


def test_every_write_route_is_refused_or_known_safe_under_readonly(tmp_path: Path) -> None:
    """Walk the app: under read-only, every unsafe route is a refused /run route or a listed safe one.

    A new write route outside /run (a /train, an /upload) fails here until it is
    moved under /run or added to READONLY_OPEN_WRITES with the reason it is safe.
    """
    app = create_app(host="127.0.0.1", export_root=str(tmp_path), allow_run=False)
    routes = _write_routes(app)
    assert routes, "no write routes found: the walk is broken"
    with TestClient(app) as client:
        for route in routes:
            if route.path == "/run" or route.path.startswith("/run/"):
                path = re.sub(r"\{[^}]+\}", "x", route.path)
                for method in route.methods & UNSAFE:
                    # A body that could never validate: the refusal must land before validation.
                    resp = client.request(method, path, content=b"not json")
                    assert resp.status_code == 403, f"{method} {route.path} is not refused under read-only"
                    assert resp.json()["detail"] == TRAINING_DISABLED_DETAIL
            else:
                assert route.path in READONLY_OPEN_WRITES, (
                    f"{sorted(route.methods & UNSAFE)} {route.path} is a write route outside /run: move it under "
                    "/run so read-only refuses it, or add it to READONLY_OPEN_WRITES with why it writes nothing"
                )
    open_paths = {r.path for r in routes}
    assert set(READONLY_OPEN_WRITES) <= open_paths, "READONLY_OPEN_WRITES names a route that no longer exists"


def _cortex_public_callables() -> dict[str, str]:
    """Every public function and class argus-cortex defines, by name, with the module that defines it."""
    found: dict[str, str] = {}
    for info in pkgutil.iter_modules(argus_cortex.__path__):
        if info.name.startswith("_") or info.name == "codemods":
            continue
        try:
            module = importlib.import_module(f"argus_cortex.{info.name}")
        except ImportError:  # an optional extra this env lacks
            continue
        for name, obj in vars(module).items():
            if name.startswith("_") or not callable(obj):
                continue
            if getattr(obj, "__module__", "") == module.__name__:
                found.setdefault(name, module.__name__)
    return found


def _delegates(node: ast.AST, cortex_module: str) -> bool:
    """Whether *node*'s body imports the same-named function from *cortex_module* (a thin wrapper, not a copy)."""
    name = node.name  # type: ignore[attr-defined]
    return any(
        isinstance(n, ast.ImportFrom) and n.module == cortex_module and any(a.name == name for a in n.names)
        for n in ast.walk(node)
    )


# Cortex function names too generic to mean "a copy" when they are a *method* of a forge
# class, with the cortex function they collide with. A module-level definition of the
# same name is still a clash.
GENERIC_METHOD_NAMES = {
    "get": "argus_cortex.settings.get reads a setting; a store's get(id) is a lookup, not a copy of it",
}

# Forge classes that share a cortex name on purpose, with why they are not a copy.
# They are exempt only in this one file, relative to the package.
LENIENT_TWINS_FILE = Path("models.py")
GENERATED_VERSION = Path("_version.py")  # written by hatch-vcs
LENIENT_TWINS = {
    "PoseLabels": (
        "argus_cortex.pose_wire.PoseLabels is puppet's reply, with literal labels; forge's reads curator's "
        "manifest with plain strings, so a label a newer puppet adds cannot make a manifest unreadable (ADR-0009)"
    ),
}


def _cortex_clashes(src: Path, cortex: dict[str, str]) -> list[str]:
    """Definitions under *src* that share a name with one in *cortex*; exemptions are tied to one file each."""
    clashes = []
    for path in sorted(src.rglob("*.py")):
        if path.relative_to(src) == GENERATED_VERSION:
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        methods = {id(n) for c in ast.walk(tree) if isinstance(c, ast.ClassDef) for n in c.body}
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef) and node.name in cortex:
                if _delegates(node, cortex[node.name]):
                    continue
                if node.name in GENERIC_METHOD_NAMES and id(node) in methods:
                    continue
                if (
                    node.name in LENIENT_TWINS
                    and isinstance(node, ast.ClassDef)
                    and path.relative_to(src) == LENIENT_TWINS_FILE
                ):
                    continue
                rel = path.relative_to(src.parent)
                clashes.append(f"{rel}:{node.lineno} {node.name} (cortex has {cortex[node.name]}.{node.name})")
    return clashes


def test_forge_does_not_reimplement_cortex() -> None:
    """No function or class in forge shares a name with one argus-cortex already provides.

    The suite's shared code (taxonomy, wire-schema building, the write guard and
    env flags, the GPU lease, path and URL safety) lives in cortex. A same-named
    definition here is almost always a copy that will drift. Import it instead.
    A wrapper that keeps the name for forge's callers is allowed only when its own
    body imports the cortex original (``models.wire_schema`` does).
    """
    cortex = _cortex_public_callables()
    assert "WriteGuard" in cortex and "wire_schema" in cortex, "cortex scan is broken"
    assert set(GENERIC_METHOD_NAMES) <= set(cortex), "GENERIC_METHOD_NAMES names something cortex no longer has"
    assert set(LENIENT_TWINS) <= set(cortex), "LENIENT_TWINS names something cortex no longer has"
    clashes = _cortex_clashes(SRC, cortex)
    assert not clashes, "forge re-implements argus-cortex:\n" + "\n".join(clashes)


def test_cortex_exemptions_apply_to_one_file_not_to_every_file_of_that_name(tmp_path: Path) -> None:
    src = tmp_path / "argus_forge"
    (src / "sub").mkdir(parents=True)
    for rel in ("models.py", "sub/models.py"):
        (src / rel).write_text("class PoseLabels:\n    pass\n", encoding="utf-8")
    for rel in ("_version.py", "sub/_version.py"):
        (src / rel).write_text("class WriteGuard:\n    pass\n", encoding="utf-8")
    cortex = {"PoseLabels": "argus_cortex.pose_wire", "WriteGuard": "argus_cortex.server"}
    flagged = sorted(clash.split(":")[0] for clash in _cortex_clashes(src, cortex))
    assert flagged == ["argus_forge/sub/_version.py", "argus_forge/sub/models.py"]


# Imports that would mean forge measures or compares poses itself, or calls a service
# (argus-puppet) rather than reading the manifest curator wrote. Forge's own HTTP need,
# the GPU broker, goes through argus-cortex and is not imported here.
POSE_FORBIDDEN_IMPORTS = {"argus_puppet", "numpy", "scipy", "sklearn", "httpx", "requests", "urllib", "aiohttp"}


def test_forge_does_not_compute_pose_metrics_or_call_puppet() -> None:
    """The pose-dominance warning only counts curator's ``pose_cluster`` / ``pose_labels``.

    Pose embeddings, distances and clusters are argus-puppet's; a copy here would drift
    from it. So no forge module imports puppet, a numeric stack, or an HTTP client, and
    nothing names a puppet endpoint or setting.
    """
    found = []
    for path in sorted(SRC.rglob("*.py")):
        if path.name == "_version.py":
            continue
        rel = path.relative_to(SRC.parent)
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Import):
                roots = {a.name.split(".")[0] for a in node.names}
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                roots = {node.module.split(".")[0]}
            else:
                roots = set()
            found += [f"{rel}:{node.lineno} imports {r}" for r in sorted(roots & POSE_FORBIDDEN_IMPORTS)]
            if (
                isinstance(node, ast.Constant)
                and isinstance(node.value, str)
                and re.search(r"PUPPET_URL|ARGUS_PUPPET|/pose\b", node.value)
            ):
                found.append(f"{rel}:{node.lineno} names a puppet endpoint or setting")
    assert not found, "forge must read pose from curator's manifest, not compute it:\n" + "\n".join(found)


# Top-level modules that are allowed to import cli or server. Everything else is a library
# module and is named by entrypoints-on-top. __main__ is not in the tree today; if it is
# added it is an entry point, not a library module.
_ENTRY_POINT_STEMS = {"cli", "server", "__main__"}
_CONTRACTS = Path(__file__).resolve().parents[1] / ".importlinter"


def _contract_lines(value: str) -> list[str]:
    return [line.strip() for line in value.splitlines() if line.strip()]


def _top_level_modules() -> dict[str, str]:
    """Map ``argus_forge.<name>`` to ``entrypoint`` or ``library``."""
    found: dict[str, str] = {}
    for path in sorted(SRC.iterdir()):
        if path.name.startswith("_") or path.name in {"py.typed", "__init__.py"}:
            continue
        if path.suffix == ".py":
            stem = path.stem
        elif path.is_dir() and (path / "__init__.py").is_file():
            stem = path.name
        else:
            continue
        kind = "entrypoint" if stem in _ENTRY_POINT_STEMS else "library"
        found[f"argus_forge.{stem}"] = kind
    return found


def test_import_contracts_match_the_package() -> None:
    """``.importlinter`` names the modules that exist, so a new file is classified.

    ``entrypoints-on-top`` cannot list ``argus_forge`` itself: that package contains
    ``cli`` and ``server``, and import-linter skips a forbidden pair that overlaps.
    ``package-root-not-an-entrypoint`` is that one module, with ``as_packages`` off.
    The sibling contract is empty without ``include_external_packages``: an external
    import is then absent from the graph and the contract passes while checking nothing.
    A new emitter has to join the sibling layer above ``base``.
    """
    parser = configparser.ConfigParser(interpolation=None)
    read = parser.read(_CONTRACTS)
    assert read, f"{_CONTRACTS} is missing"
    assert parser.get("importlinter", "root_package") == "argus_forge"
    assert parser.get("importlinter", "include_external_packages") == "True"

    for section in parser.sections():
        if section.startswith("importlinter:contract:"):
            assert "ignore_imports" not in parser[section], f"{section} has a baseline; this tree has no violation"

    top = _top_level_modules()
    library = {name for name, kind in top.items() if kind == "library"}
    assert library, "no library modules found: the scan is broken"
    assert {"argus_forge.cli", "argus_forge.server"} <= set(top)

    entry = parser["importlinter:contract:entrypoints-on-top"]
    assert set(_contract_lines(entry["source_modules"])) == library
    assert set(_contract_lines(entry["forbidden_modules"])) == {"argus_forge.cli", "argus_forge.server"}

    root = parser["importlinter:contract:package-root-not-an-entrypoint"]
    assert set(_contract_lines(root["source_modules"])) == {"argus_forge"}
    assert root.get("as_packages") == "False"
    assert {"argus_forge.cli", "argus_forge.server", "argus_forge.server.**"} <= set(
        _contract_lines(root["forbidden_modules"])
    )

    sibling = parser["importlinter:contract:no-sibling-argus-packages"]
    assert set(_contract_lines(sibling["source_modules"])) == {"argus_forge"}
    forbidden = set(_contract_lines(sibling["forbidden_modules"]))
    assert "argus_cortex" not in forbidden
    assert {"argus_curator", "argus_lens", "argus_proof", "argus_puppet", "argus_iris", "argus_studio"} <= forbidden
    assert all("." not in name for name in forbidden), "an external forbidden module must be a top-level package"

    layer_lines = _contract_lines(parser["importlinter:contract:emitters-layers"]["layers"])
    assert len(layer_lines) == 2
    siblings = {part.strip() for part in layer_lines[0].split("|")}
    assert layer_lines[1] == "argus_forge.emitters.base"
    impls: set[str] = set()
    for path in (SRC / "emitters").iterdir():
        if path.name.startswith("_") or path.name in {"py.typed", "base.py"}:
            continue
        if path.suffix == ".py":
            impls.add(f"argus_forge.emitters.{path.stem}")
        elif path.is_dir() and (path / "__init__.py").is_file():
            impls.add(f"argus_forge.emitters.{path.name}")
    assert siblings == impls
