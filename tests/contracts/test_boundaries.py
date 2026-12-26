"""Enforce inward imports, including imports inside function bodies."""

import ast
from graphlib import TopologicalSorter
from importlib.util import resolve_name
from pathlib import Path
from sys import stdlib_module_names

PACKAGE = Path(__file__).resolve().parents[2] / "src/fedshield"


def imports(path):
    package = ".".join(path.relative_to(PACKAGE.parent).parts[:-1])
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            yield from (alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            module = resolve_name("." * node.level + (node.module or ""), package)
            for alias in node.names:
                yield f"{module}.{alias.name}"


def test_core_has_no_backend_dependencies():
    for path in (PACKAGE / "core").rglob("*.py"):
        for name in imports(path):
            root = name.split(".")[0]
            assert root in stdlib_module_names or root == "numpy" or name.startswith(
                "fedshield.core."
            ), (path, name)


def test_extensions_depend_only_on_contracts_settings_and_other_extensions():
    for path in (PACKAGE / "extensions").rglob("*.py"):
        for name in imports(path):
            if name.startswith("fedshield."):
                assert name.split(".")[1] in {"core", "config", "extensions"}, (path, name)


def test_package_import_graph_is_acyclic():
    paths = {}
    for path in PACKAGE.rglob("*.py"):
        parts = path.relative_to(PACKAGE.parent).with_suffix("").parts
        paths[".".join(parts[:-1] if parts[-1] == "__init__" else parts)] = path
    graph = TopologicalSorter()
    for module, path in paths.items():
        graph.add(module)
        for name in imports(path):
            target = name
            while target and target not in paths:
                target = target.rpartition(".")[0]
            if target:
                graph.add(module, target)
    graph.prepare()  # Raises CycleError with the import chain.
