"""Every name imported from `src` has to exist.

This file exists because of a bug it would have caught. Renaming a module-level
constant in `src/agent.py` left `scripts/diagnose.py` importing a name that was
gone. Nothing noticed: the syntax was still valid, the test suite never imports
the scripts, and the only symptom was an ImportError for whoever ran that one
script next.

That is the whole class of failure a five-file project has: the entry points are
scripts nobody imports, so the compiler never checks them and the tests never
reach them. The check below is static -- it parses the import statements and
looks the names up in the module they claim to come from -- so it costs nothing
and has no side effects, which is what makes it safe to point at scripts that
would otherwise start doing real work on import.
"""

import ast
import importlib
import pathlib

import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent

# Everything a person can invoke, plus the package itself. Scripts are the point:
# they are the files no other file imports.
SOURCES = sorted(
    [ROOT / "app.py"]
    + list((ROOT / "src").glob("*.py"))
    + list((ROOT / "scripts").glob("*.py"))
)


def internal_imports(path: pathlib.Path):
    """Every (module, name) this file pulls out of `src`."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    found = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            if node.module == "src" or node.module.startswith("src."):
                for alias in node.names:
                    found.append((node.module, alias.name))
    return found


def test_the_sources_were_actually_found():
    """A glob that matches nothing would make every test below vacuously pass."""
    assert len(SOURCES) >= 10
    names = {path.name for path in SOURCES}
    assert {"app.py", "providers.py", "diagnose.py", "run_local.py"} <= names


@pytest.mark.parametrize("path", SOURCES, ids=lambda p: p.name)
def test_every_imported_name_exists(path):
    for module_name, attribute in internal_imports(path):
        module = importlib.import_module(module_name)
        # `from src import gaia_api` names a submodule, not an attribute of the
        # package, so it may need importing before it resolves.
        if not hasattr(module, attribute):
            try:
                importlib.import_module(f"{module_name}.{attribute}")
            except ImportError:
                pass
        assert hasattr(module, attribute), (
            f"{path.name} imports {attribute!r} from {module_name}, "
            f"which does not define it")
