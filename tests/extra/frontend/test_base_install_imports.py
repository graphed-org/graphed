"""Every graphed module outside the array backends imports on the base install (#359)."""

from __future__ import annotations

import json
import re
import subprocess
import sys
from importlib.metadata import requires
from pathlib import Path

import graphed

PACKAGE = Path(graphed.__file__).parent
#: the array backends import their array library eagerly, by design
BACKENDS = ("graphed.awkward", "graphed.numpy")

#: hides every top-level module that is neither stdlib nor a core dependency, then imports
_PROBE = """
import importlib, importlib.machinery, json, sys, sysconfig
allowed, root, modules = json.loads(sys.argv[1])
paths = sysconfig.get_paths()
stdlib = tuple({paths["stdlib"], paths["platstdlib"]})
site = tuple({paths["purelib"], paths["platlib"]})
known = {"graphed", *allowed, *sys.builtin_module_names, *sys.stdlib_module_names}
class Hide:
    def find_spec(self, name, path=None, target=None):
        if "." in name or name in known:
            return None
        spec = importlib.machinery.PathFinder.find_spec(name, path)
        origin = "" if spec is None else spec.origin or ""
        if origin.startswith(stdlib) and not origin.startswith(site):
            return None  # stdlib internals such as _sysconfigdata_*
        raise ModuleNotFoundError(f"No module named {name!r} (hidden)", name=name)
sys.meta_path.insert(0, Hide())
sys.path.insert(0, root)
failed = {}
for module in modules:
    try:
        importlib.import_module(module)
    except Exception as err:
        failed[module] = f"{type(err).__name__}: {err}"
print(json.dumps(failed))
"""


def _core_dependencies() -> list[str]:
    core = [r for r in requires("graphed") or [] if "extra ==" not in r]
    names = (re.match(r"[A-Za-z0-9_.-]+", r) for r in core)
    return [n.group(0).replace("-", "_").lower() for n in names if n]


def _base_modules() -> list[str]:
    modules = set()
    for path in PACKAGE.rglob("*.py"):
        parts = path.relative_to(PACKAGE.parent).with_suffix("").parts
        modules.add(".".join(parts[:-1] if parts[-1] == "__init__" else parts))
    return sorted(m for m in modules if not m.startswith(BACKENDS))


def _failures(modules: list[str]) -> dict[str, str]:
    argv = json.dumps([_core_dependencies(), str(PACKAGE.parent), modules])
    out = subprocess.run(
        [sys.executable, "-c", _PROBE, argv], capture_output=True, text=True, check=True
    )
    result: dict[str, str] = json.loads(out.stdout.splitlines()[-1])
    return result


def test_every_non_backend_module_imports_with_only_the_core_dependencies() -> None:
    modules = _base_modules()
    assert {"graphed.preserve", "graphed.checkpoint", "graphed.debug"} <= set(modules)
    assert set(_core_dependencies()) == {"executing", "cloudpickle"}
    assert _failures(modules) == {}


def test_the_probe_hides_what_an_array_backend_needs() -> None:
    assert set(_failures(list(BACKENDS))) == set(BACKENDS)
