"""Every graphed module outside the array backends imports on the base install (#359)."""

from __future__ import annotations

import json
import re
import subprocess
import sys
import tomllib
from pathlib import Path

import graphed

PACKAGE = Path(graphed.__file__).parent
#: the array backends import their array library eagerly, by design
BACKENDS = ("graphed.awkward", "graphed.numpy")

_PROBE = """
import importlib, importlib.machinery, json, sys, sysconfig
paths = sysconfig.get_paths()
stdlib = tuple({paths["stdlib"], paths["platstdlib"]})
site = tuple({paths["purelib"], paths["platlib"]})
allowed = {"graphed", *ALLOWED}
class Hide:
    def find_spec(self, name, path=None, target=None):
        if "." in name or name in allowed or name in sys.builtin_module_names:
            return None
        spec = importlib.machinery.PathFinder.find_spec(name, path)
        origin = "" if spec is None else spec.origin or ""
        if spec is None or (origin.startswith(stdlib) and not origin.startswith(site)):
            return None
        raise ModuleNotFoundError(f"No module named {name!r} (hidden)", name=name)
sys.meta_path.insert(0, Hide())
sys.path.insert(0, ROOT)
failed = {}
for module in MODULES:
    try:
        importlib.import_module(module)
    except Exception as err:
        failed[module] = f"{type(err).__name__}: {err}"
print(json.dumps(failed))
"""


def _core_dependencies() -> list[str]:
    pyproject = tomllib.loads((PACKAGE.parents[1] / "pyproject.toml").read_text())
    names = (re.match(r"[A-Za-z0-9_.-]+", d) for d in pyproject["project"]["dependencies"])
    return [n.group(0).replace("-", "_").lower() for n in names if n]


def _base_modules() -> list[str]:
    modules = set()
    for path in PACKAGE.rglob("*.py"):
        parts = path.relative_to(PACKAGE.parent).with_suffix("").parts
        modules.add(".".join(parts[:-1] if parts[-1] == "__init__" else parts))
    return sorted(m for m in modules if not m.startswith(BACKENDS))


def _failures(modules: list[str]) -> dict[str, str]:
    probe = (
        _PROBE.replace("ALLOWED", repr(_core_dependencies()))
        .replace("ROOT", repr(str(PACKAGE.parent)))
        .replace("MODULES", repr(modules))
    )
    out = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, check=True)
    result: dict[str, str] = json.loads(out.stdout.splitlines()[-1])
    return result


def test_every_non_backend_module_imports_with_only_the_core_dependencies() -> None:
    modules = _base_modules()
    assert {"graphed.preserve", "graphed.checkpoint", "graphed.debug"} <= set(modules)
    assert _failures(modules) == {}


def test_the_probe_hides_what_an_array_backend_needs() -> None:
    assert set(_failures(list(BACKENDS))) == set(BACKENDS)
