"""m74 paths the frozen suite reaches only in subprocesses, or not at all.

The environment record in process, the key rules for ABC registries, ``__main__`` modules, by-value
``TypeVar``s and behavior entries, a cloudpickle without a private name the key reads, the worker
store cache, and the wrappers' forwarding hooks.
"""

from __future__ import annotations

import abc
import gc
import io
import os
import pickle
import subprocess
import sys
import threading
import typing
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import cloudpickle
import pytest

from graphed.checkpoint import EnvironmentChangedError, Store, check_resumable, resumable
from graphed.checkpoint import resume as rs
from graphed.core import (
    DurablePlanV2,
    LocalResources,
    OpSpec,
    Partition,
    Plan,
    SequentialRunner,
    StageSpec,
    Task,
)
from graphed.services import bind_services, resolve_services

T = 4


def _parts() -> tuple[Partition, ...]:
    return tuple(Partition("mem://m74x", "Events", 10 * i, 10 * i + 10) for i in range(T))


def _add(a: float, b: float) -> float:
    return a + b


def _zero() -> float:
    return 0.0


def _plan(process: Any) -> Plan[Any]:
    return Plan(
        process=process,
        combine=_add,
        empty=_zero,
        tasks=tuple(Task(i, p) for i, p in enumerate(_parts())),
    )


def _reused(process: Any, root: Path) -> int:
    rp: Any = resumable(_plan(process), str(root))
    count: int = rp.process.reused
    return count


def _filled(process: Any, root: Path) -> None:
    SequentialRunner().run(resumable(_plan(process), str(root)))


def _dist(root: Path, name: str, version: str, *, named: bool = True) -> Path:
    info = root / f"{name}-{version}" / f"{name}-{version}.dist-info"
    info.mkdir(parents=True)
    header = f"Name: {name}\n" if named else ""
    (info / "METADATA").write_text(
        f"Metadata-Version: 2.1\n{header}Version: {version}\n", encoding="utf-8"
    )
    return info.parent


def _files(root: Path) -> dict[str, bytes]:
    return {
        str(p.relative_to(root)): p.read_bytes() for p in sorted(root.rglob("*")) if p.is_file()
    }


def test_key_bytes_are_never_loaded() -> None:
    def process(p: Any, r: Any) -> float:
        return 1.0

    with pytest.raises(AssertionError, match="never loaded"):
        pickle.loads(rs._dumps(process, {}, set()))


def test_the_main_module_is_refused(tmp_path: Path) -> None:
    main = sys.modules["__main__"]

    def process(p: Any, r: Any) -> float:
        return float(hasattr(main, "x"))

    with pytest.raises(TypeError, match="__main__ module"):
        check_resumable(_plan(process))


def _registry(order: Sequence[str]) -> Any:
    class Scaled(abc.ABC):
        @abc.abstractmethod
        def scale(self) -> int: ...

    class Registry(Scaled):
        made: list[type]

        def scale(self) -> int:
            return 1

        def __call__(self, p: Any, r: Any) -> float:
            return float(p.entry_start + self.scale())

    made = {n: type(n, (), {"f": lambda self: 1}) for n in order}
    for n in sorted(made):
        Registry.register(made[n])
    registry = Registry()
    # the ABC registry holds its classes only weakly
    registry.made = [made[n] for n in sorted(made)]
    return registry


def test_an_abc_registry_made_in_another_order_is_reused(tmp_path: Path) -> None:
    names = [f"C{i}" for i in range(12)]
    _filled(_registry(names), tmp_path)
    again = _registry(names[::-1])
    gc.collect()
    assert _reused(again, tmp_path) == T


#: called, not declared, so each TypeVar is a fresh unimportable one cloudpickle gives a tracker id
_TYPEVAR: Any = typing.TypeVar


def test_a_by_value_typevar_is_keyed_by_its_name_not_its_tracker_id(tmp_path: Path) -> None:
    def make(kind: Any) -> Any:
        def process(p: Any, r: Any) -> float:
            return float(p.entry_start) if kind is not None else -1.0

        return process

    _filled(make(_TYPEVAR("VA")), tmp_path)
    assert _reused(make(_TYPEVAR("VA")), tmp_path) == T
    assert _reused(make(_TYPEVAR("VB")), tmp_path) == 0


def test_the_environment_record_in_process(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root, dists = tmp_path / "store", tmp_path / "dists"
    _filled(lambda p, r: 2.0, root)
    monkeypatch.syspath_prepend(str(_dist(dists, "zznameless", "1.0", named=False)))
    assert _reused(lambda p, r: 2.0, root) == T
    before = _files(root)
    monkeypatch.syspath_prepend(str(_dist(dists, "zzfake", "1.0")))
    monkeypatch.setattr(sys.implementation, "cache_tag", "cpython-00")
    with pytest.raises(EnvironmentChangedError) as info:
        resumable(_plan(lambda p, r: 2.0), str(root))
    assert "zzfake 1.0 added" in str(info.value)
    assert "-> cpython-00" in str(info.value)
    assert _files(root) == before
    accepted: Any = resumable(_plan(lambda p, r: 2.0), str(root), accept_environment=True)
    assert accepted.process.reused == T
    assert len(Store(root).completed().environments) == 2


def test_behaviors_are_empty_without_awkward(monkeypatch: pytest.MonkeyPatch) -> None:
    import awkward as ak  # noqa: PLC0415

    monkeypatch.setitem(ak.behavior, "m74x", _add)
    assert rs._key_digest(("m74x", _add)) in rs._behaviors()
    monkeypatch.delitem(sys.modules, "awkward")
    assert rs._behaviors() == ()


def test_an_unkeyable_behavior_entry_is_named(monkeypatch: pytest.MonkeyPatch) -> None:
    import awkward as ak  # noqa: PLC0415

    check_resumable(_plan(lambda p, r: 1.0))
    monkeypatch.setitem(ak.behavior, "m74x-lock", threading.Lock())
    with pytest.raises(
        TypeError, match=r"cannot key ak\.behavior\['m74x-lock'\]: TypeError: .*lock"
    ):
        check_resumable(_plan(lambda p, r: 1.0))


def test_task_store_caches_dirless_roots_and_renews_a_forked_token(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    url = "memory://m74x-cache"
    assert rs.task_store(url) is rs.task_store(url)
    directory = str(tmp_path / "dir")
    assert rs.task_store(directory) is not rs.task_store(directory)
    monkeypatch.setattr(rs, "_TOKENS", {os.getpid() + 1: "inherited"})
    node = rs.task_store(str(tmp_path / "forked")).node
    assert not node.startswith("inherited")
    assert node.startswith(rs._TOKENS[os.getpid()])


class _Writer:
    """A process with a ``part_paths`` hook."""

    def __call__(self, p: Partition, r: Any) -> float:
        return float(p.entry_start)

    def part_paths(self, p: Partition) -> list[str]:
        return [f"out/{type(p).__name__}-{p.entry_start}"]


def test_part_paths_reach_the_inner_process(tmp_path: Path) -> None:
    rp: Any = resumable(_plan(_Writer()), str(tmp_path / "a"))
    task = rp.tasks[1]
    assert type(task.partition) is not Partition
    assert list(rp.process.part_paths(task.partition)) == ["out/Partition-10"]
    bare: Any = resumable(_plan(lambda p, r: 1.0), str(tmp_path / "b"))
    assert list(bare.process.part_paths(task.partition)) == []


class _Stage:
    """A stage process with service hooks: it tags its payload with the bound endpoint."""

    def __init__(self, endpoint: str = "") -> None:
        self.endpoint = endpoint

    def __call__(self, task: Task, inputs: Sequence[bytes], resources: Any) -> bytes:
        return f"{self.endpoint}:{task.key}:{len(inputs)}".encode()

    def bind_services(self, endpoints: Mapping[str, str]) -> _Stage:
        return _Stage(endpoints["svc"])

    def resolve_services(self, value: Any) -> Any:
        return ("resolved", value)


def _staged(process: Any) -> DurablePlanV2:
    tasks = tuple(Task(i, Partition("src", "e", i, i + 1)) for i in range(2))
    return DurablePlanV2(
        ir=b"m74x",
        stages=(
            StageSpec("map_write", process=OpSpec("ref", "m74x:stage", live=process), tasks=tasks),
        ),
    )


def _stage_fn(task: Task, inputs: Sequence[bytes], resources: Any) -> bytes:
    return b"x"


def test_stage_wrapper_forwards_service_hooks(tmp_path: Path) -> None:
    rp = resumable(_staged(_Stage()), str(tmp_path / "s"))
    bound = bind_services(rp, {"svc": "tcp://host:1"})
    process = bound.stages[0].process.resolve()
    assert process is not rp.stages[0].process.resolve()
    assert process(bound.stages[0].tasks[0], (), LocalResources()) == b"tcp://host:1:0:0"
    assert resolve_services(bound, "v") == ("resolved", "v")
    bare = resumable(_staged(_stage_fn), str(tmp_path / "t"))
    unbound: Any = bind_services(bare, {"svc": "tcp://host:1"}).stages[0].process.resolve()
    assert unbound.inner is _stage_fn
    assert resolve_services(bare, "v") == "v"


BEHAVIOR: dict[str, Any] = {"m74x": _add}


def test_resolve_behavior_imports_a_module_reference() -> None:
    from graphed.awkward.io import _resolve_behavior  # noqa: PLC0415

    assert _resolve_behavior("test_m74_extra:BEHAVIOR") is BEHAVIOR
    assert _resolve_behavior(BEHAVIOR) is BEHAVIOR


_PRIVATE_GONE = """
import sys
import cloudpickle.cloudpickle as cp
{delete}
import graphed.checkpoint as ck
from graphed.core import DurablePlan, OpSpec, Partition
plan = DurablePlan(
    ir=b"m74x",
    process=OpSpec("ref", "m74x:p", live=lambda p, r: float(p.entry_start)),
    combine=OpSpec("ref", "operator:add"),
    empty=OpSpec("ref", "builtins:float"),
    partitions=tuple(Partition("mem://m74x", "Events", i, i + 1) for i in range(3)),
)
for key in (
    lambda plan: print(ck.run_resumable(plan, ck.Store(sys.argv[1])).value),
    ck.check_resumable,
    lambda plan: ck.resumable(plan, sys.argv[1] + "-r"),
):
    try:
        key(plan)
    except TypeError as exc:
        print("refused:", exc)
    else:
        print("accepted")
"""


@pytest.mark.parametrize("path", ["", *rs._CLOUDPICKLE_PRIVATE.values()])
def test_a_missing_cloudpickle_private_name_refuses_every_keyed_runner(
    tmp_path: Path, path: str
) -> None:
    script = _PRIVATE_GONE.format(delete=f"del cp.{path}" if path else "")
    run = subprocess.run(
        [sys.executable, "-c", script, str(tmp_path)], capture_output=True, text=True, check=False
    )
    assert run.returncode == 0, run.stderr
    refusals = run.stdout.splitlines()
    if not path:
        assert refusals == ["3.0", "accepted", "accepted", "accepted"]
        return
    assert len(refusals) == 3
    for refusal in refusals:
        assert refusal.startswith(
            f"refused: resumable cannot key tasks with cloudpickle {cloudpickle.__version__}: "
        )
        assert refusal.endswith(f"has no attribute {path.rpartition('.')[2]!r}")


def test_a_missing_cloudpickle_private_name_is_refused_in_process(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import awkward as ak  # noqa: PLC0415

    monkeypatch.setitem(ak.behavior, "m74x-keyable", 1.0)
    monkeypatch.delattr(cloudpickle.cloudpickle.Pickler, "_function_getnewargs")
    rs._cloudpickle.cache_clear()
    with pytest.raises(TypeError) as refused:
        check_resumable(_plan(lambda p, r: 1.0))
    assert str(refused.value) == (
        f"resumable cannot key tasks with cloudpickle {cloudpickle.__version__}: "
        "type object 'Pickler' has no attribute '_function_getnewargs'"
    )
    monkeypatch.undo()
    check_resumable(_plan(lambda p, r: 1.0))


def _sharing_a_cell() -> Any:
    n = 2

    def get() -> int:
        return n

    def process(p: Any, r: Any) -> float:
        return float(p.entry_start + get() + n)

    return process


def test_a_cloudpickled_copy_of_functions_sharing_a_cell_is_reused(tmp_path: Path) -> None:
    process = _sharing_a_cell()
    _filled(process, tmp_path)
    assert _reused(cloudpickle.loads(cloudpickle.dumps(process)), tmp_path) == T


def _annotated(rebuilt: bool) -> Any:
    namespace: dict[str, Any] = {"__call__": lambda self, p, r: float(p.entry_start)}
    if not rebuilt:
        return type("Annotated", (), {**namespace, "__annotations__": {"scale": "int"}})()
    cls: Any = type("Annotated", (), namespace)
    cls.__annotations__ = {"scale": "int"}  # as cloudpickle's loader sets it
    return cls()


def test_a_class_whose_annotations_were_set_after_creation_is_reused(tmp_path: Path) -> None:
    _filled(_annotated(rebuilt=False), tmp_path)
    assert _reused(_annotated(rebuilt=True), tmp_path) == T


_COPY_LEG = """
import sys, typing, cloudpickle
from graphed.checkpoint.resume import _key_digest
mode, path = sys.argv[1:]
if mode == "build":
    namespace = {"__name__": "m74copy", "typing": typing}
    source = (
        "class P(typing.Protocol):\\n    def f(self) -> int: ...\\ndef process(p, r):\\n"
        "    return float(P is not None)\\n"
    )
    exec(compile(source, "<m74>", "exec", dont_inherit=True), namespace)
    process = namespace["process"]
    open(path, "wb").write(cloudpickle.dumps(process))
else:
    process = cloudpickle.loads(open(path, "rb").read())
print(_key_digest(process).hex())
"""


def test_a_protocol_and_its_loaded_copy_share_a_key(tmp_path: Path) -> None:
    path = str(tmp_path / "process.pkl")

    def leg(seed: int, mode: str) -> str:
        env = {**os.environ, "PYTHONHASHSEED": str(seed)}
        run = subprocess.run(
            [sys.executable, "-c", _COPY_LEG, mode, path],
            capture_output=True,
            text=True,
            env=env,
            check=False,
        )
        assert run.returncode == 0, run.stderr
        return run.stdout.strip()

    assert leg(1, "build") == leg(2, "load")


_FACTORY = """
def make(n):
    class K:
        N = n
    return K
K1, K2 = make(1), make(2)
OBJ = (K1, K2, {%s})
def process(p, r):
    return float(sum(type(k).N for k in OBJ[2]))
"""


def _factory_key(elements: str) -> bytes:
    namespace: dict[str, Any] = {"__name__": "m74copy"}
    exec(_FACTORY % elements, namespace)
    return rs._key_digest(namespace["process"])


def test_set_elements_of_two_classes_from_one_factory_key_apart_from_one_class_twice() -> None:
    assert _factory_key("K1(), K2()") not in {
        _factory_key("K2(), K2()"),
        _factory_key("K1(), K1()"),
    }


_MK = """
def mk():
    c = 0
    def inc():
        nonlocal c
        c += 1
    def get():
        return c
    return inc, get
"""
_MK_NESTED = _MK.replace(
    "        nonlocal c\n        c += 1\n",
    "        def bump():\n            nonlocal c\n            c += 1\n        bump()\n",
)
_TEXT = (
    f"import io\nF = io.StringIO()\nF.write(open({__file__!r}).read())\nF.seek(0)\nF.name = "
    f"{__file__!r}"
)
_SLOTTED = "class C:\n    __slots__ = ('a', '__dict__')\nO = C()\nO.a = 1\nO.__dict__['a'] = "
_INC = "C = 0\ndef INC():\n    global C\n    C += 1\n"
_ANNOTATED = (
    "K = type('K', (), {'__annotations__': {'x': %s}, '__annotations_cache__': {'x': int}})"
)

#: how class K's annotated field x gets its type
_HINTED = {
    "through-a-global": "T = {}\nclass K:\n    x: T",
    "through-a-cell": "def make(T):\n    class K:\n        x: T\n    return K\nK = make({})",
    "of-an-abc": "class K(abc.ABC):\n    x: {}",
}

#: pairs of processes that compute differently: (source A, source B, process body)
_APART = {
    "slot-shadowed-entry": (_SLOTTED + "5", _SLOTTED + "6", "return float(vars(O)['a'])"),
    "memoryview-and-bytes": (
        "X = memoryview(b'abc')",
        "X = b'abc'",
        "return float(type(X) is bytes)",
    ),
    "file-and-stringio": (f"F = open({__file__!r})", _TEXT, "return float(hasattr(F, 'buffer'))"),
    "first-read-annotations": (
        "class K:\n    pass\nK.__annotations__",
        "class K:\n    pass",
        "return float(len(vars(K)))",
    ),
    "annotations-beside-a-cache": (
        _ANNOTATED % "int",
        _ANNOTATED % "str",
        "return float(K.__annotations__['x'] is int)",
    ),
    "rebound-shared-cell": (
        _MK + "INC, GET = mk()",
        _MK + "INC, _ = mk()\n_, GET = mk()",
        "INC()\n    return float(GET())",
    ),
    "cell-rebound-in-nested-code": (
        _MK_NESTED + "INC, GET = mk()",
        _MK_NESTED + "INC, _ = mk()\n_, GET = mk()",
        "INC()\n    return float(GET())",
    ),
    **{
        f"{read}-annotations-{via}": (
            *(f"import abc, typing\n{hinted.format(t)}{reads}" for t in ("int", "str")),
            "return float(typing.get_type_hints(K)['x'] is int)",
        )
        for read, reads in (("unread", ""), ("read", "\nK.__annotations__"))
        for via, hinted in _HINTED.items()
    },
    "a-class-body-global": (
        "CONST = 42",
        "CONST = 43",
        "class Rec:\n        q = CONST\n    return float(Rec.q)",
    ),
    **(
        {
            "a-class-scope-type-alias": (
                "G = int",
                "G = str",
                "class Holder:\n        type Inner = G\n    return float(Holder.Inner.__value__ "
                "is int)",
            )
        }
        if sys.version_info >= (3, 12)  # the type statement
        else {}
    ),
    "globals-shared-with-a-rebinder": (
        _INC + "def GET():\n    return C",
        _INC + "ns = {'__name__': 'm74copy', 'C': 0}\nexec('def GET():\\n    return C', ns)\n"
        "GET = ns['GET']",
        "INC()\n    return float(GET())",
    ),
}


def _keyed_run(source: str, body: str) -> tuple[bytes, float]:
    namespace: dict[str, Any] = {"__name__": "m74copy"}
    # dont_inherit: this module's future import would turn the sources' annotations into strings
    exec(
        compile(
            f"{source}\ndef process(p, r):\n    {body}\n", "<pair>", "exec", dont_inherit=True
        ),
        namespace,
    )
    key = rs._key_digest(namespace["process"])
    value: float = namespace["process"](None, None)
    if isinstance(namespace.get("F"), io.TextIOWrapper):
        namespace["F"].close()
    return key, value


@pytest.mark.parametrize("name", sorted(_APART))
def test_processes_that_compute_differently_key_apart(name: str) -> None:
    source_a, source_b, body = _APART[name]
    (key_a, value_a), (key_b, value_b) = _keyed_run(source_a, body), _keyed_run(source_b, body)
    assert value_a != value_b
    assert key_a != key_b
