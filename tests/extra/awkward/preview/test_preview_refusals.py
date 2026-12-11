"""Every refusal of a deferred value's value holds with the preview on."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

from graphed import Session
from graphed.awkward import AwkwardBackend
from graphed.session import PREVIEW_ENV

ROOT = Path(__file__).resolve().parents[4]
CORPUS = (
    "tests/extra/awkward/test_eager_refusals.py",
    "tests/extra/frontend/m13/test_no_implicit_value.py",
    "tests/extra/frontend/m13/test_not_iterable.py",
    "tests/extra/frontend/test_frontend_guard_refusals.py",
)
CONTROL = "test_a_new_session_follows_the_environment"


def test_a_new_session_follows_the_environment() -> None:
    assert Session(AwkwardBackend()).preview is (os.environ.get(PREVIEW_ENV) == "1")


def test_refusals_hold_with_preview_on() -> None:
    child = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            *CORPUS,
            f"{Path(__file__).relative_to(ROOT).as_posix()}::{CONTROL}",
            "-p",
            "no:cacheprovider",
            "-rA",
        ],
        cwd=ROOT,
        env={**os.environ, PREVIEW_ENV: "1"},
        capture_output=True,
        text=True,
        check=False,
    )
    assert child.returncode == 0, child.stdout[-4000:]
    assert f"PASSED {Path(__file__).relative_to(ROOT).as_posix()}::{CONTROL}" in child.stdout
