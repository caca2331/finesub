"""The telemetry collector Worker (`deploy/telemetry-worker/src/index.js`) under its Node unit tests.

Same arrangement as the share Worker's (`test_llm_knowledge_share_worker.py`):
the JS tests live beside the Worker and run on Node's built-ins (`node:test`,
`node:sqlite` behind a D1 stand-in); this file only runs them so that a red JS
test fails the default suite.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

WORKER = Path(__file__).resolve().parents[1] / "deploy" / "telemetry-worker"


def _sqlite_flags(node: str) -> list[str] | None:
    for flags in ([], ["--experimental-sqlite"]):
        try:
            probe = subprocess.run([node, *flags, "-e", "require('node:sqlite')"], capture_output=True, timeout=30)
        except (OSError, subprocess.SubprocessError):
            return None
        if probe.returncode == 0:
            return flags
    return None


def test_the_worker_unit_tests_pass() -> None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not on PATH; the telemetry Worker's JS tests need Node >= 22.5")
    flags = _sqlite_flags(node)
    if flags is None:
        pytest.skip(f"{node} has no node:sqlite (needs Node >= 22.5)")
    files = sorted(path.relative_to(WORKER).as_posix() for path in (WORKER / "test").glob("*.test.mjs"))
    assert files, "no *.test.mjs under deploy/telemetry-worker/test"
    proc = subprocess.run(
        [node, *flags, "--disable-warning=ExperimentalWarning", "--test", "--test-reporter=spec", *files],
        cwd=WORKER,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=100,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
