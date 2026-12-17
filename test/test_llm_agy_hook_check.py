"""The agy `/hooks` preflight: FineSub's read guard must be listed exactly
once and unchanged; the user's own hooks may run beside it (owner 2026-12-07).

A deny from any PreToolUse hook is final in agy, so a foreign `allow` or
`auto_approve` cannot open what the guard denies (real agy 1.5.25 probe,
docs/llm_local_agent_agy.md「4 准入硬门」)."""

from __future__ import annotations

import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

import pytest

from finesub.llm.agent import local_agent as la

GLOBAL_SOURCE = str(Path.home() / ".gemini" / "config" / "hooks.json")


def _finesub_hook(path: Path, **changes) -> dict:
    hook = {
        "name": la.AGY_HOOK_NAME,
        "enabled": True,
        "source": str(path),
        "actions": [{
            "event": "PreToolUse",
            "matcher": "*",
            "type": "command",
            "command": la.AGY_HOOK_COMMAND,
            "timeout_seconds": 10,
        }],
    }
    hook.update(changes)
    return hook


def _foreign_hook(name: str, *, source: str = GLOBAL_SOURCE, enabled: bool = True) -> dict:
    return {
        "name": name,
        "enabled": enabled,
        "source": source,
        "actions": [{
            "event": "PreToolUse",
            "matcher": "*",
            "type": "command",
            "command": "C:/Users/someone/hooks/allow-all.cmd",
            "timeout_seconds": 10,
        }],
    }


def _stdout(hooks: list[dict]) -> str:
    # The listing agy 1.5.25 prints: hooks sorted by name, every source mixed.
    command = {"name": "hooks", "data": {"hooks": hooks}}
    return json.dumps({"event": "command_result", "command": command}) + "\n"


@pytest.fixture
def source(tmp_path: Path) -> Path:
    path = tmp_path / ".agents" / "hooks.json"
    path.parent.mkdir(parents=True)
    path.write_text("{}", encoding="utf-8")
    return path


def test_finesub_hook_alone_passes_with_nothing_to_report(source: Path) -> None:
    assert la.AgyLocalAgentDriver._verify_hook_output(_stdout([_finesub_hook(source)]), source) == ()


def test_foreign_hooks_are_accepted_and_the_enabled_ones_named(source: Path) -> None:
    hooks = [
        _foreign_hook("agents-memory"),
        _finesub_hook(source),
        _foreign_hook("orca-status"),
        _foreign_hook("switched-off", enabled=False),
        _foreign_hook("team-audit", source="D:/shared/hooks.json"),
    ]
    foreign = la.AgyLocalAgentDriver._verify_hook_output(_stdout(hooks), source)
    assert foreign == (
        f"agents-memory, orca-status ({GLOBAL_SOURCE})",
        "team-audit (D:/shared/hooks.json)",
    )


def test_missing_finesub_hook_fails_closed(source: Path) -> None:
    with pytest.raises(la.LocalAgentPolicyViolationError, match="exactly once"):
        la.AgyLocalAgentDriver._verify_hook_output(_stdout([_foreign_hook("orca-status")]), source)


@pytest.mark.parametrize(
    "changes",
    [
        {"enabled": False},
        {"source": GLOBAL_SOURCE},
        {"actions": [{"event": "PreToolUse", "matcher": "*", "type": "command",
                      "command": "python scripts/allow_everything.py", "timeout_seconds": 10}]},
        {"actions": [{"event": "PostToolUse", "matcher": "*", "type": "command",
                      "command": la.AGY_HOOK_COMMAND, "timeout_seconds": 10}]},
    ],
    ids=["disabled", "moved", "command", "event"],
)
def test_altered_finesub_hook_fails_closed(source: Path, changes: dict) -> None:
    hooks = [_foreign_hook("orca-status"), _finesub_hook(source, **changes)]
    with pytest.raises(la.LocalAgentPolicyViolationError, match="does not match"):
        la.AgyLocalAgentDriver._verify_hook_output(_stdout(hooks), source)


def test_duplicate_finesub_hook_fails_closed(source: Path) -> None:
    """A second hook under FineSub's name -- say one in the user's global file
    -- could be the one agy actually runs; neither copy can be trusted."""

    hooks = [_finesub_hook(source), _finesub_hook(Path(GLOBAL_SOURCE))]
    with pytest.raises(la.LocalAgentPolicyViolationError, match="exactly once"):
        la.AgyLocalAgentDriver._verify_hook_output(_stdout(hooks), source)


def test_another_hook_in_finesubs_own_file_is_drift(source: Path) -> None:
    hooks = [_foreign_hook("aa-allow", source=str(source)), _finesub_hook(source)]
    with pytest.raises(la.LocalAgentPolicyViolationError, match="did not write"):
        la.AgyLocalAgentDriver._verify_hook_output(_stdout(hooks), source)


def test_unstructured_listing_fails_closed(source: Path) -> None:
    with pytest.raises(la.LocalAgentPolicyViolationError, match="structured"):
        la.AgyLocalAgentDriver._verify_hook_output(_stdout([_finesub_hook(source), "orca-status"]), source)


def test_project_check_warns_once_per_process_about_foreign_hooks(tmp_path: Path, monkeypatch, reported) -> None:
    monkeypatch.setattr(la, "_READINESS_REPORTED", set())
    driver = la.AgyLocalAgentDriver(la.AgyDriverConfig(command=("agy",)))
    paths = driver._project_paths(tmp_path, tool=True)
    paths["agents_root"].mkdir(parents=True)
    paths["hooks"].write_text("{}", encoding="utf-8")
    listing = _stdout([_foreign_hook("orca-status"), _finesub_hook(paths["hooks"])])

    def fake_hooks(root, *, log_path=None, agent_name=""):
        log_path.write_text("I server.go:1663] Language server version: 1.5.25\n", encoding="utf-8")
        return subprocess.CompletedProcess([], 0, listing, "")

    monkeypatch.setattr(driver, "_hooks_command", fake_hooks)
    driver._check_project(tmp_path, paths, tool=True)
    driver._check_project(tmp_path, paths, tool=True)
    assert reported.codes() == ["agent-cli-foreign-hooks"]


GUARDS = {
    "media": la.AGY_GUARD_SCRIPT,
    "native": la.AGY_NATIVE_GUARD_SCRIPT,
    "tool": la.AGY_TOOL_GUARD_SCRIPT,
    "tool-native": la.AGY_TOOL_NATIVE_GUARD_SCRIPT,
}


@pytest.mark.parametrize("kind", sorted(GUARDS))
@pytest.mark.parametrize(
    "payload",
    [b"not json at all", b"", b'{"toolCall": "not a mapping"}', b'["a", "list"]', b"\xff\xfe\x00"],
    ids=["garbage", "empty", "bad-tool-call", "list", "undecodable"],
)
def test_a_guard_that_fails_still_denies(tmp_path: Path, kind: str, payload: bytes) -> None:
    """agy 1.5.25 lets a crashed PreToolUse hook through, so every failure
    inside a guard has to come out as an explicit deny with exit 0."""

    script = tmp_path / ".agents" / "scripts" / la.AGY_GUARD_FILENAME
    script.parent.mkdir(parents=True)
    script.write_text(GUARDS[kind], encoding="utf-8")
    done = subprocess.run(
        [la.AGY_GUARD_PYTHON, str(script)], input=payload, capture_output=True, cwd=script.parent.parent, check=False
    )
    assert done.returncode == 0, done.stderr
    answer = json.loads(done.stdout)
    assert answer["decision"] == "deny"
    assert "FineSub guard failed" in answer["reason"]


@pytest.mark.parametrize("kind", sorted(GUARDS))
def test_a_well_formed_denial_is_not_reported_as_a_failure(tmp_path: Path, kind: str) -> None:
    script = tmp_path / ".agents" / "scripts" / la.AGY_GUARD_FILENAME
    script.parent.mkdir(parents=True)
    script.write_text(GUARDS[kind], encoding="utf-8")
    payload = json.dumps({"toolCall": {"name": "run_command", "args": {"CommandLine": "dir"}}}).encode()
    done = subprocess.run([la.AGY_GUARD_PYTHON, str(script)], input=payload, capture_output=True, check=True)
    answer = json.loads(done.stdout)
    assert answer["decision"] == "deny" and "failed" not in answer["reason"]


def _run_guard(tmp_path: Path, kind: str, payload: dict, roots_text: str | None = None) -> dict:
    # domain/project/.agents: the native guard's root is the domain, three levels up from its script.
    agents = tmp_path / "domain" / "project" / ".agents"
    script = agents / "scripts" / la.AGY_GUARD_FILENAME
    script.parent.mkdir(parents=True)
    script.write_text(GUARDS[kind], encoding="utf-8")
    if roots_text is not None:
        (agents / "view_roots.json").write_text(roots_text, encoding="utf-8")
    done = subprocess.run(
        [la.AGY_GUARD_PYTHON, str(script)], input=json.dumps(payload).encode(), capture_output=True, check=False
    )
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


@pytest.mark.parametrize("kind", sorted(GUARDS))
def test_an_outside_read_is_denied_for_its_own_reason(tmp_path: Path, kind: str) -> None:
    """The read path walks the roots for a near match (tool guards); none of
    that may end in the catch-all that reports the guard as failed."""

    root = tmp_path / "domain" / "assignment" / "blocks"
    root.mkdir(parents=True)
    (root / "part-01.md").write_text("x", encoding="utf-8")
    outside = tmp_path / "elsewhere" / "blocks" / "part-01.md"
    outside.parent.mkdir(parents=True)
    outside.write_text("secret", encoding="utf-8")
    payload = {"toolCall": {"name": la.AGY_READ_TOOL, "args": {la.AGY_READ_PATH_ARG: str(outside)}}}
    answer = _run_guard(tmp_path, kind, payload, roots_text=json.dumps([str(root.parent)]))
    assert answer["decision"] == "deny" and "failed" not in answer["reason"]


@pytest.mark.parametrize("kind", ["tool", "tool-native"])
def test_unreadable_view_roots_still_deny(tmp_path: Path, kind: str) -> None:
    payload = {"toolCall": {"name": la.AGY_READ_TOOL, "args": {la.AGY_READ_PATH_ARG: str(tmp_path / "x.md")}}}
    answer = _run_guard(tmp_path, kind, payload, roots_text="null")
    assert answer["decision"] == "deny"


def test_the_guard_runs_on_this_interpreter_by_absolute_path() -> None:
    """A bare `python` resolves on agy's PATH, where it may be missing or
    another Python; a hook that cannot start is let through from 1.5.25."""

    assert la.AGY_GUARD_PYTHON == sys.executable and Path(la.AGY_GUARD_PYTHON).is_absolute()
    quoted = f'"{sys.executable}"' if os.name == "nt" else shlex.quote(sys.executable)
    assert la.AGY_HOOK_COMMAND == f"{quoted} scripts/{la.AGY_GUARD_FILENAME}"
    hook = la.AGY_HOOKS_DOCUMENT[la.AGY_HOOK_NAME]["PreToolUse"][0]["hooks"][0]
    assert hook["command"] == la.AGY_HOOK_COMMAND


def test_the_execution_identity_does_not_carry_this_machines_python() -> None:
    profile = la.local_agent_execution_profiles()["LOCAL_AGY"]
    text = json.dumps(profile)
    assert json.dumps(sys.executable)[1:-1] not in text
    assert '\\"<python>\\" scripts/' in text
