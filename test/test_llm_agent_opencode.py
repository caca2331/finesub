"""The OpenCode driver: its per-run config, its event stream, its refusals.

What every driver shares (capsule, process tree, deadline, secret stripping)
is covered by `test_llm_local_agent.py`. Pinned here is what measurement said
about this CLI (opencode 2.3.2, 2026-12-22): it takes everything from one
config file and its `XDG_*` homes, it reports tokens per request, and every
failure is exit 1 with a typed `error` event.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

import pytest

from finesub.llm.agent.local_agent import (
    LocalAgentError,
    LocalAgentPolicyViolationError,
    LocalAgentQuotaError,
    LocalAgentTransientError,
    LocalAgentUnavailableError,
    OPENCODE_HOME_DIRNAME,
    OpenCodeDriverConfig,
    OpenCodeLocalAgentDriver,
    _normalize_opencode_events,
)


FAKE_OPENCODE = r'''
import json
import os
from pathlib import Path
import sys

args = sys.argv[1:]
if not os.environ.get("XDG_DATA_HOME"):
    raise SystemExit("this run would write into the user's own OpenCode home")
if "--version" in args:
    print("opencode v2.3.2")
    raise SystemExit(0)
if "--help" in args:
    print("--standalone --format --agent --model --title")
    raise SystemExit(0)
payload = sys.stdin.buffer.read().decode("utf-8")
home = Path(os.environ["XDG_DATA_HOME"])
home.mkdir(parents=True)
(home / "opencode.db").write_text("x")


def emit(kind, **body):
    print(json.dumps({"type": kind, "timestamp": 1, "sessionID": "ses_1", **body}))


def step(reason):
    emit("step_finish", part={"reason": reason, "cost": 0, "tokens": {
        "input": 100, "output": 7, "reasoning": 5, "cache": {"read": 40, "write": 2}}})


failure = [word for word in payload.replace('"', " ").split() if word.startswith("FAIL:")]
emit("step_start", part={})
if failure:
    kind, _, status = failure[0][5:].partition("/")
    emit("error", error={"type": kind, "message": "the vendor's words", "status": int(status or 0)})
    raise SystemExit(1)
if "FLAG" in payload:
    print("error: unrecognized flag --standalone", file=sys.stderr)
    raise SystemExit(1)
if "CUT" in payload:
    emit("text", part={"text": "HEAD"})
    step("length")
    emit("step_start", part={})
    emit("text", part={"text": "TAIL"})
    step("stop")
    raise SystemExit(0)
emit("text", part={"text": "let me look"})
name = "shell" if "SHELL" in payload else "read"
emit("tool_use", part={"tool": name, "state": {"status": "completed", "input": {}, "output": "x"}})
step("tool-calls")
emit("step_start", part={})
if "EMPTY" not in payload:
    emit("text", part={"text": json.dumps({
        "args": args,
        "config": json.loads(Path(os.environ["OPENCODE_CONFIG"]).read_text(encoding="utf-8")),
        "env": {k: v for k, v in os.environ.items() if k.startswith(("XDG_", "OPENCODE_", "GEMINI"))},
        "payload": payload,
    })})
step("stop")
'''


def _driver(tmp_path: Path, monkeypatch, **overrides) -> OpenCodeLocalAgentDriver:
    script = tmp_path / "fake_opencode.py"
    script.write_text(FAKE_OPENCODE, encoding="utf-8")
    monkeypatch.setenv("GEMINI_FREE", "secret-gemini")
    return OpenCodeLocalAgentDriver(OpenCodeDriverConfig(
        command=(sys.executable, str(script)), runtime_root=tmp_path / "runtime",
        model="opencode/muse-ember-1.1-free", timeout_seconds=15, **overrides,
    ))


def _run(driver: OpenCodeLocalAgentDriver, text: str = "字幕", **kwargs):
    return driver.run([{"role": "user", "content": text}], task="correction", **kwargs)


def _seen(driver: OpenCodeLocalAgentDriver, text: str = "字幕", **kwargs) -> dict:
    return json.loads(_run(driver, text, **kwargs).content)


def test_the_probe_reports_what_the_driver_can_promise(tmp_path, monkeypatch) -> None:
    probe = _driver(tmp_path, monkeypatch).probe()

    assert probe.available and probe.version == "opencode v2.3.2"
    assert probe.no_user_config and probe.no_user_rules and probe.no_persisted_session
    assert probe.can_restrict_tools and probe.structured_events and probe.supports_mcp_config
    assert not probe.has_web_search and not probe.supports_session_reuse


def test_the_prompt_rides_stdin_and_the_level_is_a_model_variant(tmp_path, monkeypatch) -> None:
    seen = _seen(_driver(tmp_path, monkeypatch), reasoning_effort="low")

    assert seen["args"][:4] == ["run", "--standalone", "--format", "json"]
    assert seen["args"][seen["args"].index("--model") + 1] == "opencode/muse-ember-1.1-free#low"
    assert "字幕" in seen["payload"]
    assert not any("字幕" in arg for arg in seen["args"])


def test_a_call_reads_nothing_of_the_users_and_leaves_no_home_behind(tmp_path, monkeypatch) -> None:
    env = _seen(_driver(tmp_path, monkeypatch))["env"]

    homes = {env[f"XDG_{name}_HOME"] for name in ("CONFIG", "DATA", "STATE", "CACHE")}
    assert len(homes) == 4
    assert all(OPENCODE_HOME_DIRNAME in Path(item).parts for item in homes)
    assert all(Path(item).is_relative_to(tmp_path / "runtime") for item in homes)
    assert env["OPENCODE_DISABLE_CLAUDE_CODE"] == env["OPENCODE_DISABLE_PROJECT_CONFIG"] == "1"
    assert "GEMINI_FREE" not in env
    assert not list((tmp_path / "runtime").rglob(OPENCODE_HOME_DIRNAME))


def test_the_home_goes_after_a_failure_too_and_stays_when_asked(tmp_path, monkeypatch) -> None:
    with pytest.raises(LocalAgentError):
        _run(_driver(tmp_path, monkeypatch), "FAIL:provider.internal/500")
    assert not list((tmp_path / "runtime").rglob(OPENCODE_HOME_DIRNAME))

    _run(_driver(tmp_path, monkeypatch, keep_episodes=True))
    assert list((tmp_path / "runtime").rglob(OPENCODE_HOME_DIRNAME))


def test_without_the_harness_server_read_is_the_one_tool(tmp_path, monkeypatch) -> None:
    config = _seen(_driver(tmp_path, monkeypatch))["config"]

    (agent,) = config["agents"].values()
    assert agent["permissions"] == [
        {"action": "*", "resource": "*", "effect": "deny"},
        {"action": "read", "resource": "input/*", "effect": "allow"},
    ]
    assert "mcp" not in config
    # Compaction would swap the task's text for a summary.
    assert config["compaction"] == {"auto": False}


def test_a_tool_session_offers_the_harness_tools_by_name(tmp_path, monkeypatch) -> None:
    server = {"command": "python", "args": ["-m", "x"], "env": {"FINESUB_MCP_SESSION": "s"},
              "tools": ["next_task", "submit"], "opening": "inline"}
    config = _seen(_driver(tmp_path, monkeypatch), mcp_server=server)["config"]

    (agent,) = config["agents"].values()
    assert [rule["action"] for rule in agent["permissions"]] == [
        "*", "read", "finesub_next_task", "finesub_submit",
    ]
    assert config["mcp"]["servers"]["finesub"] == {
        "type": "local", "command": ["python", "-m", "x"],
        "environment": {"FINESUB_MCP_SESSION": "s"}, "codemode": False,
    }


def test_the_answer_is_the_last_step_and_usage_is_the_sum_of_all(tmp_path, monkeypatch) -> None:
    result = _run(_driver(tmp_path, monkeypatch))

    assert "let me look" not in result.content
    assert result.usage == {
        "input_tokens": 200, "output_tokens": 24, "reasoning_output_tokens": 10,
        "cache_read_input_tokens": 80, "cache_creation_input_tokens": 4,
        "source": "opencode_step_events",
    }


def test_a_tool_outside_the_entitlement_that_ran_fails_the_call(tmp_path, monkeypatch) -> None:
    with pytest.raises(LocalAgentPolicyViolationError, match="shell"):
        _run(_driver(tmp_path, monkeypatch), "SHELL")


def test_a_refused_tool_call_is_only_a_row(tmp_path) -> None:
    raw = tmp_path / "raw.jsonl"
    raw.write_text("\n".join(json.dumps(event) for event in (
        {"type": "step_start", "part": {}},
        {"type": "tool_use", "part": {"tool": "shell", "state": {
            "status": "error", "error": "No tool named shell is currently available"}}},
        {"type": "tool_use", "part": {"tool": "finesub_submit", "state": {"status": "completed"}}},
        {"type": "step_finish", "part": {"reason": "stop", "tokens": {}}},
    )), encoding="utf-8")

    rows, _usage, violations, _content = _normalize_opencode_events(
        raw, max_bytes=10_000, extra_entitled=frozenset({"submit"})
    )

    assert violations == []
    assert [row["tool"] for row in rows if "tool" in row] == ["shell", "submit"]


def test_a_stream_that_stops_inside_a_step_is_not_an_answer(tmp_path) -> None:
    raw = tmp_path / "raw.jsonl"
    raw.write_text(json.dumps({"type": "text", "part": {"text": "half"}}), encoding="utf-8")

    _rows, usage, violations, _content = _normalize_opencode_events(raw, max_bytes=10_000)

    assert violations and usage == {}


def test_an_empty_answer_fails_the_call(tmp_path, monkeypatch) -> None:
    with pytest.raises(LocalAgentError):
        _run(_driver(tmp_path, monkeypatch), "EMPTY")


def test_a_reply_cut_at_the_output_limit_is_not_handed_back_as_its_tail(tmp_path, monkeypatch) -> None:
    with pytest.raises(LocalAgentTransientError, match="output limit"):
        _run(_driver(tmp_path, monkeypatch), "CUT")


def test_a_tool_session_may_be_cut_its_answer_went_through_submit(tmp_path, monkeypatch) -> None:
    server = {"command": "python", "args": ["-m", "x"], "env": {}, "tools": ["submit"], "opening": "inline"}

    assert _run(_driver(tmp_path, monkeypatch), "CUT", mcp_server=server).content == "TAIL"


@pytest.mark.parametrize(("kind", "expected"), [
    ("provider.free-limit/429", LocalAgentQuotaError),
    ("provider.quota/402", LocalAgentQuotaError),
    ("provider.auth/401", LocalAgentUnavailableError),
    ("provider.no-route/0", LocalAgentUnavailableError),
    ("provider.invalid-request/400", LocalAgentPolicyViolationError),
    ("provider.rate-limit/429", LocalAgentTransientError),
    ("provider.internal/503", LocalAgentTransientError),
    ("output-limit/0", LocalAgentTransientError),  # still cut after OpenCode's own two continuations
])
def test_a_failure_is_read_off_its_type(tmp_path, monkeypatch, kind, expected) -> None:
    with pytest.raises(LocalAgentError) as caught:
        _run(_driver(tmp_path, monkeypatch), f"FAIL:{kind}")

    assert type(caught.value) is expected
    assert "the vendor's words" in str(caught.value)


def test_a_cli_without_the_flags_says_to_update_it(tmp_path, monkeypatch) -> None:
    with pytest.raises(LocalAgentUnavailableError, match="update"):
        _run(_driver(tmp_path, monkeypatch), "FLAG")


def test_no_shipped_group_reaches_the_free_line() -> None:
    from finesub.llm.routing.model_routes import default_model_routes

    routes = default_model_routes()
    target = "local-opencode-muse-ember-1_1-free"
    assert target in routes.targets
    assert [name for name, group in routes.model_groups.items()
            if target in group.target_ids and name != f"target:{target}"] == []
