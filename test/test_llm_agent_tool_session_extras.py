"""Tool-session extras: premature-stop retry, the audit bundle, proxied web
tools and the Codex per-invocation declaration."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from finesub.llm.agent import agent_mcp_server, agent_validators
from finesub.llm.agent.agent_mcp_server import TOOL_NAMES, WEB_TOOL_NAMES, HarnessToolServer
from finesub.llm.agent.agent_paths import evidence_locator, resolve_agent_episode_location
from finesub.llm.agent.agent_task_runtime import AgentTaskRuntime, AgentTaskSpec, ValidationResult
from finesub.llm.agent.local_agent import (
    CodexDriverConfig,
    CodexLocalAgentDriver,
    DriverProbe,
    _codex_mcp_server_override,
    _normalize_events,
)
from finesub.llm.client import AGENT_PREMATURE_STOP_RETRIES, RoleClient
from finesub.llm.rate_limit import ModelRateLimiter
from finesub.llm.routing.config import LLMRole, role_config_for
from finesub.llm.routing.execution_policy import ExecutionSettings
from finesub.llm.routing.model_router import ModelRouter
from finesub.llm.routing.model_routes import load_model_routes

from .test_llm_agent_tool_session import _ToolUsingFakeDriver, _call


@pytest.fixture(autouse=True)
def _register_reject_bad(monkeypatch):
    def build(_manifest):
        def validate(candidate, _m):
            if candidate == "bad":
                return ValidationResult.repairable("say good, not bad")
            return ValidationResult.accepted(candidate)

        return validate

    monkeypatch.setitem(agent_validators.VALIDATOR_BUILDERS, "test-reject-bad", build)


def _client(driver, tmp_path, *, target="local-claude-sonnet"):
    routes = load_model_routes(
        user_config={"model_groups": {"research-default": {"targets": [target]}}}
    )
    settings = ExecutionSettings(policy_id="agent-text-preferred")
    return RoleClient(
        router=ModelRouter(routes, policy_id=settings.policy_id),
        execution_settings=settings,
        role_configs={LLMRole.GENERAL_CAPABLE: role_config_for("research", "quality", routes=routes)},
        local_agent_driver=driver,
        rate_limiter=ModelRateLimiter(enabled=False),
        agent_assignment_root=tmp_path / "assignments",
    )


def _no_api(monkeypatch) -> None:
    monkeypatch.setattr(
        "finesub.llm.llm_runtime.chat_complete",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("API must not run")),
    )


MESSAGES = [
    {"role": "system", "content": "RULES: answer good"},
    {"role": "user", "content": "fix this window"},
]


def test_a_premature_stop_gets_one_fresh_session_on_the_same_worker(tmp_path, monkeypatch) -> None:
    _no_api(monkeypatch)
    sessions: list[str] = []

    def agent(server):
        sessions.append(server.session_id)
        task = _call(server, 1, "next_task")
        if len(sessions) == 1:
            return  # left without submitting
        for index, block in enumerate(task["required_blocks"]):
            _call(server, 10 + index, "read_context", ref=block["ref"])
        _call(server, 20, "submit", payload="good")

    driver = _ToolUsingFakeDriver(agent)
    driver.final_text = "bad"  # what it left is not a passing answer
    client = _client(driver, tmp_path)

    result = client.complete(
        LLMRole.GENERAL_CAPABLE, MESSAGES, validator_spec={"id": "test-reject-bad", "params": {}}
    )

    assert result.content == "good"
    assert len(driver.calls) == 2 == AGENT_PREMATURE_STOP_RETRIES + 1
    assert len(set(sessions)) == 2
    # Both workers were "worker-1": the second claim renewed the same lease.
    assert all(s.worker_id == "worker-1" for s in driver.servers)
    assert result.execution_attempts[0]["premature_stop"] is True


class _RetriedPastDriver(_ToolUsingFakeDriver):
    """Each start reports its own capsule; the first carries a start it retried past.

    That is dsh's shape when it refused the catalog's level: the driver ran the
    call again without one and hands back the refused start in `prior_attempts`.
    """

    def run(self, messages, **kwargs):
        result = super().run(messages, **kwargs)
        n = len(self.calls)
        result.execution_attempt = {"backend": "local_agent", "capsule_id": f"cap-{n}"}
        result.prior_attempts = ({"backend": "local_agent", "capsule_id": "refused"},) if n == 1 else ()
        return result


def test_a_premature_stop_keeps_the_start_its_driver_retried_past(tmp_path, monkeypatch) -> None:
    """Refused level -> rerun without it, no submit -> a fresh session that submits."""

    _no_api(monkeypatch)

    def agent(server):
        task = _call(server, 1, "next_task")
        if len(driver.calls) == 1:
            return
        for index, block in enumerate(task["required_blocks"]):
            _call(server, 10 + index, "read_context", ref=block["ref"])
        _call(server, 20, "submit", payload="good")

    driver = _RetriedPastDriver(agent)
    driver.final_text = "bad"  # what it left is not a passing answer
    result = _client(driver, tmp_path).complete(
        LLMRole.GENERAL_CAPABLE, MESSAGES, validator_spec={"id": "test-reject-bad", "params": {}}
    )

    attempts = result.execution_attempts
    assert [a["capsule_id"] for a in attempts] == ["refused", "cap-1", "cap-2"]
    # Only the start that ran the model and left without a submit is a premature stop.
    assert [bool(a.get("premature_stop")) for a in attempts] == [False, True, False]


def test_a_driver_error_after_the_accept_keeps_every_start_it_carried(tmp_path, monkeypatch) -> None:
    from finesub.llm.agent.local_agent import LocalAgentError

    class _FailsAfterSubmit(_ToolUsingFakeDriver):
        def run(self, messages, **kwargs):
            super().run(messages, **kwargs)
            error = LocalAgentError("stray tool after the submit")
            error._harness_execution_attempts = [
                {"backend": "local_agent", "capsule_id": "refused"},
                {"backend": "local_agent", "capsule_id": "rerun"},
            ]
            raise error

    _no_api(monkeypatch)

    def agent(server):
        task = _call(server, 1, "next_task")
        for index, block in enumerate(task["required_blocks"]):
            _call(server, 10 + index, "read_context", ref=block["ref"])
        _call(server, 20, "submit", payload="good")

    result = _client(_FailsAfterSubmit(agent), tmp_path).complete(
        LLMRole.GENERAL_CAPABLE, MESSAGES, validator_spec={"id": "test-reject-bad", "params": {}}
    )
    assert result.content == "good"
    assert [a["capsule_id"] for a in result.execution_attempts] == ["refused", "rerun"]


def test_two_premature_stops_fail_the_call(tmp_path, monkeypatch) -> None:
    _no_api(monkeypatch)
    driver = _ToolUsingFakeDriver(lambda server: _call(server, 1, "next_task"))
    driver.final_text = "bad"  # what it left is not a passing answer
    client = _client(driver, tmp_path)

    with pytest.raises(Exception) as excinfo:
        client.complete(LLMRole.GENERAL_CAPABLE, MESSAGES, validator_spec={"id": "test-reject-bad", "params": {}})
    assert "without an accepted submit" in str(excinfo.value)
    assert len(driver.calls) == AGENT_PREMATURE_STOP_RETRIES + 1


class _TextLeavingDriver(_ToolUsingFakeDriver):
    """A CLI whose final chat text is set per session: the answer it wrote instead of calling submit."""

    def __init__(self, script, texts) -> None:
        super().__init__(script)
        self.texts = list(texts)

    def run(self, messages, **kwargs):
        result = super().run(messages, **kwargs)
        result.content = self.texts[len(self.calls) - 1]
        return result


def _read_blocks_and_leave(server) -> None:
    task = _call(server, 1, "next_task")
    for index, block in enumerate(task["required_blocks"]):
        _call(server, 10 + index, "read_context", ref=block["ref"])


def test_a_session_that_leaves_a_passing_answer_as_text_delivers_it(tmp_path, monkeypatch) -> None:
    """Claude Code's Sonnet wrote its whole answer as the final message and never called submit: an answer
    that passes as a submit would is the session's answer, with no second CLI."""

    _no_api(monkeypatch)
    warnings: list[str] = []
    monkeypatch.setattr(
        "finesub.llm.client.current_reporter",
        lambda: SimpleNamespace(warning=lambda code, message: warnings.append(code)),
    )
    driver = _TextLeavingDriver(_read_blocks_and_leave, ["good"])
    client = _client(driver, tmp_path)

    result = client.complete(
        LLMRole.GENERAL_CAPABLE, MESSAGES, validator_spec={"id": "test-reject-bad", "params": {}}
    )

    assert result.content == "good"
    assert len(driver.calls) == 1
    assert warnings == ["agent-session-text"]


def test_under_the_no_op_validator_the_text_is_the_answer(tmp_path, monkeypatch) -> None:
    """The preparation task's case: no runtime validator, so any submit would have passed and so does the
    text; the caller's own parse is the check."""

    _no_api(monkeypatch)
    driver = _TextLeavingDriver(_read_blocks_and_leave, ["<context_pack>{}</context_pack>"])

    result = _client(driver, tmp_path).complete(LLMRole.GENERAL_CAPABLE, MESSAGES)

    assert result.content == "<context_pack>{}</context_pack>"
    assert len(driver.calls) == 1


def test_a_failing_text_answer_changes_nothing_and_is_a_premature_stop(tmp_path, monkeypatch) -> None:
    """The text is judged, not submitted: a rejection spends no repair and keeps no draft, and the session
    is asked again as any premature stop is."""

    _no_api(monkeypatch)
    seen: list[dict] = []

    def agent(server):
        _read_blocks_and_leave(server)
        record = server.runtime.task_record(assignment_id=server.assignment_id, task_id="call")
        seen.append(record)
        if len(seen) == 2:
            _call(server, 20, "submit", payload="good")

    driver = _TextLeavingDriver(agent, ["bad", "submitted"])
    client = _client(driver, tmp_path)

    result = client.complete(
        LLMRole.GENERAL_CAPABLE, MESSAGES, validator_spec={"id": "test-reject-bad", "params": {}},
        max_repair_attempts=3,
    )

    assert result.content == "good"
    assert len(driver.calls) == 2
    # What the second session found: the first one's text left no trace on the task.
    assert seen[1]["last_candidate"] is None
    assert seen[1]["repair_rounds_remaining"] == seen[0]["repair_rounds_remaining"]
    assert seen[1]["validation_errors"] == []
    assert result.execution_attempts[0]["premature_stop"] is True
    assert result.execution_attempts[0]["final_text_tail"] == "bad"


class _ResumingDriver(_TextLeavingDriver):
    """A CLI that keeps its tool sessions as conversations (Claude Code): every session reports a handle."""

    resumes_tool_sessions = True

    def run(self, messages, **kwargs):
        result = super().run(messages, **kwargs)
        result.conversation_handle = "conv-1"
        return result


def test_a_premature_stop_is_asked_again_in_the_same_conversation(tmp_path, monkeypatch) -> None:
    """On a driver that resumes tool sessions, the session runs as a kept conversation and a stop without
    a submit is followed up in it: only the follow-up is sent, with what the text failed, and what the
    session read still counts."""

    _no_api(monkeypatch)
    owed: list = []

    def agent(server):
        if not owed:
            _read_blocks_and_leave(server)
            owed.append("left")
            return
        owed.append(_call(server, 30, "pull_status")["owed_blocks"])
        _call(server, 31, "submit", payload="good")

    driver = _ResumingDriver(agent, ["bad", "submitted"])
    result = _client(driver, tmp_path).complete(
        LLMRole.GENERAL_CAPABLE, MESSAGES, validator_spec={"id": "test-reject-bad", "params": {}}
    )

    assert result.content == "good"
    assert owed == ["left", []]
    (first_messages, first), (second_messages, second) = driver.calls
    assert first["session_scope"] == second["session_scope"] == "assignment"
    assert first["conversation_key"] == second["conversation_key"] == "tool-session"
    assert "conversation_handle" not in first
    assert second["conversation_handle"] == "conv-1" and second["continuation"] is True
    (followup,) = second_messages
    assert followup["content"].startswith("Your previous turn ended without a call to `submit`")
    assert "did not pass" in followup["content"]
    assert "<previous_chat_text>" not in followup["content"]  # the conversation already holds it
    assert result.execution_attempts[0]["premature_stop"] is True


def test_a_fresh_session_carries_no_chat_text_past_the_opening_limit(tmp_path, monkeypatch) -> None:
    """Without resume the follow-up rides the fresh opening; a last text that would push the two past the
    driver's opening limit is left out, and what it failed still goes."""

    from finesub.llm.agent.channels import ChannelLimits
    from finesub.llm.client import _session_followup

    verdict = {"validation_errors": ["the answer is bad"]}
    roomy = _session_followup("x" * 50, verdict, resumed=False, opening="OPEN", limits=ChannelLimits())
    tight = _session_followup(
        "x" * 5000, verdict, resumed=False, opening="OPEN",
        limits=ChannelLimits(opening_max_chars=1500, opening_unit="chars"),
    )
    assert roomy.startswith("OPEN\n\n") and "<previous_chat_text>" in roomy
    assert tight.startswith("OPEN\n\n") and "<previous_chat_text>" not in tight
    assert "- the answer is bad" in tight


PATCH_INSTRUCTION = "PATCH ROUND: row 2 is wrong; send only <patch>"
WHOLE_INSTRUCTION = "WHOLE ROUND: rows 1-3 are wrong; send the whole answer again"


@pytest.fixture
def _patchable(monkeypatch):
    """A validator whose rejection of "almost" asks for a patch (small errors, as `correction_patch.repair_base`
    gives a base) and whose merge lays "<patch>" over that draft into "good"; "wrong" is rejected with an
    instruction that wants the whole answer again (a judge's whole repair, a proofread repair)."""

    from finesub.llm.agent.agent_task_runtime import PatchOutcome

    def build(_manifest):
        def validate(candidate, _m):
            if candidate == "almost":
                return ValidationResult.repairable(
                    "row 2 is wrong", metadata={"repair_instruction": PATCH_INSTRUCTION, "patch_repair": True})
            if candidate == "wrong":
                return ValidationResult.repairable("rows 1-3 are wrong", metadata={"repair_instruction": WHOLE_INSTRUCTION})
            if candidate == "good":
                return ValidationResult.accepted(candidate)
            return ValidationResult.repairable("say good, not bad")

        return validate

    def merge(candidate, draft, _manifest):
        if candidate != "<patch>":
            return PatchOutcome()
        if draft != "almost":
            return PatchOutcome(errors=("no draft to lay the patch over",), spends_repair=False)
        return PatchOutcome(text="good")

    monkeypatch.setitem(agent_validators.VALIDATOR_BUILDERS, "test-reject-bad", build)
    monkeypatch.setitem(agent_validators.VALIDATOR_MERGES, "test-reject-bad", merge)


def test_a_text_with_small_errors_opens_the_patch_round_in_the_same_conversation(
    tmp_path, monkeypatch, _patchable
) -> None:
    """Owner 2026-12-06: a text a patch can fix is a submitted answer that was rejected -- repair round 1, kept as
    the draft -- and the resumed conversation is handed what that rejected submit returned, the patch
    instruction alone (it lists the errors)."""

    _no_api(monkeypatch)
    seen: list[dict] = []

    def agent(server):
        if not seen:
            _read_blocks_and_leave(server)
            seen.append(server.runtime.task_record(assignment_id=server.assignment_id, task_id="call"))
            return
        seen.append(server.runtime.task_record(assignment_id=server.assignment_id, task_id="call"))
        assert _call(server, 31, "submit", payload="<patch>")["status"] == "accepted"

    driver = _ResumingDriver(agent, ["almost", "submitted"])
    result = _client(driver, tmp_path).complete(
        LLMRole.GENERAL_CAPABLE, MESSAGES, validator_spec={"id": "test-reject-bad", "params": {}},
        max_repair_attempts=3,
    )

    assert result.content == "good"
    assert len(driver.calls) == 2
    before, after = seen
    assert before["last_candidate"] is None and after["last_candidate"] == "almost"
    assert after["status"] == "repairing" and after["repair_attempts"] == 1
    (followup,) = driver.calls[1][0]
    assert driver.calls[1][1]["conversation_handle"] == "conv-1"
    assert f"<repair_instruction>\n{PATCH_INSTRUCTION}\n</repair_instruction>" in followup["content"]
    assert "row 2 is wrong" not in followup["content"].replace(PATCH_INSTRUCTION, "")
    assert "<previous_chat_text>" not in followup["content"]
    assert result.execution_attempts[0]["session_text_rejected"] is True


def test_a_text_with_small_errors_opens_the_patch_round_in_a_new_session(tmp_path, monkeypatch, _patchable) -> None:
    """Without resume the new session is shown the text, so the text stays the draft its patch lays over even
    though the reset starts a new context: the blocks are owed again, the draft is not."""

    _no_api(monkeypatch)
    owed: list = []

    def agent(server):
        _read_blocks_and_leave(server)
        if len(driver.calls) == 2:
            owed.append(_call(server, 30, "pull_status")["owed_blocks"])
            assert _call(server, 31, "submit", payload="<patch>")["status"] == "accepted"

    driver = _TextLeavingDriver(agent, ["almost", "submitted"])
    result = _client(driver, tmp_path).complete(
        LLMRole.GENERAL_CAPABLE, MESSAGES, validator_spec={"id": "test-reject-bad", "params": {}},
        max_repair_attempts=3,
    )

    assert result.content == "good" and owed == [[]]
    (opening,) = driver.calls[1][0]
    assert "<previous_chat_text>\nalmost\n</previous_chat_text>" in opening["content"]
    assert PATCH_INSTRUCTION in opening["content"]


def test_the_text_patch_round_spends_no_premature_stop_retry(tmp_path, monkeypatch, _patchable) -> None:
    """A premature stop (text past patching), then a text with small errors: the patch round is a third start."""

    _no_api(monkeypatch)

    def agent(server):
        _read_blocks_and_leave(server)
        if len(driver.calls) == 3:
            assert _call(server, 31, "submit", payload="<patch>")["status"] == "accepted"

    driver = _TextLeavingDriver(agent, ["bad", "almost", "submitted"])
    result = _client(driver, tmp_path).complete(
        LLMRole.GENERAL_CAPABLE, MESSAGES, validator_spec={"id": "test-reject-bad", "params": {}},
        max_repair_attempts=3,
    )

    assert result.content == "good" and len(driver.calls) == 3
    assert "did not pass" in driver.calls[1][0][0]["content"]
    assert PATCH_INSTRUCTION in driver.calls[2][0][0]["content"]


def test_a_session_that_leaves_its_text_patch_round_has_left_its_repair(tmp_path, monkeypatch, _patchable) -> None:
    """As after a rejected submit: the session that ends again without a submit is not asked again, and the text
    is the rejected answer the call reports, its repair chain spent; the round it opened was not answered, so the
    rounds used are what one rejected submit reports (`_submit_budget`)."""

    _no_api(monkeypatch)
    driver = _TextLeavingDriver(_read_blocks_and_leave, ["almost", "almost again"])
    tool_session = RoleClient._run_agent_tool_session

    def run(self, *args, **kwargs):
        outcome = tool_session(self, *args, **kwargs)
        ran.append(outcome)
        return outcome

    ran: list = []
    monkeypatch.setattr(RoleClient, "_run_agent_tool_session", run)
    client = _client(driver, tmp_path)
    try:
        client.complete(LLMRole.GENERAL_CAPABLE, MESSAGES, validator_spec={"id": "test-reject-bad", "params": {}},
                        max_repair_attempts=3)
    except Exception:  # noqa: BLE001 -- how the call reports a spent chain is the caller's; the session's is below
        pass
    assert len(driver.calls) == 2
    result, _attempts, _blocked, repairs_used, exhausted = ran[0]
    assert result.content == "almost" and repairs_used == 0 and exhausted is True


def test_without_a_repair_round_left_the_text_is_a_premature_stop(tmp_path, monkeypatch, _patchable) -> None:
    """With no repair budget a rejected submit would be the last word, so the text is asked again as today."""

    _no_api(monkeypatch)

    def agent(server):
        _read_blocks_and_leave(server)
        if len(driver.calls) == 2:
            _call(server, 31, "submit", payload="good")

    driver = _TextLeavingDriver(agent, ["almost", "submitted"])
    result = _client(driver, tmp_path).complete(
        LLMRole.GENERAL_CAPABLE, MESSAGES, validator_spec={"id": "test-reject-bad", "params": {}},
    )
    assert result.content == "good"
    followup = driver.calls[1][0][0]["content"]
    assert "- row 2 is wrong" in followup and "<repair_instruction>" not in followup


def test_a_text_whose_rejection_wants_the_whole_answer_is_a_premature_stop(tmp_path, monkeypatch, _patchable) -> None:
    """Only a rejection that asks for a patch makes the text a rejected answer: one that wants the whole answer
    again (it carries an instruction too) is not a small error, so the text is asked again as a premature stop,
    no repair round spent and no draft kept."""

    _no_api(monkeypatch)
    seen: list[dict] = []

    def agent(server):
        _read_blocks_and_leave(server)
        if len(driver.calls) == 2:
            seen.append(server.runtime.task_record(assignment_id=server.assignment_id, task_id="call"))
            _call(server, 31, "submit", payload="good")

    driver = _ResumingDriver(agent, ["wrong", "submitted"])
    result = _client(driver, tmp_path).complete(
        LLMRole.GENERAL_CAPABLE, MESSAGES, validator_spec={"id": "test-reject-bad", "params": {}},
        max_repair_attempts=3,
    )
    assert result.content == "good"
    (record,) = seen
    assert record["repair_attempts"] == 0 and record["last_candidate"] is None
    followup = driver.calls[1][0][0]["content"]
    assert "- rows 1-3 are wrong" in followup and "<repair_instruction>" not in followup
    assert WHOLE_INSTRUCTION not in followup
    assert "session_text_rejected" not in result.execution_attempts[0]


def _execution_attempts(error: BaseException) -> list:
    """The attempts the harness hung on an error, wherever routing left them."""

    seen: set[int] = set()
    current: BaseException | None = error
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        attempts = getattr(current, "_harness_execution_attempts", None)
        if attempts:
            return list(attempts)
        current = current.__cause__ or current.__context__
    return []


def test_every_no_submit_attempt_is_named_and_keeps_its_text(tmp_path, monkeypatch) -> None:
    """Both attempts of a failed call say premature stop, and carry the CLI's text.

    The last attempt used to be appended as the driver returned it, so the one
    that decided the failure was the only one the record did not mark. And the
    text the CLI left behind was not kept anywhere: a tool session's text is not
    its artifact, and the capsule that staged it is pruned on a clean exit --
    which a no-submit run is. Without it, "never composed an answer" and
    "composed one, never called submit" look identical.
    """

    _no_api(monkeypatch)
    driver = _ToolUsingFakeDriver(lambda server: _call(server, 1, "next_task"))
    driver.final_text = "bad"  # what it left is not a passing answer
    client = _client(driver, tmp_path)

    with pytest.raises(Exception) as excinfo:
        client.complete(LLMRole.GENERAL_CAPABLE, MESSAGES, validator_spec={"id": "test-reject-bad", "params": {}})

    attempts = _execution_attempts(excinfo.value)
    assert len(attempts) == AGENT_PREMATURE_STOP_RETRIES + 1
    assert all(attempt["premature_stop"] is True for attempt in attempts)
    # The fake driver's CLI "says" this on every run; it is what a real one
    # would have left in its final message instead of calling submit.
    assert all(attempt["final_text_tail"] == "bad" for attempt in attempts)
    assert all(attempt["final_text_chars"] == len("bad") for attempt in attempts)


def test_the_no_submit_text_tail_is_bounded() -> None:
    from finesub.llm.agent.agent_session_host import (
        NO_SUBMIT_TEXT_TAIL_CHARS,
        no_submit_attempt,
    )

    attempt = {"backend": "local_agent", "capsule_id": "cap-1"}
    text = "a" * (NO_SUBMIT_TEXT_TAIL_CHARS * 2) + "the end"

    record = no_submit_attempt(attempt, text)

    assert record["final_text_chars"] == len(text)
    assert len(record["final_text_tail"]) == NO_SUBMIT_TEXT_TAIL_CHARS
    # The tail, not the head: how an unsubmitted answer ends is the evidence.
    assert record["final_text_tail"].endswith("the end")
    assert "premature_stop" not in attempt, "the driver's attempt dict is not modified"
    # No text is not an empty tail: the key is simply absent.
    assert "final_text_tail" not in no_submit_attempt(attempt, "")


def test_the_audit_bundle_lands_in_the_capsule(tmp_path, monkeypatch) -> None:
    """What the agent could read, what it submitted and every frame, in one place."""

    _no_api(monkeypatch)
    location = resolve_agent_episode_location(tmp_path / "episodes")
    episode = location.parent / "episode-1"
    episode.mkdir(parents=True)
    locator = evidence_locator(location, "episode-1").as_dict()

    def agent(server):
        task = _call(server, 1, "next_task")
        for index, block in enumerate(task["required_blocks"]):
            _call(server, 10 + index, "read_context", ref=block["ref"])
        _call(server, 20, "submit", payload="bad")
        _call(server, 21, "submit", payload="good")

    class Driver(_ToolUsingFakeDriver):
        def run(self, messages, **kwargs):
            result = super().run(messages, **kwargs)
            result.execution_attempt["evidence_locator"] = locator
            # The server logs frames only when spawned by a CLI; stand in.
            Path(kwargs["mcp_server"]["env"]["FINESUB_MCP_LOG"]).write_text(
                '{"dir": "in", "frame": "{}"}\n', encoding="utf-8"
            )
            return result

    driver = Driver(agent)
    client = _client(driver, tmp_path)
    result = client.complete(
        LLMRole.GENERAL_CAPABLE,
        MESSAGES,
        validator_spec={"id": "test-reject-bad", "params": {}},
        max_repair_attempts=3,
    )

    assert result.content == "good"
    audit = episode / "audit"
    manifest = json.loads((audit / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["validator_id"] == "test-reject-bad"
    assert (audit / "blocks" / "protocol.md").read_text(encoding="utf-8").strip() == "RULES: answer good"
    assert (audit / "blocks" / "payload.md").read_text(encoding="utf-8").strip() == "fix this window"
    outcome = json.loads((audit / "outcome.json").read_text(encoding="utf-8"))
    assert outcome["accepted"] is True
    assert outcome["task"]["last_candidate"] == "bad"
    assert outcome["ledger"]["owed_blocks"] == []
    assert (audit / "artifact.txt").read_text(encoding="utf-8") == "good"
    assert (audit / "mcp-frames.jsonl").exists()
    # The assignment root itself is gone; the bundle is the record.
    assert not any((tmp_path / "assignments").iterdir())


def test_web_tools_are_offered_only_to_a_local_retrieval_task(tmp_path) -> None:
    def runtime(mode):
        return AgentTaskRuntime.start_assignment(
            tmp_path / mode,
            assignment_id="assignment-1",
            worker_goal="answer",
            tasks=[
                AgentTaskSpec(
                    task_id="call",
                    session_type="correction",
                    input_hash="sha256:in",
                    goal="answer",
                    retrieval_mode=mode,
                )
            ],
        )

    plain = HarnessToolServer(
        runtime("none"),
        assignment_id="assignment-1",
        worker_id="worker-1",
        session_id="s",
        instance_id="plain",
    )
    local = HarnessToolServer(
        runtime("local"),
        assignment_id="assignment-1",
        worker_id="worker-1",
        session_id="s",
        instance_id="local",
    )
    assert [tool["name"] for tool in plain.tool_definitions] == list(TOOL_NAMES)
    assert [tool["name"] for tool in local.tool_definitions] == [*TOOL_NAMES, *WEB_TOOL_NAMES]
    web = {tool["name"]: tool["annotations"] for tool in local.tool_definitions}["web_search"]
    assert web["openWorldHint"] is True and web["destructiveHint"] is False
    # Unknown to the plain server, and a refusal rather than a crash.
    refused = _call(plain, 1, "web_search", query="x")
    assert refused["isError"] is True


def test_a_tool_session_honours_each_retrieval_state(tmp_path, monkeypatch) -> None:
    """`local` retrieves through the harness; `native` uses the CLI's own tool.

    The switch is three states (routing/profiles.py) and used to reach here as
    a boolean, so every truthy value became `local`: `retrieval=native` ran on
    the harness proxy on every agent call, which is the one thing that switch
    says it never does.
    """

    _no_api(monkeypatch)

    def run(retrieval: str):
        offered: list = []

        def agent(server):
            offered.extend(tool["name"] for tool in server.tool_definitions)
            task = _call(server, 1, "next_task")
            for index, block in enumerate(task["required_blocks"]):
                _call(server, 10 + index, "read_context", ref=block["ref"])
            _call(server, 20, "submit", payload="good")

        driver = _ToolUsingFakeDriver(agent)
        client = _client(driver, tmp_path / retrieval, target="local-claude-sonnet")
        result = client.complete(
            LLMRole.GENERAL_CAPABLE,
            MESSAGES,
            retrieval=retrieval,
            validator_spec={"id": "test-reject-bad", "params": {}},
        )
        assert result.content == "good"
        return offered, driver.calls[0][1]

    offered, kwargs = run("local")
    # Harness-executed: the proxy is offered and the CLI's own search stays off.
    assert "web_search" in offered and "web_fetch" in offered
    assert kwargs["native_search"] is False
    assert kwargs["mcp_server"]["tools"] == [*TOOL_NAMES, *WEB_TOOL_NAMES]

    offered, kwargs = run("native")
    # Provider-executed: the driver entitles its own search, and the harness
    # offers no web tool to compete with it.
    assert kwargs["native_search"] is True
    assert "web_search" not in offered and "web_fetch" not in offered
    assert kwargs["mcp_server"]["tools"] == list(TOOL_NAMES)


def test_codex_declares_the_server_as_an_inline_config_override(tmp_path) -> None:
    override = _codex_mcp_server_override(
        {
            "command": "C:/py/python.exe",
            "args": ["-m", "finesub.llm.agent.agent_mcp_server"],
            "env": {"FINESUB_MCP_SESSION": "s1", "bad key": "x"},
            "tools": ["next_task", "submit"],
        }
    )
    assert override.startswith("mcp_servers.finesub = {")
    assert 'command = "C:/py/python.exe"' in override
    assert 'env = {FINESUB_MCP_SESSION = "s1"}' in override
    assert 'enabled_tools = ["next_task", "submit"]' in override
    assert 'default_tools_approval_mode = "auto"' in override

    driver = CodexLocalAgentDriver(CodexDriverConfig(command=("codex",)))
    driver._resolved_command = ("codex",)
    driver._direct_tools_error = ""  # as if this Codex accepted the key
    probe = DriverProbe(available=True, no_user_config=True, no_user_rules=True, supports_mcp_config=True)
    driver._probe = probe  # `_argv` asks `probe()` for the version: without a real Codex it would re-resolve to None
    capsule = SimpleNamespace(root=tmp_path, episode_id="ep")
    argv = driver._argv(capsule, native_search=False, probe=probe, mcp_server={
        "command": "python", "args": [], "env": {}, "tools": ["submit"]
    })
    configs = [argv[i + 1] for i, item in enumerate(argv) if item == "--config"]
    assert any(value.startswith("mcp_servers.finesub = {") for value in configs)
    # The tool-result limit and direct calls ride the same per-invocation channel.
    assert "tool_output_token_limit=200000" in configs
    assert 'features.code_mode.direct_only_tool_namespaces=["mcp__finesub"]' in configs
    assert "--ignore-user-config" in argv
    # A completion offers no FineSub tool, so it needs neither.
    plain = driver._argv(capsule, native_search=False, probe=probe)
    assert not any("direct_only" in value or "tool_output" in value for value in plain)


FAKE_CODEX_FEATURES = r'''
import sys
from pathlib import Path
args = sys.argv[1:]
log = Path(__file__).with_suffix(".log")
log.write_text(log.read_text() + " ".join(args) + "\n" if log.exists() else " ".join(args) + "\n")
if args[:2] == ["features", "list"] and "--config" in args and Path(__file__).with_suffix(".reject").exists():
    sys.stderr.write("Error: failed to load bootstrap configuration\n\nCaused by:\n    data did not match any variant of untagged enum FeatureToml\n    in `features.code_mode`\n")
    raise SystemExit(1)
print("apps  stable  true\nnon_prefixed_mcp_tool_names  under development  " + ("true" if Path(__file__).with_suffix(".unprefixed").exists() else "false"))
'''


def _features_driver(tmp_path, *flags):
    import sys

    script = tmp_path / "fake_codex.py"
    script.write_text(FAKE_CODEX_FEATURES, encoding="utf-8")
    for flag in flags:
        script.with_suffix(flag).write_text("", encoding="utf-8")
    driver = CodexLocalAgentDriver(CodexDriverConfig(command=(sys.executable, str(script))))
    driver._resolved_command = (sys.executable, str(script))
    probe = DriverProbe(available=True, no_user_config=True, no_user_rules=True, supports_mcp_config=True)
    server = {"command": "python", "args": [], "env": {}, "tools": ["submit"]}

    def argv(**kwargs):
        return driver._argv(SimpleNamespace(root=tmp_path, episode_id="ep"), native_search=False,
                            probe=probe, **kwargs)

    return driver, argv, server, script.with_suffix(".log")


def test_codex_rejecting_the_direct_call_key_is_one_clear_error(tmp_path, reported) -> None:
    """A Codex that renamed or dropped the key exits on it: the tool session
    fails naming the setting, checked once per driver, and the feature check
    every call makes still reads its own listing."""

    from finesub.llm.agent.local_agent import LocalAgentUnavailableError

    driver, argv, server, log = _features_driver(tmp_path, ".reject")
    for _ in range(2):
        with pytest.raises(LocalAgentUnavailableError, match="direct_only_tool_namespaces"):
            argv(mcp_server=server)
    checks = [line for line in log.read_text().splitlines() if "--config" in line]
    assert len(checks) == 1
    assert "apps" in argv()  # a completion is untouched
    assert not [w for w in reported.warnings if w.code == "agent-codex-feature-missing"]


def test_codex_warns_when_tool_names_lose_their_prefix(tmp_path, reported) -> None:
    driver, argv, server, _log = _features_driver(tmp_path, ".unprefixed")
    argv(mcp_server=server)
    argv(mcp_server=server)
    assert [w.code for w in reported.warnings].count("agent-codex-tool-prefix") == 1


def test_codex_events_treat_entitled_mcp_calls_as_tool_use(tmp_path) -> None:
    raw = tmp_path / "events.jsonl"
    rows = [
        {"type": "thread.started", "thread_id": "t1"},
        {"type": "item.completed", "item": {"type": "mcp_tool_call", "server": "finesub", "tool": "submit", "status": "completed"}},
        {"type": "item.completed", "item": {"type": "mcp_tool_call", "server": "other", "tool": "submit", "status": "completed"}},
        {"type": "item.completed", "item": {"type": "agent_message", "text": "submitted"}},
        {"type": "turn.completed", "usage": {"input_tokens": 1}},
    ]
    raw.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")

    normalized, _usage, violations, content = _normalize_events(
        raw, native_search=False, max_bytes=1_000_000, extra_entitled=frozenset({"submit"})
    )
    assert content == "submitted"
    assert [row.get("tool") for row in normalized if row.get("event") == "tool_use"] == ["submit", "submit"]
    assert violations == ["target invoked forbidden tool other/submit"]

    _n, _u, plain_violations, _c = _normalize_events(raw, native_search=False, max_bytes=1_000_000)
    assert "target invoked forbidden tool mcp_tool_call" in plain_violations


def test_an_accepted_submit_survives_a_driver_error_after_it(tmp_path, monkeypatch) -> None:
    """agy flips its result to ERROR when the hook denies a stray tool *after*
    the submit; the runtime already holds the artifact, and that is what counts."""

    from finesub.llm.agent.local_agent import LocalAgentPolicyViolationError

    _no_api(monkeypatch)

    def agent(server):
        task = _call(server, 1, "next_task")
        for index, block in enumerate(task["required_blocks"]):
            _call(server, 10 + index, "read_context", ref=block["ref"])
        _call(server, 20, "submit", payload="good")

    class Driver(_ToolUsingFakeDriver):
        def run(self, messages, **kwargs):
            super().run(messages, **kwargs)
            error = LocalAgentPolicyViolationError("tool call denied by pre-tool hook")
            setattr(error, "_harness_execution_attempts", [{"backend": "local_agent", "capsule_id": "cap-x"}])
            raise error

    driver = Driver(agent)
    client = _client(driver, tmp_path)
    result = client.complete(
        LLMRole.GENERAL_CAPABLE, MESSAGES, validator_spec={"id": "test-reject-bad", "params": {}}
    )

    assert result.content == "good"
    assert len(driver.calls) == 1
    assert result.execution_attempts[-1]["capsule_id"] == "cap-x"


def test_a_driver_error_before_any_submit_still_fails_the_call(tmp_path, monkeypatch) -> None:
    from finesub.llm.agent.local_agent import LocalAgentTransientError

    _no_api(monkeypatch)

    class Driver(_ToolUsingFakeDriver):
        def run(self, messages, **kwargs):
            super().run(messages, **kwargs)
            raise LocalAgentTransientError("Eligibility check failed: 500")

    driver = Driver(lambda server: _call(server, 1, "next_task"))
    client = _client(driver, tmp_path)
    with pytest.raises(Exception) as excinfo:
        client.complete(LLMRole.GENERAL_CAPABLE, MESSAGES)
    assert "Eligibility" in str(excinfo.value) or "500" in str(excinfo.value)


def test_a_premature_stop_retires_the_task_so_the_next_session_starts_clean(
    tmp_path, monkeypatch
) -> None:
    """The dead CLI's lease and ledger go with it: the fresh session claims a
    new generation and has to be handed its blocks again (docs §0-3)."""

    _no_api(monkeypatch)
    seen: list[dict] = []

    def agent(server):
        task = _call(server, 1, "next_task")
        seen.append({"lease": server._task["lease_generation"], "blocks": sorted(task["blocks"])})
        if len(seen) == 1:
            return
        _call(server, 20, "submit", payload="good")

    driver = _ToolUsingFakeDriver(agent)
    driver.final_text = "bad"  # what it left is not a passing answer
    client = _client(driver, tmp_path)
    result = client.complete(
        LLMRole.GENERAL_CAPABLE, MESSAGES, validator_spec={"id": "test-reject-bad", "params": {}}
    )

    assert result.content == "good"
    # Same lease, same generation (a transport fault is not a replacement);
    # the context was reset, so the blocks were handed over again.
    assert seen[0]["lease"] == 1 and seen[1]["lease"] == 1
    assert seen[1]["blocks"] == ["payload", "protocol"]
    # Accepted in the end, with no capsule left to audit into: nothing is
    # kept (docs §0-4 -- a root is only held back when a bundle that had
    # somewhere to go could not be written).
    assert list((tmp_path / "assignments").iterdir()) == []


def test_the_driver_is_handed_a_completion_predicate_that_turns_true_on_accept(
    tmp_path, monkeypatch
) -> None:
    _no_api(monkeypatch)

    def agent(server):
        _call(server, 1, "next_task")
        _call(server, 20, "submit", payload="good")

    driver = _ToolUsingFakeDriver(agent)
    driver.hang_after_script = True
    client = _client(driver, tmp_path)
    result = client.complete(
        LLMRole.GENERAL_CAPABLE, MESSAGES, validator_spec={"id": "test-reject-bad", "params": {}}
    )
    assert result.content == "good"
    assert callable(driver.calls[0][1]["completion"])


def test_the_audit_bundle_records_the_state_after_retirement_and_on_errors(
    tmp_path, monkeypatch
) -> None:
    from finesub.llm.agent.agent_paths import evidence_locator, resolve_agent_episode_location
    from finesub.llm.agent.local_agent import LocalAgentTransientError

    _no_api(monkeypatch)
    location = resolve_agent_episode_location(tmp_path / "episodes")
    episode = location.parent / "episode-1"
    episode.mkdir(parents=True)
    locator = evidence_locator(location, "episode-1").as_dict()

    class Driver(_ToolUsingFakeDriver):
        fail = False

        def run(self, messages, **kwargs):
            result = super().run(messages, **kwargs)
            result.execution_attempt["evidence_locator"] = locator
            if self.fail:
                error = LocalAgentTransientError("vendor 500")
                setattr(error, "_harness_execution_attempts", [result.execution_attempt])
                raise error
            return result

    # Exhausted chain: retired, and the bundle says so.
    driver = Driver(lambda server: (_call(server, 1, "next_task"), _call(server, 20, "submit", payload="bad")))
    client = _client(driver, tmp_path)
    client.complete(
        LLMRole.GENERAL_CAPABLE,
        MESSAGES,
        validator_spec={"id": "test-reject-bad", "params": {}},
        max_repair_attempts=1,
    )
    outcome = json.loads((episode / "audit" / "outcome.json").read_text(encoding="utf-8"))
    roots = list((tmp_path / "assignments").iterdir())
    runtime = AgentTaskRuntime(roots[0], validators=agent_validators.runtime_validators("test-reject-bad"))
    final = runtime.task_record(assignment_id=roots[0].name, task_id="call")
    assert outcome["task"] == final
    assert final["status"] == "queued" and final["retirements"] == 1
    assert outcome["conversation"]["resets"][-1]["reason"] == "retired: session ended"

    # Driver error: the bundle is still written, with the error and the
    # retired state.
    for root in roots:
        import shutil
        shutil.rmtree(root)
    shutil.rmtree(episode / "audit")
    driver = Driver(lambda server: _call(server, 1, "next_task"))
    driver.fail = True
    client = _client(driver, tmp_path)
    with pytest.raises(Exception, match="vendor 500"):
        client.complete(LLMRole.GENERAL_CAPABLE, MESSAGES)
    outcome = json.loads((episode / "audit" / "outcome.json").read_text(encoding="utf-8"))
    assert "vendor 500" in outcome["error"]
    assert outcome["task"]["status"] == "queued" and outcome["task"]["retirements"] == 1


def test_a_driver_error_after_next_task_retires_the_lease(tmp_path, monkeypatch) -> None:
    from finesub.llm.agent.local_agent import LocalAgentTransientError

    _no_api(monkeypatch)

    class Driver(_ToolUsingFakeDriver):
        def run(self, messages, **kwargs):
            super().run(messages, **kwargs)
            raise LocalAgentTransientError("vendor 500")

    driver = Driver(lambda server: _call(server, 1, "next_task"))
    client = _client(driver, tmp_path)
    with pytest.raises(Exception, match="vendor 500"):
        client.complete(LLMRole.GENERAL_CAPABLE, MESSAGES)
    roots = list((tmp_path / "assignments").iterdir())
    runtime = AgentTaskRuntime(roots[0])
    record = runtime.task_record(assignment_id=roots[0].name, task_id="call")
    assert record["status"] == "queued" and record["lease_owner"] == ""
    assert record["retirements"] == 1


def test_a_replayed_rpc_id_with_different_arguments_is_refused(tmp_path) -> None:
    from .test_llm_agent_tool_session import _runtime, _server

    runtime = _runtime(tmp_path)
    server = _server(runtime)
    _call(server, 1, "next_task")
    first = _call(server, 10, "submit", payload="bad")
    assert first["status"] == "repairable"
    refused = _call(server, 10, "submit", payload="good")
    assert refused["isError"] is True and "already used" in refused["content"][0]["text"]
    assert runtime.task_record(assignment_id="assignment-1", task_id="call")["status"] == "repairing"


def test_an_exhausted_session_leaves_the_task_retired_not_leased(tmp_path, monkeypatch) -> None:
    _no_api(monkeypatch)

    def agent(server):
        _call(server, 1, "next_task")
        _call(server, 20, "submit", payload="bad")

    driver = _ToolUsingFakeDriver(agent)
    client = _client(driver, tmp_path)
    result = client.complete(
        LLMRole.GENERAL_CAPABLE,
        MESSAGES,
        validator_spec={"id": "test-reject-bad", "params": {}},
        max_repair_attempts=1,
    )

    assert result.repair_exhausted is True
    roots = list((tmp_path / "assignments").iterdir())
    runtime = AgentTaskRuntime(roots[0], validators=agent_validators.runtime_validators("test-reject-bad"))
    record = runtime.task_record(assignment_id=roots[0].name, task_id="call")
    assert record["status"] == "queued" and record["lease_owner"] == ""
    assert record["retirements"] == 1


def test_a_media_call_runs_as_a_capsule_session_on_the_same_driver(tmp_path, monkeypatch) -> None:
    """The tool protocol is text-only, so a media call takes the capsule
    transport instead of failing the candidate (docs/llm_local_agent.md
    §12.1, second revision 2026-08-22)."""

    from finesub.llm.media_upload import UploadedFileRef

    _no_api(monkeypatch)
    calls: list = []

    class CapsuleDriver(_ToolUsingFakeDriver):
        def run(self, messages, **kwargs):
            calls.append(kwargs)
            return SimpleNamespace(
                content="sub|1|ok",
                reported_model="gemini-3.7-flash",
                execution_attempt={"backend": "local_agent", "capsule_id": "cap-m"},
                episode_id="cap-m",
                conversation_handle="",
                turn_identity="",
                normalized_events=(),
                usage={"input_tokens": 1, "output_tokens": 1, "total_tokens": 2},
            )

    driver = CapsuleDriver(lambda server: None)
    client = _client(driver, tmp_path, target="local-agy-gemini-3_8-flash")
    clip = tmp_path / "clip.ogg"
    clip.write_bytes(b"ogg")
    ref = UploadedFileRef(
        file_id="", filename="clip.ogg", mime_type="audio/ogg",
        local_path=str(clip), duration_seconds=1.0,
    )

    result = client.complete(
        LLMRole.GENERAL_CAPABLE, [{"role": "user", "content": "hi"}], file_ref=ref
    )
    assert result.content == "sub|1|ok"
    assert result.route_decision["candidates"][0]["agent_transport"] == "capsule"
    assert calls and "mcp_server" not in calls[0]


def test_the_audit_bundle_survives_a_tool_served_block(tmp_path) -> None:
    """A required block whose ref names a tool, not an artifact.

    `kb_index` is fetched through its own tool and carries that tool's name as
    its ref; its identity is the declared digest. Reading it as a stored
    artifact raised, and the bundle is written all-or-nothing -- so every
    knowledge-bound call silently lost its audit and kept its runtime root.
    """

    from finesub.llm.agent.agent_session_host import write_audit_bundle

    location = resolve_agent_episode_location(tmp_path / "episodes")
    episode = location.parent / "episode-1"
    episode.mkdir(parents=True)
    root = tmp_path / "assignments" / "call-1"
    runtime = AgentTaskRuntime.start_assignment(
        root,
        assignment_id="call-1",
        worker_goal="answer",
        tasks=[
            AgentTaskSpec(
                task_id="call",
                session_type="correction",
                input_hash="sha256:in",
                goal="answer",
                required_blocks=(
                    {"kind": "protocol", "digest": "@protocol"},
                    {"kind": "kb_index", "ref": "kb_index", "digest": "a" * 64},
                ),
            )
        ],
        protocol_documents={"correction": "RULES: answer good"},
    )
    result = SimpleNamespace(
        execution_attempt={
            "evidence_locator": evidence_locator(location, "episode-1").as_dict()
        }
    )

    written = write_audit_bundle(
        runtime,
        result=result,
        root=root,
        assignment_id="call-1",
        worker_id="worker-1",
        record=runtime.task_record(assignment_id="call-1", task_id="call"),
        accepted_text="good",
    )

    assert written is True
    blocks = episode / "audit" / "blocks"
    assert (blocks / "protocol.md").read_text(encoding="utf-8").strip() == "RULES: answer good"
    # No body to copy, so the declaration is what the bundle keeps. (`tool` is
    # the runtime's default; the server rewrites it to `kb_index` in the reply
    # the agent actually sees.)
    declared = json.loads((blocks / "kb_index.json").read_text(encoding="utf-8"))
    assert declared["kind"] == "kb_index"
    assert declared["ref"] == "kb_index"
    assert declared["digest"] == "a" * 64


def test_a_broken_retrieval_ledger_does_not_fail_an_accepted_call(
    tmp_path, monkeypatch
) -> None:
    """Provenance is evidence, not the answer (the audit bundle's rule).

    Folding the proxied searches in must not turn a call the runtime already
    accepted into a failure because its ledger could not be read.
    """

    from finesub.llm.agent.agent_task_runtime import AgentTaskRuntimeError

    _no_api(monkeypatch)

    def boom(self, **_kwargs):
        raise AgentTaskRuntimeError("ledger unreadable")

    monkeypatch.setattr(AgentTaskRuntime, "retrieval_search_events", boom)

    def agent(server):
        task = _call(server, 1, "next_task")
        for index, block in enumerate(task["required_blocks"]):
            _call(server, 10 + index, "read_context", ref=block["ref"])
        _call(server, 20, "submit", payload="good")

    client = _client(_ToolUsingFakeDriver(agent), tmp_path)
    result = client.complete(
        LLMRole.GENERAL_CAPABLE,
        MESSAGES,
        retrieval="local",
        validator_spec={"id": "test-reject-bad", "params": {}},
    )

    assert result.content == "good"


def _as_a_broken_cli_would_write(text: str) -> str:
    return "".join(
        character if ord(character) < 128 else f"\\u{ord(character):04x}"
        for character in text
    )


class TestEscapedToolArguments:
    r"""A CLI that cannot put a non-ASCII character into a tool argument.

    antigravity-cli 1.1.24 writes each of them as a literal `\uXXXX` inside
    the JSON string, so `json.loads` returns the six characters. Measured
    once: a `submit` payload arrived as 5991 ASCII characters carrying 815
    backslashes, and the window's subtitles reached the SRT and the resume
    cache as the escapes themselves, with the stage reporting success.

    The repair is the recovery half of decision one; `output_protocol` holds
    the guarantee and refuses text this predicate did not catch.
    """

    def test_it_decodes_what_the_cli_escaped(self) -> None:
        original = "大家好今天也请多关照"
        arguments = {"answer": _as_a_broken_cli_would_write(original)}

        assert agent_mcp_server._unescaped_arguments(arguments) == {
            "answer": original
        }

    def test_intact_arguments_come_back_unchanged(self) -> None:
        """Every other backend delivers them intact, on every call -- the
        repair must be invisible there."""

        arguments = {"answer": "你好", "n": 3, "flag": True, "empty": None}

        assert agent_mcp_server._unescaped_arguments(arguments) == arguments

    def test_a_frame_that_still_holds_real_non_ascii_is_left_alone(self) -> None:
        r"""Why the judgement is per frame and not per field.

        "Pure ASCII" only means something at frame scope. This frame proves
        the CLI is *not* escaping -- one field came through with real Chinese
        in it -- so the literal escape in the other field is text the model
        meant. Judged field by field, `note` is pure ASCII with an escape and
        would be rewritten; judged whole, nothing is touched.
        """

        arguments = {
            "rows": [
                {"translation": "大家好"},
                {"note": r"源文里写的是 \u00e9"},
            ]
        }

        assert agent_mcp_server._unescaped_arguments(arguments) == arguments

    def test_every_string_in_a_judged_frame_is_decoded(self) -> None:
        """Once the frame is judged, the decode is unconditional across it --
        a half-repaired row would be worse than either whole answer."""

        dense = "大家好今天也请多关照"
        sparse = "mostly english note with 两 characters"
        arguments = {
            "rows": [
                {"translation": _as_a_broken_cli_would_write(dense)},
                {"note": _as_a_broken_cli_would_write(sparse)},
            ]
        }

        assert agent_mcp_server._unescaped_arguments(arguments) == {
            "rows": [{"translation": dense}, {"note": sparse}]
        }

    def test_every_repair_says_so_on_stderr_with_its_count(self, capsys) -> None:
        """Once per frame, not once per process.

        The exchange artifact records what the harness *received*, which after
        this runs is the repaired text -- so this line is the only record that
        an edit happened. The count separates a whole corrupted window from a
        single ambiguous edit, which is the one worth a second look.
        """

        agent_mcp_server._unescaped_arguments(
            {"answer": _as_a_broken_cli_would_write("大家好今天也请多关照")}
        )
        first = capsys.readouterr().err
        agent_mcp_server._unescaped_arguments(
            {"answer": _as_a_broken_cli_would_write("好的")}
        )
        second = capsys.readouterr().err

        assert "decoding 10 of them" in first
        # The second frame still reports: silence after the first would hide
        # exactly the edits a reader most wants to check.
        assert "decoding 2 of them" in second
