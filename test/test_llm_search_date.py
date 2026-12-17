"""Every prompt that lets its session search the web states today's date, from one place
(`prompt_compose.search_date_note`); a prompt without search does not. The date is pinned by `conftest.py`."""

from __future__ import annotations

import pytest

from finesub.llm import prompt_compose
from finesub.llm.knowledge import name_check
from finesub.llm.knowledge.share.review import render_review_prompt
from finesub.llm.knowledge.verify import render_verify_prompt
from finesub.llm.prepare_prompts import build_prepare_task_messages
from finesub.llm.prompt_compose import compose_correction_system
from finesub.llm.routing.profiles import resolve_profile


def _date() -> str:
    return f"今天是 {prompt_compose._today()}。"


def _correction(retrieval: str, *, self_search: bool = False) -> str:
    return compose_correction_system(resolve_profile("text", retrieval, "quality"), variant="capableC",
                                     self_search=self_search, length_scale=1.0)


@pytest.mark.parametrize(("retrieval", "self_search"), [("native", False), ("local", False), ("local", True)])
def test_a_searching_correction_window_states_the_date_once(retrieval: str, self_search: bool) -> None:
    assert _correction(retrieval, self_search=self_search).count(_date()) == 1


def test_a_correction_window_without_search_states_no_date() -> None:
    assert "今天是" not in _correction("none")


def _prepare(**kwargs) -> str:
    return build_prepare_task_messages(transcript="--- window 0001 ---\n1|こんにちは", **kwargs)[0]["content"]


@pytest.mark.parametrize("grant", [
    {"emits_queries": False, "emits_entries": False, "native_search": True},
    {"emits_queries": False, "emits_entries": True, "native_search": True},
    {"emits_queries": True, "emits_entries": False},
    {"emits_queries": True, "emits_entries": True, "agentic": True},
    # agentic under native: the session searches with its own tool, which the tool list does not name
    {"emits_queries": False, "emits_entries": True, "native_search": True, "agentic": True},
])
def test_a_searching_preparation_task_states_the_date_once(grant: dict) -> None:
    assert _prepare(**grant).count(_date()) == 1


@pytest.mark.parametrize("grant", [
    {"emits_queries": False, "emits_entries": False},
    {"emits_queries": False, "emits_entries": True},
    {"emits_queries": False, "emits_entries": True, "agentic": True},
])
def test_a_preparation_task_without_search_states_no_date(grant: dict) -> None:
    system = _prepare(**grant)
    assert "今天是" not in system
    assert "：\n\n1. " not in system  # no blank line left where the date would go


def test_the_knowledge_sessions_that_search_state_the_date() -> None:
    claim = name_check.Claim(claim_id="c1", node_id="n", surface="ラウマ", zh="菈乌玛", desc="角色", subject="原神")
    prompts = {
        "verify": render_verify_prompt([{"claim_id": "c1", "subject": "原神", "kind": "term", "line": "x"}]),
        "review": render_review_prompt({"bundle": {}}),
        "name check (native)": name_check.render_name_check_prompt([claim]),
        "name check (local)": name_check.render_name_check_prompt([claim], pages=""),
    }
    assert {name: text.count(_date()) for name, text in prompts.items()} == dict.fromkeys(prompts, 1)
