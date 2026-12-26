"""A preparation task or a window with a web search that could not be asked: the run stops, or under `--accept-flawed`
goes on and keeps what it makes of it out of the knowledge base (docs/llm_harness_research.md「有搜索没搜成时」)."""

from __future__ import annotations

import json
from dataclasses import replace
from functools import partial

import pytest

from finesub.llm.agent.agent_retrieval import AgentRetrievalAccess
from finesub.llm.client import LLMCallResult
from finesub.llm.knowledge.base import append_task_artifact
from finesub.llm.knowledge.feedback import UNSEARCHED_ARTIFACT_KIND, aggregate_task_update_feedback
from finesub.llm.knowledge.materials import build_knowledge_materials, load_unsearched_windows
from finesub.llm.knowledge.update import run_knowledge_update
from finesub.llm.prompts import ContextPack, GeneralChunk
from finesub.llm.routing.profiles import resolve_profile
from finesub.llm.stages.correction import execute_correction_windows
from finesub.llm.stages.prepare_task import run_prepare_task
from finesub.llm.task_report import render_task_report
from finesub.llm.web_search import (
    NO_RESULTS, QuerySearchResult, SearchFallbackEvent, SearchResultItem, SearchUnservedError, search_result_sections,
    settle_searches, unserved_searches)
from finesub.reporting import reporting_to

from . import test_llm_prepare_task as prepare
from . import test_llm_window_request_turn as windows
from .conftest import setattr_correction
from .support.fakes import FakeTokenCounter, WarningRecorder
from .test_llm_agent_retrieval import _call_args, _runtime
from .test_llm_flawed_window import _chunked
from .test_llm_knowledge_materials import _write_task_fixture
from .test_llm_web_search import FakeResponse, _client, _parallel_body

HIT = QuerySearchResult("q", provider="exa", items=(SearchResultItem("wiki", "https://example.test", "恐怖游戏"),))
DOWN = QuerySearchResult("q", error="exa: HTTP 429: daily limit")
NOTHING = QuerySearchResult("q", error="exa: answered with no results",
                            fallbacks=(SearchFallbackEvent("exa", NO_RESULTS),))


class Search:
    """Answers every query alike; counts the queries."""

    def __init__(self, answer=DOWN):
        self.answer, self.asked = answer, 0

    def search_many(self, requests, *, max_queries=None):
        self.asked += len(requests)
        return [replace(self.answer, query=request.query) for request in requests]

    def extract_many(self, requests, *, max_urls=None):
        return []


def _records(artifacts, name="task-artifacts.jsonl"):
    return [json.loads(line) for line in (artifacts / name).read_text("utf-8").splitlines()]


# --- what counts as failed -----------------------------------------------------------------------------------


def test_a_provider_that_has_nothing_served_the_query_and_one_that_errs_did_not(tmp_path):
    def ask(*script):
        return _client(list(script), [], tmp_path / str(len(script)), keyless_providers=("parallel", "nimble")).search("q")

    empty = ask(FakeResponse(text=_parallel_body([])), FakeResponse(status_code=400, text="bad"))
    assert empty.error and empty.unserved == ""
    moved = ask(*[FakeResponse(payload={"message": "moved"})] * 6)
    assert moved.unserved == moved.error != ""
    text = [body for _label, body in search_result_sections([empty, moved], count_tokens=len)]
    assert "没有搜到结果" in text[0] and "搜索失败" not in text[0] and "搜索失败" in text[1]


def test_one_failed_search_is_enough_to_stop_and_nothing_found_is_none():
    reporter = WarningRecorder()
    with reporting_to(reporter):
        for accept in (False, True):
            assert settle_searches([], where="w", accept_flawed=accept) == ""
            assert settle_searches(["", ""], where="w", accept_flawed=accept) == ""
        assert reporter.codes() == []
        for unserved in (["down", ""], ["", "down"], ["down", "down"]):
            with pytest.raises(SearchUnservedError, match="--accept-flawed"):
                settle_searches(unserved, where="w", accept_flawed=False)
            assert settle_searches(unserved, where="w", accept_flawed=True) == "down"
        assert reporter.codes() == ["search-failed"] * 3


@pytest.mark.parametrize("answer, expected", [(HIT, [""]), (NOTHING, [""]), (DOWN, [DOWN.error])])
def test_an_agents_searches_through_the_harness_say_what_became_of_them(answer, expected, tmp_path):
    class Client:
        def search(self, query, guided_query=""):
            return replace(answer, query=query)

    runtime, claimed = _runtime(tmp_path, max_queries=4)
    AgentRetrievalAccess(runtime, client=Client(), count_tokens=len).search(
        **_call_args(claimed), request_id="search-1", query="q")
    events, _ = runtime.retrieval_search_events(assignment_id="assignment-1", task_id="task-1")
    assert unserved_searches({"agent": {"events": events}}) == expected


def test_a_search_the_harness_itself_broke_on_counts_as_failed(tmp_path):
    class Client:
        def search(self, query, guided_query=""):
            raise OSError("no route")

    runtime, claimed = _runtime(tmp_path, max_queries=4)
    AgentRetrievalAccess(runtime, client=Client(), count_tokens=len).search(
        **_call_args(claimed), request_id="search-1", query="q")
    events, _ = runtime.retrieval_search_events(assignment_id="assignment-1", task_id="task-1")
    assert unserved_searches({"agent": {"events": events}}) == ["OSError: no route"]
    assert unserved_searches({"agent": {"events": [{"tool": "web_search", "urls": []}]}}) == []  # its own tool
    assert unserved_searches(None) == unserved_searches({}) == []


# --- the preparation task ------------------------------------------------------------------------------------


def _prepare(tmp_path, client, search, **kwargs):
    root = tmp_path / "knowledge"
    return run_prepare_task(
        transcript=prepare.TRANSCRIPT, client=client, search_client=search, task_id="t", max_parse_retries=0,
        knowledge_root=root if root.exists() else prepare._knowledge_root(tmp_path, with_index=True),
        profile=resolve_profile("text", "local", "quality"), task_artifact_dir=tmp_path / "art",
        collect_task_feedback=True, **kwargs)


def test_a_preparation_without_its_searches_stops_and_searches_again_on_the_rerun(tmp_path):
    first = prepare.RecordingClient([prepare.REQUEST])
    with pytest.raises(SearchUnservedError, match="准备任务"):
        _prepare(tmp_path, first, Search())
    assert len(first.calls) == 1  # the delivery is not asked for

    search, again = Search(HIT), prepare.RecordingClient([prepare.DELIVERY])
    payload = _prepare(tmp_path, again, search)
    assert len(again.calls) == 1 and search.asked == 1  # the request replayed, its query asked again
    assert "flawed" not in payload


def test_an_accepted_one_is_marked_reported_and_gives_the_knowledge_base_nothing(tmp_path):
    client = prepare.RecordingClient([prepare.REQUEST, prepare.DELIVERY_WITH_FEEDBACK])
    payload = _prepare(tmp_path, client, Search(), accept_flawed=True)
    assert payload["flawed"] == {"reasons": ["search_failed"]}
    records = _records(tmp_path / "art")
    assert "research_task_feedback" not in [record["kind"] for record in records]
    assert "Preparation task: search_failed" in render_task_report(records)


def test_an_agentic_preparation_is_held_to_the_same_and_its_answer_not_replayed(tmp_path, monkeypatch):
    from finesub.llm.stages import prepare_task as module

    monkeypatch.setattr(module, "resolve_execution_strategy", lambda profile, **kw: ("agentic", "test"))
    client = prepare.RecordingClient([prepare.DELIVERY])
    client.raw_response = {"agent": {"events": [{"tool": "web_search", "urls": [], "unserved": "down"}] * 2}}
    with pytest.raises(SearchUnservedError):
        _prepare(tmp_path, client, Search())
    good = prepare.RecordingClient([prepare.DELIVERY])
    good.raw_response = {"agent": {"events": [{"tool": "web_search", "urls": ["https://a.test"], "unserved": ""}]}}
    assert "flawed" not in _prepare(tmp_path, good, Search())
    assert len(good.calls) == 1


def test_of_a_chunked_preparation_only_the_failed_chunks_lines_are_marked(tmp_path):
    def runner(*, chunk_label, accept_flawed=False, **_):
        return {"context_pack": {"general_context": {"overview": chunk_label}, "window_contexts": []},
                "keep_entries": [], "rounds": {}, "injected_entries": [], "token_report": {},
                **({"flawed": {"reasons": ["search_failed"]}} if chunk_label == "c02" else {})}

    from .test_llm_research import _many_windows

    _segments, plan = _many_windows()
    pack = ContextPack.from_dict(_chunked(tmp_path, runner, accept_flawed=True)["context_pack"])
    window = plan[1]
    assert pack.unsearched_source_ids == tuple(s.id for s in window.segments[len(window.overlap_segments):])
    assert ContextPack.from_dict(pack.to_dict()) == pack


# --- the correction windows ----------------------------------------------------------------------------------


def _correct(tmp_path, monkeypatch, responses, search, *, continuity="serial", raw=None, **kwargs):
    class Client:
        calls = []

        def __init__(self, **_):
            pass

        def complete(self, role, messages, **_):
            Client.calls.append(role)
            return LLMCallResult(responses.pop(0), role, "fake", False,
                                 raw.pop(0) if isinstance(raw, list) else raw or {})

    setattr_correction(monkeypatch, "RoleClient", Client)
    stable, root = tmp_path / "clip-stable.json", tmp_path / "knowledge"
    stable.write_text(json.dumps(windows.STABLE), "utf-8")
    execute_correction_windows(
        stable_json=stable, output_path=tmp_path / "out.srt", token_counter=FakeTokenCounter(),
        profile=resolve_profile("text", "local", "quality", continuity), search_client=search, length_scale=1.0,
        knowledge_root=root if root.exists() else windows._knowledge_root(tmp_path), task_artifact_dir=tmp_path / "art",
        **{"max_retries_per_window": 0, "max_replacements_per_window": 0, "task_update_feedback": True, **kwargs})
    return len(Client.calls)


FEEDBACK = ('\n<task_update_feedback>{"knowledge_hints":[{"category":"streamer","entry":"主播A","direction":'
            '"append_lines","focus":"f","reason":"r","source_ids":["1"],"confidence":9}]}</task_update_feedback>')


@pytest.mark.parametrize("continuity", ["serial", "parallel"])
def test_a_window_without_its_searches_stops_is_accepted_and_is_searched_again_without_the_flag(
        continuity, tmp_path, monkeypatch):
    request, delivery = windows.REQUEST, windows.DELIVERY + FEEDBACK
    with pytest.raises(SearchUnservedError, match="窗口 0001"):
        _correct(tmp_path, monkeypatch, [request], Search(), continuity=continuity)
    assert _correct(tmp_path, monkeypatch, [delivery], Search(), continuity=continuity, accept_flawed=True) == 1
    records = _records(tmp_path / "art")
    assert [r["payload"]["scope"] for r in records if r["kind"] == UNSEARCHED_ARTIFACT_KIND] == ["window"]
    assert "Window 0001 (00:00-00:02): a web search failed" in render_task_report(records)
    assert not aggregate_task_update_feedback([tmp_path / "art"]).window_feedback

    kept = WarningRecorder()
    with reporting_to(kept):
        assert _correct(tmp_path, monkeypatch, [], Search(), continuity=continuity, accept_flawed=True) == 0
    assert kept.codes().count("correction-unsearched-kept") == 1

    search = Search(HIT)
    assert _correct(tmp_path, monkeypatch, [delivery], search, continuity=continuity) == 1 and search.asked == 1
    assert "Accepted With Flaws" not in render_task_report(_records(tmp_path / "art"))
    assert aggregate_task_update_feedback([tmp_path / "art"]).window_feedback


def test_windows_accepted_without_searches_never_add_up_to_a_failed_run(tmp_path, monkeypatch):
    """`FlawedBatchError` is about a model whose answers do not pass; a search that is down says nothing of it."""
    from finesub.llm.stages.correction.context import CorrectionRun

    counted = []
    monkeypatch.setattr(CorrectionRun, "note_accepted", lambda self, chunk_id, uncorrected=None, **_: counted.append(uncorrected))
    _correct(tmp_path, monkeypatch, [windows.REQUEST, windows.DELIVERY], Search(), accept_flawed=True)
    assert counted == [None]


def test_an_agent_window_is_held_to_what_its_session_searched(tmp_path, monkeypatch):
    raw = {"agent": {"events": [{"tool": "web_search", "urls": [], "unserved": "down"}]}}
    with pytest.raises(SearchUnservedError, match="窗口 0001"):
        _correct(tmp_path, monkeypatch, [windows.DELIVERY], Search(HIT), raw=raw)
    _correct(tmp_path, monkeypatch, [windows.DELIVERY], Search(HIT), raw=raw, accept_flawed=True)
    assert _records(tmp_path / "art", "correction-windows.jsonl")[-1]["unsearched"] == "window"


def test_a_window_whose_background_went_unsearched_stands_but_stays_out_of_the_knowledge_base(tmp_path, monkeypatch):
    pack = ContextPack(unsearched_source_ids=("2",))
    delivery = windows.DELIVERY + FEEDBACK
    _correct(tmp_path, monkeypatch, [delivery], Search(HIT), context_pack=pack, accept_flawed=True)
    assert _records(tmp_path / "art", "correction-windows.jsonl")[-1]["unsearched"] == "preparation"
    assert not aggregate_task_update_feedback([tmp_path / "art"]).window_feedback
    assert "Accepted With Flaws" not in render_task_report(_records(tmp_path / "art"))  # the preparation's own line says it
    assert _correct(tmp_path, monkeypatch, [], Search(HIT), context_pack=pack) == 0  # nothing of its own to redo


# --- the knowledge update ------------------------------------------------------------------------------------


def _mark(artifacts, *chunk_ids):
    for chunk_id in chunk_ids:
        append_task_artifact(artifacts, kind=UNSEARCHED_ARTIFACT_KIND, task_id="t",
                             payload={"chunk_id": chunk_id, "scope": "window"})


def test_the_knowledge_update_leaves_such_windows_out_until_a_good_answer(tmp_path):
    stable, annotated, final_srt, context, artifacts, _ = _write_task_fixture(tmp_path, with_refined=False)

    def build():
        return build_knowledge_materials(stable_json=stable, annotated_csv=annotated, final_srt=final_srt,
                                         research_context=context, artifact_dirs=[artifacts])

    _mark(artifacts, "0002")
    materials = build()
    assert [window.chunk_id for window in materials.windows] == ["0001"]
    assert "Bye" not in materials.windows[0].pack_text() and any("0002" in warning for warning in materials.warnings)
    append_task_artifact(artifacts, kind="correction_window_response", task_id="t", payload={
        "chunk_id": "0002", "validation_ok": True, "output_limited": False, "window": {"source_ids": ["2", "3"]}})
    assert build().window_count == 2


def test_with_every_window_left_out_no_update_is_asked(tmp_path):
    stable, annotated, final_srt, context, artifacts, _ = _write_task_fixture(tmp_path, with_refined=False)
    _mark(artifacts, "0001", "0002")

    class Client:
        def complete(self, *_args, **_kwargs):
            raise AssertionError("asked")

    report = run_knowledge_update(final_srt=final_srt, stable_json=stable, annotated_csv=annotated, task_id="t",
                                  research_context=context, artifact_dir=artifacts, knowledge_root=tmp_path / "kb",
                                  token_counter=FakeTokenCounter(), client=Client())
    assert report["skipped"] == "no_windows" and report["chunks"] == []


# --- what the first review found ------------------------------------------------------------------------------


def test_a_window_accepted_so_stays_marked_through_a_run_that_stopped_on_a_passing_answer(tmp_path, monkeypatch):
    """An agent's answer passes and is recorded before its searches are settled; the next run replays the old one."""
    raw = {"agent": {"events": [{"tool": "web_search", "urls": [], "unserved": "down"}]}}
    _correct(tmp_path, monkeypatch, [windows.DELIVERY], Search(HIT), raw=raw, accept_flawed=True)
    with pytest.raises(SearchUnservedError):
        _correct(tmp_path, monkeypatch, [windows.DELIVERY], Search(HIT), raw=raw)
    assert load_unsearched_windows([tmp_path / "art"]) == frozenset()
    assert _correct(tmp_path, monkeypatch, [], Search(HIT), accept_flawed=True) == 0
    assert load_unsearched_windows([tmp_path / "art"]) == {"0001"}
    assert "Window 0001 (00:00-00:02): a web search failed" in render_task_report(_records(tmp_path / "art"))


def test_a_repair_round_keeps_what_failed_before_it_and_a_fresh_session_does_not(tmp_path):
    from types import SimpleNamespace

    from finesub.llm.stages.correction.attempts import _settle_session_searches
    from finesub.llm.stages.correction.context import RequestTurnProduct

    def answer(*unserved):
        return SimpleNamespace(raw_response={"agent": {"events": [{"unserved": reason} for reason in unserved]}})

    run, window = SimpleNamespace(request_turn_cache={}, accept_flawed=True), SimpleNamespace(chunk_id="0001")
    failed = _settle_session_searches(run, window, RequestTurnProduct(), answer("", "down"), repair=False)
    assert failed.search_failure == "down" and run.request_turn_cache["0001"] is failed
    assert _settle_session_searches(run, window, failed, answer(), repair=True) is failed
    assert _settle_session_searches(run, window, failed, answer(""), repair=True).search_failure == "down"
    assert _settle_session_searches(run, window, failed, answer(""), repair=False).search_failure == ""


def test_a_query_the_session_asked_again_and_got_served_did_not_fail():
    def events(*rows):
        return {"agent": {"events": [{"query": query, "unserved": reason} for query, reason in rows]}}

    assert unserved_searches(events(("a", "down"), ("b", ""), ("a", ""))) == ["", ""]
    assert unserved_searches(events(("a", "down"), ("b", ""))) == ["down", ""]
    assert unserved_searches(events(("", "down"), ("", ""))) == ["down", ""]


@pytest.mark.parametrize("continuity", ["serial", "parallel"])
@pytest.mark.parametrize("accept", [False, True])
def test_a_retry_in_a_fresh_session_without_searches_is_no_searched_window(accept, continuity, tmp_path, monkeypatch):
    def events(reason):
        return {"agent": {"events": [{"tool": "web_search", "urls": [], "unserved": reason}]}}

    ask = partial(_correct, tmp_path, monkeypatch, ["nonsense", windows.DELIVERY], Search(HIT), continuity=continuity,
                  raw=[events(""), events("down")], accept_flawed=accept, max_replacements_per_window=1)
    if not accept:
        with pytest.raises(SearchUnservedError):
            ask()
        return
    assert ask() == 2 and load_unsearched_windows([tmp_path / "art"]) == {"0001"}


def test_the_knowledge_update_reads_no_background_of_a_chunk_prepared_without_searches():
    pack = ContextPack(
        general_context={"c01": {"overview": "第一块"}, "c02": {"overview": "第二块"}},
        general_chunks=(GeneralChunk("c01", "1", "2"), GeneralChunk("c02", "3", "4")),
        source_order=("1", "2", "3", "4"), unsearched_source_ids=("3", "4"))
    assert "第二块" in pack.general_text_whole()
    text = pack.searched().general_text_whole()
    assert "第一块" in text and "第二块" not in text
    whole = replace(pack, unsearched_source_ids=())
    assert whole.searched() is whole


def test_the_message_names_the_refusal_not_the_rest_it_led_to(tmp_path):
    """The first query spends every quota; the ones after it, and a rerun meanwhile, are sent nowhere."""
    client = _client([FakeResponse(status_code=429, text="daily limit")] * 12, [], tmp_path, exa_keys=(), tavily_keys=(),
                     keyless_providers=("parallel", "nimble"))
    first, second = client.search_many(["one", "two"])
    assert "429" in first.unserved
    assert "resting" in second.unserved and "parallel, nimble" in second.unserved
    with pytest.raises(SearchUnservedError, match="429"):
        settle_searches([first.unserved, second.unserved], where="w", accept_flawed=False)


def test_a_skipped_update_is_not_told_as_one_that_ran(tmp_path):
    from types import SimpleNamespace

    from finesub.llm.correction_translation import _outcome_lines

    outcome = SimpleNamespace(research_context=None, result=None, artifact_dir=None, knowledge_update={
        "mode": "", "chunks": [], "ledger_path": "", "skipped": "no_windows"})
    assert _outcome_lines(outcome, SimpleNamespace(context_file=None, mode="execute")) == [
        "Knowledge update skipped: no_windows"]
