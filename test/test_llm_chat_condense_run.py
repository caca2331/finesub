"""A task's chat condensation (`chat_condense.run`, `condensed`): the route, splitting a request, a bucket falling
back to the literal match, the record and resuming from it, the notes, the token books, and the wiring into the
correction (dry run, options). The selection functions themselves are `test_llm_chat_condense.py`'s."""

from __future__ import annotations

import json
from dataclasses import replace
import sys
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from finesub import reporting
from finesub.llm.side_tracks import condense as cc
from finesub.llm.client import DecisionResult, LLMCallResult
from finesub.llm.routing.config import LLMRole
from finesub.llm.knowledge.base import TASK_ARTIFACT_FILENAME
from finesub.llm.provider_transports import ProviderHTTPError
from finesub.llm.side_tracks.tracks import KIND_CHAT, SideItem, SideTrack, SideTracks
from finesub.llm.task_report import render_task_report

FREE = SimpleNamespace(
    target_id="gemini-free-decision-2", group_id="decisions-default",
    endpoint=SimpleNamespace(provider_tier="GEMINI_FREE", api_model_id="gemini-decision-2"),
    fact=SimpleNamespace(provider_kind="decision_gemini", max_questions=0, max_input_tokens=50_000, tpm=50_000, rpm=200))
LITE = SimpleNamespace(
    target_id="gemini-free-3_5-flash-lite", group_id="condense-llm-default",
    endpoint=SimpleNamespace(provider_tier="GEMINI_FREE", api_model_id="gemini-3.5-flash-lite"),
    fact=SimpleNamespace(provider_kind="gemini", max_questions=0, max_input_tokens=1_000_000, tpm=250_000, rpm=15))
LUNA = SimpleNamespace(
    target_id="openai-decision-gpt-6-luna", group_id="decisions-default",
    endpoint=SimpleNamespace(provider_tier="openai-decisions", api_model_id="gpt-6-luna"),
    fact=SimpleNamespace(provider_kind="decision_openai", max_questions=0, max_input_tokens=262_144, tpm=1_000_000, rpm=500))


class Counter:
    def count_text(self, text: str) -> int:
        return len(text)

    def count_texts(self, texts) -> int:
        return sum(len(text) for text in texts)


def _failure(kind: str) -> RuntimeError:
    error = RuntimeError(kind)
    error.route_failure_kind = kind  # read first by `classify_failure`
    return error


def _blocked() -> ProviderHTTPError:
    response = httpx.Response(400, content=json.dumps({"error": {"code": "prohibited_content"}}).encode(),
                              request=httpx.Request("POST", "https://x"))
    return ProviderHTTPError("HTTP 400", response)


class Client:
    """A `RoleClient` stand-in: its Decisions targets and general LLM targets (``listing``), answering by a
    comment's text (Decisions: 0.9 when it names Minecraft; the LLM lists those with certainty 5, or ``reply``).
    ``errors`` are raised by the calls in turn (None: answer); ``drained`` empties the targets once the error is
    raised, as a day's last quota does; ``literal``: the model group ends in the literal match."""

    def __init__(self, targets=(FREE,), errors=(), drained=False, answered_by=FREE, listing=(), reply=None,
                 literal=True):
        self.targets = list(targets)
        self.listing = list(listing)
        self.errors = list(errors)
        self.drained = drained
        self.answered_by = answered_by
        self.reply = reply
        self.literal = literal
        self.calls: list = []
        self.groups: list = []

    def condense_ends_in_literal(self, task_group, *, group=""):
        assert task_group in ("chat-condense-decisions", "chat-condense-llm") and group
        return self.literal

    def decision_targets(self, *, group=""):
        self.groups.append(group)
        return list(self.targets)

    def condense_targets(self, *, group=""):
        self.groups.append(group)
        return list(self.listing)

    def complete(self, role, messages, *, task_group="", model_group=""):
        self.calls.append(messages)
        self.groups.append(model_group)
        assert (role, task_group) == (LLMRole.GENERAL_CAPABLE, "chat-condense-llm")
        if self.errors:
            error = self.errors.pop(0)
            if error is not None:
                if self.drained:
                    self.listing = []
                raise error
        rows = [line.split("|") for line in messages[1]["content"].splitlines() if line[:1].isdigit()]
        content = self.reply if self.reply is not None else "\n".join(
            f"{row[0]}|{row[1]}|read|5" for row in rows if len(row) == 3 and "マイクラ" in row[2]) or "NONE"
        return LLMCallResult(content=content, role=role, model="gemini-3.5-flash-lite", fallback_used=False,
                             raw_response={})

    def decide(self, call, *, group="", estimated_input_tokens=0):
        self.calls.append(call)
        self.groups.append(group)
        if self.errors:
            error = self.errors.pop(0)
            if error is not None:
                if self.drained:
                    self.targets = []
                raise error
        target = self.answered_by
        route = {"effective_chain": [{"target_id": target.target_id, "provider_tier": target.endpoint.provider_tier,
                                      "model": target.endpoint.api_model_id}],
                 "candidates": [{"target_id": target.target_id, "outcome": "success"}]}
        return DecisionResult(
            probabilities={name: 0.9 if "マイクラ" in text else 0.01 for name, text in call.questions},
            input_tokens=len(call.shared), model=target.endpoint.api_model_id, fact_id=target.target_id,
            target_id=target.target_id, provider_kind=target.fact.provider_kind, route_decision=route,
            execution_attempts=[])


class Recorder(reporting.NullReporter):
    def __init__(self) -> None:
        self.warnings: list[str] = []
        self.notes: list[str] = []
        self.progress_lines: list[tuple[int, int | None, str]] = []

    def warning(self, code, message, *, impact="", action="") -> None:
        self.warnings.append(code)

    def note(self, code, message) -> None:
        self.notes.append(code)

    def progress(self, stage, *, completed, total=None, unit="", detail="") -> None:
        self.progress_lines.append((completed, total, detail))


BUCKET0 = [(10.0, "マイクラやる？"), (12.0, "かわいい"), (13.0, "こんばんは")]
BUCKET1 = [(70.0, "マイクラ楽しみ"), (71.0, "スパチャ", "¥500"), (75.0, "おつかれさま")]
#: The same two minutes with more open comments than the literal match keeps at least, so the general LLM route
#: asks about them (a bucket of up to `LITERAL_BAR.floor` is `settled` and asks nothing).
LBUCKET0 = BUCKET0 + [(14.0, "草"), (16.0, "ばんわ")]
LBUCKET1 = BUCKET1[:2] + [(72.0, "きたー"), (73.0, "ちくわ")] + BUCKET1[2:]
#: A transcript whose windows show both buckets.
LINES = [cc.Line(15.0, "今日はマイクラやるよ", 16.0), cc.Line(80.0, "おつかれさまでした", 81.0)]


def _tracks(*buckets) -> SideTracks:
    items = tuple(SideItem(spec[0], None, spec[1], paid=spec[2] if len(spec) > 2 else "")
                  for bucket in buckets for spec in bucket)
    return SideTracks((SideTrack("chat", KIND_CHAT, "youtube", "弹幕", "ja", "", items),))


@pytest.fixture
def task(tmp_path):
    stable = tmp_path / "ep-stable.json"
    stable.write_text(json.dumps({"segments": [
        {"id": "1", "start": 15.0, "end": 16.0, "text": "今日はマイクラやるよ"},
        {"id": "2", "start": 80.0, "end": 81.0, "text": "おつかれさまでした"}]}), encoding="utf-8")
    artifacts = tmp_path / "ep.llm-artifacts"
    artifacts.mkdir()
    return SimpleNamespace(stable=stable, artifacts=artifacts, lines=cc.stable_lines(stable))


def _run(task, tracks, client, mode="auto"):
    def build():
        if client is None:
            raise AssertionError("no client should be needed")
        return client

    return cc.run(tracks, task.lines, stable_json=task.stable, mode=mode, client=build, counter=Counter(),
                  artifact_dir=task.artifacts, task_id="t")


def _kept_texts(tracks: SideTracks) -> list[str]:
    return [item.text for item in tracks.tracks[0].items]


# --- the route ----------------------------------------------------------------------------------------------


def test_auto_takes_decisions_when_a_model_is_usable_and_records_it(task):
    client = Client()
    with reporting.reporting_to(Recorder()) as recorder:
        record = _run(task, _tracks(BUCKET0, BUCKET1), client)
    assert (record.route, record.model_group, record.complete) == ("decisions", "decisions-default", True)
    assert len(client.calls) == 2 and client.calls[0].questions[0] == ("c1", client.calls[0].questions[0][1])
    assert [q[0] for q in client.calls[1].questions] == ["c4", "c6"], "a Super Chat is never asked"
    saved = json.loads(cc.path_beside(task.stable).read_text(encoding="utf-8"))
    assert saved["route"] == "decisions" and saved["complete"] is True
    assert saved["buckets"][1]["scores"] == [0.9, None, 0.01] and saved["buckets"][1]["kept"] == [0]
    assert saved["buckets"][0]["model"] == "gemini-decision-2" and saved["buckets"][0]["prompt_version"]
    shown = cc.condensed(_tracks(BUCKET0, BUCKET1), task.lines, cc.read_record(task.stable))
    assert _kept_texts(shown) == ["マイクラやる？", "マイクラ楽しみ", "スパチャ"]
    assert recorder.notes == ["chat-condense-free-tier"]
    first = recorder.progress_lines[0]
    assert first[:2] == (0, 2) and "gemini-decision-2" in first[2] and "分钟" in first[2]
    assert recorder.progress_lines[-1][:2] == (2, 2)


def test_auto_without_a_usable_model_takes_the_literal_match(task):
    record = _run(task, _tracks(BUCKET0), Client(targets=()))
    assert record.route == "literal" and record.complete
    assert record.buckets[("chat", 0)].scores[0] > 0, "「マイクラやる」 is said 5 s later"


def test_literal_asks_for_no_client(task):
    assert _run(task, _tracks(BUCKET0), None, mode="literal").route == "literal"


def test_decisions_asked_with_no_usable_model_stops_before_anything(task):
    with pytest.raises(cc.ChatCondenseError, match="chat-condense-decisions"):
        _run(task, _tracks(BUCKET0), Client(targets=()), mode="decisions")
    assert not cc.path_beside(task.stable).exists()


def test_another_decisions_model_is_noted_as_uncalibrated(task):
    with reporting.reporting_to(Recorder()) as recorder:
        _run(task, _tracks(BUCKET0), Client(targets=(LUNA,), answered_by=LUNA))
    assert recorder.notes == ["chat-condense-uncalibrated"]


def test_a_gemini_decisions_model_the_bar_was_not_fitted_on_is_noted_as_uncalibrated(task):
    first = SimpleNamespace(**{**vars(FREE), "endpoint": SimpleNamespace(provider_tier="GEMINI_PAID",
                                                                          api_model_id="gemini-decision-1")})
    with reporting.reporting_to(Recorder()) as recorder:
        _run(task, _tracks(BUCKET0), Client(targets=(first,), answered_by=first))
    assert recorder.notes == ["chat-condense-uncalibrated"]


def test_a_walk_onto_another_model_is_noted_once(task):
    with reporting.reporting_to(Recorder()) as recorder:
        _run(task, _tracks(BUCKET0, BUCKET1), Client(targets=(FREE, LUNA), answered_by=LUNA))
    assert recorder.notes == ["chat-condense-free-tier", "chat-condense-uncalibrated"]


# --- splitting ----------------------------------------------------------------------------------------------


def test_a_request_splits_by_its_tokens_and_by_the_question_limit():
    prompt = cc.decisions_prompt()
    bucket = cc.numbered([SideItem(float(k), None, "x" * 100) for k in range(5)])
    request = cc.bucket_request(0, bucket, [], prompt)
    asker = cc._Asker(None, "", Counter(), 0, None, "t", prompt)
    total = asker.tokens(request.shared, request.questions)
    assert asker.parts(request) == -(-total // cc.SPLIT_TOKENS)
    assert cc._Asker(None, "", Counter(), 2, None, "t", prompt).parts(request) == 3
    assert cc._question_limit([FREE, LUNA]) == 400, "the walk may reach OpenAI's 400"
    assert cc._question_limit([FREE]) == 1000


def test_a_rate_limited_part_is_not_split_again(task):
    client = Client(errors=[_failure("rate_limit")])
    with reporting.reporting_to(Recorder()):
        record = _run(task, _tracks(BUCKET0), client)
    assert [len(call.questions) for call in client.calls] == [3]
    assert record.buckets[("chat", 0)].fallback.startswith("限速")


# --- falling back, stopping, resuming -----------------------------------------------------------------------


def test_a_failed_bucket_takes_the_literal_match_and_is_said_once(task):
    client = Client(errors=[_blocked(), _failure("rate_limit")])
    with reporting.reporting_to(Recorder()) as recorder:
        record = _run(task, _tracks(BUCKET0, BUCKET1), client)
    first, second = record.buckets[("chat", 0)], record.buckets[("chat", 1)]
    assert (first.route, first.fallback) == ("literal", "内容被拦截")
    assert second.route == "literal" and second.fallback.startswith("限速")
    assert record.complete and recorder.warnings == ["chat-condense-fallback"]
    again = Client()
    _run(task, _tracks(BUCKET0, BUCKET1), again)
    assert again.calls == [], "a complete record does not retry its fallen-back buckets"


def test_out_of_quota_on_every_row_falls_back_when_the_group_ends_in_the_literal_match(task):
    with reporting.reporting_to(Recorder()) as recorder:
        record = _run(task, _tracks(BUCKET0, BUCKET1), Client(errors=[None, _failure("quota")], drained=True))
    assert record.complete and record.buckets[("chat", 0)].route == "decisions"
    assert record.buckets[("chat", 1)].fallback == cc._NO_ROW_LEFT and recorder.warnings == ["chat-condense-fallback"]


def test_without_the_literal_match_a_failed_bucket_stops_and_a_resume_does_the_rest(task):
    tracks = _tracks(BUCKET0, BUCKET1)
    with pytest.raises(cc.ChatCondenseError, match="还有 1 桶没做：decisions 模型组 decisions-default 的调用失败（超时") \
            as stopped:
        _run(task, tracks, Client(errors=[None, _failure("timeout")], literal=False))
    assert "在模型组 decisions-default 的 targets 末尾加上 literal 再续跑" in str(stopped.value), "the group recorded"
    record = cc.read_record(task.stable)
    assert not record.complete and list(record.buckets) == [("chat", 0)]
    assert _kept_texts(cc.condensed(tracks, task.lines, record)) == _kept_texts(cc.condensed(tracks, task.lines, None)), \
        "an incomplete record is not shown: the literal match is"
    later = Client()
    assert _run(task, tracks, later).complete
    assert [q[0] for q in later.calls[0].questions] == ["c4", "c6"], "only the bucket not done"


def test_a_bucket_whose_comments_changed_is_done_again(task):
    _run(task, _tracks(BUCKET0, BUCKET1), Client())
    changed = _tracks(BUCKET0, BUCKET1[:2] + [(76.0, "今日はマイクラ配信？")])
    assert _kept_texts(cc.condensed(changed, task.lines, cc.read_record(task.stable)))[:1] == ["マイクラやる？"]
    client = Client()
    _run(task, changed, client)
    assert len(client.calls) == 1 and [q[0] for q in client.calls[0].questions] == ["c4", "c6"]
    assert _kept_texts(cc.condensed(changed, task.lines, cc.read_record(task.stable))) == [
        "マイクラやる？", "マイクラ楽しみ", "スパチャ", "今日はマイクラ配信？"]


def test_a_resume_keeps_the_recorded_route_and_says_so(task):
    _run(task, _tracks(BUCKET0), None, mode="literal")
    with reporting.reporting_to(Recorder()) as recorder:
        record = _run(task, _tracks(BUCKET0, BUCKET1), None, mode="decisions")
    assert record.route == "literal" and record.complete
    assert recorder.notes == ["chat-condense-recorded"]


def test_a_recorded_decisions_route_with_no_model_left_stops_only_while_buckets_remain(task):
    _run(task, _tracks(BUCKET0), Client())
    assert _run(task, _tracks(BUCKET0), Client(targets=(), literal=False)).complete, "nothing left: no model needed"
    with pytest.raises(cc.ChatCondenseError, match="删掉"):
        _run(task, _tracks(BUCKET0, BUCKET1), Client(targets=(), literal=False))
    with reporting.reporting_to(Recorder()):
        record = _run(task, _tracks(BUCKET0, BUCKET1), Client(targets=()))
    assert record.complete and record.buckets[("chat", 1)].fallback == cc._NO_ROW_LEFT, "the group ends in it"
    paid = _tracks(BUCKET0, BUCKET1, [(130.0, "スパチャ", "¥1000")])
    with reporting.reporting_to(Recorder()):
        record = _run(task, paid, Client(targets=()))
    assert record.buckets[("chat", 2)].fallback == "", "Super Chats alone ask nothing"


def test_a_record_that_does_not_read_is_said_and_done_again(task):
    cc.path_beside(task.stable).write_text("{", encoding="utf-8")
    with reporting.reporting_to(Recorder()) as recorder:
        record = _run(task, _tracks(BUCKET0), None, mode="literal")
    assert record.complete and recorder.warnings == ["chat-condensed-unreadable"]


# --- the books and the correction ---------------------------------------------------------------------------


def test_decisions_calls_are_their_own_phase_in_the_token_books(task):
    _run(task, _tracks(BUCKET0, BUCKET1), Client(errors=[None, _blocked()]))
    records = [json.loads(line) for line in
               (task.artifacts / TASK_ARTIFACT_FILENAME).read_text(encoding="utf-8").splitlines()]
    assert [r["kind"] for r in records] == ["chat_condense_response", "chat_condense_call_error"]
    report = render_task_report(records, task_id="t")
    assert "- chat condense (1 calls" in report
    assert "| GEMINI_FREE | gemini-decision-2 | 1 |" in report


def test_a_dry_run_shows_the_literal_match_and_the_first_request_and_writes_nothing(task, tmp_path):
    from finesub.llm import correction_translation as ct
    from finesub.llm.correction_request import CorrectionRequest
    from finesub.llm.prompt_artifacts import write_prompt_artifacts

    request = CorrectionRequest(stable_json=task.stable, mode="plan", chat_condense="auto")
    tracks = _tracks(BUCKET0, BUCKET1)
    with reporting.reporting_to(Recorder()) as recorder:
        shown = ct._condensed_side_tracks(request, tracks, Counter(), artifact_dir=task.artifacts, task_id="t")
        preview = ct._chat_condense_preview(request, tracks)
    assert _kept_texts(shown) == _kept_texts(cc.condensed(tracks, task.lines, None))
    assert not cc.path_beside(task.stable).exists()
    assert recorder.notes == ["chat-condense-preview"]
    assert preview["chat_condense_request"]["decisions"]["questions"][0]["name"] == "c1"
    assert "1|10.0|マイクラやる？" in preview["chat_condense_request"]["llm"]["user"]
    out = tmp_path / "prompts"
    write_prompt_artifacts({"correction_messages": [], **preview}, out)
    assert json.loads((out / "chat-condense-0001.json").read_text(encoding="utf-8"))["bucket"] == 0
    assert "chat_condense_request" not in json.loads((out / "plan.json").read_text(encoding="utf-8"))


def test_the_option_takes_the_same_values_everywhere(monkeypatch):
    from finesub import pipeline
    from finesub.llm import correction_translation as ct
    from finesub.llm.correction_request import CorrectionRequest, CorrectionRequestError, resolved_request

    action = next(a for a in pipeline.build_parser()._actions if a.dest == "chat_condense")
    assert tuple(action.choices) == cc.MODES and action.default is None
    monkeypatch.setattr(sys, "argv", ["x", "ep-stable.json", "--chat-condense", "literal"])
    assert ct.parse_args().chat_condense == "literal"
    assert resolved_request(CorrectionRequest(stable_json=Path("ep-stable.json"), mode="plan")).chat_condense == "auto"
    with pytest.raises(CorrectionRequestError, match="chat condensation"):
        resolved_request(CorrectionRequest(stable_json=Path("ep-stable.json"), mode="plan", chat_condense="model"))


def test_the_time_estimate_counts_requests_that_fill_a_minute_alone():
    prompt = cc.decisions_prompt()
    asker = cc._Asker(None, "", Counter(), 0, None, "t", prompt)
    request = cc.bucket_request(0, cc.numbered([SideItem(float(k), None, "x" * 300) for k in range(40)]), [], prompt)
    size = asker.billed(request.shared, request.questions)
    assert 25_000 < size < 50_000, "one request over half the free tier's minute"
    assert cc._estimate_minutes(asker, [request] * 10, FREE) == 10
    assert cc._estimate_minutes(asker, [request] * 10, LUNA) == 1


# --- the real RoleClient's walk under condensation (shipped routes, `pt.decide` stubbed, no network) ------------


def _real_client(monkeypatch, tmp_path, keys):
    from finesub.api_keys import ApiKeyEntry
    from finesub.llm import llm_runtime
    from finesub.llm.client import RoleClient
    from finesub.llm.rate_limit import ModelRateLimiter
    from finesub.llm.routing.model_router import ModelRouter
    from finesub.llm.routing.model_routes import load_model_routes

    entries = {tier: [ApiKeyEntry(name=key, key=key)] for tier, key in keys.items()}
    monkeypatch.setattr(llm_runtime, "_read_dotenv", lambda: {})
    monkeypatch.setattr(llm_runtime, "_get_key_entries", lambda source, env: list(entries.get(source, [])))
    monkeypatch.setattr(llm_runtime.time, "sleep", lambda _s: None)
    limiter = ModelRateLimiter(state_path=tmp_path / "rate-state.json")
    return lambda: RoleClient(router=ModelRouter(load_model_routes()), max_retries=3, rate_limiter=limiter)


def _answering_429(monkeypatch, quota_id: str) -> list:
    from finesub.llm import provider_transports as pt

    used: list = []

    def decide(**kw):
        used.append((kw["api_key"], len(kw["call"].questions)))
        raise RuntimeError(f'HTTP 429 RESOURCE_EXHAUSTED {{"quotaId": "{quota_id}"}}')

    monkeypatch.setattr(pt, "decide", decide)
    return used


def test_a_day_s_quota_on_every_key_takes_the_shipped_group_s_literal_match(monkeypatch, tmp_path):
    client = _real_client(monkeypatch, tmp_path, {"GEMINI_FREE": "k1"})
    used = _answering_429(monkeypatch, "GenerateRequestsPerDayPerProjectPerModel")
    with reporting.reporting_to(Recorder()):
        record = cc.run(_tracks(BUCKET0, BUCKET1), LINES, stable_json=tmp_path / "x-stable.json", mode=cc.MODE_AUTO,
                        client=client, counter=Counter(), artifact_dir=None, task_id="t")
    assert used and set(used) == {("k1", 3)}  # the rows without a key, and the second bucket (2 questions), unasked
    assert client().decision_targets() == []
    assert record.complete and record.route == cc.ROUTE_DECISIONS
    assert [r.fallback for r in record.buckets.values()] == [cc._NO_ROW_LEFT] * 2


def test_a_rate_limit_stays_on_its_row_and_falls_the_bucket_back(monkeypatch, tmp_path):
    client = _real_client(monkeypatch, tmp_path, {"GEMINI_FREE": "k1", "GEMINI_PAID": "k2"})
    used = _answering_429(monkeypatch, "GenerateRequestsPerMinutePerProjectPerModel")
    recorder = Recorder()
    with reporting.reporting_to(recorder):
        record = cc.run(_tracks(BUCKET0), LINES, stable_json=tmp_path / "x-stable.json", mode=cc.MODE_AUTO,
                        client=client, counter=Counter(), artifact_dir=None, task_id="t")
    assert {key for key, _n in used} == {"k1"}  # only a day's quota walks on to the paid row
    assert record.complete and record.buckets[("chat", 0)].fallback
    assert recorder.warnings == ["chat-condense-fallback"]


def test_a_part_that_answers_nothing_falls_the_bucket_back(tmp_path):
    class Silent(Client):
        def decide(self, call, *, group="", estimated_input_tokens=0):
            result = super().decide(call, group=group, estimated_input_tokens=estimated_input_tokens)
            return replace(result, probabilities={})

    with reporting.reporting_to(Recorder()):
        record = cc.run(_tracks(BUCKET0), LINES, stable_json=tmp_path / "x-stable.json", mode=cc.MODE_AUTO,
                        client=lambda: Silent(), counter=Counter(), artifact_dir=None, task_id="t")
    assert record.buckets[("chat", 0)].fallback == "回答读不出"


def test_a_resumed_task_asks_the_model_group_it_recorded(tmp_path):
    stable = tmp_path / "x-stable.json"
    first = Client(errors=[_failure("quota")], drained=True, literal=False)
    with reporting.reporting_to(Recorder()), pytest.raises(cc.ChatCondenseError):
        cc.run(_tracks(BUCKET0, BUCKET1), LINES, stable_json=stable, mode=cc.MODE_AUTO, client=lambda: first,
               counter=Counter(), artifact_dir=None, task_id="t")
    again = Client()
    with reporting.reporting_to(Recorder()):
        cc.run(_tracks(BUCKET0, BUCKET1), LINES, stable_json=stable, mode=cc.MODE_AUTO, client=lambda: again,
               counter=Counter(), artifact_dir=None, task_id="t")
    assert again.calls and set(again.groups) == {"decisions-default"}


def test_the_lines_a_bucket_reads_are_the_raw_srt_cues(tmp_path):
    """The experiment read `-raw.srt`; production reads the stable it is written from (checked on all 14 slices
    of the chat experiment too: same texts, same starts to 0.1 s)."""
    import shutil

    from finesub import stages
    from finesub.subtitles.model import parse_srt

    paths = stages.default_pipeline_paths(tmp_path / "x.wav", tmp_path / "x.srt")
    shutil.copy(Path(__file__).parent / "fixtures" / "recall-off-stable.json", paths.stable_json)
    with reporting.reporting_to(Recorder()):
        stages._write_raw_srt(paths, word=False, postprocess_profile=0, empty_cues=False)
    cues = parse_srt(paths.raw_srt.read_text(encoding="utf-8"))
    ours = [(round(line.start, 1), line.text) for line in cc.stable_lines(paths.stable_json)]
    assert ours and ours == [(round(cue.start, 1), " ".join(cue.text.split())) for cue in cues]


# --- the general LLM route ----------------------------------------------------------------------------------


def test_auto_takes_the_llm_route_when_no_decisions_model_is_usable(task):
    client = Client(targets=(), listing=(LITE,))
    with reporting.reporting_to(Recorder()) as recorder:
        record = _run(task, _tracks(LBUCKET0, LBUCKET1), client)
    assert (record.route, record.model_group, record.complete) == ("llm", "condense-llm-default", True)
    assert [messages[0]["content"] for messages in client.calls] == [cc.llm_prompt().system] * 2
    users = "".join(messages[1]["content"] for messages in client.calls)
    assert "6|70.0|マイクラ楽しみ" in users and "スパチャ" not in users, "a Super Chat is never asked"
    saved = json.loads(cc.path_beside(task.stable).read_text(encoding="utf-8"))
    assert saved["route"] == "llm" and saved["buckets"][1]["scores"] == [1.0, None, 0.0, 0.0, 0.0]
    assert saved["buckets"][1]["prompt_version"] == cc.llm_prompt().version
    assert saved["buckets"][1]["model"] == "gemini-3.5-flash-lite"
    assert recorder.notes == ["chat-condense-free-tier"]
    lines = (task.artifacts / TASK_ARTIFACT_FILENAME).read_text(encoding="utf-8").splitlines()
    assert [json.loads(line)["payload"]["bad_lines"] for line in lines] == [0, 0]


def test_llm_asked_with_no_usable_model_stops_before_anything(task):
    with pytest.raises(cc.ChatCondenseError, match="chat-condense-llm"):
        _run(task, _tracks(BUCKET0), Client(targets=(FREE,)), mode="llm")
    assert not cc.path_beside(task.stable).exists()


def test_an_llm_reply_that_does_not_read_falls_the_bucket_back(task):
    with reporting.reporting_to(Recorder()) as recorder:
        record = _run(task, _tracks(LBUCKET0), Client(targets=(), listing=(LITE,), reply="I am not sure."))
    assert record.complete and record.buckets[("chat", 0)].fallback == "回答读不出"
    assert record.buckets[("chat", 0)].route == "literal" and recorder.warnings == ["chat-condense-fallback"]


def test_an_llm_call_that_fails_falls_the_bucket_back_or_stops_without_the_literal_match(task):
    record = _run(task, _tracks(LBUCKET0), Client(targets=(), listing=(LITE,), errors=[_failure("timeout")]))
    assert record.buckets[("chat", 0)].fallback.startswith("超时")
    cc.path_beside(task.stable).unlink()
    client = Client(targets=(), listing=(LITE,), errors=[_failure("quota"), _failure("quota")], drained=True,
                    literal=False)
    with pytest.raises(cc.ChatCondenseError, match="还有 2 桶没做：llm 模型组 condense-llm-default 的调用失败（组里没有"):
        _run(task, _tracks(LBUCKET0, LBUCKET1), client)
    saved = cc.read_record(task.stable)
    assert saved.route == "llm" and not saved.complete and not saved.buckets


def test_a_resumed_llm_task_asks_the_model_group_it_recorded(task):
    first = Client(targets=(), listing=(LITE,))
    _run(task, _tracks(LBUCKET0), first)
    path = cc.path_beside(task.stable)
    saved = json.loads(path.read_text(encoding="utf-8"))
    path.write_text(json.dumps({**saved, "model_group": "target:local-codex-gpt-6-luna", "complete": False}),
                    encoding="utf-8")
    again = Client(targets=(FREE,), listing=(LITE,))
    record = _run(task, _tracks(LBUCKET0, LBUCKET1), again, mode="decisions")
    assert record.route == "llm" and record.complete and len(again.calls) == 1
    assert set(again.groups) == {"target:local-codex-gpt-6-luna"}
    path.write_text(json.dumps({**saved, "model_group": "target:local-codex-gpt-6-luna", "complete": False,
                                "buckets": []}), encoding="utf-8")
    with pytest.raises(cc.ChatCondenseError, match="只能删掉"):  # a single model named: no group to end in literal
        _run(task, _tracks(LBUCKET0), Client(targets=(), listing=(LITE,), errors=[_failure("timeout")], literal=False))


def test_an_unexpected_error_in_one_lane_asks_no_further_bucket():
    import threading
    import time

    asked, lock = [], threading.Lock()

    def make(track, index, bucket):
        with lock:
            asked.append(index)
        if index == 0:
            raise RuntimeError("boom")
        time.sleep(0.05)
        return index

    with pytest.raises(RuntimeError, match="boom"):
        list(cc._made([("t", i, []) for i in range(20)], make, lanes=2))
    assert len(asked) <= 4


def test_without_the_literal_match_a_failed_lane_asks_no_further_bucket():
    asked = []

    def make(track, index, bucket):
        asked.append(index)
        if index == 0:
            raise cc._Failed("超时")
        return index

    with pytest.raises(cc._Failed):
        list(cc._made([("t", i, []) for i in range(20)], make, lanes=2, falls_back=False))
    assert len(asked) <= 4


def test_the_lanes_run_on_the_run_s_reporter():
    seen, outer = [], reporting.NullReporter()
    with reporting.reporting_to(outer):
        list(cc._made([("t", i, []) for i in range(4)], lambda t, i, b: seen.append(reporting.current_reporter()),
                      lanes=2))
    assert len(seen) == 4 and all(r is outer for r in seen)



def test_a_settled_bucket_asks_the_llm_nothing_and_keeps_every_comment(task):
    client = Client(targets=(), listing=(LITE,))
    record = _run(task, _tracks(BUCKET0, LBUCKET1), client)
    assert len(client.calls) == 1 and "70.0|マイクラ楽しみ" in client.calls[0][1]["content"]
    settled = record.buckets[("chat", 0)]
    assert (settled.route, settled.model, settled.scores) == ("llm", "", (None, None, None))
    assert settled.kept == (0, 1, 2) and settled.prompt_version == cc.llm_prompt().version

def test_a_bucket_settled_only_once_near_copies_go_asks_nothing_and_keeps_the_literal_match(task):
    """Five open comments, three once near-copies go, and a Super Chat: no call, the literal match's picks, and
    the Super Chat still shown."""
    bucket = [(10.0, "マイクラやる？"), (11.0, "マイクラやる？？"), (12.0, "かわいい"), (13.0, "かわいいー"),
              (14.0, "こんばんは"), (15.0, "スパチャ", "¥500")]
    client = Client(targets=(), listing=(LITE,))
    record = _run(task, _tracks(bucket, LBUCKET1), client)
    assert len(client.calls) == 1 and "70.0|マイクラ楽しみ" in client.calls[0][1]["content"]
    done = record.buckets[("chat", 0)]
    assert (done.model, done.scores) == ("", (None,) * 6) and done.kept == (0, 2, 4)
    shown = cc.condensed(_tracks(bucket, LBUCKET1), task.lines, record).tracks[0].items
    assert [i.text for i in shown if i.start < 60] == ["マイクラやる？", "かわいい", "こんばんは", "スパチャ"]


def test_a_dry_run_shows_a_bucket_the_general_llm_route_asks(task):
    assert cc.first_request(_tracks(BUCKET0, LBUCKET1), task.lines)["bucket"] == 1
    assert cc.first_request(_tracks(BUCKET0, BUCKET1), task.lines)["bucket"] == 0

# --- the buckets a window can show ---------------------------------------------------------------------------


def test_only_the_buckets_a_window_can_show_are_condensed(tmp_path):
    """A whole stream's chat behind a short clip: the minutes no window shows are neither asked nor kept (owner
    2026-11-24). A window shows chat from a minute before its clip to 30 s after; the edge windows' clips reach a
    minute past the transcript."""
    lines = [cc.Line(200.0, "はじめ", 201.0), cc.Line(300.0, "おわり", 305.0)]
    assert cc.seen_span(lines) == (200.0 - 60 - 60, 305.0 + 60 + 30)
    assert cc.seen_span([]) is None
    comments = [(float(minute * 60 + 5), f"コメント{minute}") for minute in range(12)]
    client = Client()
    with reporting.reporting_to(Recorder()):
        record = cc.run(_tracks(comments), lines, stable_json=tmp_path / "x-stable.json", mode=cc.MODE_AUTO,
                        client=lambda: client, counter=Counter(), artifact_dir=None, task_id="t")
    assert sorted(index for _track, index in record.buckets) == [1, 2, 3, 4, 5, 6]
    shown = cc.condensed(_tracks(comments), lines, record).tracks[0].items
    assert {int(item.start // 60) for item in shown} <= {1, 2, 3, 4, 5, 6}
    assert cc.first_request(_tracks(comments), lines)["bucket"] == 1


def test_a_task_without_a_line_condenses_nothing(tmp_path):
    with reporting.reporting_to(Recorder()):
        record = cc.run(_tracks(BUCKET0, BUCKET1), [], stable_json=tmp_path / "x-stable.json", mode=cc.MODE_AUTO,
                        client=lambda: Client(), counter=Counter(), artifact_dir=None, task_id="t")
    assert record.complete and not record.buckets


def test_a_row_that_takes_less_input_splits_the_request_further():
    prompt = cc.decisions_prompt()
    bucket = cc.numbered([SideItem(float(k), None, f"コメント{k}" * 10) for k in range(40)])
    request = cc.bucket_request(0, bucket, [], prompt)
    asker = cc._Asker(None, "", Counter(), 0, None, "t", prompt)
    whole = asker.billed(request.shared, request.questions)
    assert asker.parts(request) == 1
    shared = asker.billed(request.shared, ())
    for limit in (whole // 2, shared + (whole - shared) // 4):  # each part repeats the shared input
        small = cc._Asker(None, "", Counter(), 0, None, "t", prompt, input_limit=limit)
        parts = cc.dealt(request.questions, small.parts(request))
        assert len(parts) > 1 and all(small.billed(request.shared, part) <= limit for part in parts)
    rows = [SimpleNamespace(fact=SimpleNamespace(max_input_tokens=v)) for v in (50000, 0, 20000)]
    assert cc._input_limit(rows) == 20000 and cc._input_limit([]) == 0


def test_with_no_bucket_a_window_shows_no_route_is_chosen(tmp_path):
    def unreachable():
        raise AssertionError("no route to choose")

    off = Recorder()
    with reporting.reporting_to(off):
        record = cc.run(_tracks(BUCKET0), [cc.Line(900.0, "ずっと後", 901.0)], stable_json=tmp_path / "x-stable.json",
                        mode=cc.ROUTE_DECISIONS, client=unreachable, counter=Counter(), artifact_dir=None, task_id="t")
    assert record.complete and not record.buckets
    assert not cc.path_beside(tmp_path / "x-stable.json").exists(), "written, it would pin the route"
    assert off.notes == ["chat-track-unseen"], "a wrong --offset says so"
    client = Client()
    right = Recorder()
    with reporting.reporting_to(right):
        fixed = cc.run(_tracks(BUCKET0), LINES, stable_json=tmp_path / "x-stable.json", mode=cc.MODE_AUTO,
                       client=lambda: client, counter=Counter(), artifact_dir=None, task_id="t")
    assert fixed.route == cc.ROUTE_DECISIONS and client.calls, "the chat put right, a route is chosen"
    assert "chat-track-unseen" not in right.notes


def test_a_record_made_before_the_span_rule_resumes_without_asking(tmp_path):
    """A complete record holding buckets no window shows: resumed, those are dropped and nothing is asked."""
    stable = tmp_path / "x-stable.json"
    wide = [cc.Line(15.0, "はじめ", 16.0), cc.Line(80.0, "おわり", 81.0)]
    comments = BUCKET0 + BUCKET1 + [(float(minute * 60 + 5), f"コメント{minute}") for minute in range(2, 8)]
    with reporting.reporting_to(Recorder()):
        made = cc.run(_tracks(comments), [*wide, cc.Line(470.0, "ずっと後", 471.0)], stable_json=stable,
                      mode=cc.MODE_AUTO, client=lambda: Client(), counter=Counter(), artifact_dir=None, task_id="t")
    assert len(made.buckets) == 8
    with reporting.reporting_to(Recorder()):
        again = cc.run(_tracks(comments), wide, stable_json=stable, mode=cc.MODE_AUTO,
                       client=lambda: (_ for _ in ()).throw(AssertionError("asked")), counter=Counter(),
                       artifact_dir=None, task_id="t")
    assert sorted(i for _t, i in again.buckets) == [0, 1, 2]
    assert again.buckets[("chat", 1)] == made.buckets[("chat", 1)]
