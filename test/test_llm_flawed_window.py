"""`--accept-flawed` in the correction stage: a window whose retries ran out keeps what passed and shows the source
text for the rest (docs/llm_harness_behavior/validation-retry-and-merge.md「重试用尽之后照收」)."""

from __future__ import annotations

import json
import threading
from dataclasses import replace
from types import SimpleNamespace

import pytest

from finesub.llm.chunking import CorrectionBudget, SubtitleSegment, SubtitleWindow
from finesub.llm.client import LLMCallResult
from finesub.llm.content_filter import ContentFilterExhaustedError
from finesub.llm.output_protocol import (
    PLACEHOLDER_CELLS, correction_output_header, validate_correction_window_output)
from finesub.llm.prompt_variants import for_window, grouped_variant, resolve_variant
from finesub.llm.stages.correction import attempts
from finesub.llm.stages.correction.context import CorrectionRun
from finesub.llm.stages.correction.flawed import UNCORRECTED_NOTE, FlawedBatchError, salvage
from finesub.reporting import reporting_to
from finesub.subtitles.model import parse_srt

from .support.fakes import WarningRecorder
from .test_llm_parallel_windows import ScriptedClient, _run, _windows
from .test_llm_tracked_single_pass import _stable, _window as tracked_window

HEADER = "type|position|corrected_text|translation|conf|note"


def _plain(count=8, *, step=2.0, grouped=False):
    segments = [SubtitleSegment(str(100 + i), step * i, step * i + 1.5, f"これは{i}番目の台詞です。") for i in range(1, count + 1)]
    return SubtitleWindow("0001", segments, [], "even", CorrectionBudget(0, 0, 0, "test"), clip_start=0.0,
                          clip_end=step * count + 3, length_scale=1.0, grouped=grouped)


def _answer(*rows, header=HEADER):
    return "<translated>\n" + "\n".join([header, *rows]) + "\n</translated>"


def _good(n):
    return f"sub|{n}|これは{n}番目の台詞です。|第{n}句|high|"


def _sources(result):
    """Every source the answer accounts for, in order, each as often as it does."""
    kept = [source for row in result.segments for source in row.source_ids]
    return sorted([*kept, *result.discarded_ids], key=int)


def _accounted(made, window):
    assert made.validation.ok and _sources(made.validation) == list(window.source_ids)
    again = validate_correction_window_output(made.content, window, variant=resolve_variant("capableC"), flawed=True)
    assert again.ok  # as the ledger replays it
    return {row.source_ids: row for row in made.validation.segments}


def test_only_the_sources_no_passing_row_covers_show_their_own_text():
    window = _plain()
    made = salvage(_answer(_good(1), "discard|2|咳嗽", "sub|3|a|b", "sub|4,5|四五|四五|high|", "sub|7||没有原文|high|"),
                   window, resolve_variant("capableC"))
    rows = _accounted(made, window)
    assert made.uncorrected == ("103", "106", "107", "108") and made.validation.discarded_ids == ("102",)
    assert rows[("104", "105")].translation == "四五"
    shown = rows[("106",)]
    assert shown.corrected_text == shown.translation == "これは6番目の台詞です。"
    assert (shown.conf, shown.note) == ("low", UNCORRECTED_NOTE)


def test_a_slid_answer_and_an_overlong_merge_are_taken_as_they_are():
    from .test_llm_serial_shift import _answer as whole, _shifted, _window as window_of

    window, slid = window_of(30), whole(_shifted(30, 8, 10))
    wide, merged = _plain(4, step=30.0), _answer("sub|1,2|一二|一二|high|", _good(3), _good(4))
    for seen, answer, code in ((window, slid, "serial_shift"), (wide, merged, "long_merge")):
        strict = validate_correction_window_output(answer, seen, variant=resolve_variant("capableC"))
        assert [error.code for error in strict.errors] == [code]
        made = salvage(answer, seen, resolve_variant("capableC"))
        assert made.content == answer and made.uncorrected == ()


@pytest.mark.parametrize("answer", [
    "", "no block at all", "<translated>\nbroken\n</translated>",
    _answer(*(f"sub|{n}|text|text|high|" for n in range(1, 9))),
    _answer(*(f"sub|{n}|同じ行|同一行|high|" for n in range(1, 7))),  # a placeholder answer that also misses rows
])
def test_an_answer_that_is_none_shows_every_source_itself(answer):
    window = _plain()
    made = salvage(answer, window, resolve_variant("capableC"))
    rows = _accounted(made, window)
    assert made.uncorrected == tuple(window.source_ids) and len(rows) == 8
    assert not any(row.translation in PLACEHOLDER_CELLS for row in rows.values())


@pytest.mark.parametrize("name, grouped, tracked", [
    ("capableC", False, False), ("basicA", False, False), ("capableC", True, False), ("capableC", False, True),
    ("capableC-polish", False, False)])
def test_every_window_format_can_show_its_sources(name, grouped, tracked, tmp_path):
    window = tracked_window(_stable(tmp_path)) if tracked else _plain(grouped=grouped)
    variant = resolve_variant(name)
    made = salvage("", window, variant)
    served = for_window(grouped_variant(variant) if grouped else variant, window)
    assert correction_output_header(served) in made.content
    assert _sources(made.validation) == list(window.source_ids)
    assert validate_correction_window_output(made.content, window, variant=variant, flawed=True).ok


def test_a_tracked_answer_keeps_its_rows_with_or_without_the_spk_column(tmp_path):
    window = tracked_window(_stable(tmp_path))
    header = "type|position|spk|corrected_text|translation|conf|note"
    made = salvage("<tracks>\n@甲 = 甲\n</tracks>\n" + _answer(
        "sub|1|s9|a|甲|high|", "sub|2|s0|b|乙|high|", "sub|3|s1||丙|high|", header=header), window,
        resolve_variant("capableC"))
    assert made.uncorrected == ("3", "4") and "<tracks>" in made.content
    assert [row.spk for row in made.validation.segments] == ["s9", "s0", "", ""]
    bare = salvage(_answer("sub|1|a|甲|high|", "sub|2|b|乙|high|"), window, resolve_variant("capableC"))
    assert bare.uncorrected == ("3", "4")


def test_a_window_that_discards_almost_everything_shows_its_sources():
    window = _plain(40)
    answer = _answer(f"discard|{','.join(str(n) for n in range(1, 36))}|杂音", *(_good(n) for n in range(36, 41)))
    made = salvage(answer, window, resolve_variant("capableC"))
    assert made.uncorrected == tuple(window.source_ids) and made.validation.discarded_ids == ()


# --- the stage -----------------------------------------------------------------------------------------------


def _ledger(artifacts):
    return [json.loads(line) for line in (artifacts / "correction-windows.jsonl").read_text("utf-8").splitlines()]


def _texts(path):
    return [cue.text for cue in parse_srt(path.read_text(encoding="utf-8"))]


@pytest.mark.parametrize("continuity", ["serial", "parallel"])
def test_a_window_that_fails_is_accepted_and_replayed_only_with_the_flag(continuity, tmp_path, monkeypatch):
    options = dict(continuity=continuity, artifact_dir=tmp_path / "art", monkeypatch=monkeypatch,
                   windows=_windows(), max_retries_per_window=1, max_replacements_per_window=1)
    with pytest.raises(RuntimeError, match="failed validation"):
        _run(tmp_path, client=ScriptedClient(fail_marks=frozenset("二")), **options)

    client = ScriptedClient(fail_marks=frozenset("二"))
    reporter = WarningRecorder()
    with reporting_to(reporter):
        out = _run(tmp_path, client=client, accept_flawed=True, **options)
    assert _texts(out) == ["一", "第二段", "三", "四"]
    flawed = [record for record in _ledger(tmp_path / "art") if record.get("flawed")]
    assert [(record["flawed"]["uncorrected"], record["flawed"]["start"]) for record in flawed] == [(["2"], 2.0)]
    assert flawed[0]["flawed"]["reasons"]
    assert "correction-flawed" in reporter.codes()

    replay, kept = ScriptedClient(), WarningRecorder()
    with reporting_to(kept):
        _run(tmp_path, client=replay, accept_flawed=True, **options)
    assert replay.calls == [] and kept.codes().count("correction-flawed-kept") == 1
    asked_again = ScriptedClient()
    out = _run(tmp_path, client=asked_again, **options)
    assert len(asked_again.calls) == 1 and "二" in asked_again.calls[0] and _texts(out) == ["一", "二", "三", "四"]


@pytest.mark.parametrize("continuity", ["serial", "parallel"])
def test_of_a_window_split_in_two_only_the_bad_half_is_flawed(continuity, tmp_path, monkeypatch):
    """The whole window's answer is cut off, so it is split; one half then never passes."""
    class Client(ScriptedClient):
        def complete(self, role, messages, **kwargs):
            result = super().complete(role, messages, **kwargs)
            return replace(result, content="<translated>\n" + HEADER + "\n") if len(self.calls[-1]) == 4 else result

    options = dict(continuity=continuity, artifact_dir=tmp_path / "art", monkeypatch=monkeypatch, windows=_windows(None),
                   max_retries_per_window=0, max_replacements_per_window=0)
    assert len(options["windows"]) == 1
    out = _run(tmp_path, client=Client(fail_marks=frozenset("四")), accept_flawed=True, **options)
    leaves = {r["chunk_id"]: bool(r.get("flawed")) for r in _ledger(tmp_path / "art") if not r.get("split_into")}
    assert sorted(leaves.values()) == [False, True] and _texts(out)[0] == "一" and _texts(out)[-1] == "第四段"
    replay = Client()
    _run(tmp_path, client=replay, accept_flawed=True, **options)
    assert replay.calls == []
    again = Client()  # without the flag: the bad half alone
    assert _texts(_run(tmp_path, client=again, **options))[-1] == "四" and len(again.calls) == 1


@pytest.mark.parametrize("continuity", ["serial", "parallel"])
def test_a_run_whose_windows_mostly_fail_stops_and_is_not_retried(continuity, tmp_path, monkeypatch):
    options = dict(continuity=continuity, artifact_dir=tmp_path / "art", monkeypatch=monkeypatch, windows=_windows(),
                   max_retries_per_window=0, max_replacements_per_window=0, accept_flawed=True)
    assert len(options["windows"]) == 4
    with pytest.raises(FlawedBatchError, match="without") as stopped:
        _run(tmp_path, client=ScriptedClient(fail_marks=frozenset("一二三四")), **options)
    assert stopped.value.retryable is False
    # replays count neither way: once the model is mended the last window alone is asked, and the run finishes
    mended = ScriptedClient()
    _run(tmp_path, client=mended, **options)
    assert len(mended.calls) <= 1


def test_the_flag_is_for_answers_not_for_calls_that_failed(tmp_path, monkeypatch):
    class Offline:
        def complete(self, *args, **kwargs):
            raise ConnectionError("offline")

    with pytest.raises(ConnectionError):
        _run(tmp_path, continuity="serial", client=Offline(), monkeypatch=monkeypatch, artifact_dir=tmp_path / "art",
             accept_flawed=True)
    assert not [r for r in (tmp_path / "art").glob("correction-windows.jsonl") if "flawed" in r.read_text("utf-8")]


def _block(monkeypatch, *chunk_ids):
    real = attempts.run_injection_ladder

    def ladder(*, stage, **kwargs):
        if any(chunk_id in stage for chunk_id in chunk_ids):
            raise ContentFilterExhaustedError(stage, 3, model="fake")
        return real(stage=stage, **kwargs)

    monkeypatch.setattr(attempts, "run_injection_ladder", ladder)


@pytest.mark.parametrize("continuity", ["serial", "parallel"])
def test_windows_the_content_filter_blocks_do_not_stop_the_run(continuity, tmp_path, monkeypatch):
    """The material's doing, not the model's: three blocked at the start leave the rest to be corrected."""
    _block(monkeypatch, "0001", "0002", "0003")
    _run(tmp_path, continuity=continuity, client=ScriptedClient(), monkeypatch=monkeypatch, windows=_windows(),
         artifact_dir=tmp_path / "art", accept_flawed=True)
    assert {r["chunk_id"]: bool(r.get("flawed")) for r in _ledger(tmp_path / "art")} == {
        "0001": True, "0002": True, "0003": True, "0004": False}


def test_a_blocked_window_does_not_hide_that_the_answered_ones_fail():
    run = SimpleNamespace(_tally_lock=threading.Lock(), flawed_windows={}, answered_windows=0, answered_flawed=0)
    for number in range(3):
        CorrectionRun.note_accepted(run, f"b{number}", 4, blocked=True)
    CorrectionRun.note_accepted(run, "0001", 4)
    CorrectionRun.note_accepted(run, "0002", 4)
    with pytest.raises(FlawedBatchError, match="3 of the 3"):
        CorrectionRun.note_accepted(run, "0003", 4)
    assert len(run.flawed_windows) == 6


@pytest.mark.parametrize("accept", [False, True])
def test_a_window_the_content_filter_blocks_shows_its_sources(accept, tmp_path, monkeypatch):
    _block(monkeypatch, "0002")
    options = dict(continuity="serial", client=ScriptedClient(), monkeypatch=monkeypatch, windows=_windows(),
                   artifact_dir=tmp_path / "art", accept_flawed=accept)
    if not accept:
        with pytest.raises(ContentFilterExhaustedError):
            _run(tmp_path, **options)
        return
    _run(tmp_path, **options)
    record = next(r for r in _ledger(tmp_path / "art") if r["chunk_id"] == "0002")
    assert record["flawed"]["reasons"] == ["content_filter"]
    assert record["flawed"]["uncorrected"] == record["source_ids"]


def test_of_several_attempts_the_one_leaving_least_uncorrected_is_kept(tmp_path, monkeypatch):
    replies = [_answer("sub|1|一。|甲|high|", "sub|2|二。|乙|high|"), _answer("sub|1|一。|丙|high|"), "nothing"]

    class Client:
        def complete(self, role, messages, **kwargs):
            return LLMCallResult(content=replies.pop(0), role=role, model="fake", fallback_used=False,
                                 raw_response={"candidates": [{"finishReason": "STOP"}]}, variant="capableC")

    windows = _windows(None)
    assert len(windows) == 1
    out = _run(tmp_path, continuity="serial", client=Client(), monkeypatch=monkeypatch, windows=windows,
               artifact_dir=tmp_path / "art", accept_flawed=True, max_retries_per_window=0,
               max_replacements_per_window=2)
    assert _texts(out) == ["甲", "乙", "第三段", "第四段"]


# --- the preparation task ------------------------------------------------------------------------------------


def _chunked(tmp_path, runner, **kwargs):
    from finesub.llm.research import _run_chunked_research
    from finesub.llm.routing.profiles import DEFAULT_PROFILE

    from .support.fakes import FakeTokenCounter
    from .test_llm_research import _many_windows

    segments, windows = _many_windows()
    return _run_chunked_research(
        [[window] for window in windows[:3]], segments=segments, context_file=tmp_path / "research-context.json",
        extra_info="主播是甲", knowledge_root=tmp_path, knowledge_enabled=False, profile=DEFAULT_PROFILE,
        test_profile=True, task_artifact_dir=tmp_path / "art", task_id="t", research_runner=runner,
        token_counter=FakeTokenCounter(), collect_task_feedback=False, resume=True, client=object(),
        transcript_cap=1000, **kwargs)


def test_a_preparation_chunk_that_fails_leaves_the_notes_and_is_redone_without_the_flag(tmp_path):
    from finesub.llm.research import ResearchReplyError

    calls, broken = [], {"c02"}

    def runner(*, chunk_label, accept_flawed=False, **_):
        calls.append(chunk_label)
        if chunk_label in broken:
            raise ResearchReplyError("never parsed", "nonsense")
        return {"context_pack": {"general_context": {"overview": chunk_label}, "window_contexts": []},
                "keep_entries": [], "rounds": {}, "injected_entries": [], "token_report": {}}

    with pytest.raises(ResearchReplyError):
        _chunked(tmp_path, runner)
    calls.clear()
    reporter = WarningRecorder()
    with reporting_to(reporter):
        payload = _chunked(tmp_path, runner, accept_flawed=True)
    assert calls == ["c02", "c03"] and "research-flawed" in reporter.codes()
    assert payload["flawed"] == {"chunks": ["c02"]}
    assert "主播是甲" in json.dumps(payload["context_pack"], ensure_ascii=False)

    calls.clear()
    assert _chunked(tmp_path, runner, accept_flawed=True)["flawed"] and calls == []  # reused as it is
    broken.clear()
    assert "flawed" not in _chunked(tmp_path, runner) and calls[0] == "c02"


def test_a_preparation_whose_call_failed_stops_with_the_flag_too(tmp_path):
    def runner(**_):
        raise ConnectionError("offline")

    with pytest.raises(ConnectionError):
        _chunked(tmp_path, runner, accept_flawed=True)


@pytest.mark.parametrize("accept", [False, True])
def test_a_flawed_context_is_reused_only_with_the_flag(accept, tmp_path):
    from finesub.llm.correction_translation import _load_reusable_research_context

    path = tmp_path / "research-context.json"
    planning = {"stable_json_hash": "s"}
    path.write_text(json.dumps({"context_pack": {}, "planning": planning, "flawed": {"reasons": ["x"]}}), "utf-8")
    kept = WarningRecorder()
    with reporting_to(kept):
        pack = _load_reusable_research_context(path, expected_planning=planning, accept_flawed=accept)
    assert (pack is not None) is accept and ("research-flawed-kept" in kept.codes()) is accept


def test_the_task_report_lists_what_was_accepted_until_a_good_answer_replaces_it():
    from finesub.llm.task_report import render_task_report

    window = {"kind": "correction_window_flawed", "payload": {
        "chunk_id": "0002", "sources": 40, "reasons": ["serial_shift"], "uncorrected": ["7"], "start": 60, "end": 90}}
    chunk = {"kind": "research_flawed", "payload": {"chunk": "c02", "reasons": ["unparsed_reply"]}}
    text = render_task_report([window, chunk])
    assert "## Accepted With Flaws" in text
    assert "Window 0002 (01:00-01:30): serial_shift; 1 of 40" in text and "Preparation task c02" in text
    mended = [{"kind": "correction_window_response", "payload": {"chunk_id": "0002", "validation_ok": True}},
              {"kind": "prepare_task_request", "payload": {"session": "prepare-t1-c02-attempt0", "parse_error": ""}}]
    assert "Accepted With Flaws" not in render_task_report([window, chunk, *mended])
