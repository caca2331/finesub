"""Telemetry's readers (`finesub.telemetry.collect`) and de-identifying rules (`finesub.telemetry.deid`).

The fixtures copy the shapes real runs write (`task-artifacts.jsonl` records, the window ledger, the run metadata,
the aligned and diarization JSON) and plant the things telemetry must never ship -- file names, paths, subtitle
text, URLs, key labels, proxy addresses, validation messages, user-chosen config names -- everywhere they occur.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from finesub.telemetry import collect, deid

FILE_NAME = "alice_holiday_video.mkv"
WIN_PATH = "C:\\Users\\alice\\model"
SENTENCE = "Alice whispered the secret recipe to Bob"
URL = "https://www.youtube.com/watch?v=aliceSecretVid"
KEY_LABEL = "alice-personal-key"
PROVIDER_URL = "https://alice-gateway.example.com/v1"
PROXY = "user:pass@1.2.3.4:7890"
VALIDATION = "row 7 repeats id 0007: Alice said the code word"
UNKNOWN_KEY = "alice_typo_key"
POOL = "alicepool"
STYLE = "AliceCasualStyle"
SENTINELS = (FILE_NAME, WIN_PATH, SENTENCE, URL, KEY_LABEL, PROVIDER_URL, PROXY, VALIDATION, UNKNOWN_KEY, POOL,
             STYLE, "alice", "Alice", "1.2.3.4", "SecretVid")

SINCE = datetime(2026, 12, 14, 10, 0, 0, tzinfo=timezone.utc)
OLD = (SINCE - timedelta(days=3)).isoformat()


def _at(seconds: int) -> str:
    return (SINCE + timedelta(seconds=seconds)).isoformat()


AGY = ("local-agy-media-gemini-3_8-flash", "LOCAL_AGY", "gemini-3.8-flash")
CUSTOM = ("custom-gw-model", PROVIDER_URL, "my-org/finetuned-7b")


def _media_route() -> dict:
    """Video sent in high resolution, and downgraded: `client` marks the candidates it sent to, not the decision."""
    route = _route(AGY, CUSTOM, answered=CUSTOM[0], failure="quota")
    for candidate in route["candidates"]:
        candidate.update(video_resolution_tier="high_only", media_downgrade="video->audio")
    route["candidates"][0]["media_downgrade"] = WIN_PATH
    return route


def _route(*targets: tuple[str, str, str], answered: str = "", failure: str = "") -> dict:
    candidates = []
    for target_id, _tier, _model in targets:
        if target_id == answered:
            candidates.append({"target_id": target_id, "outcome": "success", "agent_transport": "per-window",
                               "estimate_calibration": {"fact_id": "f", "ratio": 0.9, "token_scale": 1.0}})
        elif failure:
            candidates.append({"target_id": target_id, "outcome": "failed", "failure_kind": failure,
                               "reason": f"quota on {KEY_LABEL} via {PROXY}"})
    return {
        "policy_id": "agent-text-preferred",
        "native_search": True,
        "difficulty": "quality",
        "effective_chain": [{"target_id": target_id, "provider_tier": tier, "model": model,
                             "backend": "local_agent" if tier.startswith("LOCAL") else "openai_compat"}
                            for target_id, tier, model in targets],
        "candidates": candidates,
    }


def _agy_attempt(input_tokens: int, cached: int, output: int, thinking: int, **extra) -> dict:
    return {
        "backend": "local_agent", "driver": "agy", "driver_version": "1.4.2", "target_id": AGY[0],
        "thinking_reported": True, "elapsed_sec": 12.5, "api_key_name": KEY_LABEL,
        "isolation": {"codex_home": WIN_PATH, "conversation_root": WIN_PATH},
        "final_text_tail": SENTENCE,
        "usage": {"input_tokens": input_tokens, "cached_input_tokens": cached, "output_tokens": output,
                  "reasoning_output_tokens": thinking, "source": "agy_step_events"},
        **extra,
    }


def _api_attempt(**extra) -> dict:
    return {"backend": "openai_compat", "target_id": CUSTOM[0], "elapsed_sec": 3.25, "api_key_name": KEY_LABEL,
            "keepalive": {"requests": 2, "total_input_tokens": 50, "cached_input_tokens": 40,
                          "uncached_input_tokens": 10},
            **extra}


def _usage(uncached: int, cached: int, output: int, thinking: int = 0) -> dict:
    return {"uncached_input_tokens": uncached, "cached_input_tokens": cached, "total_input_tokens": uncached + cached,
            "output_tokens": output, "thinking_tokens": thinking, "total_output_tokens": output + thinking}


def _record(kind: str, payload: dict, created_at: str) -> dict:
    from finesub.llm.validation_codes import with_codes

    return {"task_id": FILE_NAME, "kind": kind, "payload": with_codes(payload), "created_at": created_at}


def _records() -> list[dict]:
    from finesub.llm.validation_codes import coded

    window = {"chunk_id": "0001", "boundary_reason": "plan", "source_ids": ["0001", "0002"],
              "budget": {"token_counter": "tokcount-local", "subtitle_input_tokens": 900}}
    old = [
        _record("correction_window_response", {
            "chunk_id": "0009", "attempt": 0, "model": "old-model-should-not-appear",
            "usage": _usage(77777, 0, 10), "validation_ok": True, "route_decision": _route(AGY, answered=AGY[0]),
            "execution_attempts": [_agy_attempt(77777, 0, 10, 0)]}, OLD),
        _record("proofread", {"status": "done", "windows": 99}, OLD),
    ]
    new = [
        _record("task_graph", {"strategy": "batched", "strategy_source": "default", "fast": False,
                               "executed_by": "harness", "grant": {"knowledge": "read", "search": "local",
                                                                   "style": True}}, _at(1)),
        _record("fast_decision", {"enabled": False, "mode": "auto", "reason": SENTENCE,
                                  "subtitle_input_tokens": 2400}, _at(1)),
        _record("style_selection", {"intent": "auto", "outcome": "selected", "key": STYLE, "reason": SENTENCE,
                                    "rev": 3}, _at(2)),
        _record("knowledge_preinjection", {"included": [STYLE, "Alice Bakery"], "tokens": 320, "truncated": [],
                                           "dropped": ["Alice Cafe"], "source": WIN_PATH}, _at(2)),
        _record("prepare_task_request", {
            "call": "prepare_task_request", "attempt": 0, "model": AGY[2], "usage": _usage(1000, 400, 50),
            "input_components": {"transcript_input_tokens": 1200}, "response_content": SENTENCE,
            "route_decision": _route(AGY, answered=AGY[0]),
            "execution_attempts": [_agy_attempt(1000, 400, 50, 20)]}, _at(3)),
        _record("correction_search_results", {
            "chunk_id": "0001", "queries": [SENTENCE],
            "executed": [{"provider": "tavily", "query": SENTENCE, "urls": [URL], "has_answer": True,
                          "item_count": 3, "fallbacks": [{"provider": "exa", "reason": "quota",
                                                          "key_id": KEY_LABEL}]},
                         {"provider": "exa", "query": SENTENCE, "error": f"HTTP 500 at {URL}"}]}, _at(4)),
        _record("api_call", {"category": "gemini_file_upload", "filename": FILE_NAME, "file_id": "files/abc"},
                _at(4)),
        _record("api_call", {"category": "web_extract", "urls": [URL],
                             "executed": [{"provider": "tavily", "url": URL, "content_chars": 900}]}, _at(4)),
        # Window 1: a custom provider answered (keep-alives beside it), after agy spent and gave up.
        # The request turn delivered at once: the same call as the window response below, not counted twice.
        _record("correction_query_response", {
            "chunk_id": "0001", "attempt": 0, "delivered": True, "fallback_used": True,
            "route_decision": _media_route()}, _at(9)),
        _record("correction_window_response", {
            "chunk_id": "0001", "attempt": 0, "model": CUSTOM[2], "window": window,
            "usage": _usage(3000, 1000, 400, 100), "validation_ok": True, "voided_rows": 1,
            "finish_reason": "STOP", "fallback_used": True, "response_content": SENTENCE,
            "input_components": {"csv_input_tokens": 900, "preceding_context_tokens": 300,
                                 "advice_ledger_tokens": 50, "knowledge_injection_tokens": 200,
                                 "media_input_tokens": 1500, "expected_output_tokens": 500,
                                 "max_output_tokens": 8192},
            "output_limit_check": {"limited": False, "max_output_tokens": 8192},
            "pacing_score": {"normalized_penalty": 0.02, "passed": True, "critical_rows": 0, "minor_rows": 2,
                             "rows": [{"source_ids": ["0001"], "penalty": 1.0}]},
            "request": {"audio_file": {"filename": FILE_NAME, "file_id": "files/abc"}},
            "route_decision": _media_route(),
            "execution_attempts": [_agy_attempt(2000, 100, 900, 600), _api_attempt()]}, _at(10)),
        # Window 2, first half: answered, failed validation, retried.
        _record("correction_window_response", {
            "chunk_id": "0002-a", "attempt": 0, "model": WIN_PATH,
            "window": {**window, "chunk_id": "0002-a", "boundary_reason": "split_retry_first_half"},
            "usage": _usage(2500, 0, 300), "validation_ok": False, "output_limited": True,
            "validation_errors": [coded("repeat_id", VALIDATION), coded("empty_text", VALIDATION)],
            "route_decision": _route(AGY, answered=AGY[0]),
            "execution_attempts": [_agy_attempt(2500, 0, 300, 0)]}, _at(20)),
        _record("correction_window_retry", {"chunk_id": "0002", "reason": "output_limited_split_in_half",
                                            "failed_window": window}, _at(21)),
        _record("correction_window_call_error", {
            "chunk_id": "0003", "attempt": 0, "error_type": "LLMIPRiskError",
            "error": f"IP risk warning from {PROXY} for {FILE_NAME}",
            "route_decision": _route(AGY, failure="rate_limit"),
            "execution_attempts": [_agy_attempt(700, 0, 80, 40)]}, _at(22)),
        _record("correction_window_call_error", {
            "chunk_id": "0004", "attempt": 0, "error_type": "PermissionDenied",
            "error": f"403 PERMISSION_DENIED: file {FILE_NAME}", "route_decision": _route(AGY)}, _at(23)),
        _record("correction_window_cached", {"chunk_id": "0005", "reused_from": WIN_PATH,
                                             "source_ids": ["0010"]}, _at(24)),
        _record("correction_window_proofread", {
            "chunk_id": "0001", "status": "applied", "errors": [VALIDATION, VALIDATION],
            "error_codes": ["draft_fails", "proofread_position"], "flagged": ["0001"],
            "changes": [{"position": "1", "before": [SENTENCE, ""], "after": [SENTENCE, ""], "note": SENTENCE}],
            "rounds": [{"round": 0, "response_content": SENTENCE}]}, _at(25)),
        _record("speaker_judge_response", {
            "call": "speaker_judge-0001.2-attempt0", "model": AGY[2], "usage": _usage(500, 0, 300, 200),
            "agent_repair_rounds": 2, "repair_exhausted": True, "prompt_version": "speaker-judge-v27",
            "route_decision": _route(AGY, answered=AGY[0]),
            "execution_attempts": [_agy_attempt(500, 0, 300, 200)]}, _at(30)),
        _record("speaker_judge_report", {
            "windows": 3, "judged": 3, "reused": 0, "failed": 0, "pending": 0, "moved": 5, "shape": "tracked",
            "acts": {"join": 1, "may_join": 0, "drop": 2}, "new_tracks": ["S9"],
            "dropped": [{"row": "0004", "why": SENTENCE}], "line_merges": 3, "cue_splits": 1, "merges_unread": 0,
            "merges_refused": {"too long": 2, "hole": 1, SENTENCE: 1}}, _at(31)),
        _record("correction_mode", {"mode": "three-pass", "shape": "tracked", "windows": 3, "joined": 4,
                                    "dropped": 1, "without_pass1": ["0003"], "reason": SENTENCE,
                                    "refused": {"rows": 2, "seconds": 0}}, _at(32)),
        _record("content_filter_ladder", {"stage": "correction", "level": 2, "attempts": 3,
                                          "dropped_units": [{"kind": "kb", "stable_id": STYLE}],
                                          "identified_units": [], "avoided_models": [WIN_PATH]}, _at(33)),
        _record("proofread_response", {
            "call": "proofread-0001-attempt0", "model": AGY[2], "usage": _usage(400, 0, 60, 30),
            "route_decision": _route(AGY, answered=AGY[0]),
            "execution_attempts": [_agy_attempt(400, 0, 60, 30)]}, _at(34)),
        _record("proofread", {"status": "done", "windows": 3, "reused": 0, "failed": [], "stopped": "",
                              "changes": [{"category": 1, "corrected": [SENTENCE], "why": SENTENCE},
                                          {"category": 3, "corrected": [SENTENCE]},
                                          {"category": 3, "translation": [SENTENCE]}]}, _at(35)),
        _record("knowledge_update_apply_report", {"chunk": 1, "knowledge_report": {
            "applied": [{"entry": "Alice Bakery", "op": "add"}], "skipped": [], "committed": True,
            "conflicts": [{"entity": "Alice", "reason": SENTENCE}], "rolled_back": False}}, _at(36)),
        _record("kb_name_check", {"route": "local", "lines": 4,
                                  "sent": [{"subject": "Alice", "line": SENTENCE, "clues": [{"url": URL}]}],
                                  "batches": [{"status": "applied", "search": {"pages": 3, "queries": 5,
                                                                               "queries_failed": 1}}],
                                  "dropped": {"not_found": 2}}, _at(37)),
        _record("final_srt", {"path": WIN_PATH + "\\" + FILE_NAME, "excerpt": SENTENCE, "raw_path": FILE_NAME,
                              "postprocess": {"profile": 0, "applied_profiles": [3, 4], "segment_count": 120,
                                              "overlaps_fixed": 2, "trimmed_lines": 5, "squeezed_cues": [7, 8], "input_path": WIN_PATH,
                                              "t2s_converted": False}}, _at(40)),
    ]
    return old + new


def _write_task(root: Path) -> Path:
    artifacts = root / "task.llm-artifacts"
    artifacts.mkdir(parents=True)
    with (artifacts / collect.TASK_ARTIFACTS).open("w", encoding="utf-8") as handle:
        for record in _records():
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        handle.write("{torn line\n")
        handle.write(json.dumps({"kind": "proofread", "payload": {"status": "no-time"}}) + "\n")
    (artifacts / collect.RESOLVED_SWITCHES).write_text(json.dumps({
        "switches": {"media": "audio", "retrieval": "local", "difficulty": "quality", "continuity": "serial",
                     "knowledge": "read", "parallel_windows": 2},
        "sources": {"media": "explicit", "retrieval": "preset:night-preset", "difficulty": "default",
                    "knowledge": "explicit", "parallel_windows": "default"},
        "active_preset": "night-preset"}), encoding="utf-8")
    (artifacts / collect.CORRECTION_MODE).write_text(json.dumps({
        "version": 1, "mode": "three-pass", "proofread": True, "reason": SENTENCE, "speaker_judge": "text",
        "length_scale": 1.2, "length_scale_source": "style", "correct_only": False, "source_language": "ja",
        "inline_proofread": True, "side_tracks": False}), encoding="utf-8")
    (artifacts / collect.AGENT_SESSION_USAGE).write_text(json.dumps({"sessions": [
        {"provider_tier": "LOCAL_AGY", "model": AGY[2], "lane": 1, "mode": "pseudo", "label": KEY_LABEL,
         "usage": _usage(9000, 8000, 700)}]}), encoding="utf-8")
    with (artifacts / collect.WINDOW_LEDGER).open("w", encoding="utf-8") as handle:
        for record in (
            {"chunk_id": "0001", "content": SENTENCE, "variant": "capableC-grouped", "prompt_version": "v6"},
            {"chunk_id": "0001", "content": SENTENCE, "variant": "capableC-grouped",
             "prompt_version": "zh-subtitle-correction-tracked-v13", "redo": {"signals": ["unmerged"], "chosen": "retry",
                                                       "retry_error": SENTENCE},
             "degeneration": {"signals": ["unmerged"]}, "over_cap_rows": [["0001", "0002"]],
             "edits": {"rows": 10, "merged_rows": 2, "edited_rows": 3, "dropped_lines": 1, "note": SENTENCE},
             "injected_entries": [STYLE]},
            {"chunk_id": "0009", "content": SENTENCE, "variant": "old-variant", "prompt_version": "old"},
        ):
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    # Written during the run (the clock of whoever runs the test may be before SINCE).
    during = (SINCE + timedelta(minutes=1)).timestamp()
    for path in artifacts.iterdir():
        os.utime(path, (during, during))
    return artifacts


def _fresh_records() -> list[dict]:
    return [record for record in _records() if record["created_at"] != OLD]


def test_llm_section_reads_this_run_only(tmp_path: Path) -> None:
    artifacts = _write_task(tmp_path)
    out = collect.llm_section(artifacts, since=SINCE)

    dumped = json.dumps(out, ensure_ascii=False)
    assert "old-model-should-not-appear" not in dumped and "77777" not in dumped and "old-variant" not in dumped
    assert out["results"]["pass3"]["windows"] == 3  # the old run's report (99 windows) is not this run's
    # A record without a readable time is skipped, not taken as this run's.
    assert "no-time" not in dumped
    # Everything after the start is reported.
    later = collect.llm_section(artifacts, since=SINCE + timedelta(seconds=30))
    assert {call["kind"] for call in later["calls"]} == {"speaker_judge", "proofread"}


def test_llm_section_settings_results_and_problems(tmp_path: Path) -> None:
    out = collect.llm_section(_write_task(tmp_path), since=SINCE)
    settings, results, problems = out["settings"], out["results"], out["problems"]

    assert settings["difficulty"] == "quality" and settings["parallel_windows"] == 2
    assert settings["switch_sources"]["retrieval"] == "preset"
    assert settings["preset"] == "night-preset" and settings["preset_kind"] == "custom"
    assert settings["mode"] == "three-pass" and settings["pass3"] is True and settings["inline_proofread"] is True
    assert settings["style_mode"] == "auto" and settings["style_outcome"] == "selected"
    assert settings["execution_policy"] == "agent-text-preferred" and settings["native_search"] is True
    assert settings["grant"] == {"knowledge": "read", "search": "local", "style": True}
    assert settings["search_providers"] == ["exa", "tavily"] and settings["subtitle_tokens"] == 2400
    assert settings["calibration"]["samples"] >= 1

    correction = results["correction"]
    assert correction["windows_answered"] == 1 and correction["windows_reused"] == 1
    assert correction["retries"] == {"output_limited_split_in_half": 1} and correction["voided_rows"] == 1
    assert correction["three_pass"]["joined"] == 4 and correction["three_pass"]["without_pass1"] == 1
    ledger = correction["ledger"]
    assert ledger["variants"] == {"capableC-grouped": 1} and ledger["prompt_versions"] == {"zh-subtitle-correction-tracked-v13": 1}
    assert ledger["redo"] == {"windows": 1, "signals": {"unmerged": 1}, "chosen": {"retry": 1}}
    assert ledger["edits"] == {"rows": 10, "merged_rows": 2, "edited_rows": 3, "dropped_lines": 1}
    assert results["inline_proofread"]["fallback_codes"] == {"draft_fails": 1, "proofread_position": 1}
    assert settings["video_high_resolution_calls"] == 1 and settings["media_downgraded_calls"] == 1
    assert results["pass3"]["changes"] == {"1": 1, "3": 2}
    assert results["inline_proofread"]["status"] == {"applied": 1}
    assert results["speaker_judge"]["acts"] == {"join": 1, "may_join": 0, "drop": 2}
    assert results["speaker_judge"]["line_merges"] == 3 and results["speaker_judge"]["cue_splits"] == 1
    # a reason outside the merge step's fixed ones ships as `other`, never as written
    assert results["speaker_judge"]["merges_refused"] == {"hole": 1, "other": 1, "too_long": 2}
    assert results["search"]["search"]["providers"] == {"exa": 1, "tavily": 1}
    assert results["search"]["search"]["failed"] == 1 and results["search"]["search"]["fallbacks"] == 1
    assert results["search"]["extract"]["count"] == 1
    assert results["content_filter"]["max_level"] == 2 and results["content_filter"]["dropped_units"] == 1
    assert results["knowledge"]["update"]["applied"] == 1 and results["knowledge"]["update"]["conflicts"] == 1
    assert results["knowledge"]["name_check"]["local_search"]["queries"] == 5
    assert results["knowledge"]["preinjection"]["entries"] == 2
    assert results["postprocess"]["trimmed_lines"] == 5 and results["postprocess"]["squeezed_cues"] == 2

    assert problems["failure_kinds"] == {"quota": 1, "rate_limit": 1}
    assert problems["call_errors"] == {"LLMIPRiskError": 1, "PermissionDenied": 1}
    assert problems["ip_risk"] == 1 and problems["gemini_file_403"] == 1 and problems["fallbacks"] == 1
    assert problems["validation"]["correction_window"] == {"failed": 1, "codes": {"empty_text": 1, "repeat_id": 1}}


def test_llm_calls_follow_the_token_books(tmp_path: Path) -> None:
    from finesub.llm import token_books

    out = collect.llm_section(_write_task(tmp_path), since=SINCE)
    calls = out["calls"]

    # Same total as the task report's books over this run's records.
    bookings = token_books.book(_fresh_records())
    for key, name in (("total_input_tokens", "input"), ("output_tokens", "output"), ("thinking_tokens", "thinking")):
        assert sum(call.get("usage", {}).get(name, 0) for call in calls) == sum(b.tokens[key] for b in bookings)

    answer = next(call for call in calls if call["kind"] == "correction_window" and call["role"] == "call"
                  and call.get("window") == 1)
    assert answer["model"] == "my-org/finetuned-7b"
    assert answer["channel"] == {"tier": deid.URL, "backend": "openai_compat"}
    assert answer["usage"] == {"uncached_in": 3000, "cache_read": 1000, "input": 4000, "output": 400,
                               "thinking": 100}
    assert answer["input_composition"] == {"csv_input": 900, "preceding_context": 300, "advice_ledger": 50,
                                           "knowledge_injection": 200, "media_input": 1500}
    assert answer["expected_output"] == 500 and answer["max_output"] == 8192 and answer["fallback"] is True
    assert answer["prompt_version"] == "zh-subtitle-correction-tracked-v13" and answer["variant"] == "capableC-grouped"
    assert answer["duration_sec"] == 3.25 and answer["finish_reason"] == "stop"
    roles = [call["role"] for call in calls if call.get("window") == 1 and call["kind"] == "correction_window"]
    assert sorted(roles) == ["call", "keepalive", "unanswered"]
    unanswered = next(call for call in calls if call["role"] == "unanswered" and call.get("window") == 1)
    assert unanswered["channel"] == {"tier": "LOCAL_AGY", "backend": "local_agent", "agent": "agy",
                                     "agent_version": "1.4.2"}

    half = next(call for call in calls if call.get("half"))
    assert half["window"] == 2 and half["validated"] is False and half["hit_output_cap"] is True
    assert half["validation_codes"] == {"empty_text": 1, "repeat_id": 1}
    # The model is the route's answering target's (`token_books.answering_target`), not the record's own field.
    assert half["model"] == AGY[2]
    failed = [call for call in calls if call.get("error")]
    assert {call["error"] for call in failed} == {"LLMIPRiskError", "PermissionDenied"}
    assert all(call["answered"] is False for call in failed)
    judge = next(call for call in calls if call["kind"] == "speaker_judge")
    assert judge["window"] == 1 and judge["stage"] == "speaker judge"
    assert judge["agent_repair_rounds"] == 2 and judge["repair_exhausted"] is True
    assert judge["prompt_version"] == "speaker-judge-v27"
    assert out["agent_sessions"] == [{"channel": {"tier": "LOCAL_AGY"}, "model": AGY[2], "mode": "pseudo",
                                      "lane": 1, "usage": {"uncached_in": 9000, "cache_read": 8000,
                                                           "input": 17000, "output": 700}}]


def test_side_files_of_an_earlier_run_are_not_reported(tmp_path: Path) -> None:
    artifacts = _write_task(tmp_path)
    old = (SINCE - timedelta(hours=1)).timestamp()
    for name in (collect.AGENT_SESSION_USAGE, collect.RESOLVED_SWITCHES, collect.CORRECTION_MODE):
        os.utime(artifacts / name, (old, old))

    out = collect.llm_section(artifacts, since=SINCE)
    assert "agent_sessions" not in out
    assert "preset" not in out["settings"]
    # Written once per task and followed on resume: read whenever this run did any LLM work.
    assert out["settings"]["mode"] == "three-pass"
    # A run that left no record and wrote nothing reports nothing.
    assert collect.llm_section(artifacts, since=SINCE + timedelta(days=1)) == {}


def _metadata_files(root: Path) -> Path:
    meta = root / "talk-metadata.json"
    meta.write_text(json.dumps({
        "schema_version": 1, "task_id": FILE_NAME, "source": URL, "run_count": 2,
        "cloud_asr": {"at": "2026-12-14T10:00:00.000+00:00", "backend": "mai2", "calls": [
            {"directory": "mai2", "sent": 3, "cached": 2, "audio_sec": 3600.04},
            {"directory": "mai2-repair", "failed": 1, "unsent": 4, "sent": 0},
            {"directory": WIN_PATH, "sent": 9}, {"directory": "mai2-other", "sent": "many"}]},
        "scratch_files": [WIN_PATH + "\\" + FILE_NAME],
        "timing": {"stages": {"download": {"status": "executed", "elapsed_sec": 4.5},
                              "asr": {"status": "executed", "elapsed_sec": 63.0, "cpu_sec": 250.0,
                                      "wall_cpu_ratio": 0.25},
                              "stabilize": {"status": "reused"}},
                   "total_sec": 300.5},
        "tools": {"ffmpeg": {"path": WIN_PATH, "version": "7.1"}},
        "workers": {"batch": {"download": 2, "asr": 1, "llm": 2},
                    "vocal_separation": {"accel": "jit", "amp": True, "device": "cuda", "effective": 2,
                                         "sample_rate": 44100, "model_path": WIN_PATH}},
        "audio_coverage": {"audio_sec": 1800.0, "speech_sec": 1476.0, "ratio": 0.82, "intervals": 593},
        "raw_srt_postprocess": {"overlaps_fixed": 3, "flash_extended": 1, "trimmed_lines": 0, "path": WIN_PATH},
        "asr_context": {"level": "names", "entries": ["Alice Bakery"], "terms": [{"term": SENTENCE}]},
        "completed_stage": "final-srt", "completed_output": WIN_PATH,
        "llm_rounds": [{"round": f"correction-{FILE_NAME}", "elapsed_sec": 1.0}],
    }), encoding="utf-8")
    (root / "talk-aligned.json").write_text(json.dumps({
        "segments": [{"text": SENTENCE, "lang": "ja", "start": 0.0, "end": 1.0},
                     {"text": SENTENCE, "lang": "ja", "start": 1.0, "end": 2.0},
                     {"text": SENTENCE, "lang": "en", "start": 2.0, "end": 3.0}],
        "metadata": {
            "vad": {"backend": "vad-energy-score-local120", "device": "cpu",
                    "silero_assist": {"intervals": 593, "ghost_dropped": 11, "device": "cuda"}},
            "asr_align": {
                "backend": "fw-refine", "model": WIN_PATH, "device": "cuda:0", "language": None,
                "gpu_tier": "standard_large_vram", "gpu_limit_gb": 10.0, "asr_decode_batch": 4,
                "fw_refine": {"ct2_flash_attention": True}, "audio_duration": 1800.0,
                "vad_prefix": {"path": FILE_NAME, "reused": False},
                "qwen_verify": {"model": WIN_PATH, "device": "cuda:0", "suspects": 19, "gaps_recovered": 3,
                                "qwen_gap_recoveries": [{"text": SENTENCE}]},
                "recovery": {"abnormal_groups": 5, "note": SENTENCE, "source": FILE_NAME},
                "lang_redecode": {"device": "cuda", "mode": "redecode", "triggers": 2, "model": WIN_PATH},
                "segment_time_repairs": [{"text": SENTENCE}],
                "timing": {"vad_sec": 3.1, "asr_align_sec": 52.7, "total_sec": 62.4},
                "asr_phases": {"asr": {"decode": {"calls": 392, "inclusive_s": 114.6, "exclusive_s": 114.5}}},
                "asr_coverage": [{"text": SENTENCE}],
            },
            "joint_asr": {"backend": "mai2", "model": "mai-transcribe", "via": "vercel", "segments": 10,
                          "overlap_cues": 4, "row_splits": 2, "root_relabels": 5, "aab_relabels": 1,
                          "rows": "mai2", "rows_model": "mai-transcribe-2", "events": {"short": 1}, "log": [SENTENCE], "aligner_error": f"failed on {FILE_NAME}"},
        },
    }), encoding="utf-8")
    (root / "talk-diar.json").write_text(json.dumps({
        "metadata": {"backend": "nemotron3", "model": WIN_PATH, "track_count": 3, "segment_overlap_ratio": 0.15,
                     "reproducible": False, "parameters": {"path": WIN_PATH}},
        "tracks": [{"track": "S1", "text": SENTENCE}]}), encoding="utf-8")
    return meta


def test_side_track_kinds_ship_codes_and_counts_only(tmp_path: Path) -> None:
    artifacts = _write_task(tmp_path)
    tracks = tmp_path / "talk-side-tracks.json"
    tracks.write_text(json.dumps({"schema_version": 2, "tracks": [
        {"id": "film", "kind": "media", "source": "user", "label": FILE_NAME, "language": "ja", "audio": "present",
         "reliability": SENTENCE, "items": [{"start": 0, "end": 1, "text": SENTENCE}] * 3},
        {"id": "chat", "kind": "chat", "source": "my_friend_rip", "label": SENTENCE, "language": "Alice_fansub",
         "items": [{"time": 0, "text": SENTENCE, "author": "Alice"}]},
        {"id": "x", "kind": "chat", "source": WIN_PATH, "language": "zh-Hans", "items": []},
        {"id": "y", "kind": "chat", "language": "ja-carlfan", "items": []}]}), encoding="utf-8")
    out = collect.llm_section(artifacts, since=SINCE, side_tracks_json=tracks)

    # `source` and the language are typed by the user: anything outside the fixed set ships as `other`.
    assert out["settings"]["side_track_kinds"] == [
        {"kind": "media", "source": "user", "audio": "present", "language": "ja", "items": 3},
        {"kind": "chat", "source": "other", "language": "other", "items": 1},
        {"kind": "chat", "source": "other", "language": "zh-Hans"}, {"kind": "chat", "language": "other"}]
    shipped = json.dumps(out["settings"]["side_track_kinds"])
    assert "Alice" not in shipped and "friend" not in shipped


def test_merge_refusal_codes_cover_the_merge_step_s_reasons() -> None:
    import inspect
    import re

    from finesub.llm.stages.speaker_judge import merge_step

    source = inspect.getsource(merge_step)
    reasons = set(re.findall(r'refuse\(merge, "([^"]+)"\)', source))
    reasons |= set(re.findall(r'"act": "merge", "line": line\[:80\], "why": "([^"]+)"', source))
    assert reasons == set(collect._MERGE_REFUSALS)


def test_side_track_values_match_the_side_track_module() -> None:
    from finesub.llm.side_tracks import tracks

    assert collect._SIDE_TRACK_VALUES["kind"] == {tracks.KIND_MEDIA, tracks.KIND_CHAT}
    assert collect._SIDE_TRACK_VALUES["audio"] == {tracks.AUDIO_PRESENT, tracks.AUDIO_ABSENT, tracks.AUDIO_PARTIAL}
    assert "user" in collect._SIDE_TRACK_VALUES["source"]
    assert tracks.add_track.__kwdefaults__["source"] == "user"


def test_transcription_section(tmp_path: Path) -> None:
    out = collect.transcription_section(_metadata_files(tmp_path), since=SINCE)
    run, asr, diar = out["run"], out["asr"], out["diarization"]

    assert "run_count" not in run  # shipped once, as `outcome.run_count` (`record._count_run`)
    assert run["completed_stage"] == "final-srt" and run["total_sec"] == 300.5
    assert run["stages"]["asr"] == {"status": "executed", "elapsed_sec": 63.0, "cpu_sec": 250.0,
                                    "wall_cpu_ratio": 0.25}
    assert run["stages"]["stabilize"] == {"status": "reused"}
    assert run["workers"]["separator"]["sample_rate"] == 44100 and "model_path" not in run["workers"]["separator"]
    assert run["asr_context"] == {"level": "names", "entries": 1, "terms": 1}
    assert run["raw_srt_postprocess"] == {"overlaps_fixed": 3, "flash_extended": 1}
    assert asr["backend"] == "fw-refine" and asr["model"] == deid.LOCAL_PATH and asr["device"] == "cuda"
    assert asr["language"] == "auto" and asr["decode_batch"] == 4 and asr["flash_attention"] is True
    assert asr["qwen_verify"] == {"suspects": 19, "gaps_recovered": 3, "on": True, "device": "cuda"}
    assert asr["recovery"] == {"abnormal_groups": 5}
    assert asr["lang_redecode"] == {"device": "cuda", "mode": "redecode", "triggers": 2}
    assert asr["phases"] == {"asr.decode": {"calls": 392, "sec": 114.5}}
    assert asr["detected_languages"] == {"ja": 0.667, "en": 0.333} and asr["segments"] == 3
    assert asr["joint"] == {"backend": "mai2", "model": "mai-transcribe", "via": "vercel", "segments": 10,
                            "overlap_cues": 4, "row_splits": 2, "root_relabels": 5, "aab_relabels": 1,
                            "rows": "mai2", "rows_model": "mai-transcribe-2",
                            "events": {"short": 1}, "aligner_failed": True,
                            "calls": {"mai2": {"sent": 3, "cached": 2, "audio_sec": 3600.0},
                                      "mai2-repair": {"unsent": 4, "failed": 1}}}
    assert diar == {"backend": "nemotron3", "model": deid.LOCAL_PATH, "speakers": 3, "overlap_ratio": 0.15,
                    "reproducible": False}


RAW_SRT = """1
00:00:00,000 --> 00:00:00,500
Hello there

2
00:00:01,000 --> 00:00:03,000
<i>This line is a bit longer than ten</i>

3
00:00:05,000 --> 00:00:13,000
ok
"""

FINAL_SRT = """\ufeff1
00:00:00,000 --> 00:00:01,500
你好，世界
Hello world

2
00:00:02,000 --> 00:00:06,000
这是一行比较长的中文字幕内容一共二十个字左右吧
"""


def test_subtitle_shape(tmp_path: Path) -> None:
    raw, final = tmp_path / "raw.srt", tmp_path / "final.srt"
    raw.write_text(RAW_SRT, encoding="utf-8")
    final.write_text(FINAL_SRT, encoding="utf-8")

    assert collect.subtitle_shape(raw) == {
        "cues": 3, "duration_sec": {"<1": 1, "2-4": 1, ">7": 1},
        "chars": {"latin": {"1-10": 2, "21-40": 1}}, "mean_chars": {"latin": 13.0},
    }
    shape = collect.subtitle_shape(final)
    assert shape["cues"] == 2 and shape["duration_sec"] == {"1-2": 1, "4-7": 1}
    assert shape["chars"] == {"cjk": {"1-5": 1, "21-30": 1}, "latin": {"1-10": 1}}
    assert "Hello" not in json.dumps(shape, ensure_ascii=False)
    assert collect.subtitle_shape(tmp_path / "missing.srt") == {}


def _config() -> dict:
    return {
        "api": {"proxy": PROXY},
        "telemetry": {"enabled": False},
        "llm": {"preset": "night-preset", "presets": {"night-preset": {"bindings": {"x": PROVIDER_URL}}},
                UNKNOWN_KEY: 1},
        "providers": {"tavily": True, "alice_provider": False},
        "pools": {POOL: {"keys": [KEY_LABEL]}},
        "runtime": {"auto_repair": False},
        "mystery_section": {"value": SENTENCE},
    }


def test_config_keys_names_known_keys_only() -> None:
    out = collect.config_keys(_config())

    assert out["keys"] == ["api.proxy", "llm.preset", "llm.presets", "pools", "providers.tavily",
                           "runtime.auto_repair", "telemetry.enabled"]
    # The unknown [llm] key, the unknown provider and the unknown table.
    assert out["unknown_key_count"] == 3
    assert out["pool_count"] == 1 and out["preset_count"] == 1
    assert collect.config_keys(None) == {} and collect.config_keys({}) == {}


def test_fixed_llm_keys_match_what_settings_lets_through() -> None:
    from finesub import settings

    assert collect.FIXED_KEYS["llm"] == settings._READ_ELSEWHERE["llm"]


def test_cloud_asr_calls_are_this_runs_even_when_the_stage_failed(tmp_path: Path) -> None:
    """A stage that failed midway wrote no `-aligned.json` but its requests are in the sidecar; a sidecar an
    earlier run wrote says nothing about this one."""
    meta = tmp_path / "talk-metadata.json"
    cloud = {"at": "2026-12-14T10:05:00+00:00", "backend": "moss-pro",
             "calls": [{"directory": "moss-pro", "sent": 2, "unsent": 1, "audio_sec": 7200.0}]}
    meta.write_text(json.dumps({"cloud_asr": cloud}), encoding="utf-8")
    out = collect.transcription_section(meta, since=SINCE)
    assert out["asr"] == {"joint": {"backend": "moss-pro",
                                    "calls": {"moss-pro": {"sent": 2, "unsent": 1, "audio_sec": 7200.0}}}}
    assert collect.transcription_section(meta, since=SINCE.replace(hour=11)) == {}


def test_nothing_identifying_is_shipped(tmp_path: Path) -> None:
    outputs = {
        "llm": collect.llm_section(_write_task(tmp_path / "a"), since=SINCE),
        "transcription": collect.transcription_section(_metadata_files(tmp_path), since=SINCE),
        "config": collect.config_keys(_config()),
        "names": [deid.fold_name(value) for value in (WIN_PATH, PROVIDER_URL, PROXY, URL)],
        "proxy": deid.proxy_scheme(PROXY),
        "site": deid.site_of(URL),
    }
    raw = tmp_path / "raw.srt"
    raw.write_text(RAW_SRT.replace("Hello there", SENTENCE), encoding="utf-8")
    outputs["subtitles"] = collect.subtitle_shape(raw)

    dumped = json.dumps(outputs, ensure_ascii=False)
    for sentinel in SENTINELS:
        assert sentinel not in dumped, sentinel
    assert outputs["llm"]["calls"] and outputs["transcription"]["asr"] and outputs["config"]["keys"]


def test_readers_never_raise(tmp_path: Path) -> None:
    garbage = tmp_path / "x-metadata.json"
    garbage.write_text("[1, 2", encoding="utf-8")
    assert collect.llm_section(tmp_path / "missing", since=SINCE) == {}
    assert collect.llm_section(tmp_path, since=datetime(2026, 1, 1)) == {}  # a naive time reads as UTC
    assert collect.transcription_section(garbage, since=SINCE) == {}
    assert collect.transcription_section(tmp_path / "missing-metadata.json", since=SINCE) == {}
    assert collect.config_keys({"llm": "not a table", "providers": 3}) == {"unknown_key_count": 1}


@pytest.mark.parametrize("value, expected", [
    ("large-v3-turbo", "large-v3-turbo"),
    ("Systran/faster-whisper-large-v3", "Systran/faster-whisper-large-v3"),
    ("gemini-3.8-flash", "gemini-3.8-flash"),
    ("qwen3:8b", "qwen3:8b"),
    (WIN_PATH, deid.LOCAL_PATH),
    ("D:/models/whisper", deid.LOCAL_PATH),
    ("/home/bob/models/x", deid.LOCAL_PATH),
    ("~/models/x", deid.LOCAL_PATH),
    ("./model", deid.LOCAL_PATH),
    ("../model", deid.LOCAL_PATH),
    ("models/whisper/large", deid.LOCAL_PATH),
    ("https://example.com/v1", deid.URL),
    ("http://10.0.0.2:8080", deid.URL),
    ("ws://host", deid.URL),
    (PROXY, deid.URL),
    ("someone@mail.example.com", deid.URL),
    ("claude-sonnet-5-5@20261001", "claude-sonnet-5-5@20261001"),  # a Vertex version pin is a model name
    ("192.168.1.50:11434", deid.URL),
    ("10.0.0.5:8080/v1", deid.URL),
    ("user:pass@localhost:8080", deid.URL),
    ("alice@intranet", deid.URL),
    ("localhost:11434", deid.URL),
    ("gemma-3.1.2", "gemma-3.1.2"),
])
def test_fold_name(value: str, expected: str) -> None:
    assert deid.fold_name(value) == expected


def test_fold_name_folds_a_name_that_exists_on_disk(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "my-local-model").mkdir()
    monkeypatch.chdir(tmp_path)
    assert deid.fold_name("my-local-model") == deid.LOCAL_PATH


def test_proxy_site_exception_and_tiers() -> None:
    assert [deid.proxy_scheme(value) for value in (
        "http://u:p@1.2.3.4:80", "HTTPS://proxy", "socks5h://x:1080", "socks4://x", "ftp://x", PROXY, "", None,
    )] == ["http", "https", "socks", "socks", "other", "other", "other", "other"]
    assert [deid.site_of(value) for value in (
        URL, "https://youtu.be/abc", "https://m.bilibili.com/video/BV1", "b23.tv/xyz", "https://www.twitch.tv/v/1",
        "https://www.nicovideo.jp/watch/sm9", "https://x.com/a/status/1", "https://twitter.com/a",
        "https://www.tiktok.com/@a/video/1", "https://www.douyin.com/video/1", "https://vimeo.com/1",
        "https://soundcloud.com/a/b", "https://example.com/youtube.com", "not a url", "",
    )] == ["youtube", "youtube", "bilibili", "bilibili", "twitch", "niconico", "x", "x", "tiktok", "douyin",
           "vimeo", "soundcloud", "other", "other", "other"]
    assert deid.exception_name("LLMIPRiskError", "finesub.llm.client") == "LLMIPRiskError"
    assert deid.exception_name("ValueError", "builtins") == "ValueError"
    assert deid.exception_name("JSONDecodeError", "json.decoder") == "JSONDecodeError"
    assert deid.exception_name("ReadTimeout", "httpx._exceptions") == "httpx"
    assert deid.exception_name("OutOfMemoryError", "torch.cuda") == "torch"
    assert deid.exception_name("Bad Name!", "finesub") == "finesub"
    assert [deid.size_tier(value, deid.VRAM_GB_EDGES) for value in (2, 4, 7.9, 16, 100, None, "x", True)] == [
        "<4", "4-6", "6-8", "16-24", "80+", "", "", ""]


def test_file_names_match_their_writers() -> None:
    from finesub.llm.correction_mode import MODE_FILENAME, WINDOW_CACHE_FILENAME
    from finesub.llm.exchange_metadata import AGENT_SESSION_USAGE_FILENAME
    from finesub.llm.knowledge.base import TASK_ARTIFACT_FILENAME
    from finesub_bootstrap.artifacts import RESOLVED_SWITCHES_FILENAME

    assert (collect.TASK_ARTIFACTS, collect.RESOLVED_SWITCHES, collect.CORRECTION_MODE, collect.AGENT_SESSION_USAGE,
            collect.WINDOW_LEDGER) == (TASK_ARTIFACT_FILENAME, RESOLVED_SWITCHES_FILENAME, MODE_FILENAME,
                                       AGENT_SESSION_USAGE_FILENAME, WINDOW_CACHE_FILENAME)


def test_importing_the_collectors_loads_no_heavy_stack() -> None:
    src = Path(collect.__file__).resolve().parents[2]
    code = ("import sys, finesub.telemetry.collect, finesub.telemetry.deid; "
            "heavy = [m for m in ('torch', 'ctranslate2', 'finesub.llm.client') if m in sys.modules]; "
            "print(heavy); sys.exit(1 if heavy else 0)")
    env = {**os.environ, "PYTHONPATH": str(src)}
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, timeout=120)
    assert result.returncode == 0, result.stdout + result.stderr


def test_refusals_of_every_stage_reach_the_validation_counts(tmp_path: Path) -> None:
    """Pass 3 and the speaker judge write a `<stage>_validation` record per refused reply
    (`validation_codes.record_refusal`); inline proofread keeps its verdict in its response record."""

    from finesub.llm.validation_codes import coded, record_refusal

    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    record_refusal(artifacts, "proofread", FILE_NAME, "proofread-1", [coded("proofread_category", VALIDATION)])
    record_refusal(artifacts, "speaker_judge", FILE_NAME, "judge-1",
                   [coded("json_parse", VALIDATION), coded("missing_rows", VALIDATION)])
    from finesub.llm.knowledge.base import append_task_artifact

    append_task_artifact(artifacts, kind="correction_proofread_response", task_id=FILE_NAME, payload={
        "call": "correction-0001-proofread1", "model": AGY[2], "usage": _usage(10, 0, 5),
        "validation_ok": False, "validation_errors": [coded("proofread_position", VALIDATION)]})
    out = collect.llm_section(artifacts, since=datetime.now(timezone.utc) - timedelta(minutes=1))
    validation = out["problems"]["validation"]
    assert validation["proofread"] == {"failed": 1, "codes": {"proofread_category": 1}}
    assert validation["speaker_judge"] == {"failed": 1, "codes": {"json_parse": 1, "missing_rows": 1}}
    assert validation["correction_proofread"] == {"failed": 1, "codes": {"proofread_position": 1}}
    assert VALIDATION not in json.dumps(out, ensure_ascii=False)


def test_a_third_party_call_error_ships_as_its_package(tmp_path: Path) -> None:
    from finesub.llm.token_books import append_call_error

    class ReadTimeout(Exception):
        pass

    ReadTimeout.__module__ = "httpx._exceptions"
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    append_call_error(artifacts, "proofread_call_error", FILE_NAME, "proofread-1", ReadTimeout(SENTENCE))
    out = collect.llm_section(artifacts, since=datetime.now(timezone.utc) - timedelta(minutes=1))
    assert out["problems"]["call_errors"] == {"httpx": 1}
    assert SENTENCE not in json.dumps(out, ensure_ascii=False)
