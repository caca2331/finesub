"""Cloud ASR in production: the lines (`speech/joint/lines.py`), MOSS Pro's timing (`moss_timing.py`), the
"cloud task" helper and the task's speaker rows, and the pipeline's cloud branch end to end with the service
replaced. The adapters themselves are `test_speech_joint.py`."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from finesub.speech.joint import lines as L
from finesub.speech.joint import moss_timing as T
from finesub.speech.joint import sbd
from finesub.speech.joint import stage as joint_stage
from finesub.speech.joint import whisper_align
from finesub.speech.joint.model import Transcript, Unit, turns_from_units
from finesub.speech.postprocessing import segmentation as seg

from .support.fakes import WarningCodeRecorder


PARAMS = seg.split_params_for_length_scale(1.0)
#: Bound at import, before any fixture swaps it for a stand-in.
_REAL_SBD_LOADED = sbd.loaded
_REAL_TRANSCRIBE = joint_stage.transcribe

def unit(start, end, text, speaker="A"):
    return {"start": start, "end": end, "text": text, "speaker": speaker}


# --- lines ---------------------------------------------------------------------------------------------------


def test_units_keep_a_latin_word_or_number_inside_cjk_text_whole():
    assert L.units_of("第一个bug。拿20分，3.5倍 Hide Together") == [
        "第", "一", "个", "bug。", "拿", "20", "分，", "3.5", "倍", "Hide", "Together"]


def test_an_email_with_an_apostrophe_is_one_unit():
    assert L.units_of("联系o'connor@example.com。") == ["联", "系", "o'connor@example.com。"]


def test_units_keep_an_accented_word_an_email_and_a_url_whole():
    assert L.units_of("我喝了café的naïve咖啡") == ["我", "喝", "了", "café", "的", "naïve", "咖", "啡"]
    assert L.units_of("邮箱foo.bar@example.com，网址https://example.com/a?b=1。见www.x.org/p）好") == [
        "邮", "箱", "foo.bar@example.com，", "网", "址", "https://example.com/a?b=1。", "见", "www.x.org/p）", "好"]


def test_pieces_of_plain_ascii_and_plain_cjk_are_as_before():
    """The accent/e-mail/URL widening (2026-12) changes nothing for text without them."""
    import re

    before = re.compile(r"[A-Za-z0-9]+(?:['.\-][A-Za-z0-9]+)*|.", re.S)
    for text in ("rock'n'roll 3.8 non-heinous U.S. jstv.com A-1 (ok) 1,000 10:30 #tag",
                 "第一个bug。拿20分，3.5倍", "出てギミクが作用する。斜め45度、OK？", "「長夜月」・ー《原神》"):
        assert L._PIECE.findall(text) == before.findall(text)


# The next two tests pin nagisa's split word by word ("ギミク" is out of its vocabulary), as x86 gives it. nagisa is
# a BiLSTM, and CI's macOS job runs it on Apple Silicon: a word split differently there is float jitter, noise rather
# than a defect (owner 2026-12-07). If that job goes red here alone, loosen the assertion to what jitter cannot move
# (the groups spell the text, a particle stays with its word, as the te-form test below does) and note the
# difference here; `L.groups` stays as it is.
def test_japanese_words_split_by_nagisa_and_spell_the_text():
    pytest.importorskip("nagisa")
    ja = "出てギミクが作用する。斜め45度、OK？"
    assert [w for w, _ in L._words(ja)] == ["出", "て", "ギミク", "が", "作用", "する。", "斜め", "45", "度、", "OK？"]
    assert "".join(w for w, _ in L._words(ja)) == "".join(L.units_of(ja))  # nagisa's ？ -> ? does not leak
    assert L.japanese(ja) and not L.japanese("我们今天来玩原神") and not L.japanese("长夜月・ー")


def test_japanese_groups_keep_particles_auxiliaries_and_compounds_with_their_word():
    pytest.importorskip("nagisa")
    text = "なんか最初は出てギミクが作用するファーストコンタクト、ちょっと待ってください"
    units = [unit(k, k + 0.5, u) for k, u in enumerate(L.units_of(text))]
    got = L.groups(units, text, language=None)
    assert [g["text"] for g in got] == ["なんか", "最初は", "出て", "ギミクが", "作用する", "ファーストコンタクト、",
                                        "ちょっと", "待ってください"]
    assert (got[1]["start"], got[1]["end"]) == (units[3]["start"], units[5]["end"])
    zh = "我们今天来玩原神"
    zh_units = [unit(k, k + 0.5, u) for k, u in enumerate(L.units_of(zh))]
    assert L.groups(zh_units, zh, language=None) == zh_units
    stray = "我们今天来玩原神の新角色"  # kana in a Chinese task: by character, as in Chinese
    stray_units = [unit(k, k + 0.5, u) for k, u in enumerate(L.units_of(stray))]
    assert L.groups(stray_units, stray, language="zh") == stray_units


@pytest.mark.parametrize("text, cut_before, glued_to", [
    ("ゲームで遊ぶ", "遊ぶ", None),  # で after a noun is the case particle: a cut may go before the verb
    ("本を読んで遊ぶ", None, "読んで遊ぶ"),  # a te-form keeps the verb after it
    ("ちょっと待ってください", None, "待ってください"),
    ("急に走り出すんだ", None, "走り出すんだ"),  # a compound verb is one word
])
def test_japanese_groups_tell_the_te_form_from_the_case_particle(text, cut_before, glued_to):
    pytest.importorskip("nagisa")
    got = [g["text"] for g in L.groups([unit(k, k + 0.5, u) for k, u in enumerate(L.units_of(text))], text,
                                       language="ja")]
    assert "".join(got) == text
    if cut_before:
        assert any(g.startswith(cut_before) for g in got)
    if glued_to:
        assert glued_to in got


def test_japanese_groups_keep_the_text_when_nagisa_would_change_it_or_a_word_starts_inside_a_unit():
    pytest.importorskip("nagisa")
    for text in ("ｶﾞﾝﾀﾞﾑ見たよ", "これは3.5倍だね"):  # half-width kana: nagisa changes the length; 3.5 is one unit
        units = [unit(k, k + 0.5, u) for k, u in enumerate(L.units_of(text))]
        got = L.groups(units, text, language="ja")
        assert "".join(g["text"] for g in got) == text
        cuts = lambda xs: {sum(len(x["text"]) for x in xs[:k]) for k in range(len(xs) + 1)}
        assert cuts(got) <= cuts(units)  # a group edge is always a unit edge: no unit is split
    assert any("3.5" in g["text"] for g in got)


def test_dp_words_fold_punctuation_and_space_latin_words_only():
    words = L.dp_words([unit(0.0, 0.4, "Hello"), unit(0.4, 0.45, "!"), unit(0.5, 0.9, "world"),
                        unit(1.0, 1.2, "こん"), unit(1.2, 1.4, "ばんは")], duration=10)
    assert [w["word"] for w in words] == ["Hello!", "world", "こん", "ばんは"]
    assert [w["space_before"] for w in words] == [False, True, False, False]


def test_ungrid_pulls_abutting_words_apart_and_leaves_a_step_back_alone():
    out = L.ungrid([{"start": 0.0, "end": 0.5}, {"start": 0.5, "end": 1.0}, {"start": 0.2, "end": 0.3}])
    assert out[0]["end"] == pytest.approx(0.5 - L.GRID_GAP)
    assert out[1]["end"] == 1.0


def test_word_lines_keep_every_word_once_and_never_mix_speakers():
    units, t = [], 0.0
    for k in range(40):
        speaker = "A" if (k // 7) % 2 == 0 else "B"
        units.append(unit(t, t + 0.3, f"w{k}", speaker))
        t += 0.35 + (1.2 if k % 11 == 10 else 0.0)
    lines, vad = L.word_lines(units, duration=t + 1, params=PARAMS, language="en")
    words = [w["word"] for line in lines for w in line["words"]]
    assert words == [u["text"] for u in units]
    for line in lines:
        assert {u["speaker"] for u in units if u["text"] in {w["word"] for w in line["words"]}} == {line[L.LINE_SPEAKER]}
        assert all(key not in w for w in line["words"] for key in ("speaker", "seam"))
    assert vad and all(a["end"] < b["start"] for a, b in zip(vad, vad[1:]))


def test_speaker_runs_follow_the_order_given():
    runs = L.speaker_runs([unit(0, 1, "a", "A"), unit(5, 6, "b", "A"), unit(2, 3, "c", "B"),
                           unit(3, 4, "d", None), unit(4, 5, "e", None), unit(7, 8, "f", "A")])
    assert [[w["text"] for w in r] for r in runs] == [["a", "b"], ["c"], ["d", "e"], ["f"]]


def _talk(speaker, start, n, step=0.35):
    return [unit(start + k * step, start + k * step + 0.3, f"{speaker}{start:g}.{k}", speaker) for k in range(n)]


def test_gemini_turns_each_run_their_own_dp_and_overlap_rather_than_interleave():
    # Gemini's output order: A's long turn, then B's backchannel that was said during it, then A again.
    a, b, a2 = _talk("A", 0.0, 30), _talk("B", 3.0, 2), _talk("A", 12.0, 8)
    lines, _vad = L.word_lines(a + b + a2, duration=20, params=PARAMS, language="en", per_turn=True)
    turn_of = {u["text"]: k for k, turn in enumerate((a, b, a2)) for u in turn}
    for line in lines:
        assert len({turn_of[w["word"]] for w in line["words"]}) == 1  # no line takes words from two turns
    assert [line["start"] for line in lines] == sorted(line["start"] for line in lines)
    b_line = next(line for line in lines if line[L.LINE_SPEAKER] == "B")
    assert (b_line["start"], [w["word"] for w in b_line["words"]]) == (3.0, ["B3.0", "B3.1"])
    assert any(line[L.LINE_SPEAKER] == "A" and line["start"] < b_line["start"] < line["end"] for line in lines)
    assert [w["word"] for line in lines if line[L.LINE_SPEAKER] == "A" for w in line["words"]] == \
        [u["text"] for u in a + a2]


def test_mai2_is_one_dp_by_start():
    a, b = _talk("A", 0.0, 6), _talk("B", 2.2, 6)
    lines, _vad = L.word_lines(a + b, duration=10, params=PARAMS, language="en")
    words = [w["word"] for line in lines for w in line["words"]]
    assert words == [u["text"] for u in sorted(a + b, key=lambda u: u["start"])]  # interleaved by time


#: MAI2-shaped words (start, end, text, speaker): two speakers abutting within 0.03 s, a zero-length word inside a
#: line, a pause, a tail.
MAI2_WORDS = [
    (0.00, 0.40, "Hello", "S01"), (0.45, 0.80, "there", "S01"), (0.85, 1.00, "my", "S01"), (1.05, 1.50, "friend.", "S01"),
    (1.53, 1.70, "Hi", "S02"), (1.75, 1.90, "how", "S02"), (1.90, 1.90, "are", "S02"), (1.95, 2.40, "you?", "S02"),
    (2.42, 2.70, "Fine,", "S01"), (2.75, 3.20, "thanks.", "S01"),
    (5.00, 5.30, "Good", "S02"), (5.35, 5.45, "to", "S02"), (5.50, 6.00, "hear.", "S02"),
    (6.02, 6.30, "Yes.", "S01"),
]


def test_mai2_comes_out_unchanged_across_the_overlap_rules(tmp_path):
    """MAI2's words never overlap, so the per-speaker passes must leave its products as the code before the overlap
    rules (24cc1c1d) wrote them: the stable lines and both raw SRTs below are that code's output -- but for the
    minimum display (`[postprocess] min_display_seconds`), which holds the short last line "Yes." to 0.6 s; the
    word SRT is left without it."""
    from finesub import stages
    from finesub.speech.postprocessing import stabilization
    from finesub.subtitles.model import parse_srt

    units = [unit(s, e, t, k) for s, e, t, k in MAI2_WORDS]
    segments, vad = L.word_lines(units, duration=8.0, params=PARAMS, language="en")
    paths = stages.default_pipeline_paths(tmp_path / "x.wav", tmp_path / "x.srt")
    paths.aligned_json.write_text(json.dumps({
        "segments": segments, "vad_timeline": {"intervals": vad, "pause_hints": {"scorer": [], "padding": []}},
        "metadata": {"asr_align": {"backend": "mai2", "language": "en", "audio_duration": 8.0}}}), encoding="utf-8")
    stabilization.run_asr_stabilize(paths.aligned_json, output_path=paths.stable_json, profile=-1)
    stable = json.loads(paths.stable_json.read_text(encoding="utf-8"))["segments"]
    assert [(s["start"], s["end"], s["text"], s["line_speaker"], [(w["start"], w["end"]) for w in s["words"]])
            for s in stable] == [
        (0.0, 1.5, "Hello there my friend.", "S01", [(0.0, 0.4), (0.45, 0.8), (0.85, 1.0), (1.05, 1.5)]),
        (1.53, 2.4, "Hi how are you?", "S02", [(1.53, 1.7), (1.75, 1.9), (1.9, 1.91), (1.95, 2.4)]),
        (2.42, 3.2, "Fine, thanks.", "S01", [(2.42, 2.7), (2.75, 3.2)]),
        (5.0, 6.0, "Good to hear.", "S02", [(5.0, 5.3), (5.35, 5.45), (5.5, 6.0)]),
        (6.02, 6.3, "Yes.", "S01", [(6.02, 6.3)]),
    ]

    def raw(word):
        if paths.raw_srt.exists():
            paths.raw_srt.unlink()
        stages._write_raw_srt(paths, word=word, postprocess_profile=0, empty_cues=False)
        return [(c.start, c.end, c.text) for c in parse_srt(paths.raw_srt.read_text(encoding="utf-8"))]

    assert raw(False) == [(0.0, 1.53, "Hello there my friend."), (1.53, 2.42, "Hi how are you?"),
                          (2.42, 3.5, "Fine, thanks."), (5.0, 6.02, "Good to hear."), (6.02, 6.62, "Yes.")]
    assert raw(True) == [
        (0.0, 0.45, "Hello"), (0.45, 0.85, "there"), (0.85, 1.05, "my"), (1.05, 1.53, "friend."), (1.53, 1.75, "Hi"),
        (1.75, 1.9, "how"), (1.9, 1.95, "are"), (1.95, 2.42, "you?"), (2.42, 2.75, "Fine,"), (2.75, 3.5, "thanks."),
        (5.0, 5.35, "Good"), (5.35, 5.5, "to"), (5.5, 6.02, "hear."), (6.02, 6.6, "Yes."),
    ]


def test_mai2_lines_widen_into_the_gaps_only():
    def line(start, end):
        return {"start": start, "end": end, "text": "x", "words": [{"start": start, "end": (start + end) / 2},
                                                                    {"start": (start + end) / 2, "end": end}]}

    # 0.5 s to the next line, then 0.15 s (the end takes 0.1, the start the 0.05 left), then abutting, then the audio end.
    lines = [line(0.05, 1.0), line(1.5, 2.0), line(2.15, 3.0), line(3.0, 3.95)]
    out = L.widened(lines, pad=0.1, duration=4.0)
    assert [(l["start"], l["end"]) for l in out] == [(0.0, 1.1), (1.4, 2.1), (2.1, 3.0), (3.0, 4.0)]
    assert [(l["words"][0]["start"], l["words"][-1]["end"]) for l in out] == [(l["start"], l["end"]) for l in out]
    assert out[0]["words"][0]["end"] == 0.525  # inner word edges stay
    assert lines[0]["start"] == 0.05  # the input is not touched


def test_widening_never_shrinks_a_line_or_adds_words():
    # Overlapping lines keep their overlapping edges; a line already past the audio's end keeps its end.
    out = L.widened([{"start": 0.0, "end": 1.0, "text": "a"}, {"start": 0.9, "end": 4.2, "text": "b"}],
                    pad=0.1, duration=4.0)
    assert [(l["start"], l["end"]) for l in out] == [(0.0, 1.0), (0.9, 4.2)]
    assert all("words" not in l for l in out)
    assert L.widened([{"start": 1.0, "end": 2.0, "text": "c", "words": []}], pad=0.1, duration=4.0) == [
        {"start": 0.9, "end": 2.1, "text": "c", "words": []}]


def test_mai2_and_scribe_lines_are_widened_and_chinese_takes_clause_evidence(cloud_source, tmp_path, monkeypatch):
    from finesub.speech.joint import scribe
    from finesub.stages import run_pipeline

    cloud_source, _calls = cloud_source
    seen = []
    real = L.widened
    monkeypatch.setattr(L, "widened", lambda lines, **kw: seen.append(len(lines)) or real(lines, **kw))
    records = {}
    for backend, language in (("mai2", "en"), ("gemini-transcribe", "en"), ("scribe", "en"), ("scribe", "zh"),
                              ("mai2", "zh"), ("gemini-transcribe", "zh")):
        paths = run_pipeline(cloud_source, output_path=tmp_path / f"{backend}-{language}" / "talk.srt",
                             stage="raw-srt", asr=backend, language=language)
        aligned = json.loads(paths.aligned_json.read_text(encoding="utf-8"))
        records[backend, language] = aligned["metadata"][joint_stage.METADATA_KEY]
        if backend == "mai2":  # the derived VAD is the widened words'
            vad = aligned["vad_timeline"]["intervals"]
            for s in aligned["segments"]:
                assert any(v["start"] <= s["start"] and s["end"] <= v["end"] for v in vad), s
    assert len(seen) == 4
    assert records["mai2", "en"]["edge_pad"] == [L.MAI2_EDGE_PAD, L.MAI2_EDGE_PAD]
    assert records["scribe", "en"]["edge_pad"] == [scribe.START_PAD, 0.0]
    assert "edge_pad" not in records["gemini-transcribe", "en"]
    assert all(record["sentence_boundary_model"] for record in records.values())
    for backend in ("mai2", "gemini-transcribe", "scribe"):
        assert records[backend, "zh"]["clause_bonus"] == L.CLAUSE_BONUS and "clause_bonus" not in records[backend, "en"]


def test_the_sentence_boundary_model_is_tried_once_and_a_failure_builds_the_lines_without_it(
        cloud_source, tmp_path, monkeypatch):
    from finesub.stages import run_pipeline

    cloud_source, _calls = cloud_source
    # Only the fixture's stand-in model goes back to the real `loaded` (with a load that fails below); a blanket
    # `monkeypatch.undo()` would also drop the suite's autouse isolation and read the developer's config and `.env`.
    monkeypatch.setattr(sbd, "loaded", _REAL_SBD_LOADED)
    monkeypatch.delenv(sbd.OFF_ENV, raising=False)
    monkeypatch.setattr(joint_stage, "transcribe", lambda backend, source, **kw: (Transcript(
        backend, "fake-model", 8.0, "word", turns_from_units([Unit(0.5, 0.9, "word.", "A")])), {}))
    monkeypatch.setattr(sbd, "_MODEL", None)
    monkeypatch.setattr(sbd, "_FAILED", None)
    tries = []

    class Unfetchable:
        def __init__(self):
            tries.append(1)
            raise sbd.SbdUnavailable("could not fetch the sentence-boundary model")

    monkeypatch.setattr(sbd, "SbdModel", Unfetchable)
    monkeypatch.setattr(sbd, "sentence_ends", lambda *a: pytest.fail("evidence from a model that did not load"))
    warned = []
    monkeypatch.setattr(sbd, "current_reporter", lambda: type("R", (), {"warning": lambda self, *a, **k: warned.append(a)})())
    records = []
    for name in ("a", "b"):
        paths = run_pipeline(cloud_source, output_path=tmp_path / name / "talk.srt", stage="raw-srt", asr="mai2",
                             language="en")
        records.append(json.loads(paths.aligned_json.read_text(encoding="utf-8"))["metadata"][joint_stage.METADATA_KEY])
    assert len(tries) == 1 and [code for code, _message in warned] == ["joint-sbd"]
    assert [r["sentence_boundary_model"] for r in records] == [False, False]

    monkeypatch.setattr(sbd, "_FAILED", None)  # the developer's switch: no load at all, no warning
    monkeypatch.setenv(sbd.OFF_ENV, "off")
    assert sbd.loaded() is None and len(tries) == 1 and len(warned) == 1


def test_the_run_sidecar_counts_this_runs_requests_even_when_the_stage_fails(cloud_source, tmp_path, monkeypatch):
    """`cloud_asr` in `<stem>-metadata.json`: what went out through the task's caches this run
    (`cache.take_tally`), by cache directory, written whether the stage finished or not; the next run's replaces
    it."""
    from finesub.run_metadata import load_run_metadata
    from finesub.speech.joint.cache import CallCache
    from finesub.stages import run_pipeline

    cloud_source, _calls = cloud_source
    fail = [True]

    def transcribe(backend, source, *, cache_root, duration, **_):
        main, repair = CallCache(cache_root, backend, identity={}), CallCache(cache_root, f"{backend}-repair", identity={})
        main.fetch("w-0.0-8.0", lambda: {"words": []}, seconds=duration)
        try:
            repair.fetch("r-1.0-2.0", lambda: (_ for _ in ()).throw(RuntimeError("HTTP 500")), seconds=1.0)
        except RuntimeError:
            pass  # a repair gives up on its spot
        if fail[0]:
            raise RuntimeError("the next window's key has no day left")
        return Transcript(backend, "fake-model", duration, "word", turns_from_units([Unit(0.5, 0.9, "word.", "A")])), {}

    monkeypatch.setattr(joint_stage, "transcribe", transcribe)
    output = tmp_path / "out" / "talk.srt"
    with pytest.raises(RuntimeError, match="no day left"):
        run_pipeline(cloud_source, output_path=output, stage="raw-srt", asr="mai2", language="en")
    sidecar = output.with_name("talk-metadata.json")
    first = load_run_metadata(sidecar)["cloud_asr"]
    assert first["backend"] == "mai2" and first["calls"] == [
        {"directory": "mai2", "audio_sec": 8.0, "sent": 1}, {"directory": "mai2-repair", "failed": 1}]
    fail[0] = False
    run_pipeline(cloud_source, output_path=output, stage="raw-srt", asr="mai2", language="en")
    second = load_run_metadata(sidecar)["cloud_asr"]
    assert second["at"] > first["at"] and second["run"] != first["run"]  # another run: replaced, not added
    assert second["calls"] == [{"directory": "mai2", "cached": 1}, {"directory": "mai2-repair", "failed": 1}]
    # a run that skips the stage leaves the sidecar as it was; telemetry reads it only when `at` is this run's
    run_pipeline(cloud_source, output_path=output, stage="raw-srt", asr="mai2", language="en")
    assert load_run_metadata(sidecar)["cloud_asr"] == second
    # a run that reuses `-aligned.json` reaches the stage but asks nothing: it writes nothing either
    output.with_name("talk-stable.json").unlink()
    run_pipeline(cloud_source, output_path=output, stage="raw-srt", asr="mai2", language="en")
    assert load_run_metadata(sidecar)["cloud_asr"] == second


def test_a_batch_retry_adds_to_the_first_tries_cloud_counts(cloud_source, tmp_path, monkeypatch):
    """The batch retries a failed item within the same run (`scheduler` `retry_failed`): the item's start on the
    process clock names that run, so the retry's counts add to the first try's instead of replacing them."""
    from finesub.run_metadata import load_run_metadata
    from finesub.speech.joint.cache import CallCache
    from finesub.stages import run_pipeline

    cloud_source, _calls = cloud_source
    tries = []

    def transcribe(backend, source, *, cache_root, duration, **_):
        cache = CallCache(cache_root, backend, identity={})
        cache.fetch("w-0.0-4.0", lambda: {"words": []}, seconds=4.0)
        tries.append(1)
        if len(tries) == 1:
            cache.fetch("w-4.0-8.0", lambda: (_ for _ in ()).throw(RuntimeError("HTTP 503")), seconds=4.0)
        cache.fetch("w-4.0-8.0", lambda: {"words": []}, seconds=4.0)
        return Transcript(backend, "fake-model", duration, "word", turns_from_units([Unit(0.5, 0.9, "word.", "A")])), {}

    monkeypatch.setattr(joint_stage, "transcribe", transcribe)
    output = tmp_path / "out" / "talk.srt"
    for _ in range(2):
        try:
            run_pipeline(cloud_source, output_path=output, stage="raw-srt", asr="mai2", language="en",
                         _run_started_monotonic=123.5)
        except RuntimeError:
            pass
    cloud = load_run_metadata(output.with_name("talk-metadata.json"))["cloud_asr"]
    assert cloud["run"] == 123.5
    assert cloud["calls"] == [{"directory": "mai2", "audio_sec": 8.0, "cached": 1, "failed": 1, "sent": 2}]


def test_moss_lines_never_span_two_merged_segments():
    pytest.importorskip("nagisa")  # Japanese lines split by word group
    segs = [
        {"start": 0.0, "end": 3.0, "text": "今日はいい天気ですね散歩に", "speaker": "S01"},
        {"start": 3.1, "end": 6.0, "text": "行きましょうか公園まで歩いて", "speaker": "S01"},
        {"start": 1.0, "end": 1.8, "text": "そうですね", "speaker": "S02"},
    ]
    timed = [dict(s, units=L.interpolated(s)) for s in segs]
    lines, _vad = L.segment_lines(timed, duration=10, params=PARAMS, language="ja")
    assert all(any(line["text"] in s["text"] for s in segs) for line in lines)
    s02 = next(line for line in lines if line[L.LINE_SPEAKER] == "S02")
    assert (s02["start"], s02["end"]) == (1.0, 1.8)  # inside S01's line, kept whole


def test_line_speaker_is_who_holds_most_of_the_time():
    assert L.line_speaker([unit(0, 0.2, "a", "A"), unit(0.2, 1.0, "b", "B"), unit(1.0, 1.1, "c", "A")]) == "B"
    assert L.line_speaker([unit(0, 1, "a", None)]) == "unknown"


# --- MOSS Pro timing -----------------------------------------------------------------------------------------


SEGMENT = {"start": 10.0, "end": 16.0, "text": "今日はいい天気ですね。散歩に行きましょう。", "speaker": "S01"}


@pytest.mark.parametrize("spans", [
    [],  # nothing heard: interpolated
    [(10.4, 15.5)],  # one run, trimmed edges
    [(10.2, 12.6), (13.9, 15.8)],  # a pause near the full stop
    [(10.2, 15.0), (15.9, 15.95)],  # a trailing blip
], ids=["silent", "one-run", "pause", "blip"])
def test_warp_keeps_every_unit_once_in_order_and_within_bounds(spans):
    out = T.warp(SEGMENT, spans)
    assert [u["text"] for u in out] == L.units_of(SEGMENT["text"])
    starts = [u["start"] for u in out]
    assert starts == sorted(starts)
    assert all(u["end"] > u["start"] for u in out)
    assert out[0]["start"] <= SEGMENT["start"] + T.TRIM_MAX_START + 1e-9
    assert out[-1]["end"] >= SEGMENT["end"] - T.TRIM_MAX_END - 1e-9
    assert out[0]["start"] >= SEGMENT["start"] - 1e-9 and out[-1]["end"] <= SEGMENT["end"] + 1e-9


def test_warp_puts_the_sentence_end_at_the_pause():
    out = T.warp(SEGMENT, [(10.2, 12.6), (13.9, 15.8)])
    full_stop = next(k for k, u in enumerate(out) if u["text"].endswith("。"))
    assert out[full_stop]["end"] <= 12.6 and out[full_stop + 1]["start"] >= 13.9


@pytest.mark.parametrize("last_run, end", [
    ((13.9, 16.4), 16.0),  # Silero hears speech up to the segment end (and past it): the end stays
    ((13.9, 16.0), 16.0),  # ... up to exactly the end
    ((13.9, 15.8), 15.8 - T.OFF_LAG),  # speech stops before the end: the off edge moves back
    ((13.9, 15.95), 15.95 - T.OFF_LAG),  # ... even when it stops within OFF_LAG of the end
], ids=["past-end", "to-end", "before-end", "just-before-end"])
def test_warp_moves_the_segment_end_back_only_when_silero_stops_before_it(last_run, end):
    out = T.warp(SEGMENT, [(10.2, 12.6), last_run])
    full_stop = next(k for k, u in enumerate(out) if u["text"].endswith("。"))
    assert out[-1]["end"] == pytest.approx(end)
    assert out[full_stop]["end"] == pytest.approx(12.6 - T.OFF_LAG)  # a run end inside the segment always does


def test_warp_moves_the_end_back_when_the_run_reaching_it_is_a_dropped_blip():
    out = T.warp(SEGMENT, [(10.2, 15.5), (16.0 - T.EDGE_BLIP / 2, 16.0)])
    assert out[-1]["end"] == pytest.approx(15.5 - T.OFF_LAG)


def test_warp_interpolates_when_too_little_of_the_segment_is_heard():
    heard = [(10.0, 10.0 + 0.5 * T.MIN_VOICED * (SEGMENT["end"] - SEGMENT["start"]))]
    assert T.warp(SEGMENT, heard) == L.interpolated(SEGMENT)


def test_timed_takes_the_aligner_only_for_long_segments():
    short = {"start": 0.0, "end": 1.0, "text": "はい。", "speaker": "S01"}
    long = {"start": 2.0, "end": 30.0, "text": "あ" * 60 + "。", "speaker": "S02"}
    seen = []

    def align(long_ones, every):
        seen.append([s["text"] for s in long_ones])
        return {0: [unit(2.0, 30.0, long["text"], "S02")]}

    out, counts = T.timed([long, short], np.zeros(1000, np.float32), duration=40, params=PARAMS, align=align)
    assert seen == [[long["text"]]]
    assert [s["text"] for s in out] == ["はい。", long["text"]]  # by start
    assert counts == {"segments": 2, "aligned": 1}
    assert out[1]["units"] == [unit(2.0, 30.0, long["text"], "S02")]


def test_a_segment_the_aligner_gave_up_on_is_timed_by_silero():
    long = {"start": 2.0, "end": 30.0, "text": "あ" * 60 + "。", "speaker": "S02"}
    out, counts = T.timed([long], np.zeros(1000, np.float32), duration=40, params=PARAMS, align=lambda *_: {})
    assert counts["aligned"] == 0
    assert [u["text"] for u in out[0]["units"]] == L.units_of(long["text"])


def test_segment_lines_merge_short_same_speaker_segments_and_keep_every_unit():
    pytest.importorskip("nagisa")  # Japanese lines split by word group
    segs = [
        {"start": 0.0, "end": 0.6, "text": "ええ。", "speaker": "S01"},
        {"start": 0.8, "end": 2.4, "text": "そうですね。", "speaker": "S01"},
        {"start": 2.6, "end": 4.0, "text": "わかりました。", "speaker": "S02"},
    ]
    timed = [dict(s, units=L.interpolated(s)) for s in segs]
    lines, _vad = L.segment_lines(timed, duration=10, params=PARAMS, language="ja")
    assert "".join(line["text"] for line in lines) == "".join(s["text"] for s in segs)
    assert [line[L.LINE_SPEAKER] for line in lines] == ["S01", "S02"]


def test_moss_japanese_lines_cut_only_between_groups_and_take_sentence_evidence():
    pytest.importorskip("nagisa")
    seg_ = {"start": 0.0, "end": 12.0, "speaker": "S01",
            "text": "なんか最初は出てギミクが作用するみたいなやつもあれもなかったかもしれないもんなそれでさあ次のやつも見ようか"}
    timed = [dict(seg_, units=L.interpolated(seg_))]
    groups = [g["text"] for g in L.groups(timed[0]["units"], seg_["text"], language="ja")]
    seen = []

    def ends(words):
        seen.append([w["word"] for w in words])

    lines, _vad = L.segment_lines(timed, duration=20, params=PARAMS, language="ja", sentence_ends=ends)
    assert len(lines) > 1 and "".join(line["text"] for line in lines) == seg_["text"]
    assert seen == [groups]
    assert all(w["word"] in groups for line in lines for w in line["words"])


def test_moss_sentence_evidence_is_asked_for_every_turn_in_any_language():
    pytest.importorskip("nagisa")  # Japanese lines split by word group
    segs = [
        {"start": 0.0, "end": 3.0, "text": "今日はいい天気ですね散歩に行きましょう", "speaker": "S01"},
        {"start": 4.0, "end": 6.0, "text": "okay let us go for a walk", "speaker": "S02"},
        {"start": 7.0, "end": 9.0, "text": "我们去公园走走吧", "speaker": "S03"},
    ]
    timed = [dict(s, units=L.interpolated(s)) for s in segs]
    for language in (None, "zh", "en"):
        seen = []
        L.segment_lines(timed, duration=10, params=PARAMS, language=language, sentence_ends=seen.append)
        assert len(seen) == 1  # one call over all the turns' words, in order
        assert "".join(w["word"] for w in seen[0]).replace(" ", "") == "".join(s["text"] for s in segs).replace(" ", "")


def test_moss_chinese_lines_take_the_clause_evidence():
    seg = {"start": 0.0, "end": 9.0, "text": "孟老师好，两位老师好，呃，女嘉宾们大家好，我叫卢嘉林，今年27岁，来自哈尔滨。",
           "speaker": "S01"}
    timed = [dict(seg, units=L.interpolated(seg))]
    plain, _ = L.segment_lines(timed, duration=10, params=PARAMS, language="zh")
    clauses, _ = L.segment_lines(timed, duration=10, params=PARAMS, language="zh", clauses=L.CLAUSE_BONUS)
    assert len(clauses) > len(plain)
    assert all(line["text"].strip() != "呃，" for line in clauses)
    assert "".join(line["text"] for line in clauses) == "".join(line["text"] for line in plain) == seg["text"]


def same_key_overlaps(lines):
    """Pairs of one speaker's lines that overlap in time (the timeline contract allows none)."""
    return [(a["text"], b["text"]) for i, a in enumerate(lines) for b in lines[i + 1:]
            if a[L.LINE_SPEAKER] == b[L.LINE_SPEAKER] and a["start"] < b["end"] and b["start"] < a["end"]]


def test_one_speakers_overlapping_lines_are_pulled_back_and_two_speakers_kept():
    pytest.importorskip("nagisa")  # Japanese lines split by word group
    segs = [
        {"start": 0.0, "end": 4.0, "text": "今日はとても良い天気ですね本当に", "speaker": "S01"},
        {"start": 3.6, "end": 7.0, "text": "それでは始めましょうかみなさん", "speaker": "S01"},
        {"start": 1.0, "end": 2.0, "text": "うん", "speaker": "S02"},
    ]
    timed = [dict(s, units=L.interpolated(s)) for s in segs]
    lines, _vad = L.segment_lines(timed, duration=10, params=PARAMS, language="ja")
    assert not same_key_overlaps(lines)
    assert "".join(line["text"] for line in lines if line[L.LINE_SPEAKER] == "S01") == segs[0]["text"] + segs[1]["text"]
    nod = next(line for line in lines if line[L.LINE_SPEAKER] == "S02")
    assert any(line["start"] < nod["end"] and nod["start"] < line["end"] for line in lines if line is not nod)


def test_aligner_pad_stops_at_a_neighbour_and_unaligned_units_take_a_neighbours_time():
    from finesub.speech.joint import aligner as A

    a = {"start": 1.0, "end": 2.0}
    b = {"start": 2.2, "end": 4.0}
    c = {"start": 4.1, "end": 5.0}
    assert A._span([a, b, c], b, 10.0) == (2.0, 4.1)  # never into a neighbour it does not overlap
    assert A._span([b], b, 4.3) == pytest.approx((2.2 - A.PAD, 4.3))  # PAD, clipped to the audio
    gaps = [{"text": "a"}, {"text": "b", "start": 1.0, "end": 1.5}, {"text": "c"}]
    A._fill(gaps)
    assert [(u["start"], u["end"]) for u in gaps] == [(1.0, 1.0), (1.0, 1.5), (1.5, 1.5)]


def test_the_ordered_decode_keeps_boundaries_in_order_and_words_one_class_long():
    from finesub.speech.joint import aligner as A

    def peaks(*classes, width=8):
        rows = np.full((len(classes), width), -10.0)
        for slot, k in enumerate(classes):
            rows[slot, k] = 10.0
        return rows

    # Where the argmax per boundary is already ordered and positive, the decode is the argmax.
    assert A.ordered_classes(peaks(1, 3, 3, 5), 8).tolist() == [1, 3, 3, 5]
    # Both boundaries of a word peak on one class (zero length): the cheaper one moves, here the end.
    rows = peaks(2, 2, 4, 6)
    rows[1, 3] = 8.0
    assert A.ordered_classes(rows, 8).tolist() == [2, 3, 4, 6]
    # A boundary before the previous one is not allowed.
    path = A.ordered_classes(peaks(4, 6, 1, 7), 8).tolist()
    assert path == sorted(path) and all(e > s for s, e in zip(path[::2], path[1::2]))
    # Classes past the audio's end are never chosen; with too few classes there is no path.
    assert max(A.ordered_classes(peaks(1, 2, 6, 7), 5)) < 5
    assert A.ordered_classes(peaks(0, 1, 2, 3), 1) is None
    # With no floor, words may share a class: the decode is then the argmax wherever it is ordered.
    assert A.ordered_classes(peaks(1, 1, 1, 2), 8, floor=0).tolist() == [1, 1, 1, 2]
    assert A.ordered_classes(peaks(0, 0, 0, 0), 1, floor=0).tolist() == [0, 0, 0, 0]


def test_boundary_times_refine_sure_boundaries_in_their_class_and_move_unsure_ones_to_their_mean():
    from finesub.speech.joint import aligner as A

    def row(*pairs, width=8):
        r = np.full(width, -30.0)
        for k, v in pairs:
            r[k] = v
        return r

    # a sure boundary with even neighbours keeps its class; one with a stronger right neighbour moves right, < 0.5
    rows = np.array([row((2, 10.0), (1, 6.0), (3, 6.0)), row((4, 10.0), (3, 6.0), (5, 8.0))])
    path = A.ordered_classes(rows, 8)
    got = A.boundary_times(rows, 8, path)
    assert path.tolist() == [2, 4] and got[0] == 2.0 and 4.0 < got[1] < 4.5
    # an unsure end, split evenly between classes 5 and 7, takes its mean over the allowed paths: 6
    rows = np.array([row((2, 10.0)), row((5, 1.0), (7, 1.0))])
    got = A.boundary_times(rows, 8, A.ordered_classes(rows, 8))
    assert got[0] == 2.0 and abs(got[1] - 6.0) < 1e-6
    # back in order, each unit at least MIN_UNIT long
    assert A._ordered_seconds(np.array([0.5, 0.5, 0.4, 0.6])).tolist() == [0.5, 0.5 + A.MIN_UNIT, 0.5 + A.MIN_UNIT, 0.6]


def test_zero_length_units_share_the_span_of_the_unit_before_them():
    from finesub.speech.joint import aligner as A

    units = [{"text": "a", "start": 1.0, "end": 1.08}, {"text": "b", "start": 1.08, "end": 1.08},
             {"text": "、"}, {"text": "c", "start": 1.08, "end": 1.08}, {"text": "d", "start": 1.2, "end": 1.3}]
    A._shared(units)
    assert [(round(u["start"], 3), round(u["end"], 3)) for u in units if "start" in u] == [
        (1.0, 1.027), (1.027, 1.053), (1.053, 1.08), (1.2, 1.3)]
    lead = [{"text": "a", "start": 0.5, "end": 0.5}, {"text": "b", "start": 0.5, "end": 0.5},
            {"text": "c", "start": 0.5, "end": 0.68}]
    A._shared(lead)
    assert [(round(u["start"], 3), round(u["end"], 3)) for u in lead] == [(0.5, 0.56), (0.56, 0.62), (0.62, 0.68)]
    gap = [{"text": "a", "start": 0.0, "end": 0.1}, {"text": "b", "start": 0.2, "end": 0.2},
           {"text": "c", "start": 0.2, "end": 0.2}, {"text": "d", "start": 0.2, "end": 0.38}]
    A._shared(gap)
    assert [(round(u["start"], 3), round(u["end"], 3)) for u in gap] == [
        (0.0, 0.1), (0.2, 0.26), (0.26, 0.32), (0.32, 0.38)]


# --- the cloud task ------------------------------------------------------------------------------------------


def _products(path: Path, backend: str | None) -> Path:
    metadata = {joint_stage.METADATA_KEY: {"backend": backend}} if backend else {}
    path.write_text(json.dumps({"segments": [], "metadata": metadata}), encoding="utf-8")
    return path


def test_the_task_backend_is_what_its_products_record(tmp_path):
    stable, aligned = tmp_path / "x-stable.json", tmp_path / "x-aligned.json"
    assert joint_stage.task_backend(stable, aligned, "moss") == "moss-pro"  # nothing yet: the request
    _products(aligned, "mai2")
    assert joint_stage.task_backend(stable, aligned, "local") == "mai2"
    _products(stable, None)  # a local stable wins over a cloud aligned
    assert joint_stage.task_backend(stable, aligned, "mai2") == "local"


def test_cloud_rows_number_tracks_by_first_appearance(tmp_path):
    from finesub.speech.diarization.stage import write_joint_rows

    stable = tmp_path / "x-stable.json"
    stable.write_text(json.dumps({"segments": [
        {"start": 0, "end": 1, "text": "a", "line_speaker": "S02"},
        {"start": 1, "end": 2, "text": "b", "line_speaker": "S01"},
        {"start": 2, "end": 3, "text": "c", "line_speaker": "S02"},
    ]}), encoding="utf-8")
    rows = json.loads(write_joint_rows(stable, backend="moss-pro", model="m").read_text(encoding="utf-8"))
    assert rows["speaker"]["backend"] == "joint:moss-pro"
    tracks = [row["speaker"]["track"] for row in rows["rows"]]
    assert tracks == [0, 1, 0]


def test_a_cloud_tasks_speaker_ass_shows_two_people_at_once(tmp_path):
    """The overlap a cloud task keeps reaches the speaker export: one style per speaker, two events at once."""
    from types import SimpleNamespace

    from finesub.speech.diarization.stage import write_joint_rows
    from finesub.stages import _run_speaker_export_stage

    stable = tmp_path / "x-stable.json"
    stable.write_text(json.dumps({"segments": [
        {"id": "1", "start": 0.0, "end": 10.0, "text": "長い話", "line_speaker": "S01"},
        {"id": "2", "start": 2.0, "end": 3.0, "text": "うん", "line_speaker": "S02"},
    ]}), encoding="utf-8")
    write_joint_rows(stable, backend="moss-pro", model="m")
    _run_speaker_export_stage(SimpleNamespace(stable_json=stable), speaker_tracks="ass", empty_cues=False, announce=lambda *a, **k: None, lanes=False)
    ass = (tmp_path / "x-speakers" / "x-speakers.ass").read_text(encoding="utf-8")
    assert "Style: s1," in ass and "Style: s2," in ass
    assert "Dialogue: 0,0:00:00.00,0:00:10.00,s1," in ass
    assert "Dialogue: 0,0:00:02.00,0:00:03.00,s2," in ass


# --- the pipeline's cloud branch -----------------------------------------------------------------------------


@pytest.fixture
def cloud_source(tmp_path, monkeypatch) -> Path:
    import soundfile as sf

    sr = 16000
    t = np.arange(int(sr * 8.0)) / sr
    path = tmp_path / "talk.wav"
    sf.write(path, (0.1 * np.sin(2 * math.pi * 220 * t)).astype(np.float32), sr)
    words = [Unit(0.5 + 0.4 * k, 0.8 + 0.4 * k, f"word{k}" + ("." if k % 5 == 4 else ""), "A" if k < 8 else "B")
             for k in range(15)]
    calls = []

    def transcribe(backend, source, *, cache_root, language, duration, repair, aligner, gpu_tier, device, speech,
                   **_):
        calls.append(backend)
        return Transcript(backend, "fake-model", duration, "word", turns_from_units(words)), {}

    from finesub.media import ffmpeg

    monkeypatch.setattr(ffmpeg, "probe_media_duration", lambda src: 8.0)  # CI's Linux job has no ffprobe
    monkeypatch.setattr(joint_stage, "transcribe", transcribe)

    def no_local(*args, **kwargs):
        raise AssertionError("a cloud task ran a local stage")

    from finesub.speech.preprocessing.separator import separation
    from finesub.speech.recognition import vad_asr_stage

    for name in ("run_vocal_separation", "encode_asr_delivery"):
        monkeypatch.setattr(separation, name, no_local)
    monkeypatch.setattr(vad_asr_stage, "run_vad_asr", no_local)
    from finesub.speech.verification import recall_decode

    monkeypatch.setattr(recall_decode, "recall_repair", no_local)  # the stable step's repair is Whisper's too

    def no_sentence_ends(model, words):
        # The sentence-boundary model is a large Hugging Face download, and on Linux into a HOME the suite
        # isolates, so every run; these tests are about the stage, not the model's probabilities.
        for word in words:
            word[seg.SENTENCE_END_BONUS_KEY] = 0.0

    monkeypatch.setattr(sbd, "loaded", lambda: "model")
    monkeypatch.setattr(joint_stage, "gpu_allowed", lambda tier, device: False)  # the same answer on CI and a GPU box
    monkeypatch.setattr(sbd, "sentence_ends", no_sentence_ends)
    return path, calls


def test_a_cloud_task_skips_the_local_stages_and_keeps_its_backend(cloud_source, tmp_path, capsys):
    from finesub.stages import run_pipeline

    cloud_source, calls = cloud_source
    output = tmp_path / "out" / "talk.srt"
    paths = run_pipeline(cloud_source, output_path=output, stage="raw-srt", asr="mai2", language="en",
                         squeeze_repair="on", gap_fill="on")
    stable = json.loads(paths.stable_json.read_text(encoding="utf-8"))
    aligned = json.loads(paths.aligned_json.read_text(encoding="utf-8"))
    assert stable["segments"] == aligned["segments"]  # profile -1, no repair: a verbatim copy
    assert not same_key_overlaps(stable["segments"])
    assert stable["metadata"][joint_stage.METADATA_KEY]["backend"] == "mai2"
    assert not paths.resolve_vocal_audio().exists()
    rows = json.loads(paths.diar_rows_json.read_text(encoding="utf-8"))
    assert rows["speaker"]["backend"] == "joint:mai2"
    assert paths.raw_srt.read_text(encoding="utf-8").count("-->") == len(stable["segments"])
    from finesub.speech.postprocessing.stabilization import recorded_audio_end

    assert recorded_audio_end(paths.stable_json) == pytest.approx(8.0, abs=0.05)

    # Stable only, and asked for local this time: still the task's own cloud products, nothing re-asked.
    paths.aligned_json.unlink()
    paths.raw_srt.unlink()
    paths.diar_rows_json.unlink()
    again = run_pipeline(cloud_source, output_path=output, stage="raw-srt", asr="local", language="en")
    assert calls == ["mai2"]
    assert again.raw_srt.exists() and again.diar_rows_json.exists()
    assert "mai2" in capsys.readouterr().err


def test_a_cloud_aligned_alone_resumed_local_with_acoustics_stays_a_cloud_task(cloud_source, tmp_path, monkeypatch):
    from finesub import stages
    from finesub.speech.diarization import stage as diarization
    from finesub.stages import run_pipeline

    cloud_source, calls = cloud_source
    output = tmp_path / "out" / "talk.srt"
    paths = run_pipeline(cloud_source, output_path=output, stage="raw-srt", asr="mai2", language="en")
    for product in (paths.stable_json, paths.raw_srt, paths.diar_rows_json):
        product.unlink()
    monkeypatch.setattr(diarization, "run_diarization", lambda *a, **k: pytest.fail("acoustic diarization ran"))
    monkeypatch.setattr(stages.PipelinePaths, "resolve_vocal_audio",
                        lambda self: pytest.fail("a cloud task looked for a vocal track"))
    again = run_pipeline(cloud_source, output_path=output, stage="raw-srt", asr="local", language="en",
                         diarize="acoustics")
    assert calls == ["mai2"]
    stable = json.loads(again.stable_json.read_text(encoding="utf-8"))
    assert stable["metadata"][joint_stage.METADATA_KEY]["backend"] == "mai2"
    assert not same_key_overlaps(stable["segments"])
    assert json.loads(again.diar_rows_json.read_text(encoding="utf-8"))["speaker"]["backend"] == "joint:mai2"


def test_the_aligner_is_only_a_note_for_another_backend(cloud_source, tmp_path, capsys):
    from finesub.stages import run_pipeline

    cloud_source, _calls = cloud_source
    output = tmp_path / "out" / "talk.srt"
    for _ in range(2):  # on the run that makes the aligned and on a resumed one
        run_pipeline(cloud_source, output_path=output, stage="raw-srt", asr="mai2", language="en", asr_aligner="on")
        assert "--asr-aligner only applies to moss-pro, moss-local, qwen-asr and gemini-transcribe" in capsys.readouterr().err


def test_the_repair_level_reaches_the_backend_and_only_a_repairing_run_records_it(cloud_source, tmp_path, monkeypatch):
    from finesub.stages import run_pipeline

    cloud_source, _calls = cloud_source
    fake, seen = joint_stage.transcribe, []

    def transcribe(backend, source, **kwargs):
        seen.append(kwargs["repair"])
        return fake(backend, source, **kwargs)

    monkeypatch.setattr(joint_stage, "transcribe", transcribe)
    records = []
    for name, repair in (("a", None), ("b", "off")):
        paths = run_pipeline(cloud_source, output_path=tmp_path / name / "talk.srt", stage="raw-srt", asr="gemini-transcribe",
                             language="en", asr_repair=repair)
        records.append(json.loads(paths.aligned_json.read_text(encoding="utf-8"))["metadata"][joint_stage.METADATA_KEY])
    assert seen == ["on", "off"]
    assert records[0]["repair"] == "on" and "repair" not in records[1]


def test_song_rescue_reaches_the_backend_and_off_or_unavailable_is_recorded(cloud_source, tmp_path, monkeypatch):
    from finesub.speech.joint import singing
    from finesub.stages import run_pipeline

    cloud_source, _calls = cloud_source
    fake, seen = joint_stage.transcribe, []

    def transcribe(backend, source, **kwargs):
        seen.append(kwargs["song"])
        return fake(backend, source, **kwargs)

    monkeypatch.setattr(joint_stage, "transcribe", transcribe)
    records = []
    for name, song, failed in (("a", None, None), ("b", "off", None), ("c", "on", "no route")):
        monkeypatch.setattr(singing, "_FAILED", failed)
        paths = run_pipeline(cloud_source, output_path=tmp_path / name / "talk.srt", stage="raw-srt", asr="mai2",
                             language="en", song_rescue=song)
        records.append(json.loads(paths.aligned_json.read_text(encoding="utf-8"))["metadata"][joint_stage.METADATA_KEY])
    assert seen == [True, False, True]
    assert [r.get("song_rescue") for r in records] == [None, "off", "unavailable"]
    with pytest.raises(ValueError, match="--song-rescue must be one of"):
        run_pipeline(cloud_source, output_path=tmp_path / "d" / "talk.srt", stage="raw-srt", asr="mai2",
                     language="en", song_rescue="yes")


def test_the_repair_level_is_recorded_for_the_backends_it_does_something_on():
    assert [b for b in ("moss-local", "moss-pro", "qwen-asr", "gemini-transcribe", "mai2", "scribe")
            if joint_stage.repairs(b)] == ["qwen-asr", "gemini-transcribe", "mai2", "scribe"]


def test_local_products_under_a_cloud_request_say_so(tmp_path, capsys):
    from finesub.stages import _note_task_backend, default_pipeline_paths

    paths = default_pipeline_paths(tmp_path / "talk.wav", tmp_path / "out" / "talk.srt")
    paths.stable_json.parent.mkdir(parents=True)
    _products(paths.stable_json, None)
    backend = joint_stage.task_backend(paths.stable_json, paths.aligned_json, "moss")
    assert backend == "local"
    _note_task_backend(paths, backend, "moss", None)
    assert "came from local" in capsys.readouterr().err


def test_the_speaker_judge_of_a_cloud_task_listens_to_the_mix(tmp_path):
    from finesub.stages import _correction_request, default_pipeline_paths

    source = tmp_path / "talk.wav"
    paths = default_pipeline_paths(source, tmp_path / "out" / "talk.srt")
    for cloud, heard in ((True, source), (False, paths.resolve_vocal_audio())):
        request = _correction_request(paths, source, "final-srt", axes=("text", "none", "quality", "serial", 1.0),
                                      llm_video=None, refined_srt=None, task_id="", postprocess_profile=0,
                                      joint=cloud)
        assert request.vocal_audio == heard


def test_upload_notice_is_one_reporter_warning_before_the_first_call(monkeypatch):
    warned = []

    monkeypatch.setattr(joint_stage, "current_reporter", lambda: WarningCodeRecorder(warned))
    calls = []
    uploads = joint_stage._Uploads("moss-pro")
    call = uploads(lambda *a, **k: calls.append(warned[:]) or "ok")
    assert not uploads.sent
    assert call() == "ok" and call() == "ok"
    assert calls == [["cloud-asr-upload"], ["cloud-asr-upload"]]  # said before the first upload, and only once
    assert uploads.sent


def test_no_key_means_no_upload_notice_and_no_request_recorded(monkeypatch):
    """MAI2, Gemini and Live read their key inside the call: a missing key fails before anything is announced, so a
    task the cache served but whose repair found no key does not say its audio left, nor record `api`."""
    from finesub import api_keys
    from finesub.speech.joint import gemini_transcribe
    from finesub.speech.joint.live import Live, LiveError

    warned = []
    monkeypatch.setattr(joint_stage, "current_reporter", lambda: WarningCodeRecorder(warned))
    monkeypatch.setattr(api_keys, "read_dotenv", lambda *a, **k: {})
    for backend in ("mai2", "gemini-transcribe"):
        monkeypatch.delenv(joint_stage.AZURE_ENDPOINT_ENV, raising=False)
        uploads = joint_stage._Uploads(backend)
        callers = {"mai2": [joint_stage._Mai2Bill(60.0, "on", uploads(lambda: None))],
                   "gemini-transcribe": [gemini_transcribe.Caller(entries=[], announce=uploads(lambda: None)),
                                  Live(entries=[], announce=uploads(lambda: None))]}[backend]
        for caller in callers:
            with pytest.raises((joint_stage.JointAsrError, LiveError, RuntimeError)):
                if isinstance(caller, Live):
                    caller(b"", language="ja")
                elif backend == "mai2":
                    caller(Path("x.wav"), locale="ja-JP")
                else:
                    caller(Path("x.wav"), language="ja", seconds=1.0)
        assert not uploads.sent and warned == []


def test_the_aligner_modes_choose_the_device_and_whether_whisper_re_times(monkeypatch):
    """Owner 2026-11-20: `auto` aligns on the GPU or else the CPU, and on a GPU adds Whisper except in English;
    `on` adds Whisper in English too; Whisper only for the segment backends (MOSS, Qwen), never Gemini's repairs, never on the CPU."""
    import importlib.util

    from finesub.speech.joint.stage import AlignerUse

    from finesub.speech.runtime import device as device_module

    apple = [False]
    monkeypatch.setattr(device_module, "is_apple_silicon", lambda: apple[0])
    backends = ("moss-local", "moss-pro", "qwen-asr", "gemini-transcribe", "mai2", "scribe")
    gpu = []
    monkeypatch.setattr(joint_stage, "gpu_allowed", lambda tier, device: gpu.append((tier, device)) or bool(gpu_on))
    real = importlib.util.find_spec
    missing: set[str] = set()
    installed = {"transformers", "faster_whisper"}  # as with [asr], whatever this environment has
    monkeypatch.setattr(importlib.util, "find_spec", lambda name, *a: None if name in missing else
                        (object() if name in installed else real(name, *a)))
    use = joint_stage.uses_aligner
    cuda_ja, cuda_on = AlignerUse("cuda", whisper=True), AlignerUse("cuda", whisper=True, english=True)
    gpu_on = False  # no usable card: the aligner asks for CUDA and `resolve_device` says it runs on the CPU
    assert [use("auto", b, "ja") for b in backends] == [cuda_ja, AlignerUse("cuda"), AlignerUse("cuda"), AlignerUse("cuda"),
                                                              None, None]
    assert use("auto", "moss-pro", "ja", device="cpu") == AlignerUse("cpu")  # asked for the CPU: quietly there
    assert use("auto", "moss-pro", "ja", gpu_tier="cpu") == AlignerUse("cpu")
    # an Intel card: the aligner asks for it, and its xpu branch says it runs on the CPU (`cpu-fallback`)
    assert use("auto", "moss-pro", "ja", device="xpu") == AlignerUse("xpu")
    assert use("on", "moss-pro", "ja", device="xpu") == AlignerUse("xpu")
    assert use("on", "moss-pro", "en") == AlignerUse("cuda")  # no Whisper without a card, even under `on`
    gpu_on = True
    assert [use("auto", b, "ja", gpu_tier="standard", device="cuda") for b in backends] == [
        cuda_ja, cuda_ja, cuda_ja, AlignerUse("cuda"), None, None]
    assert ("standard", "cuda") in gpu
    assert use("auto", "moss-pro", "en") == AlignerUse("cuda")  # English: the aligner alone is closer
    assert use("auto", "moss-pro", None) == cuda_ja  # Whisper detects each segment's language, skips English
    assert use("on", "moss-pro", "en") == cuda_on
    assert [use("on", b, "ja") for b in backends] == [cuda_on, cuda_on, cuda_on, AlignerUse("cuda"), None, None]
    assert use("auto", "moss-pro", "th") is None  # not one of the aligner's languages
    assert use("on", "moss-local", "th") == cuda_on
    assert use("off", "moss-local", "ja") is None
    assert use("auto", "moss-local", None) == cuda_ja  # no --language: most likely one it knows
    missing.add("faster_whisper")
    assert use("auto", "moss-pro", "ja") == AlignerUse("cuda")
    missing.add("transformers")  # a `[cloud]`-only install: no aligner under `auto`, and no warning about it
    gpu_on = False
    assert use("auto", "moss-pro", "ja") is None and use("auto", "moss-local", "ja") == AlignerUse("cuda")
    assert use("on", "moss-pro", "ja") == AlignerUse("cuda")  # asked for: it fails with a warning
    apple[0] = True  # local MOSS on MLX: no Whisper step
    assert use("auto", "moss-local", "ja") == use("on", "moss-local", "ja") == AlignerUse("cuda")
    assert AlignerUse("cuda", whisper=True).retime("ja") == whisper_align.Retime("ja", False)
    assert AlignerUse("cuda").retime("ja") is None
    with pytest.raises(ValueError, match="--asr-aligner must be one of"):
        use("true", "moss-local", "ja")


def test_the_aligners_gpu_check_says_yes_only_with_a_gpu_tier_a_usable_card_and_transformers(monkeypatch):
    """Each refusal is checked against a yes on the same machine, so none of them passes just because the test
    runs where there is no card or no transformers (CI installs none)."""
    import importlib.util

    from finesub.speech.runtime import device

    real = importlib.util.find_spec
    installed = {"transformers": True}
    monkeypatch.setattr(importlib.util, "find_spec", lambda name, *a: (
        (object() if installed[name] else None) if name in installed else real(name, *a)))
    usable = {"cuda": True}
    monkeypatch.setattr(device, "cuda_usable", lambda: usable["cuda"])

    assert joint_stage.gpu_allowed("standard", "cuda")
    assert joint_stage.gpu_allowed("standard", None)
    assert not joint_stage.gpu_allowed(None, "cpu")
    assert not joint_stage.gpu_allowed("cpu", None)
    usable["cuda"] = False
    assert not joint_stage.gpu_allowed("standard", "cuda")
    usable["cuda"] = True
    installed["transformers"] = False
    assert not joint_stage.gpu_allowed("standard", "cuda")


def test_a_failing_aligner_leaves_local_moss_on_silero_and_is_released(tmp_path, monkeypatch):
    """Local MOSS aligns by default, and an aligner that cannot load (no download, no memory) costs the long
    segments their aligned times, not the task: its transcript is not cached, so failing would mean decoding again."""
    pytest.importorskip("nagisa")  # Japanese lines split by word group
    from finesub.media import ffmpeg
    from finesub.speech.joint import aligner as A

    source = tmp_path / "talk.wav"
    source.write_bytes(b"RIFF")
    monkeypatch.setattr(ffmpeg, "decode_pcm16k", lambda src, **_: bytes(40 * 16000 * 2))
    monkeypatch.setattr(ffmpeg, "probe_media_duration", lambda src: 40.0)
    monkeypatch.setattr(T, "frame_probabilities", lambda pcm, tail=False: np.full(len(pcm) // T.HOP, 0.9, np.float32))
    units = [Unit(2.0, 30.0, "あ" * 60 + "。", "S01")]
    monkeypatch.setattr(joint_stage, "transcribe", lambda backend, *a, **k: (
        Transcript(backend, "m", 40.0, "segment", turns_from_units(units)), {}))

    def broken(*a, **k):
        raise OSError("no weights")

    released, warned = [], []
    monkeypatch.setattr(A, "aligned_units", broken)
    monkeypatch.setattr(A, "release", lambda: released.append(True))

    monkeypatch.setattr(joint_stage, "current_reporter", lambda: WarningCodeRecorder(warned))

    asked = []
    monkeypatch.setattr(sbd, "loaded", lambda: "model")
    monkeypatch.setattr(sbd, "sentence_ends", lambda model, words: asked.append(len(words)))
    out = joint_stage.run(source, backend="moss-local", output_path=tmp_path / "a-aligned.json",
                          cache_root=tmp_path / "c", language="ja")
    record = json.loads(out.read_text(encoding="utf-8"))["metadata"][joint_stage.METADATA_KEY]
    assert (record["timing"], record["aligned"], record["aligner_error"]) == ("S5b", 0, "no weights")
    assert asked and record["sentence_boundary_model"] is True  # MOSS lines take the sentence evidence
    assert "clause_bonus" not in record  # Chinese only
    assert warned == ["joint-aligner"] and released == [True]
    assert "".join(s["text"] for s in json.loads(out.read_text(encoding="utf-8"))["segments"]) == units[0].text


@pytest.mark.parametrize("language", ["ja", "zh"])
def test_moss_pro_and_its_line_timing_decode_the_source_once(tmp_path, monkeypatch, language):
    """MOSS Pro reads the samples for its gap check and the stage again for the timing: one decode for both. Its
    Chinese lines take the clause evidence, as every backend's do."""
    if language == "ja":
        pytest.importorskip("nagisa")  # Japanese lines split by word group
    from finesub.media import ffmpeg
    from finesub.speech.joint import mosspro

    source = tmp_path / "talk.wav"
    source.write_bytes(b"RIFF")
    decodes = []
    monkeypatch.setattr(ffmpeg, "decode_pcm16k", lambda src, **_: decodes.append(src) or bytes(8 * 16000 * 2))
    monkeypatch.setattr(ffmpeg, "probe_media_duration", lambda src: 8.0)
    monkeypatch.setattr(T, "frame_probabilities", lambda pcm, tail=False: np.full(len(pcm) // T.HOP, 0.9, np.float32))
    monkeypatch.setattr(mosspro, "Caller", lambda **_: object())

    def transcribe(source, *, speech, duration, **_):
        assert len(speech.pcm()) == 8 * 16000
        units = [Unit(0.5, 3.0, "こんにちは。", "S01")]
        return Transcript("moss-pro", "m", duration, "segment", turns_from_units(units))

    monkeypatch.setattr(mosspro, "transcribe", transcribe)
    monkeypatch.setattr(joint_stage, "gpu_allowed", lambda tier, device: False)
    from finesub.speech.joint import sbd

    monkeypatch.setattr(sbd, "loaded", lambda: None)  # the model is a large download; not what this test is about
    out = joint_stage.run(source, backend="moss-pro", output_path=tmp_path / "a-aligned.json",
                          cache_root=tmp_path / "c", language=language)
    assert decodes == [source]
    record = json.loads(out.read_text(encoding="utf-8"))["metadata"][joint_stage.METADATA_KEY]
    assert record.get("clause_bonus") == (L.CLAUSE_BONUS if language == "zh" else None)


@pytest.mark.parametrize("backend, module", [("moss-pro", "mosspro"), ("qwen-asr", "qwen")])
@pytest.mark.parametrize("given", [None, True])
def test_accept_flawed_reaches_the_engines_that_check_the_script(backend, module, given, cloud_source, tmp_path,
                                                                 monkeypatch):
    """From `run_pipeline` down to the engine: the flag the engine reads is the one the user gave."""
    import importlib

    from finesub.media import ffmpeg
    from finesub.stages import run_pipeline

    engine = importlib.import_module(f"finesub.speech.joint.{module}")
    monkeypatch.setattr(joint_stage, "transcribe", _REAL_TRANSCRIBE)
    monkeypatch.setattr(engine, "Caller", lambda **_: object())
    seen = []

    def transcribe(source, *, flaws, duration, **_):
        seen.append(flaws.accept)
        return Transcript(backend, "m", duration, "segment", turns_from_units([Unit(0.5, 3.0, "hello there.", "S01")]))

    monkeypatch.setattr(engine, "transcribe", transcribe)
    monkeypatch.setattr(ffmpeg, "decode_pcm16k", lambda src, **_: bytes(8 * 16000 * 2))
    monkeypatch.setattr(T, "frame_probabilities", lambda pcm, tail=False: np.full(len(pcm) // T.HOP, 0.9, np.float32))
    run_pipeline(cloud_source[0], output_path=tmp_path / "out" / "talk.srt", stage="aligned", asr=backend,
                 language="en", asr_aligner="off", accept_flawed=given)
    assert seen == [bool(given)]


def test_mai2_route_is_the_first_configured_vercel_openrouter_azure(monkeypatch):
    monkeypatch.delenv(joint_stage.AZURE_ENDPOINT_ENV, raising=False)
    azure = {joint_stage.AZURE_ENDPOINT_ENV: "https://r.cognitiveservices.azure.com", joint_stage.AZURE_KEY_ENV: "az"}
    everything = {"FINESUB_KEY_VERCEL_STT": "sp:vck", "FINESUB_KEY_OPENROUTER_STT": "or", **azure}
    via, caller = joint_stage._mai2_caller(everything)
    assert (via, caller.via, caller.key) == ("vercel", "vercel", "vck")
    del everything["FINESUB_KEY_VERCEL_STT"]
    assert joint_stage._mai2_caller(everything)[0] == "openrouter"
    via, caller = joint_stage._mai2_caller(azure)
    assert (via, caller.endpoint) == ("azure", azure[joint_stage.AZURE_ENDPOINT_ENV])
    with pytest.raises(joint_stage.JointAsrError, match="FINESUB_KEY_VERCEL_STT"):
        joint_stage._mai2_caller({})


def test_mai2_without_a_route_keeps_the_route_its_cache_was_made_with(tmp_path, monkeypatch):
    """No MAI2 key: the via is the cache's (a cache-served task warns of no changed route), else Vercel's."""
    from finesub import api_keys
    from finesub.speech.joint import mai2
    from finesub.speech.joint.cache import audio_fingerprint

    source = tmp_path / "talk.wav"
    source.write_bytes(b"x" * 100)
    seen = []
    monkeypatch.setattr(api_keys, "read_dotenv", lambda *a, **k: {})
    monkeypatch.delenv(joint_stage.AZURE_ENDPOINT_ENV, raising=False)
    monkeypatch.setattr(mai2, "transcribe", lambda src, *, via, **_: seen.append(via) or "t")
    args = dict(language="ja", duration=8.0, repair="on", aligner=None, song=True)
    joint_stage.transcribe("mai2", source, cache_root=tmp_path / "a", **args)
    (tmp_path / "b" / "mai2").mkdir(parents=True)
    (tmp_path / "b" / "mai2" / "identity.json").write_text(
        json.dumps({"audio": audio_fingerprint(source), "via": "azure"}), encoding="utf-8")
    joint_stage.transcribe("mai2", source, cache_root=tmp_path / "b", **args)
    assert seen == ["vercel", "azure"]


def test_mai2_records_the_route_and_model_its_cached_answers_were_made_with(tmp_path, monkeypatch):
    """A cache made on Azure with MAI-Transcribe-2 is served as it is even with a Vercel key configured: the metadata
    names Azure and MAI-Transcribe-2, not the route a request would take now."""
    from finesub import api_keys
    from finesub.speech.joint import mai2
    from finesub.speech.joint.cache import audio_fingerprint

    source = tmp_path / "talk.wav"
    source.write_bytes(b"x" * 100)
    monkeypatch.setattr(api_keys, "read_dotenv", lambda *a, **k: {"FINESUB_KEY_VERCEL_STT": "sp:vck"})
    monkeypatch.setattr(mai2, "transcribe", lambda src, **_: "t")
    args = dict(language="ja", duration=8.0, repair="on", aligner=None, song=True)
    assert joint_stage.transcribe("mai2", source, cache_root=tmp_path / "a", **args)[1] == {"via": "vercel"}
    (tmp_path / "b" / "mai2").mkdir(parents=True)
    (tmp_path / "b" / "mai2" / "identity.json").write_text(json.dumps(
        {"audio": audio_fingerprint(source), "via": "azure", "model": "mai-transcribe-2"}), encoding="utf-8")
    assert joint_stage.transcribe("mai2", source, cache_root=tmp_path / "b", **args)[1] == {
        "via": "azure", "model": "mai-transcribe-2"}
    # another task's cache read offline (`--asr-transcript <dir>`): its identity's; a transcript file: no route
    assert joint_stage.transcribe("mai2", source, cache_root=tmp_path / "b", offline=True, **args)[1] == {
        "via": "azure", "model": "mai-transcribe-2"}
    assert joint_stage.transcribe("mai2", source, cache_root=tmp_path / "b", answer={}, **args)[1] == {}


def test_qwen_gets_a_qwen_audio_3_0_fallback_with_its_own_refusals_and_no_second_estimate(tmp_path, monkeypatch):
    from finesub.speech.joint import qwen

    got = {}
    monkeypatch.setattr(qwen, "transcribe", lambda source, **kw: got.update(kw) or "t")
    assert joint_stage.transcribe("qwen-asr", tmp_path / "a.wav", cache_root=tmp_path, language="ja", duration=60.0,
                                  repair="on", aligner=None, song=True)[0] == "t"
    caller, fallback = got["caller"], got["fallback"]
    assert (caller.model, fallback.model) == (qwen.MODEL, qwen.FALLBACK_MODEL)
    assert caller.refused is qwen.REFUSED and fallback.refused is qwen.FALLBACK_REFUSED
    estimates = []
    monkeypatch.setattr(qwen, "print_estimate", lambda *a: estimates.append(a))
    fallback.on_first()
    caller.on_first()
    assert estimates == [(60.0, "on")]  # only the 3.1 caller says the bill


@pytest.mark.parametrize("overlap_cue", [True, False])
def test_a_joint_task_joins_one_person_around_an_interjection(cloud_source, tmp_path, monkeypatch,
                                                               overlap_cue):
    """`--asr-overlap-cue` on a word backend's own lines, as on the aligner's: the cue records its pieces."""
    source, _ = cloud_source
    words = [Unit(0.5, 0.9, "そう", "A"), Unit(0.95, 1.4, "なんだ", "A"), Unit(1.45, 2.0, "けど", "A"),
             Unit(2.05, 2.35, "うん", "B"), Unit(2.4, 2.9, "それで", "A"), Unit(2.95, 3.4, "ね", "A")]
    monkeypatch.setattr(joint_stage, "transcribe", lambda backend, *a, **k: (
        Transcript(backend, "fake-model", 8.0, "word", turns_from_units(words)), {}))
    out = joint_stage.run(source, backend="scribe", output_path=tmp_path / "a-aligned.json",
                          cache_root=tmp_path / "c", language="ja", overlap_cue=overlap_cue)
    aligned = json.loads(out.read_text(encoding="utf-8"))
    lines = aligned["segments"]
    assert aligned["metadata"][joint_stage.METADATA_KEY]["overlap_cues"] == int(overlap_cue)
    if not overlap_cue:
        assert [x[L.LINE_SPEAKER] for x in lines] == ["A", "B", "A"] and all(L.CUE_PIECES not in x for x in lines)
        return
    cue = next(x for x in lines if x[L.LINE_SPEAKER] == "A")
    assert cue["text"] == "そうなんだけどそれでね" and [x[L.LINE_SPEAKER] for x in lines] == ["A", "B"]
    assert [(p["word"], p["speaker"]) for p in cue[L.CUE_PIECES]] == [(0, "A"), (3, "A")]
    assert cue[L.CUE_PIECES][1]["end"] == cue["end"]


def test_a_rule_cue_s_pieces_go_from_aligned_to_stable_and_reach_the_judge_s_rows(cloud_source, tmp_path, monkeypatch):
    """A joint task's stable is its aligned file as it is (`stages`: profile -1), so `cue_pieces` reaches the judge's
    layer (`read_rows`) unchanged, the speaker from the rows file the diarization stage writes."""
    from finesub.stages import run_pipeline
    from finesub.subtitles.stable_rows import read_rows

    words = [Unit(0.5, 0.9, "そう", "A"), Unit(0.95, 1.4, "なんだ", "A"), Unit(1.45, 2.0, "けど", "A"),
             Unit(2.05, 2.35, "うん", "B"), Unit(2.4, 2.9, "それで", "A"), Unit(2.95, 3.4, "ね", "A")]
    monkeypatch.setattr(joint_stage, "transcribe", lambda backend, *a, **k: (
        Transcript(backend, "fake-model", 8.0, "word", turns_from_units(words)), {}))
    paths = run_pipeline(cloud_source[0], output_path=tmp_path / "talk.srt", stage="raw-srt", asr="scribe", language="ja")
    aligned = json.loads(paths.aligned_json.read_text(encoding="utf-8"))["segments"]
    stable = json.loads(paths.stable_json.read_text(encoding="utf-8"))["segments"]
    pieces = next(x[L.CUE_PIECES] for x in aligned if L.CUE_PIECES in x)
    assert [x.get(L.CUE_PIECES) for x in stable] == [x.get(L.CUE_PIECES) for x in aligned]
    rows = read_rows(paths.stable_json)
    assert [row.get(L.CUE_PIECES) for row in rows if L.CUE_PIECES in row] == [pieces]
    assert all(row["speaker"]["track"] is not None for row in rows)


def test_a_gemini_tasks_record_carries_the_word_timing_and_the_aligners_error(tmp_path, monkeypatch):
    """Telemetry reads how Gemini's words were timed from the record: the transcript's last timing entry."""
    from finesub.media import ffmpeg

    source = tmp_path / "talk.wav"
    source.write_bytes(b"RIFF")
    monkeypatch.setattr(ffmpeg, "decode_pcm16k", lambda src, **_: bytes(40 * 16000 * 2))
    monkeypatch.setattr(ffmpeg, "probe_media_duration", lambda src: 40.0)
    monkeypatch.setattr(T, "frame_probabilities", lambda pcm, tail=False: np.full(len(pcm) // T.HOP, 0.9, np.float32))
    monkeypatch.setattr(sbd, "loaded", lambda: None)
    units = [Unit(2.0, 3.0, "hello", "spk:0"), Unit(3.0, 4.0, "there.", "spk:0")]
    log = [{"repair": "retimed", "turns": 1, "aligned": 0}, {"timing": "S5b", "aligner_error": "no model"}]
    monkeypatch.setattr(joint_stage, "transcribe", lambda backend, *a, **k: (
        Transcript(backend, "gemini-transcribe-1", 40.0, "word", turns_from_units(units), log), {}))
    out = joint_stage.run(source, backend="gemini-transcribe", output_path=tmp_path / "a-aligned.json",
                          cache_root=tmp_path / "c", language="en")
    record = json.loads(out.read_text(encoding="utf-8"))["metadata"][joint_stage.METADATA_KEY]
    assert (record["timing"], record["aligner_error"]) == ("S5b", "no model")
