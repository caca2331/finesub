"""`--asr qwen-asr` (`speech/joint/qwen.py`): how Qwen's sentences become units, the key pool, the windows."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from finesub import api_keys
from finesub.speech.joint import QWEN, qwen, resolve_backend, wrongscript
from finesub.speech.joint.model import UNKNOWN_SPEAKER, Unit, turns_from_units
from finesub.speech.joint.mosspro import KEY_FIELD, SpeechSpans


def sentence(speaker, words):
    s = {"begin_time": words[0][1], "end_time": words[-1][2], "text": "".join(w[0] for w in words),
         "words": [{"text": t, "begin_time": a, "end_time": b, "punctuation": p} for t, a, b, p in
                   [(w[0], w[1], w[2], w[3] if len(w) > 3 else "") for w in words]]}
    if speaker is not None:
        s["speaker_id"] = speaker
    return s


def qs(*words, speaker=0):
    """One window holding one sentence of (text, start ms) pieces, each 50 ms, one speaker unless a piece says."""
    ws = [{"text": w[0], "begin_time": w[1], "end_time": w[1] + 50, "punctuation": "",
           "speaker_id": w[2] if len(w) > 2 else speaker} for w in words]
    return {"output": {"sentences": [{"begin_time": ws[0]["begin_time"], "end_time": ws[-1]["end_time"],
                                      "speaker_id": speaker, "words": ws}]}}


def texts(answer):
    return [u["text"] for u in qwen.answer_units(answer)]


# --- reading an answer ------------------------------------------------------------------------------------


def test_the_sentence_speaker_lands_on_every_word_and_punctuation_goes_back_on():
    got = qwen.answer_units({"output": {"sentences": [sentence(1, [("よし", 0, 320), ("じゃ", 320, 640, "。")])]}})
    assert [(u["text"], u["speaker"]) for u in got] == [("よし", "S1"), ("じゃ。", "S1")]


def test_without_a_speaker_the_turn_is_unknown():
    units = qwen.answer_units({"output": {"sentences": [sentence(None, [("hi", 0, 300)])]}})
    assert turns_from_units(Unit.from_dict(u) for u in units)[0].speaker == UNKNOWN_SPEAKER


def test_latin_pieces_join_on_the_leading_space_but_kana_and_marks_do_not():
    words = [(" Task", 0, 300), ("master", 300, 600, ","), (" he", 600, 700), ("'", 700, 720), ("s", 720, 760),
             (" ready", 760, 900, ".")]
    answer = {"output": {"sentences": [sentence(1, words)]}}
    assert texts(answer) == ["Taskmaster,", "he's", "ready."]
    assert qwen.answer_units(answer)[0]["end"] == 0.6
    assert texts({"output": {"sentences": [sentence(1, [("PV", 0, 300), ("見", 300, 400), ("た", 400, 500)])]}}) \
        == ["PV", "見", "た"]


def test_a_lone_space_piece_starts_a_word_and_an_opening_quote_goes_to_the_next():
    words = [(" and", 0, 100), (" ", 100, 100), ("I", 100, 200), (" quote", 200, 400, ","), (" ", 400, 400),
             ('"', 400, 410), ("I", 410, 500), (" like", 500, 600), (" it", 600, 700), ('"', 700, 710, ".")]
    assert texts({"output": {"sentences": [sentence(1, words)]}}) == ["and", "I", "quote,", '"I', "like", 'it".']


def test_latin_pieces_do_not_join_across_speakers():
    got = qwen.answer_units(qs((" A", 0, 0), ("B", 50, 1)))
    assert [(u["text"], u["speaker"]) for u in got] == [("A", "S0"), ("B", "S1")]


def test_hyphens_and_decimal_points_join_and_a_dash_before_a_space_stays_on_its_word():
    got = qwen.answer_units(qs((" non", 0), ("-", 50), ("he", 100), ("inous", 150)))
    assert [u["text"] for u in got] == ["non-heinous"] and got[0]["end"] == 0.2
    assert texts(qs((" Greg", 0), ("-", 50), ("-", 100), (" has", 150))) == ["Greg--", "has"]
    assert texts(qs(("バージョン", 0), ("3", 50), (".", 100), ("8", 150))) == ["バージョン", "3.8"]


def test_title_marks_open_and_close_their_words_and_nothing_joins_across_sentences():
    assert texts(qs(("《", 0), ("非", 50), ("诚勿扰", 100), ("》", 150))) == ["《非", "诚勿扰》"]
    a, b = qs((" good", 0))["output"]["sentences"][0], qs(("bye", 100))["output"]["sentences"][0]
    assert texts({"output": {"sentences": [a, b]}}) == ["good", "bye"]


def test_a_closing_mark_at_a_sentence_start_closes_the_sentence_before():
    a, b = qs(("よし", 0))["output"]["sentences"][0], qs(("」", 100), ("次", 150))["output"]["sentences"][0]
    assert texts({"output": {"sentences": [a, b]}}) == ["よし」", "次"]


def test_a_segment_is_the_sentence_with_the_window_offset_and_its_text_rebuilt_from_the_words():
    (seg,) = qwen.segment_units(qs((" Task", 100, 2), ("master", 150, 2), (".", 200, 2), speaker=2), 290.0)
    assert (seg["text"], seg["start"], seg["end"], seg["speaker"]) == ("Taskmaster.", 290.1, 290.25, "S2")
    spaced = {"output": {"sentences": [sentence(0, [("よし", 320, 640), (" ", 640, 640), (" ちょっと", 640, 800),
                                                    (" this", 800, 900), (" is", 900, 1000, "。")])]}}
    assert qwen.segment_units(spaced)[0]["text"] == "よしちょっとthis is。"


def test_a_sentence_without_words_keeps_its_own_text_and_an_empty_one_is_dropped():
    answer = {"output": {"sentences": [{"begin_time": 0, "end_time": 900, "speaker_id": 1, "text": " はい。"},
                                       {"begin_time": 900, "end_time": 1000, "speaker_id": 1, "text": " "}]}}
    assert [(s["text"], s["end"]) for s in qwen.segment_units(answer)] == [("はい。", 0.9)]


def test_the_fallback_models_one_sentence_is_cut_after_sentence_end_punctuation_speakerless():
    one = {"output": {"sentence": {"begin_time": 0, "end_time": 3000, "text": "はい。そう? ok.", "words": [
        {"text": "はい", "begin_time": 0, "end_time": 500, "punctuation": "。"},
        {"text": "そう", "begin_time": 600, "end_time": 900, "punctuation": "?"},
        {"text": "3.7", "begin_time": 1000, "end_time": 1500, "punctuation": ""},
        {"text": " ok", "begin_time": 1500, "end_time": 3000, "punctuation": "."}]}}}
    assert [(s["text"], s["start"], s["end"], s["speaker"]) for s in qwen.segment_units(one, 10.0)] == [
        ("はい。", 10.0, 10.5, None), ("そう?", 10.6, 10.9, None), ("3.7 ok.", 11.0, 13.0, None)]
    bare = {"output": {"sentence": {"begin_time": 0, "end_time": 900, "text": "はい。"}}}
    assert [s["text"] for s in qwen.segment_units(bare)] == ["はい。"]


def test_the_backend_has_a_short_name():
    assert resolve_backend("qwen") == QWEN == "qwen-asr"


# --- calling ----------------------------------------------------------------------------------------------


class Reply:
    def __init__(self, status, payload, headers=None):
        self.status_code, self._payload, self.headers = status, payload, headers or {}
        self.text = json.dumps(payload)

    def json(self):
        return self._payload


def post_replies(monkeypatch, replies, seen):
    """`qwen._client()` answering each post with the next of `replies` (status, payload), recording the key used."""
    class Client:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def post(self, url, *, headers, json):
            seen.append((headers["Authorization"].removeprefix("Bearer "), json))
            status, payload = replies.pop(0)
            return Reply(status, payload)

    monkeypatch.setattr(qwen, "_client", Client)


@pytest.fixture
def audio(tmp_path):
    p = tmp_path / "w.mp3"
    p.write_bytes(b"ID3abc")
    return p


@pytest.fixture(autouse=True)
def fresh_refusals(monkeypatch):
    monkeypatch.setattr(qwen, "REFUSED", {})
    monkeypatch.setattr(qwen, "FALLBACK_REFUSED", {})


def caller(*names, **kw):
    entries = [api_keys.ApiKeyEntry(n, f"key-{n}") for n in names]
    return qwen.Caller(entries=entries, sleep=lambda s: None, **kw)


def test_a_request_sends_the_mp3_as_a_data_uri_with_diarization_and_records_the_key(monkeypatch, audio):
    seen = []
    post_replies(monkeypatch, [(200, qs(("はい", 0))), (200, qs(("はい", 0)))], seen)
    got = caller("a")(audio)
    key, body = seen[0]
    assert key == "key-a" and got[KEY_FIELD] == "a"
    part = body["input"]["messages"][0]["content"][0]["input_audio"]["data"]
    assert part.startswith("data:audio/mpeg;base64,") and body["parameters"]["speaker_diarization_enabled"] is True
    assert "language_hints" not in body["parameters"]  # diarization makes the service ignore it
    assert body["model"] == qwen.MODEL
    caller("a", model=qwen.FALLBACK_MODEL, refused={})(audio)
    assert seen[1][1]["model"] == qwen.FALLBACK_MODEL


def test_a_window_without_words_is_an_empty_answer_and_another_400_raises(monkeypatch, audio):
    seen = []
    post_replies(monkeypatch, [(400, {"code": "CLIENT_ERROR", "message": qwen.NO_WORDS}),
                               (400, {"code": "InvalidParameter", "message": "bad"})], seen)
    c = caller("a")
    assert qwen.segment_units(c(audio)) == []
    with pytest.raises(qwen.QwenAsrError, match="InvalidParameter"):
        c(audio)


def test_a_refused_key_is_skipped_from_then_on_and_the_last_refusal_stops(monkeypatch, audio):
    seen = []
    post_replies(monkeypatch, [(400, {"code": "Arrearage", "message": "overdue"}), (200, qs(("a", 0))),
                               (200, qs(("b", 0))), (401, {"code": "InvalidApiKey", "message": "no"})], seen)
    c = caller("one", "two")
    assert c(audio)[KEY_FIELD] == "two" and c(audio)[KEY_FIELD] == "two"
    with pytest.raises(qwen.QwenAsrError, match="every QWEN_ASR key was refused"):
        c(audio)
    assert [k for k, _ in seen] == ["key-one", "key-two", "key-two", "key-two"]


def test_a_key_refused_for_one_source_is_not_asked_for_the_next(monkeypatch, audio):
    seen = []
    post_replies(monkeypatch, [(400, {"code": "Arrearage", "message": "overdue"}), (200, qs(("a", 0))),
                               (200, qs(("b", 0)))], seen)
    assert caller("one", "two")(audio)[KEY_FIELD] == "two"
    assert caller("one", "two")(audio)[KEY_FIELD] == "two"  # a new source's Caller, as the stage makes one
    assert [k for k, _ in seen] == ["key-one", "key-two", "key-two"]


def test_a_busy_service_is_waited_on_then_answers(monkeypatch, audio):
    seen, waits = [], []
    post_replies(monkeypatch, [(429, {"code": "Throttling.RateQuota"}), (503, {}), (200, qs(("x", 0)))], seen)
    c = qwen.Caller(entries=[api_keys.ApiKeyEntry("a", "k")], sleep=waits.append)
    assert c(audio)["output"]["sentences"] and waits == list(qwen.RETRY_WAITS[:2])


def test_the_estimate_is_said_once_before_the_first_request(monkeypatch, audio):
    seen, said = [], []
    post_replies(monkeypatch, [(200, qs(("a", 0))), (200, qs(("b", 0)))], seen)
    c = caller("a", on_first=lambda: said.append(1))
    c(audio), c(audio)
    assert said == [1]
    assert "CNY" in qwen.estimate(3600.0) and "re-asking" not in qwen.estimate(3600.0, "off")
    assert "3% more for re-asking gaps" in qwen.estimate(3600.0, "on")


# --- one source -------------------------------------------------------------------------------------------


class NoVoices:
    error = "off in tests"

    def embed(self):
        return None


def windows_run(tmp_path, monkeypatch, answer, *, total, spans, offline=False, language="ja", repair="off",
                fallback=None, flaws=wrongscript.STOP):
    """`qwen.transcribe` over `total` s with Silero's `spans`, `answer(lo, hi)` the window's answer (window-relative),
    `fallback(lo, hi)` FALLBACK_MODEL's; -> (transcript, the spans asked, the fallback's marked "3.0")."""
    asked = []

    def call(clip):
        lo, hi = clip.meta
        asked.append((lo, hi))
        return answer(lo, hi)

    def call30(clip):
        asked.append(("3.0", *clip.meta))
        return fallback(*clip.meta)

    class Clip:
        def __init__(self, lo, hi):
            self.meta = (lo, hi)

    monkeypatch.setattr(qwen, "extract_upload_mp3", lambda src, lo, hi, out: Clip(lo, hi))
    speech = SpeechSpans(Path("src.flac"), spans=spans, pcm=np.zeros(int(total * 16000), np.int16))
    monkeypatch.setattr(qwen, "audio_fingerprint", lambda p: "fp")
    import finesub.speech.joint.cache as cache_mod
    monkeypatch.setattr(cache_mod, "audio_fingerprint", lambda p: "fp")
    t = qwen.transcribe("src.flac", cache_root=tmp_path, language=language, repair=repair, caller=call, flaws=flaws,
                        fallback=call30 if fallback else None, duration=total, speech=speech,
                        voiceprints=NoVoices(), offline=offline)
    return t, asked


def every_minute(lo, hi):
    """A sentence each minute of the source that falls in [lo, hi], window-relative, speaker 0."""
    out = []
    for m in range(int(lo // 60) + 1, int(hi // 60) + 1):
        a = m * 60 - lo
        if a + 2 <= hi - lo:
            out.append(sentence(0, [(f"文{m}", int(a * 1000), int((a + 2) * 1000), "。")]))
    return {"output": {"sentences": out}}


def test_a_long_source_goes_in_windows_cut_at_pauses_and_a_rerun_asks_nothing(tmp_path, monkeypatch):
    total = 900.0
    spans = [(m * 30.0, m * 30.0 + 28.0) for m in range(30)]  # a 2 s pause every 30 s
    t, asked = windows_run(tmp_path, monkeypatch, every_minute, total=total, spans=spans)
    assert len(asked) >= 4 and asked[0][0] == 0.0 and asked[-1][1] == total
    assert all(hi - lo <= qwen.WINDOW for lo, hi in asked)
    for (_, end), (start, _) in zip(asked, asked[1:]):  # the next starts 60-90 s before the end, at a pause
        assert 60 <= end - start <= 90
        assert any(abs(start - (a - 1.0)) < 1.01 for a, _ in spans)
    texts_ = [s.text for turn in t.turns for s in turn.units]
    assert texts_ == [f"文{m}。" for m in range(1, 15)]  # each sentence once, the overlaps handed over
    assert {"windows": [[round(lo, 1), round(hi, 1)] for lo, hi in asked]} in t.log
    _, again = windows_run(tmp_path, monkeypatch, every_minute, total=total, spans=spans, offline=True)
    assert again == []


def test_a_window_in_the_wrong_script_is_asked_once_more_then_stops_or_is_kept(tmp_path, monkeypatch):
    latin = lambda lo, hi: {"output": {"sentences": [sentence(0, [(" hello there", 0, 2000)])]}}
    for _ in range(2):  # the rerun asks once more
        with pytest.raises(wrongscript.WrongScriptError, match="hello there"):
            windows_run(tmp_path, monkeypatch, latin, total=100.0, spans=[(0.0, 100.0)])
    assert len(list((tmp_path / QWEN).glob("w-*-retry*.raw.json"))) == 2
    t, asked = windows_run(tmp_path, monkeypatch, latin, total=100.0, spans=[(0.0, 100.0)],
                           flaws=wrongscript.Flaws(accept=True))
    assert asked == [] and {"flawed": [0.0, 100.0], "why": "wrong_script"} in t.log
    answers = iter([latin(0, 0), qs(("はい", 0))])
    t, asked = windows_run(tmp_path / "b", monkeypatch, lambda lo, hi: next(answers), total=100.0, spans=[(0.0, 100.0)])
    assert len(asked) == 2 and {"wrong_script": [0.0, 100.0]} in t.log
    assert [s.text for turn in t.turns for s in turn.units] == ["はい"]
    # a rerun with calls allowed reads the window and its `-retry` from the cache: the caller (which reads the key
    # and prints the estimate on its first request) is never called
    t, again = windows_run(tmp_path / "b", monkeypatch, lambda lo, hi: pytest.fail("asked again"), total=100.0,
                           spans=[(0.0, 100.0)])
    assert again == [] and [s.text for turn in t.turns for s in turn.units] == ["はい"]


def test_a_long_window_in_the_wrong_script_is_asked_again_in_halves_parted_at_a_pause(tmp_path, monkeypatch):
    def answer(lo, hi):
        latin = {"output": {"sentences": [sentence(0, [(" hello there", 0, 2000)])]}}
        return latin if hi - lo > 200 else qs(("はい", 1000))

    spans = [(0.0, 120.0), (124.0, 280.0)]
    t, asked = windows_run(tmp_path, monkeypatch, answer, total=280.0, spans=spans)
    assert asked == [(0.0, 280.0), (0.0, 122.0), (122.0, 280.0)]
    assert [s.start for turn in t.turns for s in turn.units] == [1.0, 123.0]
    _, again = windows_run(tmp_path, monkeypatch, answer, total=280.0, spans=[], offline=True)  # the cached cut stands
    assert again == []


# --- repair ---------------------------------------------------------------------------------------------------


def gap_answers(lo, hi):
    """The window [0, 60]: a sentence at 0-10 s and one at 40-50 s, a gap Silero hears talk in between. A re-ask:
    the left neighbour's last word again (an echo), then a sentence of two words at 20-30 s, speaker 3."""
    if (lo, hi) == (0.0, 60.0):
        return {"output": {"sentences": [sentence(0, [("前", 0, 10000, "。")]), sentence(1, [("後", 40000, 50000, "。")])]}}
    ms = lambda s: int((s - lo) * 1000)  # noqa: E731
    return {"output": {"sentences": [sentence(0, [("前", ms(9.5), ms(10.4), "。")]),
                                     sentence(3, [("新しい", ms(20), ms(25)), ("話", ms(25), ms(30), "。")])]}}


def test_a_gap_is_asked_again_and_comes_back_as_a_segment_a_sentence(tmp_path, monkeypatch):
    spans = [(0.0, 10.0), (20.0, 30.0), (40.0, 50.0)]
    t, asked = windows_run(tmp_path, monkeypatch, gap_answers, total=60.0, spans=spans, repair="on")
    assert asked[0] == (0.0, 60.0) and len(asked) == 2 and asked[1][0] < 20.0 < 30.0 < asked[1][1]
    units = [(u.start, u.end, u.text, u.speaker) for turn in t.turns for u in turn.units]
    assert units == [(0.0, 10.0, "前。", "S0"), (20.0, 30.0, "新しい話。", None), (40.0, 50.0, "後。", "S1")]
    entry = next(e for e in t.log if e.get("repair") == "miss")
    assert entry["via"] == qwen.QWEN and entry["inserted"] == 1 and entry["speakers"] == {}  # no voices: unknown
    _, again = windows_run(tmp_path, monkeypatch, gap_answers, total=60.0, spans=spans, repair="on", offline=True)
    assert again == []  # the re-ask is cached beside the windows


def test_a_song_is_asked_again_as_the_gap_alone(tmp_path, monkeypatch):
    """Qwen's song re-ask has no padding (SONG_PAD): beside a second of talk it writes the talk only."""
    from finesub.speech.joint import singing

    monkeypatch.setattr(singing, "sung_spans", lambda pcm: [(12.0, 38.0)])
    t, asked = windows_run(tmp_path, monkeypatch, gap_answers, total=60.0, spans=[(0.0, 10.0), (40.0, 50.0)],
                           repair="on")
    assert len(asked) == 2 and asked[1] == pytest.approx((10.3, 39.7))
    assert next(e for e in t.log if e.get("repair") == "miss")["song"] is True


def test_repair_off_asks_no_gap_again(tmp_path, monkeypatch):
    t, asked = windows_run(tmp_path, monkeypatch, gap_answers, total=60.0,
                           spans=[(0.0, 10.0), (20.0, 30.0), (40.0, 50.0)])
    assert asked == [(0.0, 60.0)] and not any(e.get("repair") for e in t.log)


# --- wrong-language stretches -------------------------------------------------------------------------------------

JA, ZH = "今日はいい天気ですね本当に", "今天天气很好真的不错呢"
SPEECH = [(s, s + 6.0) for s in range(0, 500, 10)]  # a sentence every 10 s, 6 s long


def written_as(lang):
    """Answers that write each sentence at 10 s steps in `lang(source second, window start)`, window-relative."""
    def answer(lo, hi):
        out = [sentence(0, [(lang(s, lo), int((s - lo) * 1000), int((s + 6 - lo) * 1000), "。")])
               for s, _ in SPEECH if lo <= s + 3 < hi]
        return {"output": {"sentences": out}}
    return answer


real = written_as(lambda s, lo: ZH if 200 <= s < 240 else JA)  # a Japanese programme with a real Chinese clip


def inertia(lo, hi):
    """A window that starts inside the clip goes on in Chinese to 330 s; re-asks (short) are right."""
    if hi - lo > 100 and lo > 0:
        return written_as(lambda s, lo: ZH if s < 330 else JA)(lo, hi)
    return real(lo, hi)


def test_a_stretch_written_in_the_wrong_language_is_asked_again_with_repair_off_and_cached(tmp_path, monkeypatch):
    t, asked = windows_run(tmp_path, monkeypatch, inertia, total=500.0, spans=SPEECH)
    windows = next(e["windows"] for e in t.log if "windows" in e)
    assert len(windows) == 2 and windows[1][0] < 240  # the second window starts inside the clip
    units = [u for turn in t.turns for u in turn.units]
    assert [u.text for u in units] == [(ZH if 200 <= s < 240 else JA) + "。" for s, _ in SPEECH]
    entry = next(e["language"] for e in t.log if "language" in e)
    assert entry["wrong"] == 1 and entry["replaced"] and entry["stopped"] == "original not in zh"
    assert any(name.startswith("l-") for name, _ in next(e["keys"] for e in t.log if "keys" in e))
    _, again = windows_run(tmp_path, monkeypatch, inertia, total=500.0, spans=SPEECH, offline=True)
    assert again == []  # the re-asks are cached beside the repair's


def test_an_undecided_vote_is_asked_of_qwen_audio_3_0_whose_one_sentence_is_read(tmp_path, monkeypatch):
    def unsure(lo, hi):  # the vote's re-ask comes back half Chinese
        if hi - lo > 100:
            return inertia(lo, hi)
        return {"output": {"sentences": [sentence(0, [(JA, 0, 1000, "。")]), sentence(0, [(ZH, 1000, 2000, "。")])]}}

    def flat(lo, hi):  # FALLBACK_MODEL: one `sentence`, no speakers
        words = [w for s in real(lo, hi)["output"]["sentences"] for w in s["words"]]
        return {"output": {"sentence": {"begin_time": 0, "end_time": int((hi - lo) * 1000), "text": "", "words": words}}}

    t, asked = windows_run(tmp_path, monkeypatch, unsure, total=500.0, spans=SPEECH, fallback=flat)
    entry = next(e["language"] for e in t.log if "language" in e)
    assert entry["wrong"] == 1 and entry["fallback"] == [entry["vote"]] and asked.count(("3.0", *entry["vote"])) == 1
    t, _ = windows_run(tmp_path / "b", monkeypatch, unsure, total=500.0, spans=SPEECH)  # no fallback: kept, warned
    entry = next(e["language"] for e in t.log if "language" in e)
    assert entry["gave_up"] == "undecided" and "replaced" not in entry


def test_a_group_qwen_fails_on_is_replaced_by_qwen_audio_3_0_and_read_back_from_the_cache(tmp_path, monkeypatch):
    calls = []

    def failing(lo, hi):  # 3.1: the windows and the vote answer, the walk's groups fail
        if hi - lo > 100:
            return inertia(lo, hi)
        calls.append((lo, hi))
        if len(calls) > 1:
            raise qwen.QwenAsrError("HTTP 500")
        return real(lo, hi)

    def flat(lo, hi):
        words = [w for s in real(lo, hi)["output"]["sentences"] for w in s["words"]]
        return {"output": {"sentence": {"begin_time": 0, "end_time": int((hi - lo) * 1000), "text": "", "words": words}}}

    t, asked = windows_run(tmp_path, monkeypatch, failing, total=500.0, spans=SPEECH, fallback=flat)
    entry = next(e["language"] for e in t.log if "language" in e)
    assert entry["replaced"] and len(entry["fallback"]) == len(entry["replaced"]) and "gave_up" not in entry
    units = [u for turn in t.turns for u in turn.units]
    assert [u.text for u in units] == [(ZH if 200 <= s < 240 else JA) + "。" for s, _ in SPEECH]
    assert {u.speaker for u in units if 300 <= u.start < 330} == {None}  # 3.0: no speakers
    never = lambda lo, hi: pytest.fail("asked again")  # noqa: E731
    for offline in (True, False):  # replay and resume read 3.0's cached answers where 3.1 had failed
        t2, again = windows_run(tmp_path, monkeypatch, never, total=500.0, spans=SPEECH, fallback=never,
                                offline=offline)
        assert again == [] and [u.text for turn in t2.turns for u in turn.units] == [u.text for u in units]
        entry2 = next(e["language"] for e in t2.log if "language" in e)
        assert (entry2["replaced"], entry2["fallback"], entry2["stopped"]) == (
            entry["replaced"], entry["fallback"], entry["stopped"])
