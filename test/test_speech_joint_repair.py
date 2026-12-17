"""The repairs of a cloud transcript (`speech/joint/repair.py`, `live.py`, the adapters' repair steps).

No model, no network: Live, Silero and the voiceprint model are fakes.
"""

from __future__ import annotations

import itertools
import json
from pathlib import Path

import numpy as np
import pytest

from finesub.api_keys import ApiKeyEntry
from finesub.speech.joint import gemini_transcribe, live, moss_timing, mosspro
from finesub.speech.joint import repair as R
from finesub.speech.joint.cache import CacheMiss, CallCache


def u(start, end, text, speaker="A"):
    return {"start": start, "end": end, "text": text, "speaker": speaker}


# --- detection ----------------------------------------------------------------------------------------------


def test_gaps_are_the_surveys_and_only_the_ones_silero_hears_speech_in():
    units = [u(0.0, 1.0, "a"), u(3.4, 4.0, "b"), u(10.0, 11.0, "c")]
    speech = mosspro.SpeechSpans(Path("x.flac"), [(5.0, 7.0)], np.zeros(12 * 16000, np.int16))
    found = R.gaps(units, 12.0, speech)
    # 1.0-3.4 widened by PAD is a 1.8 s gap (under GAP_MIN); 11.3-12.0 is under GAP_MIN too
    assert [(round(g.start, 1), round(g.end, 1)) for g in found] == [(4.3, 9.7)]


def test_merged_gaps_stop_at_the_longest_span():
    gaps = [R.Gap(10 + 50 * k, 20 + 50 * k, 5.0) for k in range(4)]
    assert [(a, b) for a, b, _ in R.merged(gaps, longest=100)] == [(10, 70), (110, 170)]


def test_gaps_closer_than_a_minute_merge_for_timed_re_asks():
    gs = [R.Gap(0, 5, 2), R.Gap(50, 55, 2), R.Gap(200, 205, 2)]
    assert [(a, b, len(g)) for a, b, g in R.merged(gs)] == [(0, 55, 2), (200, 205, 1)]


def test_runs_of_ten_or_more_and_which_are_too_fast_to_be_said():
    oh = [u(1.0 + 0.05 * k, 1.05 + 0.05 * k, "Oh") for k in range(30)]
    go = [u(10.0 + 0.3 * k, 10.25 + 0.3 * k, "走") for k in range(10)]
    few = [u(20.0 + 0.3 * k, 20.25 + 0.3 * k, "对") for k in range(9)]
    found = R.runs(oh + go + few)
    assert [(r.unit, r.times, r.fast) for r in found] == [("oh", 30, True), ("走", 10, False)]


def test_a_fast_run_keeps_four_repetitions_a_second_spread_evenly():
    oh = [u(1.0 + 0.05 * k, 1.05 + 0.05 * k, "Oh") for k in range(30)]
    run = R.runs(oh)[0]
    patch = R.patch_fast(oh, run)
    assert len(patch) == 6  # 1.5 s x 4
    assert patch[0]["start"] == 1.0 and patch[-1]["end"] == pytest.approx(2.5)
    assert len({round(p["end"] - p["start"], 3) for p in patch}) == 1


def test_the_longest_run_not_the_total_decides_a_live_replacement():
    assert R.longest_run("哇哦。走走走走走走。吓我一跳。走走走走走。", "走") == 6
    assert R.longest_run("whoa whoa whoa", "woah") == 0  # another spelling is another unit
    assert R.longest_run("always Russian", "oh") == 0


def test_echo_of_the_neighbours_is_trimmed_from_both_edges():
    texts = ["について", "一緒", "に", "新しい", "話", "では"]
    assert R.trim_echo(texts, "これについて一緒に", "ではまた") == (3, 5)
    assert R.trim_echo(["あ", "い"], "あ", "") == (0, 2)  # one character is not an echo


def test_live_text_between_the_anchors_is_new_and_variants_of_them_are_not():
    left, right = R.key("今天天气不错。"), R.key("我们走吧")
    assert R.anchored("今天天气不错。出现了今天的第一个bug。我们走吧", left, right) == ("出现了今天的第一个bug。", None)
    assert R.anchored("这车没见过。车迷见过。我们走吧", R.key("这车没见过"), right) == ("", "echo")
    assert R.anchored("今天天气不错我们走吧", left, right) == ("", "nothing_between")
    assert R.anchored("完全不同的一句话", left, right) == ("", "unheard")  # no telling where the gap is
    assert R.anchored("That's fascinating. That's a fascinating thing", R.key("That's fascinating"), "") == ("", "echo")
    assert R.anchored("我们走吧。下次再说", "", right) == ("", "nothing_between")  # before the first word: nothing new
    assert R.anchored("先说一句。我们走吧", "", right) == ("先说一句。", None)


def test_implausible_text():
    assert R.implausible("。、", 3.0, "zh") == "empty"
    assert R.implausible("あ" * 80, 2.0, "ja") == "too_dense"
    assert R.implausible("これは日本語です", 3.0, "en") == "script"
    assert R.implausible("打球吧", 3.0, "zh") is None


def test_blocks_split_each_speaker_at_pauses_and_drop_short_ones():
    units = [u(0.0, 0.4, "a"), u(0.5, 1.2, "b"), u(2.0, 2.3, "c"), u(0.1, 1.5, "x", "B"), u(5, 6, "n", None)]
    assert R.blocks(units) == [{"start": 0.0, "end": 1.2, "speaker": "A"}, {"start": 0.1, "end": 1.5, "speaker": "B"}]


def test_mode_rejects_unknown_values():
    assert R.mode(" ON ") == "on"
    with pytest.raises(ValueError):
        R.mode("auto")


# --- the Live client ----------------------------------------------------------------------------------------


class FakeSocket:
    def __init__(self, replies):
        self.sent, self.replies, self.header, self.closed = [], list(replies), None, False

    def send(self, data):
        self.sent.append(json.loads(data))

    def recv(self):
        if not self.replies:
            raise type("WebSocketTimeoutException", (Exception,), {})()
        return self.replies.pop(0)

    def settimeout(self, _):
        pass

    def close(self):
        self.closed = True


def transcription(text):
    return json.dumps({"serverContent": {"inputTranscription": {"text": text}}})


DONE = json.dumps({"serverContent": {"generationComplete": True}})


def test_live_sends_the_key_in_a_header_and_joins_the_text(monkeypatch):
    seen = []

    def connect(url, *, header, **_):
        seen.append((url, header))
        # what comes after generationComplete is not waited for
        return FakeSocket(['{"setupComplete": {}}', transcription("打球"), transcription("吧"), DONE, transcription("多")])

    client = live.Live(entries=[ApiKeyEntry(name="a", key="SECRET")], connect=connect, sleep=lambda _: None)
    assert client(b"\x00" * 3200, language="zh") == "打球吧"
    url, header = seen[0]
    assert "SECRET" not in url and header == ["x-goog-api-key: SECRET"]


def test_live_streams_the_audio_past_the_burst_at_its_rate():
    now = [0.0]
    socket = FakeSocket(['{"setupComplete": {}}', transcription("嗯"), DONE])
    sent_at = []
    socket.send = lambda data: sent_at.append(now[0]) if "audio" in data else None

    def sleep(seconds):
        now[0] += seconds

    client = live.Live(entries=[ApiKeyEntry(name="a", key="K")], connect=lambda url, **_: socket, sleep=sleep,
                       clock=lambda: now[0])
    seconds = 120.0
    assert client(b"\x00" * int(live.SR * 2 * seconds), language="ja") == "嗯"
    chunk = live.CHUNK / (live.SR * 2)
    burst = round(live.BURST / chunk)
    assert sent_at[burst - 1] == 0.0  # the burst goes at once
    assert now[0] == pytest.approx((seconds + live.TAIL - live.BURST) / live.RATE)  # the rest at RATE x real time
    assert sent_at[burst + 30] == pytest.approx(30 * chunk / live.RATE)  # chunk n waits for the n - 1 before it


def test_live_retries_a_refused_connection_and_never_shows_the_key():
    attempts = []

    def connect(url, **_):
        attempts.append(1)
        raise ConnectionError(f"1011 You exceeded your current quota at {url}?key=SECRET")

    client = live.Live(entries=[ApiKeyEntry(name="a", key="SECRET")], connect=connect, sleep=lambda _: None)
    with pytest.raises(live.LiveError) as error:
        client(b"", language="ja")
    assert len(attempts) == live.ATTEMPTS and "SECRET" not in str(error.value) and "<key>" in str(error.value)


def test_live_setup_names_the_language_only_when_it_has_a_code():
    assert live.setup_message("ja")["setup"]["inputAudioTranscription"]["languageCodes"] == ["ja-JP"]
    assert "languageCodes" not in live.setup_message("ko")["setup"]["inputAudioTranscription"]
    assert live.setup_message(None)["setup"]["realtimeInputConfig"] == {"automaticActivityDetection": {"disabled": True}}


# --- Gemini ---------------------------------------------------------------------------------------------------


@pytest.fixture
def source(tmp_path, monkeypatch) -> Path:
    path = tmp_path / "source.wav"
    path.write_bytes(b"RIFF" + bytes(4096))
    monkeypatch.setattr(gemini_transcribe, "extract_upload_mp3", lambda src, a, b, out, **_: Path(out))
    # Silero: speech in every frame (S5b then spreads Live's text over the whole span).
    monkeypatch.setattr(moss_timing, "frame_probabilities", lambda pcm, tail=False: np.ones(len(pcm) // moss_timing.HOP))
    # the local repairs (collapse, re-timing, voice merge) have their own tests (`test_speech_joint_retime.py`)
    monkeypatch.setattr(gemini_transcribe, "local_fixes", lambda units, **_: (units, []))
    return path


@pytest.fixture(autouse=True)
def exhaustive_assignment(monkeypatch):
    """Matching by voice pairs labels with scipy's Hungarian (`relink._assign`), a [cloud] dependency; the handful of
    labels here are paired by trying every one-to-one pairing instead, so the suite needs no scipy."""
    from finesub.speech.joint import relink

    def assign(sim):
        rows, cols = sim.shape
        if rows > cols:
            c, r = assign(sim.T)
            return r, c
        best = max(itertools.permutations(range(cols), rows), key=lambda p: sum(sim[i, j] for i, j in enumerate(p)))
        return list(range(rows)), list(best)

    monkeypatch.setattr(relink, "_assign", assign)


class FakeVoiceprints:
    """A voice is the PCM's level: every 1000 is another person."""

    error = None

    def embed(self):
        def embed(piece, mask):
            v = np.zeros(8)
            v[int(round(float(np.median(piece)) * 32768 / 1000))] = 1.0
            return v

        return embed


def levels(total, people):
    pcm = np.zeros(int(total * 16000), np.int16)
    for a, b, k in people:
        pcm[int(a * 16000):int(b * 16000)] = 1000 * k
    return pcm


def answer(words):
    return {"status": "completed", "steps": [{"content": [{"type": "text", "annotations": [
        {"type": "word_info", "start_offset": f"{a}s", "end_offset": f"{b}s", "speaker": s, "text": t}
        for a, b, t, s in words]}]}]}


def window_answer(words, name):
    """A Gemini window's answer: the `words` (absolute (start, end, text, speaker)) inside it, in window time."""
    _, a, b = name.split("-")
    start, end = float(a), float(b)
    return answer([(x - start, y - start, t, s) for x, y, t, s in words if start <= x < end])


def run_gemini(source, tmp_path, words, *, texts=None, voiced=(), pcm=None, repair="on", total=None, aligner=None):
    """Gemini answering `words` over `total` s (default: just past the last word); Live answers `texts[name]`."""
    asked = []
    total = total if total is not None else max(w[1] for w in words) + 1.0

    def fetch(self, name, call, *, seconds):
        if name.startswith("w-"):
            return window_answer(words, name)
        asked.append(name)
        if (texts or {}).get(name) is live.LiveError:
            raise live.LiveError("Gemini Live failed 4 times")
        if (texts or {}).get(name) is CacheMiss:
            raise CacheMiss(name)
        if name not in (texts or {}):
            pytest.fail(f"unexpected Live spot {name}")
        return {"text": texts[name]}

    mp = pytest.MonkeyPatch()
    mp.setattr(CallCache, "fetch", fetch)
    warned = []
    mp.setattr(gemini_transcribe, "current_reporter", lambda: type("R", (), {
        "warning": lambda self, *a, **k: warned.append(a), "debug": lambda self, *a, **k: None})())
    try:
        t = gemini_transcribe.transcribe(source, cache_root=tmp_path / "cloud", language="zh", caller=object(), duration=total,
                                 repair=repair, live=lambda pcm, language: pytest.fail("Live past the cache"),
                                 speech=mosspro.SpeechSpans(source, list(voiced), pcm if pcm is not None else
                                                            np.zeros(int(total * 16000), np.int16)),
                                 voiceprints=FakeVoiceprints(), aligner=aligner)
    finally:
        mp.undo()
    return t, asked, warned


def talk(a, b, speaker="spk:0", step=0.5):
    return [(a + step * k, a + step * k + 0.4, f"w{a + step * k:.1f}", speaker) for k in range(int((b - a) / step))]


def chars(a, text, speaker="spk:0"):
    """One word per character from `a`, 0.4 s apart."""
    return [(a + 0.4 * k, a + 0.4 * k + 0.3, ch, speaker) for k, ch in enumerate(text)]


def said(words, a, b):
    """What Live writes of the `words` starting in [a, b)."""
    return " ".join(t for x, _, t, _ in words if a <= x < b)


def test_off_leaves_the_transcript_as_it_was(source, tmp_path):
    words = talk(0, 10) + talk(20, 30)
    off, asked, _ = run_gemini(source, tmp_path, words, voiced=[(12, 18)], repair="off")
    assert asked == [] and not any("repair" in e for e in off.log)
    assert [(x.start, x.end, x.text, x.speaker) for x in off.units()] == [
        (pytest.approx(a), pytest.approx(b), text, s) for a, b, text, s in words]


@pytest.mark.parametrize("cached", [False, True], ids=["out-to-pauses", "old-name"])
def test_a_wide_windows_edges_go_out_to_the_pauses_they_lie_in_and_an_old_window_replays(source, tmp_path,
                                                                                          monkeypatch, cached):
    words = talk(0, 10, "spk:0") + talk(20, 30, "spk:1")
    pcm = levels(31, [(0, 10, 1), (20, 30, 2), (12, 18, 2)])
    wide = said(words, 5, 10) + " 打球吧走吧 " + said(words, 20, 25)
    # the edges 4.7 s and 25.2 s (Gemini's words, 0.3 s out) lie in pauses with their middles at 4.5 s and 25.5 s
    voiced = [(0.0, 4.0), (5.0, 10.0), (12.0, 18.0), (20.0, 25.0), (26.0, 30.0)]
    name = "ctx-4.7-25.2" if cached else "ctx-4.5-25.5"
    if cached:  # cached before 2026-11-22 at the edges themselves
        monkeypatch.setattr(CallCache, "names", lambda self: [name] if self.dir.name == gemini_transcribe.LIVE_WIDE_CACHE else [])
    t, asked, _ = run_gemini(source, tmp_path, words, texts={name: wide}, voiced=voiced, pcm=pcm)
    assert asked == [name]
    entry = next(e for e in t.log if e.get("repair") == "miss")
    assert entry["heard"] == "wide" and entry["window"] == [float(x) for x in name.split("-")[1:]]
    assert "打球吧走吧" in "".join(x.text for x in t.units())


def test_a_gap_silero_hears_is_filled_from_live_as_its_own_turn_with_the_nearest_voice(source, tmp_path):
    words = talk(0, 10, "spk:0") + talk(20, 30, "spk:1")
    pcm = levels(31, [(0, 10, 1), (20, 30, 2), (12, 18, 2)])
    # Live hears the gap with Gemini's words in the 5 s either side (whole words, 0.3 s more audio)
    wide = said(words, 5, 10) + " 打球吧走吧 " + said(words, 20, 25)
    t, asked, _ = run_gemini(source, tmp_path, words, texts={"ctx-4.7-25.2": wide}, voiced=[(12, 18)], pcm=pcm)
    assert asked == ["ctx-4.7-25.2"]
    texts = [x.text for x in t.units()]
    at = texts.index("打")
    assert "".join(texts[at:at + 5]) == "打球吧走吧" and texts[at - 1] == "w9.5"
    filled = [x for x in t.units() if x.text in "打球吧走"]
    assert {x.speaker for x in filled} == {t.units()[-1].speaker}  # the voice of the second speaker
    entry = next(e for e in t.log if e.get("repair") == "miss")
    assert entry["via"] == "live" and entry["heard"] == "wide" and entry["window"] == [4.7, 25.2]
    assert entry["inserted"] == 5


def test_a_wide_answer_with_only_a_fragment_or_a_variant_of_the_neighbours_inserts_nothing(source, tmp_path):
    words = chars(5.0, "今天天气真不错") + chars(20.0, "我们走吧下次再来") + chars(40.0, "这车没见过")
    texts = {"ctx-4.7-23.4": "今天天气真不错。泡了。我们走吧下次再来",  # a fragment
             "ctx-19.7-42.2": "我们走吧下次再来。下次再来吧。这车没见过"}  # a variant of the left side
    t, asked, _ = run_gemini(source, tmp_path, words, texts=texts, voiced=[(10, 16), (28, 36)])
    assert sorted(asked) == sorted(texts) and len(t.units()) == len(words)
    assert sorted(e["skipped"] for e in t.log if e.get("repair") == "miss") == ["echo", "short"]


def test_when_the_wide_call_fails_the_gap_alone_is_heard_and_variants_of_its_neighbours_dropped(source, tmp_path):
    words = chars(5.0, "这车没见过") + chars(20.0, "我们走吧")
    texts = {"ctx-4.7-21.8": live.LiveError, "gap-7.2-19.7": "车迷见过"}
    t, asked, _ = run_gemini(source, tmp_path, words, texts=texts, voiced=[(10, 16)])
    assert asked == ["ctx-4.7-21.8", "gap-7.2-19.7"] and len(t.units()) == len(words)
    entry = next(e for e in t.log if e.get("repair") == "miss")
    assert entry["heard"] == "alone" and "failed" in entry["wide_failed"] and entry["skipped"] == "echo"
    kept, _, _ = run_gemini(source, tmp_path, words, texts=dict(texts, **{"gap-7.2-19.7": "打球吧走吧"}), voiced=[(10, 16)])
    assert "".join(x.text for x in kept.units()) == "这车没见过打球吧走吧我们走吧"
    # a replay reads what the spot alone answered then: the wide window was never stored
    replay, _, _ = run_gemini(source, tmp_path, words, texts={"ctx-4.7-21.8": CacheMiss, "gap-7.2-19.7": "打球吧走吧"},
                           voiced=[(10, 16)])
    assert [x.text for x in replay.units()] == [x.text for x in kept.units()]


def test_an_empty_wide_answer_between_two_sides_is_not_heard_and_the_gap_alone_is_asked(source, tmp_path):
    words = chars(5.0, "这车没见过") + chars(20.0, "我们走吧")
    t, asked, _ = run_gemini(source, tmp_path, words, texts={"ctx-4.7-21.8": "", "gap-7.2-19.7": "结束了结束了"},
                          voiced=[(10, 16)])
    assert asked == ["ctx-4.7-21.8", "gap-7.2-19.7"] and "结" in [x.text for x in t.units()]
    entry = next(e for e in t.log if e.get("repair") == "miss")
    assert entry["heard"] == "alone" and entry["wide_unused"] == "empty" and entry["window"] == [4.7, 21.8]
    # the gap alone failing gives the spot up with a warning; not cached (a replay of older caches) is no failure
    for alone, warnings in ((live.LiveError, 1), (CacheMiss, 0)):
        t, _, warned = run_gemini(source, tmp_path, words, texts={"ctx-4.7-21.8": "", "gap-7.2-19.7": alone},
                               voiced=[(10, 16)])
        entry = next(e for e in t.log if e.get("repair") == "miss")
        assert entry["heard"] == "wide" and entry["skipped"] == "empty" and "alone_failed" in entry
        assert len(warned) == warnings and len(t.units()) == len(words)


def test_an_english_quotation_in_a_chinese_gap_counts_when_the_wide_answer_holds_the_sides(source, tmp_path):
    words = chars(5.0, "我们的会议叫") + chars(20.0, "是一九七一年")
    wide = {"ctx-4.7-22.6": "我们的会议叫Association of Asian Studies，是一九七一年"}
    t, _, _ = run_gemini(source, tmp_path, words, texts=wide, voiced=[(10, 16)])
    assert "Association" in [x.text for x in t.units()]
    # heard alone, nothing says the English is the source's: the script check stays
    alone, _, _ = run_gemini(source, tmp_path, words, voiced=[(10, 16)],
                          texts={"ctx-4.7-22.6": live.LiveError, "gap-7.6-19.7": "Association of Asian Studies"})
    assert next(e for e in alone.log if e.get("repair") == "miss")["skipped"] == "script"


def test_a_fast_run_is_trimmed_locally_without_asking_live(source, tmp_path):
    # (under Gemini's own REPEAT, which would split the window first)
    words = talk(0, 5) + [(6.0 + 0.05 * k, 6.05 + 0.05 * k, "Oh", "spk:0") for k in range(15)] + talk(7.6, 12)
    t, asked, _ = run_gemini(source, tmp_path, words)
    assert asked == [] and [x.text for x in t.units()].count("Oh") == 3
    assert next(e for e in t.log if e.get("repair") == "repeat")["via"] == "local"


def test_a_run_at_talking_speed_is_replaced_only_when_live_says_it_far_fewer_times(source, tmp_path):
    run = [(6.0 + 0.3 * k, 6.2 + 0.3 * k, "走", "spk:0") for k in range(14)]
    words = talk(0, 5.6) + run + talk(10.5, 16)
    around = said(words, 1.0, 5.1), said(words, 10.5, 15.1)  # Gemini's words in the 5 s either side of the run
    texts = {"ctx-0.7-15.7": f"{around[0]} 哇哦。走走走走走走。吓我一跳。走走走走走。 {around[1]}"}
    t, _, _ = run_gemini(source, tmp_path, words, texts=texts, voiced=[(6.0, 10.2)])
    assert "".join(x.text for x in t.units()).count("走") == 11
    entry = next(e for e in t.log if e.get("repair") == "repeat")
    assert entry["longest"] == 6 and entry["replaced"] > 0 and entry["heard"] == "wide"
    # a wide answer without Gemini's words either side cannot place the run: the run alone is asked
    alone, asked, _ = run_gemini(source, tmp_path, words, voiced=[(6.0, 10.2)], texts={
        "ctx-0.7-15.7": "完全不同的一段话。冲冲冲冲冲冲冲。", "run-6.0-10.1": "哇哦。走走走走走走。吓我一跳。走走走走走。"})
    assert asked == ["ctx-0.7-15.7", "run-6.0-10.1"] and "".join(x.text for x in alone.units()).count("走") == 11
    assert next(e for e in alone.log if e.get("repair") == "repeat")["wide_unused"] == "unheard"
    chant, _, _ = run_gemini(source, tmp_path, words, texts={"ctx-0.7-15.7": f"{around[0]} {'走' * 18} {around[1]}"},
                          voiced=[(6.0, 10.2)])
    assert [x.text for x in chant.units()].count("走") == 14  # a real chant: Live writes it long too


@pytest.mark.parametrize("on", [True, False])
def test_a_speakerless_window_takes_the_voices_heard_elsewhere_once_turned_on(source, tmp_path, on):
    # one window, so its "elsewhere" is the speakers of another part: two windows here
    first = talk(0, 540, "spk:0", step=0.5)
    later = talk(470, 999, "spk:0", step=0.5)
    pcm = levels(1000, [(0, 1000, 1)])

    def fetch(self, name, call, *, seconds):
        if name.startswith("w-0.0-"):
            return window_answer(first, name)
        return window_answer([(x, y, t, None) for x, y, t, _ in later], name)

    mp = pytest.MonkeyPatch()
    mp.setattr(CallCache, "fetch", fetch)
    mp.setattr(R, "SPEAKERLESS_BY_VOICE", on)
    try:
        t = gemini_transcribe.transcribe(source, cache_root=tmp_path / "cloud", language="zh", caller=object(), duration=1000.0,
                                 repair="on", live=None, speech=mosspro.SpeechSpans(source, [], pcm),
                                 voiceprints=FakeVoiceprints())
    finally:
        mp.undo()
    late = [x for x in t.units() if x.start > 600]
    entry = next(e for e in t.log if e.get("repair") == "speakerless")
    if not on:  # the default: no reader has judged it
        assert late and {x.speaker for x in late} == {None} and entry["skipped"] == "off"
        return
    assert late and {x.speaker for x in late} == {t.units()[0].speaker}
    assert entry["matched"] == entry["blocks"] > 0


def test_a_failed_live_spot_is_given_up_with_a_warning(source, tmp_path, monkeypatch):
    words = talk(0, 10) + talk(20, 30)

    def fetch(self, name, call, *, seconds):
        return window_answer(words, name) if name.startswith("w-") else call()

    def down(pcm, language):
        raise live.LiveError("Gemini Live failed 4 times")

    monkeypatch.setattr(CallCache, "fetch", fetch)
    warned = []
    monkeypatch.setattr(gemini_transcribe, "current_reporter", lambda: type("R", (), {
        "warning": lambda self, *a, **k: warned.append(a), "debug": lambda self, *a, **k: None})())
    t = gemini_transcribe.transcribe(source, cache_root=tmp_path / "cloud", language="zh", caller=object(), duration=31.0,
                             repair="on", live=down, speech=mosspro.SpeechSpans(source, [(12, 18)],
                                                                                  np.zeros(31 * 16000, np.int16)),
                             voiceprints=FakeVoiceprints())
    assert [x.text for x in t.units()] == [w[2] for w in words]
    assert "failed" in next(e for e in t.log if e.get("repair") == "miss")
    assert len(warned) == 1 and "1 处" in warned[0][1]


STRETCHED = [(12.0, 17.0), (17.0, 17.3), (17.3, 17.6), (17.6, 17.9), (17.9, 18.0)]
WIDE = "ctx-4.7-25.2"


@pytest.mark.parametrize("aligned, long_gap, heard, inserted, why, cut", [
    ([(12.0, 12.6), (12.6, 13.2), (13.2, 13.8), (13.8, 14.4), (14.4, 15.0)], 5.0, "wide", 5, None, None),
    (STRETCHED, 5.0, "wide", 0, "spread", 5),
    (STRETCHED, 5.0, "alone", 0, "spread", 5),  # the wide call failed: the miss is still what counts
    ([(12.0, 12.6), (12.6, 13.2), (13.2, 16.0), (16.0, 16.3), (16.3, 16.6)], 5.0, "wide", 0, "short", 3),
    (STRETCHED, 15.0, "alone", 5, None, None),  # the 10 s miss, not the 20.5 s window, is what is judged: kept
    (STRETCHED, 15.0, "wide", 5, None, None),
    (STRETCHED, gemini_transcribe.LONG_GAP, "wide", 5, None, None),
    (None, 5.0, "wide", 5, None, None),  # S5b: not cut, though it spreads the five characters over 8 s
])
def test_a_live_fill_the_aligner_stretched_in_a_long_miss_is_cut_there(source, tmp_path, monkeypatch, aligned,
                                                                       long_gap, heard, inserted, why, cut):
    from finesub.speech.joint import aligner as aligner_module

    monkeypatch.setattr(gemini_transcribe, "LONG_GAP", long_gap)
    words = talk(0, 10, "spk:0") + talk(20, 30, "spk:1")
    wide = said(words, 5, 10) + " 打球吧走吧 " + said(words, 20, 25)
    texts = {WIDE: wide} if heard == "wide" else {WIDE: live.LiveError, "gap-10.2-19.7": "打球吧走吧"}
    monkeypatch.setattr(aligner_module, "aligned_units", lambda segments, **k: {} if aligned is None else {
        0: [{"start": s, "end": e, "text": c} for (s, e), c in zip(aligned, "打球吧走吧")]})
    t, _, _ = run_gemini(source, tmp_path, words, texts=texts, voiced=[(11, 19)],
                      pcm=levels(31, [(0, 10, 1), (20, 30, 2), (11, 19, 2)]), aligner=type("A", (), {"device": "cpu"})())
    entry = next(e for e in t.log if e.get("repair") == "miss")
    assert entry["heard"] == heard and entry["timing"] == ("S5b" if aligned is None else "aligner")
    assert entry.get("inserted", 0) == inserted and entry.get("skipped") == why and entry.get("spread") == cut
    filled = [x for x in t.units() if x.text in "打球吧走"]
    assert len(filled) == inserted
    if aligned is None or long_gap > 10:  # the rule would cut it
        assert max(x.end - x.start for x in filled) > gemini_transcribe.SPREAD_MIN


def test_a_live_fill_is_cut_at_its_first_stretched_unit():
    u = lambda s, e, text: {"start": s, "end": e, "text": text}  # noqa: E731
    fill = [u(512.8, 517.7, "今回の勝者には力をすべて"), u(531.5, 533.4, "盛"), u(534.9, 535.2, "り")]
    assert gemini_transcribe._unspread(fill) == fill[:1]
    assert gemini_transcribe._unspread([u(3.0, 4.2, "ああー")]) == [u(3.0, 4.2, "ああー")]  # a held word stays
    assert gemini_transcribe._unspread([u(124.9, 169.2, "英")] + fill[:1]) == []


def test_quota_re_asks_gemini_up_to_the_cap_and_leaves_the_rest_to_live(source, tmp_path, monkeypatch):
    holes = [(10, 20), (100, 110), (200, 210), (300, 310), (400, 410)]  # far enough apart not to merge
    edges = [0] + [x for h in holes for x in h] + [500]
    words = [w for a, b in zip(edges[::2], edges[1::2]) for w in talk(a, b)]
    voiced = [(a + 2, b - 2) for a, b in holes]
    reasks, lives = [], []

    def fetch(self, name, call, *, seconds):
        if name.startswith("w-"):
            return window_answer(words, name)
        if name.startswith("r-"):
            _, a, b = name.split("-")
            lo, hi = float(a), float(b)
            reasks.append((lo, hi))
            # the re-ask numbers the speaker S0, and hears the hole's speech
            again = [(x, y, t, "S0") for x, y, t, _ in words] + [
                (lo + 10.5 + 0.5 * k, lo + 10.9 + 0.5 * k, f"补{lo:.0f}-{k}", "S0") for k in range(18)]
            return window_answer(again, name.replace("r-", "w-"))
        lives.append(name)
        return {"text": ""}

    monkeypatch.setattr(CallCache, "fetch", fetch)
    t = gemini_transcribe.transcribe(source, cache_root=tmp_path / "cloud", language="zh", caller=object(), duration=501.0,
                             repair="quota", live=None,
                             speech=mosspro.SpeechSpans(source, voiced, levels(501, [(0, 501, 1)])),
                             voiceprints=FakeVoiceprints())
    # the fifth miss went to Live: nothing over the wide window though Gemini has words both sides, so the gap alone
    assert len(reasks) == gemini_transcribe.REASK_CAP and [n.split("-")[0] for n in lives] == ["ctx", "gap"]
    assert next(e for e in t.log if e.get("repair") == "quota_cap")["left_to_live"] == 1
    filled = [x for x in t.units() if x.text.startswith("补")]
    assert len(filled) == 18 * gemini_transcribe.REASK_CAP and {x.speaker for x in filled} == {t.units()[0].speaker}


def test_quota_re_asked_words_lose_stray_tags_and_a_stretch_written_twice(source, tmp_path, monkeypatch):
    words = [*talk(0, 100), *talk(110, 200)]

    def fetch(self, name, call, *, seconds):
        if name.startswith("w-"):
            return window_answer(words, name)
        if name.startswith("r-"):
            _, a, b = name.split("-")
            lo = float(a)
            heard = [(lo + 10.5 + 0.5 * k, lo + 10.9 + 0.5 * k, f"补{k:02d}", "S0") for k in range(18)]
            again = [x for x in words if lo <= x[0] < lo + 10] + heard + [(lo + 19.5, lo + 19.6, "spk:3", "S0")] + heard
            return window_answer(again, name.replace("r-", "w-"))
        return {"text": ""}

    monkeypatch.setattr(CallCache, "fetch", fetch)
    t = gemini_transcribe.transcribe(source, cache_root=tmp_path / "cloud", language="zh", caller=object(), duration=201.0,
                                     repair="quota", live=None,
                                     speech=mosspro.SpeechSpans(source, [(102.0, 108.0)], levels(201, [(0, 201, 1)])),
                                     voiceprints=FakeVoiceprints())
    filled = [x.text for x in t.units() if x.text.startswith("补")]
    assert sorted(filled) == [f"补{k:02d}" for k in range(18)]
    assert not any(x.text.startswith("spk:") for x in t.units())


# --- a song Silero misses on the mix: the singing detector (`SpeechSpans.sung`) --------------------------------


def sings(monkeypatch, spans, least=None):
    """The singing detector finds `spans` (source seconds), in gaps of `least` s on (None: `singing.LEAST`); -> how
    many times it ran."""
    from finesub.speech.joint import singing

    runs = []
    monkeypatch.setattr(singing, "sung_spans", lambda pcm: runs.append(1) or list(spans))
    if least is not None:
        monkeypatch.setattr(singing, "LEAST", least)
    return runs


def heard_by_timing(monkeypatch, mix=None):
    """The spans each Live fill is timed on and its voice matched by (`_timed`'s `heard`); `mix`: what Silero hears
    on the mix's piece there (None: what the suite's Silero does)."""
    seen = []
    if mix is not None:
        monkeypatch.setattr(gemini_transcribe, "_voiced_spans", lambda pcm, a, b: list(mix))
    real = gemini_transcribe._timed

    def timed(text, a, b, speaker, heard, neighbours, align):
        seen.append(list(heard))
        return real(text, a, b, speaker, heard, neighbours, align)

    monkeypatch.setattr(gemini_transcribe, "_timed", timed)
    return seen


SONG = "打球吧走吧" * 20  # 100 characters: 4 s of speech at MAX_CHARS_PER_SECOND


def test_a_gap_only_singing_opens_is_filled_from_live_and_timed_on_the_singing(source, tmp_path, monkeypatch):
    words = talk(0, 10, "spk:0") + talk(20, 30, "spk:1")
    wide = said(words, 5, 10) + " 打球吧走吧 " + said(words, 20, 25)
    t, asked, _ = run_gemini(source, tmp_path, words, texts={WIDE: wide})
    assert asked == []  # the mix hears nothing, nor does the detector (the suite's): no spot
    sings(monkeypatch, [(12.0, 18.0)])
    t, asked, _ = run_gemini(source, tmp_path, words, texts={WIDE: wide})
    assert asked == []  # the gap is 9.4 s: shorter than `singing.LEAST`, the detector is not asked
    sings(monkeypatch, [(12.0, 18.0)], least=9.0)
    seen = heard_by_timing(monkeypatch, mix=[])
    t, asked, _ = run_gemini(source, tmp_path, words, texts={WIDE: wide})
    assert asked == [WIDE]
    entry = next(e for e in t.log if e.get("repair") == "miss")
    assert entry["voiced"] == 0.0 and entry["sung"] == 6.0 and entry["inserted"] == 5 and entry["timing"] == "S5b"
    assert seen == [[(12.0, 18.0)]]  # S5b, and the voice match, read the singing


@pytest.mark.parametrize("sung, inserted", [([(11.0, 19.0)], 100), ([(12.0, 15.0)], 0)], ids=["song", "short"])
def test_a_fill_too_dense_for_the_mix_is_judged_on_the_singing(source, tmp_path, monkeypatch, sung, inserted):
    """The C2 English case: the mix opens the gap (2 s here, 15.9 s there) but holds a fifth of the song, so Live's
    lyrics were `too_dense`; the singing is asked then (the gap, under `singing.LEAST`, did not ask it), and times
    the fill where it holds more than the mix."""
    words = talk(0, 10, "spk:0") + talk(20, 30, "spk:1")
    wide = said(words, 5, 10) + f" {SONG} " + said(words, 20, 25)
    sings(monkeypatch, sung)
    seen = heard_by_timing(monkeypatch, mix=[(12.0, 14.0)])
    t, asked, _ = run_gemini(source, tmp_path, words, texts={WIDE: wide}, voiced=[(12.0, 14.0)])
    entry = next(e for e in t.log if e.get("repair") == "miss")
    assert entry["voiced"] == 2.0 and entry["sung"] == sum(b - a for a, b in sung)
    assert entry.get("inserted", 0) == inserted
    if inserted:
        assert seen == [sung]  # the mix's 12-14 s and the singing together
    else:
        assert entry["skipped"] == "too_dense" and seen == []


def test_a_fill_the_mix_holds_enough_for_asks_no_singing(source, tmp_path, monkeypatch):
    words = talk(0, 10, "spk:0") + talk(20, 30, "spk:1")
    wide = said(words, 5, 10) + " 打球吧走吧 " + said(words, 20, 25)
    runs = sings(monkeypatch, [(11.0, 19.0)])
    seen = heard_by_timing(monkeypatch)
    t, _, _ = run_gemini(source, tmp_path, words, texts={WIDE: wide}, voiced=[(12.0, 14.0)])
    entry = next(e for e in t.log if e.get("repair") == "miss")
    assert runs == [] and "sung" not in entry and entry["inserted"] == 5
    assert len(seen) == 1 and seen[0] != [(11.0, 19.0)]  # Silero on the mix's piece, as before


def test_quota_re_asks_the_gaps_with_the_most_voice_first_singing_counted(source, tmp_path, monkeypatch):
    from finesub.speech.joint.relink import Voices

    monkeypatch.setattr(gemini_transcribe, "REASK_CAP", 1)
    sings(monkeypatch, [(205.0, 215.0)])  # 10 s sung where the mix hears nothing
    units = [{"start": a, "end": b, "text": "x", "speaker": "A"} for a, b in ((0, 100), (120, 200), (220, 400))]
    speech = mosspro.SpeechSpans(source, [(102.0, 104.0)], levels(401, [(0, 401, 1)]))
    asked = []
    voices = Voices(speech.pcm, FakeVoiceprints(), R.blocks(units))
    gemini_transcribe.reasked(units, total=401.0, ask=lambda lo, hi: asked.append((lo, hi)) or [], speech=speech,
                      voices=voices, speakerless=[])
    assert len(asked) == 1 and asked[0][0] < 200.3 and asked[0][1] > 219.7  # the sung gap, not the 2 s one


def test_mai2_re_asks_a_gap_only_singing_opens(source, tmp_path, monkeypatch):
    words = eng(0, 10, 0) + eng(20, 30, 1)

    def reask(lo, hi):
        return [(x, y, t, s) for x, y, t, s in words if lo <= x < hi] + [(13.5, 13.9, "la", 0), (14.0, 14.4, "la", 0)]

    pcm = levels(31.0, [(0, 10, 1), (13, 14.5, 2), (20, 30, 2)])
    _, asked = run_mai2(source, tmp_path, words, reask, voiced=[], pcm=pcm, total=31.0)
    assert asked == []
    sings(monkeypatch, [(12.0, 18.0)], least=9.0)  # the gap is 9.4 s
    t, asked = run_mai2(source, tmp_path, words, reask, voiced=[], pcm=pcm, total=31.0)
    assert len(asked) == 1 and [x.text for x in t.units()].count("la") == 2



@pytest.mark.parametrize("end, matched", [(14.0, False), (16.0, True)])
def test_a_repair_s_piece_takes_a_voice_only_from_five_seconds_of_it(end, matched):
    """`Voices.nearest` (Gemini Live's pieces): a piece with under `relink.RESCUE_MIN` s of voice is no one, however
    alike it sounds (owner 2026-11-21)."""
    from finesub.speech.joint.relink import Voices

    pcm = levels(31, [(0, 10, 1), (20, 30, 2), (10, 20, 2)])
    voices = Voices(lambda: pcm, FakeVoiceprints(), [{"start": 0.0, "end": 10.0, "speaker": "A"},
                                                     {"start": 20.0, "end": 30.0, "speaker": "B"}])
    assert voices.nearest({"start": 10.0, "end": end}) == ("B" if matched else None)


# --- MAI2 -----------------------------------------------------------------------------------------------------


def run_mai2(source, tmp_path, words, reask, *, voiced, pcm, total):
    from finesub.speech.joint import mai2

    asked = []

    def fetch(self, name, call, *, seconds):
        if name.startswith("w-"):
            return {"words": [{"start": a, "end": b, "word": t, "speaker": s} for a, b, t, s in words]}
        _, a, b = name.split("-")
        asked.append((float(a), float(b)))
        return {"words": [{"start": x - float(a), "end": y - float(a), "word": t, "speaker": s}
                          for x, y, t, s in reask(float(a), float(b))]}

    mp = pytest.MonkeyPatch()
    mp.setattr(CallCache, "fetch", fetch)
    mp.setattr(mai2, "extract_upload_mp3", lambda src, a, b, out, **_: Path(out))
    try:
        t = mai2.transcribe(source, cache_root=tmp_path / "cloud", language="en", via="openrouter", repair="on",
                            caller=object(), duration=total, speech=mosspro.SpeechSpans(source, voiced, pcm),
                            voiceprints=FakeVoiceprints())
    finally:
        mp.undo()
    return t, asked


def eng(a, b, speaker):
    return [(a + 0.5 * k, a + 0.5 * k + 0.4, f"s{speaker}w{a}{k}", speaker) for k in range(int((b - a) / 0.5))]


def test_mai2_re_asks_a_gap_and_matches_its_speakers_by_voice(source, tmp_path):
    words = eng(0, 10, 0) + eng(20, 30, 1)

    def reask(lo, hi):  # numbers its speakers the other way round, and repeats the left neighbour's last word
        return ([(x, y, t, 1 - s) for x, y, t, s in words if lo <= x < hi]
                + [(13.0, 13.3, "s0w019", 0), (13.5, 13.9, "hello", 0), (14.0, 14.4, "there", 0)])

    pcm = levels(31.0, [(0, 10, 1), (13, 14.5, 2), (20, 30, 2)])
    t, asked = run_mai2(source, tmp_path, words, reask, voiced=[(12, 18)], pcm=pcm, total=31.0)
    assert asked == [(0.2, 29.7)]
    got = [(x.text, x.speaker) for x in t.units() if x.text in ("hello", "there")]
    assert got == [("hello", "S1"), ("there", "S1")]  # the re-ask's 0 sounds like the transcript's S1
    assert [x.text for x in t.units()].count("s0w019") == 1  # the echo of the left neighbour is dropped
    entry = next(e for e in t.log if e.get("repair") == "miss")
    assert entry["via"] == "mai2" and entry["inserted"] == 2


@pytest.mark.parametrize("end, matched", [(17.0, False), (18.0, True)])
def test_a_re_ask_s_label_with_under_five_seconds_of_voice_is_no_one(source, tmp_path, end, matched):
    """A re-asked label is matched by voice only from `relink.RESCUE_MIN` s of it (owner 2026-11-21): 4 s that
    sound like S1 stay unknown, 6 s are S1. The talk in the padding no longer links it."""
    words = eng(0, 10, 0) + eng(20, 30, 1)
    pcm = levels(31.0, [(0, 10, 1), (12, 18, 2), (20, 30, 2)])
    t, _ = run_mai2(source, tmp_path, words, lambda lo, hi: eng(12 if matched else 13, end, 7), voiced=[(12, 18)],
                    pcm=pcm, total=31.0)
    said = {x.speaker for x in t.units() if 12 <= x.start < end}
    assert said == ({"S1"} if matched else {None})  # no speaker: written as `unknown`


def test_a_gap_longer_than_a_window_is_not_asked_again():
    """A window the backend heard nothing in (Qwen's silent first 290 s) is not sent again."""
    units = [u(0.0, 5.0, "a"), u(400.0, 405.0, "b")]
    speech = mosspro.SpeechSpans(Path("x.flac"), [(10.0, 390.0)], np.zeros(406 * 16000, np.int16))
    asked = []
    out, log = R.reask(units, via="x", name="X", total=406.0, ask=lambda lo, hi: asked.append((lo, hi)) or [],
                       speech=speech, voiceprints=FakeVoiceprints(), window=290.0)
    assert asked == [] and out == units and log[0]["skipped"] == "longer than a window"


def test_mai2_failed_re_ask_is_given_up_and_the_rest_goes_on(source, tmp_path):
    from finesub.speech.joint import mai2

    words = eng(0, 10, 0) + eng(20, 100, 1) + eng(110, 130, 0)

    def reask(lo, hi):
        if lo < 50:
            raise mai2.Mai2Error("HTTP 400: bad", status=400)
        return [(x, y, t, s) for x, y, t, s in words if lo <= x < hi] + [(104.0, 104.4, "late", 0)]

    t, asked = run_mai2(source, tmp_path, words, reask, voiced=[(12, 18), (102, 108)],
                        pcm=np.zeros(131 * 16000, np.int16), total=131.0)
    assert len(asked) == 2 and "late" in [x.text for x in t.units()]
    assert "failed" in next(e for e in t.log if e.get("repair") == "miss")


@pytest.fixture
def no_misses(monkeypatch):
    """No gap opens on Silero's mix (`repair.GATE`; nothing is sung here): a test of Scribe's collapses and
    glued words sees no miss re-asked over the stitched words."""
    monkeypatch.setattr(R, "GATE", float("inf"))


def run_scribe(source, tmp_path, answer, reask, *, total, repair="on", pcm=None, voiceprints=None, heard=None):
    """Scribe answering `answer`, a re-ask `reask` (absolute words; an exception is raised); `pcm` the voices,
    `heard` Silero's spans on the mix (all of it by default)."""
    from finesub.speech.joint import scribe

    asked = []

    def fetch(self, name, call, *, seconds):
        if name == scribe.CALL:
            return answer
        _, a, b = name.split("-")
        asked.append((float(a), float(b)))
        if isinstance(reask, Exception):
            raise reask
        return {"words": [dict(w, start=w["start"] - float(a), end=w["end"] - float(a),
                               characters=[dict(c, start=c["start"] - float(a), end=c["end"] - float(a))
                                           for c in w.get("characters") or []]) for w in reask]}

    mp = pytest.MonkeyPatch()
    mp.setattr(CallCache, "fetch", fetch)
    try:
        t = scribe.transcribe(source, cache_root=tmp_path / "cloud", language="ja", repair=repair, caller=object(),
                              duration=total, speech=mosspro.SpeechSpans(
                                  source, [(0, total)] if heard is None else heard, pcm if pcm is not None else
                                  np.zeros(int(total) * 16000, np.int16)),
                              voiceprints=voiceprints or FakeVoiceprints())
    finally:
        mp.undo()
    return t, asked


def sw(start, end, text, speaker):
    return {"type": "word", "start": start, "end": end, "text": text, "speaker_id": speaker}


@pytest.mark.usefixtures("no_misses")
def test_scribe_re_asks_a_timestamp_collapse_and_replaces_its_words(source, tmp_path):
    before = [sw(10 + 0.5 * k, 10.4 + 0.5 * k, f"w{k}", "speaker_0") for k in range(21)]  # to 20.4 s
    collapsed = [sw(25.0 + 2 * k, 25.0 + 2 * k, f"c{k}", "speaker_7") for k in range(20)]  # 25-63 s, zero length
    tail = [sw(63.02, 63.06, "ct", "speaker_7")]  # the run's closing word gets a few ms
    after = [sw(63.06, 63.3, "v", "speaker_1")] + [sw(90 + 0.5 * k, 90.4 + 0.5 * k, f"v{k}", "speaker_1")
                                                   for k in range(20)]
    answer = {"words": before + collapsed + tail + after}
    # the re-ask numbers its speakers anew, hears the padding again and echoes the last kept word
    reask = ([dict(w, speaker_id="speaker_9") for w in before if w["start"] >= 15]
             + [sw(24.0, 24.4, "w20", "speaker_9")]
             + [sw(25 + k, 25.6 + k, f"r{k}", "speaker_9") for k in range(10)]
             + [sw(62.99, 63.2, "v", "speaker_8")])  # the kept word after the hole, a little early
    t, asked = run_scribe(source, tmp_path, answer, reask, total=120.0)
    assert asked == [(15.0, 73.0)]
    texts = [(x.text, x.speaker) for x in t.units()]
    assert not any(text.startswith("c") for text, _ in texts)
    assert [text for text, _ in texts].count("v") == 1
    assert [s for text, s in texts if text.startswith("r")] == ["speaker_0"] * 10  # linked by the padding
    assert [text for text, _ in texts].count("w20") == 1
    entry = next(e for e in t.log if e.get("repair") == "collapse")
    assert entry["dropped"] == 21 and entry["inserted"] == 10 and entry["collapse"] == [25.0, 63.02]


@pytest.mark.usefixtures("no_misses")
def test_scribe_re_ask_drops_its_copy_of_a_short_kept_word_before_the_hole(source, tmp_path):
    """hina-73: the run starts on a zero-length 「、」 right after a 60 ms 「は」 the re-ask hears again 20 ms later,
    one character, too short for the echo trim."""
    before = [sw(10 + 0.5 * k, 10.4 + 0.5 * k, f"w{k}", "speaker_0") for k in range(20)] + [sw(20.0, 20.06, "は",
                                                                                               "speaker_0")]
    collapsed = [sw(20.06 + 2 * k, 20.06 + 2 * k, f"c{k}", "speaker_7") for k in range(20)]
    answer = {"words": before + collapsed}
    reask = [sw(20.02, 20.08, "は", "speaker_9")] + [sw(21 + k, 21.6 + k, f"r{k}", "speaker_9") for k in range(10)]
    t, _ = run_scribe(source, tmp_path, answer, reask, total=120.0)
    texts = [x.text for x in t.units()]
    assert texts.count("は") == 1 and texts[-10:] == [f"r{k}" for k in range(10)]


def two_collapses():
    """Words to 20.4 s, a collapse over 25-40 s, a kept word, another over 60-75 s (20 s apart: one re-ask), more
    words from 90 s."""
    return {"words": [sw(10 + 0.5 * k, 10.4 + 0.5 * k, f"w{k}", "speaker_0") for k in range(21)]
            + [sw(25.0 + k, 25.0 + k, f"c{k}", "speaker_7") for k in range(16)] + [sw(45.0, 45.5, "x", "speaker_0")]
            + [sw(60.0 + k, 60.0 + k, f"d{k}", "speaker_8") for k in range(16)]
            + [sw(90 + 0.5 * k, 90.4 + 0.5 * k, f"v{k}", "speaker_1") for k in range(20)]}


def warnings_of(monkeypatch, module):
    warned = []
    monkeypatch.setattr(module, "current_reporter", lambda: type("R", (), {
        "warning": lambda self, *a, **k: warned.append(a), "debug": lambda self, *a, **k: None})())
    return warned


@pytest.mark.usefixtures("no_misses")
def test_scribe_runs_a_minute_apart_are_one_re_ask_stored_beside_the_call_and_replayed(source, tmp_path,
                                                                                         monkeypatch):
    from finesub.speech.joint import scribe

    warnings_of(monkeypatch, scribe)
    spans = []
    monkeypatch.setattr(scribe, "upload_flac", lambda src, out, span=None: spans.append(span) or Path(out))
    reask = {"words": [sw(10.0 + k, 10.6 + k, f"r{k}", "speaker_3") for k in range(10)]}  # 25-35 s, relative

    def run(root, *, repair, offline, caller):
        return scribe.transcribe(source, cache_root=root, language="ja", repair=repair, caller=caller,
                                 offline=offline, duration=120.0,
                                 speech=mosspro.SpeechSpans(source, [(0, 120)], np.zeros(120 * 16000, np.int16)),
                                 voiceprints=FakeVoiceprints())

    answers, asked = iter([two_collapses(), reask]), []
    first = run(tmp_path / "cloud", repair="on", offline=False, caller=lambda audio, **kw: asked.append(kw) or next(answers))
    assert spans == [None, (15.0, 85.0)]
    assert asked == [{"language": "ja", "seconds": 120.0, "whole": True},  # the pool says what the source costs
                     {"language": "ja", "seconds": 70.0, "whole": False}]
    stored = tmp_path / "cloud" / scribe.REPAIR_CACHE
    assert sorted(p.name for p in stored.iterdir()) == ["identity.json", "r-15.0-85.0.raw.json"]
    assert json.loads((stored / "identity.json").read_text(encoding="utf-8"))["pad"] == R.REASK_PAD
    texts = [x.text for x in first.units()]
    assert texts == [f"w{k}" for k in range(21)] + [f"r{k}" for k in range(10)] + [f"v{k}" for k in range(20)]

    replay = run(tmp_path / "cloud", repair="quota", offline=True, caller=asked_nothing("Scribe"))
    assert replay.units() == first.units()
    (tmp_path / "call-only").mkdir()
    (tmp_path / "cloud" / scribe.SCRIBE).rename(tmp_path / "call-only" / scribe.SCRIBE)
    warned = warnings_of(monkeypatch, scribe)
    alone = run(tmp_path / "call-only", repair="on", offline=True, caller=asked_nothing("Scribe"))
    assert next(e for e in alone.log if e.get("repair"))["failed"] == "not cached (calls off)" and warned == []
    assert len(alone.units()) == len(two_collapses()["words"])


@pytest.mark.usefixtures("no_misses")
def test_scribe_pads_a_re_ask_out_to_silero_pauses_and_replays_one_padded_at_fixed_times(source, tmp_path,
                                                                                          monkeypatch):
    from finesub.speech.joint import scribe

    warnings_of(monkeypatch, scribe)
    spans = []
    monkeypatch.setattr(scribe, "upload_flac", lambda src, out, span=None: spans.append(span) or Path(out))
    reask = {"words": [sw(13.0 + k, 13.6 + k, f"r{k}", "speaker_3") for k in range(10)]}  # 25-35 s from 12 s
    heard = [(0.0, 11.5), (12.5, 87.0), (88.0, 120.0)]  # pauses at 12 s and 87.5 s, just outside the 10 s pads

    def run(root, *, offline, caller):
        return scribe.transcribe(source, cache_root=root, language="ja", repair="on", caller=caller, offline=offline,
                                 duration=120.0,
                                 speech=mosspro.SpeechSpans(source, heard, np.zeros(120 * 16000, np.int16)),
                                 voiceprints=FakeVoiceprints())

    answers = iter([two_collapses(), reask])
    first = run(tmp_path / "new", offline=False, caller=lambda audio, **kw: next(answers))
    assert spans == [None, (12.0, 87.5)]
    assert "r0" in [x.text for x in first.units()]

    # a task re-asked before the cuts moved to pauses keeps its answer
    old = tmp_path / "old" / scribe.REPAIR_CACHE
    old.mkdir(parents=True)
    (old / "r-15.0-85.0.raw.json").write_text(json.dumps({"words": [sw(10.0 + k, 10.6 + k, f"r{k}", "speaker_3")
                                                                    for k in range(10)]}), encoding="utf-8")
    whole = tmp_path / "old" / scribe.SCRIBE
    whole.mkdir()
    (whole / f"{scribe.CALL}.raw.json").write_text(json.dumps(two_collapses()), encoding="utf-8")
    replay = run(tmp_path / "old", offline=True, caller=asked_nothing("Scribe"))
    assert [x.text for x in replay.units()] == [x.text for x in first.units()]
    assert not any("failed" in e for e in replay.log)


@pytest.mark.usefixtures("no_misses")
def test_scribe_repairs_each_piece_on_its_own_words_so_a_collapse_at_a_seam_keeps_the_other_pieces(source, tmp_path,
                                                                                                     monkeypatch):
    from finesub.speech.joint import scribe

    monkeypatch.setattr(scribe, "LIMIT", 660.0)  # 15 h in production
    monkeypatch.setattr(scribe, "LONGEST", 600.0)
    spans = []
    monkeypatch.setattr(scribe, "upload_flac", lambda src, out, span=None: spans.append(span) or Path(out))

    def caller(audio, *, language, seconds, whole):
        lo, hi = spans[-1]
        if not whole:  # the re-ask hears the left piece's collapse right
            return {"words": [sw(t - lo, t - lo + 0.5, f"w{t}", "speaker_0") for t in range(int(lo) + 1, int(hi)) if t % 2]}
        # the left piece collapses over 531-569 s, across the hand-over in the middle of the overlap (550 s)
        return {"words": [sw(t - lo, t - lo + (0.0 if lo == 0 and 530 < t < 570 else 0.5), f"w{t}", "speaker_0")
                          for t in range(int(lo) + 1, int(hi) - 1, 2)]}

    t = scribe.transcribe(source, cache_root=tmp_path / "cloud", language="ja", repair="on", caller=caller,
                          duration=1000.0, voiceprints=FakeVoiceprints(),
                          speech=mosspro.SpeechSpans(source, [(0.0, 579.5), (580.5, 1000.0)],
                                                     np.zeros(1000 * 16000, np.int16)))
    assert spans[:2] == [(0.0, 580.0), (520.0, 1000.0)]
    assert [e["collapse"] for e in t.log if e.get("repair") == "collapse"] == [[531.0, 569.0]]
    units = t.units()
    assert [u.text for u in units] == [f"w{x}" for x in range(1, 999, 2)]  # each once, in order
    assert all(u.end > u.start for u in units if 510 < u.start < 590)  # no collapsed word left


@pytest.mark.usefixtures("no_misses")
@pytest.mark.parametrize("reask", [None, []], ids=["error", "nothing-in-the-hole"])
def test_scribe_keeps_a_collapse_it_could_not_re_ask_and_warns_once(source, tmp_path, monkeypatch, reask):
    from finesub.speech.joint import scribe

    warned = warnings_of(monkeypatch, scribe)
    answer = two_collapses()
    if reask is None:
        real = CallCache.fetch

        def fetch(self, name, call, *, seconds):
            if name == scribe.CALL:
                return answer
            raise scribe.ScribeError("HTTP 500")

        monkeypatch.setattr(CallCache, "fetch", fetch)
        t = scribe.transcribe(source, cache_root=tmp_path / "cloud", language="ja", repair="on", caller=object(),
                              duration=120.0, speech=mosspro.SpeechSpans(source, [(0, 120)],
                                                                         np.zeros(120 * 16000, np.int16)),
                              voiceprints=FakeVoiceprints())
        monkeypatch.setattr(CallCache, "fetch", real)
    else:
        t, _ = run_scribe(source, tmp_path, answer, reask, total=120.0)
    assert [x.text for x in t.units()] == [w["text"] for w in answer["words"]]
    assert next(e for e in t.log if e.get("repair"))["failed"] and len(warned) == 1


def glued_answer():
    """speaker_0 talks 20-24 s; one word token glues 25-84 s of talk under speaker_0's label (another voice from
    50 s on); speaker_1 talks 90-100 s."""
    text = "あいうえおかきくけこ。" * 18  # 198 characters, 0.3 s apart
    chars = [{"text": ch, "start": round(25 + 0.3 * k, 3), "end": round(25.25 + 0.3 * k, 3)} for k, ch in enumerate(text)]
    token = {**sw(25.0, chars[-1]["end"], text, "speaker_0"), "characters": chars}
    return {"words": [sw(20 + 0.5 * k, 20.45 + 0.5 * k, f"w{k}", "speaker_0") for k in range(8)] + [token]
            + [sw(90 + 0.5 * k, 90.45 + 0.5 * k, f"v{k}", "speaker_1") for k in range(20)]}


@pytest.mark.usefixtures("no_misses")
def test_scribe_re_asks_a_glued_word_and_joins_its_speakers_to_the_transcripts(source, tmp_path):
    answer = glued_answer()
    # the re-ask numbers its speakers anew: speaker_5 is speaker_0 in the padding, speaker_8 speaker_1; speaker_7
    # has speaker_1's voice; speaker_6 a voice heard only under the glued word's label
    reask = ([sw(20 + 0.5 * k, 20.45 + 0.5 * k, f"w{k}", "speaker_5") for k in range(8)]
             + [sw(25 + 0.5 * k, 25.45 + 0.5 * k, f"a{k}", "speaker_5") for k in range(50)]
             + [sw(50 + 0.5 * k, 50.45 + 0.5 * k, f"b{k}", "speaker_6") for k in range(60)]
             + [sw(80 + 0.5 * k, 80.45 + 0.5 * k, f"c{k}", "speaker_7") for k in range(18)]
             + [sw(90 + 0.5 * k, 90.45 + 0.5 * k, f"v{k}", "speaker_8") for k in range(8)])
    pcm = levels(120.0, [(20, 50, 1), (50, 80, 2), (80, 100, 4)])  # speaker_7: RESCUE_MIN s of speaker_1's voice
    t, asked = run_scribe(source, tmp_path, answer, reask, total=120.0, pcm=pcm)
    assert asked == [(15.0, 94.1)]
    said = [(x.text, x.speaker) for x in t.units()]
    assert [x for x, _ in said] == ([f"w{k}" for k in range(8)] + [f"a{k}" for k in range(50)]
                                    + [f"b{k}" for k in range(60)] + [f"c{k}" for k in range(18)]
                                    + [f"v{k}" for k in range(20)])
    speakers = {x[0]: s for x, s in said}
    # by the padding, by voice, and a new person: the glued word's label taught speaker_0 no voice
    assert (speakers["a"], speakers["c"], speakers["b"]) == ("speaker_0", "speaker_1", "c1:speaker_6")
    entry = next(e for e in t.log if e.get("repair") == "glued")
    assert entry["via"] == "scribe" and entry["glued"] == [25.0, 84.1] and entry["chars"] == 198
    assert entry["dropped"] == 197 and entry["inserted"] == 128


def test_with_no_voiceprints_a_glued_word_s_re_asked_speakers_are_new_people(source, tmp_path):
    class Offline:
        error = "offline"

        def embed(self):
            return None

    reask = ([sw(20 + 0.5 * k, 20.45 + 0.5 * k, f"w{k}", "speaker_5") for k in range(8)]
             + [sw(50 + 0.5 * k, 50.45 + 0.5 * k, f"b{k}", "speaker_6") for k in range(60)]
             + [sw(90 + 0.5 * k, 90.45 + 0.5 * k, f"v{k}", "speaker_8") for k in range(8)])
    t, _ = run_scribe(source, tmp_path, glued_answer(), reask, total=120.0, voiceprints=Offline())
    speakers = {x.text[0]: x.speaker for x in t.units()}
    assert speakers["b"] == "c1:speaker_6"  # not unknown: with no voice to tell, a new person for the judge


@pytest.mark.usefixtures("no_misses")
@pytest.mark.parametrize("how", ["off", "error", "glued-again", "not-cached"])
def test_scribe_keeps_a_glued_word_split_when_it_is_not_re_asked_and_warns_once(source, tmp_path, monkeypatch, how):
    from finesub.speech.joint import scribe

    warned = warnings_of(monkeypatch, scribe)
    answer = glued_answer()
    reask = {"error": scribe.ScribeError("HTTP 500"), "not-cached": CacheMiss("r"), "off": [],
             "glued-again": [glued_answer()["words"][20]]}[how]
    t, asked = run_scribe(source, tmp_path, answer, reask, total=120.0, repair="off" if how == "off" else "on")
    units = t.units()
    assert asked == ([] if how == "off" else [(15.0, 94.1)])
    assert len(units) == 8 + 197 + 20  # its 18 「。」 split off, the last one kept on 「こ」
    assert {x.speaker for x in units if 25 <= x.start < 85} == {"speaker_0"}
    entry = next(e for e in t.log if "glued" in e)
    assert entry["via"] == "split" and entry["glued"] == [25.0, 84.1] and entry["chars"] == 198
    assert ("failed" in entry) is (how != "off") and len(warned) == 1 and warned[0][0] == "scribe-glued"


@pytest.mark.parametrize("mix", [True, False], ids=["talk", "song"])
def test_scribe_re_asks_a_gap_a_voice_is_heard_in_and_keeps_the_transcripts_order(source, tmp_path, monkeypatch, mix):
    from finesub.speech.joint import scribe

    warnings_of(monkeypatch, scribe)
    # "b" before "a" in the answer, out of start order: the recovered words go in, nothing else moves
    answer = {"words": [sw(0.5, 1.0, "b", "speaker_0"), sw(0.2, 0.4, "a", "speaker_0")]
              + [sw(1 + k, 1.4 + k, f"w{k}", "speaker_0") for k in range(10)]
              + [sw(40 + k, 40.4 + k, f"v{k}", "speaker_0") for k in range(10)]}
    # the re-ask hears the neighbours again either side of the gap (10.7-39.7 s)
    reask = [sw(9.0, 9.4, "w8", "speaker_2"), *(sw(20 + k, 20.4 + k, f"la{k}", "speaker_2") for k in range(5)),
             sw(40.0, 40.4, "v0", "speaker_2")]
    heard = [(0.0, 11.0), (40.0, 50.0)]
    if mix:
        heard.insert(1, (19.0, 26.0))
    else:  # Silero on the mix hears 0.3 s of the gap; the singing detector, the song
        sings(monkeypatch, [(19.0, 26.0)])
    t, asked = run_scribe(source, tmp_path, answer, reask, total=60.0, heard=heard)
    assert len(asked) == 1 and asked[0][0] <= 10.7 and asked[0][1] >= 39.7
    assert [u.text for u in t.units()] == (["b", "a"] + [f"w{k}" for k in range(10)] + [f"la{k}" for k in range(5)]
                                           + [f"v{k}" for k in range(10)])
    miss = next(e for e in t.log if e.get("repair") == "miss")
    assert miss["via"] == "scribe" and miss["inserted"] == 5


def test_a_re_ask_s_loop_in_a_gap_is_not_taken(source, tmp_path, monkeypatch):
    from finesub.speech.joint import scribe

    warnings_of(monkeypatch, scribe)
    answer = {"words": [sw(1 + k, 1.4 + k, f"w{k}", "speaker_0") for k in range(10)]
              + [sw(40 + k, 40.4 + k, f"v{k}", "speaker_0") for k in range(10)]}
    # in the gap (10.7-39.7 s): two words heard, then the re-ask loops at one point (Scribe, c1-zh)
    reask = [sw(15.0, 15.4, "la", "speaker_2"), sw(16.0, 16.4, "di", "speaker_2"),
             *(sw(20.0, 20.0, "嘘", "speaker_2") for _ in range(R.REPEAT_MIN))]
    t, _ = run_scribe(source, tmp_path, answer, reask, total=60.0, heard=[(0.0, 11.0), (15.0, 26.0), (40.0, 50.0)])
    assert [u.text for u in t.units()][10:12] == ["la", "di"] and "嘘" not in [u.text for u in t.units()]
    miss = next(e for e in t.log if e.get("repair") == "miss")
    assert (miss["inserted"], miss["looped"]) == (2, R.REPEAT_MIN)


def test_a_refrain_at_a_singer_s_pace_is_taken(source, tmp_path, monkeypatch):
    """Ten "na" half a second apart are sung, not a loop: kept (only a run quicker than anyone talks is dropped)."""
    from finesub.speech.joint import scribe

    warnings_of(monkeypatch, scribe)
    answer = {"words": [sw(1 + k, 1.4 + k, f"w{k}", "speaker_0") for k in range(10)]
              + [sw(40 + k, 40.4 + k, f"v{k}", "speaker_0") for k in range(10)]}
    reask = [sw(15.0 + 0.5 * k, 15.4 + 0.5 * k, "na", "speaker_2") for k in range(R.REPEAT_MIN)]
    t, _ = run_scribe(source, tmp_path, answer, reask, total=60.0, heard=[(0.0, 11.0), (15.0, 26.0), (40.0, 50.0)])
    assert [u.text for u in t.units()][10:20] == ["na"] * R.REPEAT_MIN
    miss = next(e for e in t.log if e.get("repair") == "miss")
    assert miss["inserted"] == R.REPEAT_MIN and "looped" not in miss


def test_scribe_asks_its_misses_after_its_collapses(source, tmp_path):
    """Before its collapse is re-asked, the stretch a collapse moved its words out of looks like a miss."""
    t, asked = run_scribe(source, tmp_path, two_collapses(), [sw(25.0 + k, 25.6 + k, f"r{k}", "speaker_3")
                                                              for k in range(10)], total=120.0)
    assert asked[0] == (15.0, 85.0) and len(asked) > 1
    kinds = [e["repair"] for e in t.log if e.get("repair")]
    assert kinds[0] == "collapse" and set(kinds[1:]) == {"miss"}


def test_scribe_repair_off_keeps_a_collapse_and_logs_it(source, tmp_path):
    answer = {"words": [sw(25.0 + 2 * k, 25.0 + 2 * k, f"c{k}", "speaker_0") for k in range(20)]}
    t, asked = run_scribe(source, tmp_path, answer, [], total=120.0, repair="off")
    assert asked == [] and len(t.units()) == 20 and {"collapses": [[25.0, 63.0]]} in t.log


def test_live_session_closed_mid_answer_is_a_failure_not_an_answer(tmp_path):
    def connect(url, **_):
        return FakeSocket(['{"setupComplete": {}}', transcription("半"), ""])  # "" is websocket-client's close

    client = live.Live(entries=[ApiKeyEntry(name="a", key="K")], connect=connect, sleep=lambda _: None)
    with pytest.raises(live.LiveError):
        client(b"", language="zh")
    cache = CallCache(tmp_path, gemini_transcribe.LIVE_CACHE, identity={})
    with pytest.raises(live.LiveError):
        cache.fetch("gap-1.0-4.0", lambda: {"text": client(b"", language="zh")}, seconds=1.0)
    assert not cache.path("gap-1.0-4.0").exists()


def test_live_text_without_generation_complete_is_a_failure_and_silence_is_an_empty_answer(tmp_path):
    replies = {"text": ['{"setupComplete": {}}', transcription("半句")], "silence": ['{"setupComplete": {}}']}

    def client(kind):
        return live.Live(entries=[ApiKeyEntry(name="a", key="K")], connect=lambda url, **_: FakeSocket(replies[kind]),
                         sleep=lambda _: None)

    cache = CallCache(tmp_path, gemini_transcribe.LIVE_CACHE, identity={})
    with pytest.raises(live.LiveError, match="generationComplete"):
        cache.fetch("gap-1.0-4.0", lambda: {"text": client("text")(b"", language="zh")}, seconds=1.0)
    assert not cache.path("gap-1.0-4.0").exists()
    assert client("silence")(b"", language="zh") == ""


def test_live_holds_at_most_its_sessions_across_threads():
    import threading
    import time
    from concurrent.futures import ThreadPoolExecutor

    lock, open_now, most, full = threading.Lock(), [0], [0], threading.Event()

    class Slow(FakeSocket):
        def close(self):
            with lock:
                open_now[0] -= 1

    def connect(url, **_):
        with lock:
            open_now[0] += 1
            most[0] = max(most[0], open_now[0])
            if open_now[0] >= live.SESSIONS:
                full.set()
        full.wait(5.0)  # the first sessions stay open until the cap is reached
        time.sleep(0.02)  # and a moment longer: a sixth would get in now if the cap leaked
        return Slow(['{"setupComplete": {}}', transcription("字"), DONE])

    client = live.Live(entries=[ApiKeyEntry(name="a", key="K")], connect=connect, sleep=lambda _: None)
    with ThreadPoolExecutor(live.SESSIONS + 3) as pool:
        assert list(pool.map(lambda _: client(b"", language="zh"), range(live.SESSIONS + 3))) == ["字"] * (live.SESSIONS + 3)
    assert most[0] == live.SESSIONS


def test_one_name_asked_from_two_threads_is_called_once(tmp_path):
    import threading
    from concurrent.futures import ThreadPoolExecutor

    calls, gate = [], threading.Event()

    def call():
        calls.append(1)
        gate.wait(1.0)
        return {"text": f"第{len(calls)}次"}

    cache = CallCache(tmp_path, gemini_transcribe.LIVE_WIDE_CACHE, identity={})
    with ThreadPoolExecutor(2) as pool:
        answers = [pool.submit(cache.fetch, "ctx-0.0-9.0", call, seconds=9.0) for _ in range(2)]
        gate.set()
        assert [a.result() for a in answers] == [{"text": "第1次"}] * 2
    assert len(calls) == 1


def test_live_error_message_ends_the_attempt():
    def connect(url, **_):
        return FakeSocket(['{"setupComplete": {}}', '{"goAway": {"timeLeft": "0s"}}'])

    client = live.Live(entries=[ApiKeyEntry(name="a", key="K")], connect=connect, sleep=lambda _: None)
    with pytest.raises(live.LiveError, match="goAway"):
        client(b"", language="zh")


def test_a_run_replaced_between_two_gaps_keeps_the_order_and_each_insertion_point(source, tmp_path):
    run = [(16.0 + 0.3 * k, 16.2 + 0.3 * k, "走", "spk:0") for k in range(14)]
    words = talk(0, 10) + talk(12.6, 15.6) + run + talk(20.5, 28) + talk(34, 44)
    texts = {"ctx-4.7-17.7": f"{said(words, 5, 10)} 第一句话 {said(words, 12.6, 17.3)}",
             "ctx-12.3-25.7": f"{said(words, 12.6, 15.6)} 走走走走 {said(words, 20.5, 25.1)}",
             "ctx-22.7-39.2": f"{said(words, 23, 28)} 第二句话 {said(words, 34, 38.7)}"}
    t, _, _ = run_gemini(source, tmp_path, words, texts=texts, voiced=[(10.2, 12.3), (16, 20.2), (28.2, 33.7)])
    got = [x.text for x in t.units()]
    assert got.index("第") == got.index("w9.5") + 1
    assert got[got.index("w15.1") + 1:got.index("w15.1") + 6] == ["走", "走", "走", "走", "w20.5"]
    second = got.index("二")
    assert got[second - 1] == "第" and got[second - 2] == "w27.5" and got[second + 3] == "w34.0"


def test_a_transport_failure_in_a_re_ask_gives_up_the_spot_with_a_warning(source, tmp_path, monkeypatch):
    import httpx

    from finesub.speech.joint import mai2

    words = eng(0, 10, 0) + eng(20, 30, 1)

    def reask(lo, hi):
        raise httpx.ConnectError("connection refused")

    warned = []
    reporter = type("R", (), {"warning": lambda self, *a, **k: warned.append(a), "debug": lambda self, *a, **k: None})()
    monkeypatch.setattr(mai2, "current_reporter", lambda: reporter)
    monkeypatch.setattr(R, "current_reporter", lambda: reporter)  # the shared re-ask warns
    t, _ = run_mai2(source, tmp_path, words, reask, voiced=[(12, 18)], pcm=np.zeros(31 * 16000, np.int16), total=31.0)
    assert len(t.units()) == len(words) and "ConnectError" in next(e for e in t.log if e.get("repair"))["failed"]
    assert len(warned) == 1


# --- the caches -----------------------------------------------------------------------------------------------


def files(root):
    return {str(p.relative_to(root)): p.read_bytes() for p in sorted(root.rglob("*")) if p.is_file()}


def quiet():
    return type("R", (), {"warning": lambda self, *a, **k: None, "debug": lambda self, *a, **k: None})()


def asked_nothing(name):
    def call(*_, **__):
        pytest.fail(f"{name} called during an offline replay")
    return call


def repair_then_replay(run, provider, windows, tmp_path):
    """`run(root, offline=...)` three times over a real cache, `windows` being the first pass's answers by name:
    answering every call (fakes), offline from what that stored, and offline from the windows alone. The repairs
    keep out of the provider's own directory; a replay sends nothing and stores nothing."""
    root = tmp_path / "cloud"
    real = CallCache.fetch

    def answered(self, name, call, *, seconds):  # the first pass's windows: the fake's answer, stored for real
        return real(self, name, (lambda: windows[name]) if name.startswith("w-") else call, seconds=seconds)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(CallCache, "fetch", answered)
        first = run(root, offline=False)
    own = root / provider
    assert sorted(p.name for p in own.iterdir()) == ["identity.json", *sorted(f"{n}.raw.json" for n in windows)]
    assert len(list(root.iterdir())) > 1  # the repairs stored somewhere else
    before = files(root)
    assert run(root, offline=True).units() == first.units() and files(root) == before

    windows_only = tmp_path / "windows-only"
    (windows_only / provider).mkdir(parents=True)
    for p in own.iterdir():
        (windows_only / provider / p.name).write_bytes(p.read_bytes())
    before = files(windows_only)
    replay = run(windows_only, offline=True)
    assert files(windows_only) == before
    return replay


@pytest.mark.parametrize("mode", ["on", "quota"])
def test_gemini_repairs_keep_out_of_its_cache_and_an_offline_replay_sends_nothing(source, tmp_path, monkeypatch, mode):
    words = talk(0, 10) + talk(20, 30)
    monkeypatch.setattr(gemini_transcribe, "current_reporter", quiet)

    def run(root, *, offline):
        reask = asked_nothing("gemini") if offline else (lambda clip, language, seconds: answer([]))
        hear = asked_nothing("Live") if offline else (lambda pcm, language: "补上的话")
        return gemini_transcribe.transcribe(source, cache_root=root, language="zh", caller=reask, duration=31.0, repair=mode,
                                    offline=offline, live=hear,
                                    speech=mosspro.SpeechSpans(source, [(12, 18)], np.zeros(31 * 16000, np.int16)),
                                    voiceprints=FakeVoiceprints())

    replay = repair_then_replay(run, gemini_transcribe.GEMINI_TRANSCRIBE, {"w-0.0-31.0": window_answer(words, "w-0.0-31.0")}, tmp_path)
    assert next(e for e in replay.log if e.get("repair") == "miss")["failed"].startswith("not cached")


def test_mai2_repairs_keep_out_of_its_cache_and_an_offline_replay_sends_nothing(source, tmp_path, monkeypatch):
    from finesub.speech.joint import mai2

    words = eng(0, 10, 0) + eng(20, 30, 1)
    monkeypatch.setattr(mai2, "current_reporter", quiet)
    monkeypatch.setattr(R, "current_reporter", quiet)
    monkeypatch.setattr(mai2, "extract_upload_mp3", lambda src, a, b, out, **_: Path(out))

    def run(root, *, offline):
        reask = asked_nothing("MAI2") if offline else (lambda *a, **k: {"words": [
            {"start": 3.5, "end": 3.9, "word": "hello", "speaker": 0}]})
        return mai2.transcribe(source, cache_root=root, language="en", via="openrouter", repair="on", offline=offline,
                               caller=reask, duration=31.0,
                               speech=mosspro.SpeechSpans(source, [(12, 18)], np.zeros(31 * 16000, np.int16)),
                               voiceprints=FakeVoiceprints())

    windows = {"w-0.0-31.0": {"words": [{"start": a, "end": b, "word": t, "speaker": s} for a, b, t, s in words]}}
    replay = repair_then_replay(run, mai2.MAI2, windows, tmp_path)
    assert "failed" in next(e for e in replay.log if e.get("repair") == "miss")
