"""Words a service masked with stars, filled from another's transcript: what is taken, what is refused, and how the
requests go out."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from finesub.speech.joint import fish, mai2, mask_fill, mosspro
from finesub.speech.joint import stage as joint_stage
from finesub.speech.joint.cache import CacheMiss


def spelled(text, start=0.0, step=0.1, speaker="A"):
    """One unit a character, `|` a second's pause; a mark takes no time."""
    out, t = [], start
    for ch in text:
        if ch == "|":
            t += 1.0
            continue
        long = 0.0 if ch in "。、" else step
        out.append({"text": ch, "start": t, "end": t + long, "speaker": speaker})
        t += long
    return out


def words(*said):
    return [{"text": t, "start": a, "end": b, "speaker": "A"} for t, a, b in said]


def fill_one(units, heard):
    (slot,) = mask_fill.slots(units)
    got = mask_fill.found(units, slot, heard)
    return None if got is None else "".join(got)


@pytest.mark.parametrize("masked, heard, got", [
    ("道化ピ**についてお話", "道化ピエロについてお話", "エロ"),
    ("道化ピ**についてお話", "道化ぴえろについてお話", "えろ"),  # kana folded, the other service's spelling written
    ("道化ピ**についてお話", "道化ピエについてお話", None),  # another length
    ("道化ピ**はい。についてお話", "道化ピエロについてお話", None),  # the letter touching the stars differs
])
def test_a_slot_takes_the_text_both_sides_of_which_match(masked, heard, got):
    assert fill_one(spelled(masked), spelled(heard)) == got


def test_a_whole_masked_utterance_takes_a_whole_word_standing_there():
    units = spelled("まずいですわ。|**。|ここから")
    assert fill_one(units, spelled("まずいですわ。|くそ。|ここから")) == "くそ"
    joined = words(("まずいですわ", 0.0, 0.6), ("くそう", 1.6, 1.9), ("ここから", 2.8, 3.2))  # no word ends after くそ
    assert fill_one(units, joined) is None


@pytest.mark.parametrize("word", ["セックス", "ファック", "ビッチ", "クソー", "くそっ", "くそったれ"])
@pytest.mark.parametrize("after", ["だと思うけど", "。|次の話をします", "|次の話をします"])
def test_the_long_and_small_kana_of_a_word_count_against_its_stars(word, after):
    units = spelled(f"それでは{'*' * len(word)}{after}")
    assert fill_one(units, spelled(f"それでは{word}{after}")) == word
    (slot,) = mask_fill.slots(units)
    said = words(("それでは", 0.0, 0.4), (word, slot.start, slot.end), (after.strip("。|"), slot.end + 0.02, slot.end + 0.8))
    assert fill_one(units, said) == word


@pytest.mark.parametrize("heard", ["くそー", "くそっ", "くそ"])
def test_a_shout_s_tail_the_service_left_unmasked_is_not_taken(heard):
    units = spelled("まずいですわ。|**ー。|ここから")
    assert fill_one(units, spelled(f"まずいですわ。|{heard}。|ここから")) == "くそ"
    assert fill_one(units, words(("まずいですわ", 0.0, 0.6), (heard, 1.6, 1.9), ("ここから", 2.9, 3.3))) == "くそ"


@pytest.mark.parametrize("before, after", [("まずいですわ。|", "。|ここから次へ"), ("それでは", "。次の話をします")])
def test_a_word_heard_shorter_than_its_stars_takes_nothing_from_its_neighbours(before, after):
    units = spelled(f"{before}***{after}")
    (slot,) = mask_fill.slots(units)
    lead, tail = before.strip("。|"), after.strip("。|")
    by_word = words((lead, 0.0, 0.1 * len(lead)), ("くそ", slot.start, slot.end),
                    (tail, slot.end + after.count("|"), slot.end + after.count("|") + 0.1 * len(tail)))
    assert fill_one(units, spelled(f"{before}くそ{after}")) is None and fill_one(units, by_word) is None
    assert fill_one(units, spelled(f"{before}くそー{after}")) == "くそー"


def test_a_word_the_other_service_left_out_is_not_replaced_by_its_neighbour():
    units = spelled("らした元凶である。**。そうですという")
    assert fill_one(units, spelled("らした元凶であるそうですという")) is None
    assert fill_one(units, spelled("らした元凶であるはいそうですという")) == "はい"
    late = spelled("上来就没问题了") + spelled("哇", 2.0) + spelled("靠呵呵好的欸真的", 4.7)  # 哇靠, its 靠 written 2.4 s late
    assert fill_one(spelled("上来就没问题了。") + spelled("**。", 1.9) + spelled("好了。欸，真的", 4.4), late) is None
    ending = spelled("らした元凶である。**。")  # nothing after it in either
    assert fill_one(ending, spelled("らした元凶である")) is None


def test_latin_words_keep_their_marks_and_the_space_inside_a_slot():
    units = words(("the", 0.0, 0.2), ("****", 0.2, 0.5), ("****.", 0.5, 0.8), ("Right", 1.5, 1.8), ("now", 1.8, 2.0))
    heard = words(("the", 0.0, 0.2), ("Fuck", 0.2, 0.5), ("shit", 0.5, 0.8), ("Right", 1.5, 1.8), ("now", 1.8, 2.0))
    out, log = run(units, lambda lo, hi: heard)
    assert [u["text"] for u in out] == ["the", "Fuck", "shit.", "Right", "now"]
    assert [(u["start"], u["end"], u["speaker"]) for u in out] == [(u["start"], u["end"], u["speaker"]) for u in units]
    assert units[1]["text"] == "****"  # the caller's units are not touched
    assert (log[0]["slots"], log[0]["filled"]) == (1, 1)
    whole = words(("the", 0.0, 0.2), ("********", 0.2, 0.8), ("Right", 1.5, 1.8), ("now", 1.8, 2.0))
    assert run(whole, lambda lo, hi: heard)[0][1]["text"] == "Fuck shit"


def run(units, ask, **kwargs):
    return mask_fill.filled(units, **{"via": "x", "name": "X", "total": 4000.0, "ask": ask, "pauses": lambda: [], **kwargs})


class Recorder:
    def __init__(self):
        self.warnings = []

    def warning(self, code, message, **_):
        self.warnings.append((code, message))

    def debug(self, *_):
        pass


@pytest.fixture
def reporter(monkeypatch):
    got = Recorder()
    for module in (mask_fill, joint_stage):
        monkeypatch.setattr(module, "current_reporter", lambda: got)
    return got


def at(*starts):
    return [u for t in starts for u in spelled("道化ピ**について", start=t)]


def test_stars_near_each_other_share_a_request_no_longer_than_the_longest():
    asked = []
    run(at(100, 140, 230, 280, 330, 380), lambda lo, hi: asked.append((lo, hi)) or [])
    assert [(round(lo), round(hi)) for lo, hi in asked] == [(92, 148), (222, 389)]
    asked.clear()
    run(at(*range(0, 600, 50)), lambda lo, hi: asked.append((lo, hi)) or [])
    assert len(asked) == 3 and all(hi - lo <= mask_fill.LONGEST for lo, hi in asked)


def test_the_first_failed_request_is_the_last_and_one_warning_says_what_stays(reporter):
    asked = []

    def ask(lo, hi):
        asked.append(lo)
        if len(asked) == 2:
            raise RuntimeError("HTTP 402")
        return spelled("道化ピエロについて", start=lo + 8.0)

    out, log = run(at(100, 300, 500, 700), ask, known=[(692.0, 709.0)])  # the last one is cached
    masked, whole = "道化ピ**について", "道化ピエロについて"
    assert "".join(u["text"] for u in out) == whole + masked + masked + whole and len(asked) == 3
    assert log[1]["failed"] == "RuntimeError: HTTP 402" and log[2]["skipped"]
    ((code, message),) = reporter.warnings
    assert code == "masked-words" and "4 处" in message and "补回 2 处" in message and "HTTP 402" in message


def test_nothing_is_read_or_said_without_stars_and_nothing_is_said_when_all_are_filled(reporter):
    plain = spelled("道化ピエロについて")
    assert run(plain, pytest.fail, pauses=lambda: pytest.fail("Silero ran")) == (plain, [])
    run(at(0.0), lambda lo, hi: spelled("道化ピエロについて"))
    assert reporter.warnings == []


# --- Fish, and MAI2 around it -----------------------------------------------------------------------------------


class Response:
    def __init__(self, status, body=None, headers=None):
        self.status_code, self.body, self.headers, self.text = status, body, headers or {}, json.dumps(body)

    def json(self):
        return self.body


def fish_answer(units, lo=0.0):
    return {"text": "".join(u["text"] for u in units),
            "segments": [{"text": u["text"], "startSecond": u["start"] - lo, "endSecond": u["end"] - lo} for u in units]}


def fish_caller(monkeypatch, answers, waits=None, told=None):
    posts = []

    class Client:
        def __enter__(self):
            return self

        def __exit__(self, *_):
            return False

        def post(self, url, headers, json):
            posts.append((url, headers, json))
            return answers.pop(0)

    monkeypatch.setattr(fish, "_client", Client)
    return posts, fish.Caller("vck", sleep=(waits if waits is not None else []).append,
                              announce=lambda: None if told is None else told.append(1))


def test_the_fish_request_waits_out_the_minute_s_limit(tmp_path, monkeypatch):
    clip = tmp_path / "c.mp3"
    clip.write_bytes(b"mp3")
    waits: list = []
    good = fish_answer(spelled("あ"))
    posts, caller = fish_caller(monkeypatch, [Response(429, {}, {"Retry-After": "7"}), Response(200, good)], waits)
    assert caller(clip) == good and waits == [7.0]
    url, headers, body = posts[0]
    assert url == mai2.VERCEL_API and headers["ai-model-id"] == "fish-audio/transcribe-2-pro"
    assert headers["Authorization"] == "Bearer vck" and body["mediaType"] == "audio/mpeg"
    assert mai2.VERCEL_HEADERS["ai-model-id"] == mai2.GATEWAY_MODEL  # MAI2's own is untouched
    _, caller = fish_caller(monkeypatch, [Response(200, {"text": "あ", "segments": []})])
    with pytest.raises(mai2.Mai2Error, match="without word times"):
        caller(clip)
    _, caller = fish_caller(monkeypatch, [Response(200, {"text": "あ", "segments": [{"text": "あ"}]})])
    with pytest.raises(KeyError):  # raised in the call, so it is not cached
        caller(clip)
    _, caller = fish_caller(monkeypatch, [Response(429, {}, {"Retry-After": "90"})], waits)
    with pytest.raises(mai2.Mai2Error, match="wait 90 s"):  # not waited for: the stars stay
        caller(clip)
    assert waits == [7.0]


@pytest.fixture
def source(tmp_path):
    path = tmp_path / "talk.wav"
    path.write_bytes(b"x" * 100)
    return path


def transcribed(source, monkeypatch, *, caller, repair="on", offline=False, answer=None):
    import functools

    masked = {"words": [{"word": u["text"], "start": u["start"], "end": u["end"], "speaker": 0}
                        for u in spelled("道化ピ**についてお話")]}
    monkeypatch.setattr(mai2, "extract_upload_mp3", lambda src, a, b, out, **_: Path(out))

    def cut(src, a, b, out, **_):
        Path(out).write_bytes(b"mp3")
        return Path(out)

    monkeypatch.setattr(fish, "extract_upload_mp3", cut)
    t = mai2.transcribe(source, cache_root=source.parent / "cloud", language="ja", via="vercel", repair=repair,
                        caller=lambda clip, locale: masked, duration=2.0, offline=offline, answer=answer and masked,
                        speech=mosspro.SpeechSpans(source, [], None), unmask=functools.partial(fish.unmasked, caller=caller))
    return "".join(u.text for u in t.units()), t.log


def test_mai2_s_masked_words_are_filled_once_and_replayed_from_the_cache(source, monkeypatch, reporter):
    posts, caller = fish_caller(monkeypatch, [Response(200, fish_answer(spelled("道化ピエロについてお話")))])
    text, log = transcribed(source, monkeypatch, caller=caller)
    assert text == "道化ピエロについてお話" and len(posts) == 1
    assert log == [{"repair": "mask", "via": "fish", "span": [0.0, 2.0], "slots": 1, "filled": 1}]
    for again in ({"caller": caller}, {"caller": None}, {"caller": None, "offline": True}):
        assert transcribed(source, monkeypatch, **again)[0] == text
    assert len(posts) == 1 and reporter.warnings == []


def test_no_request_without_the_repair_a_key_or_the_cache(source, monkeypatch, reporter):
    posts, caller = fish_caller(monkeypatch, [])
    masked = "道化ピ**についてお話"
    assert transcribed(source, monkeypatch, caller=caller, repair="off") == (masked, [])
    assert transcribed(source, monkeypatch, caller=caller, answer=True) == (masked, [])
    assert reporter.warnings == []
    text, log = transcribed(source, monkeypatch, caller=None)
    assert text == masked and log[0]["failed"].startswith("not cached")
    assert posts == [] and [code for code, _ in reporter.warnings] == ["masked-words"]


@pytest.mark.parametrize("keys, asks", [({"FINESUB_KEY_VERCEL_STT": "sp:vck"}, True),
                                        ({"FINESUB_KEY_OPENROUTER_STT": "sp:or"}, False), ({}, False)])
def test_fish_is_asked_through_the_vercel_key_and_the_first_request_is_announced(source, monkeypatch, reporter, keys, asks):
    from finesub import api_keys

    seen = []
    monkeypatch.setattr(api_keys, "read_dotenv", lambda *a, **k: keys)
    monkeypatch.delenv(joint_stage.AZURE_ENDPOINT_ENV, raising=False)
    monkeypatch.setattr(mai2, "transcribe", lambda src, *, unmask, **_: seen.append(unmask.keywords["caller"]) or "t")
    uploads = joint_stage._Uploads("mai2")
    joint_stage.transcribe("mai2", source, cache_root=source.parent / "c", language="ja", duration=8.0, repair="on",
                           aligner=None, song=True, uploads=uploads)
    (caller,) = seen
    assert (caller is not None) == asks
    if asks:
        assert caller.key == "vck" and not uploads.sent
        caller.announce()
        caller.announce()
        assert uploads.sent and [code for code, _ in reporter.warnings] == ["cloud-asr-upload"]
        assert "Fish" in reporter.warnings[0][1]


def test_a_missing_answer_is_a_cache_miss_not_a_failure(reporter):
    def ask(lo, hi):
        raise CacheMiss("m")

    out, log = run(at(100, 300), ask)
    assert [e["failed"] for e in log] == ["not cached (calls off)"] * 2 and "请求失败" not in reporter.warnings[0][1]
    assert "没有发补字的请求" in reporter.warnings[0][1]
