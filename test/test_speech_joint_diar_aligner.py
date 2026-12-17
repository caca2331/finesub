"""`--asr moss-diarization-aligner`: a word backend's lines, each line's speaker chosen by local MOSS's forced decode.
Light: the decode is faked (`moss_local.label_rows`), and the word backend's transcript too."""

from __future__ import annotations

import json
from dataclasses import replace

import pytest

from finesub import settings
from finesub.speech.joint import lines as L
from finesub.speech.joint import moss_local
from finesub.speech.joint import stage as joint_stage
from finesub.speech.joint.model import UNKNOWN_SPEAKER
from finesub.speech.postprocessing import segmentation as seg
from finesub.text import words_to_text

from .test_speech_joint_stage import cloud_source  # noqa: F401 -- the fixture

ALIGNER = "moss-diarization-aligner"


def _fake_labels(monkeypatch, speakers=None, margins=None, splits=None, voice=None):
    seen = []

    def label_rows(source, lines, *, language, gpu_tier, device, speech):
        seen.append(len(lines))
        n = len(lines)
        who = speakers or [f"S{1 + (i % 2):02d}" for i in range(n)]
        sure = margins or [None] + [1.5] * (n - 1)
        return moss_local.Labels(list(who[:n]), list(sure[:n]),
                                 [{"lo": 0.0, "hi": 8.0, "kv": "bf16", "rows": []}], [], 0, "rev1",
                                 [None] * n, {}, frozenset(), dict(splits or {}), dict(voice or {}))

    monkeypatch.setattr(moss_local, "label_rows", label_rows)
    monkeypatch.setattr(moss_local, "unusable_reason", lambda backend, tier, dev: None)
    return seen


def test_the_lines_keep_their_text_and_take_moss_speakers(cloud_source, tmp_path, monkeypatch, capsys):  # noqa: F811
    from finesub.stages import run_pipeline

    source, calls = cloud_source
    # row 0 is split and marked, row 1 only marked
    seen = _fake_labels(monkeypatch, splits={0: (1, "S03")}, voice={0: "S02", 1: "S01"})
    paths = run_pipeline(source, output_path=tmp_path / "talk.srt", stage="raw-srt", asr=ALIGNER, asr_rows="mai2",
                         language="en", diarize="off")
    assert calls == ["mai2"] and seen
    aligned = json.loads(paths.aligned_json.read_text(encoding="utf-8"))
    record = aligned["metadata"]["joint_asr"]
    assert (record["backend"], record["rows"], record["rows_model"], record["rows_source"]) == \
        (ALIGNER, "mai2", "fake-model", "cache")
    assert record["model"] == moss_local.MODEL_NAME and record["revision"] == "rev1"
    assert record["parts"] == [[0.0, 8.0, "bf16"]] and record["unlabelled"] == 0 and "overlap_cues" in record
    stable = json.loads(paths.stable_json.read_text(encoding="utf-8"))["segments"]
    assert {line["asr_speaker"] for line in stable} <= {"A", "B"}
    assert {line["line_speaker"] for line in stable} <= {"S01", "S02", "S03"}
    assert any(L.SPEAKER_MARGIN in line for line in stable)
    rows = json.loads(paths.diar_rows_json.read_text(encoding="utf-8"))
    assert any(L.SPEAKER_MARGIN in json.dumps(r) for r in rows["rows"])
    kept = json.loads(paths.moss_diar_json.read_text(encoding="utf-8"))
    assert set(kept) == {"rows", "parts", "voice_merges", "labels", "row_splits", "root_relabels", "aab_relabels",
                         "overlap_cues"}
    assert record["root_relabels"] == len(kept["root_relabels"]) and record["aab_relabels"] == len(kept["aab_relabels"])
    # S'+ split the first row after its first word: its back half is S03's
    first = kept["rows"][0]
    assert kept["row_splits"] == [[0, 1, "S01", "S03"]] and record["row_splits"] == 1
    back = next(line for line in stable if line["line_speaker"] == "S03")
    assert back["text"] == words_to_text(first["words"][1:])
    assert back["start"] == first["words"][1]["start"] and back["end"] == first["words"][-1]["end"]
    assert len(kept["labels"]) == len(kept["rows"]) and all("words" in r for r in kept["rows"])
    assert [label.get("voice") for label in kept["labels"]] == ["S02", "S01"]
    # the voice mark rides on its line to the speaker judge's rows, the alternative as its track; a split line has
    # none (its whole was scored)
    marked = [k for k, line in enumerate(stable) if L.SPEAKER_VOICE in line]
    assert [stable[k][L.SPEAKER_VOICE] for k in marked] == [{"tier": "low", "alternative": "S01"}]
    track = {r["speaker"]["joint_speaker"]: r["speaker"]["track"] for r in rows["rows"] if r.get("speaker")}
    assert rows["rows"][marked[0]]["speaker"]["voice"] == {"tier": "low", "alternative": track["S01"]}
    err = capsys.readouterr().err
    assert err.count("--diarize off does not apply") == 1
    # resumed: the aligned is reused, nothing decodes, no second warning
    run_pipeline(source, output_path=tmp_path / "talk.srt", stage="raw-srt", diarize="off")
    assert len(seen) == 1 and "--diarize off does not apply" not in capsys.readouterr().err


def test_no_rows_backend_is_an_error_when_the_aligned_is_made(cloud_source, tmp_path, monkeypatch):  # noqa: F811
    from finesub.stages import run_pipeline

    _fake_labels(monkeypatch)
    with pytest.raises(joint_stage.JointAsrError, match="needs --asr-rows"):
        run_pipeline(cloud_source[0], output_path=tmp_path / "talk.srt", stage="raw-srt", asr=ALIGNER)
    with pytest.raises(joint_stage.JointAsrError, match="--asr-rows must be one of"):
        joint_stage.rows_backend("moss-pro")
    assert joint_stage.rows_backend("gemini") == "gemini-transcribe"


def test_rows_options_given_to_another_backend_are_refused_but_the_config_key_is_not(cloud_source, tmp_path,  # noqa: F811
                                                                                     monkeypatch):
    from finesub.stages import run_pipeline

    for given in ({"asr_rows": "mai2"}, {"asr_transcript": str(tmp_path / "x.json")}):
        with pytest.raises(ValueError, match="only applies to --asr moss-diarization-aligner") as refused:
            run_pipeline(cloud_source[0], output_path=tmp_path / "a" / "talk.srt", stage="raw-srt", asr="mai2",
                         **given)
        assert "products" not in str(refused.value)  # a new task has none
    monkeypatch.setattr(settings, "ASR_ROWS", replace(settings.ASR_ROWS, default="scribe"))  # as `[asr] rows`
    run_pipeline(cloud_source[0], output_path=tmp_path / "b" / "talk.srt", stage="raw-srt", asr="mai2")


def test_a_transcript_directory_of_another_recording_or_backend_is_refused(tmp_path):
    source = tmp_path / "talk.wav"
    source.write_bytes(b"x" * 100)
    cloud = tmp_path / "old-cloud"
    with pytest.raises(joint_stage.JointAsrError, match="does not exist"):
        joint_stage.rows_input(cloud, "mai2", source)
    cloud.mkdir()
    with pytest.raises(joint_stage.JointAsrError, match="holds no answers of mai2"):
        joint_stage.rows_input(cloud, "mai2", source)
    (cloud / "mai2").mkdir(parents=True)
    (cloud / "mai2" / "identity.json").write_text(json.dumps({"audio": "another"}), encoding="utf-8")
    with pytest.raises(joint_stage.JointAsrError, match="another recording"):
        joint_stage.rows_input(cloud, "mai2", source)
    from finesub.speech.joint.cache import audio_fingerprint

    (cloud / "mai2" / "identity.json").write_text(json.dumps({"audio": audio_fingerprint(source)}), encoding="utf-8")
    for given in (cloud, cloud / "mai2"):
        got = joint_stage.rows_input(given, "mai2", source)
        assert got.offline and got.cache_root == cloud and got.source == {"dir": str(given)}
    assert sorted(p.name for p in (cloud / "mai2").iterdir()) == ["identity.json"]  # read only


def test_a_transcript_file_is_one_answer_read_by_the_backend(tmp_path):
    source = tmp_path / "talk.wav"
    source.write_bytes(b"x" * 100)
    bad = tmp_path / "list.json"
    bad.write_text("[]", encoding="utf-8")
    with pytest.raises(joint_stage.JointAsrError, match="not a JSON object"):
        joint_stage.rows_input(bad, "scribe", source)
    good = tmp_path / "scribe.json"
    good.write_text(json.dumps({"words": [{"text": "hi", "start": 0.1, "end": 0.4}]}), encoding="utf-8")
    got = joint_stage.rows_input(good, "scribe", source)
    assert got.answer and not got.offline and got.source["file"] == str(good)
    from finesub.speech.joint import scribe

    assert scribe.answer_units(got.answer["words"])[0][0]["text"] == "hi"  # no `type`: a word


def test_a_transcript_file_with_no_words_stops(tmp_path, monkeypatch):
    from finesub.media import ffmpeg

    source = tmp_path / "talk.wav"
    source.write_bytes(b"x" * 100)
    empty = tmp_path / "mai2.json"
    empty.write_text(json.dumps({"words": []}), encoding="utf-8")
    monkeypatch.setattr(ffmpeg, "probe_media_duration", lambda src: 8.0)
    _fake_labels(monkeypatch)
    with pytest.raises(joint_stage.JointAsrError, match="holds no mai2 words"):
        joint_stage.run(source, backend=ALIGNER, output_path=tmp_path / "a.json", cache_root=tmp_path / "c",
                        language="en", rows="mai2", transcript=empty)
    # Scribe's shape given as MAI2's: MAI2 reads `word`, so every word has no text
    scribe_shaped = tmp_path / "scribe.json"
    scribe_shaped.write_text(json.dumps({"words": [{"text": "hi", "start": 0.1, "end": 0.4}]}), encoding="utf-8")
    with pytest.raises(joint_stage.JointAsrError, match="is --asr-rows the backend"):
        joint_stage.run(source, backend=ALIGNER, output_path=tmp_path / "a.json", cache_root=tmp_path / "c",
                        language="en", rows="mai2", transcript=scribe_shaped)


def test_a_mai2_transcript_file_leaves_the_tasks_cache_alone(tmp_path, monkeypatch):
    """The task's `<stem>-cloud/mai2/` holding another recording's answers is neither read, checked nor discarded
    when the rows come from a file."""
    from finesub.reporting import current_reporter
    from finesub.speech.joint import mai2

    source = tmp_path / "talk.wav"
    source.write_bytes(b"x" * 100)
    held = tmp_path / "c" / "mai2"
    held.mkdir(parents=True)
    (held / "identity.json").write_text(json.dumps({"audio": "another", "via": "azure"}), encoding="utf-8")
    (held / "w-0.0-8.0.raw.json").write_text("{}", encoding="utf-8")
    warned = []
    monkeypatch.setattr(current_reporter(), "warning", lambda *a, **k: warned.append(a))
    answer = {"words": [{"word": "hi", "start": 0.1, "end": 0.4, "speaker": 1}]}
    got = mai2.transcribe(source, cache_root=tmp_path / "c", language="en", via="", repair="off", duration=8.0,
                          answer=answer, speech=object())
    assert [u.text for u in got.units()] == ["hi"] and not warned
    assert sorted(p.name for p in held.iterdir()) == ["identity.json", "w-0.0-8.0.raw.json"]


def test_a_transcript_directory_missing_an_answer_stops_without_calling(tmp_path, monkeypatch):
    from finesub.media import ffmpeg
    from finesub.speech.joint.cache import audio_fingerprint

    source = tmp_path / "talk.wav"
    source.write_bytes(b"x" * 100)
    cloud = tmp_path / "old-cloud"
    (cloud / "scribe").mkdir(parents=True)
    (cloud / "scribe" / "identity.json").write_text(json.dumps({"audio": audio_fingerprint(source)}),
                                                    encoding="utf-8")
    monkeypatch.setattr(ffmpeg, "probe_media_duration", lambda src: 8.0)
    _fake_labels(monkeypatch)
    with pytest.raises(joint_stage.JointAsrError, match="lacks an answer this run needs"):
        joint_stage.run(source, backend=ALIGNER, output_path=tmp_path / "a.json", cache_root=tmp_path / "c",
                        language="en", rows="scribe", transcript=cloud)
    assert sorted(p.name for p in (cloud / "scribe").iterdir()) == ["identity.json"]  # nothing written there


def test_rows_fetched_through_the_api_are_recorded_as_such(cloud_source, tmp_path, monkeypatch):  # noqa: F811
    from finesub.stages import run_pipeline

    source, calls = cloud_source
    fake = joint_stage.transcribe

    def uploading(backend, src, *, uploads=None, **kwargs):
        uploads(lambda: None)()  # one request went out
        return fake(backend, src, **kwargs)

    monkeypatch.setattr(joint_stage, "transcribe", uploading)
    _fake_labels(monkeypatch)
    paths = run_pipeline(source, output_path=tmp_path / "talk.srt", stage="aligned", asr=ALIGNER, asr_rows="mai2",
                         language="en")
    record = json.loads(paths.aligned_json.read_text(encoding="utf-8"))["metadata"]["joint_asr"]
    assert record["rows_source"] == "api" and calls == ["mai2"]


def _line(start, end, text, who, margin=None, word=None):
    line = {"start": start, "end": end, "text": text, L.LINE_SPEAKER: who,
            "words": [{"start": start, "end": end, "word": word or text, "space_before": False}]}
    if margin is not None:
        line[L.SPEAKER_MARGIN] = margin
    return line


PARAMS = seg.DEFAULT_SPLIT_PARAMS


def test_an_overlap_cue_joins_one_person_around_an_interjection():
    lines = [_line(0.0, 2.0, "so I was", "S01", 2.0, "was"), _line(2.05, 2.4, "yeah", "S02"),
             _line(2.45, 4.0, "going home", "S01", 0.5, "going")]
    lines[0][L.SPEAKER_VOICE] = {"tier": "low", "alternative": "S02"}
    out, merges = L.overlap_cues(lines, params=PARAMS)
    assert merges == [[0, 2]]
    cue = next(x for x in out if x[L.LINE_SPEAKER] == "S01")
    assert (cue["start"], cue["end"], cue[L.SPEAKER_MARGIN]) == (0.0, 4.0, 0.5)
    assert L.SPEAKER_VOICE not in cue, "a piece's voice mark does not speak for the joined cue"
    assert cue["words"][1]["space_before"] and cue["text"] == "was going"  # English: a space at the seam
    assert any(x["text"] == "yeah" for x in out)  # the interjection stays, over the cue
    assert cue[L.CUE_PIECES] == [{"word": 0, "start": 0.0, "end": 2.0, "speaker": "S01"},
                                 {"word": 1, "start": 2.45, "end": 4.0, "speaker": "S01"}]
    assert all(L.CUE_PIECES not in x for x in out if x is not cue)  # only a joined line records its pieces


@pytest.mark.parametrize("ending, joined", [("。", False), ("?", False), (".", False), ("...", True), ("、", True)])
def test_a_cue_ending_a_sentence_takes_no_further_piece(ending, joined):
    lines = [_line(0.0, 2.0, "そう" + ending, "S01"), _line(2.05, 2.4, "うん", "S02"), _line(2.45, 4.0, "だね", "S01")]
    assert bool(L.overlap_cues(lines, params=PARAMS)[1]) == joined


def test_unknown_lines_join_nothing_and_the_limits_scale_with_the_length():
    lines = [_line(0.0, 2.0, "aa", UNKNOWN_SPEAKER), _line(2.05, 2.4, "b", "S02"), _line(2.45, 4.0, "cc", UNKNOWN_SPEAKER)]
    assert L.overlap_cues(lines, params=PARAMS)[1] == []
    long = [_line(0.0, 5.0, "aa", "S01"), _line(5.05, 5.4, "b", "S02"), _line(5.45, 9.0, "cc", "S01")]
    assert L.overlap_cues(long, params=PARAMS)[1] == []  # 9 s > dur_ok_hi
    assert L.overlap_cues(long, params=seg.split_params_for_length_scale(1.25))[1] == [[0, 2]]


def test_a_joined_cue_holds_cue_chars_scaled_with_the_length():
    def pieces(n):
        return [_line(0.0, 2.0, "あ" * n, "S01"), _line(2.05, 2.4, "うん", "S02"), _line(2.45, 4.0, "い" * 14, "S01")]

    assert L.overlap_cues(pieces(14), params=PARAMS)[1] == [[0, 2]]  # 28 weighted characters
    assert L.overlap_cues(pieces(15), params=PARAMS)[1] == []  # 29: within the split's 36, past CUE_CHARS
    assert L.overlap_cues(pieces(15), params=seg.split_params_for_length_scale(1.25))[1] == [[0, 2]]  # 35 at 1.25


def _asr(line, asr):
    return {**line, L.ASR_SPEAKER: asr}


def test_p_root_gives_an_interjection_moss_s_next_choice():
    x, m, y = _line(0.0, 2.0, "それで", "S01"), _line(2.05, 2.4, "うん", "S01"), _line(2.45, 4.0, "行った", "S01")
    lines = [_asr(x, "A"), _asr(m, "B"), _asr(y, "A")]
    alts = {1: ["S01", "S03", "S02"]}  # S01 is M's own label: skipped
    out, root, aab = L.root_relabels(lines, lambda k: alts.get(k, []), duration=10.0)
    assert root == {1: "S03"} and aab == {}
    assert [o[L.LINE_SPEAKER] for o in out] == ["S01", "S03", "S01"]
    # the shape's every condition: X closing a sentence, a gap past CUE_GAP, M too long, the ASR's A A A, no alternative
    for broken in ([_asr(_line(0.0, 2.0, "それで。", "S01"), "A"), lines[1], lines[2]],
                   [lines[0], _asr(_line(2.2, 2.5, "うん", "S01"), "B"), lines[2]],
                   [lines[0], _asr(_line(2.05, 2.7, "うんうん", "S01"), "B"), _asr(_line(2.75, 4.0, "行った", "S01"), "A")],
                   [lines[0], _asr(m, "A"), lines[2]]):
        assert L.root_relabels(broken, lambda k: alts.get(k, []), duration=10.0)[1] == {}
    assert L.root_relabels(lines, lambda k: ["S01"], duration=10.0)[1] == {}


def test_a_a_b_gives_the_middle_line_back_to_x():
    lines = [_asr(_line(0.0, 2.0, "それで", "S01"), "A"), _asr(_line(2.3, 3.5, "そうなの", "S02"), "A"),
             _asr(_line(3.9, 6.0, "ほんとに", "S02"), "B")]
    out, root, aab = L.root_relabels(lines, lambda k: ["S03"], duration=10.0)
    assert (root, aab) == ({}, {1: "S01"}) and [o[L.LINE_SPEAKER] for o in out] == ["S01", "S01", "S02"]
    far = [lines[0], lines[1], _asr(_line(4.1, 6.0, "ほんとに", "S02"), "B")]  # a gap of 0.6 s
    assert L.root_relabels(far, lambda k: [], duration=10.0)[2] == {}


def test_p_root_and_a_a_b_never_take_one_line_and_p_root_comes_first():
    # A A B wants M's ASR speaker like X's, P-root unlike: one list with both shapes, each on its own middle line
    lines = [_asr(_line(0.0, 2.0, "それで", "S01"), "A"), _asr(_line(2.05, 2.4, "うん", "S01"), "B"),
             _asr(_line(2.45, 4.0, "行って", "S01"), "A"), _asr(_line(4.3, 5.0, "そうか", "S02"), "A"),
             _asr(_line(5.2, 7.0, "なるほど", "S02"), "B")]
    _, root, aab = L.root_relabels(lines, lambda k: ["S03"], duration=10.0)
    assert root == {1: "S03"} and aab == {3: "S01"} and not set(root) & set(aab)


def test_a_relabelled_line_loses_its_voice_mark():
    lines = [_asr(_line(0.0, 2.0, "それで", "S01"), "A"), _asr(_line(2.05, 2.4, "うん", "S01"), "B"),
             _asr(_line(2.45, 4.0, "行って", "S01"), "A"), _asr(_line(4.3, 5.0, "そうか", "S02"), "A"),
             _asr(_line(5.2, 7.0, "なるほど", "S02"), "B")]
    # scored against the label each had: neither speaks for the new one, whether it names it (3) or not (1)
    lines[1][L.SPEAKER_VOICE] = {"tier": "low", "alternative": "S02"}
    lines[3][L.SPEAKER_VOICE] = {"tier": "low", "alternative": "S01"}
    lines[4][L.SPEAKER_VOICE] = {"tier": "low", "alternative": "S01"}  # not relabelled: kept
    out, root, aab = L.root_relabels(lines, lambda k: ["S03"], duration=10.0)
    assert (root, aab) == ({1: "S03"}, {3: "S01"})
    assert [o.get(L.SPEAKER_VOICE, {}).get("alternative") for o in out] == [None, None, None, None, "S01"]


def test_a_relabelled_line_redoes_the_timeline_of_its_new_speaker():
    lines = [_asr(_line(0.0, 2.0, "それで", "S01"), "A"), _asr(_line(1.8, 3.0, "そうなの", "S02"), "A"),
             _asr(_line(3.2, 6.0, "ほんとに", "S02"), "B")]  # X and M overlap: once M is S01's, pulled apart
    out, _, aab = L.root_relabels(lines, lambda k: [], duration=10.0)
    assert aab == {1: "S01"} and out[0]["end"] <= out[1]["start"]


def test_the_label_map_votes_the_kept_lines_and_borrows_a_pick_no_kept_line_has():
    parts = [{"rows": [{"row": 0, "pick": 1, "cands": {}}, {"row": 1, "pick": 2, "cands": {}},
                       {"row": 2, "pick": 3, "cands": {}}]},
             {"rows": [{"row": 2, "pick": 1, "cands": {}}, {"row": 3, "pick": 1, "cands": {}}]}]
    kept = [0, 0, 1, 1]  # row 2 is kept from the second part: the first part's pick 3 is borrowed
    mapped, borrowed = moss_local.label_map(parts, kept, ["w0:S01", "w0:S02", "w1:S03", "w1:S03"])
    assert mapped == {(0, 1): "w0:S01", (0, 2): "w0:S02", (0, 3): "w1:S03", (1, 1): "w1:S03"}
    assert borrowed == {(0, 3)}


def test_a_split_row_becomes_its_two_halves_timed_by_their_words():
    row = {"start": 0.9, "end": 3.1, "text": "そうだねでもさ", L.LINE_SPEAKER: "A", "lang": "ja",
           "words": [{"start": 1.0, "end": 1.5, "word": "そう"}, {"start": 1.5, "end": 1.9, "word": "だね"},
                     {"start": 2.2, "end": 2.6, "word": "でも"}, {"start": 2.6, "end": 3.0, "word": "さ"}]}
    other = _line(4.0, 5.0, "うん", "B")
    lines, who, sure = L.split_rows([row, other], ["S01", "S02"], [0.4, None], {0: (2, "S02")})
    assert [x["text"] for x in lines] == ["そうだね", "でもさ", "うん"] and who == ["S01", "S02", "S02"]
    assert [(x["start"], x["end"]) for x in lines[:2]] == [(1.0, 1.9), (2.2, 3.0)] and sure == [0.4, 0.4, None]
    assert all(x[L.LINE_SPEAKER] == "A" and x["lang"] == "ja" for x in lines[:2])  # the ASR's speaker, for relabelled
    out = L.relabelled(lines, who, sure, duration=10.0)
    assert [(x[L.ASR_SPEAKER], x[L.LINE_SPEAKER]) for x in out] == [("A", "S01"), ("A", "S02"), ("B", "S02")]


def _fork(k, c, o, p, label):
    from finesub.speech.joint.moss_local import forced

    return forced.Fork(k, c, o, p, label)


def test_s_plus_splits_at_the_kept_parts_fork_when_its_label_is_another_persons():
    from finesub.speech.joint.moss_local import row_splits

    speakers = ["S01", "S01", "S02", "S01"]
    kept = [0, 1, 0, None]
    mapped = {(0, 1): "S01", (0, 2): "S02", (0, 3): "S03", (1, 1): "S01", (1, 2): "S02"}
    borrowed = frozenset({(0, 3)})
    forks = {(0, 0): _fork(2, 4.0, -0.1, True, 2),   # 4 - 0.6 + 10 = 13.4: short of TAU
             (1, 0): _fork(3, 20.0, -0.1, False, 2),  # a fork in a part that does not keep row 0: not read
             (1, 1): _fork(1, 15.0, -0.1, False, 2),  # 14.4, part 1's label 2 is S02: split
             (0, 1): _fork(4, 30.0, 0.0, False, 2),   # row 1's fork in the part not keeping it
             (0, 2): _fork(2, 30.0, 0.0, False, 2)}   # maps to row 2's own label: no split
    assert row_splits(forks, kept, speakers, mapped, borrowed) == {1: (1, "S02")}
    # a label only borrowed (no kept line picked it in that part), a label no line picked, and none for an unkept row
    assert row_splits({(0, 0): _fork(2, 30.0, 0.0, False, 3)}, kept, speakers, mapped, borrowed) == {}
    assert row_splits({(0, 0): _fork(2, 30.0, 0.0, False, 9)}, kept, speakers, mapped, borrowed) == {}
    assert row_splits({(0, 3): _fork(2, 30.0, 0.0, False, 2)}, kept, speakers, mapped, borrowed) == {}


def test_a_row_forks_only_where_both_sides_hold_the_floor_and_c_plus_beta_p_reaches_tau(monkeypatch):
    import torch

    from finesub.speech.joint.moss_local import forced

    special = {"[": 1, "][": 2, "]": 3, "[S": 4}

    class Tok:
        def encode(self, text, add_special_tokens=False):
            return [special[text]] if text in special else [100 + ord(ch) % 1000 for ch in text]

    class Dec:
        pos = 0

        def __init__(self, bias):
            self.bias = bias

        def logits(self, token):
            self.pos += 1
            out = torch.zeros(1200)
            out[special["["]] = self.bias  # c = bias at every boundary
            return out

    words = [{"start": 0.0, "end": 0.5, "word": "あああ"}, {"start": 0.5, "end": 1.0, "word": "いいい、"},
             {"start": 1.0, "end": 1.5, "word": "ううう"}, {"start": 1.5, "end": 2.0, "word": "えええ"}]
    row = {"start": 0.0, "end": 2.0, "text": "あああいいい、うううえええ", "words": words}
    seen = []
    monkeypatch.setattr(forced._Stream, "_fork", lambda self, words, k, lo, used, pick, c, p:
                        seen.append(k) or forced.Fork(k, c, -0.2, p, 2))

    def read(bias, fork=True):
        stream = object.__new__(forced._Stream)
        stream.tok, stream.dec, stream._piece = Tok(), Dec(bias), {}
        stream.cur = stream.dec.logits(0)
        seen.clear()
        return stream.read_row(row, Tok().encode(row["text"]), 0.0, 1, 1, fork), list(seen)

    assert forced.readable(row) and not forced.readable({**row, "words": words[:1]})
    # k = 1 and k = 3 leave 3 characters a side; k = 2 follows 「、」: c + BETA >= TAU from c = 4
    best, forked = read(5.0)
    assert forked == [2] and (best.k, best.p) == (2, True)
    assert best.score == pytest.approx(5.0 + forced.W * -0.2 + forced.BETA)
    assert read(3.9) == (None, [])
    assert read(30.0, fork=False) == (None, [])


def test_relabelled_keeps_the_asr_speaker_and_redoes_the_timeline_per_speaker():
    lines = [_line(0.0, 2.0, "a", "A"), _line(1.5, 3.0, "b", "B")]  # two people's, overlapping
    out = L.relabelled(lines, ["S01", "S01"], [None, 0.7], duration=10.0)
    assert [x["asr_speaker"] for x in out] == ["A", "B"]
    assert out[0]["end"] <= out[1]["start"]  # now one person's: pulled apart
    assert L.SPEAKER_MARGIN not in out[0] and out[1][L.SPEAKER_MARGIN] == 0.7


def test_a_line_no_window_keeps_comes_from_the_one_holding_it():
    from finesub.speech.joint.stitch import stitch

    left = [{"row": 0, "start": 10.0, "end": 12.0, "speaker": "1"},
            {"row": 1, "start": 60.0, "end": 75.0, "speaker": "1"}]  # only the left part holds row 1
    right = [{"row": 2, "start": 80.0, "end": 82.0, "speaker": "1"}]
    got = stitch([(0.0, 76.0, left), (61.0, 140.0, right)], segments=False, orphans="row")
    assert sorted(u["row"] for u in got) == [0, 1, 2]
    without = stitch([(0.0, 76.0, left), (61.0, 140.0, right)], segments=False)
    assert len(without) <= len(got)


def test_label_rows_names_speakers_in_order_and_leaves_lines_no_part_held_unknown(tmp_path, monkeypatch):
    from finesub.speech.joint import relink
    from finesub.speech.joint.moss_local import forced

    lines = [{"start": 1.0, "end": 2.0, "text": "a"}, {"start": 3.0, "end": 4.0, "text": "b"},
             {"start": 5.0, "end": 900.0, "text": "long"}]
    parts = [forced.Part(0.0, 600.0, "bf16", [(0, 7, {7: -0.1}, None), (1, 3, {7: -2.0, 3: -0.5}, None)])]
    monkeypatch.setattr(moss_local, "_prepare", lambda *a: (8.0, type("Plan", (), {"revision": "r"})()))
    monkeypatch.setattr(moss_local, "_decode", lambda source: None)
    monkeypatch.setattr(moss_local, "_run", lambda plan, budget, work: work(None, None))
    monkeypatch.setattr(forced, "label", lambda *a, **k: parts)
    monkeypatch.setattr(relink, "merge_by_voice", lambda *a, **k: ([], []))

    class Speech:
        def spans(self):
            return []

        def pcm(self):
            return None

    got = moss_local.label_rows(tmp_path / "x.wav", lines, language="ja", gpu_tier=None, device=None, speech=Speech())
    assert got.speakers == ["S01", "S02", UNKNOWN_SPEAKER] and got.unlabelled == 1
    assert got.margins == [None, 1.5, None]
    assert got.kept == [0, 0, None] and got.label_map == {(0, 7): "S01", (0, 3): "S02"}
    assert got.alternatives(1) == ["S01"] and got.alternatives(2) == []


def test_the_decoder_keeps_bf16_when_asked_whatever_moss_fast_kv_says(monkeypatch):
    from finesub.speech.joint.moss_local import decoder as D

    monkeypatch.setenv("MOSS_FAST_KV", "fp8")
    monkeypatch.setattr(D, "fits", lambda model, prompt, budget: {"bf16": 1000, "fp8": 2000})
    assert D.plan_kv(None, 100, 5000, 8.0, "bf16") == ("bf16", 1000)


def test_a_diarization_aligner_task_takes_the_gpu_lane_and_is_stopped_without_its_card(tmp_path, monkeypatch):
    from finesub.pipeline import build_item
    from finesub.scheduler import GPU_LANE
    from finesub.speech.joint.moss_local import decoder as D
    from finesub.speech.runtime import device as device_module

    monkeypatch.setattr(D, "check_transformers", lambda backend: None)  # the root CI suite has no [asr]
    source = tmp_path / "talk.wav"
    source.write_bytes(b"")
    row = {"source": str(source), "stage": "raw-srt", "output": str(tmp_path / "o" / "talk.srt"), "asr": ALIGNER,
           "asr_rows": "mai2"}
    asked = []
    monkeypatch.setattr(device_module, "moss_local_unusable_reason",
                        lambda tier, dev, backend: asked.append(backend) or None)
    assert build_item(row).asr_lane(build_item(row).payload) == GPU_LANE
    monkeypatch.setattr(device_module, "moss_local_unusable_reason", lambda tier, dev, backend: f"--asr {backend} X")
    with pytest.raises(ValueError, match=f"--asr {ALIGNER} X"):
        build_item(row)
    assert asked and set(asked) == {ALIGNER}


def test_transformers_that_cannot_decode_stop_the_task_before_its_rows_are_asked_for(cloud_source, tmp_path,  # noqa: F811
                                                                                     monkeypatch):
    """The card is fine but transformers is not: refused when the task is built, and, called directly, before
    step 1 asks the API for rows."""
    from finesub.pipeline import build_item
    from finesub.speech.joint.moss_local import decoder as D
    from finesub.speech.runtime import device as device_module
    from finesub.stages import run_pipeline

    source, calls = cloud_source
    monkeypatch.setattr(device_module, "moss_local_unusable_reason", lambda tier, dev, backend: None)

    def broken(backend="moss-local"):
        raise RuntimeError(f"--asr {backend} does not run on transformers 9.0")

    monkeypatch.setattr(D, "check_transformers", broken)
    monkeypatch.setattr(moss_local, "label_rows", lambda *a, **k: pytest.fail("decoded"))
    row = {"source": str(source), "stage": "raw-srt", "output": str(tmp_path / "o" / "talk.srt"), "asr": ALIGNER,
           "asr_rows": "mai2"}
    with pytest.raises(ValueError, match="transformers 9.0"):
        build_item(row)
    with pytest.raises(joint_stage.JointAsrError, match="transformers 9.0"):
        run_pipeline(source, output_path=tmp_path / "talk.srt", stage="raw-srt", asr=ALIGNER, asr_rows="mai2")
    assert calls == []


def test_the_last_part_takes_a_line_ending_past_the_decoded_audio_and_a_tiny_budget_says_so(monkeypatch):
    """Lines are clamped to the container's duration, which can be a few ms longer than the decoded samples."""
    import numpy as np

    from finesub.speech.joint.moss_local import decoder as D
    from finesub.speech.joint.moss_local import forced

    class Tok:
        def encode(self, text, add_special_tokens=False):
            return [0] * len(text)

    processor = type("P", (), {"tokenizer": Tok()})()
    monkeypatch.setattr(D, "longest_pass", lambda *a, **k: 600.0)
    monkeypatch.setattr(D, "fits", lambda model, prompt, budget: {"bf16": 10 ** 9})
    monkeypatch.setattr(forced, "decode_part", lambda model, proc, audio, rows, lo, budget, language:
                        [(1, {1: 0.0}, None)] * len(rows))
    audio = np.zeros(160010, dtype=np.float32)  # 10.000625 s
    lines = [{"start": 1.0, "end": 2.0, "text": "a"}, {"start": 9.0, "end": 10.001, "text": "b"}]
    parts = forced.label(None, processor, audio, lines, [], "ja", 8.0, 600.0)
    assert [i for p in parts for i, _, _, _ in p.picks] == [0, 1]
    monkeypatch.setattr(D, "longest_pass", lambda *a, **k: 60.0)
    with pytest.raises(RuntimeError, match="the VRAM budget holds no part"):
        forced.label(None, processor, np.zeros(16000 * 200, dtype=np.float32), lines, [], "ja", 8.0, 600.0)


def test_step_one_holds_no_gpu_lock_and_the_aligner_is_released_before_the_decode(cloud_source, tmp_path,  # noqa: F811
                                                                                     monkeypatch):
    """`joint.GPU_LOCK` is not reentrant and Gemini's repair aligner takes it itself: step 1 runs outside it, and the
    aligner gives its memory back before local MOSS counts the card."""
    from finesub.speech import joint
    from finesub.speech.joint import aligner as A
    from finesub.stages import run_pipeline

    source, calls = cloud_source
    order = []
    rows = joint_stage.transcribe

    def transcribe(*a, **k):
        assert not joint.GPU_LOCK.locked()
        order.append("rows")
        return rows(*a, **k)

    monkeypatch.setattr(joint_stage, "transcribe", transcribe)
    monkeypatch.setattr(A, "release", lambda: order.append("release"))
    _fake_labels(monkeypatch)
    decode = moss_local.label_rows

    def label_rows(*a, **k):
        assert not joint.GPU_LOCK.locked()
        order.append("decode")
        return decode(*a, **k)

    monkeypatch.setattr(moss_local, "label_rows", label_rows)
    run_pipeline(source, output_path=tmp_path / "talk.srt", stage="raw-srt", asr=ALIGNER, asr_rows="gemini-transcribe",
                 asr_aligner="on", language="ja")
    assert order == ["rows", "release", "decode"]


def test_a_task_made_by_another_backend_says_how_to_switch(cloud_source, tmp_path, monkeypatch):  # noqa: F811
    from finesub.stages import run_pipeline

    source, _ = cloud_source
    _fake_labels(monkeypatch)
    run_pipeline(source, output_path=tmp_path / "talk.srt", stage="raw-srt", asr="mai2", language="en")
    with pytest.raises(ValueError, match="recognition is mai2 .*delete its -aligned.json"):
        run_pipeline(source, output_path=tmp_path / "talk.srt", stage="raw-srt", asr=ALIGNER, asr_rows="mai2",
                     language="en")


def _part_fakes(monkeypatch, room):
    from finesub.speech.joint.moss_local import decoder as D
    from finesub.speech.joint.moss_local import forced

    class Tok:
        def encode(self, text, add_special_tokens=False):
            return [0] * len(text)

    decoded = []
    monkeypatch.setattr(D, "longest_pass", lambda *a, **k: 600.0)
    monkeypatch.setattr(D, "fits", lambda model, prompt, budget: {"bf16": prompt + room + 64 + D.BUCKET})
    monkeypatch.setattr(forced, "decode_part", lambda model, proc, audio, rows, lo, budget, language:
                        decoded.append(lo) or [(1, {1: 0.0}, None)] * len(rows))
    return forced, type("P", (), {"tokenizer": Tok()})(), decoded


def test_a_part_too_dense_for_its_kv_is_shortened_and_the_next_one_is_not(monkeypatch):
    import numpy as np

    forced, processor, _ = _part_fakes(monkeypatch, room=6000)
    # 150 lines of 50 tokens in the first 300 s (7500 tokens), none after
    lines = [{"start": 2.0 * k, "end": 2.0 * k + 1.5, "text": "a" * (50 - forced.ROW_TOKENS)} for k in range(150)]
    parts = forced.label(None, processor, np.zeros(16000 * 1500, dtype=np.float32), lines, [], "ja", 8.0, 600.0)
    assert parts[0].hi - parts[0].lo < 600 * forced.SHRINK
    assert parts[1].hi - parts[1].lo == pytest.approx(600.0)
    assert {i for p in parts for i, _, _, _ in p.picks} == set(range(150))


def test_a_part_with_no_lines_is_not_decoded(monkeypatch):
    import numpy as np

    forced, processor, decoded = _part_fakes(monkeypatch, room=10 ** 6)
    lines = [{"start": s, "end": s + 2.0, "text": "a"} for s in (10.0, 30.0, 1700.0, 1780.0)]
    parts = forced.label(None, processor, np.zeros(16000 * 1800, dtype=np.float32), lines, [], "ja", 8.0, 600.0)
    empty = [p for p in parts if not p.picks]
    assert empty and all(p.kv is None for p in empty)
    assert len(decoded) == len(parts) - len(empty) == 2


def test_a_shared_transcript_is_refused_for_several_sources():
    from finesub import pipeline

    assert "asr_transcript" in pipeline._PER_SOURCE_KEYS



@pytest.mark.heavy_resource
def test_the_block_forward_matches_the_decoders_step():
    """`blocks.Blocks` is a second hand-written forward beside `Decoder`'s step: fed the same tokens they give the
    same next-token log-probabilities up to bf16 rounding, and K/V a block wrote read back by steps as their own.
    (2026-11-24: KL 0.002 / 0.0003; with the block's key RoPE sign flipped, 10.95.)"""
    import numpy as np
    import torch

    from finesub.speech.runtime import hf_weights
    from finesub.speech.joint.moss_local import decoder as D
    from finesub.speech.joint.moss_local import forced
    from finesub.speech.runtime.device import moss_local_unusable_reason

    reason = moss_local_unusable_reason(None, None)
    if reason is not None:
        pytest.skip(reason)
    model, processor = D.load(hf_weights.prepare(D.MANIFEST_ID))
    rng = np.random.default_rng(0)
    t = np.arange(D.SR * 12) / D.SR
    pcm = (0.05 * np.sin(2 * np.pi * 180 * t) * (1 + np.sin(2 * np.pi * 3 * t)) + 0.01 * rng.standard_normal(t.size))
    pcm = pcm.astype(np.float32)
    s = forced._Stream(model, processor, pcm, 512, 4.0, "ja")
    tok = processor.tokenizer
    head = tok.encode("[0.52][S01]こんにちは、今日はいい天気ですね。[2.40][2.61][S02]", add_special_tokens=False)
    tail = tok.encode("そうですね、散歩に行きましょうか？[4.80]", add_special_tokens=False)
    start = s.dec.pos

    def lp(x):
        return torch.log_softmax(x.float(), -1)

    def run(block: bool):
        s.dec.pos = start
        out = s.blocks.feed(head).clone() if block else [s.dec.logits(i).clone() for i in head][-1]
        after = [s.dec.logits(i).clone() for i in tail][-1]  # steps over what the first half wrote
        return lp(out), lp(after)

    stepped, blocked = run(False), run(True)
    for a, b in zip(stepped, blocked):
        top = torch.topk(a, 20).indices
        kl = float((a.exp() * (a - b)).sum())
        assert int(a.argmax()) == int(b.argmax()) and kl < 0.01
        # bf16 logits of magnitude 16-32 are 0.125 apart: two ticks; a wrong RoPE or mask is off by whole nats
        assert float((a[top] - b[top]).abs().max()) < 0.5


@pytest.mark.heavy_resource
def test_a_fork_leaves_the_stream_where_it_was(monkeypatch):
    """S'+ forks inside a line and comes back: the same lines fed one token at a time, forking at every boundary or
    nowhere, give every line the same label log-probabilities, bit for bit (the exploration's `--no-fork` check)."""
    import numpy as np

    from finesub.speech.runtime import hf_weights
    from finesub.speech.joint.moss_local import decoder as D
    from finesub.speech.joint.moss_local import forced
    from finesub.speech.runtime.device import moss_local_unusable_reason

    reason = moss_local_unusable_reason(None, None)
    if reason is not None:
        pytest.skip(reason)
    model, processor = D.load(hf_weights.prepare(D.MANIFEST_ID))
    rng = np.random.default_rng(1)
    t = np.arange(D.SR * 12) / D.SR
    pcm = (0.05 * np.sin(2 * np.pi * 180 * t) * (1 + np.sin(2 * np.pi * 3 * t)) + 0.01 * rng.standard_normal(t.size))
    pcm = pcm.astype(np.float32)

    def line(start, pieces):
        words, at = [], start
        for piece in pieces:
            words.append({"start": at, "end": at + 0.4, "word": piece, "space_before": False})
            at += 0.45
        return {"start": start, "end": words[-1]["end"], "text": words_to_text(words), "words": words}

    lines = [line(0.5, ["こんにちは、", "今日は", "いい", "天気", "ですね。"]),
             line(3.0, ["そうですね、", "散歩に", "行きましょう", "か？"]),
             line(5.5, ["うん。"]),
             line(6.2, ["じゃあ", "公園まで", "歩いて", "行こう", "よ。"])]
    monkeypatch.setattr(forced, "TAU", -1e9)  # fork at every boundary with the floor a side
    forked = forced.decode_part(model, processor, pcm, lines, 0.0, 4.0, "ja", fork=True)
    straight = forced.decode_part(model, processor, pcm, lines, 0.0, 4.0, "ja", fork=False)
    assert sum(f is not None for _, _, f in forked) >= 2 and all(f is None for _, _, f in straight)
    assert [(n, c) for n, c, _ in forked] == [(n, c) for n, c, _ in straight]


def test_a_joined_cue_s_length_counts_the_space_its_seam_gets():
    """The check counts the text the join writes: two Latin words at the seam get a space, half a character."""
    def pieces(left, right):
        return [_line(0.0, 2.0, left, "S01"), _line(2.05, 2.4, "うん", "S02"), _line(2.45, 4.0, right, "S01")]

    assert L.overlap_cues(pieces("あ" * 20 + "abcd", "efgh" + "い" * 4), params=PARAMS)[1] == []  # 28 + the space
    assert L.overlap_cues(pieces("あ" * 20 + "abcd", "efgh" + "い" * 3), params=PARAMS)[1] == [[0, 2]]  # 27.5
