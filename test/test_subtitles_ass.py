"""The ASS beside a subtitle SRT (`subtitles.ass`) and where the pipeline writes it."""

from __future__ import annotations

import json
import os

import pytest

from finesub import stages
from finesub.llm.correction_translation import final_cue_speakers
from finesub.speech.diarization.labels import cell_lead
from finesub.subtitles import ass
from finesub.subtitles.model import SrtSegment, parse_srt, render_srt


def _cues(*texts: str) -> list[SrtSegment]:
    return [SrtSegment(i + 1, float(i), i + 0.8, text) for i, text in enumerate(texts)]


def _styles(text: str) -> dict[str, str]:
    """Style name -> outline colour."""
    return {row.split(",")[0].removeprefix("Style: "): row.split(",")[5]
            for row in text.splitlines() if row.startswith("Style: ")}


def _dialogue_styles(text: str) -> list[str]:
    return [row.split(",")[3] for row in text.splitlines() if row.startswith("Dialogue: ")]


@pytest.mark.parametrize("cell, lead", [
    ("s3", "s3"), ("s3-Ema", "s3-Ema"), ("s1?(s5)+s2", "s1"), ("s4~", "s4"), ("s4*", "s4"),
    ("s7<s3", "s7"), ("s2-前野+s5<s5", "s2-前野"), ("miyako+s1", "miyako"), ("", None), (None, None),
])
def test_the_lead_of_a_cell_is_its_first_member_without_flags(cell, lead):
    assert cell_lead(cell) == lead


def _long_file():
    """Two people talking throughout, and two small bare tracks 100 s apart."""
    cues, speakers = [], []
    for n in range(100):
        cues.append(SrtSegment(len(cues) + 1, n * 10.0, n * 10.0 + 4, f"a{n}"))
        speakers.append("s1-Ema" if n % 2 else "s2-Ken")
    cues += [SrtSegment(len(cues) + 1, 200.0, 202.0, "x"), SrtSegment(len(cues) + 2, 300.0, 302.0, "y")]
    return cues, [*speakers, "s3", "s4"]


def test_with_lanes_the_small_unnamed_tracks_share_a_grey_其他_style():
    cues, speakers = _long_file()
    text = ass.render_ass(cues, speakers, lanes=True)
    assert _styles(text) == {"s2-Ken": "&H00111111", "s1-Ema": "&H008C4E1E", "其他1": "&H007A7A7A"}
    assert _dialogue_styles(text).count("其他1") == 2
    names = [row.split(",")[4] for row in text.splitlines() if row.startswith("Dialogue: ")]
    assert sorted(name for name in names if name) == ["s3", "s4"]  # a lane's line names its own track

def test_without_lanes_each_small_track_keeps_its_own_grey_style():
    cues, speakers = _long_file()
    styles = _styles(ass.render_ass(cues, speakers, lanes=False))
    assert styles["s3"] == styles["s4"] == "&H007A7A7A" and "其他1" not in styles


def test_a_cue_without_a_speaker_is_grey_beside_named_ones_and_text_is_white():
    text = ass.render_ass(_cues("a", "b"), ["s2-Ema", None], lanes=False)
    assert _styles(text) == {"s2-Ema": "&H00111111", ass.DEFAULT_STYLE: "&H007A7A7A"}
    assert _dialogue_styles(text) == ["s2-Ema", ass.DEFAULT_STYLE]
    assert all(row.split(",")[3] == "&H00FFFFFF" for row in text.splitlines() if row.startswith("Style: "))


def test_without_speakers_one_black_default_style():
    text = ass.render_ass(_cues("a", "b"), None, lanes=False)
    assert _styles(text) == {ass.DEFAULT_STYLE: "&H00111111"}


def test_text_keeps_its_line_breaks_and_cannot_open_an_override_block():
    text = ass.render_ass([SrtSegment(1, 3661.5, 3662.25, "上{\\b1}\n下")], None, lanes=False)
    assert text.splitlines()[-1] == "Dialogue: 0,1:01:01.50,1:01:02.25,Default,,0,0,0,,上｛＼b1｝\\N下"


def test_a_comma_in_a_name_does_not_add_a_field():
    text = ass.render_ass(_cues("a"), ["s1-A,B"], lanes=False)
    assert all(len(row.split(",")) == 23 for row in text.splitlines() if row.startswith("Style: "))
    assert len(text.splitlines()[-1].split(",")) == 10


def test_the_speakers_must_match_the_cues():
    with pytest.raises(ValueError):
        ass.render_ass(_cues("a", "b"), ["s1"], lanes=False)


# --- the pipeline's writer ------------------------------------------------------------------------------------

def test_the_ass_follows_the_srt_only_when_this_run_wrote_it(tmp_path):
    srt = tmp_path / "x.srt"
    srt.write_text(render_srt(_cues("a", "b")), encoding="utf-8")
    stages._write_ass_beside(srt, lambda: ["s1-Ema", "s2"], before=None, lanes=False)  # written by this run
    assert _dialogue_styles((tmp_path / "x.ass").read_text(encoding="utf-8")) == ["s1-Ema", "s2"]
    # A run that found the SRT and left it: the ASS is kept.
    stages._write_ass_beside(srt, lambda: pytest.fail("an existing ASS is kept"), before=stages._stamp(srt), lanes=False)
    # The user edited the SRT between runs; the next run leaves both alone.
    srt.write_text(render_srt(_cues("a")), encoding="utf-8")
    os.utime(srt, ns=(srt.stat().st_mtime_ns + 10**10,) * 2)
    stages._write_ass_beside(srt, lambda: pytest.fail("a hand edit is not followed"), before=stages._stamp(srt), lanes=False)
    # This run wrote it again (its post-processing redone): the ASS follows.
    before = stages._stamp(srt)
    os.utime(srt, ns=(before + 10**10,) * 2)
    stages._write_ass_beside(srt, lambda: ["s3"], before=before, lanes=False)
    assert _dialogue_styles((tmp_path / "x.ass").read_text(encoding="utf-8")) == ["s3"]


def test_speakers_that_do_not_match_the_cues_cost_the_colours_not_the_file(tmp_path, capsys):
    srt = tmp_path / "x.srt"
    srt.write_text(render_srt(_cues("a", "b")), encoding="utf-8")
    stages._write_ass_beside(srt, lambda: ["s1"], before=None, lanes=False)
    assert _dialogue_styles((tmp_path / "x.ass").read_text(encoding="utf-8")) == [ass.DEFAULT_STYLE] * 2
    assert "without speaker colours" in capsys.readouterr().err


def test_the_final_srts_speakers_are_its_annotated_rows_leads(tmp_path):
    out = tmp_path / "x.srt"
    out.write_text(render_srt(_cues("嗯", "好的")), encoding="utf-8")
    (tmp_path / "x-annotated.csv").write_text(
        "# type|position|duration|gap|corrected|translation|conf|char_count|spk|note\n"
        "sub|1|0.8||うん|嗯|high|1|s2-Ema<s4|\n"
        "sub|2|0.2|0.2|あの|||high|0|s1|\n"  # an empty translation is no cue
        "sub|3,4|0.8|0.2|はい|好的|high|2|s1?(s3)+s2|\n",
        encoding="utf-8")
    assert final_cue_speakers(out) == ["s2-Ema", "s1"]
    assert len(parse_srt(out.read_text(encoding="utf-8"))) == 2


def _stable(tmp_path, rows):
    stable = tmp_path / "x-stable.json"
    stable.write_text(json.dumps({"segments": rows}), encoding="utf-8")
    return stable


def _row(start, end, text, track):
    words = [{"word": word, "start": start + i * 0.2, "end": start + i * 0.2 + 0.15}
             for i, word in enumerate(text.split())]
    return {"start": start, "end": end, "text": text, "words": words,
            "speaker": {"track": track, "tracks": [track], "block": 0, "labels": []}}


@pytest.mark.parametrize("word", [False, True])
def test_the_raw_ass_takes_each_cues_track_as_the_product_shows_it(tmp_path, monkeypatch, word):
    from types import SimpleNamespace

    from finesub.speech.diarization import product

    stable = _stable(tmp_path, [_row(0.0, 1.0, "a b", 12), _row(2.0, 3.0, "c", 3)])
    monkeypatch.setattr(product, "read_product",
                        lambda path: SimpleNamespace(track_labels=lambda: {12: "s1-Ema", 3: "s2"}))
    paths = stages.default_pipeline_paths(tmp_path / "x.wav", tmp_path / "x.srt")
    assert paths.stable_json == stable
    stages._write_raw_srt(paths, word=word, postprocess_profile=0, empty_cues=False)
    stages._write_raw_ass(paths, word=word, empty_cues=False, before=None, lanes=False)
    expected = ["s1-Ema", "s1-Ema", "s2"] if word else ["s1-Ema", "s2"]
    assert _dialogue_styles((tmp_path / "x-raw.ass").read_text(encoding="utf-8")) == expected
    assert len(parse_srt(paths.raw_srt.read_text(encoding="utf-8"))) == len(expected)


def test_unreadable_speakers_cost_the_raw_ass_its_colours_and_say_so(tmp_path, monkeypatch, capsys):
    from finesub.speech.diarization import product

    _stable(tmp_path, [_row(0.0, 1.0, "a", 1)])
    monkeypatch.setattr(product, "read_product", lambda path: (_ for _ in ()).throw(ValueError("broken")))
    paths = stages.default_pipeline_paths(tmp_path / "x.wav", tmp_path / "x.srt")
    stages._write_raw_srt(paths, word=False, postprocess_profile=0, empty_cues=False)
    stages._write_raw_ass(paths, word=False, empty_cues=False, before=None, lanes=False)
    assert _dialogue_styles((tmp_path / "x-raw.ass").read_text(encoding="utf-8")) == [ass.DEFAULT_STYLE]
    assert "could not be read (broken)" in capsys.readouterr().err


def test_the_final_ass_is_coloured_from_the_annotated_csv(tmp_path):
    paths = stages.default_pipeline_paths(tmp_path / "x.wav", tmp_path / "x.srt")
    paths.final_srt.write_text(render_srt(_cues("嗯", "好的")), encoding="utf-8")
    (tmp_path / "x-annotated.csv").write_text(
        "# type|position|duration|gap|corrected|translation|conf|char_count|spk|note\n"
        "sub|1|0.8||うん|嗯|high|1|s2-Ema|\n"
        "sub|2|0.8|0.2|はい|好的|high|2|s1|\n",
        encoding="utf-8")
    stages._write_final_ass(paths, before=None, lanes=False)
    assert _dialogue_styles((tmp_path / "x.ass").read_text(encoding="utf-8")) == ["s2-Ema", "s1"]


def _annotated_task(tmp_path, monkeypatch, spk_now):
    from finesub.llm.stages.correction import run

    out = tmp_path / "x.srt"
    out.write_text(render_srt(_cues("嗯")), encoding="utf-8")
    (tmp_path / "x-annotated.csv").write_text(
        "# type|position|duration|gap|corrected|translation|conf|char_count|spk|note\n"
        "sub|1|0.8||うん|嗯|high|1|s1|\n", encoding="utf-8")
    (tmp_path / "x.ass").write_text("old", encoding="utf-8")
    monkeypatch.setattr(run, "_speaker_cells", lambda stable: lambda source_ids: spk_now)
    assert run.refresh_annotated_speakers(stable_json=tmp_path / "x-stable.json", output_path=out)


def test_a_changed_spk_column_moves_the_final_ass_to_a_dated_copy(tmp_path, monkeypatch, capsys):
    _annotated_task(tmp_path, monkeypatch, "s1-Ema")
    assert not (tmp_path / "x.ass").exists()  # the pipeline renders it again after the correction task
    [copy] = tmp_path.glob("x.2*.ass")
    assert copy.read_text(encoding="utf-8") == "old"
    assert f"kept as {copy.name}" in capsys.readouterr().err


def test_an_unchanged_spk_column_leaves_the_final_ass_alone(tmp_path, monkeypatch):
    _annotated_task(tmp_path, monkeypatch, "s1")
    assert (tmp_path / "x.ass").read_text(encoding="utf-8") == "old"
    assert not list(tmp_path.glob("x.2*"))


def test_an_ass_written_anew_keeps_the_one_it_replaces_only_when_that_differs(tmp_path):
    srt = tmp_path / "x.srt"
    srt.write_text(render_srt(_cues("嗯")), encoding="utf-8")
    ass.write_ass(srt, None, lanes=False)
    ass.write_ass(srt, None, lanes=False)
    assert not list(tmp_path.glob("x.2*"))
    rendered = (tmp_path / "x.ass").read_bytes()
    (tmp_path / "x.ass").write_text("hand edit", encoding="utf-8")
    ass.write_ass(srt, None, lanes=False)
    [copy] = tmp_path.glob("x.2*.ass")
    assert copy.read_text(encoding="utf-8") == "hand edit"
    assert (tmp_path / "x.ass").read_bytes() == rendered


def test_a_replaced_file_is_not_kept_when_it_is_a_version_the_pipeline_wrote(tmp_path):
    from finesub.subtitles import replaced

    path = tmp_path / "x.srt"
    path.write_bytes(b"new")
    assert replaced.keep_replaced(path, None) is None
    assert replaced.keep_replaced(path, b"new") is None
    assert replaced.keep_replaced(path, b"pass 2", ours=[b"pass 2", None]) is None
    first = replaced.keep_replaced(path, b"edited")
    second = replaced.keep_replaced(path, b"edited again")
    assert first.read_bytes() == b"edited" and second.read_bytes() == b"edited again"
    assert first != second  # a clash within one second takes `-2`
    assert replaced.set_aside(tmp_path / "missing.ass") is None
