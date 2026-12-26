"""The pipeline CLI's option surface: manifest rows, item building, defaults.

The runner itself is `test_scheduler.py`; nothing here schedules anything. What
these pin is the layer between them -- what a row may say, what a row becomes,
and that the CLI's defaults and the text describing them cannot drift apart.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import threading
import time
import types

import pytest

from finesub import pipeline
from finesub.pipeline import (
    build_item,
    manifest_intake,
    manifest_snapshot,
    merge_item_options,
    read_manifest,
)
from finesub.run_metadata import update_run_metadata
from finesub.scheduler import BatchItem, IntakePoll, ItemResult, run_batch


@pytest.mark.parametrize("stage,backend,existing,refused", [
    ("raw-srt", "local", False, True),
    ("vocal", "local", False, False),
    ("raw-srt", "scribe", False, False),
    ("raw-srt", "moss-local", True, False),
    ("raw-srt", "local", True, False),
])
def test_manifest_model_preflight_only_checks_pending_whisper(monkeypatch, tmp_path, stage, backend, existing, refused):
    from finesub.speech.runtime import device
    monkeypatch.setattr(device, "is_apple_silicon", lambda: True)
    monkeypatch.setenv("FINESUB_ASR_BACKEND", "auto")
    output = tmp_path / "sample.srt"
    paths = pipeline.default_pipeline_paths(tmp_path / "sample.wav", output_path=output)
    if existing:
        paths.aligned_json.write_text("{}")
    monkeypatch.setattr(pipeline.joint_stage, "task_backend", lambda *_: backend)
    if refused:
        with pytest.raises(ValueError, match="MLX requires"):
            pipeline._refuse_local_asr_that_cannot_run(str(tmp_path / "sample.wav"), output, {"model_name": "medium"}, stage)
    else:
        pipeline._refuse_local_asr_that_cannot_run(str(tmp_path / "sample.wav"), output, {"model_name": "medium"}, stage)


@pytest.mark.parametrize("options, stage, there, refused", [
    ({}, "raw-srt", (), True),
    ({}, "vocal", (), True),
    ({}, "vocal", ("vocal_audio",), False),  # separated already
    ({}, "raw-srt", ("vocal_audio",), True),  # recognition is still to run
    ({}, "raw-srt", ("aligned_json",), False),
    ({}, "aligned", ("stable_json",), True),
    ({"separate": False}, "vocal", (), False),  # a transcode
    ({"separate": False}, "raw-srt", (), True),
    ({"asr": "mai2"}, "vocal", (), True),  # stopping at the vocal separates, whoever would transcribe
    ({"asr": "moss-local"}, "vocal", (), True),
    ({"asr": "mai2"}, "raw-srt", (), False),
])
def test_a_task_whose_slow_steps_have_no_card_is_stopped_when_built(
    monkeypatch, tmp_path, reported, options, stage, there, refused
):
    from finesub.speech.runtime import device

    monkeypatch.setattr(device, "slow_steps_refusal", lambda tier, dev: "no card")
    monkeypatch.setattr(device, "resolve_asr_device", lambda *a, **k: "cuda")
    source, output = tmp_path / "talk.wav", tmp_path / "o" / "talk.srt"
    source.write_bytes(b"")
    paths = pipeline.default_pipeline_paths(source, output_path=output)
    paths.vocal_audio.parent.mkdir(parents=True)
    for name in there:
        getattr(paths, name).write_text("{}")
    row = {"source": str(source), "output": str(output), "stage": stage, "asr": "local", **options}
    if refused:
        with pytest.raises(ValueError, match="talk.wav: no card"):
            pipeline.build_item(row)
    else:
        pipeline.build_item(row)


def test_separation_turned_off_in_the_config_needs_no_card_at_the_vocal(monkeypatch, tmp_path, reported):
    from finesub.speech.runtime import device

    monkeypatch.setattr(device, "slow_steps_refusal", lambda tier, dev: "no card")
    monkeypatch.setattr(pipeline.settings, "SEPARATE", types.SimpleNamespace(resolve=lambda given: given is True))
    (tmp_path / "talk.wav").write_bytes(b"")
    row = {"source": str(tmp_path / "talk.wav"), "output": str(tmp_path / "talk.srt"), "stage": "vocal"}
    pipeline.build_item(row)
    with pytest.raises(ValueError, match="no card"):
        pipeline.build_item({**row, "separate": True})


def test_recognition_on_the_cpu_of_a_machine_with_a_card_is_said_when_the_task_is_built(
    monkeypatch, tmp_path, reported
):
    from finesub.speech.runtime import device

    monkeypatch.setattr(device, "xpu_usable", lambda: True)
    monkeypatch.setattr(device, "cuda_usable", lambda: False)
    (tmp_path / "talk.wav").write_bytes(b"")
    row = {"source": str(tmp_path / "talk.wav"), "output": str(tmp_path / "talk.srt"), "gpu_tier": "standard",
           "asr": "local"}
    pipeline.build_item({**row, "stage": "vocal"})
    assert reported.codes() == []
    pipeline.build_item({**row, "stage": "raw-srt"})
    assert reported.codes() == ["cpu-fallback"] and "1–2 倍" in reported.warnings[0].impact


def _item(label: str, stages: dict) -> BatchItem:
    return BatchItem(label=label, stages=stages, payload=label)


def test_read_manifest_and_merge(tmp_path) -> None:
    manifest = tmp_path / "m.jsonl"
    manifest.write_text(
        '{"source": "https://example.com/a", "language": "ja"}\n'
        "\n"
        '{"source": "data/b.wav", "stage": "raw-srt"}\n',
        encoding="utf-8",
    )
    rows = read_manifest(manifest)
    assert len(rows) == 2

    defaults = {"stage": "final-srt", "language": None, "model": "large-v3-turbo"}
    merged = [merge_item_options(row, defaults) for row in rows]
    assert merged[0]["language"] == "ja"
    assert merged[0]["stage"] == "final-srt"
    assert merged[1]["stage"] == "raw-srt"
    assert merged[1]["model"] == "large-v3-turbo"


def test_merge_rejects_unknown_keys_and_missing_source() -> None:
    with pytest.raises(ValueError, match="unknown manifest keys"):
        merge_item_options({"source": "x", "banana": 1}, {})
    with pytest.raises(ValueError, match="missing 'source'"):
        merge_item_options({"language": "ja"}, {})


def test_merge_turns_a_row_name_into_its_output() -> None:
    merged = merge_item_options({"source": "a.wav", "name": "ep01"}, {"language": "ja"})
    assert "name" not in merged
    assert Path(merged["output"]) == Path("out") / "ep01" / "ep01.srt"
    with pytest.raises(ValueError, match="both 'name' and 'output'"):
        merge_item_options({"source": "a.wav", "name": "ep01", "output": "x.srt"}, {})
    with pytest.raises(ValueError, match="bare name"):
        merge_item_options({"source": "a.wav", "name": "../ep01"}, {})


def test_read_manifest_rejects_bad_json(tmp_path) -> None:
    manifest = tmp_path / "m.jsonl"
    manifest.write_text('{"source": "a"}\nnot json\n', encoding="utf-8")
    with pytest.raises(ValueError, match="line 2"):
        read_manifest(manifest)


def test_a_row_option_reaches_run_pipeline(tmp_path, monkeypatch) -> None:
    source = tmp_path / "input.wav"
    source.write_bytes(b"fake")
    calls: list[dict[str, object]] = []
    monkeypatch.setattr(
        pipeline,
        "run_pipeline",
        lambda *args, **kwargs: calls.append({"args": args, **kwargs}),
    )
    opts = {
        "source": str(source),
        "stage": "raw-srt",
        "asr_stabilize_profile": -1,
    }

    item = build_item(opts)
    item.stages["asr"](item.payload)

    assert calls[0]["asr_stabilize_profile"] == -1
    assert calls[0]["stage"] == "raw-srt"
    assert Path(calls[0]["args"][0]) == source


@pytest.mark.parametrize("stage, warned", [("raw-srt", True), ("translated-srt", False)])
def test_a_judge_level_warns_once_when_the_item_stops_before_the_llm_stage(tmp_path, capsys, stage, warned) -> None:
    """An item past raw-srt runs `run_pipeline` twice, the first time to raw-srt: the warning goes by the item's
    own target, so it never fires on an ordinary judged run."""
    source = tmp_path / "input.wav"
    source.write_bytes(b"fake")
    build_item({"source": str(source), "stage": stage, "diarize": "judge-text"})
    assert ("LLM speaker judge runs in the LLM stage" in capsys.readouterr().err) is warned


def test_a_diarize_value_from_before_the_rename_is_refused_before_any_work(tmp_path) -> None:
    source = tmp_path / "input.wav"
    source.write_bytes(b"fake")
    with pytest.raises(ValueError, match="acoustics"):
        build_item({"source": str(source), "stage": "raw-srt", "diarize": "on"})


@pytest.mark.parametrize(
    "stage, difficulty, media, level",
    [
        ("raw-srt", "quality", "audio", "off"),
        ("final-srt", "quality", "audio", "judge-text"),
        ("translated-srt", "quality", "video", "judge-text"),
        ("final-srt", "quality", "text", "judge-text"),
        ("final-srt", "intermediate", "audio", "off"),
        ("final-srt", "efficiency", "audio", "off"),
    ],
)
def test_the_default_diarize_level_is_the_text_judge_only_where_the_llm_runs_at_quality(stage, difficulty, media,
                                                                                       level):
    from finesub.stages import default_diarize

    profile = types.SimpleNamespace(difficulty=difficulty, correction_media=media)
    assert default_diarize(stage, profile) == level


def test_a_task_keeps_the_level_its_llm_stage_ran_with(tmp_path) -> None:
    from finesub.llm.stages import three_pass
    from finesub.stages import default_pipeline_paths, task_diarize

    paths = default_pipeline_paths(tmp_path / "clip.wav", tmp_path / "clip.srt")
    art = paths.task_artifact_dir
    assert task_diarize(paths, None, "judge-audio") == "judge-audio"
    assert task_diarize(paths, "acoustics", "judge-audio") == "acoustics"
    with pytest.raises(ValueError, match="acoustics"):
        task_diarize(paths, "on", "judge-audio")
    three_pass.record_choice(art, three_pass.PassChoice("three-pass", True, speaker_judge="text"))
    assert task_diarize(paths, None, "judge-audio") == "judge-text"  # as recorded, whatever the default is now
    assert task_diarize(paths, "judge-audio", "judge-audio") == "judge-audio"  # asked for: as asked
    assert task_diarize(paths, None, "judge-audio", resume=False) == "judge-audio"  # --no-resume chooses again
    three_pass.record_choice(art, three_pass.PassChoice("three-pass", True, speaker_judge="off"))
    assert task_diarize(paths, None, "judge-audio") == "off"
    paths.diar_json.write_text("{}", encoding="utf-8")
    assert task_diarize(paths, None, "judge-audio") == "acoustics"  # its labels stand for themselves


@pytest.mark.parametrize("made", ["record without the judge", "windows", "output"])
def test_a_task_whose_llm_stage_started_before_the_default_stays_off(tmp_path, made) -> None:
    """Such a task's windows ran without labels; labels now would change their input and redo every one."""
    import json

    from finesub.llm.stages import three_pass
    from finesub.llm.stages.correction.commit import WINDOW_CACHE_FILENAME
    from finesub.stages import default_pipeline_paths, task_diarize

    paths = default_pipeline_paths(tmp_path / "clip.wav", tmp_path / "clip.srt")
    art = paths.task_artifact_dir
    art.mkdir(parents=True)
    if made == "record without the judge":
        (art / three_pass.MODE_FILENAME).write_text(
            json.dumps({"version": three_pass.MODE_VERSION, "mode": "single", "proofread": False}), encoding="utf-8")
    elif made == "windows":
        (art / WINDOW_CACHE_FILENAME).write_text("", encoding="utf-8")
    else:
        paths.final_srt.write_text("", encoding="utf-8")
    assert task_diarize(paths, None, "judge-audio") == "off"
    # prepare alone does not count: the windows have not seen the rows
    paths2 = default_pipeline_paths(tmp_path / "other.wav", tmp_path / "other.srt")
    paths2.task_artifact_dir.mkdir(parents=True)
    (paths2.task_artifact_dir / "research-context.json").write_text("{}", encoding="utf-8")
    assert task_diarize(paths2, None, "judge-audio") == "judge-audio"


def test_both_halves_of_an_item_get_the_default_of_the_stage_it_runs_to(tmp_path, monkeypatch) -> None:
    """The ASR half stops at raw-srt, where the default is off; it diarizes because the item goes on."""
    source = tmp_path / "input.wav"
    source.write_bytes(b"fake")
    calls: list[dict[str, object]] = []
    monkeypatch.setattr(pipeline, "run_pipeline", lambda *a, **k: calls.append(k) or types.SimpleNamespace())
    item = build_item({"source": str(source), "stage": "final-srt", "llm_difficulty": "quality",
                       "llm_media": "audio"})
    item.stages["llm"](item.stages["asr"](item.payload))
    assert [(call["stage"], call.get("diarize"), call["_diarize_default"]) for call in calls] == [
        ("raw-srt", None, "judge-text"), ("final-srt", None, "judge-text")]
    calls.clear()
    item = build_item({"source": str(source), "stage": "raw-srt"})
    item.stages["asr"](item.payload)
    assert calls[0]["_diarize_default"] == "off"


def test_a_stage_that_fails_still_leaves_its_telemetry_facts(tmp_path, monkeypatch) -> None:
    from finesub.telemetry.record import FACTS_KEY

    source = tmp_path / "input.wav"
    source.write_bytes(b"fake")

    def failing(*args, **kwargs):
        raise RuntimeError("out of memory")

    monkeypatch.setattr(pipeline, "run_pipeline", failing)
    item = build_item({"source": str(source), "stage": "raw-srt", "word": True})
    with pytest.raises(RuntimeError):
        item.stages["asr"](item.payload)
    facts = item.payload[FACTS_KEY]
    assert facts["source"] == str(source) and facts["options"]["values"]["word"] is True
    assert facts["metadata_json"].endswith("input-metadata.json")


def test_first_pass_stage_timing_reaches_the_final_pass(tmp_path, monkeypatch) -> None:
    source = tmp_path / "input.wav"
    source.write_bytes(b"fake")
    metadata_path = tmp_path / "input-metadata.json"
    calls: list[dict[str, object]] = []

    def fake_run_pipeline(*args, **kwargs):
        calls.append({"args": args, **kwargs})
        if kwargs["stage"] == "raw-srt":
            update_run_metadata(
                metadata_path,
                {
                    "timing": {
                        "stages": {
                            "asr": {"status": "executed", "elapsed_sec": 4.0}
                        }
                    }
                },
            )
        return types.SimpleNamespace(metadata_json=metadata_path)

    monkeypatch.setattr(pipeline, "run_pipeline", fake_run_pipeline)
    item = build_item({"source": str(source), "stage": "final-srt"})

    payload = item.stages["asr"](item.payload)
    item.stages["llm"](payload)

    assert calls[1]["_prior_timing"]["asr"] == {
        "status": "executed",
        "elapsed_sec": 4.0,
    }


def test_manifest_intake_reads_only_terminated_appended_rows(tmp_path) -> None:
    """Appended rows join; a row without its newline waits; a malformed
    complete row is skipped with a warning, never crashing the batch."""


    manifest = tmp_path / "m.jsonl"
    manifest.write_text('{"source": "a.wav"}\n', encoding="utf-8")
    built: list[str] = []

    def build(opts):
        built.append(opts["source"])
        return _item(opts["source"], {})

    poll = manifest_intake(
        manifest, defaults={}, build=build, consumed_lines=1
    )
    first = poll()
    assert first.items == () and first.settled  # nothing appended yet

    with manifest.open("a", encoding="utf-8") as fh:
        fh.write('{"source": "b.wav"}\n')
        fh.write('not json\n')
        fh.write('{"source": "c.wav"}')  # no newline: still being written
    fresh = poll()
    assert built == ["b.wav"]  # the malformed row warned and skipped
    assert len(fresh.items) == 1
    # the half-written row is NOT "nothing new": the batch must not end here
    assert not fresh.settled

    with manifest.open("a", encoding="utf-8") as fh:
        fh.write("\n")  # the writer finished the row
    fresh = poll()
    assert built == ["b.wav", "c.wav"]
    assert len(fresh.items) == 1 and fresh.settled
    last = poll()
    assert last.items == () and last.settled  # nothing left


def test_the_startup_snapshot_and_the_intake_cursor_come_from_one_read(tmp_path, monkeypatch) -> None:
    """Reviewer 2026-08-30 P1-1: the CLI parsed the manifest, did its heavy
    imports, then re-read the file for the intake cursor -- a row appended in
    between was counted as consumed but never built, so this batch could never
    run it. One read must feed both halves."""


    manifest = tmp_path / "m.jsonl"
    manifest.write_text('{"source": "a.wav"}\n', encoding="utf-8")
    real_read = Path.read_text
    reads = {"n": 0}

    def counting_read(self, *args, **kwargs):
        text = real_read(self, *args, **kwargs)
        if self == manifest:
            reads["n"] += 1
            # a row lands while the CLI is still importing the ASR stack
            with manifest.open("a", encoding="utf-8") as fh:
                fh.write('{"source": "b.wav"}\n')
        return text

    monkeypatch.setattr(Path, "read_text", counting_read)
    rows, cursor, tail = manifest_snapshot(manifest)
    monkeypatch.undo()
    assert reads["n"] == 1
    assert [r["source"] for r in rows] == ["a.wav"]
    assert cursor == 1  # NOT 2: the late row is unconsumed, so intake sees it
    assert tail == ""

    built: list[str] = []
    poll = manifest_intake(
        manifest,
        defaults={},
        build=lambda opts: (built.append(opts["source"]), _item(opts["source"], {}))[1],
        consumed_lines=cursor,
    )
    assert built == [] and len(poll().items) == 1
    assert built == ["b.wav"]


def test_a_row_appended_onto_an_unterminated_last_line_is_picked_up(tmp_path) -> None:
    """Audit O-17: the startup snapshot consumed a last line with no newline;
    `Add-Content` (the manual's own example) or a bare `write(row + "\\n")`
    then glued the next row onto it, `{...}{...}`, on a line already counted
    -- and the row was silently never run."""

    manifest = tmp_path / "m.jsonl"
    manifest.write_text('{"source": "a.wav"}', encoding="utf-8")
    rows, cursor, tail = manifest_snapshot(manifest)
    assert [r["source"] for r in rows] == ["a.wav"] and cursor == 1
    built: list[str] = []
    poll = manifest_intake(
        manifest,
        defaults={},
        build=lambda opts: (built.append(opts["source"]), _item(opts["source"], {}))[1],
        consumed_lines=cursor,
        consumed_tail=tail,
    )
    assert poll().settled and built == []  # the ordinary shape of a manifest

    with manifest.open("a", encoding="utf-8") as fh:
        fh.write('{"source": "b.wa')
    assert not poll().settled and built == []  # growing: a row mid-write

    with manifest.open("a", encoding="utf-8") as fh:
        fh.write('v"}\n{"source": "c.wav"}\n')
    fresh = poll()
    assert built == ["b.wav", "c.wav"] and fresh.settled
    assert poll().items == ()


def test_a_manifest_row_with_line_separators_is_one_row(tmp_path) -> None:
    """`ensure_ascii=False` leaves U+2028 as it is and `splitlines()` cut
    there: the startup parse refused the manifest, the intake skipped the row."""

    row = json.dumps({"source": "a.wav", "task_summary": "x\u2028y\x85z"}, ensure_ascii=False)
    manifest = tmp_path / "m.jsonl"
    manifest.write_text(row + "\n", encoding="utf-8")
    rows, cursor, _ = manifest_snapshot(manifest)
    assert rows[0]["task_summary"] == "x\u2028y\x85z" and cursor == 1
    built: list[str] = []
    poll = manifest_intake(
        manifest,
        defaults={},
        build=lambda opts: (built.append(opts["task_summary"]), _item(opts["source"], {}))[1],
        consumed_lines=cursor,
    )
    with manifest.open("a", encoding="utf-8") as fh:
        fh.write(row + "\n")
    assert poll().settled and built == ["x\u2028y\x85z"]


def test_a_half_written_tail_keeps_a_drained_batch_open(tmp_path) -> None:
    """Reviewer 2026-08-30 P1-2: the last known item finished while a row was
    still being written. An unterminated tail is not "nothing new" -- the batch
    must wait for the newline and run that row, as the docs promise."""

    manifest = tmp_path / "m.jsonl"
    manifest.write_text('{"source": "a.wav"}\n{"source": "b.wav"}', encoding="utf-8")
    ran: list[str] = []
    polls = {"n": 0}

    inner = manifest_intake(
        manifest,
        defaults={},
        build=lambda opts: _item(
            opts["source"], {"llm": lambda p, s=opts["source"]: (ran.append(s), p)[1]}
        ),
        consumed_lines=1,  # only the first row was in the startup snapshot
    )

    def intake():
        polls["n"] += 1
        poll = inner()
        if polls["n"] == 1:
            # the writer finishes the row only after the batch has drained
            with manifest.open("a", encoding="utf-8") as fh:
                fh.write("\n")
        return poll

    results = run_batch(
        [_item("a.wav", {"llm": lambda p: (ran.append("a.wav"), p)[1]})],
        intake=intake,
        intake_poll_seconds=0.5,
    )
    assert ran == ["a.wav", "b.wav"]
    assert [r.status for r in results] == ["done", "done"]


def test_a_torn_multibyte_read_is_not_taken_as_an_empty_manifest(tmp_path) -> None:
    """A poll landing mid-write of a CJK source path raises UnicodeDecodeError;
    unsettled, never 'nothing new' (which would end the batch)."""

    manifest = tmp_path / "m.jsonl"
    manifest.write_bytes(b'{"source": "a.wav"}\n{"source": "\xe4\xb8')
    poll = manifest_intake(
        manifest, defaults={}, build=lambda opts: _item(opts["source"], {}), consumed_lines=1
    )
    result = poll()
    assert result.items == ()
    assert not result.settled and "UnicodeDecodeError" in result.reason


def test_the_cli_help_cannot_drift_from_the_defaults(monkeypatch) -> None:
    """Reviewer 2026-08-30 P2: the runner description hardcoded llm(1) after
    the default became 2. Defaults and the text that names them must agree."""

    import argparse

    from finesub.pipeline import DEFAULT_WORKERS, parse_args

    captured: dict = {}

    def capture(self, *args, **kwargs):
        captured["parser"] = self
        raise SystemExit(0)  # stop before it reads the real argv

    monkeypatch.setattr(argparse.ArgumentParser, "parse_args", capture)
    with pytest.raises(SystemExit):
        parse_args()
    parser = captured["parser"]
    parser_defaults = {action.dest: action.default for action in parser._actions}
    # The runner's own knobs: these have no backend to defer to, so the CLI is
    # where their default lives and the description must agree with it.
    assert parser_defaults["max_parallel_tasks"] == DEFAULT_WORKERS["llm"]
    assert parser_defaults["download_workers"] == DEFAULT_WORKERS["download"]
    # `--llm-parallel-windows` is NOT one of them: it is a `run_pipeline`
    # parameter, so the CLI says nothing and the signature answers. Asserting
    # a value here again would put the copy back (see test_option_defaults).
    assert parser_defaults["llm_parallel_windows"] is None
    assert f"llm({DEFAULT_WORKERS['llm']})" in parser.description
    assert f"download({DEFAULT_WORKERS['download']})" in parser.description


def test_one_source_goes_through_the_same_runner(tmp_path, monkeypatch) -> None:
    """The unification (owner 2026-08-30): N=1 is not a second code path. It
    reaches `run_batch` like any other run -- one worker per bin, no status log
    unless asked -- and only its presentation differs."""

    clip = tmp_path / "clip.wav"
    clip.write_bytes(b"")
    seen: dict = {}

    def fake_run_batch(items, **kwargs):
        seen["items"] = items
        seen["kwargs"] = kwargs
        return [ItemResult(label=items[0].label, status="done")]

    monkeypatch.setattr(pipeline, "run_batch", fake_run_batch)
    monkeypatch.setattr(sys, "argv", ["finesub", str(clip)])
    assert pipeline.main() == 0

    assert len(seen["items"]) == 1
    assert seen["kwargs"]["workers"] == {"download": 1, "asr": 1, "llm": 1}
    assert seen["kwargs"]["status_path"] is None  # nobody to read it
    # The foreground presentation rides in as hooks, not as a mode flag.
    assert callable(seen["kwargs"]["item_reporter"])
    assert callable(seen["kwargs"]["on_item_error"])


def test_several_sources_get_the_runner_defaults_and_a_status_log(tmp_path, monkeypatch) -> None:
    a, b = tmp_path / "a.wav", tmp_path / "b.wav"
    a.write_bytes(b"")
    b.write_bytes(b"")
    seen: dict = {}

    def fake_run_batch(items, **kwargs):
        seen["items"] = items
        seen["kwargs"] = kwargs
        return [ItemResult(label=item.label, status="done") for item in items]

    monkeypatch.setattr(pipeline, "run_batch", fake_run_batch)
    monkeypatch.setattr(sys, "argv", ["finesub", str(a), str(b), "--batch-id", "x"])
    assert pipeline.main() == 0

    assert [item.label for item in seen["items"]] == ["a.wav", "b.wav"]
    assert seen["kwargs"]["workers"]["llm"] == pipeline.DEFAULT_WORKERS["llm"]
    assert seen["kwargs"]["status_path"].parts[-2:] == ("x", "batch-status.jsonl")
    # A batch keeps the runner's shared-terminal failure lines, but every item
    # gets its own run log -- it is the run nobody watched line by line.
    assert "on_item_error" not in seen["kwargs"]
    assert callable(seen["kwargs"]["item_reporter"])


def test_a_name_cannot_serve_several_sources(tmp_path, monkeypatch, capsys) -> None:
    a, b = tmp_path / "a.wav", tmp_path / "b.wav"
    a.write_bytes(b"")
    b.write_bytes(b"")
    monkeypatch.setattr(sys, "argv", ["finesub", str(a), str(b), "--name", "one"])
    assert pipeline.main() == 2
    assert "cannot serve several sources" in capsys.readouterr().err


def test_an_asr_option_is_settable_per_row(tmp_path, monkeypatch) -> None:
    """The row whitelist is derived from `run_pipeline`, so options nobody
    remembered to copy into a second parser (--qwen-verify, --word,
    --lang-redecode, --split-length-scale, --vad-silero-assist) are reachable
    per item for the first time."""

    source = tmp_path / "a.wav"
    source.write_bytes(b"")
    calls: list[dict] = []
    monkeypatch.setattr(
        pipeline, "run_pipeline", lambda *args, **kwargs: calls.append(kwargs)
    )
    for key in ("qwen_verify", "word", "lang_redecode", "vad_silero_assist"):
        assert key in pipeline.ALLOWED_ITEM_KEYS

    item = build_item({"source": str(source), "qwen_verify": "on", "word": True})
    item.stages["asr"](item.payload)
    assert calls[0]["qwen_verify"] == "on" and calls[0]["word"] is True


def test_an_option_a_row_leaves_out_falls_back_to_run_pipeline_itself(tmp_path, monkeypatch) -> None:
    """Pass-through, not a restatement: the item builder used to carry its own
    copy of every default, which is how one option came to have three."""

    source = tmp_path / "a.wav"
    source.write_bytes(b"")
    calls: list[dict] = []
    monkeypatch.setattr(
        pipeline, "run_pipeline", lambda *args, **kwargs: calls.append(kwargs)
    )
    item = build_item({"source": str(source)})
    item.stages["asr"](item.payload)
    assert "llm_parallel_windows" not in calls[0]
    assert "llm_retrieval" not in calls[0]


def test_two_sources_that_would_write_the_same_output_are_refused(tmp_path, monkeypatch, capsys) -> None:
    """Same stem, different directories: both derive out/a/a.srt. The first
    item's artifacts would then look like the second's finished work (stages
    skip on existence), so the second would report success holding the first's
    subtitles (reviewer 2026-08-30 P1)."""

    for directory in ("one", "two"):
        (tmp_path / directory).mkdir()
        (tmp_path / directory / "a.wav").write_bytes(b"")
    monkeypatch.setattr(
        sys, "argv", ["finesub", str(tmp_path / "one" / "a.wav"), str(tmp_path / "two" / "a.wav")]
    )
    assert pipeline.main() == 2
    assert "would both write" in capsys.readouterr().err


def test_the_same_source_listed_twice_is_refused(tmp_path, monkeypatch, capsys) -> None:
    source = tmp_path / "a.wav"
    source.write_bytes(b"")
    monkeypatch.setattr(sys, "argv", ["finesub", str(source), str(source)])
    assert pipeline.main() == 2
    assert "listed twice" in capsys.readouterr().err


def test_an_option_that_names_one_run_is_refused_for_several_sources(tmp_path, monkeypatch, capsys) -> None:
    """`-o` used to be copied into every item as a default; with several
    sources it must be a manifest-row key, not an invocation-wide one."""

    a, b = tmp_path / "a.wav", tmp_path / "b.wav"
    a.write_bytes(b"")
    b.write_bytes(b"")
    monkeypatch.setattr(
        sys, "argv", ["finesub", str(a), str(b), "-o", str(tmp_path / "one.srt")]
    )
    assert pipeline.main() == 2
    err = capsys.readouterr().err
    assert "--output" in err and "per manifest row" in err

    # ...while one source keeps it, and a row may always carry its own.
    monkeypatch.setattr(sys, "argv", ["finesub", str(a), "-o", str(tmp_path / "one.srt")])
    args = pipeline.parse_args()
    assert pipeline._defaults_from_args(args, single=True)["output"] == str(tmp_path / "one.srt")
    assert "output" not in pipeline._defaults_from_args(args, single=False)


def test_the_environment_log_level_still_reaches_a_run(tmp_path, monkeypatch) -> None:
    """FINESUB_LOG_LEVEL only applies when nobody named a level, so resolving
    `args.log_level or "normal"` early silently disabled it (reviewer P2)."""

    clip = tmp_path / "clip.wav"
    clip.write_bytes(b"")
    seen: list[str] = []
    monkeypatch.setattr(pipeline, "run_batch", lambda items, **kw: [ItemResult(label="x", status="done")])
    monkeypatch.setenv("FINESUB_LOG_LEVEL", "verbose")

    real = pipeline.terminal_reporter
    monkeypatch.setattr(
        pipeline,
        "terminal_reporter",
        lambda **kwargs: (seen.append(kwargs.get("level")), real(**kwargs))[1],
    )
    monkeypatch.setattr(sys, "argv", ["finesub", str(clip)])
    assert pipeline.main() == 0
    assert seen == ["verbose"]


def test_the_llm_cost_key_reads_the_item_s_own_stable_json(tmp_path, monkeypatch) -> None:
    """LPT sorts on segment count. Deriving the path from the SRT alone made a
    custom --output look in out/<stem>/ (wrong file) and an item with no
    explicit output score 0, dropping the whole batch back to arrival order."""

    import json as _json

    source = tmp_path / "a.wav"
    source.write_bytes(b"")
    custom = tmp_path / "elsewhere" / "z.srt"
    custom.parent.mkdir()
    (custom.parent / "z-stable.json").write_text(
        _json.dumps({"segments": [{}, {}, {}]}), encoding="utf-8"
    )
    item = build_item({"source": str(source), "output": str(custom), "stage": "final-srt"})
    assert item.llm_cost({"audio": source, "output": str(custom)}) == 3.0

    # ...and with no explicit output, the run's own default location.
    default_stable = Path("out") / "a" / "a-stable.json"
    monkeypatch.chdir(tmp_path)
    default_stable.parent.mkdir(parents=True)
    default_stable.write_text(_json.dumps({"segments": [{}, {}]}), encoding="utf-8")
    plain = build_item({"source": str(source), "stage": "final-srt"})
    assert plain.llm_cost({"audio": source, "output": None}) == 2.0


def test_an_appended_row_goes_through_the_same_claims_book(tmp_path) -> None:
    """Rows appended mid-run build their items straight from the intake, which
    used to bypass the startup-only collision check entirely: appending the
    source that is already running would silently reuse its artifacts
    (reviewer 2026-08-30 P1)."""

    from finesub.pipeline import OutputClaims

    source = tmp_path / "a.wav"
    source.write_bytes(b"")
    manifest = tmp_path / "m.jsonl"
    manifest.write_text("", encoding="utf-8")
    claims = OutputClaims()
    build_item({"source": str(source)}, claims=claims)  # the running item

    built: list[str] = []
    poll = manifest_intake(
        manifest,
        defaults={},
        build=lambda opts: (built.append(opts["source"]), build_item(opts, claims=claims))[1],
        consumed_lines=0,
    )
    with manifest.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps({"source": str(source)}) + "\n")
        fh.write(json.dumps({"source": str(tmp_path / "b.wav")}) + "\n")
    (tmp_path / "b.wav").write_bytes(b"")

    fresh = poll()
    # the duplicate was refused with a warning, the new one joined
    assert [item.label for item in fresh.items] == ["b.wav"]


def test_two_rows_sharing_one_artifact_dir_are_refused(tmp_path) -> None:
    """Different SRTs, one LLM artifact directory: two tasks would write one
    plan, one exchange log and one resume ledger."""

    from finesub.pipeline import OutputClaims

    a, b = tmp_path / "a.wav", tmp_path / "b.wav"
    a.write_bytes(b"")
    b.write_bytes(b"")
    shared = str(tmp_path / "artifacts")
    claims = OutputClaims()
    build_item({"source": str(a), "task_artifact_dir": shared}, claims=claims)
    with pytest.raises(ValueError, match="would both write"):
        build_item({"source": str(b), "task_artifact_dir": shared}, claims=claims)


def test_output_paths_are_compared_case_insensitively_on_windows(tmp_path) -> None:
    from finesub.pipeline import OutputClaims

    a, b = tmp_path / "a.wav", tmp_path / "b.wav"
    a.write_bytes(b"")
    b.write_bytes(b"")
    claims = OutputClaims()
    build_item({"source": str(a), "output": str(tmp_path / "OUT" / "x.srt")}, claims=claims)
    if os.path.normcase("A") == "a":  # Windows / case-insensitive filesystems
        with pytest.raises(ValueError, match="would both write"):
            build_item({"source": str(b), "output": str(tmp_path / "out" / "x.srt")}, claims=claims)


def test_a_url_claims_its_destination_once_the_download_resolves_it(tmp_path, monkeypatch) -> None:
    """Two spellings of one video collide only after the id is resolved, so
    that claim is made in the download stage -- failing that item alone."""

    from finesub.stages import PipelinePaths
    from finesub.pipeline import OutputClaims

    srt = tmp_path / "out" / "vid" / "vid.srt"
    paths = PipelinePaths(
        vocal_audio=srt.with_name("vid-vocal.ogg"),
        vad_json=srt.with_name("vid-vad.json"),
        vad_energy_npz=srt.with_name("vid-vad.npz"),
        aligned_json=srt.with_name("vid-aligned.json"),
        stable_json=srt.with_name("vid-stable.json"),
        diar_json=srt.with_name("vid-diar.json"),
        diar_rows_json=srt.with_name("vid-diar-rows.json"),
        speaker_judge_json=srt.with_name("vid-speaker-judge.json"),
        raw_srt=srt.with_name("vid-raw.srt"),
        translated_srt=srt.with_name("vid-translated.srt"),
        final_srt=srt,
        task_artifact_dir=srt.with_name("vid.llm-artifacts"),
        metadata_json=srt.with_name("vid-metadata.json"),
        cloud_dir=srt.with_name("vid-cloud"),
        moss_diar_json=srt.with_name("vid-moss-diar.json"),
    )
    monkeypatch.setattr(
        pipeline,
        "prepare_url_input",
        lambda source, *, on_destination=None, **kwargs: (
            (on_destination or (lambda _paths: None))(paths)
            or (tmp_path / "vid.ogg", paths, "")
        ),
    )
    claims = OutputClaims()
    first = build_item({"source": "https://example.test/v?a=1"}, claims=claims)
    second = build_item({"source": "https://example.test/v"}, claims=claims)
    first.stages["download"](None)  # resolves and claims
    with pytest.raises(ValueError, match="would both write"):
        second.stages["download"](None)


def test_a_url_destination_is_claimed_before_anything_is_downloaded(
    tmp_path, monkeypatch
) -> None:
    """Two download workers would otherwise run yt-dlp into one `out/<id>/` at
    once, and the loser's claim failed only after both had written there."""

    from finesub.media import source as media_source
    from finesub.pipeline import OutputClaims

    monkeypatch.setattr(media_source, "resolve_video_id", lambda url, data_dir: "vid")
    monkeypatch.setattr("finesub.paths.resolve_reference_data_root", lambda: tmp_path)
    downloads: list[str] = []

    def download_video(url, data_dir, *, video_id, target_dir):
        downloads.append(url)
        video = Path(target_dir) / f"{video_id}.mp4"
        return video_id, video

    monkeypatch.setattr(media_source, "download_video", download_video)
    monkeypatch.chdir(tmp_path)
    claims = OutputClaims()
    first = build_item({"source": "https://example.test/v?a=1"}, claims=claims)
    second = build_item({"source": "https://example.test/v"}, claims=claims)
    first.stages["download"](None)
    with pytest.raises(ValueError, match="would both write"):
        second.stages["download"](None)

    assert downloads == ["https://example.test/v?a=1"]


def test_a_downloaded_video_is_the_items_source_not_its_llm_video(tmp_path, monkeypatch) -> None:
    """The run decides from the media switch whether the LLM sees the video
    (`stages.resolve_llm_media_for_source`); a text item failed when the
    download stage named it `--llm-video` (issue #18)."""

    from finesub.media import source as media_source

    monkeypatch.setattr(media_source, "resolve_video_id", lambda url, data_dir: "vid")
    monkeypatch.setattr("finesub.paths.resolve_reference_data_root", lambda: tmp_path)
    monkeypatch.setattr(
        media_source,
        "download_video",
        lambda url, data_dir, *, video_id, target_dir: (video_id, Path(target_dir) / f"{video_id}.mp4"),
    )
    monkeypatch.chdir(tmp_path)
    item = build_item({"source": "https://example.test/v", "stage": "final-srt", "llm_media": "text"})

    payload = item.stages["download"](None)

    assert payload["audio"].name == "vid.mp4"
    assert payload["llm_video"] is None


def test_a_batch_url_downloaded_as_audio_fails_a_video_item_before_asr(tmp_path, monkeypatch) -> None:
    """As a single run does: the download stage fails it, rather than the LLM half downgrading to audio after
    separation and ASR have run (they would have taken it as a local audio file)."""

    from finesub.media import source as media_source

    monkeypatch.setattr(media_source, "resolve_video_id", lambda url, data_dir: "vid")
    monkeypatch.setattr("finesub.paths.resolve_reference_data_root", lambda: tmp_path)
    monkeypatch.setattr(
        media_source,
        "download_audio",
        lambda url, data_dir, *, video_id, target_dir: (video_id, Path(target_dir) / f"{video_id}.ogg"),
    )
    monkeypatch.chdir(tmp_path)
    opts = {"source": "https://example.test/v", "llm_media": "video", "download_video_source": False}

    with pytest.raises(ValueError, match="downloaded as audio only"):
        build_item({**opts, "stage": "final-srt"}).stages["download"](None)
    # An item that stops before the LLM stages never needs the picture.
    assert build_item({**opts, "stage": "raw-srt"}).stages["download"](None)["audio"].name == "vid.ogg"


def test_an_item_no_bound_model_can_hear_is_refused_when_built(tmp_path, text_only_model) -> None:
    """Before its ASR half, which stops at raw-srt and would only leave the refusal to the LLM half."""
    source = tmp_path / "talk.wav"
    source.write_bytes(b"fake")
    opts = {"source": str(source), "output": str(tmp_path / "out" / "talk.srt"), "stage": "final-srt"}

    with pytest.raises(ValueError, match="--llm-media text"):
        build_item(opts)  # `audio` is the default
    with pytest.raises(ValueError, match="--llm-media text"):
        build_item({**opts, "llm_media": "video"})  # an audio source: `video` runs as `audio`
    build_item({**opts, "llm_media": "text"})
    build_item({**opts, "stage": "raw-srt"})


@pytest.mark.parametrize("stage, made, refused", [
    ("final-srt", "talk.srt", False),
    ("final-srt", "talk-translated.srt", False),  # only the postprocess tail is left
    ("translated-srt", "talk-translated.srt", False),
    ("translated-srt", "talk.srt", True),
])
def test_a_finished_item_is_not_refused_for_its_model(tmp_path, text_only_model, stage, made, refused) -> None:
    source, out = tmp_path / "talk.wav", tmp_path / "out"
    source.write_bytes(b"fake")
    out.mkdir()
    (out / made).write_text("done", encoding="utf-8")
    opts = {"source": str(source), "output": str(out / "talk.srt"), "stage": stage}
    if refused:
        with pytest.raises(ValueError, match="--llm-media text"):
            build_item(opts)
    else:
        build_item(opts)


def test_a_link_to_a_finished_source_is_not_refused_for_its_model(tmp_path, monkeypatch, text_only_model) -> None:
    """`run_pipeline` names the products after the link's target, so the check looks there too."""
    monkeypatch.chdir(tmp_path)
    link, target = tmp_path / "link.wav", tmp_path / "talk.wav"
    link.write_bytes(b"fake")
    real = Path.resolve  # patched: making a real link needs a privilege on Windows
    monkeypatch.setattr(Path, "resolve", lambda self, strict=False: target if self.name == link.name
                        else real(self, strict))
    opts = {"source": str(link), "stage": "final-srt"}
    with pytest.raises(ValueError, match="link.wav: .*"):
        build_item(opts)
    done = tmp_path / "out" / "talk" / "talk.srt"
    done.parent.mkdir(parents=True)
    done.write_text("done", encoding="utf-8")
    build_item(opts)


def test_a_url_no_bound_model_can_hear_is_refused_before_the_download(tmp_path, monkeypatch, text_only_model) -> None:
    from finesub.media import source as media_source

    monkeypatch.setattr(media_source, "resolve_video_id", lambda url, data_dir: "vid")
    monkeypatch.setattr("finesub.paths.resolve_reference_data_root", lambda: tmp_path)
    downloads: list[str] = []
    monkeypatch.setattr(media_source, "download_video", lambda url, *args, **kwargs: downloads.append(url))
    monkeypatch.chdir(tmp_path)

    item = build_item({"source": "https://example.test/v", "stage": "final-srt"})
    with pytest.raises(ValueError, match="--llm-media text"):
        item.stages["download"](None)
    assert downloads == []


@pytest.mark.parametrize("options, refused", [
    ({}, "--llm-media text"),  # `audio` is the default
    ({"llm_media": "text"}, ""),
    ({"llm_media": "text", "diarize": "judge-audio", "llm_difficulty": "quality"}, "--diarize judge-text"),
    ({"llm_media": "text", "diarize": "judge-text", "llm_difficulty": "quality"}, ""),
    # Folded into the windows, which read text here: no call hears anything.
    ({"llm_media": "text", "diarize": "judge-audio", "llm_difficulty": "intermediate"}, ""),
    ({"stage": "raw-srt"}, ""),
])
def test_media_for_a_codex_nobody_logged_into_is_refused_before_asr(
    tmp_path, monkeypatch, codex_without_login, options, refused
) -> None:
    from finesub import stages
    from finesub.llm.agent import codex_login

    source, out = tmp_path / "talk.wav", tmp_path / "out" / "talk.srt"
    source.write_bytes(b"fake")
    opts = {"source": str(source), "output": str(out), "stage": "final-srt", **options}
    if not refused:
        build_item(opts)
        return
    with pytest.raises(ValueError, match=refused) as excinfo:
        build_item(opts)
    assert codex_login.login_command() in str(excinfo.value)
    monkeypatch.setattr(stages, "_run_vocal_stage", lambda *args, **kwargs: pytest.fail("separation ran"))
    with pytest.raises(ValueError, match=refused):
        stages.run_pipeline(source, output_path=out, **{k: v for k, v in opts.items() if k not in ("source", "output")})


def test_run_pipeline_itself_refuses_before_separation(tmp_path, monkeypatch, text_only_model) -> None:
    from finesub import stages

    source = tmp_path / "talk.wav"
    source.write_bytes(b"fake")
    monkeypatch.setattr(stages, "_run_vocal_stage", lambda *args, **kwargs: pytest.fail("separation ran"))
    with pytest.raises(ValueError, match="--llm-media text"):
        stages.run_pipeline(source, output_path=tmp_path / "out" / "talk.srt", stage="final-srt")


def test_a_batch_wide_task_summary_is_still_inherited(tmp_path, monkeypatch) -> None:
    """It is prompt context, not a write location (reviewer 2026-08-30 P2)."""

    a, b = tmp_path / "a.wav", tmp_path / "b.wav"
    a.write_bytes(b"")
    b.write_bytes(b"")
    monkeypatch.setattr(
        sys, "argv", ["finesub", str(a), str(b), "--task-summary", "同一批参考素材"]
    )
    args = pipeline.parse_args()
    assert pipeline._defaults_from_args(args, single=False)["task_summary"] == "同一批参考素材"


def test_every_item_of_a_batch_gets_its_own_run_log(tmp_path, monkeypatch) -> None:
    """`FileReporter` used to be single-source-only; `item_reporter` made that a
    product call rather than a structural one (docs/reporting.md §5.2)."""

    logs = tmp_path / "logs"
    monkeypatch.setattr(pipeline, "resolve_logs_dir", lambda: logs)
    a, b = tmp_path / "a.wav", tmp_path / "b.wav"
    a.write_bytes(b"")
    b.write_bytes(b"")

    def fake_run_batch(items, **kwargs):
        for item in items:  # one line each, as a stage would
            kwargs["item_reporter"](item.label).warning("x", "hello")
        return [ItemResult(label=item.label, status="done") for item in items]

    monkeypatch.setattr(pipeline, "run_batch", fake_run_batch)
    monkeypatch.setattr(sys, "argv", ["finesub", str(a), str(b)])
    assert pipeline.main() == 0

    written = sorted(path.name for path in logs.glob("*.log"))
    assert len(written) == 2 and any("a" in name for name in written)
    assert all("hello" in path.read_text(encoding="utf-8") for path in logs.glob("*.log"))


def test_a_long_batch_keeps_the_logs_of_its_own_first_items(tmp_path, monkeypatch) -> None:
    # Audit O-6: every log open used to prune to the newest hundred, so past
    # item 100 a batch deleted the logs of its own finished items (POSIX
    # unlinks an open file; its content is gone once it closes).
    from finesub_bootstrap import logs as log_rules

    logs = tmp_path / "logs"
    logs.mkdir()
    monkeypatch.setattr(pipeline, "resolve_logs_dir", lambda: logs)
    original_prune = log_rules.prune
    prunes: list[Path] = []

    def prune(directory):
        prunes.append(directory)
        original_prune(directory, keep=2)

    monkeypatch.setattr(log_rules, "prune", prune)
    old = logs / "run-old.log"
    old.write_text("", encoding="utf-8")
    os.utime(old, (1, 1))
    for name in ("run-older-2.log", "run-older-3.log"):
        (logs / name).write_text("", encoding="utf-8")
    sources = [tmp_path / f"s{index}.wav" for index in range(4)]
    for source in sources:
        source.write_bytes(b"")

    def fake_run_batch(items, **kwargs):
        for item in items:
            kwargs["item_reporter"](item.label).warning("x", "hello")
        return [ItemResult(label=item.label, status="done") for item in items]

    monkeypatch.setattr(pipeline, "run_batch", fake_run_batch)
    monkeypatch.setattr(sys, "argv", ["finesub", *map(str, sources)])
    assert pipeline.main() == 0

    # Pruned once, before the batch: the oldest earlier log went, all four of
    # this batch's logs stayed. (On Windows an open log cannot be unlinked, so
    # the count of prunes is what fails there.)
    assert prunes == [logs]
    assert not old.exists()
    assert len([path for path in logs.glob("run-*.log") if "older" not in path.name]) == 4


def test_a_rejected_appended_row_does_not_poison_the_book(tmp_path) -> None:
    """A row that fails to build must leave nothing claimed, or the corrected
    row the user appends next is refused as a duplicate and the only way out is
    restarting the batch (reviewer 2026-08-31 P1)."""

    from finesub.pipeline import OutputClaims

    source = tmp_path / "a.wav"
    source.write_bytes(b"")
    claims = OutputClaims()

    with pytest.raises(ValueError, match="unknown stage"):
        build_item({"source": str(source), "stage": "typo-srt"}, claims=claims)
    # ...and the missing-file case, which fails after the claim is taken.
    with pytest.raises(FileNotFoundError):
        build_item({"source": str(tmp_path / "later.wav")}, claims=claims)

    # The corrected rows go through.
    assert build_item({"source": str(source), "stage": "raw-srt"}, claims=claims)
    (tmp_path / "later.wav").write_bytes(b"")
    assert build_item({"source": str(tmp_path / "later.wav")}, claims=claims)


def test_two_items_with_one_basename_get_two_labels_and_two_logs(tmp_path, monkeypatch) -> None:
    """Legal as long as the outputs differ -- but the label prefixes the item's
    terminal lines and names its run log, so it has to tell them apart."""

    from finesub.pipeline import OutputClaims

    for directory in ("one", "two"):
        (tmp_path / directory).mkdir()
        (tmp_path / directory / "a.wav").write_bytes(b"")
    claims = OutputClaims()
    first = build_item(
        {"source": str(tmp_path / "one" / "a.wav"), "output": str(tmp_path / "1.srt")},
        claims=claims,
    )
    second = build_item(
        {"source": str(tmp_path / "two" / "a.wav"), "output": str(tmp_path / "2.srt")},
        claims=claims,
    )
    assert first.label != second.label
    assert first.label == "a.wav" and second.label == "two/a.wav"

    logs = tmp_path / "logs"
    monkeypatch.setattr(pipeline, "resolve_logs_dir", lambda: logs)
    with pipeline._batch_item_reporters("normal") as make:
        make(first.label).warning("x", "first")
        make(second.label).warning("x", "second")
    bodies = [path.read_text(encoding="utf-8") for path in logs.glob("*.log")]
    assert len(bodies) == 2
    assert any("first" in body and "second" not in body for body in bodies)


def _drain(path, timeout=10.0):
    end = time.time() + timeout
    while time.time() < end:
        if path.exists():
            return True
        time.sleep(0.02)
    return False


def test_a_control_action_reorders_what_has_not_started(tmp_path) -> None:
    """End to end through the runner: the queued item named by a control line
    goes next, and one already under way is left alone."""

    started: list[str] = []
    release = threading.Event()
    seen_first = threading.Event()

    def slow(payload):
        started.append(payload)
        seen_first.set()
        release.wait(10)
        return payload

    def quick(payload):
        started.append(payload)
        return payload

    items = [_item("first", {"asr": slow})]
    items += [_item(name, {"asr": quick}) for name in ("plain1", "plain2", "urgent")]
    polls = {"n": 0}

    def intake():
        # Only act once the batch is genuinely in flight, so the action lands
        # while the others are still queued -- otherwise this races the work.
        seen_first.wait(10)
        polls["n"] += 1
        if polls["n"] == 1:
            return IntakePoll(actions=({"item": "urgent", "priority": 9},))
        release.set()
        return IntakePoll()

    run_batch(items, workers={"download": 1}, intake=intake, intake_poll_seconds=0.2)
    assert started[0] == "first"
    assert started[1] == "urgent", started


def test_dropping_an_item_that_has_not_started(tmp_path) -> None:
    ran: list[str] = []
    release = threading.Event()
    seen_first = threading.Event()
    polls = {"n": 0}

    def stage(name):
        def run(payload):
            ran.append(name)
            if name == "a":
                seen_first.set()
                release.wait(10)
            return payload

        return run

    def intake():
        seen_first.wait(10)
        polls["n"] += 1
        if polls["n"] == 1:
            return IntakePoll(actions=({"item": "b", "drop": True},))
        release.set()
        return IntakePoll()

    items = [_item(name, {"llm": stage(name)}) for name in ("a", "b", "c")]
    results = run_batch(
        items, workers={"llm": 1}, intake=intake, intake_poll_seconds=0.2
    )
    assert "b" not in ran
    assert [r.status for r in results] == ["done", "skipped", "done"]


def _registry(tmp_path, monkeypatch):
    logs = tmp_path / "data" / "logs"
    logs.mkdir(parents=True)
    monkeypatch.setattr(pipeline, "resolve_logs_dir", lambda: logs)
    return logs.parent / "batches.json"


def test_a_resume_cannot_fork_the_batch_under_a_new_id(tmp_path, monkeypatch, capsys) -> None:
    """Two resumes under different `--batch-id`s would both pass the liveness
    check -- each holding only its own new directory's lock -- and drive two
    sets of workers over one set of outputs."""

    _registry(tmp_path, monkeypatch)
    monkeypatch.setattr(sys, "argv", ["finesub", "--resume-batch", "--batch-id", "fork"])
    assert pipeline.main() == 2
    assert "would fork it" in capsys.readouterr().err


def test_one_source_is_not_offered_a_control_channel_nobody_polls(
    tmp_path, monkeypatch, capsys
) -> None:
    """`_run_single` keeps the terminal for its one item and takes no intake,
    so the batch form's invitation to append instructions would have named a
    file that is never read."""

    source = tmp_path / "a.wav"
    source.write_bytes(b"")
    monkeypatch.setattr(pipeline, "DEFAULT_BATCH_ROOT", tmp_path / "batch")
    monkeypatch.setattr(sys, "argv", ["finesub", str(source), "--batch-id", "solo"])
    monkeypatch.setattr(
        pipeline,
        "run_batch",
        lambda items, **kwargs: [ItemResult(label=item.label, status="done") for item in items],
    )

    assert pipeline.main() == 0
    out = capsys.readouterr().out
    assert "queue ->" in out  # the view is still a record of the run
    assert "control.jsonl" not in out
    assert not (tmp_path / "batch" / "solo" / ".control-cursor").exists()


def _resumable_queue(tmp_path, monkeypatch, batch_id: str, rows: list[dict]):
    """A published queue for `batch_id`, registered as unfinished."""

    from finesub.batch_state import QUEUE_VIEW_FILENAME

    _registry(tmp_path, monkeypatch)
    queue = tmp_path / "batch" / batch_id / QUEUE_VIEW_FILENAME
    queue.parent.mkdir(parents=True)
    queue.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )
    pipeline.record_batch(batch_id, queue, state="unfinished", items=len(rows))
    monkeypatch.setattr(pipeline, "DEFAULT_BATCH_ROOT", tmp_path / "batch")
    return queue


def test_a_flag_typed_on_the_resume_beats_what_the_batch_recorded(
    tmp_path, monkeypatch, capsys
) -> None:
    """A resumed row is a record the runner made, not a file the user wrote:
    a batch that recorded `device: cuda` is otherwise unresumable on a machine
    that lost its GPU, however loudly the user asks."""

    source = tmp_path / "a.wav"
    source.write_bytes(b"")
    _resumable_queue(
        tmp_path,
        monkeypatch,
        "b5",
        [{"source": str(source), "device": "cuda", "language": "ja", "_state": "queued"}],
    )

    seen: dict = {}

    def fake_run_batch(items, **kwargs):
        seen["rows"] = [dict(item.row or {}) for item in items]
        return [ItemResult(label=item.label, status="done") for item in items]

    monkeypatch.setattr(pipeline, "run_batch", fake_run_batch)
    monkeypatch.setattr(sys, "argv", ["finesub", "--resume-batch", "--device", "cpu"])
    assert pipeline.main() == 0
    assert seen["rows"][0]["device"] == "cpu"  # typed now
    assert seen["rows"][0]["language"] == "ja"  # not typed now: as recorded
    assert "device taken from this command line" in capsys.readouterr().out


def test_extending_the_stage_on_a_resume_says_what_it_revives(
    tmp_path, monkeypatch, capsys
) -> None:
    """Past raw-srt the new work spends LLM quota, and it lands on items that
    were already finished. Never silently."""

    done, pending = tmp_path / "done.wav", tmp_path / "pending.wav"
    done.write_bytes(b"")
    pending.write_bytes(b"")
    _resumable_queue(
        tmp_path,
        monkeypatch,
        "b7",
        [
            {"source": str(done), "stage": "raw-srt", "_state": "done"},
            {"source": str(pending), "stage": "raw-srt", "_state": "queued"},
        ],
    )
    monkeypatch.setattr(
        pipeline,
        "run_batch",
        lambda items, **kwargs: [ItemResult(label=item.label, status="done") for item in items],
    )
    monkeypatch.setattr(
        sys, "argv", ["finesub", "--resume-batch", "--stage", "final-srt"]
    )
    assert pipeline.main() == 0
    out = capsys.readouterr().out
    assert "1 finished item(s) now go on to final-srt" in out


def test_a_manifest_row_still_beats_the_command_line(tmp_path) -> None:
    """The resume rule does not leak into the manifest contract."""

    row = {"source": "a.wav", "language": "ja"}
    assert merge_item_options(row, {"language": "en"})["language"] == "ja"
    # ...and the override is opt-in, per key.
    assert merge_item_options(row, {"language": "en"}, override={"language"})["language"] == "en"
    assert merge_item_options(row, {"language": "en"}, override={"model"})["language"] == "ja"


def test_one_indexed_device_row_refuses_the_whole_batch(tmp_path, monkeypatch, capsys) -> None:
    """`cuda:0` in one manifest row stops the batch before any item is dispatched (CHANGELOG)."""

    good, bad = tmp_path / "a.wav", tmp_path / "b.wav"
    good.write_bytes(b"")
    bad.write_bytes(b"")
    manifest = tmp_path / "tasks.jsonl"
    manifest.write_text(
        json.dumps({"source": str(good)}) + "\n" + json.dumps({"source": str(bad), "device": "cuda:0"}) + "\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(pipeline, "DEFAULT_BATCH_ROOT", tmp_path / "batch")
    monkeypatch.setattr(sys, "argv", ["finesub", "--manifest", str(manifest)])

    def refuse(*args, **kwargs):  # pragma: no cover - must not be reached
        raise AssertionError("no item may start")

    monkeypatch.setattr(pipeline, "run_batch", refuse)

    assert pipeline.main() == 2
    assert "'cpu', 'cuda' or 'xpu'" in capsys.readouterr().err


def test_a_cloud_task_takes_the_network_lane_by_its_own_products(tmp_path) -> None:
    from finesub.scheduler import GPU_LANE, NETWORK_LANE
    from finesub.stages import default_pipeline_paths

    source = tmp_path / "talk.wav"
    source.write_bytes(b"")
    output = tmp_path / "out" / "talk.srt"

    def lane(asr: str) -> str:
        item = build_item({"source": str(source), "stage": "raw-srt", "output": str(output), "asr": asr})
        return item.asr_lane(item.payload)

    assert lane("local") == GPU_LANE
    assert lane("moss-pro") == NETWORK_LANE
    aligned = default_pipeline_paths(source, output_path=output).aligned_json
    aligned.parent.mkdir(parents=True)
    aligned.write_text(json.dumps({"segments": [], "metadata": {"joint_asr": {"backend": "moss-pro"}}}),
                       encoding="utf-8")
    assert lane("local") == NETWORK_LANE  # the task keeps its own backend
