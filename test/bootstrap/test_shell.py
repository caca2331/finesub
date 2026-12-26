from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from finesub_bootstrap import shell as shell_module
from finesub_bootstrap.environment import RuntimeEnvironment
from finesub_bootstrap.paths import AppPaths
from finesub_bootstrap.resources import ResourceManager
from finesub_bootstrap.locks import (
    holding_activity,
    holding_lock,
    task_lock_path,
    task_workspace_lock_path,
)
from finesub_bootstrap.shell import Shell
from finesub_bootstrap.system_tools import SystemTool


def _shell(tmp_path: Path) -> Shell:
    paths = AppPaths.for_root(tmp_path / "root")
    return Shell(
        paths=paths,
        resources=ResourceManager(paths, []),
        runtime=RuntimeEnvironment(
            paths=paths,
            app_source=tmp_path / "source",
            runtime_lock=tmp_path / "source" / "pylock.win-py312.toml",
            uv_executable=lambda: tmp_path / "uv.exe",
        ),
    )


def _manifest_shell(tmp_path: Path, monkeypatch):
    """A shell whose resources are the real manifest and no system tools."""

    monkeypatch.setattr(shell_module, "system_tool", lambda _resource_id: None)
    shell = _shell(tmp_path)
    shell.resources = ResourceManager(
        shell.paths,
        shell_module.resource_specs(
            json.loads(
                (
                    Path(__file__).resolve().parents[2]
                    / "src"
                    / "finesub_bootstrap"
                    / "runtime-manifest.json"
                ).read_text(encoding="utf-8")
            ),
            exclude=("uv",),
        ),
    )
    return shell


@pytest.mark.parametrize(
    ("platform", "named"), [("darwin", "macOS"), ("linux", "Linux"), ("freebsd14", "freebsd14")]
)
def test_an_unprovisionable_platform_is_told_where_the_source_install_is(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, platform: str, named: str
) -> None:
    """The managed runtime is Windows-only; saying only that is a dead end."""

    shell = _shell(tmp_path)  # built first: patched os.name breaks pathlib here
    monkeypatch.setattr(shell_module.os, "name", "posix")
    monkeypatch.setattr(shell_module.sys, "platform", platform)

    with pytest.raises(SystemExit) as failure:
        shell.ensure_ready()

    message = str(failure.value)
    assert named in message
    # A user who installed from PyPI has no checkout, so the way out is a URL.
    assert shell_module.REPO_INSTALL_DOC in message


def test_the_platform_message_does_not_date_itself_on_wheel_availability(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Which wheels exist changes; the document it points at owns that fact."""

    monkeypatch.setattr(shell_module.sys, "platform", "linux")
    message = shell_module._unsupported_platform_message()

    assert not any(word in message for word in ("rocm", "cu12", "cu13", "released", "尚未"))


def test_only_the_output_flag_is_the_shells_business(tmp_path: Path) -> None:
    """Every other pipeline flag reaches the pipeline untouched.

    `-o` is the single exception, and only ever an addition: a run that names
    no output gets one under `tasks`, so it is filed where both front ends
    look. Anything else the shell decided to understand would be a table of the
    pipeline's options going stale.
    """

    shell = _shell(tmp_path)
    calls: list[tuple[str, list[str]]] = []
    shell.run_in_runtime = lambda module, arguments: (
        calls.append((module, list(arguments))) or 0
    )

    assert shell.dispatch(["input.wav", "--language", "en", "--word"]) == 0
    module, forwarded = calls[0]
    assert module == "finesub.pipeline"
    assert forwarded[:4] == ["input.wav", "--language", "en", "--word"]
    assert forwarded[4] == "-o"
    assert Path(forwarded[5]).parent.parent == shell.paths.tasks
    assert Path(forwarded[5]).name == "input.srt"


def test_agent_clean_uses_the_shell_python_without_provisioning(
    tmp_path: Path, monkeypatch
) -> None:
    shell = _shell(tmp_path)
    calls: list[tuple[list[str], dict]] = []

    def run(command, **kwargs):
        calls.append((command, kwargs))
        return subprocess.CompletedProcess(command, 7)

    monkeypatch.setattr(shell_module.subprocess, "run", run)
    monkeypatch.setattr(
        shell,
        "ensure_ready",
        lambda: pytest.fail("agent-clean must not provision the runtime"),
    )

    assert shell.dispatch(["agent-clean", "--all-domains", "--force"]) == 7
    command, kwargs = calls[0]
    assert command == [
        sys.executable,
        "-m",
        "finesub.llm.agent.agent_cleanup",
        "--all-domains",
        "--force",
    ]
    assert kwargs["cwd"] == shell.runtime.app_source
    assert str(shell.runtime.app_source) in kwargs["env"]["PYTHONPATH"]
    assert kwargs["env"]["FINESUB_AGENT_CAPSULE_ROOT"] == str(
        shell.paths.agent_capsules
    )


def test_telemetry_runs_on_the_shell_python_and_points_at_this_install(
    tmp_path: Path, monkeypatch
) -> None:
    """`finesub telemetry off` must work with no runtime and must not install one.

    And it must read and write this install's files: under a custom
    FINESUB_HOME the module cannot infer the telemetry directory or the
    config by itself, so the shell hands both down.
    """

    shell = _shell(tmp_path)
    shell.paths.user_data.mkdir(parents=True, exist_ok=True)
    (shell.paths.user_data / "config.toml").write_text("", encoding="utf-8")
    monkeypatch.delenv("FINESUB_TELEMETRY_DIR", raising=False)
    monkeypatch.delenv("FINESUB_CONFIG_FILE", raising=False)
    calls: list[tuple[list[str], dict]] = []

    def run(command, **kwargs):
        calls.append((command, kwargs))
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(shell_module.subprocess, "run", run)
    monkeypatch.setattr(
        shell, "ensure_ready", lambda **_: pytest.fail("telemetry must not provision the runtime")
    )

    assert shell.dispatch(["telemetry", "off"]) == 0
    command, kwargs = calls[0]
    assert command == [sys.executable, "-m", "finesub.telemetry", "off"]
    assert kwargs["env"]["FINESUB_TELEMETRY_DIR"] == str(shell.paths.user_data / "telemetry")
    assert kwargs["env"]["FINESUB_CONFIG_FILE"] == str(shell.paths.user_data / "config.toml")
    assert str(shell.runtime.app_source) in kwargs["env"]["PYTHONPATH"]


def test_uninstall_refuses_while_an_agent_activity_lease_is_live(
    tmp_path: Path,
) -> None:
    shell = _shell(tmp_path)
    shell.paths.runtime.mkdir(parents=True)

    with holding_activity(shell.paths.user_data, lease_id="agent-call"):
        assert shell.uninstall([]) == 1

    assert shell.paths.runtime.is_dir()


def test_an_explicit_output_is_where_the_run_happens(tmp_path: Path) -> None:
    """Named a destination, got the run there -- artifacts and all.

    Running elsewhere and copying the result over at the end leaves the folder
    the user is watching empty for the whole job, and empty for good if the run
    dies at the translation stage: the finished transcript would sit in a task
    directory they were never told about.
    """

    shell = _shell(tmp_path)
    calls: list[list[str]] = []
    shell.run_in_runtime = lambda module, arguments: (
        calls.append(list(arguments)) or 1
    )

    shell.dispatch(["input.wav", "-o", str(tmp_path / "mine.srt")])

    assert calls == [["input.wav", "-o", str(tmp_path / "mine.srt")]]


def test_a_batch_is_not_given_one_task_s_output(tmp_path: Path, capsys) -> None:
    """`-o` names ONE run's destination, and the pipeline refuses it for
    several sources -- so injecting it made `finesub a.wav b.wav` exit 2
    outright. Filing a batch under a task directory never made sense either:
    each item keeps its own outputs.
    """

    shell = _shell(tmp_path)
    calls: list[list[str]] = []
    shell.run_in_runtime = lambda _module, arguments: (calls.append(list(arguments)) or 0)

    for argv in (
        ["a.wav", "b.wav"],
        ["--manifest", "tasks.jsonl"],
        ["--resume-batch"],
        ["--resume-batch", "20260831-101500"],
    ):
        calls.clear()
        assert shell.dispatch(list(argv)) == 0
        assert calls == [argv], argv
    err = capsys.readouterr().err
    assert "runs several items" in err
    # ...and the one-source form still gets its task directory.
    calls.clear()
    assert shell.dispatch(["a.wav", "--language", "en"]) == 0
    assert calls[0][:3] == ["a.wav", "--language", "en"] and calls[0][3] == "-o"


def _task_dirs(shell) -> list[Path]:
    """The task directories, ignoring the advisory lock a run leaves beside them."""

    return sorted(path for path in shell.paths.tasks.iterdir() if path.is_dir())


def _recording_shell(tmp_path: Path, produced: str = "-raw.srt"):
    """A shell whose "pipeline" just writes the file that stage would."""

    shell = _shell(tmp_path)

    def run(_module, arguments):
        target = Path(arguments[arguments.index("-o") + 1])
        target.parent.mkdir(parents=True, exist_ok=True)
        stem = target.with_suffix("")
        stem.with_name(f"{stem.name}{produced}").write_text("subs", encoding="utf-8")
        stem.with_name(f"{stem.name}-stable.json").write_text("{}", encoding="utf-8")
        stem.with_name(f"{stem.name}-vocal.ogg").write_bytes(b"audio")
        return 0

    shell.run_in_runtime = run
    return shell


def test_a_rerun_of_the_same_source_continues_the_same_task(
    tmp_path: Path, capsys
) -> None:
    """The whole point of matching: the second run reads the first one's work.

    A fresh directory each time would make every rerun redo separation and
    recognition, which is the expensive half and exactly what the artifacts
    left in the task directory exist to avoid.
    """

    source = tmp_path / "clip.wav"
    source.write_bytes(b"audio")
    shell = _recording_shell(tmp_path)

    shell.dispatch([str(source)])
    first = {path.name for path in _task_dirs(shell)}
    capsys.readouterr()

    shell.dispatch([str(source)])
    second = {path.name for path in _task_dirs(shell)}

    assert first == second
    assert "Continuing task" in capsys.readouterr().err


def test_a_continued_task_is_found_by_its_input_and_keeps_its_output_name(tmp_path: Path) -> None:
    """The two fields a later run reads back from a record that holds nothing else it was not given:
    ``request.input`` finds the task (`task_index._same_source`), ``request.output`` keeps its file names
    (`_task_stem`) when the rerun does not repeat `--name`."""

    from finesub_bootstrap import task_index

    source = tmp_path / "clip.wav"
    source.write_bytes(b"audio")
    shell = _recording_shell(tmp_path)
    shell.dispatch([str(source), "--name", "chosen"])
    shell.dispatch([str(source)])

    assert len(_task_dirs(shell)) == 1
    request = task_index.read(shell._index_path(), shell.paths.tasks)[-1]["request"]
    assert set(request) == {"input", "output", "resolved_switches"}
    assert request["input"] == str(source.resolve()) and Path(request["output"]).stem == "chosen"


def test_continuing_an_old_task_says_how_old_its_work_is(
    tmp_path: Path, capsys
) -> None:
    """Said, not gated. `--resume-batch` without an id refuses week-old work
    because it picks a run nobody named; this run named its own source, and
    continuing it is the ordinary exist-skip rerun -- what is worth saying is
    that the artifacts about to be reused are months old.
    """

    import json

    from finesub_bootstrap import shell as shell_module

    source = tmp_path / "clip.wav"
    source.write_bytes(b"audio")
    shell = _recording_shell(tmp_path)
    shell.dispatch([str(source)])
    capsys.readouterr()

    index = shell._index_path()
    entries = json.loads(index.read_text(encoding="utf-8"))
    rows = entries["tasks"] if isinstance(entries, dict) else entries
    for row in rows:
        row["updated_at"] -= (shell_module.STALE_TASK_DAYS + 23) * 86400
    index.write_text(json.dumps(entries, ensure_ascii=False), encoding="utf-8")

    shell.dispatch([str(source)])
    err = capsys.readouterr().err
    assert "Continuing task" in err and "30 days ago" in err


def test_same_name_in_two_directories_is_two_tasks(
    tmp_path: Path, monkeypatch
) -> None:
    """Matching on the typed string subtitled one file with another's audio.

    `clip.wav` in two directories is the same eleven characters and nothing
    else. Reusing the first task would skip separation and ASR -- its
    `-stable.json` is right there -- and deliver a transcript of the wrong
    recording, with no error anywhere.
    """

    shell = _recording_shell(tmp_path)
    for directory in ("a", "b"):
        source = tmp_path / directory / "clip.wav"
        source.parent.mkdir()
        source.write_bytes(b"audio")
        monkeypatch.chdir(source.parent)
        shell.dispatch(["clip.wav"])

    assert len(_task_dirs(shell)) == 2


def test_continuing_a_task_drops_switches_this_run_did_not_give(
    tmp_path: Path,
) -> None:
    """A continued task is re-recorded from this run's command line: switches
    an earlier record carried (here planted `video` / `update`) must not
    survive into a run that did not give them."""

    from finesub_bootstrap import task_index

    source = tmp_path / "clip.wav"
    source.write_bytes(b"audio")
    shell = _recording_shell(tmp_path)
    shell.dispatch([str(source)])

    stored = task_index.read(shell._index_path(), shell.paths.tasks)
    entry = stored[-1]
    entry["request"].update({"llm_media": "video", "knowledge": "update"})
    entry["created_at"] = 1.0
    entry["updated_at"] += 0.000001
    task_index.merge_write(shell._index_path(), [entry], shell.paths.tasks)

    shell.dispatch([str(source), "--language", "ja"])

    request = task_index.read(shell._index_path(), shell.paths.tasks)[-1]
    # Not given this time, so not recorded at all (the LLM preset fills them,
    # and what it filled is in resolved-switches.json): the planted values
    # must go rather than survive as if this run had used them.
    assert "llm_media" not in request["request"]
    assert "knowledge" not in request["request"]
    assert "device" not in request["request"]
    assert request["request"]["language"] == "ja"
    assert request["created_at"] == 1.0, "a continued task was created once"


def test_cli_history_preserves_every_setting_a_retry_would_replay(
    tmp_path: Path,
) -> None:
    """Every switch must come back as the value that was actually typed.

    `_recorded_request` reads each flag against its own choices tuple and
    falls back to the default on anything it does not recognise, so a tuple
    that drifted from `pipeline.parse_args` does not fail loudly -- it records
    a *different run* than the one that happened. The difficulty words are the
    case that already bit: the tuple still held the pre-2026-08-12 `high` /
    `med` / `minimum`, so a real `--llm-difficulty efficiency` was recorded as
    `high` and replayed as `quality`. Non-default values are therefore the
    point of this test; defaults would pass either way.

    Asserted on the recorded dictionary itself. It used to round-trip through
    the desktop's `TaskRequest` model to prove the desktop could replay it;
    the replaying end is gone, the recording end -- the one that was bitten
    -- is what this pins.
    """

    from finesub_bootstrap import task_index

    source = tmp_path / "clip.wav"
    source.write_bytes(b"audio")
    info = tmp_path / "context.txt"
    info.write_text("from file", encoding="utf-8")
    shell = _recording_shell(tmp_path)

    shell.dispatch(
        [
            str(source),
            "--stage",
            "raw-srt",
            "--name",
            "chosen-name",
            "--model",
            "medium",
            "--device",
            "CPU",  # the backend takes any case; the record says what it means
            "--language",
            "ja",
            "--gpu-tier",
            "high",
            "--word",
            "--asr-stabilize-profile",
            "2",
            "--split-length-scale",
            "0.8",
            "--llm-media",
            "video",
            "--llm-retrieval",
            "native",
            "--llm-difficulty",
            "efficiency",
            "--llm-fast",
            "off",
            "--llm-output-scale",
            "0.05",
            "--extra-info",
            "inline",
            "--extra-info-file",
            str(info),
            "--extra-style",
            "concise",
            "--knowledge",
            "read",
            "--postprocess-profile",
            "4",
        ]
    )

    body = task_index.read(shell._index_path(), shell.paths.tasks)[-1]["request"]
    assert body == {
        "input": str(source.resolve()),
        "output": str(
            shell.paths.tasks
            / next(path.name for path in _task_dirs(shell))
            / "chosen-name.srt"
        ),
        "name": "chosen-name",
        "stage": "raw-srt",
        "model_name": "medium",
        "device": "cpu",
        "language": "ja",
        "gpu_tier": "high",
        "word": True,
        "asr_stabilize_profile": 2,
        "split_length_scale": 0.8,
        "llm_media": "video",
        "llm_retrieval": "native",
        "llm_difficulty": "efficiency",
        "knowledge": "read",
        "resolved_switches": str(
            shell.paths.tasks
            / next(path.name for path in _task_dirs(shell))
            / "chosen-name.llm-artifacts"
            / "resolved-switches.json"
        ),
        "llm_fast": "off",
        "llm_output_scale": 0.05,
        "extra_info": "inline\nfrom file",
        "extra_style": "concise",
        "postprocess_profile": 4,
    }


def test_omitted_llm_switches_are_left_out_and_the_record_points_at_what_ran(
    tmp_path: Path,
) -> None:
    """An unset LLM switch is the active preset's to fill, which this package
    cannot read; recording a mirrored default would name a value the run may
    not have used (owner 2026-09-30). The record points at the correction
    task's own account instead. The other settings are left out the same way
    when not typed: only the source and the output have readers."""

    from finesub_bootstrap import task_index

    source = tmp_path / "clip.wav"
    source.write_bytes(b"audio")
    shell = _recording_shell(tmp_path)

    shell.dispatch([str(source), "--task-artifact-dir", str(tmp_path / "art")])

    body = task_index.read(shell._index_path(), shell.paths.tasks)[-1]["request"]
    for key in ("llm_media", "llm_retrieval", "llm_difficulty", "llm_continuity", "knowledge"):
        assert key not in body
    assert body["resolved_switches"] == str((tmp_path / "art" / "resolved-switches.json").resolve())
    assert set(body) == {"input", "output", "resolved_switches"}


def test_an_efficiency_run_records_only_the_switch_it_was_given(
    tmp_path: Path,
) -> None:
    """Efficiency pins knowledge to none, but that is the LLM layer's
    resolution, not something the user typed: it lives in
    resolved-switches.json, not in the record."""

    from finesub_bootstrap import task_index

    source = tmp_path / "clip.wav"
    source.write_bytes(b"audio")
    shell = _recording_shell(tmp_path)

    shell.dispatch([str(source), "--llm-difficulty", "efficiency"])

    body = task_index.read(shell._index_path(), shell.paths.tasks)[-1]["request"]
    assert body["llm_difficulty"] == "efficiency"
    assert "knowledge" not in body


def test_the_record_keeps_a_typed_preset_and_window_count(tmp_path: Path) -> None:
    """`--llm-preset` and `--llm-parallel-windows` are recorded like the other
    LLM switches: when typed, and only then."""

    from finesub_bootstrap import task_index

    source = tmp_path / "clip.wav"
    source.write_bytes(b"audio")
    shell = _recording_shell(tmp_path)

    shell.dispatch([str(source), "--llm-preset", "fast", "--llm-parallel-windows", "3"])
    body = task_index.read(shell._index_path(), shell.paths.tasks)[-1]["request"]
    assert (body["llm_preset"], body["llm_parallel_windows"]) == ("fast", 3)


def test_shell_rejects_a_name_the_pipeline_cannot_record(tmp_path: Path) -> None:
    from finesub_bootstrap import task_index

    source = tmp_path / "clip.wav"
    source.write_bytes(b"audio")
    shell = _recording_shell(tmp_path)

    with pytest.raises(ValueError, match="--name must be a bare name"):
        shell.dispatch([str(source), "--name", "folder/name"])

    assert task_index.read(shell._index_path(), shell.paths.tasks) == []


def test_explicit_output_ignores_an_invalid_name_and_records_no_name(
    tmp_path: Path,
) -> None:
    from finesub_bootstrap import task_index

    source = tmp_path / "clip.wav"
    source.write_bytes(b"audio")
    output = tmp_path / "chosen.srt"
    shell = _recording_shell(tmp_path)

    assert shell.dispatch(
        [str(source), "-o", str(output), "--name", "ignored/path"]
    ) == 0

    entry = task_index.read(shell._index_path(), shell.paths.tasks)[-1]
    assert entry["request"]["output"] == str(output.resolve())
    assert "name" not in entry["request"]


def _mark_running(shell) -> None:
    from finesub_bootstrap import task_index

    entry = task_index.read(shell._index_path(), shell.paths.tasks)[-1]
    entry["state"] = "running"
    task_index.merge_write(shell._index_path(), [entry], shell.paths.tasks)


def test_a_run_holds_the_lock_that_says_a_task_is_running(tmp_path: Path) -> None:
    """The signal everything else consults, which the CLI used to leave unset.

    `relocate` refuses to move the tasks tree while a task runs, and a task
    marked `running` is only skipped while something really is -- both read
    this lock. A CLI run that did not take it was claiming to be idle.
    """

    shell = _shell(tmp_path)
    seen: list[bool] = []
    shell.run_in_runtime = lambda module, arguments: (
        seen.append(shell._nothing_is_running()) or 0
    )

    shell.dispatch(["input.wav"])

    assert seen == [False], "the run was invisible to everything that asks"
    assert shell._nothing_is_running(), "and the lock is released afterwards"


def test_a_running_mark_left_by_a_crash_does_not_strand_the_task(
    tmp_path: Path,
) -> None:
    """The mark outlives the process that set it.

    Nothing but a later run clears it, so a user whose run crashed once would
    otherwise start a fresh task for that source forever -- redoing separation
    and recognition every time. When the lock
    says nothing is running anywhere, the mark describes work that stopped.
    """

    source = tmp_path / "clip.wav"
    source.write_bytes(b"audio")
    shell = _recording_shell(tmp_path)
    shell.dispatch([str(source)])
    _mark_running(shell)

    shell.dispatch([str(source)])

    assert len(_task_dirs(shell)) == 1


def test_a_stage_with_no_subtitle_keeps_the_output_it_was_given(
    tmp_path: Path,
) -> None:
    # There is nothing to copy out afterwards, so filing the run under tasks
    # would answer an explicit `-o` with silence.
    shell = _shell(tmp_path)
    calls: list[list[str]] = []
    shell.run_in_runtime = lambda module, arguments: (
        calls.append(list(arguments)) or 0
    )

    shell.dispatch(["a.wav", "--stage", "stable", "-o", str(tmp_path / "x.srt")])

    assert calls == [
        ["a.wav", "--stage", "stable", "-o", str(tmp_path / "x.srt")]
    ]


def test_a_different_source_starts_a_new_task(tmp_path: Path) -> None:
    shell = _recording_shell(tmp_path)
    for name in ("one.wav", "two.wav"):
        source = tmp_path / name
        source.write_bytes(b"audio")
        shell.dispatch([str(source)])

    assert len(_task_dirs(shell)) == 2


def test_an_explicit_output_keeps_everything_and_records_two_files(
    tmp_path: Path,
) -> None:
    source = tmp_path / "clip.wav"
    source.write_bytes(b"audio")
    destination = tmp_path / "out" / "mine.srt"
    shell = _recording_shell(tmp_path)

    shell.dispatch([str(source), "-o", str(destination)])

    # The user's folder is theirs: nothing is taken out of it.
    produced = {path.name for path in destination.parent.iterdir()}
    assert produced == {"mine-raw.srt", "mine-stable.json", "mine-vocal.ogg"}
    # The task directory keeps only what a later run cannot reproduce: the ASR
    # result, and the correction records when there are any. Not the audio.
    task = _task_dirs(shell)[0]
    assert {path.name for path in task.iterdir()} == {"mine-stable.json"}


def test_an_interrupted_run_still_leaves_a_findable_task(tmp_path: Path) -> None:
    """Recorded before it starts, so being killed does not strand the work.

    A run that dies during the LLM stage has already produced the ASR result;
    without an entry pointing at its directory the next run would mint a new id
    and redo the expensive half, leaving that result somewhere nothing looks.
    """

    from finesub_bootstrap import task_index

    source = tmp_path / "clip.wav"
    source.write_bytes(b"audio")
    shell = _recording_shell(tmp_path)

    def killed(module, arguments):
        raise KeyboardInterrupt

    shell.run_in_runtime = killed
    with pytest.raises(KeyboardInterrupt):
        shell.dispatch([str(source)])

    stored = task_index.read(shell._index_path(), shell.paths.tasks)
    assert [entry["task_id"] for entry in stored] != []
    # The word a reader can offer to continue from, and what happened.
    assert stored[-1]["state"] == "interrupted"


def _runtime_launch_shell(tmp_path: Path, python: Path) -> Shell:
    """A shell whose `run_in_runtime` launches `python` and nothing else."""

    from types import SimpleNamespace

    shell = _shell(tmp_path)
    shell.ensure_ready = lambda **_kwargs: True
    shell._ensure_capabilities = lambda _arguments: None
    shell._prefer_capabilities = lambda _arguments: None
    shell.tool_directory = lambda *_names: None
    shell.tool_file = lambda *_names: None
    shell._git_path_dirs = lambda: []
    shell._yt_dlp_python_path = lambda: []
    shell.runtime.worker_context = lambda **_kwargs: SimpleNamespace(
        python_executable=python, environment={}
    )
    return shell


def test_the_runtime_does_not_import_from_the_working_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A media folder's `finesub/` or `json.py` must not replace the real one.

    The shell keeps the user's working directory for relative paths, and
    `python -m` would put it first on sys.path. Run for real: a module that
    exists only in the working directory must not be found.
    """

    workdir = tmp_path / "media"
    workdir.mkdir()
    (workdir / "planted_module.py").write_text(
        "raise SystemExit(0)\n", encoding="utf-8"
    )
    monkeypatch.chdir(workdir)
    monkeypatch.delenv("PYTHONPATH", raising=False)
    shell = _runtime_launch_shell(tmp_path, Path(sys.executable))

    assert shell.run_in_runtime("planted_module", []) != 0


def test_a_ctrl_c_lets_the_runtime_shut_down_and_keeps_its_status(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The console sends Ctrl-C to the child too; the child decides what it means.

    The first one finishes the stages in flight. `subprocess.call` killed the
    child 0.25 s later, throwing away a stage that may have been hours in.
    The launcher keeps waiting, and the run still unwinds as interrupted.
    """

    spawned: list[tuple[list[str], dict]] = []

    class Child:
        def __init__(self, argv, env):
            spawned.append((list(argv), dict(env)))
            self.interrupts = 2

        def wait(self):
            if self.interrupts:
                self.interrupts -= 1
                raise KeyboardInterrupt
            return 1

        def kill(self):
            pytest.fail("the launcher killed the runtime")

    monkeypatch.setattr(shell_module.subprocess, "Popen", Child)
    shell = _runtime_launch_shell(tmp_path, Path("python.exe"))

    with pytest.raises(shell_module.RunInterrupted) as interrupted:
        shell.run_in_runtime("finesub.pipeline", ["clip.wav"])

    assert interrupted.value.status == 1
    argv, env = spawned[0]
    assert argv == ["python.exe", "-m", "finesub.pipeline", "clip.wav"]
    # The working directory stays off sys.path for the runtime and for every
    # Python it starts (the model download child), so the switch is inherited.
    assert env["PYTHONSAFEPATH"] == "1"
    # Nor may Windows look for ffmpeg.exe or node.exe in that folder first.
    assert env["NoDefaultCurrentDirectoryInExePath"] == "1"


def test_the_launchers_own_tool_probes_skip_the_working_directory(tmp_path: Path, monkeypatch) -> None:
    # The probes (`shutil.which("ffmpeg")`, then running it) happen in the
    # launcher before any child exists, so the switch must be on this process.
    import os

    monkeypatch.delenv("NoDefaultCurrentDirectoryInExePath", raising=False)
    monkeypatch.setattr(shell_module, "apply_pending", lambda *_args, **_kwargs: None)
    shell = _shell(tmp_path)
    seen: list[str | None] = []

    def run_pipeline(_arguments):
        seen.append(os.environ.get("NoDefaultCurrentDirectoryInExePath"))
        return 0

    shell.run_pipeline = run_pipeline
    assert shell.dispatch(["clip.wav"]) == 0
    assert seen == ["1"]


def test_a_signal_death_becomes_a_shell_exit_status() -> None:
    class Child:
        def wait(self):
            return -2

    assert shell_module._wait_through_interrupts(Child()) == (130, False)


def test_the_history_names_the_subtitle_under_the_shared_index_keys(
    tmp_path: Path,
) -> None:
    # The index contract names finalSrt/translatedSrt/rawSrt and nothing else
    # (`artifacts.RECORD_SUFFIXES`); any other key is a path a reader can see
    # and still not offer to open.
    from finesub_bootstrap import task_index

    source = tmp_path / "clip.wav"
    source.write_bytes(b"audio")
    shell = _recording_shell(tmp_path)

    shell.dispatch([str(source)])

    stored = task_index.read(shell._index_path(), shell.paths.tasks)[-1]
    assert set(stored["outputs"]) == {"rawSrt"}


def test_a_failed_llm_run_still_records_the_transcript_it_made(
    tmp_path: Path,
) -> None:
    """Recording only the requested stage left the useful file unreachable.

    A `final-srt` run that dies in translation has already written `-raw.srt`.
    Filing nothing at all is exactly backwards: that is the case where being
    able to open what did get made matters most.
    """

    from finesub_bootstrap import task_index

    source = tmp_path / "clip.wav"
    source.write_bytes(b"audio")
    shell = _recording_shell(tmp_path)
    original = shell.run_in_runtime
    shell.run_in_runtime = lambda module, arguments: (
        original(module, arguments) and None
    ) or 1

    shell.dispatch([str(source), "--stage", "final-srt"])

    stored = task_index.read(shell._index_path(), shell.paths.tasks)[-1]
    assert stored["state"] == "failed"
    assert set(stored["outputs"]) == {"rawSrt"}


def test_a_record_is_never_left_half_copied(tmp_path: Path, monkeypatch) -> None:
    # The pipeline skips a stage on the *existence* of its output, so a
    # truncated `-stable.json` would be taken for a finished ASR result: the
    # next run would skip recognition and fail parsing it instead.
    source = tmp_path / "clip.wav"
    source.write_bytes(b"audio")
    shell = _recording_shell(tmp_path)

    def die_mid_copy(src, dst):
        Path(dst).write_text("half", encoding="utf-8")
        raise OSError("no space left on device")

    monkeypatch.setattr(shell_module.shutil, "copy2", die_mid_copy)
    shell.dispatch([str(source), "-o", str(tmp_path / "out" / "mine.srt")])

    task = _task_dirs(shell)[0]
    assert [path.name for path in task.iterdir()] == []


def test_global_idle_does_not_make_an_owned_running_task_stale(
    tmp_path: Path,
) -> None:
    """A different task releasing the global lock proves nothing about ours.

    This is the three-process race that the tree-wide lock cannot close: A
    holds it, B starts without it, A ends, then C takes it and used to call B's
    fresh ``running`` mark stale.  B's task-id lock remains held, so C must use
    a different directory even though the global lock is now idle.
    """

    from finesub_bootstrap import task_index

    source = tmp_path / "clip.wav"
    source.write_bytes(b"audio")
    shell = _recording_shell(tmp_path)
    shell.dispatch([str(source)])
    _mark_running(shell)
    entry = task_index.read(shell._index_path(), shell.paths.tasks)[-1]

    with holding_lock(task_lock_path(shell.paths.tasks, entry["task_id"])):
        shell.dispatch([str(source)])

    assert len(_task_dirs(shell)) == 2


def test_cli_does_not_reuse_a_workspace_owned_by_another_task(
    tmp_path: Path,
) -> None:
    from finesub_bootstrap import task_index

    source = tmp_path / "clip.wav"
    source.write_bytes(b"audio")
    shell = _recording_shell(tmp_path)
    shell.dispatch([str(source)])
    first = task_index.read(shell._index_path(), shell.paths.tasks)[-1]
    first_output = first["request"]["output"]

    with holding_lock(
        task_workspace_lock_path(shell.paths.tasks, first_output)
    ):
        shell.dispatch([str(source)])

    entries = task_index.read(shell._index_path(), shell.paths.tasks)
    assert len(entries) == 2
    assert entries[-1]["task_id"] != first["task_id"]
    assert Path(entries[-1]["request"]["output"]).parent != Path(
        first_output
    ).parent


def test_an_error_from_the_run_is_not_mistaken_for_a_lock_failure(
    tmp_path: Path,
) -> None:
    # The body's exception used to be thrown back into the generator, caught as
    # if the lock had failed, and answered with a second yield -- replacing the
    # real error with `generator didn't stop after throw()`.
    shell = _shell(tmp_path)

    with pytest.raises(OSError, match="the disk went away"):
        with shell._announced_as_running():
            raise OSError("the disk went away")


def test_the_task_is_chosen_and_claimed_under_the_lock(tmp_path: Path) -> None:
    """Two terminals started at the same moment used to pick the same task.

    Choosing one and marking it `running` were both outside the lock, so both
    could read the same completed entry and settle on the same id and output
    path before either announced itself. Planning happens inside the lock now;
    the second terminal cannot take it, so it does not see an idle machine and
    will not treat the first one's fresh mark as stale.

    The idle answer itself has to be taken *before* that, which the crash test
    above depends on: asked from inside, our own hold would say "busy" and no
    crashed mark would ever be recognised as stale again.
    """

    source = tmp_path / "clip.wav"
    source.write_bytes(b"audio")
    shell = _recording_shell(tmp_path)
    holding: list[bool] = []
    original = shell._plan_run

    def watched(arguments, **kwargs):
        holding.append(not shell._nothing_is_running())
        return original(arguments, **kwargs)

    shell._plan_run = watched
    shell.dispatch([str(source)])

    assert holding == [True], "planned before announcing this run"


def test_a_system_tool_is_probed_once_per_command(tmp_path: Path, monkeypatch) -> None:
    # Finding one means running it, and the token counter loads a vocabulary
    # before it answers -- the reason its probe is allowed 30 seconds.
    shell = _manifest_shell(tmp_path, monkeypatch)
    probes: list[str] = []
    monkeypatch.setattr(
        shell_module,
        "system_tool",
        lambda resource_id: probes.append(resource_id) or None,
    )
    installed: list[str] = []  # no system copy, so the run fetches one: kept off the network
    monkeypatch.setattr(
        shell.resources, "install", lambda *a, **k: installed.append(a[0])
    )

    shell._prefer_capabilities(["a.wav", "--stage", "final-srt"])
    shell.tool_file("tokcount", "tokcount.exe")
    shell.tool_directory("tokcount", "tokcount.exe")

    assert probes == ["tokcount"]
    assert installed == ["tokcount"]


def test_records_are_kept_even_when_the_run_fails(tmp_path: Path) -> None:
    # A failure after the ASR stage is exactly when having the result recorded
    # matters: the next attempt reads it instead of redoing recognition.
    source = tmp_path / "clip.wav"
    source.write_bytes(b"audio")
    shell = _recording_shell(tmp_path)
    original = shell.run_in_runtime
    shell.run_in_runtime = lambda module, arguments: (
        original(module, arguments) and None
    ) or 1

    shell.dispatch([str(source), "-o", str(tmp_path / "out" / "mine.srt")])

    task = _task_dirs(shell)[0]
    assert {path.name for path in task.iterdir()} == {"mine-stable.json"}


def test_a_command_that_does_not_start_with_the_source_is_left_alone(
    tmp_path: Path, capsys
) -> None:
    # Which token is the input would take a table of every flag that carries a
    # value; being wrong there files the run under a flag's argument.
    shell = _shell(tmp_path)
    calls: list[list[str]] = []
    shell.run_in_runtime = lambda module, arguments: (
        calls.append(list(arguments)) or 0
    )

    shell.dispatch(["--language", "en", "input.wav"])

    assert calls == [["--language", "en", "input.wav"]]
    assert "has to come first" in capsys.readouterr().err


def test_a_manifest_run_goes_to_the_pipeline_like_any_other(tmp_path: Path) -> None:
    """There is no `batch` subcommand any more (owner 2026-08-30): the pipeline
    takes any number of sources, so `--manifest` is just another argument to
    it -- and a bare word like "batch" is an input path, not a command."""

    shell = _shell(tmp_path)
    calls: list[tuple[str, list[str]]] = []
    shell.run_in_runtime = lambda module, arguments: (
        calls.append((module, list(arguments))) or 0
    )

    assert shell.dispatch(["--manifest", "tasks.jsonl"]) == 0
    assert calls == [("finesub.pipeline", ["--manifest", "tasks.jsonl"])]


def test_keys_is_a_shell_command_not_a_pipeline_argument(
    tmp_path: Path, capsys
) -> None:
    # Unregistered commands fall through to the pipeline; a typo'd "keys"
    # would otherwise be sent there as an input file.
    shell = _shell(tmp_path)
    shell.run_in_runtime = lambda *arguments: pytest.fail(
        "keys must not reach the pipeline"
    )

    assert shell.dispatch(["keys"]) == 0
    assert "尚未配置任何 API key" in capsys.readouterr().out


def test_keys_masks_by_default_and_reveals_on_request(
    tmp_path: Path, capsys
) -> None:
    shell = _shell(tmp_path)
    env_path = shell.paths.user_data / ".env"
    env_path.parent.mkdir(parents=True, exist_ok=True)
    env_path.write_text(
        'GEMINI_FREE={"main":"AIzaVeryLongSecret123"}\n', encoding="utf-8"
    )

    assert shell.keys([]) == 0
    masked_output = capsys.readouterr().out
    assert "AIzaVeryLongSecret123" not in masked_output
    assert "main=AIza…t123" in masked_output

    assert shell.keys(["--reveal"]) == 0
    revealed = capsys.readouterr().out
    assert 'GEMINI_FREE={"main":"AIzaVeryLongSecret123"}' in revealed

    assert shell.keys(["--bogus"]) == 2


def test_a_system_tool_is_reported_as_ready_without_downloading(
    tmp_path: Path, monkeypatch
) -> None:
    found = SystemTool(path=Path("C:/tools/ffmpeg.exe"), version="ffmpeg 7.1")
    monkeypatch.setattr(
        shell_module,
        "system_tool",
        lambda resource_id: found if resource_id == "ffmpeg" else None,
    )
    shell = _shell(tmp_path)
    installed: list[str] = []
    monkeypatch.setattr(
        shell.resources, "install", lambda *a, **k: installed.append(a[0])
    )

    shell._ensure_resource("ffmpeg", "reason")

    assert installed == []
    assert shell._tool_state("ffmpeg") == "ready"
    assert "system" in shell._tool_report("ffmpeg", "")


@pytest.mark.skipif(os.name != "nt", reason="ensure_ready provisions Windows only")
def test_a_ready_ffmpeg_still_gets_its_old_versions_cleared(
    tmp_path: Path, monkeypatch
) -> None:
    # An old copy that was still running when the upgrade switched versions
    # goes on a later run, not at the next version bump.
    shell = _manifest_shell(tmp_path, monkeypatch)
    monkeypatch.setattr(shell, "settle_big_data_location", lambda: None)
    monkeypatch.setattr(shell_module, "ensure_store", lambda *a, **k: None)
    spec = shell.resources.resources["ffmpeg"]
    root = shell.paths.runtime / "ffmpeg"
    for version in (spec.version, "n9.1-latest"):
        for required in spec.required_files:
            (root / version / required).parent.mkdir(parents=True, exist_ok=True)
            (root / version / required).write_bytes(b"exe")
    shell.resources._write_pointer(root / "current.json", spec.version)
    assert shell._tool_state("ffmpeg") == "ready"

    assert shell.ensure_ready(runtime=False) is True

    assert sorted(entry.name for entry in root.iterdir()) == [
        "current.json",
        spec.version,
    ]


def test_on_demand_tools_install_only_when_the_command_needs_them(
    tmp_path: Path, monkeypatch
) -> None:
    shell = _manifest_shell(tmp_path, monkeypatch)
    installed: list[str] = []
    monkeypatch.setattr(
        shell.resources, "install", lambda *a, **k: installed.append(a[0])
    )

    shell._ensure_capabilities(["a.wav"])
    assert installed == []

    shell._ensure_capabilities(["https://example.test/v"])
    assert installed == ["yt-dlp"]


def test_a_failed_update_leaves_the_installed_downloader_in_use(tmp_path: Path, monkeypatch, capsys) -> None:
    shell = _manifest_shell(tmp_path, monkeypatch)
    root = shell.paths.runtime / "yt-dlp"
    (root / "2026.1.1" / "yt_dlp").mkdir(parents=True)
    (root / "2026.1.1" / "yt_dlp" / "__init__.py").write_bytes(b"")
    shell.resources._write_pointer(root / "current.json", "2026.1.1")

    def fail(*args, **kwargs):
        raise RuntimeError("no route")

    monkeypatch.setattr(shell.resources, "install", fail)

    shell._ensure_capabilities(["https://example.test/v"])

    assert shell._yt_dlp_python_path() == [root / "2026.1.1"]
    assert "this run uses 2026.1.1" in capsys.readouterr().err


def test_the_token_counter_is_fetched_for_llm_runs_only(
    tmp_path: Path, monkeypatch
) -> None:
    shell = _manifest_shell(tmp_path, monkeypatch)
    installed: list[str] = []
    monkeypatch.setattr(
        shell.resources, "install", lambda *a, **k: installed.append(a[0])
    )

    shell._prefer_capabilities(["a.wav"])
    assert installed == []

    shell._prefer_capabilities(["a.wav", "--stage", "final-srt"])
    assert installed == ["tokcount"]


def test_a_token_counter_that_cannot_be_fetched_does_not_stop_the_run(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    """The whole point of the preferred/required split.

    Without the binary the pipeline counts tokens through the free countTokens
    endpoint, so a dead mirror here costs a network round trip per count. It
    must never cost the run.
    """

    shell = _manifest_shell(tmp_path, monkeypatch)

    def explode(*_args, **_kwargs):
        raise RuntimeError("mirror is down")

    monkeypatch.setattr(shell.resources, "install", explode)

    shell._prefer_capabilities(["a.wav", "--stage", "final-srt"])

    assert "continuing without it" in capsys.readouterr().err


def test_relocate_moves_all_big_data_and_leaves_the_runtime(
    tmp_path: Path,
) -> None:
    from finesub_bootstrap.paths import ensure_store, recorded_big_data

    shell = _shell(tmp_path)
    ensure_store(shell.paths)
    shell.paths.models.mkdir(parents=True, exist_ok=True)
    (shell.paths.models / "weights.bin").write_bytes(b"data")
    shell.paths.agent_capsules.mkdir(parents=True)
    (shell.paths.agent_capsules / "failed-call").mkdir()
    shell.paths.runtime.mkdir(parents=True, exist_ok=True)
    (shell.paths.runtime / "python").mkdir()

    assert shell.relocate([str(tmp_path / "elsewhere")]) == 0

    moved = (tmp_path / "elsewhere").resolve()
    assert (moved / "models" / "weights.bin").is_file()
    assert (moved / "agent-capsules" / "failed-call").is_dir()
    assert not (tmp_path / "root" / "models").exists()
    assert not (tmp_path / "root" / "agent-capsules").exists()
    # The runtime is version-bound and hardlinks out of the download cache, so
    # it stays where the application is.
    assert (tmp_path / "root" / "runtime" / "python").is_dir()
    assert recorded_big_data(shell.paths.data_root) == moved
    assert (moved / ".finesub-store.json").is_file()
    assert (moved / "register-location.cmd").is_file()


def test_relocate_reset_brings_the_data_back_to_the_installation(
    tmp_path: Path,
) -> None:
    # The install root is the one destination that legitimately contains the
    # runtime, so the "do not swallow the runtime" guard has to exempt it --
    # otherwise --reset can never succeed.
    from finesub_bootstrap.paths import ensure_store, recorded_big_data

    shell = _shell(tmp_path)
    ensure_store(shell.paths)
    shell.paths.models.mkdir(parents=True, exist_ok=True)
    (shell.paths.models / "weights.bin").write_bytes(b"data")
    shell.paths.runtime.mkdir(parents=True, exist_ok=True)
    assert shell.relocate([str(tmp_path / "elsewhere")]) == 0

    assert shell.relocate(["--reset"]) == 0

    home = (tmp_path / "root").resolve()
    assert (home / "models" / "weights.bin").is_file()
    assert not (tmp_path / "elsewhere" / "models").exists()
    assert recorded_big_data(shell.paths.data_root) == home


def test_relocate_refuses_a_destination_that_is_not_ours(tmp_path: Path) -> None:
    shell = _shell(tmp_path)
    occupied = tmp_path / "someone-elses"
    occupied.mkdir()
    (occupied / "important.txt").write_text("do not touch", encoding="utf-8")

    assert shell.relocate([str(occupied)]) == 2
    assert (occupied / "important.txt").is_file()


def test_relocate_adopts_data_carried_over_by_hand(tmp_path: Path) -> None:
    # Upgrading by installing fresh elsewhere: the user keeps the several GB
    # they already downloaded by moving models/cache out of the old
    # installation. That folder has no marker -- nothing wrote one for it --
    # so adoption has to recognise the contents.
    from finesub_bootstrap.paths import recorded_big_data

    shell = _shell(tmp_path)
    carried = tmp_path / "carried-over"
    (carried / "models").mkdir(parents=True)
    (carried / "models" / "weights.bin").write_bytes(b"expensive")
    (carried / "cache").mkdir()

    assert shell.relocate([str(carried)]) == 0

    assert (carried / "models" / "weights.bin").read_bytes() == b"expensive"
    assert (carried / ".finesub-store.json").is_file()
    assert recorded_big_data(shell.paths.data_root) == carried.resolve()


def test_relocate_still_refuses_a_whole_old_installation(tmp_path: Path) -> None:
    # An installation directory also holds models and cache, but pointing the
    # store at it would put the app and its runtime inside the data root.
    shell = _shell(tmp_path)
    old_install = tmp_path / "finesub-full-0.3.2-win-x64"
    (old_install / "models").mkdir(parents=True)
    (old_install / "runtime").mkdir()
    (old_install / "FineSub Desktop.exe").write_bytes(b"MZ")

    assert shell.relocate([str(old_install)]) == 2


def test_relocate_waits_for_a_running_task(tmp_path: Path) -> None:
    from finesub_bootstrap.paths import ensure_store

    shell = _shell(tmp_path)
    ensure_store(shell.paths)
    shell.paths.tasks.mkdir(parents=True, exist_ok=True)

    with holding_lock(shell.paths.tasks / ".active.lock"):
        assert shell.relocate([str(tmp_path / "elsewhere")]) == 1

    assert not (tmp_path / "elsewhere").exists()


def test_relocate_stays_blocked_until_every_parallel_task_ends(
    tmp_path: Path,
) -> None:
    from finesub_bootstrap.paths import ensure_store

    shell = _shell(tmp_path)
    ensure_store(shell.paths)
    with holding_activity(shell.paths.user_data, lease_id="task-b"):
        with holding_activity(shell.paths.user_data, lease_id="task-a"):
            pass
        assert shell.relocate([str(tmp_path / "elsewhere")]) == 1

    assert not (tmp_path / "elsewhere").exists()


def test_a_run_refreshes_paths_after_another_process_relocates(
    tmp_path: Path,
) -> None:
    from finesub_bootstrap.paths import ensure_store

    stale_shell = _recording_shell(tmp_path)
    relocating_shell = _shell(tmp_path)
    ensure_store(relocating_shell.paths)
    destination = tmp_path / "elsewhere"
    assert relocating_shell.relocate([str(destination)]) == 0

    source = tmp_path / "clip.wav"
    source.write_bytes(b"audio")
    stale_shell.dispatch([str(source)])

    assert stale_shell.paths.tasks.parent == destination.resolve()
    assert len(_task_dirs(stale_shell)) == 1
    assert not (stale_shell.paths.root / "tasks").exists()


def test_relocate_adopts_an_existing_store_without_copying(tmp_path: Path) -> None:
    from finesub_bootstrap.paths import AppPaths, ensure_store, recorded_big_data

    shell = _shell(tmp_path)
    existing = AppPaths.for_root(
        tmp_path / "shared", data_root=shell.paths.data_root
    )
    ensure_store(existing)
    existing.models.mkdir(parents=True, exist_ok=True)
    (existing.models / "weights.bin").write_bytes(b"already here")

    assert shell.relocate([str(existing.big_data)]) == 0

    assert (existing.models / "weights.bin").read_bytes() == b"already here"
    assert recorded_big_data(shell.paths.data_root) == existing.big_data


def test_relocate_records_the_destination_before_it_moves_anything(
    tmp_path: Path,
) -> None:
    """The record must never lag behind the data.

    Within one volume `move_store` is a rename, so the source is released the
    instant it succeeds; recording afterwards meant a crash in between left
    `tasks/` -- which the docs call irreplaceable -- at a location nothing
    pointed at, and the next start looked like a fresh install.
    """
    from finesub_bootstrap.paths import (
        ensure_store,
        recorded_big_data,
        recorded_migration_source,
    )
    from finesub_bootstrap import shell as shell_module

    shell = _shell(tmp_path)
    ensure_store(shell.paths)
    shell.paths.tasks.mkdir(parents=True, exist_ok=True)
    (shell.paths.tasks / "job-1").mkdir()
    data_root = shell.paths.data_root
    source_root = shell.paths.big_data
    destination = (tmp_path / "elsewhere").resolve()

    seen: dict[str, object] = {}
    original = shell_module.move_store

    def watch(source, target, names):
        # What the record says at the exact moment the data starts moving.
        seen["recorded"] = recorded_big_data(data_root)
        seen["migrating_from"] = recorded_migration_source(data_root)
        return original(source, target, names)

    shell_module.move_store = watch
    try:
        assert shell.relocate([str(destination)]) == 0
    finally:
        shell_module.move_store = original

    assert seen["recorded"] == destination, "destination recorded before the move"
    assert seen["migrating_from"] == source_root, "old root kept searchable"
    # ... and the marker is gone once it completed, so resolving is root-level.
    assert recorded_migration_source(data_root) is None
    assert (destination / "tasks" / "job-1").is_dir()


def test_only_a_flag_the_backend_reads_in_any_case_is_recorded_case_folded() -> None:
    assert shell_module._choice_flag(["--device", "CPU"], "--device", ("cuda", "cpu"), any_case=True) == "cpu"
    # The pipeline refuses `--llm-fast ON`: the record does not claim it as `on`.
    assert shell_module._choice_flag(["--llm-fast", "ON"], "--llm-fast", ("auto", "on", "off")) is None
