"""Codex with audio or video: the app-server turn in place of `codex exec`, and what the driver hands it."""

from __future__ import annotations

import base64
import json
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

from finesub.llm.agent import codex_media_turn
from finesub.llm.agent.local_agent import (
    CodexDriverConfig,
    CodexLocalAgentDriver,
    LocalAgentPolicyViolationError,
    LocalAgentTransientError,
    LocalAgentUnavailableError,
)

THREAD = "11111111-2222-3333-4444-555555555555"
FAKE_CODEX = r'''
import json, os, sys
from pathlib import Path
args = sys.argv[1:]
here = Path(__file__).parent
if "--version" in args:
    print("codex-cli 0.177.3"); raise SystemExit(0)
if "--help" in args:
    print("SESSION_ID --json --ephemeral --sandbox read-only --search --ignore-user-config --ignore-rules"); raise SystemExit(0)
if args[:2] == ["features", "list"]:
    print("plugins  stable  true"); raise SystemExit(0)
if args[-2:] == ["login", "status"]:
    print("Logged in using ChatGPT"); raise SystemExit(0)
if args[:3] == ["debug", "models", "--bundled"]:
    print(json.dumps({"models": [{"slug": "ears", "input_modalities": ["text", "audio"]},
                                 {"slug": "deaf", "input_modalities": ["text", "image"]},
                                 {"slug": "both", "input_modalities": ["text", "image", "audio"]}]})); raise SystemExit(0)
if "app-server" not in args:  # `exec resume`
    stdin = sys.stdin.buffer.read().decode("utf-8")
    (here / "exec.json").write_text(json.dumps({"args": args, "stdin": stdin}), encoding="utf-8")
    for e in ({"type": "thread.started", "thread_id": "THREAD"}, {"type": "turn.started"},
              {"type": "item.completed", "item": {"type": "agent_message", "text": "repaired"}},
              {"type": "turn.completed", "usage": {"input_tokens": 100, "output_tokens": 9}}):
        print(json.dumps(e))
    raise SystemExit(0)
seen = []
def say(m): print(json.dumps(m), flush=True)
for line in sys.stdin:
    m = json.loads(line); seen.append(m)
    if m["method"] == "initialize": say({"id": m["id"], "result": {}})
    if m["method"] in ("thread/start", "thread/resume"): say({"id": m["id"], "result": {"thread": {"id": "THREAD"}}})
    if m["method"] == "turn/start":
        (here / "server.json").write_text(json.dumps({"args": args, "seen": seen, "home": os.environ.get("CODEX_HOME")}),
                                          encoding="utf-8")
        say({"method": "turn/started", "params": {}})
        if "COMPACT" in json.dumps(m):
            say({"method": "item/completed", "params": {"item": {"type": "contextCompaction", "id": "z"}}})
        if "FAIL" in json.dumps(m):
            say({"method": "turn/completed", "params": {"turn": {"status": "failed", "error": {"message": "usage limit"}}}})
            continue
        say({"method": "item/completed", "params": {"item": {"type": "userMessage", "id": "u"}}})
        if "dynamicTools" in seen[-2]["params"]:
            call = {"tool": "video_read", "arguments": {"start_seconds": 0, "end_seconds": 8}}
            say({"id": 70, "method": "item/tool/call", "params": {**call, "callId": "c"}})
            (here / "frames.json").write_text(sys.stdin.readline(), encoding="utf-8")
            say({"method": "item/completed", "params": {"item": {"type": "dynamicToolCall", "id": "c", **call}}})
        say({"method": "item/completed", "params": {"item": {"type": "agentMessage", "id": "a", "text": "heard"}}})
        say({"method": "thread/tokenUsage/updated", "params": {"tokenUsage": {"total": {
            "inputTokens": 50, "cachedInputTokens": 20, "outputTokens": 7, "reasoningOutputTokens": 3}}}})
        say({"method": "turn/completed", "params": {"turn": {"status": "completed"}}})
'''.replace("THREAD", THREAD)


def _pieces(out: Path, rows: list[tuple[str, float, float]]) -> list[tuple[Path, float, float]]:
    out.mkdir(parents=True, exist_ok=True)
    for name, _start, _end in rows:
        (out / name).write_bytes(b"m4a")
    return [(out / name, start, end) for name, start, end in rows]


@pytest.fixture
def driver(tmp_path, monkeypatch):
    fake = tmp_path / "fake_codex.py"
    fake.write_text(FAKE_CODEX, encoding="utf-8")
    home = tmp_path / "login"
    home.mkdir()
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "user-codex"))
    monkeypatch.setattr("finesub.paths.resolve_codex_login_home", lambda: home)
    monkeypatch.setattr(
        "finesub.media.ffmpeg.split_audio_for_codex",
        lambda source, out, stem, speech=(): _pieces(out, [(f"{stem}.m4a", 0.0, 60.0)]),
    )

    def make(model: str = "ears") -> CodexLocalAgentDriver:
        built = CodexLocalAgentDriver(CodexDriverConfig(
            command=(sys.executable, str(fake)), model=model, timeout_seconds=30))
        built.capsules.runtime_root = str(tmp_path / "episodes")
        return built

    make.home = home  # type: ignore[attr-defined]
    return make


def _messages(tmp_path: Path, text: str = "judge", mime: str = "audio/aac") -> list[dict]:
    clip = tmp_path / "clip.aac"
    clip.write_bytes(b"adts")
    return [{"role": "user", "content": [
        {"type": "text", "text": text},
        {"type": "file", "file": {"filename": "clip.aac", "format": mime, "local_path": str(clip)}}]}]


def test_audio_goes_through_the_app_server_and_a_repair_resumes_that_thread(driver, tmp_path) -> None:
    codex = driver()
    scope = {"task": "correction", "session_scope": "assignment", "conversation_key": "w1"}
    first = codex.run(_messages(tmp_path), reasoning_effort="medium", **scope)
    assert first.content == "heard"
    assert first.conversation_handle == THREAD
    assert first.usage["input_tokens"] == 50 and first.usage["reasoning_output_tokens"] == 3
    sent = json.loads((tmp_path / "server.json").read_text(encoding="utf-8"))
    assert Path(sent["home"]) == driver.home
    assert 'model_reasoning_effort="medium"' in sent["args"] and "plugins" in sent["args"]
    start, turn = sent["seen"][-2]["params"], sent["seen"][-1]["params"]["input"]
    assert start["sandbox"] == "read-only" and "ephemeral" not in start
    assert [part["type"] for part in turn] == ["text", "text", "localAudio"]
    assert turn[1]["text"] == "attachment-01.m4a" == Path(turn[2]["path"]).name
    # The model reads the attachment's name in its message, not a path of this machine.
    assert "attachment-01.m4a" in turn[0]["text"] and "clip.aac" not in turn[0]["text"]

    again = codex.run(_messages(tmp_path), conversation_handle=first.conversation_handle,
                      previous_output="heard", validation_errors=("row 3",), **scope)
    assert again.content == "repaired"
    resumed = json.loads((tmp_path / "exec.json").read_text(encoding="utf-8"))
    assert "resume" in resumed["args"] and THREAD in resumed["args"]
    assert "attachment-01.m4a" in resumed["stdin"] and "clip.aac" not in resumed["stdin"]


def test_sound_too_long_for_one_recording_goes_in_pieces_with_their_places(driver, tmp_path, monkeypatch) -> None:
    asked = []

    def split(source, out, stem, speech=()):
        asked.append(speech)
        return _pieces(out, [(f"{stem}-p1.m4a", 0.0, 700.5), (f"{stem}-p2.m4a", 700.5, 1380.0)])

    monkeypatch.setattr("finesub.media.ffmpeg.split_audio_for_codex", split)
    messages = _messages(tmp_path)
    messages[0]["content"][1]["file"]["speech_spans"] = [[1.0, 2.0]]
    driver().run(messages, task="judge")
    turn = json.loads((tmp_path / "server.json").read_text(encoding="utf-8"))["seen"][-1]["params"]["input"]
    assert asked == [[(1.0, 2.0)]]
    assert [part["type"] for part in turn] == ["text", "text", "text", "localAudio", "text", "localAudio"]
    assert "attachment-01.m4a" in turn[0]["text"] and "attachment-01.m4a 的声音" in turn[1]["text"]
    assert "`attachment-01-p2.m4a` 是整段的 700.5–1380.0 秒" in turn[1]["text"]
    assert [turn[2]["text"], turn[4]["text"]] == ["attachment-01-p1.m4a", "attachment-01-p2.m4a"]
    assert [Path(part["path"]).name for part in turn if part["type"] == "localAudio"] == [turn[2]["text"], turn[4]["text"]]


def test_codex_dropping_the_oldest_audio_of_a_conversation_is_no_violation(driver, tmp_path) -> None:
    assert driver().run(_messages(tmp_path, text="COMPACT"), task="judge").content == "heard"


def test_a_one_off_call_leaves_no_session(driver, tmp_path) -> None:
    driver().run(_messages(tmp_path), task="judge")
    sent = json.loads((tmp_path / "server.json").read_text(encoding="utf-8"))
    assert sent["seen"][-2]["params"]["ephemeral"] is True


@pytest.mark.parametrize("model, mime, error, says", [
    ("deaf", "audio/aac", LocalAgentUnavailableError, "no audio input"),
    ("ears", "image/png", LocalAgentPolicyViolationError, "not audio/video"),
])
def test_what_codex_would_drop_silently_is_refused(driver, tmp_path, model, mime, error, says) -> None:
    with pytest.raises(error, match=says):
        driver(model).run(_messages(tmp_path, mime=mime), task="judge")


def test_audio_is_refused_from_the_users_own_home(driver, tmp_path, monkeypatch) -> None:
    monkeypatch.setattr("finesub.paths.resolve_codex_login_home", lambda: None)
    with pytest.raises(LocalAgentUnavailableError, match="agent.codex_login|agent-codex-login"):
        driver().run(_messages(tmp_path), task="judge")


def test_a_failed_turn_is_a_failed_call(driver, tmp_path) -> None:
    with pytest.raises(LocalAgentTransientError, match="status 1"):
        driver().run(_messages(tmp_path, text="FAIL"), task="judge")


WINDOW_START = 8.0


@pytest.fixture(scope="module")
def clip(tmp_path_factory) -> Path:
    """A 24 s window clip as production cuts it, 8 s into the video beside it; every second has its own grey."""

    if shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None:  # CI's Linux job has neither
        pytest.skip("ffmpeg/ffprobe not on PATH")
    from finesub.media.ffmpeg import extract_video_clip

    folder = tmp_path_factory.mktemp("clip")
    source = folder / "source.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "color=black:s=1280x720:r=10:d=40",
                    "-f", "lavfi", "-i", "sine=d=40", "-vf", "geq=lum='20+floor(T)*5':cb=128:cr=128",
                    "-c:v", "libx264", "-c:a", "aac", str(source)], check=True)
    extract_video_clip(source, WINDOW_START, WINDOW_START + 24.0, folder / "window.mp4")
    return folder / "window.mp4"


def _video_messages(clip: Path) -> list[dict]:
    return [{"role": "user", "content": [{"type": "text", "text": "correct"}, {"type": "file", "file": {
        "filename": "w.mp4", "format": "video/mp4", "local_path": str(clip), "agy_prepared": True,
        "source_video": {"path": str(clip.with_name("source.mp4")), "start_seconds": WINDOW_START}}}]}]


def test_a_video_goes_as_its_sound_and_a_tool_that_reads_its_frames(driver, tmp_path, clip) -> None:
    done = driver("both").run(_video_messages(clip), task="correction")
    assert done.content == "heard"
    seen = json.loads((tmp_path / "server.json").read_text(encoding="utf-8"))["seen"]
    turn = seen[-1]["params"]["input"]
    assert [part["type"] for part in turn] == ["text", "text", "localAudio"]
    assert turn[1]["text"] == "attachment-01.mp4" and Path(turn[2]["path"]).name == "attachment-01.m4a"
    assert "video_read" in turn[0]["text"] and "w.mp4" not in turn[0]["text"]
    assert [tool["name"] for tool in seen[-2]["params"]["dynamicTools"]] == ["video_read"]
    reply = json.loads((tmp_path / "frames.json").read_text(encoding="utf-8"))
    assert reply["id"] == 70 and reply["result"]["success"] is True
    assert [item["type"] for item in reply["result"]["contentItems"]] == ["inputText", "inputImage"] * 2


def test_a_video_needs_a_model_that_sees(driver, clip) -> None:
    with pytest.raises(LocalAgentUnavailableError, match="no image input"):
        driver("ears").run(_video_messages(clip), task="correction")


def _reader(clip: Path, folder: Path, budget: int = 5000, seconds: float = 24.0) -> codex_media_turn.FrameReader:
    from finesub.media.ffmpeg import resolve_ffmpeg

    return codex_media_turn.FrameReader({
        "path": str(clip.with_name("source.mp4")), "start_seconds": WINDOW_START, "ffmpeg": resolve_ffmpeg(),
        "frames_dir": str(folder / "frames"), "width": 1280, "height": 720, "seconds": seconds, "budget_tokens": budget})


def _grey(image_url: str, folder: Path) -> tuple[int, int, int]:
    """(width, height, middle pixel) of a returned frame."""

    from finesub.media.ffmpeg import probe_video_size

    path = folder / "frame.jpg"
    path.write_bytes(base64.b64decode(image_url.partition(",")[2]))
    pixels = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-f", "rawvideo", "-pix_fmt", "gray", "-"],
                            capture_output=True, check=True).stdout
    width, height = probe_video_size(path)
    return width, height, pixels[height // 2 * width + width // 2]


@pytest.mark.parametrize("asked, times", [
    ({"times_seconds": [21.5, 1.5, 2.5]}, [1.5, 2.5, 21.5]),
    ({"start_seconds": 4, "end_seconds": 24, "every_seconds": 8}, [4, 12, 20]),
    ({"start_seconds": 1.5, "end_seconds": 3, "every_seconds": 0.5}, [1.5, 2, 2.5]),
    ({"start_seconds": 16, "end_seconds": 99}, [16, 20]),
])
def test_the_frames_read_are_the_originals_at_the_times_asked_for(tmp_path, clip, asked, times) -> None:
    items = _reader(clip, tmp_path).read(asked)
    assert [item["text"] for item in items[::2]] == [f"{t:g} s" for t in times]
    frames = [_grey(item["imageUrl"], tmp_path) for item in items[1::2]]
    assert {frame[:2] for frame in frames} == {(512, 288)}
    # Limited-range luma, read back as full-range grey.
    shades = [(20 + int(WINDOW_START + t) * 5 - 16) * 255 / 219 for t in times]
    assert [frame[2] for frame in frames] == pytest.approx(shades, abs=2.5)


def test_a_crop_keeps_the_originals_pixels(tmp_path, clip) -> None:
    crop = _reader(clip, tmp_path).read({"times_seconds": [0], "size": "large", "crop": [0.5, 0, 1, 0.5]})
    assert _grey(crop[1]["imageUrl"], tmp_path)[:2] == (640, 360)


@pytest.mark.parametrize("asked, says", [
    ({"start_seconds": 90, "end_seconds": 99}, "24 s long"),
    ({"start_seconds": 8, "end_seconds": 8}, "no frame"),
    ({"times_seconds": [3, 24, 30]}, "no frame at 24, 30 s"),
    ({"times_seconds": [3], "start_seconds": 0, "end_seconds": 9}, "not both"),
    ({"start_seconds": 0, "end_seconds": 24, "every_seconds": 0.1}, "240 frames"),
    ({"start_seconds": 0, "end_seconds": 24, "size": "huge"}, "size must be"),
    ({"start_seconds": 0, "end_seconds": 24, "crop": [0.5, 0, 0.5, 1]}, "crop must be"),
    ({"start_seconds": 0, "end_seconds": 24, "size": "large"}, "left"),
    ({"end_seconds": 24}, "start_seconds"),
])
def test_a_read_it_cannot_serve_is_said_in_words_and_costs_nothing(tmp_path, clip, asked, says) -> None:
    reader = _reader(clip, tmp_path)
    answer = reader.answer({"tool": "video_read", "arguments": asked})
    assert answer["success"] is False and says in answer["contentItems"][0]["text"]
    assert reader.left == 5000


def test_a_moment_after_the_picture_ended_is_named(tmp_path, clip) -> None:
    answer = _reader(clip, tmp_path, seconds=60.0).answer(
        {"tool": "video_read", "arguments": {"times_seconds": [3, 50]}})
    assert answer["success"] is False and "cut at 50 s: the picture may end" in answer["contentItems"][0]["text"]


def test_the_picture_budget_runs_out(tmp_path, clip) -> None:
    reader = _reader(clip, tmp_path, budget=400)
    ask = {"tool": "video_read", "arguments": {"start_seconds": 0, "end_seconds": 8}}
    assert reader.answer(ask)["success"] is True
    assert reader.left == 400 - 2 * codex_media_turn.frame_tokens(512, 288)
    assert reader.answer(ask)["success"] is False


def test_converse_refuses_a_server_request_and_reports_a_server_that_left() -> None:
    sent, events = [], []
    incoming = [{"id": 1, "result": {}}, {"id": 2, "result": {"thread": {"id": "t"}}},
                {"id": 9, "method": "item/commandExecution/requestApproval", "params": {}}]
    assert codex_media_turn.converse({"thread": {}, "input": []}, incoming, sent.append, events.append) is False
    assert sent[-1]["id"] == 9 and "error" in sent[-1]
    assert events[-1]["type"] == "turn.failed"


def test_an_action_item_keeps_the_name_the_policy_check_forbids() -> None:
    assert codex_media_turn.exec_item({"type": "commandExecution", "command": "dir"})["type"] == "command_execution"
