"""One Codex turn that carries media: `codex app-server` spoken to as `codex exec --json`.

`codex exec` has no way in for audio: `--image` takes a wav and silently drops
it (0.177.3, 2026-12-21). The app-server protocol's `localAudio` input does.
The Codex driver runs this file in place of `codex exec` on a call whose
messages carry an attachment; everything around it -- process tree,
deadlines, event caps, normalizer, usage, audit -- stays the driver's.

    python -I codex_media_turn.py [--ephemeral] <codex> app-server [--config k=v ...] < request.json

stdin holds ``{"thread": thread/start params, "input": turn/start input}``; with
``"resume": "<thread id>"`` the turn goes to that thread instead of a new one.
With ``"video": {...}`` the model also gets the tool `video_read`: a turn takes no
video, so its sound goes in as audio and its pictures are what the model asks
for, the way OpenAI's own `video_read` works (`FrameReader`).
stdout gets the events of `codex exec --json` that turn would have printed;
stderr is Codex's own. Exit 0 on a completed turn, 1 otherwise.

Run by path, so it imports the standard library only.
"""

from __future__ import annotations

import base64
import json
import math
from pathlib import Path
import re
import subprocess
import sys
from typing import Any, Callable, Iterable, Mapping

#: `UserInput` / thread items name things in camelCase, `exec --json` in snake_case.
_CAMEL = re.compile(r"(?<!^)(?=[A-Z])")
#: The user's own message comes back as an item; `exec --json` never prints it.
_SKIPPED_ITEMS = frozenset({"userMessage"})
_RENAMED_ITEMS = {"plan": "todo_list"}
_EXIT_GRACE_SECONDS = 10

VIDEO_TOOL = "video_read"
MAX_FRAMES_PER_READ = 40
#: size -> longest side in pixels.
FRAME_SIZES = {"small": 512, "large": 1280}
RANGE_STEP_SECONDS = 4
_CUTS_AT_ONCE = 4


def frame_tokens(width: float, height: float) -> int:
    """Input tokens of one image: 32 px patches x 1.2 (OpenAI's GPT-6.3 Astra table)."""

    return math.ceil(math.ceil(width / 32) * math.ceil(height / 32) * 1.2)


class FrameReader:
    """`video_read`: frames cut out of the original video at the moments asked for.

    ``video``: ``{"path", "start_seconds", "ffmpeg", "frames_dir", "width", "height", "seconds",
    "budget_tokens"}``: the clip is ``seconds`` long and starts at ``start_seconds`` of ``path``.
    The budget is the call's whole allowance of picture tokens: what the window
    planner reserved for them.
    """

    def __init__(self, video: Mapping[str, Any]) -> None:
        self.video = video
        self.seconds = float(video["seconds"])
        self.left = int(video["budget_tokens"])
        self.reads = 0

    def _size(self, size: str, crop: tuple[float, ...] = (0, 0, 1, 1)) -> tuple[float, float]:
        width = float(self.video["width"]) * (crop[2] - crop[0])
        height = float(self.video["height"]) * (crop[3] - crop[1])
        shrink = min(1.0, FRAME_SIZES[size] / max(width, height))
        return width * shrink, height * shrink

    def spec(self) -> dict[str, Any]:
        small, large = (frame_tokens(*self._size(size)) for size in FRAME_SIZES)
        return {
            "type": "function", "name": VIDEO_TOOL,
            "description": (
                "Returns frames of the attached video clip as images, each after a line with its time in "
                "seconds from the clip's start (the same 0 as the clip's audio, which you already have whole). "
                f"The clip is {self.seconds:.0f} seconds long. Frames are cut at exactly the times you ask for: "
                "name them in `times_seconds`, which need not be evenly spaced, or give a range with "
                "`start_seconds`, `end_seconds` and `every_seconds`. "
                f"size `small` ({FRAME_SIZES['small']} px, about {small} tokens a frame) is for seeing "
                f"what is on screen, `large` ({FRAME_SIZES['large']} px, about {large}) for reading text; `crop` cuts every "
                f"frame to one region and makes `large` cheaper. At most {MAX_FRAMES_PER_READ} frames a read, "
                f"about {self.left} tokens of frames in all."
            ),
            "inputSchema": {
                "type": "object", "additionalProperties": False,
                "properties": {
                    "times_seconds": {"type": "array", "items": {"type": "number", "minimum": 0},
                                      "minItems": 1, "maxItems": MAX_FRAMES_PER_READ,
                                      "description": "the moments to see; instead of a range"},
                    "start_seconds": {"type": "number", "minimum": 0},
                    "end_seconds": {"type": "number", "description": "exclusive"},
                    "every_seconds": {"type": "number", "exclusiveMinimum": 0,
                                      "description": f"seconds between frames of a range (default {RANGE_STEP_SECONDS})"},
                    "size": {"type": "string", "enum": list(FRAME_SIZES), "description": "default small"},
                    "crop": {"type": "array", "items": {"type": "number", "minimum": 0, "maximum": 1},
                             "minItems": 4, "maxItems": 4,
                             "description": "[left, top, right, bottom] as fractions of the frame"},
                },
            },
        }

    def _times(self, args: Mapping[str, Any]) -> list[float]:
        if args.get("times_seconds"):
            if "start_seconds" in args or "end_seconds" in args:
                raise ValueError("give times_seconds or a range, not both")
            times = sorted({float(t) for t in args["times_seconds"]})
            outside = [t for t in times if not 0 <= t < self.seconds]
            if outside:
                raise ValueError(f"no frame at {', '.join(f'{t:g}' for t in outside)} s; the clip is {self.seconds:.0f} s long")
            count = len(times)
        else:
            if "start_seconds" not in args or "end_seconds" not in args:
                raise ValueError("give times_seconds, or start_seconds and end_seconds")
            start, end = max(0.0, float(args["start_seconds"])), min(float(args["end_seconds"]), self.seconds)
            every = float(args.get("every_seconds") or RANGE_STEP_SECONDS)
            if every <= 0:
                raise ValueError("every_seconds must be above 0")
            if not start < end:
                raise ValueError(f"no frame between {float(args['start_seconds']):g} and {float(args['end_seconds']):g} s; "
                                 f"the clip is {self.seconds:.0f} s long")
            count = math.ceil((end - start) / every - 1e-9)
            times = [start + k * every for k in range(min(count, MAX_FRAMES_PER_READ))]
        if count > MAX_FRAMES_PER_READ:
            raise ValueError(f"{count} frames, over the {MAX_FRAMES_PER_READ} a read returns: "
                             "ask for fewer, or raise every_seconds")
        return times

    def _cut(self, times: list[float], picture: str, frames: list[Path]) -> list[float]:
        """Write the first frame at or after each of ``times``; the times that gave none. ffmpeg's words go to our
        stderr. At any usual frame rate that is the frame on screen; a source that holds one frame for seconds gives
        its next one."""

        missing = []
        for k in range(0, len(times), _CUTS_AT_ONCE):
            batch = [
                (seconds, frame, subprocess.Popen(
                    [self.video["ffmpeg"], "-nostdin", "-v", "error", "-y",
                     "-ss", f"{float(self.video['start_seconds']) + seconds:.3f}", "-i", self.video["path"],
                     "-map", "0:v:0", "-frames:v", "1", "-vf", picture, "-q:v", "3", str(frame)],
                    stdout=subprocess.DEVNULL, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)))
                for seconds, frame in zip(times[k:k + _CUTS_AT_ONCE], frames[k:k + _CUTS_AT_ONCE])
            ]
            missing += [seconds for seconds, frame, cut in batch if cut.wait() or not frame.is_file()]
        return missing

    def read(self, args: Mapping[str, Any]) -> list[dict[str, str]]:
        """The reply's content items; ValueError says what to ask for instead."""

        times = self._times(args)
        size = str(args.get("size") or "small")
        if size not in FRAME_SIZES:
            raise ValueError(f"size must be one of {', '.join(FRAME_SIZES)}")
        crop = tuple(float(x) for x in args.get("crop") or (0, 0, 1, 1))
        if len(crop) != 4 or not (0 <= crop[0] < crop[2] <= 1 and 0 <= crop[1] < crop[3] <= 1):
            raise ValueError("crop must be [left, top, right, bottom] with 0 <= left < right <= 1 and 0 <= top < bottom <= 1")
        side = FRAME_SIZES[size]
        cost = len(times) * frame_tokens(*self._size(size, crop))
        if cost > self.left:
            raise ValueError(f"about {cost} tokens of frames, {self.left} left: ask for fewer frames, a crop or small ones")
        self.reads += 1
        out = Path(self.video["frames_dir"])
        out.mkdir(parents=True, exist_ok=True)
        picture = (
            f"crop=iw*{crop[2] - crop[0]:.4f}:ih*{crop[3] - crop[1]:.4f}:iw*{crop[0]:.4f}:ih*{crop[1]:.4f},"
            f"scale='min(iw,{side})':'min(ih,{side})':force_original_aspect_ratio=decrease"
        )
        frames = [out / f"read{self.reads:02d}-{k:03d}.jpg" for k in range(1, len(times) + 1)]
        missing = self._cut(times, picture, frames)
        if missing:
            raise ValueError(f"no frame could be cut at {', '.join(f'{t:g}' for t in missing)} s: "
                             "the picture may end before the sound; ask for the other times")
        self.left -= cost
        items: list[dict[str, str]] = []
        for seconds, frame in zip(times, frames):
            items.append({"type": "inputText", "text": f"{seconds:g} s"})
            items.append({"type": "inputImage",
                          "imageUrl": "data:image/jpeg;base64," + base64.b64encode(frame.read_bytes()).decode("ascii")})
        return items

    def answer(self, params: Mapping[str, Any]) -> dict[str, Any]:
        """The response to an `item/tool/call`; a refusal is text the model can act on."""

        if params.get("tool") != VIDEO_TOOL:
            return {"success": False, "contentItems": [{"type": "inputText", "text": "no such tool"}]}
        try:
            return {"success": True, "contentItems": self.read(params.get("arguments") or {})}
        except (KeyError, TypeError, ValueError, OSError) as exc:
            return {"success": False, "contentItems": [{"type": "inputText", "text": f"video_read: {exc}"}]}


def exec_item(item: Mapping[str, Any]) -> dict[str, Any] | None:
    """A thread item as `exec --json` prints it, None for one it does not print."""

    kind = str(item.get("type") or "")
    if kind in _SKIPPED_ITEMS:
        return None
    name = _RENAMED_ITEMS.get(kind) or _CAMEL.sub("_", kind).lower()
    row: dict[str, Any] = {"id": item.get("id"), "type": name}
    for key in ("text", "status", "query", "action", "command", "server", "tool", "arguments"):
        if key in item:
            row[key] = item[key]
    return row


def exec_usage(total: Mapping[str, Any]) -> dict[str, int]:
    return {
        "input_tokens": int(total.get("inputTokens") or 0),
        "cached_input_tokens": int(total.get("cachedInputTokens") or 0),
        "cache_write_input_tokens": int(total.get("cacheWriteInputTokens") or 0),
        "output_tokens": int(total.get("outputTokens") or 0),
        "reasoning_output_tokens": int(total.get("reasoningOutputTokens") or 0),
    }


def _message(error: Any) -> str:
    if isinstance(error, Mapping):
        return str(error.get("message") or error)
    return str(error or "")


def converse(
    request: Mapping[str, Any],
    incoming: Iterable[Mapping[str, Any]],
    send: Callable[[Mapping[str, Any]], None],
    emit: Callable[[Mapping[str, Any]], None],
) -> bool:
    """Drive one turn over the protocol; True when it completed.

    Ids 1, 2 and 3 are the handshake, the thread and the turn. A request from
    the server (an approval, a login refresh) is refused: nobody is here to
    answer, and an unanswered one would hang the turn. A call of `video_read`
    is the one it gets answered.
    """

    frames = FrameReader(request["video"]) if request.get("video") else None

    def fail(message: str) -> bool:
        emit({"type": "turn.failed", "error": {"message": message}})
        return False

    usage: dict[str, int] = {}
    send({"id": 1, "method": "initialize", "params": {
        "clientInfo": {"name": "finesub", "version": "1"},
        "capabilities": {"experimentalApi": True}}})
    for message in incoming:
        method, params = message.get("method"), message.get("params") or {}
        if method == "item/tool/call" and "id" in message and frames is not None:
            send({"id": message["id"], "result": frames.answer(params)})
        elif method and "id" in message:
            send({"id": message["id"], "error": {"code": -32601, "message": "not available"}})
        elif "error" in message and "id" in message:
            return fail(_message(message["error"]))
        elif message.get("id") == 1:
            send({"method": "initialized"})
            resume = str(request.get("resume") or "")
            thread = dict(request["thread"])
            if resume:
                thread.pop("ephemeral", None)  # `thread/resume` has no such field
                send({"id": 2, "method": "thread/resume", "params": {**thread, "threadId": resume}})
            else:
                if frames is not None:
                    thread["dynamicTools"] = [frames.spec()]
                send({"id": 2, "method": "thread/start", "params": thread})
        elif message.get("id") == 2:
            thread_id = message["result"]["thread"]["id"]
            emit({"type": "thread.started", "thread_id": thread_id})
            send({"id": 3, "method": "turn/start",
                  "params": {"threadId": thread_id, "input": request["input"]}})
        elif method == "turn/started":
            emit({"type": "turn.started"})
        elif method in ("item/started", "item/completed"):
            item = exec_item(params.get("item") or {})
            if item is not None:
                emit({"type": method.replace("/", "."), "item": item})
        elif method == "thread/tokenUsage/updated":
            usage = exec_usage((params.get("tokenUsage") or {}).get("total") or {})
        elif method == "error":
            # One Codex retries by itself is a diagnostic; the last one is
            # repeated in the failed turn.
            emit({"type": "item.completed",
                  "item": {"type": "error", "message": _message(params.get("error"))}})
        elif method == "turn/completed":
            turn = params.get("turn") or {}
            if turn.get("status") != "completed":
                return fail(_message(turn.get("error")) or f"turn {turn.get('status')}")
            emit({"type": "turn.completed", "usage": usage})
            return True
    return fail("codex app-server ended before the turn did")


def main(argv: list[str]) -> int:
    request = json.loads(sys.stdin.buffer.read().decode("utf-8"))
    if argv[0] == "--ephemeral":
        argv = argv[1:]
        request["thread"]["ephemeral"] = True
    server = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                              creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    assert server.stdin is not None and server.stdout is not None

    def send(message: Mapping[str, Any]) -> None:
        server.stdin.write(json.dumps(message, ensure_ascii=False).encode("utf-8") + b"\n")
        server.stdin.flush()

    def emit(event: Mapping[str, Any]) -> None:
        sys.stdout.buffer.write(json.dumps(event, ensure_ascii=False).encode("utf-8") + b"\n")
        sys.stdout.buffer.flush()

    try:
        completed = converse(
            request, (json.loads(line) for line in server.stdout if line.strip()), send, emit
        )
        # End of input lets it write the session out before it leaves.
        server.stdin.close()
        try:
            server.wait(timeout=_EXIT_GRACE_SECONDS)
        except subprocess.TimeoutExpired:
            pass
    finally:
        if server.poll() is None:
            server.kill()
    return 0 if completed else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
