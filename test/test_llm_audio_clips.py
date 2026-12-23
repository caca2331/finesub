from __future__ import annotations

import shutil
from dataclasses import dataclass

import pytest

from finesub.media.clips import (
    CLIP_EDGE_PAD_SECONDS,
    CLIP_PAD_SECONDS,
    CLIP_AUDIO_SUFFIX,
    CLIP_VIDEO_SUFFIX,
    compute_clip_range,
    default_clip_path,
    default_video_clip_path,
    extract_window_clip,
)
from finesub.media.ffmpeg import (
    AUDIO_CODEC_ARGS,
    VIDEO_ENCODER_ARGS,
    build_audio_clip_command,
    build_video_clip_command,
    audio_cuts,
    agy_media_cuts,
    containerize_audio_for_agy,
    containerize_audio_for_codex,
    extract_audio_clip,
    probe_media_duration,
    split_audio_for_agy,
    split_video_for_agy,
)


@dataclass(frozen=True)
class Seg:
    id: str
    start: float
    end: float


def test_compute_clip_range_pads_interior_windows_by_5s() -> None:
    segments = [Seg("10", 100.0, 101.0), Seg("11", 130.0, 131.0)]

    clip_start, clip_end = compute_clip_range(
        segments, global_first_id="1", global_last_id="99", audio_duration=1000.0
    )

    assert clip_start == pytest.approx(100.0 - CLIP_PAD_SECONDS)
    assert clip_end == pytest.approx(131.0 + CLIP_PAD_SECONDS)


def test_compute_clip_range_uses_60s_edge_pads_with_clamping() -> None:
    segments = [Seg("1", 10.0, 11.0), Seg("2", 50.0, 51.0)]

    clip_start, clip_end = compute_clip_range(
        segments, global_first_id="1", global_last_id="99", audio_duration=1000.0
    )
    assert clip_start == 0.0
    assert clip_end == pytest.approx(51.0 + CLIP_PAD_SECONDS)

    clip_start, clip_end = compute_clip_range(
        segments, global_first_id="0", global_last_id="2", audio_duration=80.0
    )
    assert clip_start == pytest.approx(10.0 - CLIP_PAD_SECONDS)
    assert clip_end == 80.0

    clip_start, clip_end = compute_clip_range(
        segments, global_first_id="0", global_last_id="2", audio_duration=1000.0
    )
    assert clip_end == pytest.approx(51.0 + CLIP_EDGE_PAD_SECONDS)


def test_compute_clip_range_never_cuts_below_last_segment_end() -> None:
    segments = [Seg("5", 10.0, 20.5)]

    _clip_start, clip_end = compute_clip_range(
        segments, global_first_id="0", global_last_id="9", audio_duration=20.0
    )

    assert clip_end == 20.5


def test_compute_clip_range_rejects_empty_window() -> None:
    with pytest.raises(ValueError):
        compute_clip_range([], global_first_id="1", global_last_id="2")


def test_default_clip_path_uses_chunk_id(tmp_path) -> None:
    assert default_clip_path(tmp_path, "0001-a").name == f"0001-a{CLIP_AUDIO_SUFFIX}"


def test_default_video_clip_path_uses_mp4(tmp_path) -> None:
    assert default_video_clip_path(tmp_path, "0001").name == f"0001{CLIP_VIDEO_SUFFIX}"


def test_build_audio_clip_command_uses_aac_mono_16k_32k(tmp_path) -> None:
    src = tmp_path / "input.wav"
    out = tmp_path / "0001.aac"
    cmd = build_audio_clip_command("ffmpeg", src, 10.0, 20.0, out)

    assert cmd[:4] == ["ffmpeg", "-y", "-nostdin", "-ss"]
    assert "-i" in cmd and str(src) in cmd
    assert "-t" in cmd and "10.000" in cmd
    assert "-vn" in cmd
    assert cmd[-len(AUDIO_CODEC_ARGS) - 1 : -1] == AUDIO_CODEC_ARGS
    assert cmd[-1] == str(out)


def test_build_video_clip_command_includes_hwaccel_filters_and_faststart(tmp_path) -> None:
    src = tmp_path / "input.mp4"
    out = tmp_path / "0001.mp4"
    cmd = build_video_clip_command(
        "ffmpeg", src, 1500.0, 2700.0, out, hwaccel="auto"
    )

    assert "-hwaccel" in cmd and "auto" in cmd
    assert "-map" in cmd and "0:v:0" in cmd and "0:a:0?" in cmd
    joined = " ".join(cmd)
    assert "-vf" in cmd and "fps=fps=0.25" in joined
    assert "-af" in cmd and "aresample=16000" in joined
    assert "-movflags" in cmd and "+faststart" in cmd
    assert VIDEO_ENCODER_ARGS[0] in cmd


def test_a_video_clip_takes_its_sound_from_another_audio_file_over_the_same_span(tmp_path) -> None:
    """`--llm-video` beside the transcribed audio: the model hears what was transcribed (owner 2026-11-10, 2026-12-01)."""
    video, audio, out = tmp_path / "v.mp4", tmp_path / "a.wav", tmp_path / "0001.mp4"
    cmd = build_video_clip_command("ffmpeg", video, 1500.0, 2700.0, out, audio_path=audio)

    inputs = [i for i, arg in enumerate(cmd) if arg == "-i"]
    assert [cmd[i + 1] for i in inputs] == [str(video), str(audio)]
    assert all(cmd[i - 2:i] == ["-ss", "1500.000"] for i in inputs)  # both cut at the same start
    maps = [cmd[i + 1] for i, arg in enumerate(cmd) if arg == "-map"]
    assert maps == ["0:v:0", "1:a:0"]


def test_a_video_clip_keeps_the_videos_own_sound_when_the_audio_is_the_same_file(monkeypatch, tmp_path) -> None:
    from finesub.media.ffmpeg import extract_video_clip

    video, wav, out = tmp_path / "v.mp4", tmp_path / "a.wav", tmp_path / "0001.mp4"
    video.write_bytes(b"x")
    wav.write_bytes(b"x")
    commands: list[list[str]] = []
    monkeypatch.setattr("finesub.media.ffmpeg._run_ffmpeg", commands.append)
    extract_video_clip(video, 0.0, 1.0, out, audio_path=tmp_path / "." / "v.mp4", ffmpeg="ffmpeg")
    extract_video_clip(video, 0.0, 1.0, out, audio_path=wav, ffmpeg="ffmpeg")

    assert [cmd.count("-i") for cmd in commands] == [1, 2]
    assert "0:a:0?" in commands[0] and "1:a:0" in commands[1]


def test_extract_window_clip_rejects_empty_range(tmp_path) -> None:
    src = tmp_path / "src.wav"
    src.write_bytes(b"not used")

    with pytest.raises(ValueError):
        extract_window_clip(src, 1.0, 1.0, tmp_path / "out.aac")


def test_extract_audio_clip_invokes_ffmpeg(monkeypatch, tmp_path) -> None:
    src = tmp_path / "src.wav"
    src.write_bytes(b"x")
    out = tmp_path / "clips" / "0001.aac"
    captured: list[list[str]] = []

    def fake_run(args, **kwargs):
        captured.append(args)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(b"fake")
        return type("R", (), {"returncode": 0, "stdout": "", "stderr": ""})()

    monkeypatch.setattr("finesub.media.ffmpeg.subprocess.run", fake_run)
    result = extract_audio_clip(src, 0.5, 1.5, out, ffmpeg="ffmpeg")

    assert result == out
    assert captured
    assert captured[0][-len(AUDIO_CODEC_ARGS) - 1 : -1] == AUDIO_CODEC_ARGS


def test_probe_media_duration_uses_ffprobe(monkeypatch, tmp_path) -> None:
    src = tmp_path / "audio.wav"
    src.write_bytes(b"x")

    def fake_run(args, **kwargs):
        return type("R", (), {"returncode": 0, "stdout": "123.456\n", "stderr": ""})()

    monkeypatch.setattr("finesub.media.ffmpeg.subprocess.run", fake_run)
    assert probe_media_duration(src, ffprobe="ffprobe") == pytest.approx(123.456)


@pytest.mark.skipif(
    shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None,
    reason="ffmpeg/ffprobe not on PATH",
)
def test_agy_audio_container_keeps_full_audio_with_one_video_frame(tmp_path) -> None:
    ffmpeg = shutil.which("ffmpeg")
    ffprobe = shutil.which("ffprobe")
    assert ffmpeg and ffprobe
    src = tmp_path / "two-seconds.wav"
    subprocess = pytest.importorskip("subprocess")
    subprocess.run(
        [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:duration=2",
            str(src),
        ],
        check=True,
    )
    out = containerize_audio_for_agy(src, tmp_path / "agy.mp4", ffmpeg=ffmpeg)
    duration = float(
        subprocess.run(
            [
                ffprobe,
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "default=nw=1:nk=1",
                str(out),
            ],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    )
    frames = int(
        subprocess.run(
            [
                ffprobe,
                "-v",
                "error",
                "-count_frames",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=nb_read_frames",
                "-of",
                "default=nw=1:nk=1",
                str(out),
            ],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    )
    assert duration == pytest.approx(2.0, abs=0.1)
    assert frames == 1


@pytest.mark.skipif(
    shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None,
    reason="ffmpeg/ffprobe not on PATH",
)
@pytest.mark.parametrize("first, second", [("anoisesrc=r=16000:d=4:a=0.5", "anullsrc=r=16000:cl=mono:d=4"),
                                           ("anullsrc=r=16000:cl=mono:d=4", "anoisesrc=r=16000:d=4:a=0.5")])
def test_agy_audio_container_spans_raw_adts_by_its_decoded_length(tmp_path, first, second) -> None:
    """ffprobe reads these 8 s of raw ADTS as about 4 s (loud start) and 100 s
    (quiet start); the container must hold all of it and no more."""
    import subprocess

    from finesub.media.ffmpeg import decode_pcm16k

    ffmpeg = shutil.which("ffmpeg")
    src = tmp_path / "clip.aac"
    subprocess.run([ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-f", "lavfi", "-i", first, "-f", "lavfi",
                    "-i", second, "-filter_complex", "[0][1]concat=n=2:v=0:a=1", *AUDIO_CODEC_ARGS, "-f", "adts",
                    str(src)], check=True)
    assert abs(probe_media_duration(src) - 8.0) > 3.0  # the misread this guards against
    out = containerize_audio_for_agy(src, tmp_path / "agy.mp4", ffmpeg=ffmpeg)

    assert len(decode_pcm16k(out, ffmpeg=ffmpeg)) / 2 / 16000 == pytest.approx(8.0, abs=0.15)
    assert probe_media_duration(out) == pytest.approx(8.0, abs=0.15)


def _steady(seconds: float, quiet: list[tuple[float, float, float]]):
    """16 kHz noise of level 1, with (start, end, level) stretches set to `level`."""
    import numpy as np

    samples = np.random.default_rng(0).standard_normal(int(seconds * 16000)).astype(np.float32)
    for start, end, level in quiet:
        samples[int(start * 16000): int(end * 16000)] *= level
    return samples


@pytest.mark.skipif(
    shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None,
    reason="ffmpeg/ffprobe not on PATH",
)
def test_codex_audio_container_copies_a_window_clip_and_encodes_the_rest(tmp_path, monkeypatch) -> None:
    from finesub.media import ffmpeg as module

    run = module._run_ffmpeg
    commands = []
    monkeypatch.setattr(module, "_run_ffmpeg", lambda argv: (commands.append(argv), run(argv))[1])
    wav, clip = tmp_path / "tone.wav", tmp_path / "tone.aac"
    run([shutil.which("ffmpeg"), "-y", "-f", "lavfi", "-i", "sine=frequency=440:duration=2", str(wav)])
    run([shutil.which("ffmpeg"), "-y", "-i", str(wav), "-ac", "1", "-ar", "16000", str(clip)])

    for source in (clip, wav):
        out = containerize_audio_for_codex(source, tmp_path / "media" / f"{source.suffix[1:]}.m4a")
        assert out.read_bytes()[4:8] == b"ftyp"
        assert probe_media_duration(out) == pytest.approx(2.0, abs=0.15)
    assert ["copy" in argv for argv in commands] == [True, False]


@pytest.mark.skipif(
    shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None,
    reason="ffmpeg/ffprobe not on PATH",
)
def test_sound_for_codex_is_cut_only_past_its_limit(tmp_path, monkeypatch) -> None:
    import subprocess

    from finesub.media import ffmpeg

    clip = tmp_path / "clip.aac"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "sine=d=20:r=16000", "-ac", "1", "-c:a", "aac",
                    "-b:a", "32k", str(clip)], check=True)
    [(whole, start, end)] = ffmpeg.split_audio_for_codex(clip, tmp_path / "one", "a")
    assert whole.name == "a.m4a" and start == 0 and end == pytest.approx(20, abs=0.2)
    monkeypatch.setattr(ffmpeg, "CODEX_AUDIO_PIECE_SECONDS", 12.0)
    pieces = ffmpeg.split_audio_for_codex(clip, tmp_path / "two", "a", speech=[(0, 9.0), (9.6, 20.0)])
    assert [piece.name for piece, _, _ in pieces] == ["a-p1.m4a", "a-p2.m4a"]
    assert sorted(p.name for p in (tmp_path / "two").iterdir()) == ["a-p1.m4a", "a-p2.m4a"]
    assert 9.0 <= pieces[0][2] == pieces[1][1] <= 9.7
    assert pieces[1][2] == pytest.approx(20, abs=0.2)


def test_audio_cuts_land_between_rows_before_quieter_audio_inside_one() -> None:
    # 400 s: one cut near 200 s. Inside the row 190-205 is a near-silent breath; the gap
    # 207-208 between two rows is only a little quieter than speech.
    samples = _steady(400.0, [(196.0, 197.0, 0.01), (207.0, 208.0, 0.5)])
    rows = [(150.0, 205.0), (205.0, 207.0), (208.0, 260.0)]
    assert audio_cuts(samples) == [pytest.approx(196.4, abs=0.6)]
    [cut] = audio_cuts(samples, speech=rows)
    assert 207.0 <= cut <= 208.0


def test_audio_cuts_fall_back_to_the_quietest_point_when_rows_fill_the_search() -> None:
    samples = _steady(400.0, [(210.0, 211.0, 0.01)])
    [cut] = audio_cuts(samples, speech=[(100.0, 300.0)])
    assert 210.0 <= cut <= 211.0


def test_audio_cuts_keep_every_piece_under_the_limit() -> None:
    samples = _steady(1210.0, [])
    cuts = audio_cuts(samples)
    bounds = [0.0, *cuts, 1210.0]
    assert len(cuts) == 4
    assert all(0 < b - a <= 295.0 for a, b in zip(bounds, bounds[1:]))
    assert audio_cuts(_steady(290.0, [])) == []


def test_audio_cuts_with_rows_keep_pieces_under_the_limit_in_order() -> None:
    # 1210 s in five pieces; rows everywhere but a 1 s gap 20 s after each equal-length target
    samples = _steady(1210.0, [])
    gaps = [1210.0 * k / 5 + 20.0 for k in range(1, 5)]
    edges = [0.0, *[x for g in gaps for x in (g, g + 1.0)], 1210.0]
    rows = list(zip(edges[::2], edges[1::2]))
    cuts = audio_cuts(samples, speech=rows)
    bounds = [0.0, *cuts, 1210.0]
    assert all(g <= cut <= g + 1.0 for g, cut in zip(gaps, cuts)), "each cut in its gap between rows"
    assert all(1.0 <= b - a <= 295.0 for a, b in zip(bounds, bounds[1:]))


@pytest.mark.skipif(
    shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None,
    reason="ffmpeg/ffprobe not on PATH",
)
def test_split_audio_for_agy_pieces_cover_the_audio_each_with_a_one_second_frame(tmp_path, monkeypatch) -> None:
    import subprocess

    import finesub.media.ffmpeg as ffmpeg_module

    ffmpeg, ffprobe = shutil.which("ffmpeg"), shutil.which("ffprobe")
    src = tmp_path / "clip.aac"
    subprocess.run([ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-f", "lavfi", "-i",
                    "sine=frequency=440:duration=5", *AUDIO_CODEC_ARGS, "-f", "adts", str(src)], check=True)
    monkeypatch.setattr(ffmpeg_module, "AGY_AUDIO_PIECE_SECONDS", 2.0)
    monkeypatch.setattr(ffmpeg_module, "AGY_AUDIO_CUT_SEARCH_SECONDS", 0.3)
    pieces = split_audio_for_agy(src, tmp_path / "out", "attachment-01", ffmpeg=ffmpeg)

    assert [p.name for p, _, _ in pieces] == ["attachment-01-p1.mp4", "attachment-01-p2.mp4", "attachment-01-p3.mp4"]
    assert pieces[0][1] == 0.0
    assert all(a[2] == b[1] for a, b in zip(pieces, pieces[1:]))
    assert pieces[-1][2] == pytest.approx(5.0, abs=0.15)
    assert all(end - start <= 2.0 + 0.07 for _, start, end in pieces)  # one AAC frame of slack
    assert sorted(p.name for p in (tmp_path / "out").iterdir()) == [p.name for p, _, _ in pieces]
    for piece, _, _ in pieces:
        video = subprocess.run([ffprobe, "-v", "error", "-select_streams", "v:0", "-show_entries",
                                "stream=duration", "-of", "default=nw=1:nk=1", str(piece)],
                               check=True, capture_output=True, text=True).stdout.strip()
        assert float(video) == pytest.approx(1.0, abs=0.05)


@pytest.mark.skipif(
    shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None,
    reason="ffmpeg/ffprobe not on PATH",
)
def test_a_video_without_sound_is_not_cut(tmp_path) -> None:
    import subprocess

    src = tmp_path / "silent.mp4"
    subprocess.run([shutil.which("ffmpeg"), "-hide_banner", "-loglevel", "error", "-y", "-f", "lavfi", "-i",
                    "testsrc=size=160x120:rate=5:duration=3", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(src)],
                   check=True)
    assert agy_media_cuts(src) == []


@pytest.mark.skipif(
    shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None,
    reason="ffmpeg/ffprobe not on PATH",
)
def test_split_video_for_agy_pieces_follow_the_cuts_with_picture_and_sound(tmp_path) -> None:
    import subprocess

    ffmpeg, ffprobe = shutil.which("ffmpeg"), shutil.which("ffprobe")
    src = tmp_path / "clip.mp4"
    subprocess.run([ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-f", "lavfi", "-i",
                    "testsrc=size=320x240:rate=10:duration=12", "-f", "lavfi", "-i", "sine=frequency=440:duration=12",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(src)], check=True)
    pieces = split_video_for_agy(src, tmp_path / "out", "attachment-01", [5.0], ffmpeg=ffmpeg)

    assert [p.name for p, _, _ in pieces] == ["attachment-01-p1.mp4", "attachment-01-p2.mp4"]
    assert pieces[0][1] == 0.0 and pieces[0][2] == pieces[1][1]
    assert pieces[0][2] == pytest.approx(5.0, abs=0.1) and pieces[1][2] == pytest.approx(12.0, abs=0.15)
    for piece, _, _ in pieces:
        streams = subprocess.run([ffprobe, "-v", "error", "-show_entries", "stream=codec_type", "-of",
                                  "default=nw=1:nk=1", str(piece)], check=True, capture_output=True, text=True).stdout
        assert sorted(streams.split()) == ["audio", "video"]


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not on PATH")
def test_extract_window_clip_writes_mono_16k_aac(tmp_path) -> None:
    soundfile = pytest.importorskip("soundfile")
    import numpy as np

    src = tmp_path / "src.wav"
    sample_rate = 8_000
    seconds = 2.0
    t = np.linspace(0.0, seconds, int(sample_rate * seconds), endpoint=False)
    stereo = np.stack([np.sin(2 * np.pi * 440 * t), np.sin(2 * np.pi * 220 * t)], axis=1)
    soundfile.write(src, stereo.astype("float32"), sample_rate)

    out = tmp_path / "clips" / "0001.aac"
    result = extract_window_clip(src, 0.5, 1.5, out)

    probe = pytest.importorskip("subprocess").run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "a:0",
            "-show_entries",
            "stream=codec_name,sample_rate,channels",
            "-of",
            "default=noprint_wrappers=1",
            str(result),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    text = probe.stdout
    assert "codec_name=aac" in text
    assert "sample_rate=16000" in text
    assert "channels=1" in text


def test_extract_video_clip_falls_back_to_cpu_decode_on_hwaccel_failure(
    monkeypatch, tmp_path
) -> None:
    src = tmp_path / "src.mp4"
    src.write_bytes(b"x")
    out = tmp_path / "0001.mp4"
    calls: list[list[str]] = []

    def fake_run(args, **kwargs):
        calls.append(args)
        if "-hwaccel" in args:
            return type("R", (), {"returncode": 1, "stdout": "", "stderr": "hwaccel fail"})()
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(b"fake")
        return type("R", (), {"returncode": 0, "stdout": "", "stderr": ""})()

    monkeypatch.setattr("finesub.media.ffmpeg.subprocess.run", fake_run)

    from finesub.media.ffmpeg import extract_video_clip

    result = extract_video_clip(src, 0.0, 1.0, out, ffmpeg="ffmpeg")

    assert result == out
    assert len(calls) == 2
    assert "-hwaccel" in calls[0] and "auto" in calls[0]
    assert "-hwaccel" not in calls[1]


def test_a_local_clip_is_uploaded_once_per_client_not_once_per_call(
    tmp_path, monkeypatch
) -> None:
    """Under an agent policy the clip is local until an API candidate answers.

    That upload used to be cached per `complete()` call, so one window paid for
    it again on its query round, its correction round and every retry -- while
    the api-only path uploaded once per window.
    """

    import finesub.llm.client as client_module
    import finesub.llm.media_upload as media_upload
    from finesub.llm import llm_runtime
    from finesub import api_keys

    clip = tmp_path / "window.aac"
    clip.write_bytes(b"clip")
    uploads: list[str] = []

    def fake_upload(path, *, api_key=None, cancel=None):
        uploads.append(str(path))
        return media_upload.UploadedFileRef(
            file_id=f"files/{len(uploads)}",
            filename="window.aac",
            mime_type="audio/aac",
            local_path=str(path),
        )

    monkeypatch.setattr(client_module, "upload_gemini_file", fake_upload)
    monkeypatch.delenv("GEMINI_FREE", raising=False)
    monkeypatch.delenv("GEMINI_PAID", raising=False)
    monkeypatch.setattr(
        llm_runtime,
        "_read_dotenv",
        lambda: {
            "GEMINI_FREE": "{free-main:k}",
            "GEMINI_PAID": "{paid-main:p}",
        },
    )
    monkeypatch.setattr(api_keys, "read_config", lambda path=None: {})

    local_ref = media_upload.local_media_file_ref(clip)
    assert local_ref.file_id == ""

    instance = client_module.RoleClient.__new__(client_module.RoleClient)
    instance._remote_media_refs = {}
    # `__new__` skips `__init__`; the upload now reads the limiter to pick the
    # same key a pinned call would.
    instance.rate_limiter = None

    first = instance._uploaded_media_ref(local_ref, provider_tier="GEMINI_FREE")
    second = instance._uploaded_media_ref(local_ref, provider_tier="GEMINI_FREE")

    assert first == second
    assert len(uploads) == 1

    # A different key pool is a different Files namespace, so it uploads again.
    instance._uploaded_media_ref(local_ref, provider_tier="GEMINI_PAID")
    assert len(uploads) == 2

    # A rejected reuse (the object expires after 48h) must not be cached for
    # the rest of the run.
    instance._forget_uploaded_media_ref(local_ref, provider_tier="GEMINI_FREE")
    instance._uploaded_media_ref(local_ref, provider_tier="GEMINI_FREE")
    assert len(uploads) == 3


def test_an_eagerly_uploaded_clip_is_re_uploaded_once_its_key_locks(
    tmp_path, monkeypatch
) -> None:
    """The production default uploads before any tier or model is known.

    `window_media_ref` uploads under the *global* first key -- it has no
    routing context yet -- and the resulting ref carries a `file_id`, so
    nothing downstream used to look at it again. Once that key hit its daily
    lock, every candidate sent a file it could not read: 403, which is a
    non-429 4xx and therefore not retryable, on candidate after candidate,
    while the rest of the pool sat there unlocked. The ref now records its
    owning key, so the mismatch is visible before the call goes out.
    """

    import finesub.llm.client as client_module
    import finesub.llm.media_upload as media_upload
    from finesub.llm import llm_runtime
    from finesub.llm.rate_limit import ModelRateLimiter
    from finesub import api_keys
    from finesub.llm.routing.config import GEMINI_FREE_TIER, ModelEndpoint

    clip = tmp_path / "window.aac"
    clip.write_bytes(b"clip")
    uploads: list[str] = []

    def fake_upload_rest(path, *, api_key, **_kwargs):
        uploads.append(api_key)
        return media_upload.UploadedFileRef(
            file_id=f"files/{len(uploads)}",
            filename="window.aac",
            mime_type="audio/aac",
            local_path=str(path),
        )

    env_map = {"GEMINI_FREE": "{key-a:secret-a,key-b:secret-b}"}
    monkeypatch.delenv("GEMINI_FREE", raising=False)
    monkeypatch.delenv("GEMINI_PAID", raising=False)
    monkeypatch.setattr(llm_runtime, "_read_dotenv", lambda: env_map)
    monkeypatch.setattr(api_keys, "read_config", lambda path=None: {})
    monkeypatch.setattr(
        media_upload,
        "_upload_gemini_file_rest",
        fake_upload_rest,
    )

    model = "gemini/gemini-3.1-flash-lite"
    limiter = ModelRateLimiter(state_path=tmp_path / ".state", enabled=False)
    instance = client_module.RoleClient.__new__(client_module.RoleClient)
    instance._remote_media_refs = {}
    instance.rate_limiter = limiter

    # Step 1: the eager upload, under the global first key.
    eager = media_upload.upload_gemini_file(clip)
    assert eager.file_id and eager.api_key_id == "key-a"
    assert eager.api_provider_tier == GEMINI_FREE_TIER

    # Its key still serves: the call uses the file as-is, pinned to that key.
    unchanged = instance._dispatchable_media_ref(
        eager, provider_tier=GEMINI_FREE_TIER, model=model
    )
    assert unchanged is eager
    assert len(uploads) == 1

    # Step 2: that key locks. The file is now unreachable, so it is re-uploaded
    # under a key that can serve -- and the call pins to *that* one.
    limiter.mark_daily_exhausted(
        ModelEndpoint(GEMINI_FREE_TIER, model),
        key_id="key-a",
    )
    replaced = instance._dispatchable_media_ref(
        eager, provider_tier=GEMINI_FREE_TIER, model=model
    )
    assert replaced.file_id != eager.file_id
    assert replaced.api_key_id == "key-b"
    assert replaced.api_provider_tier == GEMINI_FREE_TIER
    assert uploads[-1] == "secret-b"


def test_a_cached_upload_is_not_served_to_a_model_whose_key_is_locked(
    tmp_path, monkeypatch
) -> None:
    """The upload cache is keyed by (tier, file); a lock is per (tier, model, key).

    So one cached object can be perfectly good for one model and unreachable
    for the next one in the chain. Serving it anyway is a guaranteed 403.
    """

    import finesub.llm.client as client_module
    import finesub.llm.media_upload as media_upload
    from finesub.llm import llm_runtime
    from finesub.llm.rate_limit import ModelRateLimiter
    from finesub import api_keys
    from finesub.llm.routing.config import GEMINI_FREE_TIER, ModelEndpoint

    clip = tmp_path / "window.aac"
    clip.write_bytes(b"clip")
    uploads: list[str] = []

    def fake_upload(path, *, api_key=None, cancel=None):
        uploads.append(api_key)
        return media_upload.UploadedFileRef(
            file_id=f"files/{len(uploads)}",
            filename="window.aac",
            mime_type="audio/aac",
            local_path=str(path),
        )

    monkeypatch.setattr(client_module, "upload_gemini_file", fake_upload)
    env_map = {"GEMINI_FREE": "{key-a:secret-a,key-b:secret-b}"}
    monkeypatch.delenv("GEMINI_FREE", raising=False)
    monkeypatch.delenv("GEMINI_PAID", raising=False)
    monkeypatch.setattr(llm_runtime, "_read_dotenv", lambda: env_map)
    monkeypatch.setattr(api_keys, "read_config", lambda path=None: {})

    limiter = ModelRateLimiter(state_path=tmp_path / ".state", enabled=False)
    instance = client_module.RoleClient.__new__(client_module.RoleClient)
    instance._remote_media_refs = {}
    instance.rate_limiter = limiter
    local = media_upload.local_media_file_ref(clip)

    first = instance._uploaded_media_ref(
        local, provider_tier=GEMINI_FREE_TIER, model="gemini/gemini-3.6-flash"
    )
    assert uploads == ["secret-a"]
    # Same model, same key: the cache serves it.
    again = instance._uploaded_media_ref(
        local, provider_tier=GEMINI_FREE_TIER, model="gemini/gemini-3.6-flash"
    )
    assert again is first and uploads == ["secret-a"]

    # A second model in the same chain has that key locked. The cached object
    # belongs to its project and cannot be read, so it must not be served.
    limiter.mark_daily_exhausted(
        ModelEndpoint(GEMINI_FREE_TIER, "gemini/gemini-3.1-flash-lite"),
        key_id="key-a",
    )
    other = instance._uploaded_media_ref(
        local, provider_tier=GEMINI_FREE_TIER, model="gemini/gemini-3.1-flash-lite"
    )
    assert other.api_key_id == "key-b"
    assert other.api_provider_tier == GEMINI_FREE_TIER
    assert uploads == ["secret-a", "secret-b"]


def test_a_free_upload_is_re_uploaded_for_a_paid_fallback(
    tmp_path, monkeypatch
) -> None:
    """Files objects are project-scoped even when key names happen to match."""

    import finesub.llm.client as client_module
    import finesub.llm.media_upload as media_upload
    from finesub.llm import llm_runtime
    from finesub.llm.rate_limit import ModelRateLimiter
    from finesub import api_keys
    from finesub.llm.routing.config import GEMINI_FREE_TIER, GEMINI_PAID_TIER

    clip = tmp_path / "window.aac"
    clip.write_bytes(b"clip")
    uploads: list[str] = []

    def fake_upload(path, *, api_key=None, cancel=None):
        uploads.append(api_key)
        return media_upload.UploadedFileRef(
            file_id=f"files/{len(uploads)}",
            filename="window.aac",
            mime_type="audio/aac",
            local_path=str(path),
        )

    env_map = {
        "GEMINI_FREE": "{main:free-secret}",
        "GEMINI_PAID": "{main:paid-secret}",
    }
    monkeypatch.delenv("GEMINI_FREE", raising=False)
    monkeypatch.delenv("GEMINI_PAID", raising=False)
    monkeypatch.setattr(llm_runtime, "_read_dotenv", lambda: env_map)
    monkeypatch.setattr(api_keys, "read_config", lambda path=None: {})
    monkeypatch.setattr(client_module, "upload_gemini_file", fake_upload)

    instance = client_module.RoleClient.__new__(client_module.RoleClient)
    instance._remote_media_refs = {}
    instance.rate_limiter = ModelRateLimiter(
        state_path=tmp_path / ".state", enabled=False
    )
    free_ref = media_upload.UploadedFileRef(
        file_id="files/free",
        filename="window.aac",
        mime_type="audio/aac",
        local_path=str(clip),
        api_key_id="main",
        api_provider_tier=GEMINI_FREE_TIER,
    )

    paid_ref = instance._dispatchable_media_ref(
        free_ref,
        provider_tier=GEMINI_PAID_TIER,
        model="gemini/gemini-3.8-flash",
    )

    assert paid_ref.file_id != free_ref.file_id
    assert paid_ref.api_key_id == "main"
    assert paid_ref.api_provider_tier == GEMINI_PAID_TIER
    assert uploads == ["paid-secret"]


def test_window_media_ref_is_the_only_place_the_policy_is_read(
    tmp_path, monkeypatch
) -> None:
    """Correction and fast mode had this decision copied out verbatim.

    The failure mode of the copy drifting is a silent Gemini upload under an
    agent policy, which is exactly what the local reference exists to avoid.
    """

    import finesub.llm.media_upload as media_upload
    from finesub.llm.stages.correction import run as correction_run

    assert correction_run.window_media_ref is media_upload.window_media_ref

    clip = tmp_path / "window.mp4"
    clip.write_bytes(b"clip")
    monkeypatch.setattr(
        media_upload,
        "upload_gemini_file",
        lambda path, **_: media_upload.UploadedFileRef(
            file_id="files/1",
            filename="window.mp4",
            mime_type="video/mp4",
            local_path=str(path),
        ),
    )

    class _Settings:
        def __init__(self, policy_id):
            self.policy_id = policy_id

    # An agent-capable policy is necessary but not sufficient: the bound groups
    # have to name an agent. The packaged default preset names none, so every
    # policy uploads eagerly there -- deferring under a plan that will
    # certainly answer from the API only moves the upload later.
    for policy in ("agent-only", "agent-text-preferred", "api-only"):
        eager = media_upload.window_media_ref(
            clip, execution_settings=_Settings(policy)
        )
        assert eager.file_id == "files/1", policy

    from finesub.llm.routing import model_routes

    agy = model_routes.load_model_routes(user_config={"preset": "agy"})
    assert agy.binds_local_agent() is True

    # Answered from the *caller's* catalog, which is the one its router plans
    # from. Reading the global one instead would let the table that decides how
    # the clip is carried disagree with the table that decides who answers.
    for policy in ("agent-only", "agent-text-preferred"):
        ref = media_upload.window_media_ref(
            clip, execution_settings=_Settings(policy), routes=agy
        )
        assert ref.file_id == "", policy
        assert ref.agy_prepared is True, policy

    uploaded = media_upload.window_media_ref(
        clip, execution_settings=_Settings("api-only"), routes=agy
    )
    assert uploaded.file_id == "files/1"

    # And the global catalog does not get a vote when one was passed: an agy
    # router still defers even while the process default binds no agent.
    monkeypatch.setattr(
        model_routes, "default_model_routes", lambda: model_routes.load_model_routes()
    )
    assert (
        media_upload.window_media_ref(
            clip, execution_settings=_Settings("agent-only"), routes=agy
        ).file_id
        == ""
    )


