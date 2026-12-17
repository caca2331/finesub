"""Timestamp splitting for MLX 0.4.3, with the CT2 backend's seek semantics.

The pinned upstream loop drops the tail after a consecutive timestamp pair and
re-decodes it. The CT2 backend (`RefinedWhisperModel._split_segments_by_timestamps`)
departs from that in one case only: a tail cut off by the decode length limit
is kept and the whole window consumed. MLX follows that split rule:
a tail ended by EOT is upstream's, dropped after complete segments, and a
window with no timestamp pair stays one segment -- upstream then moves seek
back to the last word's end. The split cannot tell the two endings apart (its
tokens carry no EOT), so the caller says which from the decode trace.
"""
from __future__ import annotations

import numpy as np


def split_window(tokens, tokenizer, new_segment, result, time_offset,
                 segment_duration, seek, segment_size, input_stride, time_precision,
                 *, hit_length_limit=False):
    values = np.asarray(tokens)
    timestamp = values >= tokenizer.timestamp_begin
    single_ending = timestamp[-2:].tolist() == [False, True]
    cuts = (np.flatnonzero(timestamp[:-1] & timestamp[1:]) + 1).tolist()
    segments = []
    if not cuts:
        duration = segment_duration
        stamps = values[timestamp]
        unfinished = bool(hit_length_limit and len(values) >= 2 and timestamp[0] and not timestamp[-1])
        if len(stamps) and not unfinished and stamps[-1] != tokenizer.timestamp_begin:
            duration = (int(stamps[-1]) - tokenizer.timestamp_begin) * time_precision
        segments.append(new_segment(start=time_offset, end=time_offset + duration,
                                    tokens=values, result=result))
        return segments, seek + segment_size, single_ending or unfinished
    tail_start = cuts[-1]
    tail = values[tail_start:]
    unfinished = bool(hit_length_limit and len(tail) >= 2 and tail[0] >= tokenizer.timestamp_begin
                      and tail[-1] < tokenizer.timestamp_begin)
    if single_ending or unfinished:
        cuts.append(len(values))
    start = 0
    for stop in cuts:
        part = values[start:stop]
        begin = (int(part[0]) - tokenizer.timestamp_begin) * time_precision
        end = (segment_duration if unfinished and stop == len(values)
               else (int(part[-1]) - tokenizer.timestamp_begin) * time_precision)
        segments.append(new_segment(start=time_offset + begin, end=time_offset + end,
                                    tokens=part, result=result))
        start = stop
    if single_ending or unfinished:
        return segments, seek + segment_size, True
    last_stamp = int(values[start - 1]) - tokenizer.timestamp_begin
    return segments, seek + last_stamp * input_stride, False


def adapt_seek_source(source: str) -> str:
    """Guard sub-stride re-decodes and replace the timestamp split; fail on incompatible repackaged source.

    This executes only the installed, version-checked MIT-licensed 0.4.3
    transcribe function in a private globals namespace. All other seek,
    suppression and fallback behavior stays upstream. No module is mutated.
    """
    begin = "                timestamp_tokens = tokens >= tokenizer.timestamp_begin\n"
    end = "                if word_timestamps:\n                    add_word_timestamps(\n"
    mel_slice = "                mel_segment = mel[seek : seek + segment_size]\n"
    if any(source.count(marker) != 1 for marker in (begin, end, mel_slice)):
        raise RuntimeError("mlx-whisper 0.4.3 seek contract changed; reinstall pinned dependencies")
    # Word-end seek is quantized to 20 ms, but the mel can have an odd
    # frame count. Re-decoding the last 10 ms as a padded window can invent
    # seconds of speech beyond this group's audio. Leave first windows alone.
    source = source.replace(
        mel_slice,
        "                if seek > seek_clip_start and segment_size < input_stride:\n"
        "                    break\n" + mel_slice,
    )
    left, remaining = source.split(begin, 1)
    _, right = remaining.split(end, 1)
    replacement = (
        "                current_segments, seek, single_timestamp_ending = _finesub_split_window(\n"
        "                    tokens, tokenizer, new_segment, result, time_offset,\n"
        "                    segment_duration, seek, segment_size, input_stride, time_precision)\n\n"
    )
    return left + replacement + end + right
