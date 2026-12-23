"""Chat condensation (弹幕浓缩): before a task's correction windows are cut, its chat track is gone through one
60-second bucket at a time (`tracks.CHAT_BUCKET_SECONDS`) and each bucket keeps only the comments most useful
to the correction; the windows are shown what was kept.

Three routes pick (`--chat-condense`): Decisions (one yes/no question per comment, scored, then the ladder bar), a
general LLM (it lists the useful ones with a certainty; all it lists is kept, and M's picks besides), and the literal
match (M: a comment's longest common substring with what the streamer says in the minute after it). Super Chats are
always kept, never asked and not counted.

A task condenses once, before its windows are cut (`run`), and records what each bucket kept in
`<stem>-chat-condensed.json` beside its `-stable.json`: the route it took (resolved, never `auto`), and per bucket
the comments' hash, the scores and the picks. A resumed task keeps that route; a bucket whose comments changed is
done again. Until the record is complete, what a window is shown is the literal match worked out on the spot
(`condensed`): a dry run, and the judge run after a finished task, read it the same way.

The constants were frozen on the dev slices of round 3 of the chat experiment (the private report
`docs/reports/2026-11-22-side-track-chat4b3.md`, scripts in `explore/side_track_ab/`: `chat4b.py`, `chat4b2.py`,
`chat4b3.py`, `chat4b3_gar.py`, `chat4b3_haiku.py`; the frozen bars in the main checkout's `data/side-track-ab-2026-11/chat4b3/`). The
functions below are those scripts' own, ported; a test pins them on an experiment bucket.
"""

from __future__ import annotations

import concurrent.futures as cf
import hashlib
import json
import math
import os
import re
import tomllib
import unicodedata
from bisect import bisect_left
from dataclasses import dataclass, field, replace
from difflib import SequenceMatcher
from fractions import Fraction
from functools import lru_cache
from pathlib import Path
from string import Template
from typing import Any, Callable, Collection, Dict, List, Mapping, Sequence

from finesub.reporting import current_reporter

from ..prompt_tables import PROMPT_TEMPLATE_DIR
from .tracks import CHAT_AFTER, CHAT_BEFORE, CHAT_BUCKET_SECONDS, KIND_CHAT, SideItem, SideTracks, beside

#: The transcript a bucket's questions read starts this many seconds before the bucket (a bucket's first comments
#: answer what came just before) and runs to the end of the next bucket.
TRANSCRIPT_BEFORE = 30.0
#: Ties keep the order of the fixed cut that came before condensation: per bucket this many, Super Chats first,
#: then by how often a comment was sent, evenly over time in the tier that is cut.
TIE_ORDER_CUT = 20
#: The literal score: 0 for a comment shorter than `LITERAL_MIN_CHARS` (normalised) or sharing a run shorter than
#: `LITERAL_MIN_RUN` with every line.
LITERAL_MIN_CHARS, LITERAL_MIN_RUN = 4, 3
#: A comment whose longest common substring with an earlier kept one covers this share of the shorter of the two is
#: a near-copy and skipped, before any bar.
ALIKE_LIMIT = 0.8


@dataclass(frozen=True)
class Ladder:
    """The Decisions bar: per bucket the first n of the order, n the largest whose n-th score is at least
    ``a + b·n``, and at least ``floor`` (as far as there are any). No cap."""

    a: float
    b: float
    floor: int


@dataclass(frozen=True)
class LiteralBar:
    """M's bar: the comments scoring above ``theta``, the first ``share`` (rounded up) of those scoring exactly
    ``theta``, and at least ``floor`` (as far as there are any). No cap."""

    theta: Fraction
    share: Fraction
    floor: int


#: Fitted on `gemini-decision-2` for 150 characters a bucket on all nine slices of round 3, the three dev slices
#: and the six held-out ones (fitted on the dev three alone, the bar left the held-out six about 107 a bucket), by
#: the grid of `explore/side_track_ab/chat4b3_d2.py` (a from 0, cap lifted; owner 2026-11-23: no floor and no cap);
#: frozen in `chat4b3/pooled-d2.json`. Each slice under the bar fitted on the other eight: 77-212, about 158 a
#: bucket on average.
DECISIONS_LADDER = Ladder(a=0.09, b=0.004, floor=0)
#: The model `DECISIONS_LADDER` is fitted on; another one (gemini-decision-1 included) is told it is not.
CALIBRATED_MODEL = "gemini-decision-2"
#: `chat4b3/frozen.json`'s `M@150`.
LITERAL_BAR = LiteralBar(theta=Fraction(1, 3), share=Fraction(1, 2), floor=3)


@dataclass(frozen=True)
class Comment:
    """A chat item with its place on the whole track (1-based): the name its question is asked by (`c<number>`)."""

    number: int
    item: SideItem

    @property
    def start(self) -> float:
        return self.item.start

    @property
    def text(self) -> str:
        return self.item.text

    @property
    def paid(self) -> bool:
        return bool(self.item.paid)


@dataclass(frozen=True)
class Line:
    """A transcript line: when it starts and what it says (and when it ends, where known: `seen_span`)."""

    start: float
    text: str
    end: float = 0.0


def numbered(items: Sequence[SideItem]) -> List[Comment]:
    return [Comment(number, item) for number, item in enumerate(items, 1)]


def bucketed(comments: Sequence[Comment]) -> Dict[int, List[Comment]]:
    """The comments by bucket index, each bucket in track order."""
    out: Dict[int, List[Comment]] = {}
    for comment in comments:
        out.setdefault(math.floor(comment.start / CHAT_BUCKET_SECONDS), []).append(comment)
    return out


def open_comments(bucket: Sequence[Comment]) -> List[Comment]:
    """The comments a route judges: all but the Super Chats."""
    return [comment for comment in bucket if not comment.paid]


# --- the literal score and near-copies ----------------------------------------------------------------------


def norm(text: str) -> str:
    """NFKC, case-folded, katakana as hiragana, without punctuation, symbols, spaces and control characters."""
    out = []
    for ch in unicodedata.normalize("NFKC", text).casefold():
        if "ァ" <= ch <= "ヶ":
            ch = chr(ord(ch) - 0x60)
        if unicodedata.category(ch)[0] not in "PSZC":
            out.append(ch)
    return "".join(out)


def _common(a: str, b: str) -> int:
    """The length of the longest common substring."""
    if not a or not b:
        return 0
    return SequenceMatcher(None, a, b, autojunk=False).find_longest_match(0, len(a), 0, len(b)).size


def containment(comment: str, line: str) -> Fraction:
    """The longest common substring over the comment's length, both normalised (exact, so a score equals the bar's
    ``theta`` where it should)."""
    c = norm(comment)
    run = _common(c, norm(line)) if len(c) >= LITERAL_MIN_CHARS else 0
    return Fraction(run, len(c)) if run >= LITERAL_MIN_RUN else Fraction(0)


def alike(a: str, b: str) -> float:
    x, y = norm(a), norm(b)
    return _common(x, y) / min(len(x), len(y)) if x and y else 0.0


def literal_scores(bucket: Sequence[Comment], lines: Sequence[Line]) -> Dict[int, Fraction]:
    """Each open comment's best containment in the lines starting in the `CHAT_BUCKET_SECONDS` after it."""
    return {c.number: max((containment(c.text, line.text) for line in lines
                           if c.start <= line.start < c.start + CHAT_BUCKET_SECONDS), default=Fraction(0))
            for c in open_comments(bucket)}


# --- the order and the bars ---------------------------------------------------------------------------------


def tie_order(bucket: Sequence[Comment]) -> List[Comment]:
    """The open comments in the fixed cut's order at `TIE_ORDER_CUT`: tiers by ``count``; in the tier the cut
    splits, its evenly spread picks first, then the rest by time."""
    room = TIE_ORDER_CUT - sum(c.paid for c in bucket)
    tiers: Dict[int, List[Comment]] = {}
    for comment in sorted(open_comments(bucket), key=lambda c: c.start):
        tiers.setdefault(comment.item.count, []).append(comment)
    out: List[Comment] = []
    for _count, tier in sorted(tiers.items(), reverse=True):
        if 0 < room < len(tier):
            picks = [tier[int((k + 0.5) * len(tier) / room)] for k in range(room)]
            out += picks + [c for c in tier if c not in picks]
        else:
            out += tier
        room -= min(room, len(tier))
    return out


def ranked(bucket: Sequence[Comment], scores: Mapping[int, float | Fraction]) -> List[Comment]:
    """The open comments by score, best first; ties in `tie_order`."""
    place = {c.number: k for k, c in enumerate(tie_order(bucket))}
    return sorted(open_comments(bucket), key=lambda c: (-scores.get(c.number, 0), place[c.number]))


def deduped(order: Sequence[Comment]) -> List[Comment]:
    """``order`` without the near-copies (`alike` >= `ALIKE_LIMIT`) of one kept before them."""
    kept: List[Comment] = []
    for comment in order:
        if not any(alike(comment.text, k.text) >= ALIKE_LIMIT for k in kept):
            kept.append(comment)
    return kept


def ladder_count(order: Sequence[Comment], scores: Mapping[int, float], bar: Ladder = DECISIONS_LADDER) -> int:
    n = 0
    for k, comment in enumerate(order, 1):
        if scores.get(comment.number, 0.0) >= bar.a + bar.b * k:
            n = k
    return max(n, min(bar.floor, len(order)))


def literal_count(order: Sequence[Comment], scores: Mapping[int, Fraction], bar: LiteralBar = LITERAL_BAR) -> int:
    above = sum(scores.get(c.number, 0) > bar.theta for c in order)
    tied = sum(scores.get(c.number, 0) == bar.theta for c in order)
    return max(min(bar.floor, len(order)), above + math.ceil(bar.share * tied))


def decisions_kept(bucket: Sequence[Comment], probabilities: Mapping[int, float]) -> List[Comment]:
    """What Decisions keeps of a bucket's open comments, in its order: ranked by the probabilities, without
    near-copies, the first `ladder_count`."""
    scores = {number: float(p) for number, p in probabilities.items()}
    order = deduped(ranked(bucket, scores))
    return order[:ladder_count(order, scores)]


def literal_kept(bucket: Sequence[Comment], lines: Sequence[Line]) -> List[Comment]:
    """What M keeps of a bucket's open comments, in its order."""
    scores = literal_scores(bucket, lines)
    order = deduped(ranked(bucket, scores))
    return order[:literal_count(order, scores)]


def with_super_chats(bucket: Sequence[Comment], kept: Sequence[Comment]) -> List[Comment]:
    """The bucket's Super Chats and ``kept``, in track order: what the windows are shown."""
    chosen = {c.number for c in kept}
    return [c for c in bucket if c.paid or c.number in chosen]


# --- a Decisions request ------------------------------------------------------------------------------------

DECISIONS_TEMPLATE_FILE = "chat_condense_decisions_v1.toml"


@dataclass(frozen=True)
class DecisionsPrompt:
    """The Decisions prompt (`prompt_templates/chat_condense_decisions_v1.toml`): the shared standard and
    transcript, each comment's question and the two-sentence criteria. The criteria are one text; where it goes is
    the transport's: Gemini has a field for it on each question, OpenAI and System One append it to the question
    after `criteria_lead`."""

    version: str
    standard: str
    transcript: str
    question: str
    helps: str
    no_help: str
    criteria_lead: str


@lru_cache(maxsize=None)
def decisions_prompt() -> DecisionsPrompt:
    raw = tomllib.loads((PROMPT_TEMPLATE_DIR / DECISIONS_TEMPLATE_FILE).read_text(encoding="utf-8"))
    return DecisionsPrompt(version=raw["version"], standard=raw["standard"], transcript=raw["transcript"],
                           question=raw["question"], helps=raw["criteria"]["helps"],
                           no_help=raw["criteria"]["no_help"], criteria_lead=raw["criteria"]["lead"])


@dataclass(frozen=True)
class Question:
    name: str
    text: str


@dataclass(frozen=True)
class BucketRequest:
    """One bucket's Decisions request before it is split: the shared input and a question per open comment."""

    bucket: int
    shared: str
    questions: tuple[Question, ...]


def transcript_lines(lines: Sequence[Line], bucket: int) -> List[Line]:
    """The lines a bucket's questions read: from `TRANSCRIPT_BEFORE` before it to the end of the next bucket."""
    start = max(0.0, bucket * CHAT_BUCKET_SECONDS - TRANSCRIPT_BEFORE)
    end = (bucket + 2) * CHAT_BUCKET_SECONDS
    return [line for line in lines if start <= line.start < end]


def bucket_request(bucket: int, comments: Sequence[Comment], lines: Sequence[Line],
                   prompt: DecisionsPrompt | None = None) -> BucketRequest:
    prompt = prompt or decisions_prompt()
    spans = {"a": f"{bucket * CHAT_BUCKET_SECONDS:.0f}", "b": f"{(bucket + 1) * CHAT_BUCKET_SECONDS:.0f}",
             "c": f"{(bucket + 2) * CHAT_BUCKET_SECONDS:.0f}",
             "p": f"{max(0.0, bucket * CHAT_BUCKET_SECONDS - TRANSCRIPT_BEFORE):.0f}"}
    said = "\n".join(f"{line.start:.1f}|{line.text}" for line in transcript_lines(lines, bucket))
    shared = Template(prompt.standard).substitute(spans) + "\n\n" + Template(prompt.transcript).substitute(spans, asr=said)
    questions = tuple(Question(f"c{c.number}", Template(prompt.question).substitute(t=f"{c.start:.1f}", text=c.text))
                      for c in open_comments(comments))
    return BucketRequest(bucket, shared, questions)


def dealt(questions: Sequence[Question], parts: int) -> List[tuple[Question, ...]]:
    """``questions`` dealt round robin into ``parts`` requests (the k-th takes the k-th, k + parts-th, ...)."""
    return [tuple(questions[k::parts]) for k in range(parts)]


# --- a general LLM request ----------------------------------------------------------------------------------

LLM_TEMPLATE_FILE = "chat_condense_llm_v1.toml"
#: A line a comment may help starts from this many seconds before the bucket (timestamps are rough) to this many
#: after its end (the prompt's 30 seconds after a comment).
LINE_EARLY, LINE_LATE = 5.0, 30.0
#: One row of the reply: the comment's number, the start of the first line it helps, the kind and the certainty.
LISTING_ROW = re.compile(r"^\s*(\d+)\s*\|\s*([\d.]+)\s*\|\s*(read|answer|word|wave)\s*\|\s*([1-5])\s*$")
#: A reply that lists nothing.
LISTING_NONE = "NONE"


@dataclass(frozen=True)
class LlmPrompt:
    """The general LLM prompt (`prompt_templates/chat_condense_llm_v1.toml`): the system, a request's user text
    and one minute's comments in it."""

    version: str
    system: str
    user: str
    minute: str


@lru_cache(maxsize=None)
def llm_prompt() -> LlmPrompt:
    raw = tomllib.loads((PROMPT_TEMPLATE_DIR / LLM_TEMPLATE_FILE).read_text(encoding="utf-8"))
    return LlmPrompt(version=raw["version"], system=raw["system"], user=raw["user"], minute=raw["minute"])


def llm_request(bucket: int, comments: Sequence[Comment], lines: Sequence[Line], prompt: LlmPrompt | None = None) -> str:
    """One bucket's user text ("" when it has no open comment): its open comments as `number|seconds|text`, and
    the transcript `transcript_lines` reads."""
    prompt = prompt or llm_prompt()
    chat = "\n".join(f"{c.number}|{c.start:.1f}|{c.text}" + (f" ×{c.item.count}" if c.item.count > 1 else "")
                     for c in open_comments(comments))
    if not chat:
        return ""
    a, b = bucket * CHAT_BUCKET_SECONDS, (bucket + 1) * CHAT_BUCKET_SECONDS
    said = "\n".join(f"{line.start:.1f}|{line.text}" for line in transcript_lines(lines, bucket))
    return Template(prompt.user).substitute(
        a=f"{a:.0f}", b=f"{b:.0f}", c=f"{(bucket + 2) * CHAT_BUCKET_SECONDS:.0f}",
        p=f"{max(0.0, a - TRANSCRIPT_BEFORE):.0f}", w=f"{max(0.0, a - LINE_EARLY):.0f}", z=f"{b + LINE_LATE:.0f}",
        chat=Template(prompt.minute).substitute(a=f"{a:.0f}", b=f"{b:.0f}", chat=chat), asr=said)


def parse_listing(text: str, numbers: Collection[int]) -> tuple[List[tuple[int, int]], int, bool]:
    """A reply's rows as (number, certainty) in reply order, each number once and only ``numbers``; the count of
    lines that are neither such a row nor NONE; and whether the reply reads at all (a row, or NONE)."""
    rows: List[tuple[int, int]] = []
    seen: set[int] = set()
    bad, said_none = 0, False
    for line in text.splitlines():
        if not line.strip():
            continue
        if line.strip() == LISTING_NONE:
            said_none = True
            continue
        match = LISTING_ROW.match(line)
        if not match or int(match[1]) not in numbers:
            bad += 1
            continue
        if int(match[1]) not in seen:
            seen.add(int(match[1]))
            rows.append((int(match[1]), int(match[4])))
    return rows, bad, bool(rows) or said_none


def listed_scores(rows: Sequence[tuple[int, int]]) -> Dict[int, float]:
    """A listed comment's score: its certainty over 5; a later row a hair lower within a certainty."""
    return {number: sure / 5 - k * 1e-4 for k, (number, sure) in enumerate(rows)}


def llm_kept(bucket: Sequence[Comment], rows: Sequence[tuple[int, int]], lines: Sequence[Line]) -> List[Comment]:
    """What the general LLM route keeps of a bucket's open comments: every one it lists, by certainty, without
    near-copies; then M's picks (`literal_kept`) that are not near-copies of one kept already (owner 2026-11-23)."""
    scores = listed_scores(rows)
    kept = [c for c in deduped(ranked(bucket, scores)) if c.number in scores]
    for comment in literal_kept(bucket, lines):
        if all(comment.number != k.number and alike(comment.text, k.text) < ALIKE_LIMIT for k in kept):
            kept.append(comment)
    return kept


# --- the task's condensation --------------------------------------------------------------------------------

MODE_AUTO, ROUTE_DECISIONS, ROUTE_LLM, ROUTE_LITERAL = "auto", "decisions", "llm", "literal"
#: `--chat-condense` (`[llm] chat_condense`): `auto` takes Decisions when a Decisions model is usable, else the
#: general LLM when one is, else the literal match.
MODES = (MODE_AUTO, ROUTE_DECISIONS, ROUTE_LLM, ROUTE_LITERAL)
ROUTES = (ROUTE_DECISIONS, ROUTE_LLM, ROUTE_LITERAL)
FILE_SUFFIX = "-chat-condensed.json"
SCHEMA_VERSION = 1
#: A Decisions request estimated (the project's token counter, shared input and every question with its criteria)
#: over this many input tokens is split by question into that many parts, rounded up: the free tier takes 50k a
#: minute, and a request over that comes back 429 every time.
SPLIT_TOKENS = 35_000
#: What Gemini bills per question beyond its text and criteria (measured on `gemini-decision-2`, 2026-12-16: the
#: same 284 requests came to 22.6 tokens a question fewer than `gemini-decision-1`'s 49, each request between 22.3
#: and 23.7). Only for the rate limiter's reservation and the time estimate; the split stays on the estimate above,
#: as the experiment's thresholds were set.
QUESTION_OVERHEAD = 26
#: Condensation reports its progress inside the correction's stage.
STAGE = "translated-srt"
#: General LLM requests in flight at once (the API's rate limiter keeps them under the row's limits; on the
#: OpenAI-compatible and Anthropic rows the first on a cold prefix goes alone, `prompt_cache.warm_prefix`).
LLM_LANES = 4


class ChatCondenseError(RuntimeError):
    """Condensation cannot go on: no usable model for the route asked or recorded, or the day's quota is gone."""


def path_beside(stable_json: str | Path) -> Path:
    return beside(stable_json, FILE_SUFFIX)


def stable_lines(stable_json: str | Path) -> List[Line]:
    """The transcript a bucket's questions read: the stable's lines as the task chose them (what `-raw.srt` is
    written from), those with text."""
    from finesub.subtitles.stable_rows import read_rows

    lines = []
    for row in read_rows(stable_json) or ():
        text = " ".join(str(row.get("text") or "").split()) if isinstance(row, Mapping) else ""
        if text:
            lines.append(Line(float(row["start"]), text, float(row.get("end") or row["start"])))
    return sorted(lines, key=lambda line: line.start)


def _near(lines: Sequence[Line], bucket: int) -> List[Line]:
    """The lines a bucket's comments can be matched to: from its start to a bucket after its end."""
    starts = [line.start for line in lines]
    return list(lines[bisect_left(starts, bucket * CHAT_BUCKET_SECONDS):
                      bisect_left(starts, (bucket + 2) * CHAT_BUCKET_SECONDS)])


def digest(bucket: Sequence[Comment]) -> str:
    """A bucket's identity: what its comments say, when and how often (their place on the track aside)."""
    payload = [[c.start, c.text, c.item.author, c.item.count, c.item.paid] for c in bucket]
    return hashlib.sha256(json.dumps(payload, ensure_ascii=False).encode("utf-8")).hexdigest()[:16]


@dataclass(frozen=True)
class BucketRecord:
    """What one bucket kept: the positions (in the bucket, by time) of the open comments kept, each comment's score
    (None: a Super Chat, or a question with no answer; the general LLM's: the listed certainty over 5, 0 unlisted),
    the route and, for a model's route, the model and prompt version; ``fallback`` says why a model's bucket took
    the literal match instead."""

    track: str
    bucket: int
    digest: str
    route: str
    kept: tuple[int, ...]
    scores: tuple[float | None, ...]
    model: str = ""
    prompt_version: str = ""
    fallback: str = ""


@dataclass
class Condensation:
    """The task's record (`<stem>-chat-condensed.json`): the route and model group it took, whether every bucket
    is done, and the buckets by (track, index)."""

    route: str
    model_group: str = ""
    complete: bool = False
    buckets: Dict[tuple[str, int], BucketRecord] = field(default_factory=dict)

    def done(self, track: str, index: int, bucket: Sequence[Comment]) -> BucketRecord | None:
        record = self.buckets.get((track, index))
        return record if record is not None and record.digest == digest(bucket) else None

    def to_payload(self) -> Dict[str, Any]:
        return {"schema_version": SCHEMA_VERSION, "route": self.route, "model_group": self.model_group,
                "complete": self.complete,
                "buckets": [{"track": r.track, "bucket": r.bucket, "digest": r.digest, "route": r.route,
                             "model": r.model, "prompt_version": r.prompt_version, "fallback": r.fallback,
                             "scores": list(r.scores), "kept": list(r.kept)}
                            for _key, r in sorted(self.buckets.items())]}


def read_record(stable_json: str | Path) -> Condensation | None:
    """The task's record, or None without one. One that does not read is said once and taken as none: the
    condensation is done again."""
    path = path_beside(stable_json)
    if not path.exists():
        return None
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        if raw.get("schema_version") != SCHEMA_VERSION or raw["route"] not in ROUTES:
            raise ValueError(f"schema {raw.get('schema_version')!r}, route {raw.get('route')!r}")
        buckets = {}
        for item in raw["buckets"]:
            record = BucketRecord(
                track=str(item["track"]), bucket=int(item["bucket"]), digest=str(item["digest"]),
                route=str(item["route"]), kept=tuple(int(k) for k in item["kept"]),
                scores=tuple(None if s is None else float(s) for s in item["scores"]), model=str(item["model"]),
                prompt_version=str(item["prompt_version"]), fallback=str(item["fallback"]))
            buckets[(record.track, record.bucket)] = record
        return Condensation(raw["route"], str(raw["model_group"]), raw["complete"] is True, buckets)
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        current_reporter().warning(
            "chat-condensed-unreadable", f"弹幕浓缩的记录 {path.name} 读不了（{exc}）",
            impact="按现在的 --chat-condense 从头再做浓缩", action="")
        return None


def _write(stable_json: str | Path, record: Condensation) -> None:
    path = path_beside(stable_json)
    part = path.with_name(path.name + ".part")
    part.write_text(json.dumps(record.to_payload(), ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    os.replace(part, path)


def seen_span(lines: Sequence[Line]) -> tuple[float, float] | None:
    """The stretch of the task's timeline a correction window can show chat from: the transcript's span, widened by
    the edge windows' clip padding (`media.clips.CLIP_EDGE_PAD_SECONDS`) and a window's chat reach (`CHAT_BEFORE`,
    `CHAT_AFTER`); None without a line (no window)."""
    from finesub.media.clips import CLIP_EDGE_PAD_SECONDS

    if not lines:
        return None
    return (min(line.start for line in lines) - CLIP_EDGE_PAD_SECONDS - CHAT_BEFORE,
            max(max(line.start, line.end) for line in lines) + CLIP_EDGE_PAD_SECONDS + CHAT_AFTER)


def _chat_buckets(tracks: SideTracks, lines: Sequence[Line]) -> List[tuple[str, int, List[Comment]]]:
    """The chat buckets a window can show (owner 2026-11-24): one wholly outside `seen_span` -- the rest of a whole
    stream's chat behind a short clip, say -- is neither asked nor shown."""
    span = seen_span(lines)
    if span is None:
        return []
    low, high = span
    return [(track.id, index, bucket) for track in tracks.tracks if track.kind == KIND_CHAT
            for index, bucket in sorted(bucketed(numbered(track.items)).items())
            if (index + 1) * CHAT_BUCKET_SECONDS > low and index * CHAT_BUCKET_SECONDS < high]


def has_chat(tracks: SideTracks | None) -> bool:
    return tracks is not None and any(track.kind == KIND_CHAT and track.items for track in tracks.tracks)


def condensed(tracks: SideTracks, lines: Sequence[Line], record: Condensation | None) -> SideTracks:
    """``tracks`` with each chat track holding what the windows are shown: a bucket's record where the task's
    record is complete and the bucket's comments are those it was made for, else the literal match worked out
    now; the Super Chats always."""
    kept_items: Dict[str, List[SideItem]] = {}
    for track_id, index, bucket in _chat_buckets(tracks, lines):
        done = record.done(track_id, index, bucket) if record is not None and record.complete else None
        kept = ([bucket[k] for k in done.kept] if done is not None
                else literal_kept(bucket, _near(lines, index)))
        kept_items.setdefault(track_id, []).extend(c.item for c in with_super_chats(bucket, kept))
    return replace(tracks, tracks=tuple(
        replace(track, items=tuple(kept_items.get(track.id, ()))) if track.kind == KIND_CHAT else track
        for track in tracks.tracks))


def first_request(tracks: SideTracks, lines: Sequence[Line]) -> Dict[str, Any] | None:
    """The first bucket's request on each model route, for a dry run to show: the first bucket with a comment to
    ask that the general LLM route asks too (not `settled`), else the first with a comment to ask."""
    prompt, listing = decisions_prompt(), llm_prompt()

    def sample(track_id: str, index: int, bucket: Sequence[Comment]) -> Dict[str, Any]:
        request = bucket_request(index, bucket, lines, prompt)
        return {"track": track_id, "bucket": index,
                "decisions": {"prompt_version": prompt.version, "shared": request.shared,
                              "questions": [{"name": q.name, "text": q.text} for q in request.questions],
                              "criteria": {"helps": prompt.helps, "no_help": prompt.no_help,
                                           "lead": prompt.criteria_lead}},
                "llm": {"prompt_version": listing.version, "system": listing.system,
                        "user": llm_request(index, bucket, lines, listing)}}

    first = None
    for track_id, index, bucket in _chat_buckets(tracks, lines):
        if not open_comments(bucket):
            continue
        if not settled(bucket):
            return sample(track_id, index, bucket)
        first = first or (track_id, index, bucket)
    return sample(*first) if first else None


# --- one run ------------------------------------------------------------------------------------------------


def _literal_record(track: str, index: int, bucket: Sequence[Comment], lines: Sequence[Line],
                    fallback: str = "") -> BucketRecord:
    scores = literal_scores(bucket, _near(lines, index))
    kept = {c.number for c in literal_kept(bucket, _near(lines, index))}
    return BucketRecord(track, index, digest(bucket), ROUTE_LITERAL,
                        kept=tuple(k for k, c in enumerate(bucket) if c.number in kept),
                        scores=tuple(None if c.paid else float(scores[c.number]) for c in bucket), fallback=fallback)


#: Why a bucket's model call failed, by `routing.model_router.FailureKind` ("unavailable": every key was skipped,
#: in a cooldown after errors or locked for the day, or the host was found unreachable).
_FAILURES = {"rate_limit": "限速，重试用尽", "timeout": "超时", "transient": "临时出错",
             "unavailable": "连不上、key 用不了或在冷却中", "permanent": "请求被拒", "quota": "额度用完",
             "contract_exhausted": "回答不合格"}
#: The reason when no row of the group is left to ask. Each later bucket still asks once (no request goes out: the
#: walk skips the locked rows) and books its own call error.
_NO_ROW_LEFT = "组里没有一行还能问（今天的额度用完，或 key、agent 不在了）"


class _Failed(Exception):
    """This bucket's model call failed; the message says why. The bucket takes the literal match when the group
    ends in it (`model_routes.LITERAL_MEMBER`), else the task stops."""


@dataclass
class _Asker:
    """Asks one bucket's questions of the task's Decisions model group: split, booked."""

    client: Any
    group: str
    counter: Any
    question_limit: int
    artifact_dir: Path | None
    task_id: str
    prompt: DecisionsPrompt
    #: The last answer (`client.DecisionResult`): which model answered.
    last: Any = None
    #: The fewest input tokens a reachable row takes in one request (`_input_limit`; 0: no limit).
    input_limit: int = 0

    def tokens(self, shared: str, questions: Sequence[Question]) -> int:
        criteria = self.counter.count_text(Template(self.prompt.criteria_lead).substitute(
            helps=self.prompt.helps, no_help=self.prompt.no_help))
        return (self.counter.count_text(shared) + self.counter.count_texts([q.text for q in questions])
                + criteria * len(questions))

    def billed(self, shared: str, questions: Sequence[Question]) -> int:
        return self.tokens(shared, questions) + QUESTION_OVERHEAD * len(questions)

    def parts(self, request: BucketRequest) -> int:
        """How many requests the bucket's questions go out in. Against a row's input limit each part repeats the
        shared part whole; `SPLIT_TOKENS` divides the whole estimate, as the experiment split."""
        n = len(request.questions)
        by_tokens = math.ceil(self.tokens(request.shared, request.questions) / SPLIT_TOKENS)
        by_count = math.ceil(n / self.question_limit) if self.question_limit else 1
        by_limit = 1
        if self.input_limit:
            shared = self.billed(request.shared, ())
            room = self.input_limit - shared
            by_limit = math.ceil((self.billed(request.shared, request.questions) - shared) / room) if room > 0 else n
        count = max(1, min(n, max(by_tokens, by_count, by_limit)))
        # the parts are dealt unevenly when the questions differ in length or do not divide: the heaviest decides
        while self.input_limit and count < n and any(
                self.billed(request.shared, part) > self.input_limit for part in dealt(request.questions, count)):
            count += 1
        return count

    def sent(self, request: BucketRequest) -> int:
        """The input the bucket's requests bill together, the shared part once in each."""
        return self.billed(request.shared, request.questions) + (self.parts(request) - 1) * self.billed(
            request.shared, ())

    def ask(self, request: BucketRequest) -> Dict[str, float]:
        answers: Dict[str, float] = {}
        for part in dealt(request.questions, self.parts(request)):
            answers.update(self._part(request.shared, part))
        return answers

    def _part(self, shared: str, questions: Sequence[Question]) -> Dict[str, float]:
        from ..provider_transports import DecisionCall, ProviderHTTPError, decision_blocked
        from ..routing.model_router import classify_failure
        from ..token_books import append_call_error, call_trace

        call = DecisionCall(shared, tuple((q.name, q.text) for q in questions), self.prompt.helps,
                            self.prompt.no_help, self.prompt.criteria_lead)
        try:
            result = self.client.decide(call, group=self.group,
                                        estimated_input_tokens=self.billed(shared, questions))
        except Exception as exc:  # noqa: BLE001 - every failure is this bucket's
            append_call_error(self.artifact_dir, "chat_condense_call_error", self.task_id, "chat condense", exc)
            if not self.client.decision_targets(group=self.group):
                raise _Failed(_NO_ROW_LEFT) from exc
            if isinstance(exc, ProviderHTTPError) and decision_blocked(exc):
                raise _Failed("内容被拦截") from exc
            raise _Failed(_failure_reason(classify_failure(exc), exc)) from exc
        if self.artifact_dir is not None:
            from ..knowledge.base import append_task_artifact

            append_task_artifact(self.artifact_dir, kind="chat_condense_response", task_id=self.task_id, payload={
                "call": "chat condense", "model": result.model,
                "usage": {"total_input_tokens": result.input_tokens, "uncached_input_tokens": result.input_tokens},
                **call_trace(result, prompt_version=self.prompt.version)})
        if not result.probabilities:  # a part that answers nothing: the bucket's comments would go unread
            raise _Failed("回答读不出")
        self.last = result
        return result.probabilities


def _failure_reason(kind: Any, exc: BaseException) -> str:
    return f"{_FAILURES.get(kind.value, kind.value)}（{type(exc).__name__}）"


def _decisions_record(asker: _Asker, track: str, index: int, bucket: Sequence[Comment],
                      lines: Sequence[Line]) -> BucketRecord:
    request = bucket_request(index, bucket, lines, asker.prompt)
    answers = asker.ask(request) if request.questions else {}
    probabilities = {int(name[1:]): p for name, p in answers.items() if name[1:].isdigit()}
    kept = {c.number for c in decisions_kept(bucket, probabilities)}
    model = asker.last.model if request.questions else ""
    return BucketRecord(track, index, digest(bucket), ROUTE_DECISIONS,
                        kept=tuple(k for k, c in enumerate(bucket) if c.number in kept),
                        scores=tuple(None if c.paid or c.number not in probabilities else float(probabilities[c.number])
                                     for c in bucket),
                        model=model, prompt_version=asker.prompt.version)


@dataclass
class _Lister:
    """Asks one bucket of the task's general LLM model group (`RoleClient.complete` on `chat-condense-llm`, the
    group walked as for any text call) and reads the rows it lists."""

    client: Any
    group: str
    artifact_dir: Path | None
    task_id: str
    prompt: LlmPrompt

    def ask(self, user: str, numbers: Collection[int]) -> tuple[List[tuple[int, int]], str]:
        from ..client import extract_token_distribution
        from ..routing.config import LLMRole
        from ..routing.model_router import classify_failure
        from ..routing.model_routes import CHAT_CONDENSE_LLM
        from ..token_books import append_call_error, call_trace

        try:
            result = self.client.complete(
                LLMRole.GENERAL_CAPABLE, [{"role": "system", "content": self.prompt.system},
                                          {"role": "user", "content": user}],
                task_group=CHAT_CONDENSE_LLM, model_group=self.group)
        except Exception as exc:  # noqa: BLE001 - every failure is this bucket's
            append_call_error(self.artifact_dir, "chat_condense_call_error", self.task_id, "chat condense", exc)
            if not self.client.condense_targets(group=self.group):
                raise _Failed(_NO_ROW_LEFT) from exc
            raise _Failed(_failure_reason(classify_failure(exc), exc)) from exc
        rows, bad, readable = parse_listing(result.content, numbers)
        if self.artifact_dir is not None:
            from ..knowledge.base import append_task_artifact

            append_task_artifact(self.artifact_dir, kind="chat_condense_response", task_id=self.task_id, payload={
                "call": "chat condense", "model": result.model, "bad_lines": bad,
                "usage": extract_token_distribution(result.raw_response),
                **call_trace(result, prompt_version=self.prompt.version)})
        if not readable:
            raise _Failed("回答读不出")
        return rows, result.model


def settled(bucket: Sequence[Comment]) -> bool:
    """Whether the general LLM route skips the model and keeps what the literal match keeps: once near-copies
    are gone in track order, no more open comments than the literal match keeps at least (`LITERAL_BAR.floor`).
    Asking would differ only among near-copies: which of them stay, and (being a near-copy does not chain) at
    times a few more of them."""
    return 0 < len(deduped(open_comments(bucket))) <= LITERAL_BAR.floor


def _llm_record(lister: _Lister, track: str, index: int, bucket: Sequence[Comment],
                lines: Sequence[Line]) -> BucketRecord:
    """A bucket on the general LLM route; a `settled` one asks nothing and keeps what the literal match keeps
    (no model, every score null)."""
    if settled(bucket):
        kept = {c.number for c in literal_kept(bucket, _near(lines, index))}
        return BucketRecord(track, index, digest(bucket), ROUTE_LLM,
                            kept=tuple(k for k, c in enumerate(bucket) if c.number in kept),
                            scores=tuple(None for _c in bucket), prompt_version=lister.prompt.version)
    user = llm_request(index, bucket, lines, lister.prompt)
    rows, model = lister.ask(user, {c.number for c in open_comments(bucket)}) if user else ([], "")
    kept = {c.number for c in llm_kept(bucket, rows, _near(lines, index))}
    sure = dict(rows)
    return BucketRecord(track, index, digest(bucket), ROUTE_LLM,
                        kept=tuple(k for k, c in enumerate(bucket) if c.number in kept),
                        scores=tuple(None if c.paid else sure.get(c.number, 0) / 5 for c in bucket),
                        model=model, prompt_version=lister.prompt.version)


def _made(todo: Sequence[tuple[str, int, List[Comment]]], make: Callable[[str, int, List[Comment]], BucketRecord],
          lanes: int, falls_back: bool = True):
    """Each bucket and what was made of it (a `BucketRecord`, or the `_Failed` that stopped it when ``falls_back``),
    as each is done: in order one at a time, or ``lanes`` at once. Without ``falls_back`` a bucket that fails asks
    no further one; the ones in flight are still taken, then its `_Failed` is raised."""

    def attempt(item: tuple[str, int, List[Comment]]) -> BucketRecord | _Failed:
        try:
            return make(*item)
        except _Failed as exc:
            if falls_back:
                return exc
            raise

    if lanes <= 1:
        for item in todo:
            yield item, attempt(item)
        return
    from ..run_context import bind_llm_worker, llm_worker_context

    # The run's reporter, session registry and lanes, as every pool that makes LLM calls (`run_context`).
    context = llm_worker_context()
    stopped: _Failed | None = None
    try:
        with cf.ThreadPoolExecutor(lanes, thread_name_prefix="chat-condense", initializer=bind_llm_worker,
                                   initargs=(context,)) as pool:
            futures = {pool.submit(attempt, item): item for item in todo}
            try:
                for future in cf.as_completed(futures):
                    if future.cancelled():
                        continue
                    try:
                        made = future.result()
                    except _Failed as exc:
                        if stopped is None:
                            stopped = exc
                            for pending in futures:
                                pending.cancel()
                        continue
                    yield futures[future], made
            finally:  # any other error (or the caller's) asks no further bucket either
                for pending in futures:
                    pending.cancel()
    finally:
        context.release_lanes()
    if stopped is not None:
        raise stopped


def _question_limit(targets: Sequence[Any]) -> int:
    """The fewest questions one request may carry on any row the walk may reach (0: no limit)."""
    from ..provider_transports import DECISION_QUESTION_LIMITS

    limits = [target.fact.max_questions or DECISION_QUESTION_LIMITS.get(target.fact.provider_kind, 0)
              for target in targets]
    return min((limit for limit in limits if limit), default=0)


def _input_limit(targets: Sequence[Any]) -> int:
    """The fewest input tokens one request may carry on any row the walk may reach (its `max_input_tokens`; 0: no
    limit). The shipped rows all take more than `SPLIT_TOKENS`; a row of the user's may take less."""
    return min((int(target.fact.max_input_tokens) for target in targets if target.fact.max_input_tokens), default=0)


def _route(mode: str, client: Callable[[], Any]) -> tuple[str, Any, List[Any]]:
    """The route a new task takes, its client and the route's usable targets."""
    if mode == ROUTE_LITERAL:
        return ROUTE_LITERAL, None, []
    role_client = client()
    if mode in (MODE_AUTO, ROUTE_DECISIONS):
        targets = role_client.decision_targets()
        if targets:
            return ROUTE_DECISIONS, role_client, targets
        if mode == ROUTE_DECISIONS:
            raise ChatCondenseError(
                "--chat-condense decisions：这个 preset 没有能用的 Decisions 模型（任务组 chat-condense-decisions 没绑，或绑"
                "的模型组里没有一行配了 key、或今天的额度都用完了）。配一把 Gemini key，或按 docs/manual/reference/routing-and-custom-models.md「挑弹幕的两个任务组」给"
                "chat-condense-decisions 绑一组；不用模型就 --chat-condense literal")
    targets = role_client.condense_targets()
    if targets:
        return ROUTE_LLM, role_client, targets
    if mode == ROUTE_LLM:
        raise ChatCondenseError(
            "--chat-condense llm：这个 preset 没有能用的模型（任务组 chat-condense-llm 没绑，或绑的模型组里没有一行配了 "
            "key、agent 装好了，或今天的额度都用完了）。配一把 Gemini key，或按 docs/manual/reference/routing-and-custom-models.md「挑弹幕的两个任务组」给 "
            "chat-condense-llm 绑一组；不用模型就 --chat-condense literal")
    return ROUTE_LITERAL, None, []


def _notes(route: str, targets: Sequence[Any]) -> None:
    from ..routing.config import GEMINI_FREE_TIER

    first = targets[0]
    if first.endpoint.provider_tier == GEMINI_FREE_TIER:
        current_reporter().note(
            "chat-condense-free-tier",
            "弹幕浓缩走 Gemini 免费档：免费档的数据会被 Google 用来改进产品，这里送去的是转写与观众的弹幕；不想送就 "
            f"--chat-condense literal，或去掉免费档的 key、改 chat-condense-{route} 的绑定")
    if route == ROUTE_DECISIONS and first.endpoint.api_model_id != CALIBRATED_MODEL:
        _note_uncalibrated(first.endpoint.api_model_id)


def _note_uncalibrated(model: str) -> None:
    current_reporter().note(
        "chat-condense-uncalibrated",
        f"弹幕浓缩用的 Decisions 模型 {model} 没有标定过：门槛线是按 {CALIBRATED_MODEL} 定的，每分钟留下的弹幕字数可能偏离目标")


def _estimate_minutes(asker: _Asker, requests: Sequence[BucketRequest], target: Any) -> int:
    """Minutes at the first row's limits: as many requests a minute as fit whole in its ``tpm`` (one of 35k fills
    the free tier's 50k alone), and no more than its ``rpm``."""
    asked = [r for r in requests if r.questions]
    calls = sum(asker.parts(r) for r in asked)
    if not calls:
        return 0
    size = sum(asker.sent(r) for r in asked) / calls
    per_minute = min(target.fact.tpm // max(1, math.ceil(size)) if target.fact.tpm > 0 else calls,
                     target.fact.rpm if target.fact.rpm > 0 else calls)
    return math.ceil(calls / max(1, per_minute))


def _literal_way(record: Condensation, stable_json: str | Path) -> str:
    """What a stopped task can do instead of waiting: the resume asks the group it recorded, whatever the cell
    binds now, so only that group's own members decide whether a bucket falls back."""
    from ..routing.model_routes import LITERAL_MEMBER, SINGLE_TARGET_GROUP_PREFIX

    redo = f"删掉 {path_beside(stable_json).name} 按现在的 --chat-condense 与绑定重做浓缩（做完的桶也重做）"
    if record.model_group.startswith(SINGLE_TARGET_GROUP_PREFIX):
        return f"要改用字面匹配，只能{redo}"
    return (f"要让模型答不了的桶改用字面匹配，在模型组 {record.model_group} 的 targets 末尾加上 {LITERAL_MEMBER} 再续跑"
            f"（docs/manual/reference/routing-and-custom-models.md「挑弹幕的两个任务组」），或{redo}")


def _note_unseen_tracks(tracks: SideTracks, lines: Sequence[Line], buckets: Sequence[tuple[str, int, Any]]) -> None:
    """Say so for a chat track with comments none of which a window can show: most likely a wrong --offset (the
    sign flipped on a clip) or another stream's chat, which would otherwise pass without a word."""
    span = seen_span(lines)
    if span is None:
        return
    seen = {track for track, _index, _bucket in buckets}
    for track in tracks.tracks:
        if track.kind == KIND_CHAT and track.items and track.id not in seen:
            first, last = min(i.start for i in track.items), max(i.start for i in track.items)
            current_reporter().note(
                "chat-track-unseen",
                f"弹幕轨 {track.id} 的弹幕在第 {first:.0f}–{last:.0f} 秒，纠错窗口看得到的是第 {max(0.0, span[0]):.0f}–"
                f"{span[1]:.0f} 秒，一条都用不上：检查 --offset（录音从回放第 10 分钟截起的切片写 -600）和弹幕文件是不是这一场")


def _no_row_left(track: str, index: int, bucket: Sequence[Comment], lines: Sequence[Line]) -> BucketRecord:
    """With no row of the group left: a bucket of Super Chats alone asks nothing, so it fails no call."""
    if not open_comments(bucket):
        return _literal_record(track, index, bucket, lines)
    raise _Failed(_NO_ROW_LEFT)


def run(tracks: SideTracks, lines: Sequence[Line], *, stable_json: str | Path, mode: str,
        client: Callable[[], Any], counter: Any, artifact_dir: Path | None, task_id: str) -> Condensation:
    """Condense the task's chat tracks before its windows are cut, and return the record.

    A new task takes ``mode``'s route (`auto`: Decisions when `RoleClient.decision_targets` has one, else the
    general LLM when `RoleClient.condense_targets` has one, else literal); a resumed one the route and model group
    it recorded, saying so once when ``mode`` names another route. Only the buckets without a current record are
    done (Decisions one at a time, the general LLM `LLM_LANES` at once). A bucket whose model call fails (the day's
    quota on every row included) takes the literal match when the model group ends in it
    (`model_routes.LITERAL_MEMBER`, owner 2026-11-24), said once at the end (a complete record is never retried);
    without it the record is kept and the task stops, a resume does the rest. ``client`` builds the `RoleClient`
    when one is needed. The general LLM route asks nothing for a `settled` bucket."""
    from ..routing.model_routes import CHAT_CONDENSE_DECISIONS, CHAT_CONDENSE_LLM, LITERAL_MEMBER

    reporter = current_reporter()
    buckets = _chat_buckets(tracks, lines)
    _note_unseen_tracks(tracks, lines, buckets)
    record = read_record(stable_json)
    todo = [(t, i, b) for t, i, b in buckets if record is None or record.done(t, i, b) is None]
    role_client: Any = None
    targets: List[Any] = []
    if record is None and not buckets:
        # No bucket a window shows (a wrong --offset, another stream's chat): nothing to ask and no route to
        # choose. Not written: a record would pin the task to its route once the chat is put right.
        return Condensation(ROUTE_LITERAL, "", complete=True)
    if record is None:
        route, role_client, targets = _route(mode, client)
        record = Condensation(route, targets[0].group_id if targets else "")
    else:
        if mode != MODE_AUTO and mode != record.route:
            reporter.note("chat-condense-recorded", f"弹幕浓缩照这个任务开工时记下的走 {record.route}（不是 --chat-condense "
                          f"{mode}）；要换就删 {path_beside(stable_json).name} 再跑")
        if todo and record.route != ROUTE_LITERAL:
            role_client = client()
            targets = (role_client.decision_targets(group=record.model_group) if record.route == ROUTE_DECISIONS
                       else role_client.condense_targets(group=record.model_group))
    task_group = {ROUTE_DECISIONS: CHAT_CONDENSE_DECISIONS, ROUTE_LLM: CHAT_CONDENSE_LLM}.get(record.route, "")
    falls_back = bool(todo and task_group) and role_client.condense_ends_in_literal(task_group,
                                                                                     group=record.model_group)
    if todo and task_group and not targets and not falls_back:
        raise ChatCondenseError(
            f"弹幕浓缩还有 {len(todo)} 桶没做，这个任务记下的是 {record.route} 模型组 {record.model_group}，但它现在"
            f"没有能用的一行（key 删了、agent 卸了、这个模型组不在了，或今天的额度都用完了）：配回来再续跑；"
            f"{_literal_way(record, stable_json)}")
    current = {(t, i) for t, i, _b in buckets}
    record.buckets = {key: value for key, value in record.buckets.items() if key in current}
    prompt, listing = decisions_prompt(), llm_prompt()
    current_version = {ROUTE_DECISIONS: prompt.version, ROUTE_LLM: listing.version}
    older = sorted({r.prompt_version for r in record.buckets.values()
                    if r.route in current_version and r.prompt_version != current_version[r.route]})
    if older:
        reporter.note("chat-condense-prompt-version", f"弹幕浓缩里有桶是用旧版的题（{'、'.join(older)}）挑的，照用")
    if not todo:
        record.complete = True
        _write(stable_json, record)
        return record
    record.complete = False
    asker: _Asker | None = None
    detail = f"弹幕浓缩 · {record.route}"
    lanes = 1
    if task_group and not targets:  # resumed with no row left, the group ending in the literal match
        make = lambda track, index, bucket: _no_row_left(track, index, bucket, lines)  # noqa: E731
    elif record.route == ROUTE_DECISIONS:
        _notes(record.route, targets)
        asker = _Asker(role_client, record.model_group, counter, _question_limit(targets), artifact_dir, task_id,
                       prompt, input_limit=_input_limit(targets))
        requests = [bucket_request(i, b, lines, prompt) for _t, i, b in todo]
        detail += (f" · {targets[0].endpoint.api_model_id} · 约 {_estimate_minutes(asker, requests, targets[0])} 分钟"
                   "（按限速估）")
        make = lambda track, index, bucket: _decisions_record(asker, track, index, bucket, lines)  # noqa: E731
    elif record.route == ROUTE_LLM:
        _notes(record.route, targets)
        lister = _Lister(role_client, record.model_group, artifact_dir, task_id, listing)
        detail += f" · {targets[0].endpoint.api_model_id}"
        make = lambda track, index, bucket: _llm_record(lister, track, index, bucket, lines)  # noqa: E731
        lanes = LLM_LANES
    else:
        make = lambda track, index, bucket: _literal_record(track, index, bucket, lines)  # noqa: E731
    reporter.progress(STAGE, completed=0, total=len(todo), unit="桶弹幕", detail=detail)
    noted_uncalibrated = bool(targets) and targets[0].endpoint.api_model_id != CALIBRATED_MODEL
    fallbacks: Dict[str, int] = {}
    done = 0
    try:
        for (track, index, bucket), made in _made(todo, make, lanes, falls_back):
            done += 1
            if isinstance(made, _Failed):
                fallbacks[str(made)] = fallbacks.get(str(made), 0) + 1
                made = _literal_record(track, index, bucket, lines, fallback=str(made))
            if (asker is not None and not noted_uncalibrated and asker.last is not None
                    and asker.last.model != CALIBRATED_MODEL):
                _note_uncalibrated(asker.last.model)
                noted_uncalibrated = True
            record.buckets[(track, index)] = made
            _write(stable_json, record)
            reporter.progress(STAGE, completed=done, total=len(todo), unit="桶弹幕", detail=detail)
    except _Failed as exc:
        _write(stable_json, record)
        raise ChatCondenseError(
            f"弹幕浓缩还有 {len(todo) - done} 桶没做：{record.route} 模型组 {record.model_group} 的调用失败（{exc}），这个组"
            f"不以 {LITERAL_MEMBER} 结尾，所以不改用字面匹配。做完的桶已记下，修好之后续跑接着补；{_literal_way(record, stable_json)}"
        ) from exc
    record.complete = True
    _write(stable_json, record)
    if fallbacks:
        reasons = "、".join(f"{reason} {count} 桶" for reason, count in sorted(fallbacks.items()))
        reporter.warning(
            "chat-condense-fallback", f"弹幕浓缩有 {sum(fallbacks.values())} 桶的模型调用失败，改用字面匹配：{reasons}",
            impact="这些桶留下的弹幕是按字面匹配挑的",
            action=f"要重做就删 {path_beside(stable_json).name} 再跑")
    return record

