from __future__ import annotations

import json
from fractions import Fraction
from pathlib import Path

from finesub.llm.side_tracks import condense as cc
from finesub.llm.side_tracks.tracks import SideItem

FIXTURE = Path(__file__).parent / "fixtures" / "chat_condense_bucket.json"


def _comments(*specs) -> list[cc.Comment]:
    """(start, text[, count[, paid]]) per comment."""
    return cc.numbered([SideItem(s[0], None, s[1], count=s[2] if len(s) > 2 else 1,
                                 paid=s[3] if len(s) > 3 else "") for s in specs])


def test_norm_folds_width_case_katakana_and_drops_punctuation():
    assert cc.norm("ＡＢ、カタカナ！ w") == "abかたかなw"


def test_containment_is_exact_and_needs_length_and_run():
    assert cc.containment("あいうえおかきく", "xxあいうえzz") == Fraction(4, 8)
    assert cc.containment("あいう", "あいう") == 0  # shorter than LITERAL_MIN_CHARS
    assert cc.containment("あいうえお", "あいxx") == 0  # run shorter than LITERAL_MIN_RUN
    assert cc.containment("あいうえおかきくけ", "あいう") == cc.LITERAL_BAR.theta


def test_literal_scores_read_the_minute_after_the_comment():
    bucket = _comments((10.0, "あいうえお"))
    early = [cc.Line(9.9, "あいうえお")]
    late = [cc.Line(70.0, "あいうえお")]
    inside = [cc.Line(69.9, "あいうえお")]
    assert cc.literal_scores(bucket, early) == {1: 0}
    assert cc.literal_scores(bucket, late) == {1: 0}
    assert cc.literal_scores(bucket, inside) == {1: 1}


def test_bucketed_by_minute_in_track_order():
    got = cc.bucketed(_comments((59.9, "a"), (60.0, "b"), (61.0, "c")))
    assert {b: [c.number for c in v] for b, v in got.items()} == {0: [1], 1: [2, 3]}


def test_tie_order_spreads_the_cut_tier_and_leaves_room_for_super_chats():
    specs = [(float(k), f"c{k}") for k in range(25)] + [(30.5, "", 1, "¥500")]
    specs[3] = (3.0, "many", 5)
    bucket = _comments(*specs)
    order = cc.tie_order(bucket)
    assert order[0].text == "many"  # the higher count tier first
    room = cc.TIE_ORDER_CUT - 1 - 1  # one Super Chat, one comment in the higher tier
    tier = [c for c in bucket if not c.paid and c.text != "many"]
    picks = [tier[int((k + 0.5) * len(tier) / room)] for k in range(room)]
    assert order[1:1 + room] == picks
    assert order[1 + room:] == [c for c in tier if c not in picks]
    assert all(not c.paid for c in order)


def test_ranked_breaks_ties_in_tie_order():
    bucket = _comments((1.0, "a", 1), (2.0, "b", 3), (3.0, "c", 1))
    order = cc.ranked(bucket, {1: 0.5, 2: 0.5, 3: 0.9})
    assert [c.number for c in order] == [3, 2, 1]


def test_deduped_skips_near_copies_of_kept_ones():
    bucket = _comments((1.0, "マイクラやる？"), (2.0, "まいくらやる"), (3.0, "別の話題です"))
    assert [c.number for c in cc.deduped(bucket)] == [1, 3]


def test_ladder_takes_the_largest_n_over_its_line_without_floor_or_cap():
    bucket = _comments(*[(float(k), f"話題{k}番目のコメント") for k in range(120)])
    scores = {c.number: 0.5 for c in bucket}
    order = cc.ranked(bucket, scores)
    assert cc.ladder_count(order, scores) == 102  # 0.5 >= 0.09 + 0.004 * 102, not * 103: no cap below that
    low = {c.number: 0.05 for c in bucket}
    assert cc.ladder_count(order, low) == 0  # no floor
    steps = {**low, 1: 0.5, 2: 0.2}
    assert cc.ladder_count(cc.ranked(bucket, steps), steps) == 2  # 0.2 >= 0.098; 0.05 < 0.102


def test_literal_bar_takes_half_the_ties_rounded_up_and_at_least_three():
    third = cc.LITERAL_BAR.theta
    bucket = _comments(*[(float(k), f"異なる話{k}です") for k in range(6)])
    scores = {1: Fraction(1, 2), 2: third, 3: third, 4: third, 5: Fraction(0), 6: Fraction(0)}
    order = cc.ranked(bucket, scores)
    assert cc.literal_count(order, scores) == 1 + 2  # above, then ceil(3 / 2) of the ties
    assert cc.literal_count(order, {k: Fraction(0) for k in scores}) == 3
    assert cc.literal_count(order[:2], {k: Fraction(0) for k in scores}) == 2


def test_probabilities_rank_unclipped():
    bucket = _comments((1.0, "あいうえお"), (2.0, "かきくけこ"), (3.0, "さしすせそ"))
    kept = cc.decisions_kept(bucket, {1: 0.995, 2: 1.0, 3: 0.0})
    assert [c.number for c in kept] == [2, 1]  # clipped to 0.99 the two would tie, and track order puts 1 first


def test_super_chats_are_kept_unasked_in_track_order():
    bucket = _comments((1.0, "あいうえお"), (2.0, "", 1, "¥1,000"), (3.0, "かきくけこ"))
    assert [c.number for c in cc.open_comments(bucket)] == [1, 3]
    request = cc.bucket_request(0, bucket, [])
    assert [q.name for q in request.questions] == ["c1", "c3"]
    assert [c.number for c in cc.with_super_chats(bucket, bucket[2:])] == [2, 3]


def test_transcript_runs_from_half_a_minute_before_to_the_next_bucket_end():
    lines = [cc.Line(s, str(s)) for s in (29.9, 30.0, 100.0, 179.9, 180.0)]
    assert [line.start for line in cc.transcript_lines(lines, 1)] == [30.0, 100.0, 179.9]
    assert [line.start for line in cc.transcript_lines(lines, 0)] == [29.9, 30.0, 100.0]


def test_questions_are_dealt_round_robin():
    qs = [cc.Question(f"c{k}", "") for k in range(1, 8)]
    assert [[q.name for q in p] for p in cc.dealt(qs, 3)] == [["c1", "c4", "c7"], ["c2", "c5"], ["c3", "c6"]]


def test_an_experiment_bucket_comes_out_as_the_experiment_had_it():
    """A bucket of round 3 (its comments, transcript, the stored GAr request and answers, and what the experiment
    kept with the ladder bar and M@150, no cap): `explore/side_track_ab/condense_parity.py` checks all of them."""
    case = json.loads(FIXTURE.read_text(encoding="utf-8"))
    bucket = [cc.Comment(i["number"], SideItem(i["start"], None, i["text"], count=i["count"], paid=i["paid"]))
              for i in case["items"]]
    lines = [cc.Line(r["start"], r["text"]) for r in case["lines"]]
    request = cc.bucket_request(case["bucket"], bucket, lines)
    assert request.shared == case["shared"]
    assert [q.name for q in request.questions] == case["question_names"]
    assert {q.name: q.text for q in request.questions[:2]} == case["questions_sample"]
    prompt = cc.decisions_prompt()
    assert {"true_description": prompt.helps, "false_description": prompt.no_help} == case["criteria"]
    answers = {int(k[1:]): v for k, v in case["answers"].items()}
    assert [c.number for c in cc.decisions_kept(bucket, answers)] == case["decisions_kept"]
    assert [c.number for c in cc.literal_kept(bucket, lines)] == case["literal_kept"]


# --- the general LLM route ----------------------------------------------------------------------------------


def test_a_listing_reads_rows_once_and_counts_the_bad_lines():
    reply = "3|15.0|read|5\n9|15.0|read|5\nwhy: it reads it\n1|12.0|answer|4\n3|15.0|wave|2\n"
    assert cc.parse_listing(reply, {1, 2, 3}) == ([(3, 5), (1, 4)], 2, True)
    assert cc.parse_listing("NONE", {1}) == ([], 0, True)
    assert cc.parse_listing("I cannot tell.", {1}) == ([], 1, False)
    # A fenced reply: the fences are bad lines, the rows (spaces around the cells included) still read.
    assert cc.parse_listing("```\n 2 | 7.5 | word | 3 \n```", {2}) == ([(2, 3)], 2, True)


def test_the_llm_route_keeps_all_it_lists_then_m_s_picks_that_are_not_near_copies():
    bucket = _comments((1.0, "かわいい"), (2.0, "マイクラやる？"), (3.0, "マイクラやる？？"), (4.0, "こんばんは"),
                       (5.0, "おなかすいた"), (6.0, "スパチャ", 1, "¥500"))
    lines = [cc.Line(8.0, "今日はマイクラやるよ")]
    # listed: 4 (sure 3), 2 (sure 5, so first), and 3 (a near-copy of 2, skipped); M then adds 2 (already kept)
    # and, for its floor of three, two more: those not near-copies of a kept one
    kept = cc.llm_kept(bucket, [(4, 3), (2, 5), (3, 5)], lines)
    assert [c.number for c in kept[:2]] == [2, 4]
    assert 3 not in {c.number for c in kept} and 6 not in {c.number for c in kept}
    assert {c.number for c in kept[2:]} <= {1, 5} and {c.number for c in kept[2:]} == {
        c.number for c in cc.literal_kept(bucket, lines)} - {2, 3, 4}


def test_an_llm_request_shows_the_minute_s_open_comments_and_the_transcript():
    bucket = _comments((61.0, "マイクラやる？", 3), (62.0, "スパチャ", 1, "¥500"))
    user = cc.llm_request(1, bucket, [cc.Line(20.0, "前"), cc.Line(31.0, "はじめ"), cc.Line(119.0, "あと")])
    assert "comments posted between 60 and 120 seconds, and streamer lines that start from 55 to 150" in user
    assert "Minute 60 to 120 seconds:\n1|61.0|マイクラやる？ ×3" in user and "スパチャ" not in user
    assert "31.0|はじめ\n119.0|あと" in user and "前" not in user
    assert cc.llm_request(1, bucket[1:], []) == ""
