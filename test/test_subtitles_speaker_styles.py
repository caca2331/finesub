"""Small tracks, colours by person with recycling, and the 「其他」 lanes (`subtitles.speaker_styles`)."""

from finesub.subtitles import speaker_styles as ss
from finesub.subtitles.speaker_styles import GREY, PALETTE


def _talk(label, start, seconds, lines=1, every=1.0):
    """`lines` lines of `label`, together `seconds` long, from `start`, `every` seconds apart."""
    each = seconds / lines
    return [(label, start + n * (each + every), start + n * (each + every) + each) for n in range(lines)]


def test_a_track_is_small_only_under_both_the_seconds_and_the_share():
    assert ss.is_small(19.9, 1000)
    assert not ss.is_small(20.0, 1000)
    assert not ss.is_small(10.0, 150)  # 6.7% of the talk
    assert ss.is_small(10.0, 250)


def test_a_person_is_the_name_of_a_named_track_or_the_label_itself():
    assert ss.person("s11-中島愛") == ss.person("s1-中島愛") == "中島愛"
    assert ss.person("中島愛") == "中島愛"
    assert ss.person("s3") == "s3"
    assert ss.person("s3-a-b") == "a-b"


def test_two_tracks_of_one_name_share_a_colour_even_when_one_is_small():
    events = [*_talk("s1-Ema", 0, 300, 30), *_talk("s2-Ken", 5, 300, 30), *_talk("s3-Ema", 400, 5)]
    colours = ss.colours(events)
    assert colours["s3-Ema"] == colours["s1-Ema"] == PALETTE[0]
    assert colours["s2-Ken"] == PALETTE[1]


def test_a_person_whose_tracks_together_are_small_is_grey():
    events = [*_talk("s1-Ema", 0, 300, 30), *_talk("s2-Ken", 400, 8), *_talk("s3", 500, 100, 10)]
    colours = ss.colours(events)
    assert colours["s2-Ken"] == GREY
    assert colours["s3"] != GREY  # a bare main track is coloured too


def test_without_any_name_big_tracks_are_coloured_and_small_ones_grey():
    events = [*_talk("s1", 0, 300, 30), *_talk("s2", 10, 300, 30), *_talk("s3", 50, 5)]
    assert ss.colours(events) == {"s1": PALETTE[0], "s2": PALETTE[1], "s3": GREY}


def test_a_colour_comes_back_only_once_its_holder_is_quiet_past_the_recycling_time():
    first = _talk("s1", 0, 100, 10)  # ends about 109
    late = _talk("s2", 109 + ss.RECYCLE_AFTER + 1, 100, 10)
    early = _talk("s3", 109 + ss.RECYCLE_AFTER - 5, 100, 10)
    keep = _talk("s4", 0, 2000, 100, every=5)  # holds black's successor all along
    assert ss.colours([*keep, *first, *late])["s2"] == ss.colours([*keep, *first, *late])["s1"]
    colours = ss.colours([*keep, *first, *early])
    assert colours["s3"] != colours["s1"]


def test_a_free_colour_is_taken_in_palette_order():
    events = [*_talk("s1", 0, 100, 10), *_talk("s2", 0, 1000, 50), *_talk("s3", 500, 100, 10)]
    colours = ss.colours(events)
    assert (colours["s1"], colours["s2"], colours["s3"]) == (PALETTE[0], PALETTE[1], PALETTE[0])


def test_grey_labels_are_grey_and_do_not_count_as_names():
    events = [*_talk("s1", 0, 300, 30), *_talk("other", 5, 300, 30)]
    assert ss.colours(events, grey=["other"]) == {"s1": PALETTE[0], "other": GREY}


def test_more_people_than_the_palette_get_distinct_extra_colours():
    events = [event for n in range(12) for event in _talk(f"s{n + 1}", n, 300, 3, every=1000)]
    colours = ss.colours(events)
    assert len(set(colours.values())) == 12 and GREY not in colours.values()


def _lane_events():
    big = _talk("s1", 0, 2000, 200, every=2)
    return big, [
        *big,
        ("s2", 100, 102), ("s2", 400, 402),  # a long gap of its own
        ("s3", 200, 203),  # fits inside s2's gap, 98 s from either line
        ("s4", 120, 121),  # 18 s from s2's first line: too close, a second lane
        ("s5-Ken", 600, 602),  # named: keeps its own track
    ]


def test_unnamed_small_tracks_go_whole_onto_the_first_lane_far_enough_from_the_others():
    _, events = _lane_events()
    assert ss.lanes(events) == {"s2": "其他1", "s3": "其他1", "s4": "其他2"}


def test_a_small_track_is_never_split_across_lanes_even_when_only_one_line_clashes():
    events = [*_talk("s1", 0, 2000, 200, every=2), ("s2", 100, 102), ("s2", 1000, 1002),
              ("s3", 990, 992), ("s3", 3000, 3001)]
    assert ss.lanes(events) == {"s2": "其他1", "s3": "其他2"}


def test_a_lane_keeps_the_catch_all_out_and_the_look_puts_lanes_in_grey():
    _, events = _lane_events()
    events = [*events, ("other", 700, 701)]
    look = ss.look(events, with_lanes=True, grey=["other"])
    assert look.style_of["s2"] == look.style_of["s3"] == "其他1"
    assert look.style_of["other"] == "other" and look.style_of["s5-Ken"] == "s5-Ken"
    assert look.colour["其他1"] == look.colour["其他2"] == GREY


def test_without_lanes_small_tracks_keep_their_own_styles_and_go_grey():
    _, events = _lane_events()
    look = ss.look(events, with_lanes=False)
    assert look.style_of["s2"] == "s2" and look.colour["s2"] == GREY
    assert look.colour["s1"] == PALETTE[0]  # a bare main track is coloured beside a name too


def test_a_file_with_no_events_has_no_styles():
    assert ss.look([], with_lanes=True) == ss.Look({}, {})


def test_a_lane_skips_a_name_a_label_already_has():
    events = [*_talk("s1", 0, 2000, 200, every=2), ("其他1", 50, 60), ("s2", 100, 102)]
    assert ss.lanes(events) == {"s2": "其他2"}


def test_the_talk_given_wins_over_the_lines_and_a_label_with_none_is_small():
    events = [*_talk("s1", 0, 300, 30), *_talk("s2", 5, 300, 30)]
    assert ss.colours(events, seconds={"s1": 600.0}) == {"s1": PALETTE[0], "s2": GREY}


def test_when_every_track_is_small_all_are_grey_and_go_onto_lanes():
    events = [("s1", 0, 5), ("s2", 30, 35)]
    assert ss.colours(events) == {"s1": PALETTE[0], "s2": PALETTE[1]}  # 50% each: not small
    events = [("s1", 0, 1), *[(f"s{n}", n * 100.0, n * 100.0 + 1) for n in range(2, 40)]]
    assert set(ss.colours(events).values()) == {GREY} and set(ss.lanes(events).values()) == {"其他1"}


def test_people_starting_together_take_colours_in_order_of_appearance():
    events = [*_talk("s2", 0, 300, 30), *_talk("s1", 0, 300, 30)]
    assert ss.colours(events) == {"s2": PALETTE[0], "s1": PALETTE[1]}


def test_a_bare_main_track_beside_names_takes_a_colour_of_its_own():
    events = [*_talk("s1-Ema", 0, 300, 30), *_talk("s2", 5, 300, 30)]
    assert ss.colours(events) == {"s1-Ema": PALETTE[0], "s2": PALETTE[1]}
