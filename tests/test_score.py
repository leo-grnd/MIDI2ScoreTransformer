"""The written MusicXML, from predicted values that are known."""
import pytest
from check_score import check_score, read_measures
from conftest import make_tokens


def notes_of(path, part=0):
    """[(bar, start, pitch, length)] of a part, without rests."""
    steps = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
    result = []
    for m in read_measures(path):
        if m["part"] == part:
            for n in m["notes"]:
                if n["step"]:
                    result.append((int(m["number"]), n["start"], 12 * (int(n["octave"]) + 1) + steps[n["step"]] + n["alter"], n["length"]))
    return sorted(result)


def signatures(path):
    return [m["signature"] for m in read_measures(path) if m["part"] == 0]


def bars_of(length, count, beat=1.0):
    """`count` bars filled with notes of `beat` quarters, with a chord at the end."""
    bars = [(length, [(i * beat, 60 + i, beat) for i in range(round(length / beat))]) for _ in range(count)]
    return bars + [(length, [(0, 60, length), (0, 64, length)])]


def test_notes_are_written_where_they_were_predicted(write_score):
    path = write_score(make_tokens([(4, [(0, 60, 2), (0, 48, 4), (2, 64, 2)]), (4, [(0, 67, 1.5), (0, 50, 4), (1.5, 65, 0.5)])]))
    assert notes_of(path) == [(1, 0, 60, 2), (1, 2, 64, 2), (2, 0, 67, 1.5), (2, 1.5, 65, 0.5)]
    assert notes_of(path, part=1) == [(1, 0, 48, 4), (2, 0, 50, 4)]


@pytest.mark.parametrize("length, expected", [(1.5, "3/8"), (3, "3/4"), (4, "4/4"), (4.5, "9/8"), (5, "5/4"), (6, "12/8")])
def test_time_signature(write_score, length, expected):
    assert signatures(write_score(make_tokens(bars_of(length, 3, 0.5))))[0] == expected


@pytest.mark.xfail(strict=True, reason="bars of two quarters are always written 4/8")
def test_time_signature_two_four(write_score):
    assert signatures(write_score(make_tokens(bars_of(2, 3))))[0] == "2/4"


@pytest.mark.xfail(strict=True, reason="bars of three quarters are always written 3/4 (issue 11)")
def test_time_signature_six_eight(write_score):
    bar = (3, [(0, 60, 1), (1, 62, 0.5), (1.5, 64, 1), (2.5, 65, 0.5), (0, 48, 1.5), (1.5, 50, 1.5)])
    bar = (3, sorted(bar[1]))
    assert signatures(write_score(make_tokens([bar] * 6)))[0] == "6/8"


@pytest.mark.xfail(strict=True, reason="the last note of a piece can not open a bar")
def test_last_bar_with_a_single_note(write_score):
    path = write_score(make_tokens([(4, [(0, 60, 1), (1, 62, 1), (2, 64, 1), (3, 65, 1)]), (4, [(0, 67, 4)])]))
    assert (2, 0, 67, 4) in notes_of(path)


@pytest.mark.xfail(strict=True, reason="rests are only added if the whole bar is too short")
def test_each_voice_is_complete(write_score):
    second = dict(voice=2, stem=1)
    bar = (4, [(0, 60, 2, second), (0, 72, 4)])
    assert check_score(write_score(make_tokens([bar, bar])))["voices with missing rests"] == 0


@pytest.mark.xfail(strict=True, reason="accidentals are repeated at each note")
def test_accidental_is_shown_once_per_bar(write_score):
    sharp = dict(accidental=3)
    bar = (4, [(0, 61, 1, sharp), (1, 61, 1, sharp), (2, 61, 1, sharp), (3, 61, 1, sharp)])
    assert check_score(write_score(make_tokens([bar, bar])))["useless accidentals"] == 0
