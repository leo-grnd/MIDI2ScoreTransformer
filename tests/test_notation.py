"""Bars, keys and page layout found from the notes."""
import xml.etree.ElementTree as ET

import numpy as np
import pretty_midi
import pytest
import torch
from check_score import check_score, read_measures
from conftest import make_tokens

import analysis
from notation import PLAIN, QUARTER, TRIPLET, Event, assign_voices, note_symbols, rest_symbols
from tokenizer import MultistreamTokenizer


def waltz_or_march(beats, bars, bar_length):
    """A bass note then chords, repeated every `beats` quarters, with bar lines every `bar_length`."""
    notes = []
    for k in range(bars):
        root = 36 + [0, 5, 7, 0][k % 4]
        for b in range(beats):
            t = k * beats + b
            if b == 0:
                notes += [(t, root, 1), (t, 72 + k % 3, beats)]
            else:
                notes += [(t, root + 12, 1), (t, root + 16, 1)]
    total = beats * bars
    return [
        (bar_length, sorted((t - s, p, d) for t, p, d in notes if s <= t < s + bar_length))
        for s in range(0, total - total % bar_length, bar_length)
    ]


@pytest.mark.parametrize("beats, written, expected", [(4, 3, "4/4"), (3, 4, "3/4"), (4, 4, "4/4"), (3, 3, "3/4")])
def test_wrong_bars_are_corrected(write_score, beats, written, expected):
    path = write_score(make_tokens(waltz_or_march(beats, 24, written)))
    found = [m["signature"] for m in read_measures(path) if m["signature"]]
    assert expected in found[:2]
    # The bass opens nearly all bars
    opens = [any(n["start"] == 0 and n["staff"] == "2" and n["step"] for n in m["notes"]) for m in read_measures(path)]
    lowest = [min((n["octave"] for n in m["notes"] if n["step"] and n["start"] == 0), default=None) for m in read_measures(path)]
    assert np.mean(opens) > 0.9 and np.mean([x == "2" or x == "1" for x in lowest]) > 0.9


def test_notes_do_not_move_when_bars_do():
    streams = make_tokens(waltz_or_march(4, 24, 3))
    corrected, plain = (MultistreamTokenizer.detokenize_mxl(streams, correct=c) for c in (True, False))
    places = [sorted((float(n.offset), n.pitch.midi, float(n.quarterLength)) for n in s.flatten().notes) for s in (corrected, plain)]
    assert places[0] == places[1]


def test_bars_can_be_kept():
    score = MultistreamTokenizer.detokenize_mxl(make_tokens(waltz_or_march(4, 24, 3)), correct=False)
    assert {t.ratioString for t in score.recurse().getElementsByClass("TimeSignature")} == {"3/4"}


@pytest.mark.parametrize("factor", [2, 0.5])
def test_note_values(factor):
    tokens = make_tokens(waltz_or_march(4, 24, 4))
    scores = [MultistreamTokenizer.detokenize_mxl(tokens, note_values=f) for f in (1, factor)]
    before, after = (sorted((float(n.offset), n.pitch.midi, float(n.quarterLength)) for n in s.flatten().notes) for s in scores)
    assert after == [(t * factor, p, d * factor) for t, p, d in before]
    bars = [len(s.parts[0].getElementsByClass("Measure")) for s in scores]
    assert bars[1] == bars[0] * factor
    assert {t.ratioString for t in scores[1].recurse().getElementsByClass("TimeSignature")} == {"4/4"}


def test_pickup(write_score):
    bar = (4, [(0, 60, 1), (0, 48, 4), (1, 62, 1), (2, 64, 1), (3, 65, 1)])
    path = write_score(make_tokens([(1, [(0, 67, 1)])] + [bar] * 6))
    measures = ET.parse(path).getroot().findall("part/measure")
    assert [m.get("number") for m in measures[:3]] == ["0", "1", "2"]
    assert [m.get("implicit") for m in measures[:2]] == ["yes", "no"]
    assert [m["signature"] for m in read_measures(path)][:3] == ["4/4", None, None]
    assert check_score(path)["bars too short"] == 0


def test_key_needs_the_fewest_accidentals(write_score):
    # B major, written with sharps, but the model announces seven flats
    scale = [(59, 5), (61, 3), (63, 3), (64, 5), (66, 3), (68, 3), (70, 3), (71, 5)]
    bar = (4, [(i / 2, p, 0.5, dict(accidental=a, hand=0)) for i, (p, a) in enumerate(scale)])
    path = write_score(make_tokens([bar] * 8, key=-7))
    assert {m["fifths"] for m in read_measures(path)} == {5}
    checks = check_score(path)
    assert checks["useless accidentals"] == checks["missing accidentals"] == 0
    assert "<alter>-1" not in path.read_text(encoding="utf8")


def test_wrong_key_is_corrected(write_score):
    # G major, but the model announces C major
    bar = (4, [(i / 2, p, 0.5, dict(accidental=3 if p == 66 else 5)) for i, p in enumerate((67, 69, 71, 72, 74, 66, 67, 62))])
    path = write_score(make_tokens([bar] * 8, key=0))
    assert {m["fifths"] for m in read_measures(path)} == {1}


def test_key_of_the_model_decides_a_tie(write_score):
    bar = (4, [(0, 60, 1), (1, 62, 1), (2, 64, 1), (3, 67, 1)])  # in C, F and G major
    for key in (-1, 0, 1):
        assert {m["fifths"] for m in read_measures(write_score(make_tokens([bar] * 4, key=key)))} == {key}


def test_accidentals_are_cancelled(write_score):
    sharp, natural = dict(accidental=3), dict(accidental=5)
    bar = (4, [(0, 66, 1, sharp), (1, 66, 1, sharp), (2, 65, 1, natural), (3, 65, 1, natural)])
    path = write_score(make_tokens([bar] * 2))
    assert [n["shown"] for n in next(read_measures(path))["notes"] if n["step"] and n["staff"] == "1"] == ["sharp", None, "natural", None]


def test_one_part_with_two_staves(write_score):
    path = write_score(make_tokens(waltz_or_march(4, 4, 4)))
    root = ET.parse(path).getroot()
    assert len(root.findall("part")) == 1
    assert root.findtext("part/measure/attributes/staves") == "2"
    assert root.findtext("part-list/score-part/part-name") == "Piano"
    assert "Music21 Fragment" not in path.read_text(encoding="utf8")
    voices = {s: {n["voice"] for m in read_measures(path) for n in m["notes"] if n["staff"] == s} for s in "12"}
    assert not voices["1"] & voices["2"]


def test_written_score_is_read_back(tmp_path, custom_music21):
    """Writing a score and reading it with the project's own parser gives the same values."""
    from score_utils import postprocess_score

    second = dict(voice=2, stem=1)
    bars = [
        (4, [(0, 48, 4, dict(voice=5)), (0, 60, 2, second), (0, 72, 1), (1, 74, 1), (2, 66, 2, dict(accidental=3, **second)), (2, 76, 1.5), (3.5, 77, 0.5)]),
        (4, [(0, 43, 2, dict(voice=5)), (0, 79, 1 / 3), (1 / 3, 77, 1 / 3), (2 / 3, 76, 1 / 3), (1, 74, 3), (2, 47, 2, dict(voice=5))]),
        (4, [(0, 48, 4, dict(voice=5)), (0, 72, 4), (0, 76, 4)]),
    ]  # fmt: skip
    tokens = make_tokens(bars)
    score = postprocess_score(MultistreamTokenizer.detokenize_mxl(tokens, correct=False))
    path = tmp_path / "score.musicxml"
    score.write("musicxml", str(path), makeNotation=False)
    again = MultistreamTokenizer.tokenize_mxl(str(path))
    for k in ("offset", "downbeat", "duration", "pitch", "keysignature", "grace", "hand", "voice"):
        assert torch.equal(again[k].argmax(-1), tokens[k].argmax(-1)), k


def test_beams_and_triplets(write_score):
    third = 1 / 3
    bar = (4, [(0, 72, 0.5), (0.5, 74, 0.5), (1, 72, 0.25), (1.25, 74, 0.25), (1.5, 76, 0.5), (2, 72, third), (2 + third, 74, third), (2 + 2 * third, 76, third), (3, 72, 1)])
    path = write_score(make_tokens([bar] * 2))
    notes = [n for n in ET.parse(path).getroot().find("part/measure").findall("note") if n.findtext("staff") == "1"]
    assert ["/".join(b.text for b in n.findall("beam")) for n in notes] == [
        "begin", "end", "begin/begin", "continue/end", "end", "begin", "continue", "end", "",
    ]  # fmt: skip
    assert [t.get("type") for n in notes for t in n.findall("notations/tuplet")] == ["start", "stop"]


def test_long_note_is_tied_over_the_bar_line(write_score):
    bars = [(4, [(0, 72, 3), (3, 74, 2)]), (4, [(1, 76, 3)])]
    path = write_score(make_tokens(bars + [(4, [(0, 72, 4)])] * 2))
    ties = [[t.get("type") for t in n.findall("tie")] for n in ET.parse(path).getroot().iter("note") if n.findtext("pitch/step") == "D"]
    assert ties == [["start"], ["stop"]]


def test_high_left_hand_gets_a_treble_clef(write_score):
    low, high = [(4, [(i, p, 1, dict(hand=1)) for i in range(4)]) for p in (45, 81)]
    path = write_score(make_tokens([low] * 3 + [high] * 6 + [low] * 3))
    clefs = [(int(m.get("number")), c.findtext("sign")) for m in ET.parse(path).getroot().iter("measure") for c in m.iter("clef") if c.get("number") == "2"]
    assert clefs == [(1, "F"), (4, "G"), (10, "F")]


def test_grace_notes_follow_each_other(write_score):
    grace = dict(grace=1)
    bar = (4, [(0, 71, 0, grace), (0, 74, 0, grace), (0, 72, 4)])
    path = write_score(make_tokens([bar] * 2))
    notes = [n for n in next(read_measures(path))["notes"] if n["step"] and n["staff"] == "1"]
    assert [(n["step"], n["grace"]) for n in notes] == [("B", True), ("D", True), ("C", False)]


def performance_of(tokens, speed):
    """The same notes, played at `speed(quarter)` quarters for a minute."""
    score = MultistreamTokenizer.detokenize_mxl(tokens, correct=False)
    clock = {}
    now = 0.0
    for q in range(200):
        clock[q] = now
        now += 60 / speed(q)
    notes = [pretty_midi.Note(80, n.pitch.midi, clock[int(n.offset)], clock[int(n.offset)] + 0.1) for n in score.flatten().notes]
    return sorted(notes, key=lambda n: (n.start, n.pitch))


@pytest.mark.parametrize("tempo_map", [False, True])
def test_tempo(tmp_path, tempo_map):
    from score_utils import postprocess_score

    tokens = make_tokens([(4, [(i, 60 + i, 1) for i in range(4)])] * 12)
    played = performance_of(tokens, lambda q: 90 if q < 32 else 45)
    score = postprocess_score(MultistreamTokenizer.detokenize_mxl(tokens, played, tempo_map=tempo_map))
    path = tmp_path / "score.musicxml"
    score.write("musicxml", str(path), makeNotation=False)
    root = ET.parse(path).getroot()
    assert [m.findtext("per-minute") for m in root.iter("metronome")] == ["90"]  # only one is printed
    heard = [float(s.get("tempo")) for s in root.iter("sound") if s.get("tempo")]
    assert heard == ([90] * 8 + [45] * 4 if tempo_map else [90])


@pytest.mark.parametrize("seed", range(12))
def test_nonsense_is_written_without_losing_notes(write_score, seed):
    """Whatever the model predicts, the score can be saved and holds all the notes."""
    g = np.random.default_rng(seed)
    bars = []
    for _ in range(g.integers(1, 12)):
        places = np.sort(g.integers(0, 144, g.integers(1, 12))) / 24
        pitches = g.permutation(np.arange(21, 109))[: len(places)]  # no doubled notes
        other = [dict(accidental=g.integers(0, 6), voice=g.integers(1, 9), stem=g.integers(0, 3), hand=g.integers(0, 2), grace=int(g.random() < 0.1)) for _ in places]
        bars.append((g.integers(1, 145) / 24, [(t, int(p), g.integers(1, 97) / 24, o) for t, p, o in zip(places, pitches, other)]))
    path = write_score(make_tokens(bars, key=int(g.integers(-7, 8))))
    notes = [n for m in read_measures(path) for n in m["notes"] if n["step"] and not n["tied"]]
    assert len(notes) == sum(len(b) for _, b in bars)
    checks = check_score(path)
    assert not any(checks[k] for k in ("bars too long", "bars too short", "voices with missing rests", "voices with overlaps"))


def test_a_single_note(write_score):
    path = write_score(make_tokens([(4, [(0, 60, 1)])]))
    assert check_score(path)["bars"] == 1


def test_time_signature_of_unusual_lengths():
    assert [analysis.time_signature(x) for x in (0.75, 1, 2.5, 3.5, 4.5, 5, 6)] == [
        (3, 16), (1, 4), (5, 8), (7, 8), (9, 8), (5, 4), (12, 8),
    ]  # fmt: skip
    numerator, denominator = analysis.time_signature(4 + 1 / 6)  # impossible to write: a little longer
    assert 4 + 1 / 6 < 4 * numerator / denominator < 4.3


def test_rests_show_the_beats():
    def quarters(start, end, compound=False):
        return [x / QUARTER for x in rest_symbols(int(start * QUARTER), int(end * QUARTER), compound)]

    assert quarters(0, 4) == [4]
    assert quarters(0.25, 4) == [0.25, 0.5, 1, 2]
    assert quarters(1, 3) == [1, 1]
    assert quarters(0, 3, compound=True) == [3]
    assert quarters(0.5, 3, compound=True) == [0.5, 0.5, 1.5]


def test_symbols_of_any_length_add_up():
    for start in range(0, 48):
        for length in range(1, 97):
            a, b = start * QUARTER // 24, (start + length) * QUARTER // 24
            for symbols in (note_symbols(a, b, 0), rest_symbols(a, b, False), rest_symbols(a, b, True)):
                assert sum(symbols) == b - a and set(symbols) <= PLAIN | TRIPLET


def test_voices_do_not_overlap():
    events = [Event(a, b, [None], v) for a, b, v in ((0, 4, 1), (0, 2, 1), (2, 4, 2), (1, 3, 1), (4, 6, 1), (3, 6, 2))]
    voices = assign_voices(events)
    assert sorted(id(e) for v in voices.values() for e in v) == sorted(map(id, events))
    for inside in voices.values():
        assert all(a.end <= b.start for a, b in zip(inside, inside[1:]))
