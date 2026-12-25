"""The tools that measure the results must themselves be right."""
import numpy as np
import pytest
import torch
from check_score import check_score
from common import STREAMS, indices_to_tokens, tokens_to_indices
from compare_reference import compare_predictions, normalize
from conftest import make_tokens


def test_saved_predictions_lose_nothing():
    tokens = make_tokens([(4, [(0, 60, 1), (1, 62, 1), (2, 64, 2)])])
    for k in STREAMS:
        tokens[k][1] = 0
    tokens["pad"][1] = 0
    again = indices_to_tokens(tokens_to_indices(tokens, 3))
    assert all(torch.equal(tokens[k], again[k]) for k in tokens)


def test_a_single_changed_value_is_detected(tmp_path):
    arrays = tokens_to_indices(make_tokens([(4, [(i / 4, 60 + i, 0.25) for i in range(16)])]), 16)
    for folder in "ab":
        (tmp_path / folder).mkdir()
        np.savez(tmp_path / folder / "song.npz", **arrays)
    assert compare_predictions(tmp_path / "a", tmp_path / "b")
    arrays["voice"][7] += 1
    np.savez(tmp_path / "b" / "song.npz", **arrays)
    assert not compare_predictions(tmp_path / "a", tmp_path / "b")


def test_finding_one_more_trill_never_lowers_the_score():
    from evaluate import average

    def result(piece, right, invented, missed):
        f1 = 2 * right / (2 * right + invented + missed) if right else None
        return {"piece": piece, "sim.TrillTP": right, "sim.TrillFP": invented, "sim.TrillFN": missed, "sim.TrillF1": f1}

    before = {"a": result("x", 4, 0, 1), "b": result("y", 0, 0, 5)}
    after = {"a": result("x", 4, 0, 1), "b": result("y", 1, 0, 4)}
    assert average(after, "sim.TrillF1") > average(before, "sim.TrillF1")
    assert average(after, "sim.TrillF1", per_performance=True) < average(before, "sim.TrillF1", per_performance=True)


def test_nothing_to_compare_is_not_a_success(tmp_path):
    assert not compare_predictions(tmp_path, tmp_path)


def test_only_dates_and_names_are_ignored():
    a = '<software>x 1</software><encoding-date>2026-01-01</encoding-date><score-part id="P0123456789abcdef01"/><step>C</step>'
    assert normalize(a) == normalize(a.replace("2026", "2025").replace("0123456789abcdef", "fedcba9876543210"))
    assert normalize(a) != normalize(a.replace("<step>C", "<step>D"))


BAR = """<score-partwise><part id="P1"><measure number="1"><attributes><divisions>4</divisions><key><fifths>1</fifths></key>
<time><beats>2</beats><beat-type>4</beat-type></time></attributes>{}</measure></part></score-partwise>"""


def note(step, duration, octave=4, alter=0, shown="", extra=""):
    shown = f"<accidental>{shown}</accidental>" if shown else ""
    pitch = f"<pitch><step>{step}</step><alter>{alter}</alter><octave>{octave}</octave></pitch>"
    return f"<note>{extra}{pitch}<duration>{duration}</duration><voice>1</voice>{shown}</note>"


@pytest.mark.parametrize(
    "notes, problem",
    [
        ([note("C", 4), note("F", 4, alter=1)], None),
        ([note("C", 4)], "bars too short"),
        ([note("C", 4), note("D", 8)], "bars too long"),
        ([note("F", 4, alter=1, shown="sharp"), note("G", 4)], "useless accidentals"),
        ([note("F", 4), note("G", 4)], "missing accidentals"),
        ([note("C", 4, alter=1, shown="sharp"), note("C", 4, alter=1, shown="sharp")], "useless accidentals"),
        ([note("C", 4, alter=1, shown="sharp"), note("C", 4, alter=1)], None),
        ([note("C", 4, alter=1, shown="sharp"), note("C", 4)], "missing accidentals"),
    ],
)
def test_check_score(tmp_path, notes, problem):
    path = tmp_path / "bar.musicxml"
    path.write_text(BAR.format("".join(notes)))
    result = check_score(path)
    found = {k for k in ("bars too short", "bars too long", "useless accidentals", "missing accidentals") if result[k]}
    assert found == ({problem} if problem else set())


def test_perfect_score_has_no_error(write_score, custom_music21):
    pytest.importorskip("score_transformer")
    muster = pytest.importorskip("muster")
    from scoring import _program, compare_scores

    if not __import__("os").path.exists(_program("Fmt3xToSpr")):
        pytest.skip("MUSTER is not compiled")
    assert muster
    path = str(write_score(make_tokens([(4, [(i, 60 + 2 * i, 1) for i in range(4)] + [(3.5, 45, 0.5)])] * 4)))
    r = compare_scores(path, path)
    assert r["muster.MeanER"] == 0 and r["sim.NoteDeletion"] == r["sim.NoteDuration"] == r["sim.TimeSignature"] == 0
