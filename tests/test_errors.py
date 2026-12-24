"""The breakdown of the errors, on predictions whose mistakes are known."""
import numpy as np
import pytest

pytest.importorskip("numba")
import analyze_errors  # noqa: E402
from common import tokens_to_indices  # noqa: E402
from conftest import make_tokens  # noqa: E402

RIGHT = [(4, [(i / 2, 60 + (5 * i + b) % 13, 0.5) for i in range(8)]) for b in range(12)]


@pytest.fixture
def analyze(tmp_path, monkeypatch):
    def save(name, bars):
        tokens = make_tokens(bars)
        np.savez(tmp_path / name, **tokens_to_indices(tokens, len(tokens["pad"])))
        return tmp_path / name

    def run(bars, real=RIGHT):
        # The real notes are given directly, instead of being read from a MusicXML file
        real = analyze_errors.predicted_notes(save("real.npz", real))
        monkeypatch.setattr(analyze_errors, "real_notes", lambda score, cache: real)
        return analyze_errors.analyze(save("song.npz", bars), None)

    return run


def test_perfect_prediction(analyze):
    r = analyze(RIGHT)
    for k in ("found", "right scale", "step to next note", "duration, scaled", "duration, exact", "bar lines F1", "spelling", "key", "hand"):
        assert r[k] == pytest.approx(100), k
    assert r["invented"] == r["scale changes per 1000"] == 0


def test_values_written_twice_too_long(analyze):
    # Each bar of the real score becomes two bars
    double = [(4, [(2 * o % 4, p, 2 * d) for o, p, d in notes[k : k + 4]]) for _, notes in RIGHT for k in (0, 4)]
    r = analyze(double)
    assert r["written twice too long"] == 100 and r["right scale"] == 0
    assert r["step to next note"] == r["duration, scaled"] == pytest.approx(100)
    assert r["duration, exact"] == 0


def test_missing_and_invented_notes(analyze):
    r = analyze([RIGHT[0], *RIGHT[2:]])
    assert r["found"] == pytest.approx(100 * 11 / 12) and r["invented"] == 0
    r = analyze([(4, sorted(RIGHT[0][1] + [(1.25, 90, 0.25)])), *RIGHT[1:]])
    assert r["found"] == 100 and r["invented"] == pytest.approx(100 / 97)
