"""Conversion between notes and the values used by the model."""
import pretty_midi
import pytest
import torch
from conftest import make_tokens
from tokenizer import PARAMS, MultistreamTokenizer, one_hot_bucketing, one_hot_unbucketing


@pytest.mark.parametrize("name", ["offset", "duration", "downbeat"])
def test_times_survive_the_round_trip(name):
    p = PARAMS[name]
    steps = round((p["max"] - p["min"]) / p["step_size"])
    values = p["min"] + torch.arange(steps + 1) * p["step_size"]
    again = one_hot_unbucketing(one_hot_bucketing(values, **p), **p)
    assert torch.allclose(again, values, atol=1e-5)


@pytest.mark.parametrize("low, high, buckets", [(0, 127, 128), (0, 6, 7), (0, 15, 16), (0, 1, 2), (0, 8, 9), (0, 3, 4), (0, 2, 3)])
def test_classes_survive_the_round_trip(low, high, buckets):
    values = torch.arange(low, high + 1)
    assert torch.equal(one_hot_unbucketing(one_hot_bucketing(values, low, high, buckets), low, high, buckets), values.float())


def test_midi_notes_are_sorted_and_encoded(tmp_path):
    midi = pretty_midi.PrettyMIDI()
    piano = pretty_midi.Instrument(0)
    piano.notes = [pretty_midi.Note(80, 64, 1.0, 1.5), pretty_midi.Note(80, 60, 0.0, 0.5), pretty_midi.Note(80, 55, 1.0, 2.0)]
    midi.instruments.append(piano)
    midi.write(str(tmp_path / "a.mid"))
    x = MultistreamTokenizer.tokenize_midi(str(tmp_path / "a.mid"))
    assert x["pitch"].argmax(-1).tolist() == [60, 55, 64]
    assert x["onset"].argmax(-1).tolist()[::2] == [0, 0]  # same time as the note before
    assert x["pad"].tolist() == [1, 1, 1]
    assert {k: v.shape[1] for k, v in x.items() if k != "pad"} == {"onset": 200, "duration": 200, "pitch": 128, "velocity": 8}


def test_stretched_midi(tmp_path):
    midi = pretty_midi.PrettyMIDI()
    piano = pretty_midi.Instrument(0)
    piano.notes = [pretty_midi.Note(80, 60, 0.0, 0.5), pretty_midi.Note(80, 64, 1.0, 2.0)]
    midi.instruments.append(piano)
    for name, factor in (("normal", 1), ("slow", 1.5)):
        for n in piano.notes:
            n.start, n.end = n.start * factor, n.end * factor
        midi.write(str(tmp_path / f"{name}.mid"))
    x, slow = (MultistreamTokenizer.tokenize_midi(str(tmp_path / f"{name}.mid")) for name in ("normal", "slow"))
    same, stretched = MultistreamTokenizer.tokenize_midi_versions(str(tmp_path / "normal.mid"), (1.0, 1.5))
    for k in x:
        assert torch.equal(stretched[k].argmax(-1), slow[k].argmax(-1)), k
        assert torch.equal(same[k], x[k]), k
    assert not torch.equal(stretched["onset"], x["onset"])


def test_absent_notes_are_not_written():
    tokens = make_tokens([(4, [(0, 60, 1), (1, 62, 1), (2, 64, 1)])])
    tokens["pad"][1] = 0
    score = MultistreamTokenizer.detokenize_mxl(tokens)
    assert sorted(n.pitch.midi for n in score.flatten().notes) == [60, 64]


def test_reading_scores_with_the_official_music21(monkeypatch, tmp_path):
    """The official version can write scores but not read them, and says so."""
    from music21 import stream
    from utils import score_similarity_normalized

    monkeypatch.setattr(stream.Stream, "stripTies", lambda self, inPlace=False: self)
    for read in (MultistreamTokenizer.parse_mxl, lambda path: score_similarity_normalized(path, path)):
        with pytest.raises(ImportError, match="requirements.txt"):
            read(str(tmp_path / "score.musicxml"))
