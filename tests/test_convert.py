"""The midi2score command."""
from pathlib import Path

import pretty_midi
import pytest
from check_score import read_measures
from midi2scoretransformer import convert
from test_model import checkpoint  # noqa: F401


def write_midi(path, notes=20, drums=False):
    midi = pretty_midi.PrettyMIDI()
    piano = pretty_midi.Instrument(0, is_drum=drums)
    piano.notes = [pretty_midi.Note(80, 50 + i, i / 4, i / 4 + 0.2) for i in range(notes)]
    midi.instruments.append(piano)
    midi.write(str(path))
    return str(path)


@pytest.fixture
def run(checkpoint, monkeypatch):  # noqa: F811
    return lambda *args: convert.main([*map(str, args), "-m", str(checkpoint)])


def notes_in(path):
    return sum(n["step"] is not None for m in read_measures(path) for n in m["notes"])


def test_one_file(run, tmp_path, capsys):
    song = write_midi(tmp_path / "song.mid")
    run(song)
    assert notes_in(tmp_path / "song.musicxml") > 0
    assert "song.musicxml" in capsys.readouterr().out
    run(song, "-o", tmp_path / "new" / "other.xml", "-q")
    assert notes_in(tmp_path / "new" / "other.xml") == notes_in(tmp_path / "song.musicxml")
    assert capsys.readouterr().out == ""


def test_fast_option_reads_once(run, tmp_path, monkeypatch):
    from midi2scoretransformer import utils

    versions, infer = [], utils.infer
    monkeypatch.setattr(utils, "infer", lambda x, *a, **k: versions.append(len(x)) or infer(x, *a, **k))
    song = write_midi(tmp_path / "song.mid")
    run(song, "-q")
    run(song, "-q", "--fast", "--overwrite")
    assert versions == [len(utils.STRETCHES), 1] and utils.STRETCHES[0] == 1


def test_title_and_tempo(run, tmp_path):
    song = write_midi(tmp_path / "My song.mid")
    marks = {}
    for option in ((), ("--tempo-map",)):
        run(song, "-q", "--fast", "--overwrite", *option)
        text = (tmp_path / "My song.musicxml").read_text(encoding="utf8")
        assert "<work-title>My song</work-title>" in text and text.count("<metronome") == 1
        marks[option] = text.count("<sound tempo")
    assert marks[()] == 1 <= marks[("--tempo-map",)]


def test_note_values_option(run, tmp_path):
    song = write_midi(tmp_path / "song.mid")
    total = {}
    for option in ((), ("--note-values", "double"), ("--note-values", "halve")):
        run(song, "-q", "--fast", "--overwrite", *option)
        lengths = [n["length"] for m in read_measures(tmp_path / "song.musicxml") for n in m["notes"] if n["step"]]
        total[option[1:]] = sum(lengths)
    assert total[("double",)] == pytest.approx(2 * total[()], rel=1e-3)
    assert total[("halve",)] == pytest.approx(total[()] / 2, rel=1e-3)


def test_a_damaged_file_does_not_stop_the_others(run, tmp_path, capsys):
    (tmp_path / "broken.mid").write_bytes(b"this is not a MIDI file")
    files = [tmp_path / "broken.mid", write_midi(tmp_path / "empty.mid", 0), write_midi(tmp_path / "drums.mid", 5, True)]
    good = write_midi(tmp_path / "good.mid")
    with pytest.raises(SystemExit) as stop:
        run(*files, good, "-o", tmp_path / "scores")
    assert stop.value.code == 1
    assert [p.name for p in (tmp_path / "scores").iterdir()] == ["good.musicxml"]
    errors = capsys.readouterr().err
    assert "broken.mid could not be converted" in errors and errors.count("contains no notes") == 2


def test_python_function(checkpoint, tmp_path):  # noqa: F811
    from midi2scoretransformer import convert_file, load_model

    model = load_model(checkpoint, "cpu")
    song = write_midi(tmp_path / "song.mid", 40)
    calls = []
    score = convert_file(song, tmp_path / "scores" / "song.musicxml", model, fast=True, progress=lambda *x: calls.append(x))
    assert calls == [(i, 40) for i in range(1, 41)]
    assert notes_in(tmp_path / "scores" / "song.musicxml") > 0
    assert score.metadata.title == "song"
    # Without a path, nothing is written
    before = set(tmp_path.rglob("*"))
    convert_file(song, model=model, fast=True)
    assert set(tmp_path.rglob("*")) == before


def test_weights_of_the_current_folder(checkpoint, tmp_path, monkeypatch):  # noqa: F811
    from midi2scoretransformer import convert_file

    song = write_midi(tmp_path / "song.mid", 5)
    monkeypatch.chdir(tmp_path)
    with pytest.raises(FileNotFoundError, match="releases"):
        convert_file(song)
    (tmp_path / convert.WEIGHTS).write_bytes(Path(checkpoint).read_bytes())
    assert convert_file(song, fast=True).parts


@pytest.mark.parametrize("chunk", [512, 20])
def test_progress_counts_every_note_once(tiny_model, performance, chunk):
    from utils import infer

    versions, calls = [performance(50), performance(50, seed=1)], []
    y = infer(versions, tiny_model, overlap=8, chunk=chunk, progress=lambda *x: calls.append(x))
    assert calls == [(i, 50) for i in range(1, 51)]
    same = infer(versions, tiny_model, overlap=8, chunk=chunk, verbose=False)
    assert all((y[k] == same[k]).all() for k in y)


def test_percentage_only_in_a_terminal(run, tmp_path, capsys, monkeypatch):
    song = write_midi(tmp_path / "song.mid", 30)
    run(song, "--fast")
    assert "%" not in capsys.readouterr().out
    monkeypatch.setattr("sys.stdout.isatty", lambda: True, raising=False)
    run(song, "--fast", "--overwrite")
    out = capsys.readouterr().out
    assert "song.mid: 50 %" in out and "song.mid: 100 %" in out
    assert out.splitlines()[-1].endswith("song.musicxml")


def test_existing_scores_are_kept(run, tmp_path):
    song = write_midi(tmp_path / "song.mid")
    (tmp_path / "song.musicxml").write_text("corrected by hand")
    with pytest.raises(SystemExit, match="already exists"):
        run(song)
    assert (tmp_path / "song.musicxml").read_text() == "corrected by hand"
    run(song, "--overwrite")
    assert notes_in(tmp_path / "song.musicxml") > 0


def test_clear_messages(tmp_path):
    song = write_midi(tmp_path / "song.mid")
    with pytest.raises(SystemExit, match="weights were not found"):
        convert.main([song, "-m", str(tmp_path / "none.ckpt")])


def test_missing_midi_file(run, tmp_path):
    with pytest.raises(SystemExit, match="does not exist"):
        run(tmp_path / "none.mid")


def test_output_paths():
    a, b = Path("x/a.mid"), Path("y/b.mid")
    assert convert.output_paths([a, b], None) == [Path("x/a.musicxml"), Path("y/b.musicxml")]
    assert convert.output_paths([a], Path("out.xml")) == [Path("out.xml")]
    assert convert.output_paths([a], Path("folder")) == [Path("folder/a.musicxml")]
    with pytest.raises(ValueError, match="same name"):
        convert.output_paths([a, Path("y/a.mid")], Path("folder"))
