"""Turn MIDI files of piano performances into sheet music (MusicXML).

    midi2score song.mid
    midi2score song.mid -o score.musicxml --model weights/MIDI2ScoreTF.ckpt
    midi2score first.mid second.mid -o scores/

MusicXML files can be opened with MuseScore, Finale, Sibelius, Dorico and others.
"""
import argparse
import sys
from pathlib import Path

WEIGHTS = "MIDI2ScoreTF.ckpt"
WEIGHTS_URL = "https://github.com/TimFelixBeyer/MIDI2ScoreTransformer/releases"


def output_paths(inputs: list[Path], output: Path | None) -> list[Path]:
    """Choose where to write the score of each file.

    By default next to the MIDI file. `output` is a file for a single input and a folder for
    several ones, or if it exists as a folder or ends with a slash.
    """
    if output is None:
        return [p.with_suffix(".musicxml") for p in inputs]
    if len(inputs) == 1 and output.suffix:
        return [output]
    paths = [output / f"{p.stem}.musicxml" for p in inputs]
    if len(set(paths)) < len(paths):
        raise ValueError("Several files have the same name, so their scores would replace each other.")
    return paths


def load_model(path=WEIGHTS, device: str | None = None):
    """Load the weights of the model. `device` is cuda if there is one, otherwise cpu."""
    if not Path(path).is_file():
        raise FileNotFoundError(f"The model weights were not found: {path}\nDownload {WEIGHTS} from {WEIGHTS_URL}")
    import torch

    from midi2scoretransformer.models.roformer import Roformer

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    return Roformer.load_from_checkpoint(path, map_location=device).eval()


def convert_file(midi_path, output_path=None, model=None, *, fast=False, note_values=1, tempo_map=False, progress=None):
    """Turn a MIDI file into sheet music.

    Parameters
    ----------
    midi_path : str | Path
        The performance.
    output_path : str | Path, optional
        Where to write the score, as MusicXML. An existing file is replaced.
    model : optional
        A model returned by `load_model`. Give it if there are several files, otherwise the
        weights in the current folder are loaded each time.
    fast : bool
        Read the music once instead of at several speeds: faster, but less accurate.
    note_values : float
        Use 2 to write all notes twice as long, or 0.5 to write them twice as short.
    tempo_map : bool
        Give each bar the tempo of the performance, which can be heard but not seen.
    progress : callable, optional
        A function called with the number of notes that are done, and their total number.

    Returns
    -------
    music21.stream.Score
        The score. To save it, use `score.write("musicxml", path, makeNotation=False)`.
    """
    model = model or load_model()
    from midi2scoretransformer.utils import STRETCHES, quantize_path

    score = quantize_path(
        str(midi_path),
        model,
        stretches=(1.0,) if fast else STRETCHES,
        tempo_map=tempo_map,
        note_values=note_values,
        verbose=False,
        progress=progress,
    )
    if output_path is not None:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        score.write("musicxml", str(output_path), makeNotation=False)
    return score


def show_progress(name: str):
    """A function that shows the percentage of the notes that are done, on a single line."""
    shown = -1

    def show(done, total):
        nonlocal shown
        percent = 100 * done // total
        if percent > shown:
            shown = percent
            print(f"\r{name}: {percent} %", end="", flush=True)

    return show


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="midi2score", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("midi", nargs="+", type=Path, help="one or several MIDI files")
    parser.add_argument("-o", "--output", type=Path, help="file to write, or folder if there are several MIDI files")
    parser.add_argument("-m", "--model", type=Path, default=WEIGHTS, help=f"model weights (default: {WEIGHTS} in the current folder)")
    parser.add_argument("--device", help='"cpu", "cuda" or "mps" (default: cuda if there is one, otherwise cpu)')
    parser.add_argument("--fast", action="store_true", help="read the music once instead of at several speeds: faster, but less accurate")
    parser.add_argument("--note-values", choices=("double", "halve"), help="write all notes twice as long, or twice as short, if the score looks too fast or too slow")
    parser.add_argument("--tempo-map", action="store_true", help="play each bar of the score at the tempo of the performance, instead of a steady tempo")
    parser.add_argument("--overwrite", action="store_true", help="replace scores that already exist")
    parser.add_argument("-q", "--quiet", action="store_true", help="do not show the progress")
    args = parser.parse_args(argv)

    # Check everything that can be checked before the model is loaded
    if not args.model.is_file():
        sys.exit(f"The model weights were not found: {args.model}\nDownload {WEIGHTS} from {WEIGHTS_URL} and give its path with --model.")
    try:
        outputs = output_paths(args.midi, args.output)
    except ValueError as e:
        sys.exit(str(e))
    for path in args.midi:
        if not path.is_file():
            sys.exit(f"The file does not exist: {path}")
    if not args.overwrite:
        for path in outputs:
            if path.exists():
                sys.exit(f"The score already exists: {path}\nUse --overwrite to replace it, or choose another name with -o.")

    try:
        model = load_model(args.model, args.device)
    except (RuntimeError, AssertionError) as e:
        sys.exit(f"The model could not be put on the device {args.device or 'cuda'!r}: {e}")

    note_values = {None: 1, "double": 2, "halve": 0.5}[args.note_values]
    # A percentage that changes on the same line only makes sense in a terminal
    percentage = not args.quiet and sys.stdout.isatty()
    failed = 0
    for midi_path, output_path in zip(args.midi, outputs):
        progress = show_progress(midi_path.name) if percentage else None
        try:
            convert_file(
                midi_path, output_path, model,
                fast=args.fast, note_values=note_values, tempo_map=args.tempo_map, progress=progress,
            )  # fmt: skip
        except Exception as e:  # a damaged file must not stop the other ones
            failed += 1
            if percentage:
                print()
            print(f"{midi_path} could not be converted: {e or type(e).__name__}", file=sys.stderr)
        else:
            if percentage:
                print("\r" + " " * (len(midi_path.name) + 7), end="\r")
            if not args.quiet:
                print(f"{midi_path} -> {output_path}")
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
