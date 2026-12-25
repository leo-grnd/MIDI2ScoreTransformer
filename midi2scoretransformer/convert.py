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


def convert_file(midi_path, output_path, model, **kwargs) -> None:
    """Write the score of a MIDI file. `kwargs` are given to `utils.quantize_path`."""
    from midi2scoretransformer.utils import quantize_path

    score = quantize_path(str(midi_path), model, **kwargs)
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    score.write("musicxml", str(output_path), makeNotation=False)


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

    import torch

    from midi2scoretransformer.models.roformer import Roformer

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    try:
        model = Roformer.load_from_checkpoint(args.model, map_location=device).eval()
    except (RuntimeError, AssertionError) as e:
        sys.exit(f"The model could not be put on the device {device!r}: {e}")

    options = {"verbose": not args.quiet, "tempo_map": args.tempo_map}
    if args.note_values:
        options["note_values"] = {"double": 2, "halve": 0.5}[args.note_values]
    if args.fast:
        options["stretches"] = (1.0,)
    failed = 0
    for midi_path, output_path in zip(args.midi, outputs):
        try:
            convert_file(midi_path, output_path, model, **options)
        except Exception as e:  # a damaged file must not stop the other ones
            failed += 1
            print(f"{midi_path} could not be converted: {e or type(e).__name__}", file=sys.stderr)
        else:
            if not args.quiet:
                print(f"{midi_path} -> {output_path}")
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
