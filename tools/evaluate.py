"""Write the scores of saved predictions and compare them with the real sheet music.

    python tools/evaluate.py local/predictions/current --split validation
    python tools/evaluate.py local/predictions/current --split validation --against local/predictions/reference

Results and MusicXML files are saved next to the predictions. Averages are per piece, then over pieces, so that
a piece with many performances does not weigh more. `--per-performance` averages like the
paper, which leaves out the performances where no grace note, staccato or trill was found.
"""
import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from common import DATA, ROOT, indices_to_tokens, list_pieces, use_package

# name in the results: (title, multiply by, lower is better)
MEASURES = {
    "muster.PitchER": ("wrong pitch", 1, True),
    "muster.MissRate": ("missing notes", 1, True),
    "muster.ExtraRate": ("extra notes", 1, True),
    "muster.OnsetER": ("onset", 1, True),
    "muster.OffsetER": ("note end", 1, True),
    "muster.MeanER": ("MUSTER average", 1, True),
    "muster.VoiceER": ("voice (MUSTER)", 1, True),
    "muster.HandER": ("hand (MUSTER)", 1, True),
    "sim.NoteDeletion": ("missing notes (sim.)", 100, True),
    "sim.NoteInsertion": ("extra notes (sim.)", 100, True),
    "sim.NoteDuration": ("duration", 100, True),
    "sim.StaffAssignment": ("staff", 100, True),
    "sim.StemDirection": ("stem", 100, True),
    "sim.NoteSpelling": ("spelling", 100, True),
    "sim.KeySignature": ("key signature", 100, True),
    "sim.TimeSignature": ("time signature", 100, True),
    "sim.GraceF1": ("grace notes F1", 100, False),
    "sim.StaccatoF1": ("staccato F1", 100, False),
    "sim.TrillF1": ("trills F1", 100, False),
}

# problems counted by check_score.py, shown for 100 bars
CHECKS = (
    "bars too long", "bars too short", "signature changes", "voices with missing rests", "voices with overlaps",
    "useless accidentals", "missing accidentals", "notes without a beam",
)  # fmt: skip


def evaluate_one(package, predictions, piece, full):
    use_package(package)
    import warnings

    warnings.simplefilter("ignore")
    from check_score import check_score
    from score_utils import postprocess_score
    from scoring import compare_scores
    from tokenizer import MultistreamTokenizer

    arrays = dict(np.load(Path(predictions) / f"{piece['name']}.npz"))
    start = time.perf_counter()
    score = MultistreamTokenizer.detokenize_mxl(indices_to_tokens(arrays))
    score = postprocess_score(score, inPlace=True)
    written = time.perf_counter()
    result = compare_scores(score, piece["score"], full)
    result.update(piece=piece["piece"], seconds_writing=written - start, seconds_comparing=time.perf_counter() - written)
    folder = Path(predictions) / "musicxml"
    folder.mkdir(exist_ok=True)
    score.write("musicxml", str(folder / f"{piece['name']}.musicxml"), makeNotation=False)
    checks = check_score(folder / f"{piece['name']}.musicxml")
    result.update({f"check.{k}": 100 * checks[k] / max(checks["bars"], 1) for k in CHECKS})
    return piece["name"], result


def _total(results, measure):
    groups = {}
    for r in results.values():
        groups.setdefault(r["piece"], []).append(r[measure])
    return sum(float(np.mean(v)) for v in groups.values())


def average(results, measure, per_performance=False):
    if measure.endswith("F1") and not per_performance:
        # The F1 of a performance is undefined as long as nothing is found, so that finding a
        # first trill can lower the average. The counts of the pieces are added up instead.
        right, invented, missed = (_total(results, measure[:-2] + k) for k in ("TP", "FP", "FN"))
        return 2 * right / (2 * right + invented + missed) if right + missed else float("nan")
    groups = {}
    for name, r in results.items():
        if r.get(measure) is not None:
            groups.setdefault(name if per_performance else r["piece"], []).append(r[measure])
    return float(np.mean([np.mean(v) for v in groups.values()])) if groups else float("nan")


def show(columns, per_performance):
    print(f"{'':28s}" + "".join(f"{name[-22:]:>24s}" for name in columns))
    rows = {**MEASURES, **{f"check.{k}": (f"{k}*", 1, True) for k in CHECKS}}
    for measure, (title, factor, lower) in rows.items():
        values = [factor * average(r, measure, per_performance) for r in columns.values()]
        line = f"{title:28s}" + "".join(f"{v:24.2f}" for v in values)
        if len(values) == 2 and abs(values[0] - values[1]) >= 0.005:
            better = (values[0] < values[1]) == lower
            line += f"   {values[0] - values[1]:+.2f} {'better' if better else 'worse'}"
        print(line)
    print("* for 100 bars")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("--split", default="validation")
    parser.add_argument("--package", default=ROOT, help="version of the code that writes the scores")
    parser.add_argument("--data", default=DATA)
    parser.add_argument("--name", default="scores", help="name of the result file")
    parser.add_argument("--against", type=Path, nargs="?", help="other predictions, already evaluated")
    parser.add_argument("--workers", type=int, default=max(1, min(6, (os.cpu_count() or 2) // 2)))
    parser.add_argument("--fast", action="store_true", help="skip key and time signatures")
    parser.add_argument("--per-performance", action="store_true")
    args = parser.parse_args()

    use_package(args.package)
    target = args.predictions / f"{args.name}.json"
    results = json.loads(target.read_text()) if target.exists() else {}
    pieces = [p for p in list_pieces(args.split, args.data) if p["score"] and p["name"] not in results]
    pieces = [p for p in pieces if (args.predictions / f"{p['name']}.npz").exists()]
    # Long pieces first, so that no process is left alone with one at the end
    pieces.sort(key=lambda p: -os.path.getsize(args.predictions / f"{p['name']}.npz"))
    start = time.perf_counter()
    if pieces:
        with ProcessPoolExecutor(args.workers) as pool:
            jobs = [pool.submit(evaluate_one, args.package, args.predictions, p, not args.fast) for p in pieces]
            for i, job in enumerate(as_completed(jobs)):
                name, result = job.result()
                results[name] = result
                target.write_text(json.dumps(results, indent=1))
                print(f"\r{i + 1}/{len(jobs)} scores, {time.perf_counter() - start:.0f} s", end="", flush=True)
        print()
    columns = {str(args.predictions): results}
    if args.against:
        columns[str(args.against)] = json.loads((args.against / f"{args.name}.json").read_text())
    print(f"{len(results)} performances, {len({r['piece'] for r in results.values()})} pieces")
    show(columns, args.per_performance)


if __name__ == "__main__":
    main()
