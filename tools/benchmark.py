"""Measure the time and the memory needed to turn a MIDI file into a score.

    python tools/benchmark.py song.mid
    python tools/benchmark.py song.mid --package local/original . --repeat 3

Each run has its own process, and the versions take turns so that heat and other programs
affect them equally. The fastest run counts. Refuses to run on battery (`pip install psutil`).
With `--fast`, the music is read once, like with the option of the same name of `midi2score`.
"""
import argparse
import json
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path

from common import ROOT, WEIGHTS, use_package

STEPS = ("load the model", "read the MIDI", "predict the notes", "build the score", "write the file")


def peak_memory():
    """Peak memory of this process, in GB."""
    try:
        import resource

        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return peak / (2**30 if sys.platform == "darwin" else 2**20)
    except ImportError:
        import psutil

        return psutil.Process().memory_info().peak_wset / 2**30


def on_battery():
    try:
        import psutil

        battery = psutil.sensors_battery()
        return battery is not None and not battery.power_plugged
    except (ImportError, AttributeError):
        print("The power source is unknown: run this on mains power.")
        return False


def measure(midi, package, model_path, threads, fast):
    """Runs in its own process and prints one line of JSON."""
    use_package(package)
    import warnings

    warnings.simplefilter("ignore")
    import torch
    from predict import load_model
    from score_utils import postprocess_score
    import utils
    from tokenizer import MultistreamTokenizer

    if threads:
        torch.set_num_threads(threads)
    torch.manual_seed(42)
    times, clock = {}, [time.perf_counter()]

    def lap(step):
        now = time.perf_counter()
        times[step] = now - clock[0]
        clock[0] = now

    model = load_model(model_path)
    lap(STEPS[0])
    # Old versions of the code read the music once
    stretches = (1.0,) if fast else getattr(utils, "STRETCHES", (1.0,))
    if len(stretches) > 1:
        x = MultistreamTokenizer.tokenize_midi_versions(midi, stretches)
    else:
        x = [MultistreamTokenizer.tokenize_midi(midi)]
    lap(STEPS[1])
    y = utils.infer(x if len(x) > 1 else x[0], model, verbose=False)
    lap(STEPS[2])
    score = postprocess_score(MultistreamTokenizer.detokenize_mxl(y))
    lap(STEPS[3])
    with tempfile.TemporaryDirectory() as tmp:
        score.write("musicxml", f"{tmp}/score.musicxml", makeNotation=False)
    lap(STEPS[4])
    print(json.dumps({"times": times, "memory": peak_memory(), "notes": len(x[0]["pitch"]), "threads": torch.get_num_threads()}))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("midi")
    parser.add_argument("--package", nargs="+", default=[str(ROOT)], help="versions of the code, the first one is the baseline")
    parser.add_argument("--model", default=str(WEIGHTS))
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--fast", action="store_true")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        return measure(args.midi, args.package[0], args.model, args.threads, args.fast)
    if on_battery():
        sys.exit("The computer runs on battery, so the times would not be comparable. Plug it in first.")

    runs = defaultdict(list)
    for _ in range(args.repeat):
        for package in args.package:
            command = [sys.executable, "-W", "ignore", __file__, args.midi, "--worker", "--package", package]
            command += ["--model", args.model, "--threads", str(args.threads)] + ["--fast"] * args.fast
            out = subprocess.run(command, capture_output=True, text=True)
            if out.returncode:
                sys.exit(out.stderr)
            runs[package].append(json.loads(out.stdout.splitlines()[-1]))
    if on_battery():
        sys.exit("The computer switched to battery during the measurement. Plug it in and start again.")

    def total(run):
        return sum(run["times"].values())

    baseline = min(map(total, runs[args.package[0]]))
    for package, results in runs.items():
        best = min(results, key=total)
        print(f"\n{Path(package).resolve()}")
        print(f"  {total(best):.1f} s for {best['notes']} notes, {baseline / total(best):.2f}x the speed of the baseline")
        print(f"  all runs: {', '.join(f'{total(r):.1f} s' for r in results)}, peak memory {best['memory']:.2f} GB, {best['threads']} threads")
        for step in STEPS:
            print(f"    {step:20s}{best['times'][step]:7.2f} s")


if __name__ == "__main__":
    main()
