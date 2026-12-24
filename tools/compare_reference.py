"""Check that a change keeps the output: the values predicted for each note, then the MusicXML.

    python tools/compare_reference.py local/predictions/reference local/predictions/current
    python tools/compare_reference.py --scores local/original . local/predictions/reference

The first form compares two folders written by `predict.py`. The second one writes the score
of the same predictions with two versions of the code, and compares the files. Identifiers,
dates and software names are ignored. The exit code is 1 if something differs.
"""
import argparse
import os
import re
import subprocess
import sys
import tempfile
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from itertools import zip_longest
from pathlib import Path

import numpy as np
from common import STREAMS, indices_to_tokens, use_package


def compare_predictions(reference, current):
    """Count the notes that differ between two folders of predictions."""
    reference, current = Path(reference), Path(current)
    names = sorted(p.name for p in reference.glob("*.npz") if (current / p.name).exists())
    absent = [p.name for p in reference.glob("*.npz") if not (current / p.name).exists()]
    notes, different, same_files, streams = 0, 0, 0, Counter()
    for name in names:
        a, b = np.load(reference / name), np.load(current / name)
        if len(a["pad"]) != len(b["pad"]):
            print(f"{name}: {len(a['pad'])} notes became {len(b['pad'])}")
            different += len(a["pad"])
            continue
        unequal = np.zeros(len(a["pad"]), bool)
        for k in (*STREAMS, "pad"):
            wrong = a[k] != b[k]
            streams[k] += int(wrong.sum())
            unequal |= wrong
        notes += len(unequal)
        different += int(unequal.sum())
        same_files += not unequal.any()
        if unequal.any():
            print(f"{name}: {int(unequal.sum())} of {len(unequal)} notes differ, first at {int(unequal.argmax())}")
    print(f"{same_files} of {len(names)} performances identical, {different} of {notes} notes differ")
    if absent:
        print(f"{len(absent)} performances of the reference were not run")
    if different:
        print("per value:", {k: v for k, v in streams.items() if v})
    return bool(names) and not different


def normalize(xml):
    """Remove from a MusicXML file what changes at each run."""
    xml = re.sub(r"<(encoding-date|software|movement-title|movement-name)>.*?</\1>", "", xml)
    xml = re.sub(r"<!--.*?-->", "", xml, flags=re.S)
    return re.sub(r'\s(id|number)="[^"]*[0-9a-f]{12,}[^"]*"', "", xml)


def write_scores(package, output, files):
    """Write the scores of saved predictions with a version of the code."""
    use_package(package)
    import warnings

    warnings.simplefilter("ignore")
    from score_utils import postprocess_score
    from tokenizer import MultistreamTokenizer

    for f in map(Path, files):
        score = MultistreamTokenizer.detokenize_mxl(indices_to_tokens(dict(np.load(f))))
        postprocess_score(score, inPlace=True).write("musicxml", str(Path(output) / f"{f.stem}.musicxml"), makeNotation=False)


def compare_written_scores(reference, current, predictions, workers):
    files = sorted(map(str, Path(predictions).glob("*.npz")), key=lambda f: -os.path.getsize(f))
    with tempfile.TemporaryDirectory() as tmp:
        jobs = []
        # One process per version and group, since a process can only load one version
        for side, package in (("a", reference), ("b", current)):
            os.mkdir(f"{tmp}/{side}")
            jobs += [(package, f"{tmp}/{side}", files[i::workers]) for i in range(workers) if files[i::workers]]
        with ProcessPoolExecutor(workers) as pool:
            for job in [pool.submit(_write_in_new_process, *j) for j in jobs]:
                job.result()
        same = 0
        for f in files:
            name = Path(f).stem + ".musicxml"
            a, b = (normalize(Path(tmp, side, name).read_text(encoding="utf8")) for side in "ab")
            same += a == b
            if a != b:
                pairs = enumerate(zip_longest(a.splitlines(), b.splitlines()), 1)
                print(f"{name}: differs from line {next(i for i, (x, y) in pairs if x != y)}")
    print(f"{same} of {len(files)} scores identical")
    return bool(files) and same == len(files)


def _write_in_new_process(package, output, files):
    subprocess.run([sys.executable, "-W", "ignore", __file__, "--write", str(package), output, *files], check=True)


def main():
    if sys.argv[1:2] == ["--write"]:
        return write_scores(sys.argv[2], sys.argv[3], sys.argv[4:])
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folders", nargs="+")
    parser.add_argument("--scores", action="store_true")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if len(args.folders) != (3 if args.scores else 2):
        parser.error("two folders of predictions, or with --scores two versions of the code and one folder")
    if args.scores:
        same = compare_written_scores(*args.folders, args.workers)
    else:
        same = compare_predictions(*args.folders)
    return 0 if same else 1


if __name__ == "__main__":
    sys.exit(main())
