"""Show which mistakes the model makes, and where, by comparing predictions note by note.

    python tools/analyze_errors.py local/predictions/reference --split validation
    python tools/analyze_errors.py local/predictions/new --split validation --against local/predictions/reference

Much faster than `evaluate.py`, so it suits trying out ideas. The notes of the prediction and
of the real score are aligned by pitch. The note values are first brought to the same scale,
because a piece can be written correctly with all values doubled or halved.
"""
import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from common import DATA, LOCAL, ROOT, list_pieces, use_package
from numba import njit

ALTER = np.array([-2, -1, 0, 1, 2, 0, 9])
SCALES = np.array([0.25, 1 / 3, 0.5, 2 / 3, 0.75, 1, 4 / 3, 1.5, 2, 3, 4])
WINDOW = 33


@njit(cache=True)
def align(a, b):
    """Pairs of positions with the same pitch, in the alignment with the fewest changes."""
    n, m = len(a), len(b)
    cost = np.empty((n + 1, m + 1), np.int32)
    cost[0, :] = np.arange(m + 1)
    cost[:, 0] = np.arange(n + 1)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            best = min(cost[i - 1, j], cost[i, j - 1]) + 1
            if a[i - 1] == b[j - 1] and cost[i - 1, j - 1] < best:
                best = cost[i - 1, j - 1]
            cost[i, j] = best
    pairs, i, j = [], n, m
    while i and j:
        if a[i - 1] == b[j - 1] and cost[i, j] == cost[i - 1, j - 1]:
            i, j = i - 1, j - 1
            pairs.append((i, j))
        elif cost[i, j] == cost[i - 1, j] + 1:
            i -= 1
        else:
            j -= 1
    return np.array(pairs[::-1], np.int64).reshape(-1, 2)


def absolute_times(offset, downbeat):
    """Position of each note from the start of the piece, in quarter notes."""
    start, times = 0.0, np.empty(len(offset))
    for i in range(len(offset)):
        if i > 0 and downbeat[i] >= 0:
            follows = i + 1 < len(offset) and downbeat[i + 1] >= 0 and offset[i - 1] != 0 and offset[i + 1] <= offset[i]
            if not follows:
                start += downbeat[i]
        times[i] = start + offset[i]
    return times


def predicted_notes(path):
    a = np.load(path)
    index = np.flatnonzero(a["pad"])
    s = {k: a[k][index].astype(float) for k in a.files if k not in ("pad", "after_end")}
    s["offset"], s["duration"] = s["offset"] / 24, s["duration"] / 24
    s["downbeat"] = s["downbeat"] / 24 - 1 / 24
    s["index"], s["length"] = index, len(a["pad"])
    s["time"] = absolute_times(s["offset"], s["downbeat"])
    return s


def real_notes(score, cache):
    """Values of the real score, read by the project's own parser and kept for next time."""
    import hashlib

    path = Path(cache) / f"{hashlib.sha256(Path(score).read_bytes()).hexdigest()[:20]}.npz"
    if not path.exists():
        import warnings

        warnings.simplefilter("ignore")
        from tokenizer import MultistreamTokenizer

        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(f".{os.getpid()}.npz")
        np.savez_compressed(temporary, **{k: v.double().numpy() for k, v in MultistreamTokenizer.parse_mxl(score).items()})
        os.replace(temporary, path)
    s = dict(np.load(path))
    s["time"] = np.cumsum(np.maximum(s["downbeat"], 0)) + s["offset"]
    return s


def local_scale(p, r):
    """Ratio between the real note values and the written ones around each note."""
    dp, dr = np.diff(p), np.diff(r)
    half = WINDOW // 2
    scale = np.ones(len(p))
    for i in range(len(p)):
        a, b = max(0, i - half), min(len(dp), i + half)
        x, y = dp[a:b], dr[a:b]
        moving = (x > 0) & (y > 0)
        if moving.sum() >= 4:
            ratio = np.median(np.log(y[moving] / x[moving]))
            scale[i] = SCALES[np.abs(np.log(SCALES) - ratio).argmin()]
        elif i:
            scale[i] = scale[i - 1]
    return scale


def f1(predicted, real):
    hit = (predicted & real).sum()
    return 2 * hit / (predicted.sum() + real.sum()) if real.sum() else np.nan


def analyze(prediction, score, cache=LOCAL / "cache"):
    p, r = predicted_notes(prediction), real_notes(score, cache)
    pairs = align(p["pitch"].astype(np.int64), r["pitch"].astype(np.int64))
    i, j = pairs[:, 0], pairs[:, 1]
    if len(pairs) < 10:
        return {"found": 100 * len(pairs) / max(len(r["pitch"]), 1)}
    scale = local_scale(p["time"][i], r["time"][j])
    step = np.abs(np.diff(p["time"][i], prepend=p["time"][i][0]) * scale - np.diff(r["time"][j], prepend=r["time"][j][0])) < 0.02
    plain = (p["grace"][i] == 0) & (r["grace"][j] == 0) & (p["duration"][i] > 0)
    same_length = np.abs(p["duration"][i] * scale - np.minimum(r["duration"][j], 4 * scale)) < 0.02
    known = r["stem"][j] < 2
    has_hand = r["hand"][j] < 2
    changes = np.flatnonzero(np.diff(scale))
    result = {
        "found": 100 * len(pairs) / len(r["pitch"]),
        "invented": 100 * (1 - len(pairs) / max(len(p["pitch"]), 1)),
        "right scale": 100 * np.mean(np.abs(scale - 1) < 0.01),
        "written twice too long": 100 * np.mean(np.abs(scale - 0.5) < 0.01),
        "written twice too short": 100 * np.mean(np.abs(scale - 2) < 0.01),
        "scale changes per 1000": 1000 * len(changes) / len(pairs),
        "step to next note": 100 * np.mean(step),
        "duration, scaled": 100 * np.mean(same_length[plain]),
        "duration, exact": 100 * np.mean((np.abs(p["duration"][i] - r["duration"][j]) < 0.02)[plain]),
        "bar lines F1": 100 * f1(p["downbeat"][i] >= 0, r["downbeat"][j] >= 0),
        "spelling": 100 * np.mean(ALTER[p["accidental"][i].astype(int)] == ALTER[r["accidental"][j].astype(int)]),
        "key": 100 * np.mean(p["keysignature"][i] == r["keysignature"][j]),
        "hand": 100 * np.mean((p["hand"][i] == r["hand"][j])[has_hand]) if has_hand.any() else np.nan,
        "stem": 100 * np.mean((p["stem"][i] == r["stem"][j])[known]) if known.any() else np.nan,
        "grace F1": 100 * f1(p["grace"][i] > 0, r["grace"][j] > 0),
        "staccato F1": 100 * f1(p["staccato"][i] > 0, r["staccato"][j] > 0),
        "trill F1": 100 * f1(p["trill"][i] > 0, r["trill"][j] > 0),
    }
    # Whether each note was written right, by its place in the performance
    matched = np.zeros(p["length"], bool)
    matched[p["index"][i[step]]] = True
    result["right by position"] = np.where(np.isin(np.arange(p["length"]), p["index"]), matched, np.nan).tolist()
    return result


def _analyze(job):
    package, prediction, score = job
    use_package(package)
    return analyze(prediction, score) if prediction else real_notes(score, LOCAL / "cache")["pitch"].size


def analyze_folder(predictions, pieces, workers=6, package=ROOT):
    pieces = [p for p in pieces if p["score"] and (Path(predictions) / f"{p['name']}.npz").exists()]
    jobs = [(package, str(Path(predictions) / f"{p['name']}.npz"), p["score"]) for p in pieces]
    with ProcessPoolExecutor(workers) as pool:
        # Read each real score once, since several performances share it
        list(pool.map(_analyze, [(package, None, score) for score in sorted({p["score"] for p in pieces})]))
        return {p["name"]: {"piece": p["piece"], **r} for p, r in zip(pieces, pool.map(_analyze, jobs))}


def summarize(results):
    """Average of the performances of a piece, then of the pieces."""
    names = [k for k in max(results.values(), key=len) if k not in ("piece", "right by position")]
    summary = {}
    for k in names:
        groups = {}
        for r in results.values():
            if r.get(k) is not None and not np.isnan(r.get(k, np.nan)):
                groups.setdefault(r["piece"], []).append(r[k])
        summary[k] = float(np.mean([np.mean(v) for v in groups.values()])) if groups else float("nan")
    return summary


def errors_by_position(results, chunk=512, overlap=64, bins=8):
    """Share of notes with a wrong step, by place in the block. Blocks advance by chunk - overlap."""
    hop = chunk - overlap
    places, wrong = [], []
    for r in results.values():
        values = np.array(r.get("right by position", []), float)
        for n in np.flatnonzero(~np.isnan(values)):
            if n >= chunk and len(values) - n > hop:  # neither in the first block nor in the last one
                places.append((n - chunk) % hop)
                wrong.append(1 - values[n])
    places, wrong = np.array(places), np.array(wrong)
    edges = np.linspace(0, hop, bins + 1)
    return [(int(a) + overlap, int(b) + overlap, 100 * wrong[(places >= a) & (places < b)].mean()) for a, b in zip(edges, edges[1:])] if len(places) else []


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("--split", default="validation")
    parser.add_argument("--data", default=DATA)
    parser.add_argument("--package", default=ROOT)
    parser.add_argument("--against", type=Path)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--save", type=Path, help="save the values of each performance as JSON")
    args = parser.parse_args()
    use_package(args.package)
    pieces = list_pieces(args.split, args.data)
    folders = [args.predictions] + ([args.against] if args.against else [])
    results = [analyze_folder(f, pieces, args.workers, args.package) for f in folders]
    if len(results) == 2:  # compare the same performances only
        common = results[0].keys() & results[1].keys()
        results = [{k: v for k, v in r.items() if k in common} for r in results]
    tables = [summarize(r) for r in results]
    print(f"{len(results[0])} performances, {len({r['piece'] for r in results[0].values()})} pieces, % of notes unless stated")
    for k in tables[0]:
        line = f"{k:26s}" + "".join(f"{t[k]:9.2f}" for t in tables)
        print(line + (f"   {tables[0][k] - tables[1][k]:+.2f}" if len(tables) == 2 else ""))
    print("\nwrong steps by place in the block of 512 notes:")
    for rows in zip(*map(errors_by_position, results)):
        print(f"  notes {rows[0][0]:3d} to {rows[0][1]:3d}" + "".join(f"{r[2]:9.2f}" for r in rows))
    if args.save:
        args.save.write_text(json.dumps(results[0], indent=1))


if __name__ == "__main__":
    main()
