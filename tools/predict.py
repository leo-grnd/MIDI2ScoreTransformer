"""Run the model on a set of performances and save what it predicts for each note.

    python tools/predict.py --split validation --output local/predictions/current
    python tools/predict.py --split test --package local/original --output local/predictions/original

`--split` is "validation", "test" or a folder of MIDI files. Batches follow `run_eval.py`.
"""
import argparse
import contextlib
import json
import time
from pathlib import Path

import numpy as np
from common import DATA, ROOT, WEIGHTS, list_pieces, tokens_to_indices, use_package


def load_model(path):
    import inspect

    import torch
    from models.roformer import Roformer

    options = {"map_location": "cpu"}
    # Old versions of the code store their settings as a Python object, which recent
    # versions of Lightning refuse to open unless told that the file is trusted.
    if "weights_only" in inspect.signature(Roformer.load_from_checkpoint).parameters:
        options["weights_only"] = False
    device = "cuda" if torch.cuda.is_available() else "cpu"
    return Roformer.load_from_checkpoint(path, **options).to(device).eval()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", default="validation")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--package", default=ROOT, help="folder that holds the version of the code to run")
    parser.add_argument("--model", default=WEIGHTS)
    parser.add_argument("--data", default=DATA)
    parser.add_argument("--batch", type=int, help="songs read together (default: 16, or 4 if each one is read several times)")
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42, help="only matters for old versions, which choose at random")
    parser.add_argument("--part", default="1/1", help="run only a part of the batches, for example 2/3")
    parser.add_argument("--full-precision", action="store_true", help="switch off the 16-bit mode of old versions")
    parser.add_argument("--stretches", help="1 to read each song once, or for example 1,0.9,1.1 (default: as the package does)")
    parser.add_argument("--options", default="{}", help="other options of `infer`, as JSON")
    args = parser.parse_args()

    use_package(args.package)
    import torch
    from tokenizer import MultistreamTokenizer
    import utils
    from utils import infer, pad_batch

    if args.threads:
        torch.set_num_threads(args.threads)
    if args.full_precision:
        torch.autocast = lambda *a, **k: contextlib.nullcontext()
    torch.manual_seed(args.seed)

    # Old versions of the code read each song once
    stretches = getattr(utils, "STRETCHES", (1.0,))
    if args.stretches:
        stretches = tuple(map(float, args.stretches.split(",")))
    several = len(stretches) > 1

    pieces = list_pieces(args.split, args.data)
    for p in pieces:
        if several:
            versions = MultistreamTokenizer.tokenize_midi_versions(p["midi"], stretches)
        else:
            versions = [MultistreamTokenizer.tokenize_midi(p["midi"])]
        p["tokens"] = [{k: v.unsqueeze(0) for k, v in x.items()} for x in versions]
        p["length"] = versions[0]["pitch"].shape[0]
    pieces.sort(key=lambda p: p["length"])
    size = args.batch or (4 if several else 16)
    batches = [pieces[i : i + size] for i in range(0, len(pieces), size)]
    part, parts = map(int, args.part.split("/"))
    batches = batches[part - 1 :: parts]

    model = load_model(args.model)
    args.output.mkdir(parents=True, exist_ok=True)
    notes, start = 0, time.perf_counter()
    for i, batch in enumerate(batches):
        x = [pad_batch([p["tokens"][k] for p in batch]) for k in range(len(stretches))]
        out = infer(x if several else x[0], model, verbose=False, **json.loads(args.options))
        for j, p in enumerate(batch):
            arrays = tokens_to_indices({k: v[j] for k, v in out.items()}, p["length"])
            np.savez_compressed(args.output / f"{p['name']}.npz", **arrays)
            notes += p["length"]
        print(f"part {args.part}: batch {i + 1}/{len(batches)}, {time.perf_counter() - start:.0f} s", flush=True)
    seconds = time.perf_counter() - start
    print(f"{notes} notes in {seconds:.1f} s ({1000 * seconds / max(notes, 1):.2f} ms per note)")


if __name__ == "__main__":
    main()
