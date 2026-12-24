"""Helpers shared by the tools: choosing a version of the code, listing pieces, saving predictions."""
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
LOCAL = ROOT / "local"
DATA = LOCAL / "data"
WEIGHTS = LOCAL / "weights" / "MIDI2ScoreTF.ckpt"

# Order in which the model predicts the values of a note
STREAMS = {
    "offset": 145,
    "downbeat": 146,
    "duration": 97,
    "pitch": 128,
    "accidental": 7,
    "keysignature": 16,
    "velocity": 8,
    "grace": 2,
    "trill": 2,
    "staccato": 2,
    "voice": 9,
    "stem": 4,
    "hand": 3,
}


def use_package(folder):
    """Import the project's modules from `folder`, so that two versions can be compared."""
    folder = Path(folder).resolve()
    for path in (folder, folder / "midi2scoretransformer"):
        sys.path.insert(0, str(path))


def list_pieces(split, data=DATA):
    """List the performances of an ASAP split, or the MIDI files of a folder.

    Returns
    -------
    list[dict]
        "name" identifies the performance, "piece" the work it belongs to, "midi" is the
        input and "score" the real sheet music (None if unknown).
    """
    data = Path(data)
    if split in ("test", "validation"):
        from dataset import ASAPDataset

        metadata = ASAPDataset(f"{data.as_posix()}/", split, cache=False).metadata
        names = [p.replace("{ASAP}/", "") for p in metadata["performance_MIDI_external"]]
        root = data / "asap-dataset"
    else:
        root = Path(split)
        names = sorted(p.relative_to(root).as_posix() for p in root.rglob("*.mid*"))
    pieces = []
    for name in names:
        piece = os.path.dirname(name)
        score = root / piece / "xml_score.musicxml"
        pieces.append(
            {
                "name": os.path.splitext(name)[0].replace("/", "__"),
                "piece": piece or os.path.splitext(name)[0],
                "midi": str(root / name),
                "score": str(score) if score.exists() else None,
            }
        )
    return pieces


def tokens_to_indices(tokens, length):
    """Turn the one-hot output of the model into small integer arrays.

    Notes marked as absent have only zeros in every stream, so nothing is lost.
    """
    pad = tokens["pad"].reshape(-1)
    arrays = {k: tokens[k].argmax(-1)[:length].numpy().astype(np.uint8) for k in STREAMS}
    arrays["pad"] = (pad[:length] > 0.5).numpy().astype(np.uint8)
    # How many notes the model wrote after the end of the performance
    arrays["after_end"] = np.array(int((pad[length:] > 0.5).sum()))
    return arrays


def indices_to_tokens(arrays):
    """Inverse of `tokens_to_indices`."""
    import torch
    import torch.nn.functional as F

    pad = torch.from_numpy(arrays["pad"].astype(np.float32))
    tokens = {
        k: F.one_hot(torch.from_numpy(arrays[k].astype(np.int64)), n).float() * pad[:, None]
        for k, n in STREAMS.items()
    }
    tokens["pad"] = pad[:, None]
    return tokens
