"""Utilities for inference, including batched and chunked inference and postprocessing.

The packages `muster` and `score_transformer` are only needed to evaluate a score.
"""
import contextlib
import warnings
from pathlib import Path

import torch

from midi2scoretransformer.score_utils import check_music21_can_read, postprocess_score
from midi2scoretransformer.tokenizer import MultistreamTokenizer

device = "cuda" if torch.cuda.is_available() else "cpu"


def eval(y_hat, gt_mxl_path: str) -> dict[str, dict[str, float]|None]:
    from muster import muster

    mxl = MultistreamTokenizer.detokenize_mxl(y_hat)
    mxl = postprocess_score(mxl, inPlace=True)

    # fmt: off
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sim = {
            "mxl <-> gt_mxl": score_similarity_normalized(mxl, gt_mxl_path, full=False),
            "muster": muster(mxl, gt_mxl_path, clean_scores=False),  # already done
        }
    return sim
    # fmt: on


def score_similarity_normalized(est, gt, full=False):
    if est is None or gt is None:
        return {
            "Clef": None,
            "KeySignature": None,
            "TimeSignature": None,
            "NoteDeletion": None,
            "NoteInsertion": None,
            "NoteSpelling": None,
            "NoteDuration": None,
            "StemDirection": None,
            "Beams": None,
            "Tie": None,
            "StaffAssignment": None,
            "Voice": None,
        }
    check_music21_can_read()
    from score_transformer import score_similarity

    sim = score_similarity(est, gt, full=full)
    new_sim = {}
    for k, v in sim.items():
        if v is None:
            new_sim[k] = None
        elif k == "n_Note" or any(key in k for key in ["F1", "Rec", "Prec", "TP", "FP", "FN", "TN"]):
            new_sim[k] = v
        else:
            new_sim[k] = v / sim["n_Note"]
    return new_sim



# A song is read at several speeds, and the best reading is kept for each chunk. These factors
# are applied to all times. The model was trained on songs stretched by 0.8 to 1.2.
STRETCHES = (1.0, 0.8, 0.85, 0.9, 0.95, 1.05, 1.11, 1.18, 1.25)


def quantize_path(path, model, stretches=STRETCHES, tempo_map=False, note_values=1, **kwargs):
    """Quantize a midi file at `path` using the model `model`.
    The resulting score should be saved with makeNotation=False.

    With `stretches=(1.0,)`, the song is read only once, which is faster but less accurate.
    With `tempo_map`, each bar gets the tempo of the performance, which can be heard but not seen.
    With `note_values=2`, all notes are written twice as long, and with 0.5 twice as short.
    """
    x = MultistreamTokenizer.tokenize_midi_versions(path, stretches)
    y_hat = infer(x, model, **kwargs)
    played = MultistreamTokenizer.midi_to_list(path)
    mxl = MultistreamTokenizer.detokenize_mxl(y_hat, played, tempo_map=tempo_map, note_values=note_values)
    mxl.metadata.title = Path(path).stem
    return postprocess_score(mxl, inPlace=True)


# After the last note of the performance, the generation goes on until the model has written this
# many absent notes in a row. It sometimes writes a few last notes there, if it is late.
ABSENT_NOTES_AT_END = 16


def infer(x, model, overlap=64, chunk=512, verbose=True, kv_cache=True, progress=None) -> dict[str, torch.Tensor]:
    """Predict the notes of a tokenized song, or of a batch of songs made with `pad_batch`.

    The song is cut into chunks of `chunk` notes. Each one sees the last `overlap` notes of the
    previous one. The result can be a few notes longer than the song.

    `x` can also be a list of versions of the same songs, for example at different speeds. All
    versions of a chunk are read after the same previous notes, and the reading of which the
    model is most sure is kept. The model is almost certain of what follows its own choices,
    so a wrong choice at the start of a chunk only shows by comparison with another reading.

    `progress` is a function called with the number of notes that are done, and their total number.
    """
    versions = x if isinstance(x, (list, tuple)) else [x]
    single_example = versions[0]['pitch'].ndim == 2
    if single_example:
        versions = [{k: v.unsqueeze(0) for k, v in x.items()} for x in versions]
    versions = [{k: v.to(model.device) for k, v in x.items()} for x in versions]
    if chunk <= overlap:
        raise ValueError("`chunk` must be greater than `overlap`.")
    y_full = None
    lengths = versions[0]['pad'].sum(1)
    total = versions[0]['pitch'].shape[1]
    done = 0

    def on_note(i, n):
        nonlocal done
        if min(i + n, total) > done:
            done = min(i + n, total)
            progress(done, total)

    for i in range(0, max(total - overlap, 1), chunk - overlap):
        if verbose and progress is None:
            print("Infer", i, "/", total, end='\r')
        # The shorter songs of a batch may be over
        rows = torch.nonzero(lengths > (i + overlap if i > 0 else -1))[:, 0]
        end = i + min(chunk, int(lengths[rows].max()) - i)
        # All songs in the first version, then all songs in the second one, and so on
        x_chunk = {k: torch.cat([x[k][rows, i:end] for x in versions]) for k in versions[0]}
        options = dict(top_k=1, max_length=chunk, kv_cache=kv_cache, stop=ABSENT_NOTES_AT_END, return_confidence=True)
        if progress is not None:
            options["on_note"] = lambda n, i=i: on_note(i, n)
        if i == 0 or overlap == 0:  # No context required
            y_hat, confidence = model.generate(x=x_chunk, **options)
        else:
            # Keep the last 'overlap' notes of the previous chunk as context
            y_hat_prev = {k: v[rows, -overlap:] if k != 'pad' else v[rows, -overlap:, 0] for k, v in y_full.items()}
            y_hat_prev = {k: torch.cat([v] * len(versions)) for k, v in y_hat_prev.items()}
            # 16-bit numbers only pay off on a GPU. On a CPU they are slower and less accurate.
            with torch.autocast("cuda") if model.device.type == "cuda" else contextlib.nullcontext():
                y_hat, confidence = model.generate(x=x_chunk, y=y_hat_prev, **options)
            y_hat = {k: v[:, overlap:] for k, v in y_hat.items()}
        best = confidence.view(len(versions), len(rows)).argmax(0)
        chosen = best * len(rows) + torch.arange(len(rows), device=best.device)

        # The songs that are over get absent notes
        y_best = {k: v.new_zeros((len(lengths), *v.shape[1:])) for k, v in y_hat.items()}
        for k, v in y_hat.items():
            y_best[k][rows] = v[chosen]
        if y_full is None:
            y_full = y_best
        else:
            for k in y_full:
                y_full[k] = torch.cat((y_full[k], y_best[k]), dim=1)
    if single_example:
        y_full = {k: v[0].cpu() for k, v in y_full.items()}
    else:
        y_full = {k: v.cpu() for k, v in y_full.items()}
    return y_full


def pad_batch(batch: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    """Pad a batch of irregular tensors to the same length, then concat."""
    max_len = max([x["pitch"].shape[1] for x in batch])
    for x in batch:
        for k, v in x.items():
            pad_length = max_len - v.shape[1]
            shape = list(v.shape)
            shape[1] = pad_length
            x[k] = torch.cat(
                (v, torch.zeros(shape, dtype=v.dtype, device=v.device)), dim=1
            )
    # Concat along first dim:
    out = {}
    for k in batch[0].keys():
        out[k] = torch.cat([x[k] for x in batch], dim=0)
    return out


def cat_dict(
    a: dict[str, torch.Tensor], b: dict[str, torch.Tensor], dim=0
) -> dict[str, torch.Tensor]:
    assert set(a.keys()) == set(b.keys())
    return {k: torch.cat([a[k], b[k]], dim=dim) for k in a.keys()}


def cut_pad(
    tensor: torch.Tensor, max_len: int, offset: int, pad_value: int = 0
) -> torch.Tensor:
    """
    Cut a tensor's first dimension to a maximum length and pad the tensor's first
    dimension to a minimum length.

    Args:
        tensor (Tensor): tensor to be cut or padded
        max_len (int): maximum length of the tensor's first dimension
        offset (int): offset to cut the tensor if too long
        pad_value (int): value used for padding, default is 0

    Returns:
        Tensor: tensor cut or padded along its first dimension to shape (max_len,)
        or (max_len, n_cols) if input is 2D
    """
    if tensor.dim() == 1:
        n = tensor.size(0)
        if n > max_len:
            tensor = tensor[offset : offset + max_len]
        elif n < max_len:
            pad_size = max_len - n
            pad = torch.full((pad_size,), pad_value, dtype=tensor.dtype)
            tensor = torch.cat((tensor, pad), dim=0)
    elif tensor.dim() == 2:
        n, n_cols = tensor.size()
        if n > max_len:
            tensor = tensor[offset : offset + max_len]
        elif n < max_len:
            pad_size = max_len - n
            pad = torch.full((pad_size, n_cols), pad_value, dtype=tensor.dtype)
            tensor = torch.cat((tensor, pad), dim=0)
    else:
        raise ValueError("Input tensor must be 1D or 2D.")

    return tensor