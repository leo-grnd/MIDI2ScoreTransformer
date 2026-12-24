"""Generation of the notes, with a tiny random model."""
import pytest
import torch
from utils import infer, pad_batch


def same(a, b):
    return all(torch.equal(a[k].argmax(-1) if k != "pad" else a[k], b[k].argmax(-1) if k != "pad" else b[k]) for k in a)


@pytest.fixture(autouse=True)
def full_precision(monkeypatch):
    """Rounding to 16 bits creates ties, and the choice between them is random."""
    import contextlib

    monkeypatch.setattr(torch, "autocast", lambda *a, **k: contextlib.nullcontext())


def test_cache_does_not_change_the_result(tiny_model, performance):
    x = {k: v[None] for k, v in performance(40).items()}
    a = tiny_model.generate(x, max_length=40, top_k=1, kv_cache=True)
    b = tiny_model.generate(x, max_length=40, top_k=1, kv_cache=False)
    assert a["pitch"].shape == (1, 40, 128) and same(a, b)


def test_result_is_repeatable(tiny_model, performance):
    x = performance(70)
    a = infer(x, tiny_model, overlap=8, chunk=32, verbose=False)
    b = infer(x, tiny_model, overlap=8, chunk=32, verbose=False)
    assert a["pitch"].shape[0] >= 70 and same(a, b)


def test_context_is_kept(tiny_model, performance):
    x = {k: v[None] for k, v in performance(40).items()}
    a = tiny_model.generate(x, max_length=40, top_k=1, kv_cache=True)
    start = {k: v[:, :12] if k != "pad" else v[:, :12, 0].long() for k, v in a.items()}
    b = tiny_model.generate(x, y=start, max_length=40, top_k=1, kv_cache=True)
    assert same(a, b)


def test_batch_gives_the_same_notes(tiny_model, performance):
    songs = [performance(30, 1), performance(22, 2)]
    batch = infer(pad_batch([{k: v[None] for k, v in s.items()} for s in songs]), tiny_model, chunk=32, overlap=8, verbose=False)
    for i, s in enumerate(songs):
        n = len(s["pitch"])
        alone = infer(s, tiny_model, chunk=32, overlap=8, verbose=False)
        assert same({k: v[i, :n] for k, v in batch.items()}, {k: v[:n] for k, v in alone.items()})


def test_impossible_accidentals_are_never_written(tiny_model, performance):
    y = infer(performance(64), tiny_model, chunk=64, overlap=8, verbose=False)
    alter = {1: -1, 2: 0, 3: 1, 5: 0}
    white = {0, 2, 4, 5, 7, 9, 11}
    kept = y["pad"][:, 0] > 0.5
    assert kept.any()
    for pitch, accidental in zip(y["pitch"][kept].argmax(-1).tolist(), y["accidental"][kept].argmax(-1).tolist()):
        assert (pitch - alter[accidental]) % 12 in white
