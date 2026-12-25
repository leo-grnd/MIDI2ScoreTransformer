"""Generation of the notes, with a tiny random model."""
import copy

import pytest
import torch
from utils import infer, pad_batch


def same(a, b):
    return all(torch.equal(a[k].argmax(-1) if k != "pad" else a[k], b[k].argmax(-1) if k != "pad" else b[k]) for k in a)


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


def test_no_random_choice_between_equal_values(tiny_model, performance, monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("the greedy choice must not draw at random")

    monkeypatch.setattr(torch, "multinomial", refuse)
    infer(performance(20), tiny_model, overlap=4, chunk=12, verbose=False)


def test_sampling_is_still_possible(tiny_model, performance):
    x = {k: v[None] for k, v in performance(30).items()}
    torch.manual_seed(1)
    a = tiny_model.generate(x, max_length=30, top_k=5, temperature=2.0, kv_cache=True)
    b = tiny_model.generate(x, max_length=30, top_k=None, temperature=2.0, kv_cache=True)
    greedy = tiny_model.generate(x, max_length=30, top_k=1, kv_cache=True)
    assert not same(a, greedy) and not same(b, greedy)


def test_context_is_kept(tiny_model, performance):
    x = {k: v[None] for k, v in performance(40).items()}
    a = tiny_model.generate(x, max_length=40, top_k=1, kv_cache=True)
    start = {k: v[:, :12] if k != "pad" else v[:, :12, 0].long() for k, v in a.items()}
    b = tiny_model.generate(x, y=start, max_length=40, top_k=1, kv_cache=True)
    assert same(a, b)


def slow(model, monkeypatch):
    """Switch off the shortcuts, to compare with the plain computation."""
    monkeypatch.setattr("midi2scoretransformer.models.model.StepDecoder.supports", lambda model: False)


@pytest.mark.parametrize("notes", [1, 20, 31, 32, 33, 57, 90])
def test_shortcuts_do_not_change_the_result(tiny_model, performance, monkeypatch, notes):
    x = performance(notes, seed=notes)
    fast = infer(x, tiny_model, chunk=32, overlap=8, verbose=False)
    slow(tiny_model, monkeypatch)
    plain = infer(x, tiny_model, chunk=32, overlap=8, verbose=False)
    assert fast["pitch"].shape[0] >= notes and same(fast, plain)


def test_logits_are_equal_with_padding(tiny_model, performance):
    # In double precision, two equal computations agree much better than in 32-bit
    double_model = copy.deepcopy(tiny_model).double()
    from midi2scoretransformer.models.decoding import StepDecoder
    from midi2scoretransformer.models.model import STREAMS

    x = pad_batch([{k: v[None] for k, v in performance(n, n).items()} for n in (24, 15)])
    y = tiny_model.generate(x, max_length=24, kv_cache=True)
    x, y = ({k: v.double() for k, v in streams.items()} for streams in (x, y))
    y["pad"] = y["pad"][..., 0].long()
    classes = {k: y[k].shape[-1] for k in STREAMS}
    states = double_model.forward_enc(x, x["pad"])
    # Everything at once, with the plain computation. The first step sees no note.
    start = {k: torch.cat([torch.zeros_like(v[:, :1]), v], dim=1) for k, v in y.items()}
    expected = double_model.forward_dec({k: torch.roll(v, -1, 1) for k, v in start.items()}, states, x["pad"])

    decoder = StepDecoder(double_model, classes, states, x["pad"], 25)
    steps = [decoder.first({k: v[:, :1] for k, v in start.items()})]
    for t in range(24):
        note = {k: y[k][:, t].argmax(-1) for k in STREAMS}
        steps.append(decoder.next(note | {"pad": y["pad"][:, t]}))
    for k in expected:
        result = torch.stack([s[k] for s in steps], dim=1)
        assert torch.allclose(result, expected[k], rtol=0, atol=1e-11), k


@pytest.mark.parametrize("shortcuts", [True, False])
def test_batch_gives_the_same_notes(tiny_model, performance, monkeypatch, shortcuts):
    if not shortcuts:
        slow(tiny_model, monkeypatch)
    # The songs end in different blocks, and one of them fits in the context of the next block
    songs = [performance(n, n) for n in (75, 30, 22, 53)]
    batch = infer(pad_batch([{k: v[None] for k, v in s.items()} for s in songs]), tiny_model, chunk=32, overlap=8, verbose=False)
    for i, s in enumerate(songs):
        n = len(s["pitch"])
        alone = infer(s, tiny_model, chunk=32, overlap=8, verbose=False)
        assert same({k: v[i, :n] for k, v in batch.items()}, {k: v[:n] for k, v in alone.items()})


def test_confidence_is_the_probability_of_what_was_written(tiny_model, performance):
    from midi2scoretransformer.models.model import CONFIDENCE_STREAMS

    x = pad_batch([{k: v[None] for k, v in performance(n, n).items()} for n in (20, 13)])
    y, confidence = tiny_model.generate(x, max_length=20, kv_cache=True, return_confidence=True)
    given = {k: v if k != "pad" else v[..., 0].long() for k, v in y.items()}
    start = {k: torch.cat([torch.zeros_like(v[:, :1]), v[:, :-1]], dim=1) for k, v in given.items()}
    logits = tiny_model.forward_dec({k: torch.roll(v, -1, 1) for k, v in start.items()}, tiny_model.forward_enc(x, x["pad"]), x["pad"])
    for song, length in enumerate((20, 13)):  # notes after the end do not count
        expected = 0
        for t in range(length):
            present = given["pad"][song, t] == 1
            pad = logits["pad"][song, t, 0]
            expected += torch.nn.functional.logsigmoid(pad if present else -pad)
            for k in CONFIDENCE_STREAMS if present else ():
                expected += logits[k][song, t].log_softmax(-1)[given[k][song, t].argmax()]
        assert confidence[song] == pytest.approx(float(expected), abs=1e-3)


def test_the_surest_reading_of_each_chunk_is_kept(tiny_model, performance, monkeypatch):
    # Two songs in three versions. The confidence is replaced by known values.
    versions = [pad_batch([{k: v[None] for k, v in performance(n, seed).items()} for n in (50, 20)]) for seed in (1, 2, 3)]
    table = [[0.0, 5.0, 9.0, 1.0, 3.0, 2.0], [-1.0, -3.0, -2.0]]  # by version, then by song that is not over
    calls, generate = [], type(tiny_model).generate

    def fake(self, x, **options):
        y, confidence = generate(self, x, **options)
        calls.append((y, options.get("y")))
        assert len(confidence) == len(table[len(calls) - 1])
        return y, torch.tensor(table[len(calls) - 1])

    monkeypatch.setattr(type(tiny_model), "generate", fake)
    y = infer(versions, tiny_model, chunk=32, overlap=8, verbose=False)
    first, second = calls[0][0], calls[1][0]
    assert torch.equal(y["pitch"][0, :32], first["pitch"][2])  # version 1 of song 0
    assert torch.equal(y["pitch"][1, :20], first["pitch"][1, :20])  # version 0 of song 1
    assert torch.equal(y["pitch"][0, 32:50], second["pitch"][0, 8:26])  # version 0 of song 0
    assert not y["pad"][1, 32:].any()  # song 1 is over
    # All versions continue after the reading that was kept
    for version in range(3):
        assert torch.equal(calls[1][1]["pitch"][version], first["pitch"][2, -8:])


def test_equal_versions_change_nothing(tiny_model, performance):
    x = performance(60)
    once = infer(x, tiny_model, chunk=32, overlap=8, verbose=False)
    thrice = infer([x, x, x], tiny_model, chunk=32, overlap=8, verbose=False)
    assert same(once, thrice)


class Script:
    """A model that writes a known series of present (1) and absent (0) notes."""

    def __init__(self, pattern):
        self.pattern, self.calls = pattern, 0

    def __call__(self, logits, *args):
        note = {k: torch.zeros(1, dtype=torch.long) for k in logits}
        note["pad"][:] = self.pattern[self.calls] if self.calls < len(self.pattern) else 0
        self.calls += 1
        return note


def test_late_notes_are_kept_then_generation_stops(tiny_model, performance, monkeypatch):
    # 10 notes were played. An absent note in the middle does not stop the generation, and
    # neither do the notes that come late.
    script = Script([1, 1, 0, 0, 0, 0, 1, 1, 1, 1, 1, 0, 1])
    monkeypatch.setattr(tiny_model, "_choose_note", script)
    x = {k: v[None] for k, v in performance(10).items()}
    y = tiny_model.generate(x, max_length=200, kv_cache=True, stop=4)
    assert script.calls == 13 + 4
    assert y["pad"][0, :, 0].tolist() == script.pattern + [0] * 4


def test_without_stop_the_length_is_the_requested_one(tiny_model, performance):
    x = {k: v[None] for k, v in performance(5).items()}
    assert tiny_model.generate(x, max_length=40, kv_cache=True)["pitch"].shape == (1, 40, 128)


def test_impossible_accidentals_are_never_written(tiny_model, performance):
    y = infer(performance(64), tiny_model, chunk=64, overlap=8, verbose=False)
    alter = {1: -1, 2: 0, 3: 1, 5: 0}
    white = {0, 2, 4, 5, 7, 9, 11}
    kept = y["pad"][:, 0] > 0.5
    assert kept.any()
    for pitch, accidental in zip(y["pitch"][kept].argmax(-1).tolist(), y["accidental"][kept].argmax(-1).tolist()):
        assert (pitch - alter[accidental]) % 12 in white
