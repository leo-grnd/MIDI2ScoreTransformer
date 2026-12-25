import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
for folder in (ROOT, ROOT / "midi2scoretransformer", ROOT / "tools"):
    sys.path.insert(0, str(folder))


@pytest.fixture
def custom_music21():
    """Skips the tests that read sheet music if the official version of music21 is installed."""
    from score_utils import check_music21_can_read

    try:
        check_music21_can_read()
    except ImportError as e:
        pytest.skip(str(e))


@pytest.fixture(scope="session")
def tiny_model():
    """A very small model with random weights, enough to check the logic of the generation."""
    from config import MyModelConfig
    from models.roformer import Roformer

    torch.manual_seed(0)
    size = dict(
        vocab_size=1, embedding_size=32, hidden_size=32, num_hidden_layers=2, num_attention_heads=2,
        intermediate_size=48, max_position_embeddings=1536, layer_norm_eps=1e-12,
    )  # fmt: skip
    model = Roformer(
        enc_configuration=MyModelConfig(**size),
        dec_configuration=MyModelConfig(**size, is_decoder=True, add_cross_attention=True, is_autoregressive=True),
        hyperparameters={"components": ["encoder", "decoder"]},
    )
    with torch.no_grad():
        # Random weights would mark about half of the notes as absent
        model.unembeddings_dec.mask_embeddings.bias.fill_(1.5)
    return model.eval()


@pytest.fixture
def performance():
    """Function that invents a performance: the input of the model for `n` notes."""

    def make(n, seed=0):
        from tokenizer import MultistreamTokenizer

        g = torch.Generator().manual_seed(seed)
        return MultistreamTokenizer.bucket_midi(
            {
                "onset": torch.cumsum(torch.rand(n, generator=g) * 0.4, 0),
                "duration": 0.05 + torch.rand(n, generator=g),
                "pitch": torch.randint(36, 90, (n,), generator=g),
                "velocity": torch.randint(20, 110, (n,), generator=g),
            }
        )

    return make


def make_tokens(bars, key=0):
    """Predicted values for a list of bars, given as (length in quarters, notes).

    A note is (offset, pitch, duration) or (offset, pitch, duration, other values).
    """
    from tokenizer import MultistreamTokenizer

    streams = {k: [] for k in (
        "offset", "downbeat", "duration", "pitch", "accidental", "keysignature", "velocity",
        "grace", "trill", "staccato", "voice", "stem", "hand",
    )}  # fmt: skip
    previous = None
    for length, notes in bars:
        for i, (offset, pitch, duration, *other) in enumerate(notes):
            values = dict(
                offset=offset, duration=duration, pitch=pitch, accidental=5, keysignature=key + 7, velocity=64,
                grace=0, trill=0, staccato=0, voice=1, stem=0, hand=0 if pitch >= 60 else 1,
                # The first note of a bar gives the length of the bar before it
                downbeat=previous if i == 0 and previous is not None else -1 / 24,
            )  # fmt: skip
            values.update(other[0] if other else {})
            for k, v in values.items():
                streams[k].append(float(v))
        previous = length
    tokens = MultistreamTokenizer.bucket_mxl({k: torch.tensor(v) for k, v in streams.items()})
    tokens["pad"] = tokens["pad"].float()[:, None]
    return tokens


@pytest.fixture
def write_score(tmp_path):
    """Function that writes predicted values to a MusicXML file, like the project does."""

    def write(tokens, name="score.musicxml"):
        from score_utils import postprocess_score
        from tokenizer import MultistreamTokenizer

        score = postprocess_score(MultistreamTokenizer.detokenize_mxl(tokens))
        path = tmp_path / name
        score.write("musicxml", str(path), makeNotation=False)
        return path

    return write
