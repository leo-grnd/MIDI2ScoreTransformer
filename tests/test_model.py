"""Loading of the weights, and independence from the libraries used for training."""
import pickle
import subprocess
import sys

import pytest
import torch

NO_HEAVY_IMPORT = """
import sys
import midi2scoretransformer.convert, midi2scoretransformer.models.roformer, midi2scoretransformer.utils
heavy = {"transformers", "pytorch_lightning", "lightning", "muster", "score_transformer", "pandas"}
print(sorted(heavy & set(sys.modules)))
"""


@pytest.fixture
def checkpoint(tiny_model, tmp_path):
    """A file like the published one: written by Lightning, with the old name of the settings."""
    import config

    settings = {
        "enc_configuration": tiny_model.enc_config,
        "dec_configuration": tiny_model.dec_config,
        "hyperparameters": {"components": ["encoder", "decoder"], "learning_rate": 0.0003},
    }
    path = tmp_path / "model.ckpt"
    assert tiny_model.enc_config.__class__ is config.MyModelConfig  # pickled as config.MyModelConfig
    content = {
        "epoch": 21,
        "state_dict": tiny_model.state_dict(),
        "optimizer_states": [{"state": {0: {"exp_avg": torch.zeros(1000)}}}],
        "hyper_parameters": settings,
    }
    torch.save(content, path)
    return path


def test_published_format_is_read(checkpoint, tiny_model, performance):
    from midi2scoretransformer.models.roformer import Roformer

    model = Roformer.load_from_checkpoint(checkpoint).eval()
    assert model.device == torch.device("cpu")
    for name, value in tiny_model.state_dict().items():
        assert torch.equal(model.state_dict()[name], value), name
    x = {k: v[None] for k, v in performance(12).items()}
    a, b = tiny_model.generate(x, max_length=12, kv_cache=True), model.generate(x, max_length=12, kv_cache=True)
    assert all(torch.equal(a[k], b[k]) for k in a)


def test_options_of_older_scripts_are_accepted(checkpoint):
    from models.roformer import Roformer  # as in scripts written before the package existed

    model = Roformer.load_from_checkpoint(checkpoint, map_location="cpu", weights_only=False)
    assert model.dec_config.is_autoregressive


class Dangerous:
    def __reduce__(self):
        return print, ("this must never run",)


def test_code_hidden_in_a_file_never_runs(checkpoint, capsys):
    from midi2scoretransformer.models.roformer import Roformer

    content = torch.load(checkpoint, weights_only=False)
    content["hyper_parameters"]["hyperparameters"]["trap"] = Dangerous()
    torch.save(content, checkpoint)
    with pytest.raises(pickle.UnpicklingError):
        Roformer.load_from_checkpoint(checkpoint, weights_only=False)
    assert "never run" not in capsys.readouterr().out


def test_conversion_needs_no_training_library():
    command = [sys.executable, "-W", "ignore", "-c", NO_HEAVY_IMPORT]
    result = subprocess.run(command, capture_output=True, text=True)
    assert result.stdout.strip() == "[]", result.stderr


def test_default_settings():
    from midi2scoretransformer.config import MyModelConfig

    c = MyModelConfig(hidden_size=64, bias=False, another_setting=3)
    assert (c.embedding_size, c.hidden_size, c.bias, c.another_setting, c.is_decoder) == (64, 64, False, 3, False)
    assert c.use_return_dict and c.num_hidden_layers == 12 and c.out_pitch_vocab_size == 128
