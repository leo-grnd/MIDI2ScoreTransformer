"""Base model class for the PM2S Transformer model."""
from typing import Dict
import torch
import torch.nn as nn
import torch.nn.functional as F

from midi2scoretransformer.config import MyModelConfig
from midi2scoretransformer.models.decoding import StepDecoder

# Values predicted for each note. The order matters: the choice of the downbeat depends on
# the offset, and the choice of the accidental on the pitch.
STREAMS = (
    "offset", "downbeat", "duration", "pitch", "accidental", "keysignature", "velocity",
    "grace", "trill", "staccato", "voice", "stem", "hand",
)

# Values that tell how sure the model is of what it writes. The others matter less for the
# rhythm, or are often a matter of taste, such as the direction of stems.
CONFIDENCE_STREAMS = ("offset", "downbeat", "duration", "pitch")

# Accidentals that can not be written for each pitch class, among:
# 0: double-flat, 1: flat, 2: natural, 3: sharp, 4: double-sharp, 5: none, 6: unknown
_IMPOSSIBLE_ACCIDENTALS = {
    0:  [1, 4],
    1:  [0, 2, 5],
    2:  [1, 3],
    3:  [2, 4, 5],
    4:  [0, 3],
    5:  [1, 4],
    6:  [0, 2, 5],
    7:  [1, 3],
    8:  [0, 2, 4, 5],
    9:  [1, 3],
    10: [2, 4, 5],
    11: [0, 3]
}
_NEVER_ALLOWED_ACCIDENTALS = [0, 4, 6]
FORBIDDEN_ACCIDENTALS = torch.zeros((12, 7), dtype=torch.bool)
for _pitch_class, _options in _IMPOSSIBLE_ACCIDENTALS.items():
    FORBIDDEN_ACCIDENTALS[_pitch_class, _options + _NEVER_ALLOWED_ACCIDENTALS] = True

class BaseModel(nn.Module):
    """Encoder and decoder settings, loading of the weights and generation.

    To train with Lightning, inherit from both classes:
    `class Training(Roformer, LightningModule)`.
    """
    def __init__(
        self, enc_configuration=None, dec_configuration=None, hyperparameters=None
    ):
        super().__init__()
        self.enc_config = enc_configuration
        self.dec_config = dec_configuration
        self.hyperparameters = hyperparameters

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device

    @classmethod
    def load_from_checkpoint(cls, checkpoint_path, map_location=None, strict=True, weights_only=True, **kwargs):
        """Load a model from a checkpoint written by Lightning.

        Only the weights are read, not the state of the optimizer, which takes most of the
        file. The file is opened in the safe mode of PyTorch, which refuses anything but
        tensors, plain values and `MyModelConfig`, so that it can not run code. This is not
        optional: `weights_only` is only there for scripts that already give it.

        Parameters
        ----------
        checkpoint_path : str
            Path to the checkpoint.
        map_location : str | torch.device | None
            Device to put the model on, by default the CPU.
        strict : bool
            Whether the weights must match the model exactly.
        kwargs
            Replace settings saved in the file, such as `hyperparameters`.
        """
        # The settings carry the name that their module had when the model was trained
        allowed = [(MyModelConfig, "config.MyModelConfig"), MyModelConfig]
        with torch.serialization.safe_globals(allowed):
            checkpoint = torch.load(checkpoint_path, map_location="cpu", mmap=True, weights_only=True)
        model = cls(**{**checkpoint["hyper_parameters"], **kwargs})
        model.load_state_dict(checkpoint["state_dict"], strict=strict)
        return model if map_location is None else model.to(map_location)

    def forward(
        self,
        input_streams: torch.FloatTensor = None,
        output_streams: torch.FloatTensor = None,
    ) -> Dict[str, torch.Tensor]:
        encodings = self.forward_enc(
            input_streams, attention_mask=input_streams["pad"]
        )
        # encoder-decoder
        return self.forward_dec(
            input_streams=output_streams,
            encoder_hidden_states=encodings,
            encoder_attention_mask=input_streams["pad"],
        )

    @torch.no_grad()
    def generate(self, x, y=None, max_length=512, temperature=1.0, top_k=1, kv_cache=False, stop=None, return_confidence=False, on_note=None) -> dict[str, torch.Tensor]:
        """Generate a sequence of tokens from the model.
        If y with T timesteps is provided, only max_length - T tokens will be generated.
        The first T tokens will be y_hist.

        If `stop` is given, the generation ends earlier than max_length: once all notes of x
        are over and the model has written `stop` absent notes in a row.

        If `return_confidence` is set, also returns the log-probability that the model gives to
        what it wrote for the notes of x, for each song of the batch.

        `on_note` is called after each note with the number of notes in y.
        """
        B = x["pitch"].shape[0]
        device = x["pitch"].device
        classes = {k: getattr(self.dec_config, f"out_{k}_vocab_size") for k in STREAMS}
        # Model is used to the first tokens being all 0's & it will be overwritten anyways
        y_start_token = {k: torch.zeros((B, 1, n), device=device) for k, n in classes.items()}
        y_start_token["pad"] = torch.zeros((B, 1), device=device).long()

        if "encoder" in self.hyperparameters["components"]:
            encoder_hidden_states = self.forward_enc(
                x, attention_mask=x["pad"]
            )  # (B, T, D)
            encoder_attention_mask = x["pad"]
        else:
            encoder_hidden_states = None
            encoder_attention_mask = None
        past_key_values = None
        if y is None:
            y = y_start_token
        else:
            y = {k: torch.cat([y_start_token[k], y[k]], dim=1) for k in y_start_token}
            if kv_cache:  # Have to populate KV-cache
                past_key_values = self.forward_dec(
                    input_streams={k: torch.roll(v[:, :-1], -1, 1) for k, v in y.items()},
                    encoder_hidden_states=encoder_hidden_states,
                    encoder_attention_mask=encoder_attention_mask,
                    past_key_values=None,
                    use_cache=True
                )[1]

        decoder = None
        if kv_cache and StepDecoder.supports(self):
            decoder = StepDecoder(
                self, classes, encoder_hidden_states, encoder_attention_mask, max_length, past_key_values
            )
        note, notes = None, []
        previous_offset = y["offset"][:, -1].argmax(-1)
        first = y["pad"].shape[1] - 1
        end = x["pad"].sum(1)
        absent = torch.zeros_like(end)
        confidence = torch.zeros(B, device=device)
        for i in range(first, max_length):
            if decoder is not None:
                if note is None:
                    logits = decoder.first({k: v[:, -1:] for k, v in y.items()})
                else:
                    logits = decoder.next(note)
            else:
                if note is not None:
                    y = self._append(y, [note], classes)
                if kv_cache:
                    y_pred, past_key_values = self.forward_dec(
                        input_streams={k: v[:, -1:] for k, v in y.items()},
                        encoder_hidden_states=encoder_hidden_states,
                        encoder_attention_mask=encoder_attention_mask,
                        past_key_values=past_key_values,
                        use_cache=True
                    )
                else:
                    y_pred = self.forward_dec(
                        input_streams={k: torch.roll(v, -1, 1) for k, v in y.items()},
                        encoder_hidden_states=encoder_hidden_states,
                        encoder_attention_mask=encoder_attention_mask,
                    )
                # pluck the logits at the final step
                logits = {k: v[:, -1, :] for k, v in y_pred.items()}
            note = self._choose_note(logits, previous_offset, temperature, top_k)
            notes.append(note)
            if return_confidence:
                confidence += self._confidence(logits, note) * (i < end)
            if on_note is not None:
                on_note(i + 1)
            # An absent note has no offset, which counts as 0
            previous_offset = note["offset"] * note["pad"]
            if stop is not None:
                absent = torch.where((i >= end) & (note["pad"] == 0), absent + 1, 0)
                if (absent >= stop).all():
                    break

        if notes:
            y = self._append(y, notes if decoder is not None else notes[-1:], classes)
        # Remove the <start> token
        y = {k: v[:, 1:] for k, v in y.items()}
        y["pad"] = y["pad"].unsqueeze(-1).float()
        return (y, confidence) if return_confidence else y

    @staticmethod
    def _confidence(logits, note) -> torch.Tensor:
        """Log-probability of a chosen note, of shape (B,)"""
        values = sum(logits[k].log_softmax(-1).gather(1, note[k][:, None])[:, 0] for k in CONFIDENCE_STREAMS)
        pad = logits["pad"][:, 0]
        return torch.where(note["pad"] > 0, F.logsigmoid(pad) + values, F.logsigmoid(-pad))

    @staticmethod
    def _append(y, notes, classes) -> dict[str, torch.Tensor]:
        """Add notes, given as the class of each value, to one-hot streams."""
        pad = torch.stack([note["pad"] for note in notes], dim=1)
        new = {}
        for k, n in classes.items():
            # Token back to one-hot, and zero for absent notes
            one_hot = F.one_hot(torch.stack([note[k] for note in notes], dim=1), num_classes=n)
            new[k] = torch.cat([y[k], one_hot * pad.unsqueeze(-1)], dim=1)
        new["pad"] = torch.cat([y["pad"], pad], dim=1)
        return new

    @staticmethod
    def _choose_note(logits, previous_offset, temperature, top_k) -> dict[str, torch.Tensor]:
        """Choose the class of each value of the next note, from the logits of shape (B, classes)"""
        note = {}
        for k in STREAMS:
            scores = logits[k] / temperature
            if k == "downbeat":
                # ensure that we sample a downbeat wherever the offset decreases, since that guarantees a measure change!
                is_downbeat = logits["offset"].argmax(-1) < previous_offset
                scores[is_downbeat, 0] = -float("Inf")
            if k == "accidental":
                # ensure that we only sample valid accidentals
                forbidden = FORBIDDEN_ACCIDENTALS.to(scores.device)[note["pitch"] % 12]
                scores = scores.masked_fill(forbidden, -float("Inf"))
            if top_k == 1:
                # Greedy decoding. Sampling would choose at random between equal
                # logits, so the result would change from one run to the next.
                note[k] = scores.argmax(-1)
                continue
            # optionally crop the logits to only the top k options
            if top_k is not None:
                v, _ = torch.topk(scores, min(top_k, scores.size(-1)))
                scores[scores < v[:, [-1]]] = -float("Inf")
            # apply softmax to convert logits to (normalized) probabilities and sample
            note[k] = torch.multinomial(F.softmax(scores, dim=-1), num_samples=1)[:, 0]
        # special case + NO ARGMAX sampling
        note["pad"] = (torch.sigmoid(logits["pad"][:, 0] / temperature) > 0.5).long()
        return note
