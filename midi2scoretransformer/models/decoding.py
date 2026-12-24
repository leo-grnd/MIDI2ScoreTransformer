"""Generation of one note after the other, without repeating any work.

`StepDecoder` computes the same thing as `Roformer.forward_dec` with a cache, but:
    - a note is embedded by looking up rows of the weights, instead of multiplying large
      vectors that are zero everywhere except at one place
    - the past keys and values are written into memory reserved once, instead of being
      copied at each note
    - the position tables are computed once, and there is no mask where there is nothing to hide
    - all predicted values come from a single product
"""
from typing import Dict, Optional, Tuple

import torch
import torch.nn.functional as F


class StepDecoder:
    @staticmethod
    def supports(model) -> bool:
        """Whether the shortcuts are valid for this model. They were only tested on a CPU."""
        config = model.dec_config
        return (
            model.device.type == "cpu"
            and not model.training
            and config.is_autoregressive
            and not config.rotary_value
            and "encoder" in model.hyperparameters["components"]
        )

    def __init__(
        self,
        model,
        streams: Dict[str, int],
        encoder_hidden_states: torch.Tensor,
        encoder_attention_mask: torch.Tensor,
        max_length: int,
        past_key_values: Optional[Tuple] = None,
    ):
        """
        Parameters
        ----------
        model : Roformer
        streams : Dict[str, int]
            Names of the predicted values and number of classes of each, without "pad".
        encoder_hidden_states : torch.Tensor
            Output of the encoder, of shape (B, T, D)
        encoder_attention_mask : torch.Tensor
            1 for each note of the input, 0 for padding, of shape (B, T)
        max_length : int
            Largest number of notes, including those already in `past_key_values`.
        past_key_values : tuple | None
            Cache returned by `forward_dec`, to continue after given notes.
        """
        self.model = model
        self.streams = streams
        self.max_length = max_length
        self.position = 0 if past_key_values is None else past_key_values[0][0].size(2)
        self.layers = model.decoder.encoder.layer
        attention = self.layers[0].attention.self
        self.heads, self.head_size = attention.num_attention_heads, attention.attention_head_size

        # Embeddings: one row for each class, and what all notes have in common
        embeddings = model.embeddings_dec
        used = [k for k in streams if k in embeddings.embeddings]
        self.rows = {k: embeddings.embeddings[k].weight.t().contiguous() for k in used}
        self.present = embeddings.mask_embeddings.weight[:, 0]
        biases = [embeddings.embeddings[k].bias for k in used] + [embeddings.mask_embeddings.bias]
        self.common = sum(b for b in biases if b is not None) + torch.zeros_like(self.present)
        self.embedding_norm = embeddings.layer_norm

        # Predictions of all values at once, the last one being "pad"
        outputs = [model.unembeddings_dec.embeddings[k] for k in streams] + [model.unembeddings_dec.mask_embeddings]
        self.output_weight = torch.cat([o.weight for o in outputs])
        self.output_bias = None if outputs[0].bias is None else torch.cat([o.bias for o in outputs])
        self.output_norm = model.unembeddings_dec.layer_norm

        # Rotary position embeddings, as complex numbers: a rotation is a multiplication
        sin, cos = model.decoder.encoder.embed_positions.weight.chunk(2, dim=-1)
        self.precision = sin.dtype
        self.rotations = torch.complex(cos.contiguous(), sin.contiguous())

        # What each layer needs from the encoder, and the past of each layer
        visible = encoder_attention_mask > 0
        self.cross_mask = None if visible.all() else visible[:, None, None, :]
        self.cross, self.past = [], []
        for i, layer in enumerate(self.layers):
            if past_key_values is not None:
                self.cross.append(past_key_values[i][2:])
                self.past.append([self._reserve(t) for t in past_key_values[i][:2]])
            else:
                k, v = layer.crossattention.self.key_value(encoder_hidden_states).chunk(2, dim=-1)
                k, v = self._split_heads(k), self._split_heads(v)
                self.cross.append((self._rotate(k, self.rotations[: k.size(2)]), v.contiguous()))
                self.past.append(None)

    def _reserve(self, start: torch.Tensor) -> torch.Tensor:
        """Memory for the keys or values of all notes, with those already known."""
        B, H, T, D = start.shape
        memory = start.new_zeros((B, H, self.max_length, D))
        memory[:, :, :T] = start
        return memory

    def _split_heads(self, x: torch.Tensor) -> torch.Tensor:
        return x.view(x.size(0), x.size(1), self.heads, self.head_size).transpose(1, 2)

    def _rotate(self, x: torch.Tensor, rotations: torch.Tensor) -> torch.Tensor:
        """Rotate pairs of neighbouring values of the last dimension."""
        # There are no 16-bit complex numbers
        pairs = torch.view_as_complex(x.to(self.precision).reshape(*x.shape[:-1], -1, 2))
        return torch.view_as_real(pairs * rotations).flatten(-2).to(x.dtype)

    def first(self, streams: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """Predict what follows the last known note, given as for `forward_dec`."""
        return self._step(self.model.embeddings_dec(streams)[:, 0])

    def next(self, note: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """Predict what follows a note, given as the class of each value, of shape (B,)"""
        # An absent note (pad = 0) has no values
        values = self.present + sum(rows[note[k]] for k, rows in self.rows.items())
        embedding = self.common + note["pad"][:, None] * values
        return self._step(self.embedding_norm(embedding))

    def _step(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Run the layers on the embedding of one note, of shape (B, D)"""
        t, B = self.position, x.size(0)
        rotation = self.rotations[t]
        for i, layer in enumerate(self.layers):
            attention = layer.attention.self
            qkv = attention.query_key_value(attention.norm(x)).view(B, 3, self.heads, self.head_size)
            q, k = self._rotate(qkv[:, :2], rotation).unbind(1)
            if self.past[i] is None:
                self.past[i] = [k.new_zeros((B, self.heads, self.max_length, self.head_size)) for _ in range(2)]
            keys, values = self.past[i]
            keys[:, :, t], values[:, :, t] = k, qkv[:, 2]
            context = F.scaled_dot_product_attention(q[:, :, None], keys.narrow(2, 0, t + 1), values.narrow(2, 0, t + 1))
            x = x + layer.attention.output.dense(context.reshape(B, -1))

            attention = layer.crossattention.self
            q = self._rotate(attention.query(attention.norm(x)).view(B, self.heads, self.head_size), rotation)
            context = F.scaled_dot_product_attention(q[:, :, None], *self.cross[i], attn_mask=self.cross_mask)
            x = x + layer.crossattention.output.dense(context.reshape(B, -1))
            x = x + layer.output.dense(layer.intermediate(x))
        self.position += 1
        logits = F.linear(self.output_norm(x), self.output_weight, self.output_bias)
        return dict(zip([*self.streams, "pad"], logits.split([*self.streams.values(), 1], dim=-1)))
