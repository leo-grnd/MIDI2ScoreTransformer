# Copyright 2021 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""The parts of the RoFormer implementation of Hugging Face Transformers 4.x that the model uses.

Changed from the original: reduced to what is needed here, without the features that this
model does not use (token embeddings, pruning, chunked feed-forward, weight initialization).
Keeping them here avoids a dependency whose recent versions no longer work with this model.
"""
from dataclasses import dataclass
from typing import Optional, Tuple

import torch
import torch.nn as nn


@dataclass
class BaseModelOutputWithPastAndCrossAttentions:
    last_hidden_state: torch.Tensor
    past_key_values: Optional[Tuple] = None
    hidden_states: Optional[Tuple[torch.Tensor, ...]] = None
    attentions: Optional[Tuple[torch.Tensor, ...]] = None
    cross_attentions: Optional[Tuple[torch.Tensor, ...]] = None


class RoFormerSinusoidalPositionalEmbedding(nn.Embedding):
    """Fixed sines (first half) and cosines (second half) for each position."""

    def __init__(self, num_positions: int, embedding_dim: int):
        super().__init__(num_positions, embedding_dim)
        positions = torch.arange(num_positions, dtype=torch.float64)[:, None]
        angles = positions / 10000 ** (2 * (torch.arange(embedding_dim, dtype=torch.float64) // 2) / embedding_dim)
        table = torch.cat([angles[:, 0::2].sin(), angles[:, 1::2].cos()], dim=1)
        self.weight = nn.Parameter(table.float(), requires_grad=False)

    @torch.no_grad()
    def forward(self, input_ids_shape: torch.Size, past_key_values_length: int = 0) -> torch.Tensor:
        """`input_ids_shape` is expected to be [bsz x seqlen]."""
        seq_len = input_ids_shape[1]
        positions = torch.arange(past_key_values_length, past_key_values_length + seq_len, device=self.weight.device)
        return super().forward(positions)


class RoFormerAttention(nn.Module):
    """Attention followed by its output layer. Subclasses create `self.self` and `self.output`."""

    def __init__(self, config):
        super().__init__()

    def forward(
        self,
        hidden_states,
        attention_mask=None,
        sinusoidal_pos=None,
        head_mask=None,
        encoder_hidden_states=None,
        encoder_attention_mask=None,
        past_key_value=None,
        output_attentions=False,
    ):
        self_outputs = self.self(
            hidden_states,
            attention_mask,
            sinusoidal_pos,
            head_mask,
            encoder_hidden_states,
            encoder_attention_mask,
            past_key_value,
            output_attentions,
        )
        attention_output = self.output(self_outputs[0], hidden_states)
        return (attention_output,) + self_outputs[1:]


class RoFormerLayer(nn.Module):
    """Self-attention, cross-attention in a decoder, and feed-forward layer.

    Subclasses create `self.attention`, `self.crossattention`, `self.intermediate` and `self.output`.
    """

    def __init__(self, config):
        super().__init__()
        self.is_decoder = config.is_decoder
        self.add_cross_attention = config.add_cross_attention
        if self.add_cross_attention and not self.is_decoder:
            raise ValueError(f"{self} should be used as a decoder model if cross attention is added")

    def forward(
        self,
        hidden_states,
        attention_mask=None,
        sinusoidal_pos=None,
        head_mask=None,
        encoder_hidden_states=None,
        encoder_attention_mask=None,
        past_key_value=None,
        output_attentions=False,
    ):
        # The cache of a decoder layer is (self keys, self values, cross keys, cross values)
        self_attention_outputs = self.attention(
            hidden_states,
            attention_mask,
            sinusoidal_pos,
            head_mask,
            output_attentions=output_attentions,
            past_key_value=past_key_value[:2] if past_key_value is not None else None,
        )
        attention_output = self_attention_outputs[0]
        present_key_value = None
        if self.is_decoder:
            outputs = self_attention_outputs[1:-1]
            present_key_value = self_attention_outputs[-1]
        else:
            outputs = self_attention_outputs[1:]

        if self.is_decoder and encoder_hidden_states is not None:
            if not hasattr(self, "crossattention"):
                raise ValueError("`encoder_hidden_states` need a decoder with `config.add_cross_attention=True`")
            cross_attention_outputs = self.crossattention(
                attention_output,
                attention_mask,
                sinusoidal_pos,
                head_mask,
                encoder_hidden_states,
                encoder_attention_mask,
                past_key_value[-2:] if past_key_value is not None else None,
                output_attentions,
            )
            attention_output = cross_attention_outputs[0]
            outputs = outputs + cross_attention_outputs[1:-1]
            present_key_value = present_key_value + cross_attention_outputs[-1]

        outputs = (self.output(self.intermediate(attention_output), attention_output),) + outputs
        if self.is_decoder:
            outputs = outputs + (present_key_value,)
        return outputs


class RoFormerEncoder(nn.Module):
    """Stack of layers. Subclasses create `self.layer`."""

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.embed_positions = RoFormerSinusoidalPositionalEmbedding(
            config.max_position_embeddings, config.hidden_size // config.num_attention_heads
        )
        self.gradient_checkpointing = False


class RoFormerModel(nn.Module):
    """Holds a stack of layers and prepares its attention masks. Subclasses create `self.encoder`."""

    def __init__(self, config):
        super().__init__()
        self.config = config

    @property
    def dtype(self) -> torch.dtype:
        return next(p.dtype for p in self.parameters() if p.is_floating_point())

    def get_extended_attention_mask(self, attention_mask: torch.Tensor, input_shape: Tuple[int, int]) -> torch.Tensor:
        """Mask to add to the attention scores: 0 where a note can be seen, a very low value elsewhere."""
        if self.config.is_decoder:
            batch_size, seq_length = input_shape
            positions = torch.arange(seq_length, device=attention_mask.device)
            causal_mask = (positions[None, None, :] <= positions[None, :, None]).to(attention_mask.dtype)
            extended = causal_mask.expand(batch_size, -1, -1)[:, None, :, :] * attention_mask[:, None, None, :]
        else:
            extended = attention_mask[:, None, None, :]
        return (1.0 - extended.to(self.dtype)) * torch.finfo(self.dtype).min

    def invert_attention_mask(self, encoder_attention_mask: torch.Tensor) -> torch.Tensor:
        return (1.0 - encoder_attention_mask[:, None, None, :].to(self.dtype)) * torch.finfo(self.dtype).min
