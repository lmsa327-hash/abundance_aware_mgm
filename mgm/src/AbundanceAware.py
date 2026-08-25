"""
Abundance-Aware MGM, v2 -- built directly on the real MGM implementation.
"""
import math
from typing import Optional
import torch
import torch.nn as nn
from transformers import GPT2LMHeadModel, GPT2ForSequenceClassification


class AbundanceEncoder(nn.Module):
    """Continuous standardized-abundance value -> dense vector, via
    sinusoidal features + a zero-initialized MLP (see v1 docstring for
    rationale). Zero-init means a freshly wrapped, freshly loaded
    pretrained checkpoint is numerically IDENTICAL to plain MGM until
    training moves this pathway away from zero."""

    def __init__(self, hidden_size: int, num_freqs: int = 16):
        super().__init__()
        freqs = torch.exp(torch.linspace(0, math.log(1000.0), num_freqs))
        self.register_buffer("freqs", freqs)
        self.mlp = nn.Sequential(
            nn.Linear(2 * num_freqs, hidden_size),
            nn.GELU(),
            nn.Linear(hidden_size, hidden_size),
        )
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, abundance: torch.Tensor) -> torch.Tensor:
        x = abundance.unsqueeze(-1) * self.freqs
        feats = torch.cat([torch.sin(x), torch.cos(x)], dim=-1)
        return self.mlp(feats)


class AbundanceAwareGPT2LMHeadModel(GPT2LMHeadModel):
    """Drop-in replacement for MGM's pretraining model. Same class
    hierarchy as the original -- `from_pretrained('.../general_model')`
    loads the real checkpoint directly."""

    def __init__(self, config):
        super().__init__(config)
        self.abundance_embedding = AbundanceEncoder(config.n_embd)

    @classmethod
    def from_pretrained(cls, *args, **kwargs):
        # HF's from_pretrained re-runs the model's default weight
        # initialization on any parameter missing from the checkpoint
        # (i.e. abundance_embedding, since the original MGM checkpoint
        # has no such module) AFTER __init__ runs -- silently overwriting
        # the zero-init set inside AbundanceEncoder.__init__. Re-zero
        # explicitly, post-load, so the loaded model is guaranteed
        # numerically identical to plain MGM regardless of HF's internal
        # re-initialization order.
        model = super().from_pretrained(*args, **kwargs)
        nn.init.zeros_(model.abundance_embedding.mlp[-1].weight)
        nn.init.zeros_(model.abundance_embedding.mlp[-1].bias)
        return model

    def forward(self, input_ids=None, abundances: Optional[torch.Tensor] = None,
                attention_mask=None, labels=None, **kwargs):
        if input_ids is None:
            raise ValueError("input_ids is required")
        inputs_embeds = self.transformer.wte(input_ids)
        if abundances is not None:
            inputs_embeds = inputs_embeds + self.abundance_embedding(abundances)
        return super().forward(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            labels=labels, **kwargs,
        )


class AbundanceAwareGPT2ForSequenceClassification(GPT2ForSequenceClassification):
    """Drop-in replacement for MGM's finetune model
    (GPT2ForSequenceClassification). Pooling behavior (last non-pad
    token, i.e. the 'eos' position) is inherited unchanged from HF --
    that's the original MGM fine-tuning-time representation. This class
    only adds the abundance input pathway; it does not change how the
    sample vector is derived from hidden states."""

    def __init__(self, config):
        super().__init__(config)
        self.abundance_embedding = AbundanceEncoder(config.n_embd)

    @classmethod
    def from_pretrained(cls, *args, **kwargs):
        model = super().from_pretrained(*args, **kwargs)  # same re-init issue as above
        nn.init.zeros_(model.abundance_embedding.mlp[-1].weight)
        nn.init.zeros_(model.abundance_embedding.mlp[-1].bias)
        return model

    def forward(self, input_ids=None, abundances: Optional[torch.Tensor] = None,
                attention_mask=None, labels=None, **kwargs):
        if input_ids is None:
            raise ValueError("input_ids is required")
        inputs_embeds = self.transformer.wte(input_ids)
        if abundances is not None:
            inputs_embeds = inputs_embeds + self.abundance_embedding(abundances)
        return super().forward(
            inputs_embeds=inputs_embeds, attention_mask=attention_mask,
            labels=labels, **kwargs,
        )