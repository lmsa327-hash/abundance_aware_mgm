"""


Blocks implemented:
    MAB  - Multihead Attention Block (the shared primitive)
    SAB  - Set Attention Block           (self-attention over the set)
    ISAB - Induced Set Attention Block   (linear-complexity self-attention)
    PMA  - Pooling by Multihead Attention (learnable-seed pooling to k outputs)
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Optional


class MAB(nn.Module):
    """Multihead Attention Block: MAB(X, Y) = LayerNorm(H + rFF(H))
    where H = LayerNorm(X + Multihead(X, Y, Y))."""

    def __init__(self, dim_Q, dim_K, dim_V, num_heads, ln=True):
        super().__init__()
        assert dim_V % num_heads == 0, "dim_V must be divisible by num_heads"
        self.dim_V = dim_V
        self.num_heads = num_heads

        self.fc_q = nn.Linear(dim_Q, dim_V)
        self.fc_k = nn.Linear(dim_K, dim_V)
        self.fc_v = nn.Linear(dim_K, dim_V)
        self.fc_o = nn.Linear(dim_V, dim_V)

        self.ln0 = nn.LayerNorm(dim_V) if ln else nn.Identity()
        self.ln1 = nn.LayerNorm(dim_V) if ln else nn.Identity()

    def forward(self, Q, K, key_padding_mask=None):
        """
        Q: (B, Nq, dim_Q)
        K: (B, Nk, dim_K)
        key_padding_mask: (B, Nk) bool, True = PAD (ignore)
        """
        Q_ = self.fc_q(Q)
        K_ = self.fc_k(K)
        V_ = self.fc_v(K)

        B, Nq, _ = Q_.shape
        Nk = K_.shape[1]
        h = self.num_heads
        d = self.dim_V // h

        # (B, h, N, d)
        Qh = Q_.view(B, Nq, h, d).transpose(1, 2)
        Kh = K_.view(B, Nk, h, d).transpose(1, 2)
        Vh = V_.view(B, Nk, h, d).transpose(1, 2)

        scores = torch.matmul(Qh, Kh.transpose(-2, -1)) / math.sqrt(d)  # (B,h,Nq,Nk)

        if key_padding_mask is not None:
            mask = key_padding_mask[:, None, None, :]  # (B,1,1,Nk)
            scores = scores.masked_fill(mask, float("-inf"))

        attn = F.softmax(scores, dim=-1)
        # guard against rows that are fully masked (all -inf -> nan)
        attn = torch.nan_to_num(attn, nan=0.0)

        O = torch.matmul(attn, Vh)                      # (B,h,Nq,d)
        O = O.transpose(1, 2).contiguous().view(B, Nq, self.dim_V)

        O = self.ln0(Q_ + O)
        O = self.ln1(O + F.relu(self.fc_o(O)))
        return O, attn


class SAB(nn.Module):
    """Set Attention Block: full self-attention over the set. O(N^2)."""

    def __init__(self, dim_in, dim_out, num_heads, ln=True):
        super().__init__()
        self.mab = MAB(dim_in, dim_in, dim_out, num_heads, ln=ln)

    def forward(self, X, key_padding_mask=None):
        out, _ = self.mab(X, X, key_padding_mask=key_padding_mask)
        return out


class ISAB(nn.Module):
    """Induced Set Attention Block: reduces O(N^2) -> O(N*m) via m inducing points."""

    def __init__(self, dim_in, dim_out, num_heads, num_inds, ln=True):
        super().__init__()
        self.inducing_points = nn.Parameter(torch.empty(1, num_inds, dim_out))
        nn.init.xavier_uniform_(self.inducing_points)
        self.mab0 = MAB(dim_out, dim_in, dim_out, num_heads, ln=ln)
        self.mab1 = MAB(dim_in, dim_out, dim_out, num_heads, ln=ln)

    def forward(self, X, key_padding_mask=None):
        B = X.shape[0]
        I = self.inducing_points.expand(B, -1, -1)
        H, _ = self.mab0(I, X, key_padding_mask=key_padding_mask)   # (B, m, dim_out)
        O, _ = self.mab1(X, H)                                       # (B, N, dim_out)
        return O


class PMA(nn.Module):
    """Pooling by Multihead Attention: k learnable seed vectors attend over
    the set to produce a fixed-size (B, k, dim) summary. Returns attention
    weights too, since we reuse them for abundance-aware soft weighting."""

    def __init__(self, dim, num_heads, num_seeds=1, ln=True):
        super().__init__()
        self.seeds = nn.Parameter(torch.empty(1, num_seeds, dim))
        nn.init.xavier_uniform_(self.seeds)
        self.mab = MAB(dim, dim, dim, num_heads, ln=ln)

    def forward(self, X, key_padding_mask=None):
        B = X.shape[0]
        S = self.seeds.expand(B, -1, -1)
        out, attn = self.mab(S, X, key_padding_mask=key_padding_mask)
        return out, attn  # out: (B, k, dim); attn: (B, h, k, N)


class SetTransformerBackbone(nn.Module):
    def __init__(
            self,
            dim_in: int = 768,
            dim_hidden: int = 256,
            num_heads: int = 4,
            num_inds: int = 32,
            num_seeds: int = 1,
            ln: bool = True,
    ):
        super().__init__()
        self.isab = ISAB(dim_in, dim_hidden, num_heads, num_inds, ln=ln)
        self.pma = PMA(dim_hidden, num_heads, num_seeds=num_seeds, ln=ln)
        self.sab = SAB(dim_hidden, dim_hidden, num_heads, ln=ln)
        self.out_proj = nn.Linear(dim_hidden, dim_in)  # back to 768-d, per paper

    def forward(self, X, key_padding_mask=None):
        """
        X: (B, N, dim_in) sequence embeddings for a batch of samples
        key_padding_mask: (B, N) bool, True where padded

        Returns:
            pooled:    (B, num_seeds, dim_in)  -- SAB-refined seed outputs
            pma_attn:  (B, h, num_seeds, N)    -- PMA attention weights
                       (used by the seq-level "weighted" mode below, since
                       ISAB already mixes info across N before PMA pools it;
                       for true per-sequence outputs we instead expose the
                       ISAB features, see `encode_sequences`)
        """
        H = self.isab(X, key_padding_mask=key_padding_mask)  # (B, N, dim_hidden)
        pooled, pma_attn = self.pma(H, key_padding_mask=key_padding_mask)
        pooled = self.sab(pooled)  # (B, num_seeds, dim_hidden)
        pooled = self.out_proj(pooled)
        return pooled, pma_attn

    def encode_sequences(self, X, key_padding_mask=None):
        """Return per-sequence contextualized features after ISAB (before
        pooling), used by the Weighted Set Transformer to apply abundance
        weights at the sequence level rather than only at the seed level."""
        return self.isab(X, key_padding_mask=key_padding_mask)  # (B, N, dim_hidden)


class WeightedSetTransformer(nn.Module):
    """
    Abundance-Aware Set Transformer (Section 3.3, "Ours").

    Unique sequence embeddings are passed through ISAB *once* (no
    repetition), producing per-sequence contextual outputs o_i. Abundance is
    then folded in as a soft weighting over those outputs:

        z_S = sum_i alpha_i * o_i,   alpha_i = a_i / sum_j a_j

    followed by a SAB refinement step, matching Figure 1(b)'s
    ISAB -> PMA -> SAB flow (here the abundance-weighted sum plays the role
    of PMA's pooling, using abundance instead of learned attention weights
    to combine sequences into one vector, then SAB/refinement is applied).
    """

    def __init__(self, dim_in: int = 768, dim_hidden: int = 256, num_heads: int = 4,
                 num_inds: int = 32, ln: bool = True):
        super().__init__()
        self.isab = ISAB(dim_in, dim_hidden, num_heads, num_inds, ln=ln)
        # Refine the single abundance-pooled vector; treat it as a length-1 "set".
        self.sab_refine = SAB(dim_hidden, dim_hidden, num_heads, ln=ln)
        self.out_proj = nn.Linear(dim_hidden, dim_in)

    def forward(
            self,
            embeddings: torch.Tensor,
            abundances: torch.Tensor,
            mask: Optional[torch.Tensor] = None,
    ):
        """
        embeddings: (B, N, D_in) unique sequence embeddings
        abundances: (B, N) raw non-negative abundance values
        mask: (B, N) bool, True = valid
        """
        if mask is None:
            mask = torch.ones(embeddings.shape[:2], dtype=torch.bool, device=embeddings.device)
        key_padding_mask = ~mask

        # Contextualize sequences once (no repetition).
        O = self.isab(embeddings, key_padding_mask=key_padding_mask)  # (B, N, dim_hidden)

        # Abundance-normalized soft weights.
        a = abundances.masked_fill(~mask, 0.0)
        alpha = a / a.sum(dim=1, keepdim=True).clamp(min=1e-8)  # (B, N)

        z = (O * alpha.unsqueeze(-1)).sum(dim=1, keepdim=True)  # (B, 1, dim_hidden)
        z = self.sab_refine(z)  # (B, 1, dim_hidden)
        z = self.out_proj(z).squeeze(1)  # (B, dim_in)
        return z



