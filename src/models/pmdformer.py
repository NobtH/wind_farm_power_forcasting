"""PMDformer — Patch Mean Decomposition Transformer.

Architecture overview:
    Step 1 — Patch + Mean Decomposition + Embedding:
        Divide each variate into non-overlapping patches.
        Subtract patch mean (residual = shape).  Embed residual → d-dim tokens.
    Step 2 — Proximal Variable Attention (PVA):
        Apply MHSA only on the LAST patch token across all C variates.
        Captures cross-variate correlations at O(C²) instead of O(C²N).
    Step 3 — Trend Restoration Attention (TRA):
        Per-variate temporal attention where:
          Q, K from shape embeddings only.
          V from shape + patch means (trend restored).
    Step 4 — Output projection:
        (patches + means) → flatten → pred_len per variate.
"""

import math
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class PVA(nn.Module):
    """
    Proximal Variable Attention.

    Applies MHSA only on the last patch token across all C variates,
    enabling cross-variate correlation at low cost.
    """

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(
            embed_dim=d_model, num_heads=n_heads, dropout=dropout, batch_first=True
        )
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 4, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, p_last: torch.Tensor) -> torch.Tensor:
        """
        Args:
            p_last : (B, C, d) — last-patch tokens for all C variates
        Returns:
            (B, C, d)
        """
        h, _ = self.attn(p_last, p_last, p_last)
        p_last = self.norm1(h + p_last)
        p_last = self.norm2(self.ffn(p_last) + p_last)
        return p_last


class TRA(nn.Module):
    """
    Trend Restoration Attention.

    Per-variate temporal attention where Q and K come from shape (residual)
    embeddings only, while V includes the patch means (trend). This helps the
    model route temporal trends through the value pathway.
    """

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        assert d_model % n_heads == 0

        self.W_Q = nn.Linear(d_model, d_model)
        self.W_K = nn.Linear(d_model, d_model)
        self.W_V = nn.Linear(d_model, d_model)
        self.proj_out = nn.Linear(d_model, d_model)
        self.attn_drop = nn.Dropout(dropout)
        self.mean_proj = nn.Linear(1, d_model, bias=False)

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 4, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, tokens: torch.Tensor, means: torch.Tensor) -> torch.Tensor:
        """
        Args:
            tokens : (B, C, N, d)  — shape embeddings per variate per patch
            means  : (B, C, N, 1)  — patch means
        Returns:
            (B, C, N, d)
        """
        B, C, N, d = tokens.shape
        x = tokens.reshape(B * C, N, d)
        m = means.reshape(B * C, N, 1)

        Q = self.W_Q(x)
        K = self.W_K(x)
        V = self.W_V(x) + self.mean_proj(m)  # trend restored

        def split_heads(t):
            return t.view(B * C, N, self.n_heads, self.head_dim).transpose(1, 2)

        Q, K, V = split_heads(Q), split_heads(K), split_heads(V)
        scale = math.sqrt(self.head_dim)
        scores = torch.matmul(Q, K.transpose(-1, -2)) / scale
        attn = self.attn_drop(torch.softmax(scores, dim=-1))
        out = torch.matmul(attn, V)
        out = out.transpose(1, 2).contiguous().view(B * C, N, d)
        out = self.proj_out(out)

        x = self.norm1(out + x)
        x = self.norm2(self.ffn(x) + x)
        return x.view(B, C, N, d)


class PMDformer(nn.Module):
    """
    PMDformer for multivariate time-series forecasting.

    Args:
        seq_len    : look-back window length
        pred_len   : forecast horizon
        n_variates : number of input variates (C)
        patch_len  : patch / segment length (S)
        d_model    : embedding dimension (d)
        n_heads    : number of attention heads
        n_tra      : number of stacked TRA layers
        dropout    : dropout rate
    """

    def __init__(
        self,
        seq_len: int,
        pred_len: int,
        n_variates: int,
        patch_len: int = 24,
        d_model: int = 128,
        n_heads: int = 8,
        n_tra: int = 2,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.n_variates = n_variates
        self.patch_len = patch_len
        self.d_model = d_model

        self.n_patches = math.ceil(seq_len / patch_len)
        self.pad_len = self.n_patches * patch_len - seq_len

        self.patch_embed = nn.Linear(patch_len, d_model)
        self.pos_embed = nn.Parameter(
            torch.randn(1, 1, self.n_patches, d_model) * 0.02
        )
        self.pva = PVA(d_model, n_heads, dropout)
        self.tra_layers = nn.ModuleList(
            [TRA(d_model, n_heads, dropout) for _ in range(n_tra)]
        )
        self.out_proj = nn.Linear(self.n_patches * d_model, pred_len)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x : (B, T, C)
        Returns:
            out : (B, pred_len, C)
        """
        B, T, C = x.shape
        h = x.permute(0, 2, 1)  # (B, C, T)

        # Step 1: Patch + Mean Decomposition
        if self.pad_len > 0:
            h = F.pad(h, (self.pad_len, 0))
        h = h.reshape(B, C, self.n_patches, self.patch_len)

        means = h.mean(dim=-1, keepdim=True)   # (B, C, N, 1)
        residual = h - means                   # (B, C, N, S)

        tokens = self.patch_embed(residual) + self.pos_embed  # (B, C, N, d)

        # Step 2: PVA on last patch
        last_token = tokens[:, :, -1, :]          # (B, C, d)
        tokens[:, :, -1, :] = self.pva(last_token)

        # Step 3: TRA layers
        for tra in self.tra_layers:
            tokens = tra(tokens, means)

        # Step 4: Output projection  (paper: add back means before proj)
        tokens = tokens + means                          # (B, C, N, d) broadcast
        tokens = tokens.reshape(B, C, self.n_patches * self.d_model)
        out = self.out_proj(tokens)                      # (B, C, pred_len)
        return out.permute(0, 2, 1)                      # (B, pred_len, C)
