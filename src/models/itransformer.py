"""iTransformer — faithful implementation of Liu et al. (2024).

Key idea: transpose the input so attention operates over the *variate* axis
(N tokens) instead of the time axis. Each variate token encodes its entire
look-back window, enabling multivariate correlation learning.

Pipeline:
    1. Transpose:              (B, T, N) → (B, N, T)
    2. Variate Embedding:      (B, N, T) → (B, N, D)  via MLP
    3. L iTransformer blocks:  variate-wise MHSA + per-variate FFN
    4. Output projection:      (B, N, D) → (B, N, S)
    5. Transpose:              (B, N, S) → (B, S, N)
"""

import torch
import torch.nn as nn


class VariateEmbedding(nn.Module):
    """Project each variate's look-back window (T) into model dimension D."""

    def __init__(self, seq_len: int, d_model: int, dropout: float = 0.1):
        super().__init__()
        self.projection = nn.Sequential(
            nn.Linear(seq_len, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
        )
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, N, T) → (B, N, D)
        return self.norm(self.projection(x))


class FeedForward(nn.Module):
    """Position-wise FFN applied independently to each variate token."""

    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


class iTransformerBlock(nn.Module):
    """Single iTransformer block: MHSA over variates + per-variate FFN."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.norm_attn = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(
            embed_dim=d_model, num_heads=n_heads, dropout=dropout, batch_first=True
        )
        self.attn_drop = nn.Dropout(dropout)
        self.ffn = FeedForward(d_model, d_ff, dropout)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        # h: (B, N, D)
        residual = h
        h_norm = self.norm_attn(h)
        attn_out, _ = self.attn(h_norm, h_norm, h_norm)
        h = residual + self.attn_drop(attn_out)
        return self.ffn(h)


class iTransformer(nn.Module):
    """
    iTransformer for multivariate time-series forecasting.

    Args:
        seq_len    (T) : look-back window length
        pred_len   (S) : forecast horizon
        n_variates (N) : number of input variates
        d_model    (D) : token embedding dimension
        n_heads       : number of attention heads
        n_layers   (L) : number of iTransformer blocks
        d_ff          : feed-forward inner dimension
        dropout       : dropout rate
    """

    def __init__(
        self,
        seq_len: int,
        pred_len: int,
        n_variates: int,
        d_model: int = 256,
        n_heads: int = 8,
        n_layers: int = 3,
        d_ff: int = 512,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.embedding = VariateEmbedding(seq_len, d_model, dropout)
        self.blocks = nn.ModuleList(
            [iTransformerBlock(d_model, n_heads, d_ff, dropout) for _ in range(n_layers)]
        )
        self.out_norm = nn.LayerNorm(d_model)
        self.proj = nn.Linear(d_model, pred_len)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x : (B, T, N)
        Returns:
            out : (B, S, N)
        """
        h = x.permute(0, 2, 1)        # (B, N, T)
        h = self.embedding(h)          # (B, N, D)
        for block in self.blocks:
            h = block(h)
        h = self.out_norm(h)           # (B, N, D)
        out = self.proj(h)             # (B, N, S)
        return out.permute(0, 2, 1)    # (B, S, N)
