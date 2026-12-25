"""Baseline architectures, copied unchanged from the notebooks named above each group.

These are the project's own implementations, not the authors' reference code: TQNet here has
no cycle index for its temporal queries and iTransformer has no instance normalisation.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


# -------------------- notebooks/TQNet.ipynb
class TQ_MHA(nn.Module):
    """
    Temporal Query-Enhanced Multi-Head Attention.

    Key innovation: Q is derived from learnable Temporal Query (TQ) parameters
    with an additive periodic shift, while K and V are projected from the
    actual input data. This combines global learnable priors (TQ) with
    local instance-specific features (K, V).

    Args:
        n_variates : number of variates C (used as sequence-length dimension)
        d_model    : model / embedding dimension
        n_heads    : number of attention heads
        dropout    : dropout rate
    """
    def __init__(self, n_variates: int, d_model: int, n_heads: int, dropout: float = 0.1):
        super().__init__()
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"
        self.n_heads  = n_heads
        self.head_dim = d_model // n_heads
        self.scale    = math.sqrt(self.head_dim)

        # ── Learnable Temporal Query parameters ──────────────────────────────
        # Base query: one vector per variate, shared across the batch
        self.tq_base  = nn.Parameter(torch.randn(1, n_variates, d_model) * 0.02)
        # Cyclic temporal shift: captures periodic seasonal patterns
        self.tq_shift = nn.Parameter(torch.randn(1, n_variates, d_model) * 0.02)

        # ── Projection matrices ───────────────────────────────────────────────
        self.W_Q = nn.Linear(d_model, d_model, bias=False)
        self.W_K = nn.Linear(d_model, d_model, bias=False)
        self.W_V = nn.Linear(d_model, d_model, bias=False)
        self.W_O = nn.Linear(d_model, d_model)

        self.attn_drop = nn.Dropout(dropout)
        self.proj_drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x      : (B, C, d_model)  — per-variate embeddings
        return : (B, C, d_model)
        """
        B, C, D = x.shape
        H, Dh   = self.n_heads, self.head_dim

        # ── Temporal Queries: learnable base + cyclic shift ───────────────────
        # The shift term models periodic temporal variation across variates
        tq = self.tq_base.expand(B, -1, -1) + self.tq_shift.expand(B, -1, -1)

        Q = self.W_Q(tq)  # (B, C, D)  — from TQ
        K = self.W_K(x)   # (B, C, D)  — from input
        V = self.W_V(x)   # (B, C, D)  — from input

        # ── Multi-head split ──────────────────────────────────────────────────
        def split_heads(t):
            return t.view(B, C, H, Dh).transpose(1, 2)   # (B, H, C, Dh)

        Q, K, V = split_heads(Q), split_heads(K), split_heads(V)

        # ── Scaled Dot-Product Attention ──────────────────────────────────────
        attn = (Q @ K.transpose(-2, -1)) / self.scale     # (B, H, C, C)
        attn = torch.softmax(attn, dim=-1)
        attn = self.attn_drop(attn)
        out  = attn @ V                                    # (B, H, C, Dh)

        # ── Merge heads & project ─────────────────────────────────────────────
        out = out.transpose(1, 2).contiguous().view(B, C, D)   # (B, C, D)
        out = self.proj_drop(self.W_O(out))
        return out


class TQNetBlock(nn.Module):
    """
    One TQNet encoder block:
      TQ-MHA (with residual + LN)  →  MLP (with residual + LN)
    """
    def __init__(self, n_variates: int, d_model: int, n_heads: int,
                 mlp_ratio: int = 4, dropout: float = 0.1):
        super().__init__()
        self.norm1  = nn.LayerNorm(d_model)
        self.tqmha  = TQ_MHA(n_variates, d_model, n_heads, dropout)
        self.norm2  = nn.LayerNorm(d_model)
        self.mlp    = nn.Sequential(
            nn.Linear(d_model, d_model * mlp_ratio),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * mlp_ratio, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, C, d_model)"""
        # TQ-MHA with residual
        x = self.norm1(x + self.tqmha(x))
        # MLP with residual
        x = self.norm2(x + self.mlp(x))
        return x


class TQNet(nn.Module):
    """
    TQNet: Temporal Query-Enhanced Network for multivariate time-series forecasting.

    Full pipeline:
        1. Instance Normalization (optional) — handles distributional shift
           per-variate: remove mean & std along the temporal axis

        2. Variate Embedding: transpose to (B, C, T), project T → d_model
           to obtain one d_model-dim token per variate

        3. L × TQNet Block (TQ-MHA + MLP):
           - TQ-MHA: Q from learnable Temporal Queries (+ cyclic shift)
                     K, V from current token representations
                     captures inter-variate correlations with global priors
           - MLP: extracts temporal dependencies within the d_model space
           Both sub-layers use residual connections + LayerNorm

        4. Output Projection: d_model → pred_len per variate
           + De-normalization if Instance Normalization was used

    Args:
        seq_len    : input sequence length T
        pred_len   : forecast horizon H
        n_variates : number of input variates C
        d_model    : hidden dimension
        n_heads    : attention heads in TQ-MHA
        n_layers   : number of stacked TQNet blocks
        mlp_ratio  : FFN expansion ratio
        dropout    : dropout probability
        use_norm   : whether to apply Instance Normalization
    """
    def __init__(
        self,
        seq_len   : int,
        pred_len  : int,
        n_variates: int,
        d_model   : int   = 128,
        n_heads   : int   = 8,
        n_layers  : int   = 2,
        mlp_ratio : int   = 4,
        dropout   : float = 0.1,
        use_norm  : bool  = True,
    ):
        super().__init__()
        self.seq_len   = seq_len
        self.pred_len  = pred_len
        self.n_variates = n_variates
        self.use_norm  = use_norm

        # ── 1. Input projection: T → d_model (per variate) ───────────────────
        self.input_proj = nn.Linear(seq_len, d_model)

        # ── 2. Stack of TQNet blocks ──────────────────────────────────────────
        self.blocks = nn.ModuleList([
            TQNetBlock(n_variates, d_model, n_heads, mlp_ratio, dropout)
            for _ in range(n_layers)
        ])

        # ── 3. Output projection: d_model → pred_len (per variate) ───────────
        self.out_drop = nn.Dropout(dropout)
        self.output_proj = nn.Linear(d_model, pred_len)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x      : (B, T, C)
        return : (B, H, C)
        """
        # ── Step 1: Instance Normalization ────────────────────────────────────
        if self.use_norm:
            # Compute per-variate stats along temporal axis
            means = x.mean(dim=1, keepdim=True)               # (B, 1, C)
            stds  = x.std(dim=1, keepdim=True) + 1e-5
            x = (x - means) / stds

        # ── Step 2: Variate Embedding ─────────────────────────────────────────
        # Transpose: (B, T, C) → (B, C, T), then linear T → d_model
        h = self.input_proj(x.transpose(1, 2))   # (B, C, d_model)

        # ── Step 3: TQNet blocks (TQ-MHA + MLP) ──────────────────────────────
        for block in self.blocks:
            h = block(h)                           # (B, C, d_model)

        # ── Step 4: Output Projection ─────────────────────────────────────────
        h   = self.out_drop(h)
        out = self.output_proj(h)                  # (B, C, pred_len)
        out = out.transpose(1, 2)                  # (B, pred_len, C)

        # ── Step 5: De-Normalization ───────────────────────────────────────────
        if self.use_norm:
            out = out * stds + means               # (B, pred_len, C)

        return out


# -------------------- notebooks/TQNET_future_weather.ipynb
class TQNetFutWeather(nn.Module):
    """
    TQNet with future weather encoder and gated fusion.

    Architecture:
    ─────────────────────────────────────────────────────────────────────
    History branch (TQNet):
        x_hist (B, T, C_all)
        → Instance Norm → transpose → Linear(T → d_model) → (B, C_all, d)
        → L × TQNetBlock
        → Linear(d → H) → transpose → (B, H, C_all)
        → De-normalize

    Future weather branch (per-timestep TQNet):
        x_fut (B, H, C_w)
        → Instance Norm → transpose → Linear(H → d_model) → (B, C_w, d)
        → L_fut × TQNetBlock
        → Linear(d → H) → transpose → (B, H, C_w)
        → Per-timestep MLP: (B, H, C_w) → (B, H, n_targets)

    Gated Fusion (target channels only):
        hist_tgt  = pred_hist[:, :, target_idx]         (B, H, n_tgt)
        fut_tgt   = fut_head output                     (B, H, n_tgt)
        gate      = sigmoid(MLP([hist_tgt, fut_tgt]))   (B, H, n_tgt)
        fused     = gate * hist_tgt + (1-gate) * fut_tgt
    ─────────────────────────────────────────────────────────────────────
    """
    def __init__(
        self,
        seq_len: int,
        pred_len: int,
        n_all_variates: int,
        n_weather: int,
        target_idx: list,
        d_model: int = 128,
        n_heads: int = 8,
        n_layers: int = 2,
        n_layers_fut: int = 1,
        mlp_ratio: int = 4,
        dropout: float = 0.1,
        fusion_hidden: int = 64,
        use_norm: bool = True,
    ):
        super().__init__()
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.n_all_variates = n_all_variates
        self.n_weather = n_weather
        self.n_targets = len(target_idx)
        self.use_norm = use_norm
        self.register_buffer('target_idx', torch.tensor(target_idx, dtype=torch.long))

        # ── History branch (full TQNet) ────────────────────────────────
        self.hist_input_proj = nn.Linear(seq_len, d_model)
        self.hist_blocks = nn.ModuleList([
            TQNetBlock(n_all_variates, d_model, n_heads, mlp_ratio, dropout)
            for _ in range(n_layers)
        ])
        self.hist_out_drop = nn.Dropout(dropout)
        self.hist_output_proj = nn.Linear(d_model, pred_len)

        # ── Future weather branch (smaller TQNet, per-timestep output) ─
        self.fut_input_proj = nn.Linear(pred_len, d_model)
        self.fut_blocks = nn.ModuleList([
            TQNetBlock(n_weather, d_model, n_heads, mlp_ratio, dropout)
            for _ in range(n_layers_fut)
        ])
        self.fut_out_drop = nn.Dropout(dropout)
        self.fut_output_proj = nn.Linear(d_model, pred_len)

        # Per-timestep projection: (B, H, C_w) → (B, H, n_targets)
        self.fut_head = nn.Sequential(
            nn.LayerNorm(n_weather),
            nn.Linear(n_weather, fusion_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(fusion_hidden, self.n_targets),
        )

        # ── Gated Fusion ──────────────────────────────────────────────
        self.gate = nn.Sequential(
            nn.Linear(self.n_targets * 2, fusion_hidden),
            nn.ReLU(),
            nn.Linear(fusion_hidden, self.n_targets),
            nn.Sigmoid(),
        )

    def forward(self, x_hist: torch.Tensor, x_fut: torch.Tensor) -> torch.Tensor:
        """
        x_hist: (B, T, C_all)   — history of all variates
        x_fut:  (B, H, C_w)     — future weather (oracle)
        Returns: (B, H, C_all)
        """
        # ── History branch ─────────────────────────────────────────────
        if self.use_norm:
            h_means = x_hist.mean(dim=1, keepdim=True)
            h_stds = x_hist.std(dim=1, keepdim=True) + 1e-5
            x_hist_n = (x_hist - h_means) / h_stds
        else:
            x_hist_n = x_hist

        h = self.hist_input_proj(x_hist_n.transpose(1, 2))  # (B, C_all, d)
        for block in self.hist_blocks:
            h = block(h)
        h = self.hist_out_drop(h)
        pred_hist = self.hist_output_proj(h).transpose(1, 2)  # (B, H, C_all)

        if self.use_norm:
            pred_hist = pred_hist * h_stds + h_means

        # ── Future weather branch (per-timestep) ──────────────────────
        if self.use_norm:
            f_means = x_fut.mean(dim=1, keepdim=True)
            f_stds = x_fut.std(dim=1, keepdim=True) + 1e-5
            x_fut_n = (x_fut - f_means) / f_stds
        else:
            x_fut_n = x_fut

        f = self.fut_input_proj(x_fut_n.transpose(1, 2))  # (B, C_w, d)
        for block in self.fut_blocks:
            f = block(f)
        f = self.fut_out_drop(f)
        fut_decoded = self.fut_output_proj(f).transpose(1, 2)  # (B, H, C_w)

        if self.use_norm:
            fut_decoded = fut_decoded * f_stds + f_means

        # Per-timestep: (B, H, C_w) → (B, H, n_targets)
        fut_proj = self.fut_head(fut_decoded)

        # ── Gated Fusion (target channels only) ───────────────────────
        pred_hist_tgt = pred_hist[:, :, self.target_idx]           # (B, H, n_tgt)
        gate_input = torch.cat([pred_hist_tgt, fut_proj], dim=-1)  # (B, H, 2*n_tgt)
        g = self.gate(gate_input)                                   # (B, H, n_tgt)

        pred_tgt_fused = g * pred_hist_tgt + (1 - g) * fut_proj

        pred_final = pred_hist.clone()
        pred_final[:, :, self.target_idx] = pred_tgt_fused
        return pred_final


# -------------------- notebooks/Timebase.ipynb
class TimeBase(nn.Module):
    """
    TimeBase: segment-level basis-extraction forecasting model.

    Pipeline (per variate, channel-independent):
        1. Segment input into N_s non-overlapping patches of length P
        2. Extract R basis vectors via a linear layer  (N_s → R)
        3. Enforce orthogonality among basis vectors (regularisation loss)
        4. Forecast future segments via a second linear layer  (R → N'_s)
        5. Flatten & truncate to pred_len

    Args:
        seq_len    (T) : look-back window length
        pred_len   (S) : forecast horizon
        n_variates (N) : number of input variates (channel-independent)
        seg_len    (P) : segment / patch length
        n_basis    (R) : number of basis components  (R ≪ min(N_s, P))
    """

    def __init__(
        self,
        seq_len:    int,
        pred_len:   int,
        n_variates: int,
        seg_len:    int = 24,
        n_basis:    int = 8,
    ):
        super().__init__()
        self.seq_len    = seq_len
        self.pred_len   = pred_len
        self.n_variates = n_variates
        self.seg_len    = seg_len
        self.n_basis    = n_basis

        # Number of input / output segments
        self.n_seg_in  = math.ceil(seq_len / seg_len)      # N_s
        self.n_seg_out = math.ceil(pred_len / seg_len)      # N'_s

        # Pad input length so it divides evenly by seg_len
        self.pad_in  = self.n_seg_in * seg_len - seq_len
        self.pad_out = self.n_seg_out * seg_len - pred_len

        # ── Two tiny linear layers ──────────────────────────────────────
        # Basis extraction:   (N_s → R)   applied over the segment-count axis
        self.basis_extract = nn.Linear(self.n_seg_in, n_basis, bias=False)

        # Segment forecasting: (R → N'_s) applied over the basis axis
        self.segment_forecast = nn.Linear(n_basis, self.n_seg_out, bias=False)

        # Cache identity for orth loss  (R×R on same device as model)
        self.register_buffer('_eye', torch.eye(n_basis))

    # ── Orthogonal regularisation loss ──────────────────────────────────
    def orthogonal_loss(self, x_basis: torch.Tensor) -> torch.Tensor:
        """
        x_basis: (B, N, R, P)
        Returns scalar: ‖X_basis · X_basis^T − I_R‖_F²  averaged over B*N
        """
        # (B, N, R, P) @ (B, N, P, R) → (B, N, R, R)
        gram = torch.matmul(x_basis, x_basis.transpose(-1, -2))
        # Normalise by P so magnitude is independent of segment length
        gram = gram / x_basis.size(-1)
        loss = ((gram - self._eye) ** 2).mean()
        return loss

    def forward(self, x: torch.Tensor):
        """
        x:      (B, T, N)
        return: pred (B, S, N),  orth_loss (scalar tensor)
        """
        B, T, N = x.shape

        # ── Step 0: Channel independence — work per-variate ────────────
        # Transpose → (B, N, T)
        h = x.permute(0, 2, 1)

        # ── Step 1: Segment ────────────────────────────────────────────
        # Pad if T is not divisible by seg_len.
        # Theo bài báo: lấp đầy phân đoạn cuối bằng giá trị từ X_{N-1}
        # (phân đoạn hoàn chỉnh ngay trước), thay vì điền số 0.
        if self.pad_in > 0:
            remainder = self.seq_len % self.seg_len     # số timestep thực có ở seg cuối
            if self.n_seg_in >= 2:
                # X_{N-1}: seg ngay trước seg cuối chưa đủ độ dài
                prev_seg = h[:, :, -(remainder + self.seg_len):-remainder]  # (B, N, P)
                fill = prev_seg[:, :, :self.pad_in]                         # (B, N, pad_in)
            else:
                # Edge case: chỉ có 1 seg → lặp lại phần đầu
                fill = h[:, :, :self.pad_in]
            h = torch.cat([h, fill], dim=-1)            # right-pad → (B, N, n_seg_in * P)
        # (B, N, n_seg_in * P) → (B, N, N_s, P)
        h = h.reshape(B, N, self.n_seg_in, self.seg_len)

        # ── Step 2: Basis extraction  (N_s → R) ───────────────────────
        # Linear operates on last dim, so permute segment axis to last
        # (B, N, N_s, P) → (B, N, P, N_s)
        h = h.permute(0, 1, 3, 2)
        # (B, N, P, N_s) @ W^T → (B, N, P, R)
        x_basis = self.basis_extract(h)
        # → (B, N, R, P)
        x_basis = x_basis.permute(0, 1, 3, 2)

        # ── Step 3: Orthogonal loss ────────────────────────────────────
        orth_loss = self.orthogonal_loss(x_basis)

        # ── Step 4: Segment forecasting  (R → N'_s) ───────────────────
        # (B, N, R, P) → (B, N, P, R)
        h = x_basis.permute(0, 1, 3, 2)
        # (B, N, P, R) @ W2^T → (B, N, P, N'_s)
        h = self.segment_forecast(h)
        # → (B, N, N'_s, P)
        h = h.permute(0, 1, 3, 2)

        # ── Step 5: Flatten → (B, N, N'_s * P) & truncate ─────────────
        h = h.reshape(B, N, self.n_seg_out * self.seg_len)
        if self.pad_out > 0:
            h = h[:, :, :self.pred_len]               # truncate padding

        # → (B, S, N)
        pred = h.permute(0, 2, 1)
        return pred, orth_loss


# -------------------- notebooks/Timebase_future_weather.ipynb
class TimeBaseBranch(nn.Module):
    """
    Một nhánh TimeBase (segment → basis extraction → segment forecast).
    Dùng lại cho cả history branch và future weather branch.
    """
    def __init__(self, input_len: int, output_len: int, n_variates: int,
                 seg_len: int = 6, n_basis: int = 8):
        super().__init__()
        self.input_len   = input_len
        self.output_len  = output_len
        self.n_variates  = n_variates
        self.seg_len     = seg_len
        self.n_basis     = n_basis

        self.n_seg_in  = math.ceil(input_len / seg_len)
        self.n_seg_out = math.ceil(output_len / seg_len)
        self.pad_in    = self.n_seg_in * seg_len - input_len
        self.pad_out   = self.n_seg_out * seg_len - output_len

        self.basis_extract    = nn.Linear(self.n_seg_in, n_basis, bias=False)
        self.segment_forecast = nn.Linear(n_basis, self.n_seg_out, bias=False)
        self.register_buffer('_eye', torch.eye(n_basis))

    def orthogonal_loss(self, x_basis):
        gram = torch.matmul(x_basis, x_basis.transpose(-1, -2))
        gram = gram / x_basis.size(-1)
        return ((gram - self._eye) ** 2).mean()

    def forward(self, x):
        """
        x: (B, L, N) — L = input_len
        Returns: pred (B, output_len, N), orth_loss (scalar)
        """
        B, L, N = x.shape
        h = x.permute(0, 2, 1)  # (B, N, L)

        # Pad
        if self.pad_in > 0:
            remainder = self.input_len % self.seg_len
            if self.n_seg_in >= 2 and remainder > 0:
                prev_seg = h[:, :, -(remainder + self.seg_len):-remainder]
                fill = prev_seg[:, :, :self.pad_in]
            else:
                fill = h[:, :, :self.pad_in]
            h = torch.cat([h, fill], dim=-1)

        h = h.reshape(B, N, self.n_seg_in, self.seg_len)
        h = h.permute(0, 1, 3, 2)              # (B, N, P, N_s)
        x_basis = self.basis_extract(h)         # (B, N, P, R)
        x_basis = x_basis.permute(0, 1, 3, 2)  # (B, N, R, P)

        orth_loss = self.orthogonal_loss(x_basis)

        h = x_basis.permute(0, 1, 3, 2)        # (B, N, P, R)
        h = self.segment_forecast(h)            # (B, N, P, N'_s)
        h = h.permute(0, 1, 3, 2)              # (B, N, N'_s, P)

        h = h.reshape(B, N, self.n_seg_out * self.seg_len)
        if self.pad_out > 0:
            h = h[:, :, :self.output_len]

        pred = h.permute(0, 2, 1)              # (B, output_len, N)
        return pred, orth_loss


class TimeBaseFutWeather(nn.Module):
    """
    TimeBase + Future Weather: hai nhánh TimeBase + Gated Fusion.

    ── History branch ──
        x_hist (B, seq_len, N_all) → TimeBaseBranch → pred_hist (B, pred_len, N_all)

    ── Future weather branch ──
        x_fut  (B, pred_len, N_weather) → TimeBaseBranch (identity: in=out=pred_len)
                                        → fut_embed (B, pred_len, N_weather)

    ── Gated Fusion (chỉ cho target channels) ──
        gate = σ(W_g · [pred_hist_tgt; fut_proj] + b_g)
        pred_tgt = gate ⊙ pred_hist_tgt + (1-gate) ⊙ fut_proj

    Args:
        seq_len, pred_len, n_all_variates, n_weather, target_idx,
        seg_len, n_basis, fusion_hidden
    """

    def __init__(
        self,
        seq_len:         int,
        pred_len:        int,
        n_all_variates:  int,
        n_weather:       int,
        target_idx:      list,
        seg_len:         int = 6,
        n_basis:         int = 8,
        fusion_hidden:   int = 64,
    ):
        super().__init__()
        self.seq_len        = seq_len
        self.pred_len       = pred_len
        self.n_all_variates = n_all_variates
        self.n_weather      = n_weather
        self.n_targets      = len(target_idx)
        self.register_buffer('target_idx', torch.tensor(target_idx, dtype=torch.long))

        # ── History branch (seq_len → pred_len, N_all variates) ────────
        self.hist_branch = TimeBaseBranch(
            input_len=seq_len, output_len=pred_len,
            n_variates=n_all_variates, seg_len=seg_len, n_basis=n_basis
        )

        # ── Future weather branch (pred_len → pred_len, N_weather variates) ──
        # Dùng TimeBase branch với input=output=pred_len
        # Để n_seg_in hợp lệ, đảm bảo pred_len >= n_basis * seg_len
        fut_n_basis = min(n_basis, max(1, math.ceil(pred_len / seg_len)))
        self.fut_branch = TimeBaseBranch(
            input_len=pred_len, output_len=pred_len,
            n_variates=n_weather, seg_len=seg_len, n_basis=fut_n_basis
        )

        # ── Gated Fusion ──────────────────────────────────────────────
        # Project future weather embedding → target dimension
        self.fut_proj = nn.Sequential(
            nn.Linear(n_weather, fusion_hidden),
            nn.ReLU(),
            nn.Linear(fusion_hidden, self.n_targets),
        )

        # Gate: input = [pred_hist_tgt (n_targets), fut_proj (n_targets)]
        self.gate = nn.Sequential(
            nn.Linear(self.n_targets * 2, self.n_targets),
            nn.Sigmoid(),
        )

    def forward(self, x_hist, x_fut):
        """
        x_hist: (B, seq_len, N_all)
        x_fut:  (B, pred_len, N_weather)
        Returns: pred (B, pred_len, N_all), orth_loss (scalar)
        """
        # ── History branch ─────────────────────────────────────────────
        pred_hist, orth_hist = self.hist_branch(x_hist)  # (B, S, N_all)

        # ── Future branch ──────────────────────────────────────────────
        fut_embed, orth_fut = self.fut_branch(x_fut)     # (B, S, N_weather)
        orth_loss = orth_hist + orth_fut

        # ── Gated Fusion (target channels only) ───────────────────────
        # pred_hist[:, :, target_idx] → (B, S, n_targets)
        pred_hist_tgt = pred_hist[:, :, self.target_idx]  # (B, S, n_targets)

        # Project future weather → target space
        fut_proj = self.fut_proj(fut_embed)               # (B, S, n_targets)

        # Gate
        gate_input = torch.cat([pred_hist_tgt, fut_proj], dim=-1)  # (B, S, 2*n_targets)
        g = self.gate(gate_input)                                   # (B, S, n_targets)

        # Fused prediction for target channels
        pred_tgt_fused = g * pred_hist_tgt + (1 - g) * fut_proj    # (B, S, n_targets)

        # Assemble final output: replace target channels in pred_hist
        pred_final = pred_hist.clone()
        pred_final[:, :, self.target_idx] = pred_tgt_fused

        return pred_final, orth_loss


# -------------------- notebooks/iTransformer.ipynb
class VariateEmbedding(nn.Module):
    """
    Project each variate's look-back window (length T) into model dimension D.
    This is the MLP embedding that replaces positional encoding.
    No positional encoding needed: temporal ordering is captured by neuron patterns.
    """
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
        # x: (B, N, T)  →  out: (B, N, D)
        return self.norm(self.projection(x))


class FeedForward(nn.Module):
    """
    Position-wise FFN applied independently to each variate token.
    Learns temporal patterns (amplitude, periodicity, frequency) per variate.
    """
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
    """
    Single iTransformer block.
    Self-attention runs over the VARIATE dimension (N), not the time dimension.
    """
    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.norm_attn = nn.LayerNorm(d_model)
        self.attn      = nn.MultiheadAttention(
            embed_dim=d_model, num_heads=n_heads,
            dropout=dropout, batch_first=True
        )
        self.attn_drop = nn.Dropout(dropout)
        self.ffn       = FeedForward(d_model, d_ff, dropout)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        # h: (B, N, D) — N variate tokens
        residual = h
        h_norm   = self.norm_attn(h)                         # Layer-norm per variate
        attn_out, _ = self.attn(h_norm, h_norm, h_norm)     # Variate-wise attention
        h = residual + self.attn_drop(attn_out)              # Residual
        h = self.ffn(h)                                      # FFN per variate
        return h


class iTransformer(nn.Module):
    """
    iTransformer for multivariate time-series forecasting.

    Args:
        seq_len   (T): look-back window length
        pred_len  (S): forecast horizon
        n_variates(N): number of input variates (features)
        d_model   (D): token embedding dimension
        n_heads      : number of attention heads
        n_layers  (L): number of iTransformer blocks
        d_ff         : feed-forward inner dimension
        dropout      : dropout rate
    """
    def __init__(
        self,
        seq_len:    int,
        pred_len:   int,
        n_variates: int,
        d_model:    int = 256,
        n_heads:    int = 8,
        n_layers:   int = 3,
        d_ff:       int = 512,
        dropout:    float = 0.1,
    ):
        super().__init__()
        self.seq_len    = seq_len
        self.pred_len   = pred_len
        self.n_variates = n_variates

        # Step 2: Variate Embedding  T → D
        self.embedding = VariateEmbedding(seq_len, d_model, dropout)

        # Step 3: L iTransformer blocks
        self.blocks = nn.ModuleList([
            iTransformerBlock(d_model, n_heads, d_ff, dropout)
            for _ in range(n_layers)
        ])

        self.out_norm = nn.LayerNorm(d_model)

        # Step 4: Output projection  D → S
        self.proj = nn.Linear(d_model, pred_len)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x:     (B, T, N)  — T timesteps, N variates
        return (B, S, N)  — S forecast steps, N variates
        """
        # Step 1: Transpose → (B, N, T)
        h = x.permute(0, 2, 1)

        # Step 2: Variate embedding → (B, N, D)
        h = self.embedding(h)

        # Step 3: iTransformer blocks
        for block in self.blocks:
            h = block(h)

        h = self.out_norm(h)                  # (B, N, D)

        # Step 4: Output projection → (B, N, S)
        out = self.proj(h)

        # Step 5: Transpose → (B, S, N)
        return out.permute(0, 2, 1)


# -------------------- notebooks/iTransformer_future_weather.ipynb
class iTransformerFutWeather(nn.Module):
    """
    iTransformer with future weather encoder and gated fusion.

    History branch:  x_hist (B, T, N_all) → iTransformer → pred_hist (B, S, N_all)
    Future branch:   x_fut  (B, S, N_w)   → iTransformer → fut_embed (B, S, N_w)
    Gated Fusion on target channels only.
    """
    def __init__(self, seq_len, pred_len, n_all_variates, n_weather, target_idx,
                 d_model=256, n_heads=8, n_layers=3, d_ff=512,
                 dropout=0.1, fusion_hidden=64):
        super().__init__()
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.n_all_variates = n_all_variates
        self.n_weather = n_weather
        self.n_targets = len(target_idx)
        self.register_buffer('target_idx', torch.tensor(target_idx, dtype=torch.long))

        # ── History branch ─────────────────────────────────────────────
        self.hist_embed = VariateEmbedding(seq_len, d_model, dropout)
        self.hist_blocks = nn.ModuleList([
            iTransformerBlock(d_model, n_heads, d_ff, dropout) for _ in range(n_layers)
        ])
        self.hist_norm = nn.LayerNorm(d_model)
        self.hist_proj = nn.Linear(d_model, pred_len)

        # ── Future weather branch ──────────────────────────────────────
        fut_n_layers = max(1, n_layers - 1)
        self.fut_embed = VariateEmbedding(pred_len, d_model, dropout)
        self.fut_blocks = nn.ModuleList([
            iTransformerBlock(d_model, n_heads, d_ff, dropout) for _ in range(fut_n_layers)
        ])
        self.fut_norm = nn.LayerNorm(d_model)
        self.fut_out_proj = nn.Linear(d_model, pred_len)

        # ── Gated Fusion ──────────────────────────────────────────────
        self.fut_to_target = nn.Sequential(
            nn.Linear(n_weather, fusion_hidden), nn.ReLU(),
            nn.Linear(fusion_hidden, self.n_targets),
        )
        self.gate = nn.Sequential(
            nn.Linear(self.n_targets * 2, self.n_targets), nn.Sigmoid(),
        )

    def forward(self, x_hist, x_fut):
        """
        x_hist: (B, T, N_all)
        x_fut:  (B, S, N_weather)
        Returns: pred (B, S, N_all)
        """
        # ── History branch ─────────────────────────────────────────────
        h = x_hist.permute(0, 2, 1)           # (B, N_all, T)
        h = self.hist_embed(h)                 # (B, N_all, D)
        for blk in self.hist_blocks:
            h = blk(h)
        h = self.hist_norm(h)
        pred_hist = self.hist_proj(h).permute(0, 2, 1)  # (B, S, N_all)

        # ── Future weather branch ──────────────────────────────────────
        f = x_fut.permute(0, 2, 1)            # (B, N_w, S)
        f = self.fut_embed(f)                  # (B, N_w, D)
        for blk in self.fut_blocks:
            f = blk(f)
        f = self.fut_norm(f)
        fut_embed = self.fut_out_proj(f).permute(0, 2, 1)  # (B, S, N_w)

        # ── Gated Fusion (target channels only) ───────────────────────
        pred_hist_tgt = pred_hist[:, :, self.target_idx]    # (B, S, n_targets)
        fut_proj = self.fut_to_target(fut_embed)            # (B, S, n_targets)

        gate_input = torch.cat([pred_hist_tgt, fut_proj], dim=-1)
        g = self.gate(gate_input)

        pred_tgt_fused = g * pred_hist_tgt + (1 - g) * fut_proj

        pred_final = pred_hist.clone()
        pred_final[:, :, self.target_idx] = pred_tgt_fused
        return pred_final


# -------------------- notebooks/PDMformer.ipynb
class PVA(nn.Module):
    """
    Proximal Variable Attention.
    Applies MHSA only on the LAST patch token across all C variates,
    capturing cross-variate correlations at O(C²) instead of O(C²N).
    """
    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn  = nn.MultiheadAttention(
            embed_dim=d_model, num_heads=n_heads,
            dropout=dropout, batch_first=True
        )
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn   = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 4, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, p_last: torch.Tensor) -> torch.Tensor:
        """
        p_last: (B, C, d)  — last-patch tokens for all C variates
        return: (B, C, d)
        """
        # MHSA + residual + LN
        h, _ = self.attn(p_last, p_last, p_last)
        p_last = self.norm1(h + p_last)
        # FFN + residual + LN
        p_last = self.norm2(self.ffn(p_last) + p_last)
        return p_last


class TRA(nn.Module):
    """
    Trend Restoration Attention.
    Per-variate temporal attention where:
      - Q, K are computed from shape (residual) embeddings only
      - V is computed from shape embeddings + patch means (trend restored)
    """
    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1):
        super().__init__()
        self.n_heads  = n_heads
        self.head_dim = d_model // n_heads
        assert d_model % n_heads == 0

        self.W_Q = nn.Linear(d_model, d_model)
        self.W_K = nn.Linear(d_model, d_model)
        self.W_V = nn.Linear(d_model, d_model)
        self.proj_out = nn.Linear(d_model, d_model)
        self.attn_drop = nn.Dropout(dropout)

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn   = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 4, d_model),
            nn.Dropout(dropout),
        )

        # Linear to project scalar mean → d_model for adding to V
        self.mean_proj = nn.Linear(1, d_model, bias=False)

    def forward(self, tokens: torch.Tensor, means: torch.Tensor) -> torch.Tensor:
        """
        tokens: (B, C, N, d)  — shape embeddings per variate per patch
        means : (B, C, N, 1)  — patch means
        return: (B, C, N, d)
        """
        B, C, N, d = tokens.shape

        # Flatten B*C for parallel per-variate processing
        x = tokens.reshape(B * C, N, d)            # (B*C, N, d)
        m = means.reshape(B * C, N, 1)              # (B*C, N, 1)

        # Q, K from shape only;  V from shape + trend
        Q = self.W_Q(x)                             # (B*C, N, d)
        K = self.W_K(x)
        V = self.W_V(x) + self.mean_proj(m)         # trend restored

        # Multi-head split
        def split_heads(t):
            return t.view(B * C, N, self.n_heads, self.head_dim).transpose(1, 2)
        Q, K, V = split_heads(Q), split_heads(K), split_heads(V)

        # Scaled dot-product attention
        scale = math.sqrt(self.head_dim)
        scores = torch.matmul(Q, K.transpose(-1, -2)) / scale   # (B*C, h, N, N)
        attn = self.attn_drop(torch.softmax(scores, dim=-1))
        out = torch.matmul(attn, V)                              # (B*C, h, N, hd)

        # Merge heads
        out = out.transpose(1, 2).contiguous().view(B * C, N, d)
        out = self.proj_out(out)

        # Residual + LN
        x = self.norm1(out + x)
        # FFN + residual + LN
        x = self.norm2(self.ffn(x) + x)

        return x.view(B, C, N, d)


class PMDformer(nn.Module):
    """
    PMDformer for multivariate time-series forecasting.

    Pipeline:
        1. Patch + Mean Decomposition + Embedding
        2. Proximal Variable Attention  (cross-variate, last patch only)
        3. Trend Restoration Attention  (per-variate, temporal)
        4. Output projection  (flatten patches → pred_len)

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
        seq_len:    int,
        pred_len:   int,
        n_variates: int,
        patch_len:  int = 24,
        d_model:    int = 128,
        n_heads:    int = 8,
        n_tra:      int = 2,
        dropout:    float = 0.1,
    ):
        super().__init__()
        self.seq_len    = seq_len
        self.pred_len   = pred_len
        self.n_variates = n_variates
        self.patch_len  = patch_len
        self.d_model    = d_model

        # Number of input patches
        self.n_patches = math.ceil(seq_len / patch_len)
        self.pad_len   = self.n_patches * patch_len - seq_len

        # ── Step 1: Patch Embedding ─────────────────────────────────────
        self.patch_embed = nn.Linear(patch_len, d_model)
        self.pos_embed   = nn.Parameter(torch.randn(1, 1, self.n_patches, d_model) * 0.02)

        # ── Step 2: PVA ─────────────────────────────────────────────────
        self.pva = PVA(d_model, n_heads, dropout)

        # ── Step 3: TRA stack ───────────────────────────────────────────
        self.tra_layers = nn.ModuleList([
            TRA(d_model, n_heads, dropout)
            for _ in range(n_tra)
        ])

        # ── Step 4: Output projection ──────────────────────────────────
        # Each variate: (N_patches * d_model) → pred_len
        self.out_proj = nn.Linear(self.n_patches * d_model, pred_len)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x:      (B, T, C)
        return: (B, pred_len, C)
        """
        B, T, C = x.shape

        # ── Transpose → (B, C, T) ─────────────────────────────────────
        h = x.permute(0, 2, 1)                         # (B, C, T)

        # ── Step 1: Patch + Mean Decomposition ─────────────────────────
        if self.pad_len > 0:
            h = F.pad(h, (self.pad_len, 0))             # left-pad → (B, C, N*S)

        h = h.reshape(B, C, self.n_patches, self.patch_len)  # (B, C, N, S)

        # Compute per-patch means  μ_j^i
        means = h.mean(dim=-1, keepdim=True)            # (B, C, N, 1)

        # Residual (shape):  r = patch - mean
        residual = h - means                            # (B, C, N, S)

        # Embed residual → d-dim + positional embedding
        tokens = self.patch_embed(residual)              # (B, C, N, d)
        tokens = tokens + self.pos_embed                 # broadcast pos_embed

        # ── Step 2: PVA on last patch ──────────────────────────────────
        last_token = tokens[:, :, -1, :]                 # (B, C, d)
        last_token = self.pva(last_token)                # (B, C, d) — cross-variate
        tokens[:, :, -1, :] = last_token                 # put back (in-place is fine)

        # ── Step 3: TRA layers ─────────────────────────────────────────
        for tra in self.tra_layers:
            tokens = tra(tokens, means)                  # (B, C, N, d)

        # ── Step 4: Output projection ──────────────────────────────────
        # Add back means (broadcast from 1→d via expansion)
        # means: (B,C,N,1) → we need a d-dim version for addition
        # Paper: Ŷ^i = (P^i + μ^i) W_o + b_o
        # We add the scalar mean to each dim of the token
        tokens = tokens + means                          # (B, C, N, d)  broadcast

        # Flatten patches → (B, C, N*d)
        tokens = tokens.reshape(B, C, self.n_patches * self.d_model)

        # Project → (B, C, pred_len)
        out = self.out_proj(tokens)                      # (B, C, pred_len)

        # → (B, pred_len, C)
        return out.permute(0, 2, 1)


# -------------------- notebooks/PDMformer_future_weather.ipynb
class PMDformerFutWeather(nn.Module):
    """
    PMDformer with future weather encoder and gated fusion.

    Architecture:
    ─────────────────────────────────────────────────────────────────────
    History branch (PMDformer):
        x_hist (B, T, C_all)
        → Patch Mean Decomposition → Embed → PVA (last patch) → TRA stack
        → Output proj: (B, C_all, N*d) → (B, C_all, H) → transpose → (B, H, C_all)

    Future weather branch (Patched PMDformer):
        x_fut (B, H, C_w)
        → Patch Mean Decomposition → Embed → PVA (last patch) → TRA stack
        → Flatten → (B, C_w, N_f*d) → Per-timestep MLP → (B, H, n_targets)

    Gated Fusion (target channels only):
        gate = σ(MLP([hist_tgt, fut_tgt]))
        fused = gate * hist_tgt + (1-gate) * fut_tgt
    ─────────────────────────────────────────────────────────────────────
    """
    def __init__(
        self,
        seq_len: int,
        pred_len: int,
        n_all_variates: int,
        n_weather: int,
        target_idx: list,
        patch_len: int = 24,
        d_model: int = 128,
        n_heads: int = 8,
        n_tra: int = 2,
        n_tra_fut: int = 1,
        dropout: float = 0.1,
        fusion_hidden: int = 64,
    ):
        super().__init__()
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.n_all_variates = n_all_variates
        self.n_weather = n_weather
        self.n_targets = len(target_idx)
        self.patch_len = patch_len
        self.d_model = d_model
        self.register_buffer('target_idx', torch.tensor(target_idx, dtype=torch.long))

        # ── History branch ─────────────────────────────────────────────
        self.hist_n_patches = math.ceil(seq_len / patch_len)
        self.hist_pad_len = self.hist_n_patches * patch_len - seq_len

        self.hist_patch_embed = nn.Linear(patch_len, d_model)
        self.hist_pos_embed = nn.Parameter(
            torch.randn(1, 1, self.hist_n_patches, d_model) * 0.02
        )
        self.hist_pva = PVA(d_model, n_heads, dropout)
        self.hist_tra_layers = nn.ModuleList([
            TRA(d_model, n_heads, dropout) for _ in range(n_tra)
        ])
        self.hist_out_proj = nn.Linear(self.hist_n_patches * d_model, pred_len)

        # ── Future weather branch ──────────────────────────────────────
        self.fut_n_patches = math.ceil(pred_len / patch_len)
        self.fut_pad_len = self.fut_n_patches * patch_len - pred_len

        self.fut_patch_embed = nn.Linear(patch_len, d_model)
        self.fut_pos_embed = nn.Parameter(
            torch.randn(1, 1, self.fut_n_patches, d_model) * 0.02
        )
        self.fut_pva = PVA(d_model, n_heads, dropout)
        self.fut_tra_layers = nn.ModuleList([
            TRA(d_model, n_heads, dropout) for _ in range(n_tra_fut)
        ])

        # Future → per-timestep target prediction
        # Flatten patches → pred_len per weather variate, then MLP across weather dims
        self.fut_out_proj = nn.Linear(self.fut_n_patches * d_model, pred_len)
        self.fut_head = nn.Sequential(
            nn.LayerNorm(n_weather),
            nn.Linear(n_weather, fusion_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(fusion_hidden, self.n_targets),
        )

        # ── Gated Fusion ──────────────────────────────────────────────
        self.gate = nn.Sequential(
            nn.Linear(self.n_targets * 2, fusion_hidden),
            nn.ReLU(),
            nn.Linear(fusion_hidden, self.n_targets),
            nn.Sigmoid(),
        )

    def _pmd_encode(self, x, n_patches, pad_len, patch_embed, pos_embed, pva, tra_layers):
        """
        Shared PMD pipeline: patch → mean decompose → embed → PVA → TRA.
        x: (B, C, T)
        Returns: tokens (B, C, N, d), means (B, C, N, 1)
        """
        B, C, T = x.shape

        if pad_len > 0:
            x = F.pad(x, (pad_len, 0))  # left-pad

        x = x.reshape(B, C, n_patches, self.patch_len)  # (B, C, N, S)
        means = x.mean(dim=-1, keepdim=True)              # (B, C, N, 1)
        residual = x - means                               # (B, C, N, S)

        tokens = patch_embed(residual)                     # (B, C, N, d)
        tokens = tokens + pos_embed                        # broadcast

        # PVA on last patch
        last_token = pva(tokens[:, :, -1, :])              # (B, C, d)
        tokens = tokens.clone()
        tokens[:, :, -1, :] = last_token

        # TRA layers
        for tra in tra_layers:
            tokens = tra(tokens, means)                    # (B, C, N, d)

        # Add back means
        tokens = tokens + means                            # broadcast (B, C, N, d)

        return tokens

    def forward(self, x_hist: torch.Tensor, x_fut: torch.Tensor) -> torch.Tensor:
        """
        x_hist: (B, T, C_all)
        x_fut:  (B, H, C_w)
        Returns: (B, H, C_all)
        """
        B = x_hist.size(0)

        # ── History branch ─────────────────────────────────────────────
        h = x_hist.permute(0, 2, 1)  # (B, C_all, T)
        h_tokens = self._pmd_encode(
            h, self.hist_n_patches, self.hist_pad_len,
            self.hist_patch_embed, self.hist_pos_embed,
            self.hist_pva, self.hist_tra_layers
        )  # (B, C_all, N_h, d)

        # Flatten → project → (B, C_all, pred_len) → (B, pred_len, C_all)
        h_flat = h_tokens.reshape(B, self.n_all_variates, self.hist_n_patches * self.d_model)
        pred_hist = self.hist_out_proj(h_flat).permute(0, 2, 1)  # (B, H, C_all)

        # ── Future weather branch ──────────────────────────────────────
        f = x_fut.permute(0, 2, 1)  # (B, C_w, H)
        f_tokens = self._pmd_encode(
            f, self.fut_n_patches, self.fut_pad_len,
            self.fut_patch_embed, self.fut_pos_embed,
            self.fut_pva, self.fut_tra_layers
        )  # (B, C_w, N_f, d)

        # Flatten → project → (B, C_w, pred_len) → (B, pred_len, C_w)
        f_flat = f_tokens.reshape(B, self.n_weather, self.fut_n_patches * self.d_model)
        fut_decoded = self.fut_out_proj(f_flat).permute(0, 2, 1)  # (B, H, C_w)

        # Per-timestep: (B, H, C_w) → (B, H, n_targets)
        fut_proj = self.fut_head(fut_decoded)

        # ── Gated Fusion (target channels only) ───────────────────────
        pred_hist_tgt = pred_hist[:, :, self.target_idx]           # (B, H, n_tgt)
        gate_input = torch.cat([pred_hist_tgt, fut_proj], dim=-1)  # (B, H, 2*n_tgt)
        g = self.gate(gate_input)                                   # (B, H, n_tgt)

        pred_tgt_fused = g * pred_hist_tgt + (1 - g) * fut_proj

        pred_final = pred_hist.clone()
        pred_final[:, :, self.target_idx] = pred_tgt_fused
        return pred_final


# -------------------- notebooks/LSTM.ipynb
class LSTMForecaster(nn.Module):
    """
    Pure LSTM forecasting model.

    Pipeline:
        1. Multi-layer LSTM encodes the input sequence
        2. Take hidden state of the last layer at the final timestep
        3. FC head projects to (pred_len × n_variates)

    Args:
        input_dim    (N) : number of input variates
        pred_len     (S) : forecast horizon
        n_variates   (N) : number of output variates (same as input)
        lstm_hidden  (H) : LSTM hidden size
        lstm_layers      : number of stacked LSTM layers
        fc_hidden        : hidden dimension of FC decoder
        dropout          : dropout rate
    """

    def __init__(
        self,
        input_dim:    int,
        pred_len:     int,
        n_variates:   int,
        lstm_hidden:  int = 128,
        lstm_layers:  int = 2,
        fc_hidden:    int = 128,
        dropout:      float = 0.15,
    ):
        super().__init__()
        self.pred_len   = pred_len
        self.n_variates = n_variates

        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=lstm_hidden,
            num_layers=lstm_layers,
            batch_first=True,
            dropout=dropout if lstm_layers > 1 else 0.0,
        )

        self.head = nn.Sequential(
            nn.LayerNorm(lstm_hidden),
            nn.Linear(lstm_hidden, fc_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(fc_hidden, pred_len * n_variates),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x:      (B, T, N)
        return: pred (B, S, N)
        """
        # LSTM encode
        _, (h_n, _) = self.lstm(x)       # h_n: (layers, B, hidden)
        context = h_n[-1]                 # (B, hidden) — last layer

        # FC decode
        out = self.head(context)           # (B, pred_len * n_variates)
        pred = out.view(-1, self.pred_len, self.n_variates)
        return pred


# -------------------- notebooks/LSTM_future_weather.ipynb
class LSTMFutWeather(nn.Module):
    """
    LSTM with future weather encoder and gated fusion.
    
    History branch:  x_hist (B, T, N_all) → LSTM → last hidden → FC → pred_hist (B, S, N_all)
    Future branch:   x_fut  (B, S, N_w)   → LSTM → ALL timestep outputs → FC → fut_embed (B, S, N_tgt)
    Gated Fusion on target channels only.
    """
    def __init__(self, seq_len, pred_len, n_all_variates, n_weather, target_idx,
                 lstm_hidden=128, lstm_layers=2, fc_hidden=128,
                 dropout=0.15, fusion_hidden=64):
        super().__init__()
        self.pred_len = pred_len
        self.n_all_variates = n_all_variates
        self.n_weather = n_weather
        self.n_targets = len(target_idx)
        self.register_buffer('target_idx', torch.tensor(target_idx, dtype=torch.long))

        # ── History branch (unchanged) ─────────────────────────────────
        self.hist_lstm = nn.LSTM(
            input_size=n_all_variates, hidden_size=lstm_hidden,
            num_layers=lstm_layers, batch_first=True,
            dropout=dropout if lstm_layers > 1 else 0.0,
        )
        self.hist_head = nn.Sequential(
            nn.LayerNorm(lstm_hidden),
            nn.Linear(lstm_hidden, fc_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(fc_hidden, pred_len * n_all_variates),
        )

        # ── Future weather branch (FIX: use per-timestep output) ───────
        fut_lstm_layers = max(1, lstm_layers - 1)
        self.fut_lstm = nn.LSTM(
            input_size=n_weather, hidden_size=lstm_hidden,
            num_layers=fut_lstm_layers, batch_first=True,
            dropout=dropout if fut_lstm_layers > 1 else 0.0,
        )
        # Per-timestep projection: (B, S, lstm_hidden) → (B, S, n_targets)
        self.fut_head = nn.Sequential(
            nn.LayerNorm(lstm_hidden),
            nn.Linear(lstm_hidden, fusion_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(fusion_hidden, self.n_targets),
        )

        # ── Gated Fusion ──────────────────────────────────────────────
        self.gate = nn.Sequential(
            nn.Linear(self.n_targets * 2, fusion_hidden),
            nn.ReLU(),
            nn.Linear(fusion_hidden, self.n_targets),
            nn.Sigmoid(),
        )

    def forward(self, x_hist, x_fut):
        """
        x_hist: (B, T, N_all)
        x_fut:  (B, S, N_weather)
        Returns: pred (B, S, N_all)
        """
        B = x_hist.size(0)

        # ── History branch ─────────────────────────────────────────────
        _, (h_n, _) = self.hist_lstm(x_hist)
        hist_ctx = h_n[-1]                                          # (B, H)
        pred_hist = self.hist_head(hist_ctx)                        # (B, S*N_all)
        pred_hist = pred_hist.view(B, self.pred_len, self.n_all_variates)

        # ── Future weather branch (per-timestep) ──────────────────────
        fut_out, _ = self.fut_lstm(x_fut)                          # (B, S, lstm_hidden)
        fut_proj = self.fut_head(fut_out)                          # (B, S, n_targets)

        # ── Gated Fusion (target channels only) ───────────────────────
        pred_hist_tgt = pred_hist[:, :, self.target_idx]           # (B, S, n_targets)
        gate_input = torch.cat([pred_hist_tgt, fut_proj], dim=-1)  # (B, S, 2*n_targets)
        g = self.gate(gate_input)                                   # (B, S, n_targets)

        pred_tgt_fused = g * pred_hist_tgt + (1 - g) * fut_proj

        pred_final = pred_hist.clone()
        pred_final[:, :, self.target_idx] = pred_tgt_fused
        return pred_final
