"""TimeBase — segment-level basis-extraction model for time-series forecasting.

Reference pipeline (per variate, channel-independent):
    1. Segment input into N_s non-overlapping patches of length P
    2. Extract R basis vectors via a linear layer  (N_s → R)
    3. Enforce orthogonality among basis vectors (regularisation loss)
    4. Forecast future segments via a second linear layer  (R → N'_s)
    5. Flatten & truncate to pred_len
"""

import math
from typing import Tuple

import torch
import torch.nn as nn


class TimeBase(nn.Module):
    """
    TimeBase: segment-level basis-extraction forecasting model.

    Args:
        seq_len    (T) : look-back window length
        pred_len   (S) : forecast horizon
        n_variates (N) : number of input variates (channel-independent)
        seg_len    (P) : segment / patch length
        n_basis    (R) : number of basis components  (R <= min(N_s, P))
    """

    def __init__(
        self,
        seq_len: int,
        pred_len: int,
        n_variates: int,
        seg_len: int = 24,
        n_basis: int = 8,
    ):
        super().__init__()
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.n_variates = n_variates
        self.seg_len = seg_len
        self.n_basis = n_basis

        self.n_seg_in = math.ceil(seq_len / seg_len)
        self.n_seg_out = math.ceil(pred_len / seg_len)
        self.pad_in = self.n_seg_in * seg_len - seq_len
        self.pad_out = self.n_seg_out * seg_len - pred_len

        # Basis extraction:   N_s → R  (applied over the segment-count axis)
        self.basis_extract = nn.Linear(self.n_seg_in, n_basis, bias=False)
        # Segment forecasting: R → N'_s
        self.segment_forecast = nn.Linear(n_basis, self.n_seg_out, bias=False)

        self.register_buffer("_eye", torch.eye(n_basis))

    def orthogonal_loss(self, x_basis: torch.Tensor) -> torch.Tensor:
        """‖X_basis · X_basis^T − I_R‖_F²  averaged over B*N."""
        gram = torch.matmul(x_basis, x_basis.transpose(-1, -2)) / x_basis.size(-1)
        return ((gram - self._eye) ** 2).mean()

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x : (B, T, N)
        Returns:
            pred      : (B, S, N)
            orth_loss : scalar tensor
        """
        B, T, N = x.shape
        h = x.permute(0, 2, 1)  # (B, N, T)

        # Step 1: Pad and segment
        if self.pad_in > 0:
            remainder = self.seq_len % self.seg_len
            if self.n_seg_in >= 2:
                prev_seg = h[:, :, -(remainder + self.seg_len) : -remainder]
                fill = prev_seg[:, :, : self.pad_in]
            else:
                fill = h[:, :, : self.pad_in]
            h = torch.cat([h, fill], dim=-1)
        h = h.reshape(B, N, self.n_seg_in, self.seg_len)  # (B, N, N_s, P)

        # Step 2: Basis extraction  N_s → R
        h = h.permute(0, 1, 3, 2)                         # (B, N, P, N_s)
        x_basis = self.basis_extract(h)                    # (B, N, P, R)
        x_basis = x_basis.permute(0, 1, 3, 2)             # (B, N, R, P)

        # Step 3: Orthogonal loss
        orth_loss = self.orthogonal_loss(x_basis)

        # Step 4: Segment forecasting  R → N'_s
        h = x_basis.permute(0, 1, 3, 2)                   # (B, N, P, R)
        h = self.segment_forecast(h)                       # (B, N, P, N'_s)
        h = h.permute(0, 1, 3, 2)                         # (B, N, N'_s, P)

        # Step 5: Flatten and truncate
        h = h.reshape(B, N, self.n_seg_out * self.seg_len)
        if self.pad_out > 0:
            h = h[:, :, : self.pred_len]

        pred = h.permute(0, 2, 1)                          # (B, S, N)
        return pred, orth_loss
