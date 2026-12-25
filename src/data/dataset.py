"""PyTorch Dataset and DataLoader utilities for time-series forecasting."""

from typing import Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset


class TSDataset(Dataset):
    """
    Sliding-window dataset for multi-variate time-series forecasting.

    Only creates windows that lie completely within valid (non-gap) regions.
    Uses an O(T) cumulative-sum approach to filter invalid windows efficiently.

    Returns:
        x : (seq_len, N)  — historical input window across all N variates
        y : (pred_len, N) — target future window across all N variates
    """

    def __init__(
        self,
        data: np.ndarray,
        seq_len: int,
        pred_len: int,
        valid_mask: np.ndarray = None,
    ):
        self.data = data
        self.seq_len = seq_len
        self.pred_len = pred_len
        win_len = seq_len + pred_len

        if valid_mask is not None:
            invalid = (~valid_mask).astype(np.int32)
            cum = np.concatenate([[0], np.cumsum(invalid)])
            n_windows = len(data) - win_len + 1
            if n_windows > 0:
                n_invalid_in_win = cum[win_len : win_len + n_windows] - cum[:n_windows]
                self.valid_indices = np.where(n_invalid_in_win == 0)[0]
            else:
                self.valid_indices = np.array([], dtype=np.int64)
        else:
            n_windows = max(0, len(data) - win_len + 1)
            self.valid_indices = np.arange(n_windows)

        self.total = len(self.valid_indices)

    def __len__(self) -> int:
        return self.total

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        start = int(self.valid_indices[idx])
        x = self.data[start : start + self.seq_len]
        y = self.data[start + self.seq_len : start + self.seq_len + self.pred_len]
        return torch.from_numpy(x), torch.from_numpy(y)


def build_loaders(
    train_arr: np.ndarray,
    val_arr: np.ndarray,
    test_arr: np.ndarray,
    valid_mask_train: np.ndarray,
    valid_mask_val: np.ndarray,
    valid_mask_test: np.ndarray,
    seq_len: int,
    pred_len: int,
    batch_size: int = 32,
) -> Tuple[DataLoader, DataLoader, DataLoader, TSDataset, TSDataset, TSDataset]:
    """
    Build train / val / test DataLoaders and their underlying TSDatasets.

    Train loader uses shuffle=True and drop_last=True.
    Val / test loaders are sequential with drop_last=False.
    """
    ds_train = TSDataset(train_arr, seq_len, pred_len, valid_mask_train)
    ds_val = TSDataset(val_arr, seq_len, pred_len, valid_mask_val)
    ds_test = TSDataset(test_arr, seq_len, pred_len, valid_mask_test)

    dl_train = DataLoader(
        ds_train, batch_size=batch_size, shuffle=True, drop_last=True, num_workers=0
    )
    dl_val = DataLoader(
        ds_val, batch_size=batch_size, shuffle=False, drop_last=False, num_workers=0
    )
    dl_test = DataLoader(
        ds_test, batch_size=batch_size, shuffle=False, drop_last=False, num_workers=0
    )
    return dl_train, dl_val, dl_test, ds_train, ds_val, ds_test
