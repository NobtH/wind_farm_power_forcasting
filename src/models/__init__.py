"""src/models package — model registry and factory."""

import math
from typing import Any, Dict

import torch.nn as nn

from .itransformer import iTransformer
from .pmdformer import PMDformer
from .timebase import TimeBase


def build_model(
    model_name: str,
    seq_len: int,
    pred_len: int,
    n_variates: int,
    model_cfg: Dict[str, Any],
) -> nn.Module:
    """
    Factory that instantiates the requested model from a config dict.

    Args:
        model_name  : one of 'TimeBase', 'iTransformer', 'PMDformer'
        seq_len     : look-back window length
        pred_len    : forecast horizon (steps)
        n_variates  : number of input variates
        model_cfg   : sub-dict from the YAML config (the 'model' section)

    Returns:
        Instantiated nn.Module (not yet moved to device).
    """
    name = model_name.lower()

    if name == "timebase":
        return TimeBase(
            seq_len=seq_len,
            pred_len=pred_len,
            n_variates=n_variates,
            seg_len=model_cfg.get("seg_len", 6),
            n_basis=model_cfg.get("n_basis", 8),
        )

    if name == "itransformer":
        return iTransformer(
            seq_len=seq_len,
            pred_len=pred_len,
            n_variates=n_variates,
            d_model=model_cfg.get("d_model", 256),
            n_heads=model_cfg.get("n_heads", 8),
            n_layers=model_cfg.get("n_layers", 3),
            d_ff=model_cfg.get("d_ff", 512),
            dropout=model_cfg.get("dropout", 0.1),
        )

    if name == "pmdformer":
        return PMDformer(
            seq_len=seq_len,
            pred_len=pred_len,
            n_variates=n_variates,
            patch_len=model_cfg.get("patch_len", 24),
            d_model=model_cfg.get("d_model", 128),
            n_heads=model_cfg.get("n_heads", 8),
            n_tra=model_cfg.get("n_tra", 2),
            dropout=model_cfg.get("dropout", 0.1),
        )

    raise ValueError(
        f"Unknown model '{model_name}'. Choose from: TimeBase, iTransformer, PMDformer"
    )


def get_timebase_seq_len(pred_len: int, seq_len_factor: int, seg_len: int, n_basis: int) -> int:
    """Compute dynamic seq_len for TimeBase (factor × pred_len, min = n_basis × seg_len)."""
    min_seq = n_basis * seg_len
    return min(max(seq_len_factor * pred_len, min_seq), 720)


__all__ = [
    "TimeBase",
    "iTransformer",
    "PMDformer",
    "build_model",
    "get_timebase_seq_len",
]
