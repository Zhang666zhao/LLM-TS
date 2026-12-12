import math
import numpy as np


def synthesize_windows(
    history_norm: np.ndarray,
    start_idx: int,
    p1: int,
    p2: int,
    seq_len: int,
    pred_len: int,
    n_syn: int,
    seed: int,
) -> np.ndarray:
    """v0 starter: naive overlapping-window bootstrap with small Gaussian jitter."""
    rng = np.random.default_rng(seed)
    n_hist, c_dim = history_norm.shape
    win_len = seq_len + pred_len
    nw = max(1, n_hist - win_len + 1)
    starts = rng.integers(0, nw, size=n_syn)
    idx = starts[:, None] + np.arange(win_len)[None, :]
    windows = history_norm[idx] + rng.normal(0.0, 0.05, size=(n_syn, win_len, c_dim))
    return windows.astype(np.float32)
