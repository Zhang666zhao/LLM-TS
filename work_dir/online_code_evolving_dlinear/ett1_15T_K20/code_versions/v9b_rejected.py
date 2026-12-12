import math
import numpy as np


def _acf(x, max_lag):
    x = x - x.mean()
    n = x.shape[0]
    denom = np.sum(x * x) + 1e-12
    out = np.zeros(max_lag + 1)
    for k in range(max_lag + 1):
        if k >= n:
            break
        out[k] = np.sum(x[: n - k] * x[k:]) / denom
    return out


def _smooth(x, k):
    """Edge-padded moving average along axis=-1 for array (..., T)."""
    if k <= 1:
        return x
    if k % 2 == 0:
        k += 1
    pad = k // 2
    xp = np.pad(x, [(0, 0)] * (x.ndim - 1) + [(pad, pad)], mode="edge")
    kern = np.ones(k) / k
    return np.apply_along_axis(lambda v: np.convolve(v, kern, mode="valid"), -1, xp)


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
    rng = np.random.default_rng(seed)
    n_hist, c_dim = history_norm.shape
    win_len = seq_len + pred_len

    hist = np.nan_to_num(history_norm.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)

    # --- Decompose history into slow trend + residual (preserves p1 sign & ac1) ---
    k_trend = max(3, min(n_hist // 3, 2 * p1 + 1))
    if k_trend % 2 == 0:
        k_trend += 1
    trend_hist = _smooth(hist.T, k_trend).T  # (n_hist, C)
    resid = hist - trend_hist

    resid_std = np.std(resid, axis=0) + 1e-6
    trend_std = np.std(trend_hist, axis=0) + 1e-6
    level = np.mean(hist, axis=0)

    # --- Empirical ACF of residual per channel (for optional mild whitening) ---
    max_lag = min(4, n_hist // 4)
    acf_resid = np.zeros((c_dim, max_lag + 1))
    for c in range(c_dim):
        acf_resid[c] = _acf(resid[:, c], max_lag)

    # --- Residual block bootstrap: sample contiguous real residual segments ---
    # Each synthetic window is built from a randomly-offset contiguous slice of
    # the real residual series (wrapped cyclically), guaranteeing realistic
    # ACF/PSD/p1-sign/cross-channel structure.
    # We need win_len samples per window; use cyclic wrap so any start works.
    block_len = win_len
    # Random start offsets per window (i.i.d. across n_syn).
    starts = rng.integers(0, n_hist, size=(n_syn,))
    # Build index matrix (n_syn, win_len) with cyclic wrap.
    idx = (starts[:, None] + np.arange(block_len)[None, :]) % n_hist  # (n_syn, win_len)

    # Gather residuals: resid[idx] -> (n_syn, win_len, C)
    resid_blocks = resid[idx]  # (n_syn, win_len, C)

    # --- Per-window random cyclic phase shift (breaks phase-locking to history) ---
    # A cyclic roll of the block changes the phase of p1/p2 while preserving
    # the exact autocorrelation structure (roll is a shift operator).
    rolls = rng.integers(0, win_len, size=(n_syn,))
    # Apply roll along the time axis per window (vectorized via take with indices).
    roll_idx = (np.arange(win_len)[None, :] - rolls[:, None]) % win_len  # (n_syn, win_len)
    # resid_blocks is (n_syn, win_len, C); gather along axis 1.
    resid_blocks = np.take_along_axis(
        resid_blocks, roll_idx[:, :, None].repeat(c_dim, axis=2), axis=1
    )

    # --- Per-window random affine transform (level, scale) ---
    # Scale jitter: log-normal around 1.0, keeps amplitude diversity.
    scale = np.exp(rng.normal(0.0, 0.35, size=(n_syn, 1, c_dim)))
    # Level offset: drawn from observed trend spread (translation-equivariance).
    level_off = rng.normal(0.0, 1.0, size=(n_syn, 1, c_dim)) * trend_std[None, None, :]

    # --- Slow drift component (low-frequency, mean-reverting) ---
    # A short OU-like AR(1) with phi=0.97, smoothed, scaled to trend_std.
    phi = 0.97
    drift_eps = rng.normal(0.0, 1.0, size=(n_syn, win_len, c_dim))
    drift = np.empty_like(drift_eps)
    drift[:, 0, :] = drift_eps[:, 0, :]
    for i in range(1, win_len):
        drift[:, i, :] = phi * drift[:, i - 1, :] + drift_eps[:, i, :]
    drift = _smooth(drift, max(3, min(win_len // 8, p1 // 2)))
    drift = drift / (drift.std(axis=1, keepdims=True) + 1e-6)
    drift = drift * trend_std[None, None, :] * 0.45

    # --- Compose: level + drift + scaled residual block ---
    windows = (
        level[None, None, :]
        + level_off
        + drift
        + scale * resid_blocks
    )

    # --- Ensure finite & non-degenerate ---
    windows = np.nan_to_num(windows, nan=0.0, posinf=0.0, neginf=0.0)
    w_std = windows.std(axis=(1, 2), keepdims=True)
    if np.any(w_std < 1e-4):
        windows = windows + rng.normal(0.0, 1e-3, size=windows.shape)

    return windows.astype(np.float32)
