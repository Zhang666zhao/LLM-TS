import math
import numpy as np


def _estimate_channel_stats(history_norm, p1, p2):
    """Estimate per-channel amplitude, noise, and seasonal strength from visible history."""
    n_hist, c_dim = history_norm.shape
    # Detrend with a long moving average to isolate seasonal + noise.
    k = max(3, min(n_hist // 4, 2 * p1 + 1))
    if k % 2 == 0:
        k += 1
    pad = k // 2
    padded = np.pad(history_norm, ((pad, pad), (0, 0)), mode="edge")
    kernel = np.ones(k) / k
    trend = np.apply_along_axis(lambda v: np.convolve(v, kernel, mode="valid"), 0, padded)
    seasonal = history_norm - trend

    # Per-channel std of seasonal residual and of the slow trend.
    seas_std = np.std(seasonal, axis=0) + 1e-6
    trend_std = np.std(trend, axis=0) + 1e-6
    level = np.mean(history_norm, axis=0)

    # Estimate seasonal amplitude at p1 via correlation with a sinusoid.
    t = np.arange(n_hist)
    amp1 = np.zeros(c_dim)
    amp2 = np.zeros(c_dim)
    for c in range(c_dim):
        s = seasonal[:, c]
        for period, store in ((p1, 0), (p2, 1)):
            if period <= 1:
                continue
            ph = 2 * math.pi * t / period
            cos_c = np.cos(ph)
            sin_c = np.sin(ph)
            # least squares fit of a*cos + b*sin
            A = np.stack([cos_c, sin_c], axis=1)
            coef, *_ = np.linalg.lstsq(A, s, rcond=None)
            amp = math.sqrt(coef[0] ** 2 + coef[1] ** 2)
            if store == 0:
                amp1[c] = amp
            else:
                amp2[c] = amp
    # Noise std = residual after removing both sinusoids (approx via seas_std).
    noise_std = np.maximum(seas_std * 0.35, 1e-3)
    return level, trend_std, amp1, amp2, noise_std, seas_std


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

    level, trend_std, amp1, amp2, noise_std, seas_std = _estimate_channel_stats(
        history_norm, p1, p2
    )

    # --- Per-window random parameters (vectorized across n_syn) ---
    # Baseline offset: random level drawn around the observed mean.
    base = level[None, :] + rng.normal(0.0, 1.0, size=(n_syn, c_dim)) * trend_std[None, :]

    # Slow trend: OU-like random walk integrated smoothly, scaled by trend_std.
    # Generate a low-frequency random walk then smooth it.
    steps = rng.normal(0.0, 1.0, size=(n_syn, win_len, c_dim))
    # Cumulative sum gives a random walk; subtract its mean to keep it centered.
    rw = np.cumsum(steps, axis=1)
    rw = rw - rw.mean(axis=1, keepdims=True)
    # Normalize per-window per-channel to unit std then scale.
    rw_std = rw.std(axis=1, keepdims=True) + 1e-6
    rw = rw / rw_std
    # Smooth the random walk with a short moving average to keep it low-frequency.
    sm = max(3, min(win_len // 8, 2 * p1 + 1))
    if sm % 2 == 0:
        sm += 1
    pad = sm // 2
    rw_pad = np.pad(rw, ((0, 0), (pad, pad), (0, 0)), mode="edge")
    kern = np.ones(sm) / sm
    rw_smooth = np.apply_along_axis(
        lambda v: np.convolve(v, kern, mode="valid"), 1, rw_pad
    )
    rw_smooth = rw_smooth / (rw_smooth.std(axis=1, keepdims=True) + 1e-6)
    trend = rw_smooth * trend_std[None, None, :] * 0.6

    # --- Seasonal components with random phase and amplitude ---
    t = np.arange(win_len)[None, :, None]  # (1, win_len, 1)
    phase1 = rng.uniform(0, 2 * math.pi, size=(n_syn, 1, c_dim))
    phase2 = rng.uniform(0, 2 * math.pi, size=(n_syn, 1, c_dim))
    # Amplitude jitter: log-normal around estimated amplitude.
    amp1_j = amp1[None, None, :] * np.exp(rng.normal(0.0, 0.25, size=(n_syn, 1, c_dim)))
    amp2_j = amp2[None, None, :] * np.exp(rng.normal(0.0, 0.25, size=(n_syn, 1, c_dim)))

    if p1 > 1:
        seas1 = amp1_j * np.cos(2 * math.pi * t / p1 + phase1)
    else:
        seas1 = np.zeros((n_syn, win_len, c_dim))
    if p2 > 1:
        seas2 = amp2_j * np.cos(2 * math.pi * t / p2 + phase2)
    else:
        seas2 = np.zeros((n_syn, win_len, c_dim))

    # --- Colored noise: AR(1) per channel, vectorized across n_syn ---
    phi = 0.9
    eps = rng.normal(0.0, 1.0, size=(n_syn, win_len, c_dim))
    # AR(1) via recursive filter; loop over win_len only (short, allowed).
    ar = np.empty_like(eps)
    ar[:, 0, :] = eps[:, 0, :]
    for i in range(1, win_len):
        ar[:, i, :] = phi * ar[:, i - 1, :] + eps[:, i, :]
    ar = ar * (noise_std[None, None, :] / math.sqrt(1.0 / (1.0 - phi ** 2)))

    # --- Compose ---
    windows = base[:, None, :] + trend + seas1 + seas2 + ar

    # Ensure finite and non-degenerate.
    windows = np.nan_to_num(windows, nan=0.0, posinf=0.0, neginf=0.0)
    # Guard against degenerate windows.
    w_std = windows.std(axis=(1, 2), keepdims=True)
    if np.any(w_std < 1e-4):
        windows = windows + rng.normal(0.0, 1e-3, size=windows.shape)

    return windows.astype(np.float32)
