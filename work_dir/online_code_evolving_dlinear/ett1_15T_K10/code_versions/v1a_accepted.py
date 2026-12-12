import math
import numpy as np


def _smooth_noise(rng, n, c_dim, win_len, ac1, scale):
    """Vectorized AR(1) noise: shape (n, win_len, c_dim)."""
    # innovation std chosen so stationary std ~ scale
    innov = rng.normal(0.0, 1.0, size=(n, win_len, c_dim))
    # AR(1) via cumulative filtering using scipy-free vectorized recursion
    # Use lfilter-like approach with numpy: iterate over win_len (short loop OK)
    out = np.empty((n, win_len, c_dim), dtype=np.float64)
    prev = rng.normal(0.0, scale, size=(n, c_dim))
    out[:, 0, :] = prev
    a = ac1  # per-channel ac1 array broadcast
    b = np.sqrt(np.maximum(1.0 - a * a, 1e-6)) * scale
    for t in range(1, win_len):
        prev = a * prev + b * innov[:, t, :]
        out[:, t, :] = prev
    return out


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

    # --- Per-channel statistics from causal history (robust) ---
    hist = np.asarray(history_norm, dtype=np.float64)
    mu = np.nanmean(hist, axis=0)
    sd = np.nanstd(hist, axis=0)
    sd = np.where(sd < 1e-3, 1.0, sd)

    # Per-channel lag-1 autocorrelation (clipped)
    ac1 = np.zeros(c_dim)
    for c in range(c_dim):
        x = hist[:, c] - mu[c]
        denom = np.sum(x * x) + 1e-9
        ac1[c] = np.clip(np.sum(x[1:] * x[:-1]) / denom, 0.5, 0.995)

    # Per-channel seasonal strength at p1 (magnitude of harmonic)
    seas_amp = np.zeros(c_dim)
    for c in range(c_dim):
        x = hist[:, c] - mu[c]
        t = np.arange(len(x))
        if len(x) > p1:
            s = np.sin(2 * math.pi * t / p1)
            co = np.cos(2 * math.pi * t / p1)
            a = np.sum(x * s) / (np.sum(s * s) + 1e-9)
            b = np.sum(x * co) / (np.sum(co * co) + 1e-9)
            seas_amp[c] = math.sqrt(a * a + b * b)
    seas_amp = np.clip(seas_amp, 0.0, 3.0 * sd)

    # --- Per-window random parameters (i.i.d. across n_syn) ---
    # Baseline offset: zero-mean, moderate spread (translation equivariance)
    base_off = rng.normal(0.0, 0.6, size=(n_syn, 1, c_dim)) * sd[None, None, :]

    # Random phase for primary and secondary periods
    ph1 = rng.uniform(0.0, 2 * math.pi, size=(n_syn, 1, c_dim))
    ph2 = rng.uniform(0.0, 2 * math.pi, size=(n_syn, 1, c_dim))

    # Amplitude modulation per window (log-normal around 1)
    amp1 = np.exp(rng.normal(0.0, 0.35, size=(n_syn, 1, c_dim)))
    amp2 = np.exp(rng.normal(0.0, 0.35, size=(n_syn, 1, c_dim)))

    # Slight period jitter (phase drift realism)
    p1_j = p1 * (1.0 + rng.normal(0.0, 0.01, size=(n_syn, 1, c_dim)))
    p2_j = p2 * (1.0 + rng.normal(0.0, 0.01, size=(n_syn, 1, c_dim)))
    p1_j = np.maximum(p1_j, 4.0)
    p2_j = np.maximum(p2_j, 8.0)

    # --- Time axis ---
    t = np.arange(win_len, dtype=np.float64)[None, :, None]  # (1, win_len, 1)

    # Seasonal components (primary + secondary)
    seas1 = np.sin(2 * math.pi * t / p1_j + ph1)
    seas2 = np.sin(2 * math.pi * t / p2_j + ph2)

    # --- Slow trend: AR(1) noise with per-channel ac1 ---
    trend = _smooth_noise(rng, n_syn, c_dim, win_len, ac1[None, :], 1.0)
    # Scale trend to a fraction of channel sd
    trend = trend * (0.35 * sd[None, None, :])

    # --- Fast residual noise (small, white-ish) ---
    resid = rng.normal(0.0, 1.0, size=(n_syn, win_len, c_dim)) * (0.08 * sd[None, None, :])

    # --- Compose ---
    # Seasonal amplitude scaled by channel sd and seasonal strength
    s_scale = (0.5 * sd + 0.5 * seas_amp)[None, None, :]
    seasonal = (amp1 * seas1 + 0.6 * amp2 * seas2) * s_scale

    windows = base_off + trend + seasonal + resid

    # --- Enforce finite & non-degenerate ---
    windows = np.nan_to_num(windows, nan=0.0, posinf=0.0, neginf=0.0)
    # Ensure per-window std > 1e-4
    w_std = windows.std(axis=(1, 2), keepdims=True)
    bad = (w_std < 1e-4)
    if np.any(bad):
        windows = windows + rng.normal(0.0, 0.1, size=windows.shape) * bad

    return windows.astype(np.float32)
