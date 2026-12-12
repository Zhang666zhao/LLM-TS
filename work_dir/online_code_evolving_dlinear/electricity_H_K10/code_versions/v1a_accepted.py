import math
import numpy as np


def _smooth_noise(rng, n, c, n_syn, kernel=9):
    """Vectorized colored (low-pass) noise: shape (n_syn, n, c)."""
    raw = rng.normal(0.0, 1.0, size=(n_syn, n + kernel, c))
    # boxcar smoothing along time via cumsum (vectorized over n_syn)
    cs = np.cumsum(raw, axis=1)
    sm = (cs[:, kernel:, :] - cs[:, :-kernel, :]) / float(kernel)
    sm = sm[:, :n, :]
    # normalize per-window per-channel
    sd = sm.std(axis=1, keepdims=True) + 1e-8
    return sm / sd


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
    t = np.arange(win_len, dtype=np.float64)[None, :, None]  # (1, win_len, 1)

    # ---- estimate robust scale & seasonal strength from causal history ----
    h = history_norm.astype(np.float64)
    # detrended scale
    if n_hist >= 3:
        lin = np.polyfit(np.arange(n_hist), h[:, 0], 1)
        trend_h = np.polyval(lin, np.arange(n_hist))
        resid = h[:, 0] - trend_h
    else:
        resid = h[:, 0] - h[:, 0].mean()
    sigma = float(np.std(resid)) + 1e-6
    level0 = float(np.mean(h[:, 0]))

    # ---- per-window random parameters (vectorized across n_syn) ----
    # phases for p1 and p2 harmonics
    ph1 = rng.uniform(0.0, 2.0 * math.pi, size=(n_syn, 1, c_dim))
    ph2 = rng.uniform(0.0, 2.0 * math.pi, size=(n_syn, 1, c_dim))
    ph1b = rng.uniform(0.0, 2.0 * math.pi, size=(n_syn, 1, c_dim))
    ph2b = rng.uniform(0.0, 2.0 * math.pi, size=(n_syn, 1, c_dim))

    # amplitudes: p1 dominant, p2 secondary, plus a 2*p1 harmonic
    a1 = rng.uniform(0.55, 0.95, size=(n_syn, 1, c_dim)) * sigma
    a2 = rng.uniform(0.15, 0.40, size=(n_syn, 1, c_dim)) * sigma
    a1h = rng.uniform(0.05, 0.20, size=(n_syn, 1, c_dim)) * sigma

    # slowly varying amplitude modulation (period ~ 2-4 * p2)
    mod_period = rng.uniform(2.0 * p2, 4.0 * p2, size=(n_syn, 1, c_dim))
    mod_phase = rng.uniform(0.0, 2.0 * math.pi, size=(n_syn, 1, c_dim))
    mod_depth = rng.uniform(0.05, 0.20, size=(n_syn, 1, c_dim))
    mod = 1.0 + mod_depth * np.sin(2.0 * math.pi * t / mod_period + mod_phase)

    # per-window level offset (zero-mean across batch to avoid bias)
    lvl = rng.normal(0.0, 0.35 * sigma, size=(n_syn, 1, c_dim))
    lvl = lvl - lvl.mean(axis=0, keepdims=True)

    # per-window linear trend slope (small, zero-mean)
    slope = rng.normal(0.0, 0.02 * sigma / max(1.0, win_len), size=(n_syn, 1, c_dim))
    slope = slope - slope.mean(axis=0, keepdims=True)
    trend = slope * t

    # ---- seasonal component ----
    w1 = 2.0 * math.pi / max(1.0, float(p1))
    w2 = 2.0 * math.pi / max(1.0, float(p2))
    seas = (
        a1 * np.sin(w1 * t + ph1)
        + a1h * np.sin(2.0 * w1 * t + ph1b)
        + a2 * np.sin(w2 * t + ph2)
        + 0.5 * a2 * np.sin(2.0 * w2 * t + ph2b)
    ) * mod

    # ---- colored residual (smooth, AR-like) ----
    resid_noise = _smooth_noise(rng, win_len, c_dim, n_syn, kernel=7)
    resid_noise = resid_noise * (0.18 * sigma)

    # ---- compose: shared dynamics for x and y, no boundary jump ----
    base = level0 + lvl + trend + seas + resid_noise

    # tiny per-window global scale jitter (keeps amplitude diversity)
    scale_j = rng.uniform(0.9, 1.1, size=(n_syn, 1, c_dim))
    base = base * scale_j

    out = base.astype(np.float32)
    # safety: finite & non-degenerate
    out = np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
    if not np.all(np.isfinite(out)) or float(out.std()) <= 1e-4:
        out = (out + rng.normal(0.0, 0.1, size=out.shape)).astype(np.float32)
    return out
