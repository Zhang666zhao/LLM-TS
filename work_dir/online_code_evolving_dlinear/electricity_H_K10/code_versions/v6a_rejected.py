import math
import numpy as np


def _ar1_noise(rng, n, c, n_syn, phi):
    """Vectorized AR(1) along time: shape (n_syn, n, c)."""
    eps = rng.normal(0.0, 1.0, size=(n_syn, n, c))
    out = np.empty_like(eps)
    prev = rng.normal(0.0, 1.0, size=(n_syn, 1, c)) / math.sqrt(max(1e-6, 1.0 - phi * phi))
    step = math.sqrt(max(1e-6, 1.0 - phi * phi))
    for i in range(n):
        prev = phi * prev + step * eps[:, i:i + 1, :]
        out[:, i:i + 1, :] = prev
    sd = out.std(axis=1, keepdims=True) + 1e-8
    return out / sd


def _smooth_drift(rng, n, c, n_syn, n_knots=6):
    """Smooth low-frequency drift via piecewise-linear interpolation of random knots."""
    knot_pos = np.linspace(0.0, float(n - 1), n_knots)
    kv = rng.normal(0.0, 1.0, size=(n_syn, n_knots, c))
    kv = kv - kv.mean(axis=1, keepdims=True)

    t = np.arange(n, dtype=np.float64)
    W = np.zeros((n, n_knots), dtype=np.float64)
    for k in range(n_knots - 1):
        lo, hi = knot_pos[k], knot_pos[k + 1]
        mask = (t >= lo) & (t <= hi)
        if hi > lo:
            W[mask, k] = (hi - t[mask]) / (hi - lo)
            W[mask, k + 1] = (t[mask] - lo) / (hi - lo)
    W[t <= knot_pos[0], 0] = 1.0
    W[t >= knot_pos[-1], -1] = 1.0

    # (n, n_knots) x (n_syn, n_knots, c) -> (n_syn, n, c)
    drift = np.einsum('wk,skc->swc', W, kv)
    sd = drift.std(axis=1, keepdims=True) + 1e-8
    return drift / sd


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

    h = history_norm.astype(np.float64)

    # ---- causal scale & level ----
    if n_hist >= 3:
        idx = np.arange(n_hist)
        lin = np.polyfit(idx, h[:, 0], 1)
        resid_h = h[:, 0] - np.polyval(lin, idx)
    else:
        resid_h = h[:, 0] - h[:, 0].mean()
    sigma = float(np.std(resid_h)) + 1e-6
    level0 = float(np.mean(h[:, 0]))

    # ---- per-window random phases ----
    ph1 = rng.uniform(0.0, 2.0 * math.pi, size=(n_syn, 1, c_dim))
    ph2 = rng.uniform(0.0, 2.0 * math.pi, size=(n_syn, 1, c_dim))

    amp_scale = rng.uniform(0.55, 0.85, size=(n_syn, 1, c_dim)) * sigma

    h1_amp = 1.00
    h2_amp = 0.42
    h3_amp = 0.18
    h4_amp = 0.08

    base_ph = ph1
    h2_ph = base_ph + 0.9
    h3_ph = base_ph + 1.7
    h4_ph = base_ph + 2.4

    w1 = 2.0 * math.pi / float(p1)
    w2 = 2.0 * math.pi / float(p2)

    s1 = (h1_amp * np.sin(w1 * t + base_ph)
          + h2_amp * np.sin(2.0 * w1 * t + h2_ph)
          + h3_amp * np.sin(3.0 * w1 * t + h3_ph)
          + h4_amp * np.sin(4.0 * w1 * t + h4_ph))
    s1 = s1 / 1.15

    s2 = (0.55 * np.sin(w2 * t + ph2)
          + 0.25 * np.sin(2.0 * w2 * t + ph2 + 0.6))
    s2 = s2 / 0.62

    seas = amp_scale * (s1 + 0.35 * s2)

    # ---- smooth low-frequency drift ----
    drift = _smooth_drift(rng, win_len, c_dim, n_syn, n_knots=6)
    drift_amp = rng.uniform(0.15, 0.35, size=(n_syn, 1, c_dim)) * sigma
    drift = drift * drift_amp

    # ---- AR(1) residual ----
    phi = 0.55
    resid = _ar1_noise(rng, win_len, c_dim, n_syn, phi)
    resid = resid * (0.22 * sigma)

    # ---- per-window level offset (zero-mean across batch) ----
    lvl = rng.normal(0.0, 0.25 * sigma, size=(n_syn, 1, c_dim))
    lvl = lvl - lvl.mean(axis=0, keepdims=True)

    base = level0 + lvl + drift + seas + resid

    scale_j = rng.uniform(0.92, 1.08, size=(n_syn, 1, c_dim))
    base = base * scale_j

    out = base.astype(np.float32)
    out = np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
    if not np.all(np.isfinite(out)) or float(out.std()) <= 1e-4:
        out = (out + rng.normal(0.0, 0.1, size=out.shape)).astype(np.float32)
    return out
