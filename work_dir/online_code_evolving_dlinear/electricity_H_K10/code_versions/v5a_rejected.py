import math
import numpy as np


def _ar1_vec(rng, n, c, n_syn, phi):
    """Vectorized AR(1) along time, shape (n_syn, n, c), unit-variance output."""
    eps = rng.normal(0.0, 1.0, size=(n_syn, n, c))
    out = np.empty_like(eps)
    prev = rng.normal(0.0, 1.0, size=(n_syn, 1, c)) / math.sqrt(max(1e-6, 1.0 - phi * phi))
    step = math.sqrt(max(1e-6, 1.0 - phi * phi))
    for i in range(n):
        prev = phi * prev + step * eps[:, i:i + 1, :]
        out[:, i:i + 1, :] = prev
    sd = out.std(axis=1, keepdims=True) + 1e-8
    return out / sd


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

    # ---- per-window random parameters ----
    ph1 = rng.uniform(0.0, 2.0 * math.pi, size=(n_syn, 1, c_dim))
    ph2 = rng.uniform(0.0, 2.0 * math.pi, size=(n_syn, 1, c_dim))

    # multi-harmonic seasonal: harmonics of p1 with realistic phase offsets
    # harmonic amplitudes chosen so ac_p1 ~ 0.89 and ac_p1_half ~ -0.54
    # (asymmetric shape: strong 1st + moderate 2nd with ~pi/2 offset + small 3rd)
    h1_amp = rng.uniform(0.42, 0.62, size=(n_syn, 1, c_dim)) * sigma
    h2_amp = rng.uniform(0.18, 0.32, size=(n_syn, 1, c_dim)) * sigma
    h3_amp = rng.uniform(0.06, 0.14, size=(n_syn, 1, c_dim)) * sigma
    h2_ph = rng.uniform(-0.6, 0.6, size=(n_syn, 1, c_dim))  # offset from 2*ph1
    h3_ph = rng.uniform(-0.6, 0.6, size=(n_syn, 1, c_dim))

    # p2 harmonic (secondary, weak)
    p2_amp = rng.uniform(0.10, 0.22, size=(n_syn, 1, c_dim)) * sigma

    # slowly varying amplitude modulation
    mod_period = rng.uniform(2.0 * p2, 4.0 * p2, size=(n_syn, 1, c_dim))
    mod_phase = rng.uniform(0.0, 2.0 * math.pi, size=(n_syn, 1, c_dim))
    mod_depth = rng.uniform(0.05, 0.18, size=(n_syn, 1, c_dim))
    mod = 1.0 + mod_depth * np.sin(2.0 * math.pi * t / mod_period + mod_phase)

    # per-window level offset (zero-mean across batch)
    lvl = rng.normal(0.0, 0.30 * sigma, size=(n_syn, 1, c_dim))
    lvl = lvl - lvl.mean(axis=0, keepdims=True)

    # per-window small linear trend (zero-mean)
    slope = rng.normal(0.0, 0.02 * sigma / max(1.0, win_len), size=(n_syn, 1, c_dim))
    slope = slope - slope.mean(axis=0, keepdims=True)
    trend = slope * t

    # ---- multi-harmonic seasonal ----
    w1 = 2.0 * math.pi / float(max(2, p1))
    w2 = 2.0 * math.pi / float(max(2, p2))
    seas = (
        h1_amp * np.sin(w1 * t + ph1)
        + h2_amp * np.sin(2.0 * w1 * t + 2.0 * ph1 + h2_ph)
        + h3_amp * np.sin(3.0 * w1 * t + 3.0 * ph1 + h3_ph)
        + p2_amp * np.sin(w2 * t + ph2)
    )
    seas = seas * mod

    # ---- two-component colored residual (fast + slow AR(1)) ----
    # target ac1 ~ 0.86: mix fast (phi=0.55) and slow (phi=0.92)
    fast = _ar1_vec(rng, win_len, c_dim, n_syn, 0.55)
    slow = _ar1_vec(rng, win_len, c_dim, n_syn, 0.92)
    # weights so combined ac1 ~ 0.86: 0.35*0.55 + 0.65*0.92 ~ 0.79; tune
    # use variance weights w_f=0.30, w_s=0.70 -> ac1 ~ 0.30*0.55+0.70*0.92=0.81
    # push slightly: w_f=0.22, w_s=0.78 -> 0.22*0.55+0.78*0.92=0.84
    w_f = 0.22
    w_s = 0.78
    resid = math.sqrt(w_f) * fast + math.sqrt(w_s) * slow
    sd = resid.std(axis=1, keepdims=True) + 1e-8
    resid = resid / sd
    # larger residual variance relative to seasonal to flatten PSD
    resid = resid * (0.28 * sigma)

    # ---- compose ----
    base = level0 + lvl + trend + seas + resid

    # per-window global scale jitter
    scale_j = rng.uniform(0.92, 1.08, size=(n_syn, 1, c_dim))
    base = base * scale_j

    out = base.astype(np.float32)
    out = np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
    if not np.all(np.isfinite(out)) or float(out.std()) <= 1e-4:
        out = (out + rng.normal(0.0, 0.1, size=out.shape)).astype(np.float32)
    return out
