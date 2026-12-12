import math
import numpy as np


def _ar1_vec(rng, n, c, n_syn, phi):
    """Vectorized AR(1) along time, shape (n_syn, n, c), unit-variance per window."""
    eps = rng.normal(0.0, 1.0, size=(n_syn, n, c))
    out = np.empty_like(eps)
    prev = rng.normal(0.0, 1.0, size=(n_syn, 1, c)) / math.sqrt(max(1e-6, 1.0 - phi * phi))
    s = math.sqrt(max(1e-6, 1.0 - phi * phi))
    for i in range(n):
        prev = phi * prev + s * eps[:, i:i + 1, :]
        out[:, i:i + 1, :] = prev
    sd = out.std(axis=1, keepdims=True) + 1e-8
    return out / sd


def _harmonic_cycle(t, period, phases, amps):
    """Sum of harmonics of `period` with per-window phases/amps.

    t: (1, T, 1); phases: (n_syn, K, 1); amps: (n_syn, K, 1).
    Returns (n_syn, T, 1).
    """
    K = phases.shape[1]
    out = np.zeros((phases.shape[0], t.shape[1], 1), dtype=np.float64)
    for k in range(K):
        h = k + 1
        out += amps[:, k:k + 1, :] * np.sin(
            2.0 * math.pi * h * t / float(period) + phases[:, k:k + 1, :]
        )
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
    t = np.arange(win_len, dtype=np.float64)[None, :, None]  # (1, T, 1)

    h = history_norm.astype(np.float64)

    # ---- causal scale / level ----
    if n_hist >= 3:
        idx = np.arange(n_hist)
        lin = np.polyfit(idx, h[:, 0], 1)
        resid_h = h[:, 0] - np.polyval(lin, idx)
    else:
        resid_h = h[:, 0] - h[:, 0].mean()
    sigma = float(np.std(resid_h)) + 1e-6
    level0 = float(np.mean(h[:, 0]))

    # ---- per-window random parameters ----
    # p1 seasonal: harmonics 1..4 with decaying amplitude (asymmetric shape)
    K1 = 4
    ph1 = rng.uniform(0.0, 2.0 * math.pi, size=(n_syn, K1, 1))
    base_amp1 = np.array([1.0, 0.42, 0.22, 0.12], dtype=np.float64)
    amp1 = base_amp1[None, :, None] * rng.uniform(0.55, 0.85, size=(n_syn, 1, 1)) * sigma

    # p2 seasonal: harmonics 1..2, smaller
    K2 = 2
    ph2 = rng.uniform(0.0, 2.0 * math.pi, size=(n_syn, K2, 1))
    base_amp2 = np.array([1.0, 0.35], dtype=np.float64)
    amp2 = base_amp2[None, :, None] * rng.uniform(0.18, 0.35, size=(n_syn, 1, 1)) * sigma

    # slow amplitude modulation
    mod_period = rng.uniform(2.0 * p2, 4.0 * p2, size=(n_syn, 1, 1))
    mod_phase = rng.uniform(0.0, 2.0 * math.pi, size=(n_syn, 1, 1))
    mod_depth = rng.uniform(0.05, 0.18, size=(n_syn, 1, 1))
    mod = 1.0 + mod_depth * np.sin(2.0 * math.pi * t / mod_period + mod_phase)

    # per-window level offset (zero-mean across batch)
    lvl = rng.normal(0.0, 0.30 * sigma, size=(n_syn, 1, 1))
    lvl = lvl - lvl.mean(axis=0, keepdims=True)

    # per-window small linear trend (zero-mean)
    slope = rng.normal(0.0, 0.02 * sigma / max(1.0, win_len), size=(n_syn, 1, 1))
    slope = slope - slope.mean(axis=0, keepdims=True)
    trend = slope * t

    # ---- seasonal ----
    s1 = _harmonic_cycle(t, float(p1), ph1, amp1)
    s2 = _harmonic_cycle(t, float(p2), ph2, amp2)
    seas = (s1 + s2) * mod

    # ---- two-component colored residual ----
    # slow component (phi ~ 0.80) + fast component (phi ~ 0.35)
    r_slow = _ar1_vec(rng, win_len, 1, n_syn, 0.80)
    r_fast = _ar1_vec(rng, win_len, 1, n_syn, 0.35)
    resid = (0.14 * r_slow + 0.10 * r_fast) * sigma

    # ---- compose ----
    base = level0 + lvl + trend + seas + resid

    # per-window global scale jitter
    scale_j = rng.uniform(0.9, 1.1, size=(n_syn, 1, 1))
    base = base * scale_j

    # broadcast to C channels (identical dynamics per channel; C=1 here)
    if c_dim > 1:
        base = np.repeat(base, c_dim, axis=2)

    out = base.astype(np.float32)
    out = np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
    if not np.all(np.isfinite(out)) or float(out.std()) <= 1e-4:
        out = (out + rng.normal(0.0, 0.1, size=out.shape)).astype(np.float32)
    return out
