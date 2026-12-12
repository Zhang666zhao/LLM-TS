import math
import numpy as np


def _ar1_vec(rng, n, c, n_syn, phi):
    """Vectorized AR(1) along time axis: shape (n_syn, n, c), unit-variance innovations."""
    eps = rng.normal(0.0, 1.0, size=(n_syn, n, c))
    out = np.empty_like(eps)
    prev = rng.normal(0.0, 1.0, size=(n_syn, 1, c))
    a = math.sqrt(max(1e-6, 1.0 - phi * phi))
    for i in range(n):
        prev = phi * prev + a * eps[:, i:i + 1, :]
        out[:, i:i + 1, :] = prev
    return out


def _harmonic_seasonal(rng, t, p1, p2, n_syn, c_dim, sigma):
    """Phase-randomized multi-harmonic seasonal with calibrated amplitude decay.

    Harmonics of p1 (1..4) and p2 (1..2) with amplitudes decaying as 1/k^alpha.
    """
    k1 = np.array([1, 2, 3, 4], dtype=np.float64)
    k2 = np.array([1, 2], dtype=np.float64)
    w1 = 1.0 / np.power(k1, 1.10)
    w2 = 0.45 / np.power(k2, 1.10)
    w1 = w1 / np.sqrt(np.sum(w1 ** 2))
    w2 = w2 / np.sqrt(np.sum(w2 ** 2))

    # per-window, per-channel phases and amplitude jitter
    ph1 = rng.uniform(0.0, 2.0 * math.pi, size=(n_syn, 1, len(k1), c_dim))
    ph2 = rng.uniform(0.0, 2.0 * math.pi, size=(n_syn, 1, len(k2), c_dim))
    j1 = rng.uniform(0.85, 1.15, size=(n_syn, 1, len(k1), c_dim))
    j2 = rng.uniform(0.85, 1.15, size=(n_syn, 1, len(k2), c_dim))

    # t shape (1, win_len, 1) -> broadcast to (n_syn, win_len, K, c_dim)
    t_b = t[:, :, None, :]  # (1, win_len, 1, 1)

    ang1 = 2.0 * math.pi * k1[None, None, :, None] * t_b / float(p1) + ph1
    ang2 = 2.0 * math.pi * k2[None, None, :, None] * t_b / float(p2) + ph2

    # weighted harmonic contributions, summed over harmonic axis
    s1 = np.sum((w1[None, None, :, None] * j1) * np.sin(ang1), axis=2)
    s2 = np.sum((w2[None, None, :, None] * j2) * np.sin(ang2), axis=2)

    s = s1 + s2
    sd = s.std(axis=1, keepdims=True) + 1e-8
    s = s / sd
    amp = rng.uniform(0.75, 1.05, size=(n_syn, 1, c_dim)) * sigma
    return s * amp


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
    t = np.arange(win_len, dtype=np.float64)[None, :, None]

    h = history_norm.astype(np.float64)

    # ---- causal scale/level estimation (detrended) ----
    if n_hist >= 3:
        idx = np.arange(n_hist, dtype=np.float64)
        lin = np.polyfit(idx, h[:, 0], 1)
        resid_h = h[:, 0] - np.polyval(lin, idx)
        detrended = resid_h
    else:
        resid_h = h[:, 0] - h[:, 0].mean()
        detrended = resid_h
    sigma = float(np.std(resid_h)) + 1e-6
    level0 = float(np.mean(h[:, 0]))

    # ---- estimate real ac1 of detrended history to set AR(1) phi ----
    if detrended.shape[0] >= 3:
        d = detrended - detrended.mean()
        denom = float(np.sum(d * d)) + 1e-9
        ac1 = float(np.sum(d[1:] * d[:-1]) / denom)
        phi = float(np.clip(ac1, 0.5, 0.95))
    else:
        phi = 0.86

    # ---- seasonal (phase-randomized multi-harmonic, calibrated decay) ----
    seasonal = _harmonic_seasonal(rng, t, max(2, int(p1)), max(2, int(p2)),
                                  n_syn, c_dim, sigma)

    # ---- slow integrated level (random walk with mean-reversion) ----
    slow_phi = 0.99
    slow = _ar1_vec(rng, win_len, c_dim, n_syn, slow_phi)
    slow = slow * (0.10 * sigma)
    slow = slow - slow.mean(axis=1, keepdims=True)

    # ---- short-memory AR(1) residual (ac1 matched to real) ----
    resid = _ar1_vec(rng, win_len, c_dim, n_syn, phi)
    resid = resid * (0.16 * sigma)

    # ---- per-window global level jitter (zero-mean across batch) ----
    lvl = rng.normal(0.0, 0.30 * sigma, size=(n_syn, 1, c_dim))
    lvl = lvl - lvl.mean(axis=0, keepdims=True)

    # ---- per-window global scale jitter ----
    scale_j = rng.uniform(0.92, 1.08, size=(n_syn, 1, c_dim))

    # ---- compose: single continuous trajectory ----
    base = (level0 + lvl + seasonal + slow + resid) * scale_j

    out = base.astype(np.float32)
    out = np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
    if not np.all(np.isfinite(out)) or float(out.std()) <= 1e-4:
        out = (out + rng.normal(0.0, 0.1, size=out.shape)).astype(np.float32)
    return out
