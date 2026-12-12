import math
import numpy as np


def _ar1_vec(rng, n_syn, n, phi, sigma):
    """Vectorized AR(1) along time, shape (n_syn, n)."""
    eps = rng.normal(0.0, 1.0, size=(n_syn, n))
    out = np.empty((n_syn, n), dtype=np.float64)
    prev = rng.normal(0.0, sigma / math.sqrt(max(1e-6, 1.0 - phi * phi)), size=(n_syn,))
    s = sigma * math.sqrt(max(1e-6, 1.0 - phi * phi))
    for i in range(n):
        prev = phi * prev + s * eps[:, i]
        out[:, i] = prev
    return out


def _integrated_ar1(rng, n_syn, n, phi, sigma):
    """Slow integrated AR(1) (random walk smoothed): cumulative sum of AR(1)."""
    ar = _ar1_vec(rng, n_syn, n, phi, sigma)
    out = np.cumsum(ar, axis=1)
    # detrend per-window to remove drift accumulation
    t = np.arange(n, dtype=np.float64)[None, :]
    tmean = t.mean()
    tc = t - tmean
    denom = float(np.sum(tc * tc)) + 1e-8
    slope = np.sum(out * tc, axis=1, keepdims=True) / denom
    out = out - slope * tc
    out = out - out.mean(axis=1, keepdims=True)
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

    # ---- causal scale & level estimation ----
    if n_hist >= 4:
        idx = np.arange(n_hist, dtype=np.float64)
        lin = np.polyfit(idx, h[:, 0], 1)
        resid_h = h[:, 0] - np.polyval(lin, idx)
    else:
        resid_h = h[:, 0] - h[:, 0].mean()
    sigma = float(np.std(resid_h)) + 1e-6
    level0 = float(np.mean(h[:, 0]))

    # ---- estimate real ac_p1 and ac_p1_half to calibrate harmonic decay ----
    ac_p1 = 0.887
    ac_half = -0.54
    if n_hist >= 2 * p1:
        r = resid_h - resid_h.mean()
        denom = float(np.sum(r * r)) + 1e-8
        ac_p1 = float(np.sum(r[:-p1] * r[p1:]) / denom)
        hp = max(1, p1 // 2)
        ac_half = float(np.sum(r[:-hp] * r[hp:]) / denom)
    ac_p1 = float(np.clip(ac_p1, 0.5, 0.98))
    ac_half = float(np.clip(ac_half, -0.85, 0.2))

    # ---- harmonic amplitude model for p1 seasonal ----
    # For a pure sinusoid at period p1: ac_p1 = 1, ac_half = cos(pi) = -1.
    # For a sum of harmonics with relative amplitude a_k (k=1..K):
    #   ac_p1 = sum a_k^2 / sum a_k^2 = 1 (all harmonics periodic at p1)
    #   ac_half = sum a_k^2 cos(pi k) / sum a_k^2 = (a1^2 - a2^2 + a3^2 - ...)/sum
    # So ac_half < 0 requires odd harmonics dominate. We solve for a2/a1 ratio.
    # Let r2 = a2^2 / a1^2. ac_half = (1 - r2 + r3^2/...)/(1 + r2 + ...)
    # Simplify: use K=2 harmonics. ac_half = (1 - r2)/(1 + r2) => r2 = (1 - ac_half)/(1 + ac_half)
    r2_sq = (1.0 - ac_half) / (1.0 + ac_half + 1e-6)
    r2_sq = float(np.clip(r2_sq, 0.0, 4.0))
    a2_rel = math.sqrt(r2_sq)  # relative amplitude of 2nd harmonic

    # ---- per-window phases (phase randomization) ----
    ph1 = rng.uniform(0.0, 2.0 * math.pi, size=(n_syn, 1, c_dim))
    ph2 = rng.uniform(0.0, 2.0 * math.pi, size=(n_syn, 1, c_dim))
    ph1b = rng.uniform(0.0, 2.0 * math.pi, size=(n_syn, 1, c_dim))
    ph2b = rng.uniform(0.0, 2.0 * math.pi, size=(n_syn, 1, c_dim))

    # ---- seasonal: harmonics of p1 (dominant) + harmonics of p2 (secondary) ----
    # p1 seasonal: fundamental + 2nd harmonic with calibrated ratio
    w1 = 2.0 * math.pi / float(max(2, p1))
    w1b = 2.0 * w1
    # p2 seasonal: fundamental + 2nd harmonic (p2 is slower, smaller amplitude)
    w2 = 2.0 * math.pi / float(max(2, p2))
    w2b = 2.0 * w2

    # amplitude scale: p1 dominant, p2 secondary
    a1 = rng.uniform(0.55, 0.85, size=(n_syn, 1, c_dim)) * sigma
    a2 = rng.uniform(0.20, 0.40, size=(n_syn, 1, c_dim)) * sigma

    # p1 seasonal with calibrated 2nd harmonic
    s1 = np.sin(w1 * t + ph1) + a2_rel * np.sin(w1b * t + ph1b)
    s1 = s1 / math.sqrt(1.0 + a2_rel * a2_rel)  # normalize variance

    # p2 seasonal (slower, secondary)
    s2 = np.sin(w2 * t + ph2) + 0.5 * np.sin(w2b * t + ph2b)
    s2 = s2 / math.sqrt(1.0 + 0.25)

    seas = a1 * s1 + a2 * s2

    # ---- slow integrated level (shared across window, no boundary offset) ----
    slow = _integrated_ar1(rng, n_syn, win_len, phi=0.92, sigma=1.0)
    slow = slow[:, :, None] * (0.30 * sigma)

    # ---- short-memory AR(1) residual ----
    fast = _ar1_vec(rng, n_syn, win_len, phi=0.55, sigma=1.0)
    fast = fast[:, :, None] * (0.15 * sigma)

    # ---- amplitude modulation (slow, continuous) ----
    mod_period = rng.uniform(2.0 * p2, 4.0 * p2, size=(n_syn, 1, c_dim))
    mod_phase = rng.uniform(0.0, 2.0 * math.pi, size=(n_syn, 1, c_dim))
    mod_depth = rng.uniform(0.05, 0.15, size=(n_syn, 1, c_dim))
    mod = 1.0 + mod_depth * np.sin(2.0 * math.pi * t / mod_period + mod_phase)

    # ---- compose single continuous trajectory ----
    base = level0 + seas * mod + slow + fast

    # per-window global scale jitter (applied to whole trajectory, not just y)
    scale_j = rng.uniform(0.92, 1.08, size=(n_syn, 1, c_dim))
    base = base * scale_j

    out = base.astype(np.float32)
    out = np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
    if not np.all(np.isfinite(out)) or float(out.std()) <= 1e-4:
        out = (out + rng.normal(0.0, 0.1, size=out.shape)).astype(np.float32)
    return out
