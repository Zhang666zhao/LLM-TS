import math
import numpy as np


def _ar1_noise(rng, n, c, n_syn, phi):
    """Vectorized AR(1) process along time: shape (n_syn, n, c)."""
    # innovations
    eps = rng.normal(0.0, 1.0, size=(n_syn, n, c))
    out = np.empty_like(eps)
    prev = rng.normal(0.0, 1.0, size=(n_syn, 1, c)) / math.sqrt(max(1e-6, 1.0 - phi * phi))
    # sequential over time (short loop over n, fine)
    for i in range(n):
        prev = phi * prev + math.sqrt(max(1e-6, 1.0 - phi * phi)) * eps[:, i:i + 1, :]
        out[:, i:i + 1, :] = prev
    # normalize per-window per-channel
    sd = out.std(axis=1, keepdims=True) + 1e-8
    return out / sd


def _folded_template(history_norm, period):
    """Extract a shape template of length `period` by folding history (mean over cycles)."""
    h = history_norm[:, 0].astype(np.float64)
    n = h.shape[0]
    if n < period * 2:
        # fallback: simple sinusoid
        t = np.arange(period)
        return np.sin(2.0 * math.pi * t / period)
    # detrend
    idx = np.arange(n)
    lin = np.polyfit(idx, h, 1)
    resid = h - np.polyval(lin, idx)
    # fold
    n_cyc = n // period
    fold = np.zeros(period, dtype=np.float64)
    for k in range(n_cyc):
        fold += resid[k * period:(k + 1) * period]
    fold /= float(n_cyc)
    fold = fold - fold.mean()
    sd = fold.std() + 1e-8
    return fold / sd


def _template_wave(template, t, phase, period):
    """Evaluate a phase-shifted, continuous periodic wave from a discrete template."""
    # template has length `period`; interpolate at fractional index
    L = template.shape[0]
    idx = (t - phase) * (L / float(period))
    idx = np.mod(idx, L)
    i0 = np.floor(idx).astype(np.int64)
    i1 = (i0 + 1) % L
    frac = idx - np.floor(idx)
    return template[i0] * (1.0 - frac) + template[i1] * frac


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

    # ---- estimate scale & level from causal history ----
    if n_hist >= 3:
        lin = np.polyfit(np.arange(n_hist), h[:, 0], 1)
        resid_h = h[:, 0] - np.polyval(lin, np.arange(n_hist))
    else:
        resid_h = h[:, 0] - h[:, 0].mean()
    sigma = float(np.std(resid_h)) + 1e-6
    level0 = float(np.mean(h[:, 0]))

    # ---- build shape templates from folded history ----
    tmpl1 = _folded_template(history_norm, max(2, int(p1)))
    tmpl2 = _folded_template(history_norm, max(2, int(p2)))

    # ---- per-window random parameters ----
    ph1 = rng.uniform(0.0, float(p1), size=(n_syn, 1, c_dim))
    ph2 = rng.uniform(0.0, float(p2), size=(n_syn, 1, c_dim))

    # amplitudes: p1 dominant, p2 secondary
    a1 = rng.uniform(0.55, 0.95, size=(n_syn, 1, c_dim)) * sigma
    a2 = rng.uniform(0.15, 0.40, size=(n_syn, 1, c_dim)) * sigma

    # slowly varying amplitude modulation
    mod_period = rng.uniform(2.0 * p2, 4.0 * p2, size=(n_syn, 1, c_dim))
    mod_phase = rng.uniform(0.0, 2.0 * math.pi, size=(n_syn, 1, c_dim))
    mod_depth = rng.uniform(0.05, 0.20, size=(n_syn, 1, c_dim))
    mod = 1.0 + mod_depth * np.sin(2.0 * math.pi * t / mod_period + mod_phase)

    # per-window level offset (zero-mean across batch)
    lvl = rng.normal(0.0, 0.35 * sigma, size=(n_syn, 1, c_dim))
    lvl = lvl - lvl.mean(axis=0, keepdims=True)

    # per-window small linear trend (zero-mean)
    slope = rng.normal(0.0, 0.02 * sigma / max(1.0, win_len), size=(n_syn, 1, c_dim))
    slope = slope - slope.mean(axis=0, keepdims=True)
    trend = slope * t

    # ---- seasonal from templates (shape-preserving, phase randomized) ----
    # broadcast template evaluation: t is (1, win_len, 1), phases are (n_syn,1,c)
    # _template_wave needs 2D indexing; do it per-channel (c is small)
    seas = np.zeros((n_syn, win_len, c_dim), dtype=np.float64)
    for ch in range(c_dim):
        tt = t[:, :, 0]  # (1, win_len)
        s1 = _template_wave(tmpl1, tt, ph1[:, 0, ch:ch + 1], float(p1))  # (n_syn, win_len)
        s2 = _template_wave(tmpl2, tt, ph2[:, 0, ch:ch + 1], float(p2))
        seas[:, :, ch] = a1[:, 0, ch:ch + 1] * s1 + a2[:, 0, ch:ch + 1] * s2
    seas = seas * mod

    # ---- AR(1) colored residual with realistic autocorrelation ----
    # target ac1 ~ 0.86 -> phi ~ 0.86
    phi = 0.86
    resid_noise = _ar1_noise(rng, win_len, c_dim, n_syn, phi)
    resid_noise = resid_noise * (0.18 * sigma)

    # ---- compose ----
    base = level0 + lvl + trend + seas + resid_noise

    # per-window global scale jitter
    scale_j = rng.uniform(0.9, 1.1, size=(n_syn, 1, c_dim))
    base = base * scale_j

    out = base.astype(np.float32)
    out = np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
    if not np.all(np.isfinite(out)) or float(out.std()) <= 1e-4:
        out = (out + rng.normal(0.0, 0.1, size=out.shape)).astype(np.float32)
    return out
