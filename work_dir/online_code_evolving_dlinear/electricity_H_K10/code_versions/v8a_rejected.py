import math
import numpy as np


def _ar1(rng, n, c, n_syn, phi):
    """Vectorized AR(1) along time, unit-variance, shape (n_syn, n, c)."""
    eps = rng.normal(0.0, 1.0, size=(n_syn, n, c))
    out = np.empty_like(eps)
    s = math.sqrt(max(1e-6, 1.0 - phi * phi))
    prev = rng.normal(0.0, 1.0, size=(n_syn, 1, c))
    for i in range(n):
        prev = phi * prev + s * eps[:, i:i + 1, :]
        out[:, i:i + 1, :] = prev
    sd = out.std(axis=1, keepdims=True) + 1e-8
    return out / sd


def _harmonic_cycle(t, period, amps, phases):
    """Sum of harmonics of `period` with per-window amps/phases.

    t: (1, T, 1); amps: (n_syn, K, c); phases: (n_syn, K, c).
    Returns (n_syn, T, c).
    """
    n_syn, K, c = amps.shape
    T = t.shape[1]
    out = np.zeros((n_syn, T, c), dtype=np.float64)
    for k in range(K):
        h = k + 1
        w = 2.0 * math.pi * h / float(period)
        a = amps[:, k:k + 1, :]           # (n_syn,1,c)
        ph = phases[:, k:k + 1, :]        # (n_syn,1,c)
        out += a * np.sin(w * t + ph)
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

    # ---- causal scale / level estimates ----
    if n_hist >= 4:
        idx = np.arange(n_hist)
        lin = np.polyfit(idx, h[:, 0], 1)
        resid_h = h[:, 0] - np.polyval(lin, idx)
    else:
        resid_h = h[:, 0] - h[:, 0].mean()
    sigma = float(np.std(resid_h)) + 1e-6
    level0 = float(np.mean(h[:, 0]))

    # ---- estimate real ac1 and ac_p1 to calibrate ----
    if n_hist > 2:
        r = resid_h - resid_h.mean()
        denom = float(np.dot(r, r)) + 1e-9
        ac1 = float(np.dot(r[1:], r[:-1])) / denom
        ac1 = min(max(ac1, 0.5), 0.95)
    else:
        ac1 = 0.86
    if n_hist > p1:
        r = resid_h - resid_h.mean()
        denom = float(np.dot(r, r)) + 1e-9
        acp1 = float(np.dot(r[p1:], r[:-p1])) / denom
        acp1 = min(max(acp1, 0.5), 0.95)
    else:
        acp1 = 0.89

    # ---- per-window random parameters ----
    # seasonal amplitude: p1 dominant, p2 secondary, calibrated so ac_p1 ~ acp1
    # ac_p1 of a sinusoid at p1 is 1; mixing with noise lowers it.
    # We use a seasonal amplitude fraction s.t. seasonal var / total var ~ acp1.
    seas_frac = math.sqrt(max(0.05, min(0.95, acp1)))  # seasonal std fraction
    a1 = rng.uniform(0.55, 0.85, size=(n_syn, 1, c_dim)) * sigma * seas_frac
    a2 = rng.uniform(0.15, 0.35, size=(n_syn, 1, c_dim)) * sigma * seas_frac

    # harmonic phases: fundamental + 2nd harmonic with asymmetric offset
    # to reproduce ac_p1_half ~ -0.54 (asymmetric cycle shape)
    ph1_1 = rng.uniform(0.0, 2.0 * math.pi, size=(n_syn, 1, c_dim))
    ph1_2 = rng.uniform(0.0, 2.0 * math.pi, size=(n_syn, 1, c_dim))
    ph2_1 = rng.uniform(0.0, 2.0 * math.pi, size=(n_syn, 1, c_dim))
    ph2_2 = rng.uniform(0.0, 2.0 * math.pi, size=(n_syn, 1, c_dim))

    # harmonic amplitude ratios (2nd harmonic ~0.35-0.55 of fundamental for asymmetry)
    r1_2 = rng.uniform(0.30, 0.55, size=(n_syn, 1, c_dim))
    r2_2 = rng.uniform(0.20, 0.40, size=(n_syn, 1, c_dim))

    # build seasonal via harmonics (continuous, phase-randomized)
    w1 = 2.0 * math.pi / float(p1)
    w2 = 2.0 * math.pi / float(p2)
    s1 = a1 * (np.sin(w1 * t + ph1_1) + r1_2 * np.sin(2.0 * w1 * t + ph1_2))
    s2 = a2 * (np.sin(w2 * t + ph2_1) + r2_2 * np.sin(2.0 * w2 * t + ph2_2))
    seas = s1 + s2

    # slow amplitude modulation (very mild, keeps stationarity)
    mod_period = rng.uniform(3.0 * p2, 6.0 * p2, size=(n_syn, 1, c_dim))
    mod_phase = rng.uniform(0.0, 2.0 * math.pi, size=(n_syn, 1, c_dim))
    mod_depth = rng.uniform(0.03, 0.12, size=(n_syn, 1, c_dim))
    mod = 1.0 + mod_depth * np.sin(2.0 * math.pi * t / mod_period + mod_phase)
    seas = seas * mod

    # ---- slow stochastic level: integrated AR(1) (random walk with mean reversion) ----
    # small variance so level wanders slowly across the window (realistic baseline drift)
    phi_slow = 0.98
    slow = _ar1(rng, win_len, c_dim, n_syn, phi_slow)
    slow_amp = rng.uniform(0.10, 0.22, size=(n_syn, 1, c_dim)) * sigma
    # integrate to get random-walk-like level (cumulative sum then demean)
    slow_lvl = np.cumsum(slow, axis=1)
    slow_lvl = slow_lvl - slow_lvl.mean(axis=1, keepdims=True)
    slow_lvl = slow_lvl / (slow_lvl.std(axis=1, keepdims=True) + 1e-8)
    slow_lvl = slow_lvl * slow_amp

    # ---- short-memory AR(1) residual with realistic ac1 ----
    phi_fast = min(max(ac1, 0.5), 0.92)
    fast = _ar1(rng, win_len, c_dim, n_syn, phi_fast)
    fast_amp = rng.uniform(0.10, 0.18, size=(n_syn, 1, c_dim)) * sigma
    fast = fast * fast_amp

    # ---- per-window level offset (zero-mean across batch, i.i.d. per window) ----
    lvl = rng.normal(0.0, 0.30 * sigma, size=(n_syn, 1, c_dim))
    lvl = lvl - lvl.mean(axis=0, keepdims=True)

    # ---- tiny per-window linear trend (zero-mean across batch) ----
    slope = rng.normal(0.0, 0.015 * sigma / max(1.0, win_len), size=(n_syn, 1, c_dim))
    slope = slope - slope.mean(axis=0, keepdims=True)
    trend = slope * t

    # ---- compose continuous trajectory ----
    base = level0 + lvl + trend + seas + slow_lvl + fast

    # per-window global scale jitter (mild)
    scale_j = rng.uniform(0.92, 1.08, size=(n_syn, 1, c_dim))
    base = base * scale_j

    out = base.astype(np.float32)
    out = np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
    if not np.all(np.isfinite(out)) or float(out.std()) <= 1e-4:
        out = (out + rng.normal(0.0, 0.1, size=out.shape)).astype(np.float32)
    return out
