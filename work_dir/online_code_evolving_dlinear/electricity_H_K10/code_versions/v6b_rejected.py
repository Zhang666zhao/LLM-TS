import math
import numpy as np


def _periodogram_amplitudes(h, period, n_harm):
    """Estimate harmonic amplitudes of `period` from detrended history via least squares."""
    n = h.shape[0]
    t = np.arange(n, dtype=np.float64)
    # detrend
    if n >= 3:
        lin = np.polyfit(t, h, 1)
        r = h - np.polyval(lin, t)
    else:
        r = h - h.mean()
    r = r - r.mean()
    amps = np.zeros(n_harm, dtype=np.float64)
    if n < 2 * period:
        # fallback: decay
        for k in range(n_harm):
            amps[k] = 1.0 / (k + 1.0)
        return amps
    for k in range(1, n_harm + 1):
        w = 2.0 * math.pi * k / float(period)
        s = np.sin(w * t)
        c = np.cos(w * t)
        # project
        a = float(np.dot(r, c)) / max(1e-9, float(np.dot(c, c)))
        b = float(np.dot(r, s)) / max(1e-9, float(np.dot(s, s)))
        amps[k - 1] = math.sqrt(a * a + b * b)
    return amps


def _ar2_noise(rng, n, n_syn, c, a1, a2, sigma):
    """Vectorized AR(2) with coefficients a1,a2 (stationary, unit-variance innovations)."""
    eps = rng.normal(0.0, 1.0, size=(n_syn, n, c))
    out = np.empty_like(eps)
    # stationary init
    var = sigma * sigma
    # approximate stationary std via Yule-Walker
    # r1 = a1/(1-a2), r0 = 1 -> var = sigma^2 * (1-a2)/((1+a2)*((1-a2)^2-a1^2))
    denom = (1.0 + a2) * ((1.0 - a2) ** 2 - a1 * a1)
    if denom <= 1e-6:
        denom = 1e-6
    stat_var = var * (1.0 - a2) / denom
    stat_sd = math.sqrt(max(1e-8, stat_var))
    prev1 = rng.normal(0.0, stat_sd, size=(n_syn, 1, c))
    prev2 = rng.normal(0.0, stat_sd, size=(n_syn, 1, c))
    for i in range(n):
        cur = a1 * prev1 + a2 * prev2 + sigma * eps[:, i:i + 1, :]
        out[:, i:i + 1, :] = cur
        prev2 = prev1
        prev1 = cur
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
        lin = np.polyfit(np.arange(n_hist), h[:, 0], 1)
        resid_h = h[:, 0] - np.polyval(lin, np.arange(n_hist))
    else:
        resid_h = h[:, 0] - h[:, 0].mean()
    sigma = float(np.std(resid_h)) + 1e-6
    level0 = float(np.mean(h[:, 0]))

    # ---- harmonic amplitudes from real spectrum ----
    n_h1 = 4
    n_h2 = 3
    amps1 = _periodogram_amplitudes(h[:, 0], max(2, int(p1)), n_h1)
    amps2 = _periodogram_amplitudes(h[:, 0], max(2, int(p2)), n_h2)

    # normalize so dominant p1 harmonic is ~sigma-scale
    if amps1.max() > 1e-9:
        amps1 = amps1 / amps1.max()
    else:
        amps1 = np.array([1.0, 0.5, 0.3, 0.2])
    if amps2.max() > 1e-9:
        amps2 = amps2 / amps2.max()
    else:
        amps2 = np.array([1.0, 0.6, 0.3])

    # ---- per-window random parameters ----
    # seasonal amplitudes per harmonic (per window, per channel, per harmonic)
    a1 = rng.uniform(0.55, 0.95, size=(n_syn, 1, c_dim, 1)) * sigma * amps1[None, None, None, :]
    a2 = rng.uniform(0.15, 0.40, size=(n_syn, 1, c_dim, 1)) * sigma * amps2[None, None, None, :]

    # phases per harmonic (independent across harmonics -> asymmetric shapes)
    ph1 = rng.uniform(0.0, 2.0 * math.pi, size=(n_syn, 1, c_dim, n_h1))
    ph2 = rng.uniform(0.0, 2.0 * math.pi, size=(n_syn, 1, c_dim, n_h2))

    # harmonic indices
    k1 = np.arange(1, n_h1 + 1, dtype=np.float64)[None, None, None, :]
    k2 = np.arange(1, n_h2 + 1, dtype=np.float64)[None, None, None, :]

    # ---- seasonal synthesis (joint over full horizon) ----
    # t: (1, win_len, 1) -> expand to (n_syn, win_len, c_dim, n_h)
    tt = t[:, :, :, None]
    arg1 = 2.0 * math.pi * k1 * tt / float(max(2, int(p1))) + ph1
    arg2 = 2.0 * math.pi * k2 * tt / float(max(2, int(p2))) + ph2
    seas = (a1 * np.sin(arg1)).sum(axis=-1) + (a2 * np.sin(arg2)).sum(axis=-1)

    # slow amplitude modulation
    mod_period = rng.uniform(2.0 * p2, 4.0 * p2, size=(n_syn, 1, c_dim))
    mod_phase = rng.uniform(0.0, 2.0 * math.pi, size=(n_syn, 1, c_dim))
    mod_depth = rng.uniform(0.05, 0.20, size=(n_syn, 1, c_dim))
    mod = 1.0 + mod_depth * np.sin(2.0 * math.pi * t / mod_period + mod_phase)
    seas = seas * mod

    # ---- per-window level offset (zero-mean across batch) ----
    lvl = rng.normal(0.0, 0.35 * sigma, size=(n_syn, 1, c_dim))
    lvl = lvl - lvl.mean(axis=0, keepdims=True)

    # ---- small linear trend (zero-mean) ----
    slope = rng.normal(0.0, 0.02 * sigma / max(1.0, win_len), size=(n_syn, 1, c_dim))
    slope = slope - slope.mean(axis=0, keepdims=True)
    trend = slope * t

    # ---- colored residual (AR(2) tuned to ac1~0.86, with p1-half anti-correlation) ----
    # AR(2) with a1=0.86, a2=-0.10 gives ac1~0.86 and slight negative ac2
    a1c = 0.86
    a2c = -0.10
    resid = _ar2_noise(rng, win_len, n_syn, c_dim, a1c, a2c, 1.0)
    resid = resid * (0.18 * sigma)

    # small white-noise floor to break over-smoothing
    white = rng.normal(0.0, 0.05 * sigma, size=(n_syn, win_len, c_dim))

    # ---- compose ----
    base = level0 + lvl + trend + seas + resid + white

    # per-window global scale jitter
    scale_j = rng.uniform(0.9, 1.1, size=(n_syn, 1, c_dim))
    base = base * scale_j

    out = base.astype(np.float32)
    out = np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
    if not np.all(np.isfinite(out)) or float(out.std()) <= 1e-4:
        out = (out + rng.normal(0.0, 0.1, size=out.shape)).astype(np.float32)
    return out
