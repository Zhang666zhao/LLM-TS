import math
import numpy as np


def _ar1_time(rng, n_syn, n, c, phi, scale):
    """Vectorized AR(1) along time, shape (n_syn, n, c); unit-variance output."""
    eps = rng.normal(0.0, 1.0, size=(n_syn, n, c))
    out = np.empty_like(eps)
    step = math.sqrt(max(1e-6, 1.0 - phi * phi))
    prev = rng.normal(0.0, 1.0, size=(n_syn, 1, c))
    for i in range(n):
        prev = phi * prev + step * eps[:, i:i + 1, :]
        out[:, i:i + 1, :] = prev
    sd = out.std(axis=1, keepdims=True) + 1e-8
    return out / sd * scale


def _estimate_spectrum(history_norm, p1, p2):
    """Return (sigma, level, harmonic_amps, ac1) from causal history."""
    h = history_norm[:, 0].astype(np.float64)
    n = h.shape[0]
    idx = np.arange(n)
    if n >= 8:
        coef = np.polyfit(idx, h, 1)
        trend = np.polyval(coef, idx)
        resid = h - trend
        level = float(np.mean(h))
    else:
        resid = h - h.mean()
        level = float(h.mean())
    sigma = float(np.std(resid)) + 1e-6

    if n >= 3 and sigma > 1e-6:
        r = resid - resid.mean()
        denom = float(np.sum(r * r)) + 1e-8
        ac1 = float(np.sum(r[1:] * r[:-1]) / denom)
    else:
        ac1 = 0.86
    ac1 = float(np.clip(ac1, 0.0, 0.99))

    def _harm_amps(period, max_k):
        period = max(2, int(period))
        amps = []
        for k in range(1, max_k + 1):
            w = 2.0 * math.pi * k / float(period)
            cs = np.cos(w * idx)
            sn = np.sin(w * idx)
            a = 2.0 / n * np.sum(resid * cs)
            b = 2.0 / n * np.sum(resid * sn)
            amps.append(math.sqrt(a * a + b * b))
        return np.array(amps, dtype=np.float64)

    amps1 = _harm_amps(p1, 4)
    amps2 = _harm_amps(p2, 3)
    return sigma, level, amps1, amps2, ac1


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
    t = np.arange(win_len, dtype=np.float64)[None, :, None]  # (1, W, 1)

    sigma, level0, amps1, amps2, ac1 = _estimate_spectrum(history_norm, p1, p2)

    # ---- harmonic frequency grid ----
    freqs1 = np.array([k / float(max(2, int(p1))) for k in range(1, 5)], dtype=np.float64)
    freqs2 = np.array([k / float(max(2, int(p2))) for k in range(1, 4)], dtype=np.float64)
    freqs = np.concatenate([freqs1, freqs2])  # cycles per step
    base_amps = np.concatenate([amps1, amps2])
    seasonal_share = 0.75
    target_var = seasonal_share * sigma * sigma
    raw_var = 0.5 * float(np.sum(base_amps * base_amps))
    if raw_var > 1e-8:
        scale_h = math.sqrt(target_var / raw_var)
    else:
        scale_h = 1.0
    base_amps = base_amps * scale_h

    # ---- per-window phase randomization ----
    n_h = freqs.shape[0]
    phases = rng.uniform(0.0, 2.0 * math.pi, size=(n_syn, 1, n_h, c_dim))
    amp_jit = np.exp(rng.normal(0.0, 0.18, size=(n_syn, 1, n_h, c_dim)))
    amps = base_amps[None, None, :, None] * amp_jit  # (n_syn, 1, n_h, c)

    # seasonal: sum_k amps * cos(2*pi*freq_k*t + phase_k)
    ang = 2.0 * math.pi * freqs[None, :, None] * t  # (1, n_h, W)
    ang = ang.transpose(0, 2, 1)  # (1, W, n_h)
    ang = ang[:, :, :, None] + phases  # (n_syn, W, n_h, c)
    seas = np.einsum('swhc,shc->swc', np.cos(ang), amps[:, 0, :, :])  # (n_syn, W, c)

    # ---- slow mean-reverting OU drift (stationary, no runaway) ----
    slow_phi = 0.985
    slow_noise = _ar1_time(rng, n_syn, win_len, c_dim, slow_phi, 1.0)
    slow_drift = slow_noise - slow_noise.mean(axis=1, keepdims=True)
    sd_slow = slow_drift.std(axis=1, keepdims=True) + 1e-8
    slow_drift = slow_drift / sd_slow
    slow_amp = 0.25 * sigma
    slow = slow_drift * slow_amp

    # ---- short-memory AR(1) residual ----
    phi_fast = float(np.clip(ac1, 0.3, 0.9))
    fast = _ar1_time(rng, n_syn, win_len, c_dim, phi_fast, 1.0)
    fast_amp = math.sqrt(0.1875) * sigma
    fast = fast * fast_amp

    # ---- per-window level offset (zero-mean across batch) ----
    lvl = rng.normal(0.0, 0.30 * sigma, size=(n_syn, 1, c_dim))
    lvl = lvl - lvl.mean(axis=0, keepdims=True)

    # ---- per-window scale jitter ----
    scale_j = np.exp(rng.normal(0.0, 0.10, size=(n_syn, 1, c_dim)))

    base = level0 + lvl + seas + slow + fast
    base = base * scale_j

    out = base.astype(np.float32)
    out = np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
    if not np.all(np.isfinite(out)) or float(out.std()) <= 1e-4:
        out = (out + rng.normal(0.0, 0.1, size=out.shape)).astype(np.float32)
    return out
