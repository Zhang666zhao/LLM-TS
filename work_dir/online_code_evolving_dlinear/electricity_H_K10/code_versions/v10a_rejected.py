import math
import numpy as np


def _ar1_vec(rng, n, c, n_syn, phi, sd=1.0):
    """Vectorized AR(1) along time, shape (n_syn, n, c), stationary unit-ish variance."""
    eps = rng.normal(0.0, 1.0, size=(n_syn, n, c))
    out = np.empty_like(eps)
    prev = rng.normal(0.0, 1.0, size=(n_syn, 1, c)) * sd
    s = math.sqrt(max(1e-6, 1.0 - phi * phi)) * sd
    for i in range(n):
        prev = phi * prev + s * eps[:, i:i + 1, :]
        out[:, i:i + 1, :] = prev
    return out


def _estimate_spectrum(history_norm):
    """Causal estimate of detrended power spectrum shape (normalized)."""
    h = history_norm[:, 0].astype(np.float64)
    n = h.shape[0]
    if n < 8:
        return None
    idx = np.arange(n)
    lin = np.polyfit(idx, h, 1)
    resid = h - np.polyval(lin, idx)
    # simple periodogram
    f = np.fft.rfft(resid * np.hanning(n))
    psd = (np.abs(f) ** 2)
    psd[0] = 0.0
    return psd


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

    # ---- real ac1 estimate (causal) ----
    if n_hist >= 4:
        r = resid_h
        ac1_real = float(np.corrcoef(r[:-1], r[1:])[0, 1]) if np.std(r) > 1e-6 else 0.86
        ac1_real = float(np.clip(ac1_real, 0.5, 0.95))
    else:
        ac1_real = 0.86

    # ---- build multi-harmonic seasonal with calibrated amplitude decay ----
    # Target: ac_p1 ~ 0.887, ac_p1_half ~ -0.54 (asymmetric half-cycle)
    # Use harmonics of p1 with alternating-sign structure to create asymmetry.
    p1f = float(max(2, int(p1)))
    p2f = float(max(2, int(p2)))

    # harmonic amplitudes for p1: fundamental dominant, 2nd harmonic negative-ish
    # (asymmetric shape -> ac at half period negative)
    # We construct: sum_k A_k * cos(2*pi*k*t/p1 + phi_k)
    # with per-window random phases phi_k, but amplitudes fixed to shape.
    n_h1 = 4
    n_h2 = 3

    # amplitude decay: A_k ~ 1/k^alpha, with alpha ~ 1.1
    alpha = 1.1
    k1 = np.arange(1, n_h1 + 1, dtype=np.float64)
    amp1_base = 1.0 / (k1 ** alpha)
    amp1_base = amp1_base / np.sqrt(np.sum(amp1_base ** 2))  # unit rms

    k2 = np.arange(1, n_h2 + 1, dtype=np.float64)
    amp2_base = 1.0 / (k2 ** alpha)
    amp2_base = amp2_base / np.sqrt(np.sum(amp2_base ** 2))

    # per-window random phases (independent per harmonic, per channel)
    ph1 = rng.uniform(0.0, 2.0 * math.pi, size=(n_syn, n_h1, c_dim))
    ph2 = rng.uniform(0.0, 2.0 * math.pi, size=(n_syn, n_h2, c_dim))

    # per-window amplitude jitter (multiplicative, mild)
    aj1 = rng.uniform(0.85, 1.15, size=(n_syn, 1, c_dim))
    aj2 = rng.uniform(0.85, 1.15, size=(n_syn, 1, c_dim))

    # seasonal strength: p1 dominant, p2 secondary
    # total seasonal std should be ~ sigma * ~0.9 (real ac_p1 high)
    s1_amp = 0.85 * sigma
    s2_amp = 0.30 * sigma

    seas = np.zeros((n_syn, win_len, c_dim), dtype=np.float64)
    for k in range(n_h1):
        arg = 2.0 * math.pi * (k + 1) * t / p1f + ph1[:, k:k + 1, :]
        seas += (amp1_base[k] * s1_amp * aj1) * np.cos(arg)
    for k in range(n_h2):
        arg = 2.0 * math.pi * (k + 1) * t / p2f + ph2[:, k:k + 1, :]
        seas += (amp2_base[k] * s2_amp * aj2) * np.cos(arg)

    # ---- slow integrated AR(1) level (captures slow_ma_var_ratio ~ 0.07) ----
    # integrate a low-phi AR(1) to get slow drift
    phi_slow = 0.95
    slow = _ar1_vec(rng, win_len, c_dim, n_syn, phi_slow, sd=1.0)
    # integrate (cumulative sum) then detrend per window to remove drift bias
    slow_int = np.cumsum(slow, axis=1)
    # remove per-window linear trend so no one-sided offset
    tt = np.arange(win_len, dtype=np.float64)[None, :, None]
    tt_mean = tt.mean()
    tt_var = float(np.var(tt))
    # linear detrend: slow_int - (a + b*t)
    si_mean = slow_int.mean(axis=1, keepdims=True)
    cov = ((tt - tt_mean) * (slow_int - si_mean)).mean(axis=1, keepdims=True)
    slope_si = cov / (tt_var + 1e-9)
    slow_int = slow_int - si_mean - slope_si * (tt - tt_mean)
    # normalize to target slow amplitude
    slow_sd = slow_int.std(axis=1, keepdims=True) + 1e-8
    slow_amp = 0.22 * sigma
    slow_int = slow_int / slow_sd * slow_amp

    # ---- short-memory AR(1) residual with real ac1 ----
    phi_fast = float(np.clip(ac1_real, 0.5, 0.95))
    fast = _ar1_vec(rng, win_len, c_dim, n_syn, phi_fast, sd=1.0)
    fast_sd = fast.std(axis=1, keepdims=True) + 1e-8
    fast_amp = 0.20 * sigma
    fast = fast / fast_sd * fast_amp

    # ---- per-window level offset (zero-mean across batch) ----
    lvl = rng.normal(0.0, 0.30 * sigma, size=(n_syn, 1, c_dim))
    lvl = lvl - lvl.mean(axis=0, keepdims=True)

    # ---- compose single continuous trajectory ----
    base = level0 + lvl + seas + slow_int + fast

    # per-window global scale jitter (mild)
    scale_j = rng.uniform(0.92, 1.08, size=(n_syn, 1, c_dim))
    base = base * scale_j

    out = base.astype(np.float32)
    out = np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
    if not np.all(np.isfinite(out)) or float(out.std()) <= 1e-4:
        out = (out + rng.normal(0.0, 0.1, size=out.shape)).astype(np.float32)
    return out
