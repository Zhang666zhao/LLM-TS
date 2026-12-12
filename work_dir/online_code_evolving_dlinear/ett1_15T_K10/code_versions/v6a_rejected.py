import math
import numpy as np


def _estimate_profile(hist, p1, c_dim):
    """Phase-binned mean waveform (length p1) per channel, harmonic-smoothed."""
    n = hist.shape[0]
    x = hist - hist.mean(axis=0, keepdims=True)
    phase = (np.arange(n) % p1).astype(np.int64)
    prof = np.zeros((p1, c_dim))
    cnt = np.zeros(p1)
    np.add.at(cnt, phase, 1.0)
    for c in range(c_dim):
        np.add.at(prof[:, c], phase, x[:, c])
    cnt = np.maximum(cnt, 1.0)
    prof /= cnt[:, None]
    # Harmonic smoothing via FFT (keep fundamental + 2 harmonics)
    F = np.fft.rfft(prof, axis=0)
    nk = F.shape[0]
    keep = np.zeros(nk, dtype=bool)
    keep[0] = True
    for k in (1, 2, 3):
        if k < nk:
            keep[k] = True
    F[~keep] = 0.0
    sm = np.fft.irfft(F, n=p1, axis=0)
    sm = sm - sm.mean(axis=0, keepdims=True)
    return sm


def _acf_at(hist, lag, mu):
    x = hist - mu[None, :]
    denom = np.sum(x * x, axis=0) + 1e-9
    if lag >= x.shape[0]:
        return np.zeros(x.shape[1])
    return np.sum(x[lag:] * x[:-lag], axis=0) / denom


def _ou_slow(rng, n, win_len, c_dim, ac1, scale):
    a = np.clip(ac1, 0.3, 0.999)[None, :]
    b = np.sqrt(np.maximum(1.0 - a * a, 1e-6)) * scale[None, :]
    innov = rng.normal(0.0, 1.0, size=(n, win_len, c_dim))
    out = np.empty((n, win_len, c_dim), dtype=np.float64)
    prev = rng.normal(0.0, 1.0, size=(n, c_dim)) * scale[None, :]
    out[:, 0, :] = prev
    for t in range(1, win_len):
        prev = a * prev + b * innov[:, t, :]
        out[:, t, :] = prev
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
    hist = np.asarray(history_norm, dtype=np.float64)
    n_hist, c_dim = hist.shape
    win_len = seq_len + pred_len

    mu = np.nanmean(hist, axis=0)
    sd = np.nanstd(hist, axis=0)
    sd = np.where(sd < 1e-3, 1.0, sd)

    # Per-channel lag-1 autocorrelation
    ac1 = np.clip(_acf_at(hist, 1, mu), 0.5, 0.995)

    # Per-channel seasonal strength at p1 (signed correlation of detrended signal at lag p1)
    ac_p1 = _acf_at(hist, p1, mu)

    # Data-driven waveform (fundamental + harmonics)
    prof = _estimate_profile(hist, p1, c_dim)  # (p1, C)
    prof_amp = np.sqrt(np.mean(prof ** 2, axis=0)) + 1e-9  # (C,)

    # Detrended residual covariance (cross-channel structure)
    n = hist.shape[0]
    phase = (np.arange(n) % p1).astype(np.int64)
    detrended = hist - mu[None, :] - prof[phase, :]
    if n > c_dim + 2:
        cov = np.cov(detrended.T) + 1e-6 * np.eye(c_dim)
    else:
        cov = np.diag(sd ** 2) * 0.1 + 1e-6 * np.eye(c_dim)
    try:
        L = np.linalg.cholesky(cov)
    except np.linalg.LinAlgError:
        L = np.diag(np.sqrt(np.maximum(np.diag(cov), 1e-6)))
    resid_std = np.sqrt(np.maximum(np.diag(cov), 1e-6))

    # --- Per-window random parameters (i.i.d. across n_syn) ---
    base_off = rng.normal(0.0, 0.5, size=(n_syn, 1, c_dim)) * sd[None, None, :]

    # Anchor seasonal phase to the causal phase at start_idx (small jitter)
    base_phase = float(start_idx % p1)
    ph1 = base_phase + rng.normal(0.0, 0.05 * p1, size=(n_syn, 1, c_dim))
    ph2 = rng.uniform(0.0, 2 * math.pi, size=(n_syn, 1, c_dim))

    amp_mod = np.exp(rng.normal(0.0, 0.25, size=(n_syn, 1, c_dim)))

    # Calibrate seasonal amplitude to observed ac_p1 (signed): weak/negative
    # seasonality channels get near-zero or sign-corrected amplitude.
    # ac_p1 ~ cos(2*pi*lag/p1) * (amp^2 / var). For lag=p1, cos=1, so
    # ac_p1 ~ amp^2/var. Use signed sqrt to preserve sign.
    target_amp = np.sqrt(np.abs(ac_p1)) * sd  # (C,)
    target_amp = np.where(ac_p1 < 0.0, -target_amp, target_amp)
    # Blend with data-driven profile amplitude (avoid degenerate zero)
    calib = 0.5 * target_amp + 0.5 * prof_amp * np.sign(ac_p1 + 1e-6)
    # Normalize profile to unit RMS then scale by calibrated amplitude
    prof_norm = prof / prof_amp[None, :]
    prof_scaled = prof_norm * calib[None, :]

    # Slight period jitter
    p1_j = p1 * (1.0 + rng.normal(0.0, 0.006, size=(n_syn, 1, c_dim)))
    p1_j = np.maximum(p1_j, 4.0)

    t = np.arange(win_len, dtype=np.float64)[None, :, None]

    # Daily profile via circular linear interpolation
    phase_t = (t + ph1) % p1_j
    phase_norm = (phase_t / p1_j) * p1
    idx0 = np.floor(phase_norm).astype(np.int64) % p1
    idx1 = (idx0 + 1) % p1
    frac = phase_norm - np.floor(phase_norm)
    prof0 = prof_scaled[idx0, np.arange(c_dim)[None, None, :]]
    prof1 = prof_scaled[idx1, np.arange(c_dim)[None, None, :]]
    daily = (prof0 * (1.0 - frac) + prof1 * frac) * amp_mod

    # Secondary weak seasonal (long period)
    seas2 = np.sin(2 * math.pi * t / max(p2, 8) + ph2) * (0.10 * sd[None, None, :])

    # Slow OU matched to ac1 and slow_ma_var_ratio
    slow_ratio = np.zeros(c_dim)
    for c in range(c_dim):
        a = ac1[c]
        s = 1.0
        for k in range(1, 25):
            s += 2.0 * (1.0 - k / 25.0) * (a ** k)
        slow_ratio[c] = s / 25.0
    # Target slow variance fraction: use observed slow_ma_var_ratio proxy
    # (approximate as (1-ac1^2) residual share; use 0.15 typical)
    target_slow_var = 0.15 * sd ** 2
    ou_scale = np.sqrt(np.maximum(target_slow_var / np.maximum(slow_ratio, 1e-3), 1e-6))
    slow = _ou_slow(rng, n_syn, win_len, c_dim, ac1, ou_scale)

    # Correlated fast residual noise
    z = rng.normal(0.0, 1.0, size=(n_syn, win_len, c_dim))
    fast = z @ L.T
    fast = fast * (0.30 * resid_std[None, None, :] / np.maximum(resid_std[None, None, :], 1e-9))

    windows = base_off + daily + seas2 + slow + fast

    windows = np.nan_to_num(windows, nan=0.0, posinf=0.0, neginf=0.0)
    w_std = windows.std(axis=(1, 2), keepdims=True)
    bad = (w_std < 1e-4)
    if np.any(bad):
        windows = windows + rng.normal(0.0, 0.1, size=windows.shape) * bad

    return windows.astype(np.float32)
