import math
import numpy as np


def _estimate_daily_profile(hist, p1, c_dim):
    """Estimate per-channel mean diurnal waveform (length p1) via phase-binned
    averaging + harmonic smoothing. Returns (profile (p1, C), amp (C), strength (C))."""
    n = hist.shape[0]
    x = hist - hist.mean(axis=0, keepdims=True)
    # Phase index for each time step
    phase = (np.arange(n) % p1).astype(np.int64)
    # Bin average per channel
    prof = np.zeros((p1, c_dim))
    cnt = np.zeros(p1)
    np.add.at(cnt, phase, 1.0)
    for c in range(c_dim):
        np.add.at(prof[:, c], phase, x[:, c])
    cnt = np.maximum(cnt, 1.0)
    prof /= cnt[:, None]
    # Smooth profile with a small circular moving average to denoise
    k = max(3, p1 // 24)
    kernel = np.ones(k) / k
    # circular convolution
    prof_pad = np.concatenate([prof[-k:], prof, prof[:k]], axis=0)
    sm = np.apply_along_axis(lambda v: np.convolve(v, kernel, mode="valid"), 0, prof_pad)
    sm = sm[:p1]
    # Remove residual mean
    sm = sm - sm.mean(axis=0, keepdims=True)
    amp = np.sqrt(np.mean(sm ** 2, axis=0)) + 1e-9
    # Seasonal strength: variance explained by profile
    total_var = np.var(x, axis=0) + 1e-9
    strength = np.clip((amp ** 2) / total_var, 0.0, 1.0)
    return sm, amp, strength


def _ou_slow(rng, n, win_len, c_dim, ac1, scale):
    """Vectorized mean-reverting OU process (stationary AR(1) with zero mean).
    Shape (n, win_len, c_dim)."""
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

    # --- Robust per-channel stats ---
    mu = np.nanmean(hist, axis=0)
    sd = np.nanstd(hist, axis=0)
    sd = np.where(sd < 1e-3, 1.0, sd)

    # --- Lag-1 autocorrelation per channel ---
    ac1 = np.zeros(c_dim)
    for c in range(c_dim):
        x = hist[:, c] - mu[c]
        denom = np.sum(x * x) + 1e-9
        ac1[c] = np.clip(np.sum(x[1:] * x[:-1]) / denom, 0.5, 0.995)

    # --- Data-driven daily waveform ---
    prof, amp, strength = _estimate_daily_profile(hist, p1, c_dim)

    # --- Detrended residual covariance (cross-channel structure) ---
    # Remove daily profile from history to get residual
    n = hist.shape[0]
    phase = (np.arange(n) % p1).astype(np.int64)
    detrended = hist - mu[None, :] - prof[phase, :]
    # Covariance of detrended residuals
    if n > c_dim + 2:
        cov = np.cov(detrended.T) + 1e-6 * np.eye(c_dim)
    else:
        cov = np.diag(sd ** 2) * 0.1 + 1e-6 * np.eye(c_dim)
    # Cholesky factor for correlated noise
    try:
        L = np.linalg.cholesky(cov)
    except np.linalg.LinAlgError:
        L = np.diag(np.sqrt(np.maximum(np.diag(cov), 1e-6)))
    resid_std = np.sqrt(np.maximum(np.diag(cov), 1e-6))

    # --- Per-window random parameters (i.i.d. across n_syn) ---
    # Baseline offset: zero-mean, moderate spread (translation equivariance)
    base_off = rng.normal(0.0, 0.5, size=(n_syn, 1, c_dim)) * sd[None, None, :]

    # Random phase for daily profile (per window, per channel)
    ph1 = rng.uniform(0.0, p1, size=(n_syn, 1, c_dim))
    # Random phase for secondary period (weak)
    ph2 = rng.uniform(0.0, 2 * math.pi, size=(n_syn, 1, c_dim))

    # Amplitude modulation per window (log-normal)
    amp_mod = np.exp(rng.normal(0.0, 0.3, size=(n_syn, 1, c_dim)))

    # Slight period jitter
    p1_j = p1 * (1.0 + rng.normal(0.0, 0.008, size=(n_syn, 1, c_dim)))
    p1_j = np.maximum(p1_j, 4.0)

    # --- Time axis ---
    t = np.arange(win_len, dtype=np.float64)[None, :, None]

    # --- Daily profile via linear interpolation of the estimated waveform ---
    # Map t -> fractional phase, then interpolate prof (circular)
    phase_t = (t + ph1) % p1_j  # (n_syn, win_len, C)
    # Normalize to [0, p1)
    phase_norm = (phase_t / p1_j) * p1  # in profile index units
    # Circular linear interpolation
    idx0 = np.floor(phase_norm).astype(np.int64) % p1
    idx1 = (idx0 + 1) % p1
    frac = phase_norm - np.floor(phase_norm)
    # Broadcast profile: prof is (p1, C) -> gather
    prof0 = prof[idx0, np.arange(c_dim)[None, None, :]]  # (n_syn, win_len, C)
    prof1 = prof[idx1, np.arange(c_dim)[None, None, :]]
    daily = (prof0 * (1.0 - frac) + prof1 * frac) * amp_mod

    # --- Secondary weak seasonal (long period) ---
    seas2 = np.sin(2 * math.pi * t / max(p2, 8) + ph2) * (0.15 * sd[None, None, :])

    # --- Slow OU component matched to slow_ma_var_ratio ---
    # slow_ma_var_ratio ~ variance of 25-step MA / total variance
    # For AR(1) with ac1, MA(25) variance ratio ~ (1+2*sum_{k=1}^{24}(1-k/25)*ac1^k)/25
    slow_ratio = np.zeros(c_dim)
    for c in range(c_dim):
        a = ac1[c]
        s = 1.0
        for k in range(1, 25):
            s += 2.0 * (1.0 - k / 25.0) * (a ** k)
        slow_ratio[c] = s / 25.0
    # Target slow variance fraction ~ 0.13 (typical); scale OU amplitude so
    # its MA variance matches. OU stationary var = scale^2.
    target_slow_var = 0.13 * sd ** 2
    ou_scale = np.sqrt(np.maximum(target_slow_var / np.maximum(slow_ratio, 1e-3), 1e-6))
    slow = _ou_slow(rng, n_syn, win_len, c_dim, ac1, ou_scale)

    # --- Correlated fast residual noise ---
    z = rng.normal(0.0, 1.0, size=(n_syn, win_len, c_dim))
    # Apply Cholesky: noise = z @ L^T
    fast = z @ L.T
    # Scale fast noise to a fraction of residual std
    fast = fast * (0.35 * resid_std[None, None, :] / np.maximum(resid_std[None, None, :], 1e-9))

    # --- Compose ---
    windows = base_off + daily + seas2 + slow + fast

    # --- Enforce finite & non-degenerate ---
    windows = np.nan_to_num(windows, nan=0.0, posinf=0.0, neginf=0.0)
    w_std = windows.std(axis=(1, 2), keepdims=True)
    bad = (w_std < 1e-4)
    if np.any(bad):
        windows = windows + rng.normal(0.0, 0.1, size=windows.shape) * bad

    return windows.astype(np.float32)
