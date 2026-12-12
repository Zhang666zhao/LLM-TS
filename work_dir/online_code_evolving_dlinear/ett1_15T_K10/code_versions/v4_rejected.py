import math
import numpy as np


def _estimate_profile(hist, p1, c_dim):
    """Phase-binned mean waveform (length p1) per channel, harmonic-smoothed.
    Returns profile (p1, C) zero-mean, and per-channel seasonal amplitude."""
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
    # circular smoothing
    k = max(3, p1 // 24)
    kernel = np.ones(k) / k
    prof_pad = np.concatenate([prof[-k:], prof, prof[:k]], axis=0)
    sm = np.apply_along_axis(lambda v: np.convolve(v, kernel, mode="valid"), 0, prof_pad)
    sm = sm[:p1]
    sm = sm - sm.mean(axis=0, keepdims=True)
    amp = np.sqrt(np.mean(sm ** 2, axis=0)) + 1e-9
    return sm, amp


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

    # --- Per-channel lag-1 autocorrelation ---
    ac1 = np.zeros(c_dim)
    for c in range(c_dim):
        x = hist[:, c] - mu[c]
        denom = np.sum(x * x) + 1e-9
        ac1[c] = np.clip(np.sum(x[1:] * x[:-1]) / denom, 0.5, 0.995)

    # --- Per-channel seasonal autocorrelation at lag p1 (signed) ---
    ac_p1 = np.zeros(c_dim)
    for c in range(c_dim):
        x = hist[:, c] - mu[c]
        if n_hist > p1 + 2:
            denom = np.sum(x * x) + 1e-9
            ac_p1[c] = np.sum(x[p1:] * x[:-p1]) / denom
        else:
            ac_p1[c] = 0.0

    # --- Per-channel slow_ma_var_ratio (variance of 25-step MA / total) ---
    slow_ratio = np.zeros(c_dim)
    for c in range(c_dim):
        x = hist[:, c] - mu[c]
        if n_hist > 30:
            k = 25
            cs = np.cumsum(np.concatenate([[0.0], x]))
            ma = (cs[k:] - cs[:-k]) / k
            slow_ratio[c] = np.var(ma) / (np.var(x) + 1e-9)
        else:
            slow_ratio[c] = 0.13
    slow_ratio = np.clip(slow_ratio, 0.02, 0.9)

    # --- Data-driven seasonal waveform ---
    prof, prof_amp = _estimate_profile(hist, p1, c_dim)

    # --- Detrended residual covariance ---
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

    # --- Calibrate seasonal amplitude to observed ac_p1 ---
    # ac_p1 ~ (seasonal_var / total_var) * cos(phase coherence). We use the
    # signed ac_p1 to set a signed seasonal amplitude scale per channel.
    # If ac_p1 <= 0, shrink seasonal energy strongly (ch4-ch6).
    total_var = sd ** 2 + 1e-9
    seasonal_frac = np.clip(np.abs(ac_p1), 0.0, 0.95)
    # signed scale: positive ac_p1 -> positive waveform, negative -> flipped
    sign = np.where(ac_p1 >= 0.0, 1.0, -1.0)
    # target seasonal amplitude (rms) so that seasonal_var/total_var ~ seasonal_frac
    target_seasonal_rms = np.sqrt(seasonal_frac * total_var)
    # scale profile so its rms matches target
    prof_scale = target_seasonal_rms / np.maximum(prof_amp, 1e-9)
    prof_scale = prof_scale * sign

    # --- Per-window random parameters ---
    base_off = rng.normal(0.0, 0.5, size=(n_syn, 1, c_dim)) * sd[None, None, :]

    # Shared per-window phase offset (same across channels) + small per-channel jitter
    ph_shared = rng.uniform(0.0, p1, size=(n_syn, 1, 1))
    ph_jitter = rng.normal(0.0, 0.02 * p1, size=(n_syn, 1, c_dim))
    ph1 = ph_shared + ph_jitter

    # Mild amplitude modulation (log-normal, tighter than before)
    amp_mod = np.exp(rng.normal(0.0, 0.15, size=(n_syn, 1, c_dim)))

    # Small period jitter
    p1_j = p1 * (1.0 + rng.normal(0.0, 0.004, size=(n_syn, 1, c_dim)))
    p1_j = np.maximum(p1_j, 4.0)

    t = np.arange(win_len, dtype=np.float64)[None, :, None]

    # --- Seasonal waveform via circular linear interpolation ---
    phase_t = (t + ph1) % p1_j
    phase_norm = (phase_t / p1_j) * p1
    idx0 = np.floor(phase_norm).astype(np.int64) % p1
    idx1 = (idx0 + 1) % p1
    frac = phase_norm - np.floor(phase_norm)
    ch_idx = np.arange(c_dim)[None, None, :]
    prof0 = prof[idx0, ch_idx]
    prof1 = prof[idx1, ch_idx]
    daily = (prof0 * (1.0 - frac) + prof1 * frac) * prof_scale[None, None, :] * amp_mod

    # --- Secondary weak seasonal (long period) ---
    ph2 = rng.uniform(0.0, 2 * math.pi, size=(n_syn, 1, c_dim))
    seas2 = np.sin(2 * math.pi * t / max(p2, 8) + ph2) * (0.08 * sd[None, None, :])

    # --- Slow OU component calibrated per-channel to slow_ratio ---
    # For AR(1) with ac1, MA(25) variance ratio ~ (1+2*sum_{k=1}^{24}(1-k/25)*ac1^k)/25
    ma_ratio = np.zeros(c_dim)
    for c in range(c_dim):
        a = ac1[c]
        s = 1.0
        for k in range(1, 25):
            s += 2.0 * (1.0 - k / 25.0) * (a ** k)
        ma_ratio[c] = s / 25.0
    # We want slow OU variance such that its MA variance fraction matches slow_ratio.
    # OU stationary var = scale^2; MA var = scale^2 * ma_ratio.
    # So scale^2 = slow_ratio * total_var / ma_ratio.
    ou_scale = np.sqrt(np.maximum(slow_ratio * total_var / np.maximum(ma_ratio, 1e-3), 1e-6))
    slow = _ou_slow(rng, n_syn, win_len, c_dim, ac1, ou_scale)

    # --- Correlated fast residual noise ---
    z = rng.normal(0.0, 1.0, size=(n_syn, win_len, c_dim))
    fast = z @ L.T
    # Scale fast noise to fill remaining variance budget
    # Remaining variance after seasonal + slow: max(total_var - seasonal_var - slow_var, small)
    seasonal_var = (prof_scale ** 2) * (prof_amp ** 2)
    slow_var = ou_scale ** 2
    remaining = np.maximum(total_var - seasonal_var - slow_var, 0.05 * total_var)
    fast_scale = np.sqrt(remaining) / np.maximum(resid_std, 1e-9)
    fast = fast * fast_scale[None, None, :]

    # --- Compose ---
    windows = base_off + daily + seas2 + slow + fast

    windows = np.nan_to_num(windows, nan=0.0, posinf=0.0, neginf=0.0)
    w_std = windows.std(axis=(1, 2), keepdims=True)
    bad = (w_std < 1e-4)
    if np.any(bad):
        windows = windows + rng.normal(0.0, 0.1, size=windows.shape) * bad

    return windows.astype(np.float32)
