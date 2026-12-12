import math
import numpy as np


def _acf(x, max_lag):
    """Biased ACF of a 1D series up to max_lag."""
    x = x - x.mean()
    n = x.shape[0]
    denom = np.sum(x * x) + 1e-12
    out = np.zeros(max_lag + 1)
    for k in range(max_lag + 1):
        if k >= n:
            break
        out[k] = np.sum(x[: n - k] * x[k:]) / denom
    return out


def _fit_ar2_from_acf(r1, r2):
    """Solve Yule-Walker for AR(2) coefficients given r1, r2."""
    # r1 = a1 + a2*r1 ; r2 = a1*r1 + a2
    # => [1, r1; r1, 1] [a1; a2] = [r1; r2]
    det = 1.0 - r1 * r1
    if abs(det) < 1e-6:
        return 0.9, 0.0
    a1 = (r1 - r1 * r2) / det
    a2 = (r2 - r1 * r1) / det
    # Stabilize: clamp to stationarity region.
    a1 = float(np.clip(a1, -1.5, 1.5))
    a2 = float(np.clip(a2, -0.98, 0.98))
    # Ensure roots inside unit circle (rough check).
    if a1 + a2 >= 0.999:
        s = 0.999 / (a1 + a2)
        a1 *= s
        a2 *= s
    if a2 - a1 >= 0.999:
        s = 0.999 / (a2 - a1)
        a1 *= s
        a2 *= s
    return a1, a2


def _estimate_channel_stats(history_norm, p1, p2):
    n_hist, c_dim = history_norm.shape
    # Detrend with a long moving average.
    k = max(3, min(n_hist // 4, 2 * p1 + 1))
    if k % 2 == 0:
        k += 1
    pad = k // 2
    padded = np.pad(history_norm, ((pad, pad), (0, 0)), mode="edge")
    kernel = np.ones(k) / k
    trend = np.apply_along_axis(lambda v: np.convolve(v, kernel, mode="valid"), 0, padded)
    seasonal = history_norm - trend

    seas_std = np.std(seasonal, axis=0) + 1e-6
    trend_std = np.std(trend, axis=0) + 1e-6
    level = np.mean(history_norm, axis=0)

    t = np.arange(n_hist)
    amp1 = np.zeros(c_dim)
    amp2 = np.zeros(c_dim)
    for c in range(c_dim):
        s = seasonal[:, c]
        for period, store in ((p1, 0), (p2, 1)):
            if period <= 1:
                continue
            ph = 2 * math.pi * t / period
            A = np.stack([np.cos(ph), np.sin(ph)], axis=1)
            coef, *_ = np.linalg.lstsq(A, s, rcond=None)
            amp = math.sqrt(coef[0] ** 2 + coef[1] ** 2)
            if store == 0:
                amp1[c] = amp
            else:
                amp2[c] = amp

    # Per-channel AR(2) fit from ACF of the detrended seasonal residual.
    ar1 = np.zeros(c_dim)
    ar2 = np.zeros(c_dim)
    max_lag = max(2, min(p1, n_hist // 3))
    for c in range(c_dim):
        acf = _acf(seasonal[:, c], max_lag)
        r1 = float(np.clip(acf[1], -0.98, 0.98)) if max_lag >= 1 else 0.9
        r2 = float(np.clip(acf[2], -0.98, 0.98)) if max_lag >= 2 else r1 * r1
        a1, a2 = _fit_ar2_from_acf(r1, r2)
        ar1[c] = a1
        ar2[c] = a2

    # Noise std: residual after removing both sinusoids, scaled down.
    noise_std = np.maximum(seas_std * 0.55, 1e-3)

    # Cross-channel correlation of seasonal residuals (low-rank latent).
    if c_dim > 1 and n_hist > 4:
        corr = np.corrcoef(seasonal.T)
        corr = np.nan_to_num(corr, nan=0.0)
        np.fill_diagonal(corr, 1.0)
    else:
        corr = np.eye(c_dim)

    return level, trend_std, amp1, amp2, noise_std, seas_std, ar1, ar2, corr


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

    (level, trend_std, amp1, amp2, noise_std, seas_std,
     ar1, ar2, corr) = _estimate_channel_stats(history_norm, p1, p2)

    # --- Low-rank cross-channel latent (shared driver) ---
    # Cholesky of correlation matrix (regularized).
    corr_reg = corr + 1e-3 * np.eye(c_dim)
    try:
        L = np.linalg.cholesky(corr_reg)
    except np.linalg.LinAlgError:
        L = np.eye(c_dim)

    # --- Baseline offset: random level around observed mean ---
    base = level[None, :] + rng.normal(0.0, 1.0, size=(n_syn, c_dim)) * trend_std[None, :]

    # --- Slow OU baseline (mean-reverting, not integrated RW) ---
    # Generate OU via AR(1) with phi ~ 0.98 per channel, then smooth lightly.
    phi_ou = 0.98
    ou_eps = rng.normal(0.0, 1.0, size=(n_syn, win_len, c_dim))
    ou = np.empty_like(ou_eps)
    ou[:, 0, :] = ou_eps[:, 0, :]
    for i in range(1, win_len):
        ou[:, i, :] = phi_ou * ou[:, i - 1, :] + ou_eps[:, i, :]
    # Normalize per-window per-channel to unit std.
    ou_std = ou.std(axis=1, keepdims=True) + 1e-6
    ou = ou / ou_std
    # Light smoothing to keep low-frequency.
    sm = max(3, min(win_len // 6, 2 * p1 + 1))
    if sm % 2 == 0:
        sm += 1
    pad = sm // 2
    ou_pad = np.pad(ou, ((0, 0), (pad, pad), (0, 0)), mode="edge")
    kern = np.ones(sm) / sm
    ou_smooth = np.apply_along_axis(
        lambda v: np.convolve(v, kern, mode="valid"), 1, ou_pad
    )
    ou_smooth = ou_smooth / (ou_smooth.std(axis=1, keepdims=True) + 1e-6)
    trend = ou_smooth * trend_std[None, None, :] * 0.55

    # --- Seasonal sinusoids with random phase and amplitude jitter ---
    t = np.arange(win_len)[None, :, None]
    phase1 = rng.uniform(0, 2 * math.pi, size=(n_syn, 1, c_dim))
    phase2 = rng.uniform(0, 2 * math.pi, size=(n_syn, 1, c_dim))
    amp1_j = amp1[None, None, :] * np.exp(rng.normal(0.0, 0.3, size=(n_syn, 1, c_dim)))
    amp2_j = amp2[None, None, :] * np.exp(rng.normal(0.0, 0.3, size=(n_syn, 1, c_dim)))

    if p1 > 1:
        seas1 = amp1_j * np.cos(2 * math.pi * t / p1 + phase1)
    else:
        seas1 = np.zeros((n_syn, win_len, c_dim))
    if p2 > 1:
        seas2 = amp2_j * np.cos(2 * math.pi * t / p2 + phase2)
    else:
        seas2 = np.zeros((n_syn, win_len, c_dim))

    # --- Per-channel AR(2) colored noise driven by shared latent ---
    # Shared latent innovations (n_syn, win_len, c_dim) correlated across channels.
    z = rng.normal(0.0, 1.0, size=(n_syn, win_len, c_dim))
    z_corr = z @ L.T  # (n_syn, win_len, c_dim), cross-channel correlated

    # Per-channel AR(2) recursion (loop over win_len only).
    ar = np.empty_like(z_corr)
    ar[:, 0, :] = z_corr[:, 0, :]
    ar[:, 1, :] = z_corr[:, 1, :]
    a1 = ar1[None, None, :]
    a2 = ar2[None, None, :]
    for i in range(2, win_len):
        ar[:, i, :] = a1[:, 0, :] * ar[:, i - 1, :] + a2[:, 0, :] * ar[:, i - 2, :] + z_corr[:, i, :]

    # Normalize AR output to unit variance per channel (stationary variance).
    # Stationary var of AR(2) with unit innovation: solve Yule-Walker.
    var_stat = np.zeros(c_dim)
    for c in range(c_dim):
        a1c, a2c = ar1[c], ar2[c]
        # gamma0 = 1 / (1 - a1*r1 - a2*r2), with r1, r2 from YW.
        # Approximate: use empirical std of ar.
        var_stat[c] = 1.0
    ar_std = ar.std(axis=1, keepdims=True) + 1e-6
    ar = ar / ar_std
    ar = ar * noise_std[None, None, :]

    # --- Compose ---
    windows = base[:, None, :] + trend + seas1 + seas2 + ar

    # Ensure finite and non-degenerate.
    windows = np.nan_to_num(windows, nan=0.0, posinf=0.0, neginf=0.0)
    w_std = windows.std(axis=(1, 2), keepdims=True)
    if np.any(w_std < 1e-4):
        windows = windows + rng.normal(0.0, 1e-3, size=windows.shape)

    return windows.astype(np.float32)
