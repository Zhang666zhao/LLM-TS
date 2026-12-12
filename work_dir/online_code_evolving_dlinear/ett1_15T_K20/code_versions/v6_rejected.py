import math
import numpy as np


def _acf(x, max_lag):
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
    det = 1.0 - r1 * r1
    if abs(det) < 1e-6:
        return 0.9, 0.0
    a1 = (r1 - r1 * r2) / det
    a2 = (r2 - r1 * r1) / det
    a1 = float(np.clip(a1, -1.5, 1.5))
    a2 = float(np.clip(a2, -0.98, 0.98))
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

    # Slow-trend variance ratio (matches real slow_ma_var_ratio).
    total_var = np.var(history_norm, axis=0) + 1e-6
    slow_ratio = np.clip((trend_std ** 2) / total_var, 0.02, 0.85)

    # Per-channel AR(2) fit from ACF of the detrended seasonal residual,
    # using lag 1 and lag p1 so p1 sign/strength is inherited from data.
    ar1 = np.zeros(c_dim)
    ar2 = np.zeros(c_dim)
    lag_p1 = max(2, int(p1))
    max_lag = max(lag_p1, 2)
    if max_lag >= n_hist:
        max_lag = n_hist - 1
    for c in range(c_dim):
        acf = _acf(seasonal[:, c], max_lag)
        r1 = float(np.clip(acf[1], -0.98, 0.98)) if max_lag >= 1 else 0.9
        # Use lag p1 as the second Yule-Walker equation when available.
        if max_lag >= lag_p1 and lag_p1 >= 2:
            r2 = float(np.clip(acf[lag_p1], -0.98, 0.98))
        else:
            r2 = r1 * r1
        a1, a2 = _fit_ar2_from_acf(r1, r2)
        ar1[c] = a1
        ar2[c] = a2

    noise_std = np.maximum(seas_std * 0.9, 1e-3)

    if c_dim > 1 and n_hist > 4:
        corr = np.corrcoef(seasonal.T)
        corr = np.nan_to_num(corr, nan=0.0)
        np.fill_diagonal(corr, 1.0)
    else:
        corr = np.eye(c_dim)

    return level, trend_std, slow_ratio, noise_std, seas_std, ar1, ar2, corr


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

    (level, trend_std, slow_ratio, noise_std, seas_std,
     ar1, ar2, corr) = _estimate_channel_stats(history_norm, p1, p2)

    # --- Low-rank cross-channel latent ---
    corr_reg = corr + 1e-3 * np.eye(c_dim)
    try:
        L = np.linalg.cholesky(corr_reg)
    except np.linalg.LinAlgError:
        L = np.eye(c_dim)

    # --- Baseline offset: random level around observed mean ---
    base = level[None, :] + rng.normal(0.0, 1.0, size=(n_syn, c_dim)) * trend_std[None, :]

    # --- Slow trend: OU with phi ~ 0.97, scaled to match slow_ratio ---
    phi_ou = 0.97
    ou_eps = rng.normal(0.0, 1.0, size=(n_syn, win_len, c_dim))
    ou = np.empty_like(ou_eps)
    ou[:, 0, :] = ou_eps[:, 0, :]
    for i in range(1, win_len):
        ou[:, i, :] = phi_ou * ou[:, i - 1, :] + ou_eps[:, i, :]
    ou_std = ou.std(axis=1, keepdims=True) + 1e-6
    ou = ou / ou_std
    # Scale slow trend to match real slow variance ratio.
    slow_scale = np.sqrt(slow_ratio) * seas_std  # target std of slow component
    trend = ou * slow_scale[None, None, :]

    # --- Per-channel AR(2) colored noise driven by shared latent ---
    z = rng.normal(0.0, 1.0, size=(n_syn, win_len, c_dim))
    z_corr = z @ L.T

    ar = np.empty_like(z_corr)
    ar[:, 0, :] = z_corr[:, 0, :]
    ar[:, 1, :] = z_corr[:, 1, :]
    a1 = ar1[None, None, :]
    a2 = ar2[None, None, :]
    for i in range(2, win_len):
        ar[:, i, :] = a1[:, 0, :] * ar[:, i - 1, :] + a2[:, 0, :] * ar[:, i - 2, :] + z_corr[:, i, :]

    # Normalize AR output to unit std per window/channel, then scale.
    ar_std = ar.std(axis=1, keepdims=True) + 1e-6
    ar = ar / ar_std
    # Residual (fast) component std: total seasonal minus slow contribution.
    fast_scale = np.sqrt(np.maximum(1.0 - slow_ratio, 0.05)) * seas_std
    ar = ar * fast_scale[None, None, :]

    # --- Compose single continuous trajectory ---
    windows = base[:, None, :] + trend + ar

    windows = np.nan_to_num(windows, nan=0.0, posinf=0.0, neginf=0.0)
    w_std = windows.std(axis=(1, 2), keepdims=True)
    if np.any(w_std < 1e-4):
        windows = windows + rng.normal(0.0, 1e-3, size=windows.shape)

    return windows.astype(np.float32)
