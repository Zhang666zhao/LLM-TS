import math
import numpy as np


def _acf(x, max_lag):
    x = x - x.mean()
    n = x.shape[0]
    denom = float(np.sum(x * x)) + 1e-12
    out = np.zeros(max_lag + 1)
    for k in range(max_lag + 1):
        if k >= n:
            break
        out[k] = float(np.sum(x[: n - k] * x[k:])) / denom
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


def _stationary_var_ar2(a1, a2):
    # Solve Yule-Walker for gamma0 with unit innovation variance.
    # r1 = a1/(1-a2) ; r2 = a1*r1 + a2
    denom = 1.0 - a2
    if abs(denom) < 1e-6:
        return 1.0
    r1 = a1 / denom
    r2 = a1 * r1 + a2
    g0 = 1.0 / (1.0 - a1 * r1 - a2 * r2 + 1e-9)
    if not np.isfinite(g0) or g0 <= 0:
        return 1.0
    return float(g0)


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

    # Slow-MA variance ratio -> how much of total variance is slow trend.
    total_var = np.var(history_norm, axis=0) + 1e-6
    slow_ratio = np.clip((trend_std ** 2) / total_var, 0.02, 0.95)

    # Fit AR(2) directly from ACF of the raw (non-detrended) signal at lags 1 and p1.
    # Using raw signal preserves the p1 sign (negative p1 corr -> negative a2 contribution).
    ar1 = np.zeros(c_dim)
    ar2 = np.zeros(c_dim)
    for c in range(c_dim):
        x = history_norm[:, c]
        max_lag = max(2, min(p1, n_hist // 3))
        acf = _acf(x, max_lag)
        r1 = float(np.clip(acf[1], -0.985, 0.985))
        if max_lag >= 2:
            r2 = float(np.clip(acf[2], -0.985, 0.985))
        else:
            r2 = r1 * r1
        a1, a2 = _fit_ar2_from_acf(r1, r2)
        ar1[c] = a1
        ar2[c] = a2

    # Cross-channel correlation of the seasonal residual.
    if c_dim > 1 and n_hist > 4:
        corr = np.corrcoef(seasonal.T)
        corr = np.nan_to_num(corr, nan=0.0)
        np.fill_diagonal(corr, 1.0)
    else:
        corr = np.eye(c_dim)

    return level, trend_std, seas_std, slow_ratio, ar1, ar2, corr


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

    (level, trend_std, seas_std, slow_ratio,
     ar1, ar2, corr) = _estimate_channel_stats(history_norm, p1, p2)

    # --- Low-rank cross-channel latent ---
    corr_reg = corr + 1e-3 * np.eye(c_dim)
    try:
        L = np.linalg.cholesky(corr_reg)
    except np.linalg.LinAlgError:
        L = np.eye(c_dim)

    # --- Baseline offset: random level around observed mean ---
    base = level[None, :] + rng.normal(0.0, 1.0, size=(n_syn, c_dim)) * trend_std[None, :]

    # --- Slow OU trend, amplitude matched to slow_ratio ---
    phi_ou = 0.985
    ou_eps = rng.normal(0.0, 1.0, size=(n_syn, win_len, c_dim))
    ou = np.empty_like(ou_eps)
    ou[:, 0, :] = ou_eps[:, 0, :]
    for i in range(1, win_len):
        ou[:, i, :] = phi_ou * ou[:, i - 1, :] + ou_eps[:, i, :]
    # Stationary std of AR(1) with unit innovation: 1/sqrt(1-phi^2)
    ou_std_stat = 1.0 / math.sqrt(1.0 - phi_ou * phi_ou)
    ou = ou / ou_std_stat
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
    # Scale so slow component variance matches slow_ratio * total variance.
    # total var per channel ~ trend_std^2 / slow_ratio (since trend_std^2 = slow_ratio*total).
    total_std = trend_std / np.sqrt(slow_ratio + 1e-6)
    trend_amp = np.sqrt(slow_ratio) * total_std
    trend = ou_smooth * trend_amp[None, None, :]

    # --- AR(2) colored noise driven by shared latent ---
    z = rng.normal(0.0, 1.0, size=(n_syn, win_len, c_dim))
    z_corr = z @ L.T

    ar = np.empty_like(z_corr)
    ar[:, 0, :] = z_corr[:, 0, :]
    ar[:, 1, :] = z_corr[:, 1, :]
    a1 = ar1[None, None, :]
    a2 = ar2[None, None, :]
    for i in range(2, win_len):
        ar[:, i, :] = a1[:, 0, :] * ar[:, i - 1, :] + a2[:, 0, :] * ar[:, i - 2, :] + z_corr[:, i, :]

    # Scale AR output by stationary variance (NOT per-window renorm) so amplitude
    # and PSD match the real data. Target variance = total_var - slow_var.
    fast_std = np.sqrt(np.maximum(total_std ** 2 - trend_amp ** 2, 1e-6))
    # Stationary std of AR(2) with unit innovation.
    stat_std = np.zeros(c_dim)
    for c in range(c_dim):
        stat_std[c] = math.sqrt(max(_stationary_var_ar2(ar1[c], ar2[c]), 1e-6))
    # Scale innovations so AR output has target fast_std.
    ar = ar / stat_std[None, None, :]
    ar = ar * fast_std[None, None, :]

    # --- Compose ---
    windows = base[:, None, :] + trend + ar

    windows = np.nan_to_num(windows, nan=0.0, posinf=0.0, neginf=0.0)
    w_std = windows.std(axis=(1, 2), keepdims=True)
    if np.any(w_std < 1e-4):
        windows = windows + rng.normal(0.0, 1e-3, size=windows.shape)

    return windows.astype(np.float32)
