import math
import numpy as np


def _fit_ar2_from_ac(ac1, ac2):
    """Fit AR(2) coefficients (a1, a2) matching target lag-1 and lag-2 autocorr."""
    ac1 = np.clip(ac1, -0.98, 0.98)
    ac2 = np.clip(ac2, -0.98, 0.98)
    denom = 1.0 - ac1 * ac1
    denom = np.where(np.abs(denom) < 1e-3, 1e-3, denom)
    a2 = (ac2 - ac1 * ac1) / denom
    a2 = np.clip(a2, -0.98, 0.98)
    a1 = ac1 * (1.0 - a2)
    a1 = np.clip(a1, -1.98, 1.98)
    return a1, a2


def _moving_average(x, k):
    """Centered moving average of x (n, C) with window k, returning shape (n, C)."""
    n, c = x.shape
    half = k // 2
    # Symmetric edge padding so output length == n
    pad = np.concatenate(
        [np.repeat(x[:1], half, axis=0), x, np.repeat(x[-1:], k - 1 - half, axis=0)],
        axis=0,
    )
    csum = np.cumsum(pad, axis=0)
    csum = np.concatenate([np.zeros((1, c)), csum], axis=0)
    # window sum over [i, i+k) in padded coords -> output index i in [0, n)
    ma = (csum[k:k + n] - csum[0:n]) / float(k)
    return ma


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

    x = hist - mu[None, :]

    # --- Lag-1 and lag-p1 autocorrelations per channel ---
    ac1 = np.zeros(c_dim)
    acp1 = np.zeros(c_dim)
    for c in range(c_dim):
        v = x[:, c]
        denom = np.sum(v * v) + 1e-9
        ac1[c] = np.sum(v[1:] * v[:-1]) / denom
        if n_hist > p1 + 2:
            acp1[c] = np.sum(v[p1:] * v[:-p1]) / denom
        else:
            acp1[c] = 0.0
    ac1 = np.clip(ac1, 0.5, 0.995)
    acp1 = np.clip(acp1, -0.95, 0.95)

    # --- Cross-channel residual covariance (after removing slow MA) ---
    k = 25
    if n_hist > k + 2:
        ma = _moving_average(x, k)
        resid = x - ma
    else:
        resid = x
    resid_std = np.sqrt(np.mean(resid ** 2, axis=0)) + 1e-6
    if n_hist > c_dim + 2:
        cov = np.cov(resid.T) + 1e-6 * np.eye(c_dim)
    else:
        cov = np.diag(resid_std ** 2) + 1e-6 * np.eye(c_dim)
    try:
        L = np.linalg.cholesky(cov)
    except np.linalg.LinAlgError:
        L = np.diag(np.sqrt(np.maximum(np.diag(cov), 1e-6)))

    # --- Fit AR(2) poles per channel from ac1 and acp1 ---
    ac2_target = ac1 * ac1 + 0.15 * acp1 * (1.0 - ac1 * ac1)
    ac2_target = np.clip(ac2_target, -0.95, 0.95)
    a1, a2 = _fit_ar2_from_ac(ac1, ac2_target)

    # --- Innovation scale: match stationary variance to residual variance ---
    denom = (1.0 + a2) * ((1.0 - a2) ** 2 - a1 ** 2)
    denom = np.where(np.abs(denom) < 1e-4, 1e-4, denom)
    gamma0_factor = (1.0 - a2) / denom
    gamma0_factor = np.clip(gamma0_factor, 1e-3, 1e3)
    target_var = resid_std ** 2
    innov_scale = np.sqrt(np.maximum(target_var / gamma0_factor, 1e-8))

    # --- Per-window shared baseline offset (translation-equivariant) ---
    base_off = rng.normal(0.0, 1.0, size=(n_syn, 1, c_dim)) * (0.35 * sd[None, None, :])

    # --- Cross-channel correlated innovations ---
    burn = 40
    total = win_len + burn
    z = rng.normal(0.0, 1.0, size=(n_syn, total, c_dim))
    z = z @ L.T
    z_std = np.std(z, axis=(0, 1), keepdims=True) + 1e-9
    z = z / z_std

    # --- Simulate AR(2) trajectory per channel (vectorized over n_syn) ---
    a1b = a1[None, :]
    a2b = a2[None, :]
    out = np.empty((n_syn, total, c_dim), dtype=np.float64)
    x_prev2 = z[:, 0, :] * innov_scale[None, :]
    x_prev1 = z[:, 1, :] * innov_scale[None, :]
    out[:, 0, :] = x_prev1
    for t in range(1, total):
        x_new = a1b * x_prev1 + a2b * x_prev2 + z[:, t, :] * innov_scale[None, :]
        out[:, t, :] = x_new
        x_prev2 = x_prev1
        x_prev1 = x_new
    traj = out[:, burn:, :]

    # --- Compose: single continuous trajectory + shared baseline ---
    windows = base_off + traj

    # --- Enforce finite & non-degenerate ---
    windows = np.nan_to_num(windows, nan=0.0, posinf=0.0, neginf=0.0)
    w_std = windows.std(axis=(1, 2), keepdims=True)
    bad = (w_std < 1e-4)
    if np.any(bad):
        noise = rng.normal(0.0, 0.1, size=windows.shape)
        windows = windows + noise * bad

    return windows.astype(np.float32)
