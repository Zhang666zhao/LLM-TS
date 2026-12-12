import math
import numpy as np


def _fit_ar2(hist, mu):
    """Fit per-channel AR(2) coefficients from causal history (Yule-Walker), strictly stationary."""
    n, c_dim = hist.shape
    x = hist - mu[None, :]
    r0 = np.sum(x * x, axis=0) / n + 1e-9
    r1 = np.sum(x[1:] * x[:-1], axis=0) / max(n - 1, 1)
    r2 = np.sum(x[2:] * x[:-2], axis=0) / max(n - 2, 1)
    ac1 = np.clip(r1 / r0, -0.98, 0.98)
    ac2 = np.clip(r2 / r0, -0.98, 0.98)
    denom = 1.0 - ac1 * ac1 + 1e-6
    a1 = (ac1 * (1.0 - ac2)) / denom
    a2 = (ac2 - ac1 * ac1) / denom
    # Enforce strict AR(2) stationarity triangle jointly
    a1 = np.clip(a1, -1.9, 1.9)
    a2 = np.clip(a2, -0.95, 0.95)
    a2 = np.minimum(a2, 0.95 - np.abs(a1) - 1e-3)
    a2 = np.maximum(a2, -0.95 + 1e-3)
    # Residual variance
    resid = x[2:] - a1[None, :] * x[1:-1] - a2[None, :] * x[:-2]
    innov_var = np.var(resid, axis=0) + 1e-6
    return a1, a2, innov_var, ac1, ac2


def _cross_cov(hist, mu, a1, a2):
    """Cross-channel covariance of AR(2) innovations."""
    n, c_dim = hist.shape
    x = hist - mu[None, :]
    resid = x[2:] - a1[None, :] * x[1:-1] - a2[None, :] * x[:-2]
    if n > c_dim + 4:
        cov = np.cov(resid.T) + 1e-6 * np.eye(c_dim)
    else:
        cov = np.diag(np.var(resid, axis=0) + 1e-6)
    try:
        L = np.linalg.cholesky(cov)
    except np.linalg.LinAlgError:
        L = np.diag(np.sqrt(np.maximum(np.diag(cov), 1e-6)))
    return L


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
    sd = np.where((sd < 1e-3) | ~np.isfinite(sd), 1.0, sd)

    a1, a2, innov_var, ac1_obs, ac2_obs = _fit_ar2(hist, mu)
    L = _cross_cov(hist, mu, a1, a2)

    # Per-window baseline offset (zero-mean, translation-equivariant)
    base_off = rng.normal(0.0, 0.6, size=(n_syn, 1, c_dim)) * sd[None, None, :]

    # Per-window coefficient jitter, then re-enforce stationarity jointly
    a1_w = a1[None, None, :] + rng.normal(0.0, 0.02, size=(n_syn, 1, c_dim))
    a2_w = a2[None, None, :] + rng.normal(0.0, 0.02, size=(n_syn, 1, c_dim))
    a1_w = np.clip(a1_w, -1.9, 1.9)
    a2_w = np.clip(a2_w, -0.95, 0.95)
    a2_w = np.minimum(a2_w, 0.95 - np.abs(a1_w) - 1e-3)
    a2_w = np.maximum(a2_w, -0.95 + 1e-3)

    # Cross-channel innovation
    z = rng.normal(0.0, 1.0, size=(n_syn, win_len, c_dim))
    innov = z @ L.T
    innov_std = innov.std(axis=1, keepdims=True) + 1e-6
    innov = innov / innov_std * np.sqrt(np.maximum(innov_var, 1e-6))[None, None, :]

    # Stationary variance for AR(2): var = innov_var / (1 - a1*rho1 - a2*rho2)
    # Use observed sd as a robust proxy for stationary std
    stat_sd = sd[None, :]

    out = np.empty((n_syn, win_len, c_dim), dtype=np.float64)
    x0 = rng.normal(0.0, 1.0, size=(n_syn, c_dim)) * stat_sd
    x1 = rng.normal(0.0, 1.0, size=(n_syn, c_dim)) * stat_sd
    out[:, 0, :] = x0
    out[:, 1, :] = x1
    a1c = a1_w[:, 0, :]
    a2c = a2_w[:, 0, :]
    for t in range(2, win_len):
        out[:, t, :] = a1c * out[:, t - 1, :] + a2c * out[:, t - 2, :] + innov[:, t, :]

    # Weak seasonal components
    t_axis = np.arange(win_len, dtype=np.float64)[None, :, None]
    ph1 = rng.uniform(0.0, 2 * math.pi, size=(n_syn, 1, c_dim))
    amp_frac = np.clip(np.abs(ac1_obs) * 0.6, 0.0, 0.9)
    amp = amp_frac[None, None, :] * sd[None, None, :]
    period = np.where(ac1_obs > 0, float(max(p1, 2)), float(max(p1, 2)) / 2.0)
    seas = np.sin(2 * math.pi * t_axis / period[None, None, :] + ph1) * amp

    ph2 = rng.uniform(0.0, 2 * math.pi, size=(n_syn, 1, c_dim))
    seas2 = np.sin(2 * math.pi * t_axis / max(p2, 8) + ph2) * (0.1 * sd[None, None, :])

    windows = base_off + out + seas + seas2

    windows = np.nan_to_num(windows, nan=0.0, posinf=0.0, neginf=0.0)
    w_std = windows.std(axis=(1, 2), keepdims=True)
    bad = (w_std < 1e-4)
    if np.any(bad):
        windows = windows + rng.normal(0.0, 0.1, size=windows.shape) * bad

    return windows.astype(np.float32)
