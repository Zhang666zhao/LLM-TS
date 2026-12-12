import math
import numpy as np


def _rolling_ma(x, k):
    """Centered moving average along axis=0 (or last axis for 3D)."""
    if k % 2 == 0:
        k += 1
    pad = k // 2
    if x.ndim == 2:
        xp = np.pad(x, ((pad, pad), (0, 0)), mode="edge")
        kern = np.ones(k) / k
        return np.apply_along_axis(lambda v: np.convolve(v, kern, mode="valid"), 0, xp)
    else:
        xp = np.pad(x, ((0, 0), (pad, pad), (0, 0)), mode="edge")
        kern = np.ones(k) / k
        return np.apply_along_axis(lambda v: np.convolve(v, kern, mode="valid"), 1, xp)


def _estimate_stats(history_norm, p1, p2):
    n_hist, c_dim = history_norm.shape
    # Slow trend via long MA; seasonal = residual.
    k_trend = max(5, min(n_hist // 3, 2 * p1 + 1))
    trend = _rolling_ma(history_norm, k_trend)
    seasonal = history_norm - trend
    level = np.mean(history_norm, axis=0)
    trend_std = np.std(trend, axis=0) + 1e-6
    seas_std = np.std(seasonal, axis=0) + 1e-6

    # Per-channel seasonal amplitude at p1 and p2 via least squares sinusoid fit.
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

    # Cross-channel correlation of seasonal residuals (for low-rank latent).
    if n_hist > 4:
        sc = seasonal - seasonal.mean(axis=0, keepdims=True)
        cov = (sc.T @ sc) / max(1, n_hist - 1)
        d = np.sqrt(np.diag(cov)) + 1e-6
        corr = cov / np.outer(d, d)
    else:
        corr = np.eye(c_dim)
    corr = np.clip(corr, -0.95, 0.95)
    np.fill_diagonal(corr, 1.0)

    # Eigen-decomposition for low-rank shared latent.
    try:
        evals, evecs = np.linalg.eigh(corr)
        evals = np.clip(evals, 1e-3, None)
        evecs = evecs[:, ::-1]  # descending
        evals = evals[::-1]
        loadings = evecs * np.sqrt(evals)[None, :]  # (C, C)
    except np.linalg.LinAlgError:
        loadings = np.eye(c_dim)

    return level, trend_std, seas_std, amp1, amp2, seasonal, loadings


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

    level, trend_std, seas_std, amp1, amp2, seasonal, loadings = _estimate_stats(
        history_norm, p1, p2
    )

    # ---------- 1) Residual block bootstrap (preserves real ACF/PSD/cross-corr) ----------
    # Pick random start indices in seasonal and extract contiguous blocks of length win_len.
    # If history is shorter than win_len, tile with wrap.
    if n_hist >= win_len:
        starts = rng.integers(0, n_hist - win_len + 1, size=n_syn)
        idx = starts[:, None] + np.arange(win_len)[None, :]  # (n_syn, win_len)
        resid = seasonal[idx]  # (n_syn, win_len, C)
    else:
        # Wrap-around bootstrap.
        starts = rng.integers(0, n_hist, size=n_syn)
        idx = (starts[:, None] + np.arange(win_len)[None, :]) % n_hist
        resid = seasonal[idx]
    # Random sign flip to break any residual bias (keeps AC/PSD, preserves sign symmetry).
    sign = rng.choice([-1.0, 1.0], size=(n_syn, 1, 1))
    resid = resid * sign

    # ---------- 2) Shared low-rank latent trend (cross-channel coherent) ----------
    # Generate a few smooth latent factors shared across channels.
    n_factors = min(3, c_dim)
    # Low-frequency latent: integrate white noise then smooth heavily.
    lat_white = rng.normal(0.0, 1.0, size=(n_syn, win_len, n_factors))
    lat_rw = np.cumsum(lat_white, axis=1)
    lat_rw = lat_rw - lat_rw.mean(axis=1, keepdims=True)
    lat_rw = lat_rw / (lat_rw.std(axis=1, keepdims=True) + 1e-6)
    k_lat = max(5, min(win_len // 6, 2 * p1 + 1))
    lat_smooth = _rolling_ma(lat_rw, k_lat)
    lat_smooth = lat_smooth / (lat_smooth.std(axis=1, keepdims=True) + 1e-6)

    # Project to channels via random loadings drawn around estimated loadings.
    # Use per-channel trend_std to scale.
    lat_scale = trend_std[None, None, :] * 0.7
    # Random per-window loading jitter.
    load_j = loadings[:, :n_factors][None, :, :] * np.exp(
        rng.normal(0.0, 0.2, size=(n_syn, c_dim, n_factors))
    )  # (n_syn, C, n_factors)
    # Normalize loading columns roughly.
    load_j = load_j / (np.sqrt((load_j ** 2).sum(axis=1, keepdims=True)) + 1e-6)
    trend = np.einsum("nwf,ncf->nwc", lat_smooth, load_j) * lat_scale

    # ---------- 3) Seasonal sinusoids with random phase, jittered amplitude ----------
    t = np.arange(win_len)[None, :, None]  # (1, win_len, 1)
    phase1 = rng.uniform(0, 2 * math.pi, size=(n_syn, 1, c_dim))
    phase2 = rng.uniform(0, 2 * math.pi, size=(n_syn, 1, c_dim))
    amp1_j = amp1[None, None, :] * np.exp(rng.normal(0.0, 0.2, size=(n_syn, 1, c_dim)))
    amp2_j = amp2[None, None, :] * np.exp(rng.normal(0.0, 0.2, size=(n_syn, 1, c_dim)))
    # Random sign flip on seasonal amplitude too (sign-symmetry).
    s1_sign = rng.choice([-1.0, 1.0], size=(n_syn, 1, c_dim))
    s2_sign = rng.choice([-1.0, 1.0], size=(n_syn, 1, c_dim))

    if p1 > 1:
        seas1 = amp1_j * s1_sign * np.cos(2 * math.pi * t / p1 + phase1)
    else:
        seas1 = np.zeros((n_syn, win_len, c_dim))
    if p2 > 1:
        seas2 = amp2_j * s2_sign * np.cos(2 * math.pi * t / p2 + phase2)
    else:
        seas2 = np.zeros((n_syn, win_len, c_dim))

    # ---------- 4) Baseline offset (random level per window, sign-symmetric) ----------
    base_off = rng.normal(0.0, 1.0, size=(n_syn, 1, c_dim)) * trend_std[None, None, :] * 0.5
    base = level[None, None, :] + base_off

    # ---------- 5) Compose ----------
    windows = base + trend + seas1 + seas2 + resid

    # Ensure finite and non-degenerate.
    windows = np.nan_to_num(windows, nan=0.0, posinf=0.0, neginf=0.0)
    w_std = windows.std(axis=(1, 2), keepdims=True)
    if np.any(w_std < 1e-4):
        windows = windows + rng.normal(0.0, 1e-3, size=windows.shape)

    return windows.astype(np.float32)
