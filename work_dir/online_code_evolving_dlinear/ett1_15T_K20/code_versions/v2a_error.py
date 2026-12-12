import math
import numpy as np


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

    t = np.arange(n_hist)
    amp1 = np.zeros(c_dim)
    amp2 = np.zeros(c_dim)
    ac1 = np.zeros(c_dim)
    for c in range(c_dim):
        s = seasonal[:, c]
        if n_hist > 2:
            v = s - s.mean()
            denom = np.sum(v[:-1] ** 2) + 1e-9
            ac1[c] = float(np.clip(np.sum(v[:-1] * v[1:]) / denom, 0.0, 0.995))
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
    noise_std = np.maximum(seas_std * 0.35, 1e-3)
    return level, trend_std, amp1, amp2, noise_std, seas_std, ac1


def _ar1_vec(eps, phi):
    """Vectorized AR(1) over time axis=1. eps: (n, T, C)."""
    n, T, C = eps.shape
    out = np.empty_like(eps)
    out[:, 0, :] = eps[:, 0, :]
    for i in range(1, T):
        out[:, i, :] = phi * out[:, i - 1, :] + eps[:, i, :]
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
    n_hist, c_dim = history_norm.shape
    win_len = seq_len + pred_len

    level, trend_std, amp1, amp2, noise_std, seas_std, ac1 = _estimate_channel_stats(
        history_norm, p1, p2
    )

    # Cross-channel correlation via low-rank latent.
    if n_hist > 2:
        corr = np.corrcoef(history_norm.T)
        corr = np.nan_to_num(corr, nan=0.0)
        np.fill_diagonal(corr, 1.0)
    else:
        corr = np.eye(c_dim)
    try:
        eigvals, eigvecs = np.linalg.eigh(corr)
        eigvals = np.clip(eigvals, 0.0, None)
        L = eigvecs * np.sqrt(eigvals)[None, :]
    except np.linalg.LinAlgError:
        L = np.eye(c_dim)

    n_factors = c_dim
    slow_phi = 0.85
    slow_eps = rng.normal(0.0, 1.0, size=(n_syn, win_len, n_factors))
    slow = _ar1_vec(slow_eps, slow_phi)
    slow = slow / math.sqrt(1.0 / (1.0 - slow_phi ** 2))
    fast_phi = 0.55
    fast_eps = rng.normal(0.0, 1.0, size=(n_syn, win_len, n_factors))
    fast = _ar1_vec(fast_eps, fast_phi)
    fast = fast / math.sqrt(1.0 / (1.0 - fast_phi ** 2))

    slow_ch = slow @ L.T  # (n, T, C)
    fast_ch = fast @ L.T

    # Baseline: per-window offset (shape (n_syn, 1, C)) + slow trend (n_syn, T, C).
    base_off = level[None, :] + rng.normal(0.0, 1.0, size=(n_syn, c_dim)) * trend_std[None, :]
    base_off = base_off[:, None, :]  # (n_syn, 1, C)
    trend = slow_ch * (trend_std[None, None, :] * 0.55)

    # Seasonal sinusoids with random phase and amplitude jitter.
    t = np.arange(win_len)[None, :, None]  # (1, T, 1)
    phase1 = rng.uniform(0, 2 * math.pi, size=(n_syn, 1, c_dim))
    phase2 = rng.uniform(0, 2 * math.pi, size=(n_syn, 1, c_dim))
    amp1_j = amp1[None, None, :] * np.exp(rng.normal(0.0, 0.35, size=(n_syn, 1, c_dim)))
    amp2_j = amp2[None, None, :] * np.exp(rng.normal(0.0, 0.35, size=(n_syn, 1, c_dim)))

    if p1 > 1:
        seas1 = amp1_j * np.cos(2 * math.pi * t / p1 + phase1)
    else:
        seas1 = np.zeros((n_syn, win_len, c_dim), dtype=np.float64)
    if p2 > 1:
        seas2 = amp2_j * np.cos(2 * math.pi * t / p2 + phase2)
    else:
        seas2 = np.zeros((n_syn, win_len, c_dim), dtype=np.float64)

    # Per-channel colored noise.
    phi_c = np.clip(ac1, 0.3, 0.95)
    eps = rng.normal(0.0, 1.0, size=(n_syn, win_len, c_dim))
    ar = np.empty_like(eps)
    ar[:, 0, :] = eps[:, 0, :]
    for i in range(1, win_len):
        ar[:, i, :] = phi_c[None, :] * ar[:, i - 1, :] + eps[:, i, :]
    ar = ar * (noise_std[None, None, :] / np.sqrt(1.0 / (1.0 - phi_c ** 2)))[None, None, :]

    fast_scale = noise_std[None, None, :] * 0.5
    corr_noise = fast_ch * fast_scale

    # Compose with explicit (n_syn, win_len, C) shapes.
    windows = (
        base_off
        + trend
        + seas1
        + seas2
        + ar
        + corr_noise
    )
    # base_off is (n_syn, 1, C); broadcast against (n_syn, T, C) -> (n_syn, T, C).
    windows = np.broadcast_to(windows, (n_syn, win_len, c_dim)).copy()

    windows = np.nan_to_num(windows, nan=0.0, posinf=0.0, neginf=0.0)
    w_std = windows.std(axis=(1, 2), keepdims=True)
    if np.any(w_std < 1e-4):
        windows = windows + rng.normal(0.0, 1e-3, size=windows.shape)

    return windows.astype(np.float32)
