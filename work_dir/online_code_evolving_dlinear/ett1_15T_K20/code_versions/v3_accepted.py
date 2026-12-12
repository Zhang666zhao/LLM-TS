import math
import numpy as np


def _fit_channel_params(history_norm, p1, p2):
    """Per-channel: level, trend_std, seasonal amps at p1/p2, AR(2) coeffs, noise std."""
    n_hist, c_dim = history_norm.shape
    t = np.arange(n_hist)

    # Detrend with long moving average.
    k = max(3, min(n_hist // 4, 2 * p1 + 1))
    if k % 2 == 0:
        k += 1
    pad = k // 2
    padded = np.pad(history_norm, ((pad, pad), (0, 0)), mode="edge")
    kern = np.ones(k) / k
    trend = np.apply_along_axis(lambda v: np.convolve(v, kern, mode="valid"), 0, padded)
    seasonal = history_norm - trend

    level = np.mean(history_norm, axis=0)
    trend_std = np.std(trend, axis=0) + 1e-6
    seas_std = np.std(seasonal, axis=0) + 1e-6

    amp1 = np.zeros(c_dim)
    amp2 = np.zeros(c_dim)
    resid = seasonal.copy()
    for c in range(c_dim):
        s = seasonal[:, c]
        for period, store in ((p1, 0), (p2, 1)):
            if period <= 1:
                continue
            ph = 2 * math.pi * t / period
            A = np.stack([np.cos(ph), np.sin(ph)], axis=1)
            coef, *_ = np.linalg.lstsq(A, s, rcond=None)
            amp = math.hypot(coef[0], coef[1])
            if store == 0:
                amp1[c] = amp
            else:
                amp2[c] = amp
            resid[:, c] -= A @ coef
    noise_std = np.std(resid, axis=0) + 1e-3

    # Fit AR(2) on the residual to match ac1 and ac_p1.
    ar1 = np.zeros(c_dim)
    ar2 = np.zeros(c_dim)
    for c in range(c_dim):
        r = resid[:, c]
        r = r - r.mean()
        v = np.dot(r, r) + 1e-9
        rho1 = np.dot(r[1:], r[:-1]) / v
        rho2 = np.dot(r[2:], r[:-2]) / v
        # Yule-Walker for AR(2): [rho1, rho2] = [[rho0, rho1],[rho1, rho0]] @ [a1,a2]
        M = np.array([[1.0, rho1], [rho1, 1.0]])
        try:
            a = np.linalg.solve(M, np.array([rho1, rho2]))
        except np.linalg.LinAlgError:
            a = np.array([0.9, 0.0])
        # Stabilize: keep roots inside unit circle.
        a1, a2 = a[0], a[1]
        if abs(a2) > 0.98:
            a2 = 0.98 * np.sign(a2)
        if abs(a1) + abs(a2) > 0.99:
            s = 0.99 / (abs(a1) + abs(a2) + 1e-9)
            a1 *= s
            a2 *= s
        ar1[c] = a1
        ar2[c] = a2

    return level, trend_std, amp1, amp2, noise_std, ar1, ar2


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

    level, trend_std, amp1, amp2, noise_std, ar1, ar2 = _fit_channel_params(
        history_norm, p1, p2
    )

    # --- Shared low-rank latent for cross-channel correlation ---
    # Rank-2 latent: one slow trend factor + one seasonal factor, shared across channels.
    rank = 2
    # Per-channel loading matrix (c_dim x rank), fixed from history correlation sign.
    # Use PCA of history to get loadings.
    H = history_norm - history_norm.mean(axis=0, keepdims=True)
    try:
        U, S, Vt = np.linalg.svd(H, full_matrices=False)
        loadings = Vt[:rank].T  # (c_dim, rank)
        loadings = loadings / (np.linalg.norm(loadings, axis=0, keepdims=True) + 1e-9)
    except np.linalg.LinAlgError:
        loadings = np.ones((c_dim, rank)) / math.sqrt(c_dim)

    # Latent trajectories: smooth (low-freq) for factor 0, seasonal-ish for factor 1.
    lat = rng.normal(0.0, 1.0, size=(n_syn, win_len, rank))
    # Smooth factor 0 heavily.
    sm = max(3, min(win_len // 6, 2 * p1 + 1))
    if sm % 2 == 0:
        sm += 1
    pad = sm // 2
    lat0_pad = np.pad(lat[:, :, 0], ((0, 0), (pad, pad)), mode="edge")
    kern = np.ones(sm) / sm
    lat0 = np.apply_along_axis(lambda v: np.convolve(v, kern, mode="valid"), 1, lat0_pad)
    lat0 = lat0 / (lat0.std(axis=1, keepdims=True) + 1e-6)
    lat1 = lat[:, :, 1]
    lat1 = lat1 / (lat1.std(axis=1, keepdims=True) + 1e-6)
    latent = np.stack([lat0, lat1], axis=2)  # (n_syn, win_len, rank)

    # Project latent to channels; scale by per-channel trend_std.
    shared = np.einsum("nwr,cr->nwc", latent, loadings)  # (n_syn, win_len, c_dim)
    shared = shared * trend_std[None, None, :] * 0.5

    # --- Per-window baseline offset ---
    base = level[None, :] + rng.normal(0.0, 1.0, size=(n_syn, c_dim)) * trend_std[None, :] * 0.4

    # --- Seasonal components: amplitude drawn from empirical p1 correlation ---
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

    # --- Per-channel AR(2) colored noise, vectorized across n_syn ---
    eps = rng.normal(0.0, 1.0, size=(n_syn, win_len, c_dim))
    ar = np.empty_like(eps)
    ar[:, 0, :] = eps[:, 0, :]
    ar[:, 1, :] = eps[:, 1, :]
    a1 = ar1[None, None, :]
    a2 = ar2[None, None, :]
    for i in range(2, win_len):
        ar[:, i, :] = a1[:, 0, :] * ar[:, i - 1, :] + a2[:, 0, :] * ar[:, i - 2, :] + eps[:, i, :]
    # Normalize AR output to unit variance per channel (stationary variance).
    ar_var = ar.var(axis=1, keepdims=True) + 1e-6
    ar = ar / np.sqrt(ar_var)
    ar = ar * noise_std[None, None, :]

    # --- Compose as one continuous trajectory ---
    windows = base[:, None, :] + shared + seas1 + seas2 + ar

    windows = np.nan_to_num(windows, nan=0.0, posinf=0.0, neginf=0.0)
    w_std = windows.std(axis=(1, 2), keepdims=True)
    if np.any(w_std < 1e-4):
        windows = windows + rng.normal(0.0, 1e-3, size=windows.shape)

    return windows.astype(np.float32)
