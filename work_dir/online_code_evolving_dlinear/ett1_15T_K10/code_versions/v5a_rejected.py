import math
import numpy as np


def _harmonic_basis(t, p1, p2, n_harm=3):
    """t: (n_syn, win_len, C) -> basis (n_syn, win_len, C, K)."""
    cols = []
    for h in range(1, n_harm + 1):
        cols.append(np.cos(2 * math.pi * h * t / p1))
        cols.append(np.sin(2 * math.pi * h * t / p1))
    cols.append(np.cos(2 * math.pi * t / max(p2, 8)))
    cols.append(np.sin(2 * math.pi * t / max(p2, 8)))
    cols.append(np.ones_like(t))
    return np.stack(cols, axis=-1)  # (n_syn, win_len, C, K)


def _fit_harmonics(hist, p1, p2, n_harm=3):
    """Fit per-channel harmonic coefficients. Returns coef (K, C)."""
    n = hist.shape[0]
    t = np.arange(n, dtype=np.float64)[:, None]  # (n, 1)
    cols = []
    for h in range(1, n_harm + 1):
        cols.append(np.cos(2 * math.pi * h * t / p1))
        cols.append(np.sin(2 * math.pi * h * t / p1))
    cols.append(np.cos(2 * math.pi * t / max(p2, 8)))
    cols.append(np.sin(2 * math.pi * t / max(p2, 8)))
    cols.append(np.ones_like(t))
    B = np.concatenate(cols, axis=1)  # (n, K)
    K = B.shape[1]
    G = B.T @ B + 1e-3 * np.eye(K)
    coef = np.linalg.solve(G, B.T @ hist)  # (K, C)
    return B, coef


def _ou_correlated(rng, n, win_len, c_dim, ac1, L_slow):
    a = np.clip(ac1, 0.3, 0.999)[None, :]
    b = np.sqrt(np.maximum(1.0 - a * a, 1e-6))
    innov = rng.normal(0.0, 1.0, size=(n, win_len, c_dim)) @ L_slow.T
    out = np.empty((n, win_len, c_dim), dtype=np.float64)
    prev = rng.normal(0.0, 1.0, size=(n, c_dim)) @ L_slow.T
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

    # Lag-1 autocorrelation per channel
    ac1 = np.zeros(c_dim)
    for c in range(c_dim):
        x = hist[:, c] - mu[c]
        denom = np.sum(x * x) + 1e-9
        ac1[c] = np.clip(np.sum(x[1:] * x[:-1]) / denom, 0.5, 0.995)

    # Harmonic seasonal fit
    B, coef = _fit_harmonics(hist, p1, p2, n_harm=3)
    seas_hist = B @ coef  # (n_hist, C)

    # Detrended residual covariance
    resid = hist - seas_hist
    if n_hist > c_dim + 2:
        cov = np.cov(resid.T) + 1e-6 * np.eye(c_dim)
    else:
        cov = np.diag(sd ** 2) * 0.1 + 1e-6 * np.eye(c_dim)
    try:
        L = np.linalg.cholesky(cov)
    except np.linalg.LinAlgError:
        L = np.diag(np.sqrt(np.maximum(np.diag(cov), 1e-6)))
    resid_std = np.sqrt(np.maximum(np.diag(cov), 1e-6))

    # Slow OU covariance targeting ~0.13 of total variance in MA25 trend
    slow_ratio = np.zeros(c_dim)
    for c in range(c_dim):
        a = ac1[c]
        s = 1.0
        for k in range(1, 25):
            s += 2.0 * (1.0 - k / 25.0) * (a ** k)
        slow_ratio[c] = s / 25.0
    target_slow_var = 0.13 * sd ** 2
    ou_var = np.maximum(target_slow_var / np.maximum(slow_ratio, 1e-3), 1e-6)
    ou_std = np.sqrt(ou_var)
    corr = cov / np.maximum(np.outer(resid_std, resid_std), 1e-9)
    slow_cov = corr * np.outer(ou_std, ou_std) + 1e-6 * np.eye(c_dim)
    try:
        L_slow = np.linalg.cholesky(slow_cov)
    except np.linalg.LinAlgError:
        L_slow = np.diag(ou_std)

    # Per-window random parameters
    base_off = rng.normal(0.0, 0.5, size=(n_syn, 1, c_dim)) * sd[None, None, :]
    ph1 = rng.uniform(0.0, p1, size=(n_syn, 1, c_dim))
    amp_mod = np.exp(rng.normal(0.0, 0.25, size=(n_syn, 1, c_dim)))
    p1_j = p1 * (1.0 + rng.normal(0.0, 0.006, size=(n_syn, 1, c_dim)))
    p1_j = np.maximum(p1_j, 4.0)

    t = np.arange(win_len, dtype=np.float64)[None, :, None]  # (1, win_len, 1)
    t_shift = t + ph1  # (n_syn, win_len, C)
    tj = t_shift * (p1 / p1_j)  # (n_syn, win_len, C)

    # Vectorized harmonic basis: (n_syn, win_len, C, K)
    Bt = _harmonic_basis(tj, p1, p2, n_harm=3)
    # coef: (K, C) -> broadcast to (1, 1, C, K) then contract over K
    seas = np.einsum('nwck,kc->nwc', Bt, coef)  # (n_syn, win_len, C)
    seas = seas - seas.mean(axis=1, keepdims=True)
    seas = seas * amp_mod

    # Slow correlated OU
    slow = _ou_correlated(rng, n_syn, win_len, c_dim, ac1, L_slow)

    # Correlated fast residual noise
    z = rng.normal(0.0, 1.0, size=(n_syn, win_len, c_dim))
    fast = (z @ L.T) * 0.35

    windows = base_off + seas + slow + fast

    windows = np.nan_to_num(windows, nan=0.0, posinf=0.0, neginf=0.0)
    w_std = windows.std(axis=(1, 2), keepdims=True)
    bad = (w_std < 1e-4)
    if np.any(bad):
        windows = windows + rng.normal(0.0, 0.1, size=windows.shape) * bad

    return windows.astype(np.float32)
