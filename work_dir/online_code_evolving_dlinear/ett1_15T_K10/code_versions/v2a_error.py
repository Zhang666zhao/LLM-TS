import math
import numpy as np


def _fit_harmonics(x, t, periods, n_harm):
    cols = []
    for p in periods:
        if p is None or p < 4:
            continue
        for k in range(1, n_harm + 1):
            w = 2.0 * math.pi * k / p
            cols.append(np.sin(w * t))
            cols.append(np.cos(w * t))
    if not cols:
        return np.zeros(0), None
    A = np.stack(cols, axis=1)
    K = A.shape[1]
    AtA = A.T @ A + 1e-6 * np.eye(K)
    Atx = A.T @ x
    coef = np.linalg.solve(AtA, Atx)
    return coef, A


def _eval_harmonics(coef, t, periods, n_harm):
    if coef.size == 0:
        return np.zeros_like(t, dtype=np.float64)
    out = np.zeros_like(t, dtype=np.float64)
    idx = 0
    for p in periods:
        if p is None or p < 4:
            continue
        for k in range(1, n_harm + 1):
            w = 2.0 * math.pi * k / p
            out = out + coef[idx] * np.sin(w * t) + coef[idx + 1] * np.cos(w * t)
            idx += 2
    return out


def _ar1_vec(rng, n, win_len, c_dim, ac1, scale):
    innov = rng.normal(0.0, 1.0, size=(n, win_len, c_dim))
    out = np.empty((n, win_len, c_dim), dtype=np.float64)
    a = ac1[None, :]
    b = np.sqrt(np.maximum(1.0 - a * a, 1e-6)) * scale[None, :]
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

    ac1 = np.zeros(c_dim)
    for c in range(c_dim):
        x = hist[:, c] - mu[c]
        denom = np.sum(x * x) + 1e-9
        ac1[c] = np.clip(np.sum(x[1:] * x[:-1]) / denom, 0.5, 0.995)

    t_hist = np.arange(n_hist, dtype=np.float64)
    periods = [p1, p2]
    n_harm = 3

    # Determine actual number of harmonic columns (periods >= 4)
    n_cols = 0
    for p in periods:
        if p is not None and p >= 4:
            n_cols += 2 * n_harm

    coefs = np.zeros((c_dim, n_cols))
    for c in range(c_dim):
        x = hist[:, c] - mu[c]
        coef, _ = _fit_harmonics(x, t_hist, periods, n_harm)
        if coef.size == n_cols:
            coefs[c] = coef

    seas_rms = np.zeros(c_dim)
    resid_std = np.zeros(c_dim)
    resid_mat = np.zeros((n_hist, c_dim))
    for c in range(c_dim):
        s = _eval_harmonics(coefs[c], t_hist, periods, n_harm)
        seas_rms[c] = np.sqrt(np.mean(s * s)) if s.size else 0.0
        r = (hist[:, c] - mu[c]) - s
        resid_std[c] = np.std(r)
        resid_mat[:, c] = r
    seas_rms = np.clip(seas_rms, 0.0, 3.0 * sd)
    resid_std = np.where(resid_std < 1e-3, 0.1 * sd, resid_std)

    rn = resid_mat / (resid_std[None, :] + 1e-9)
    corr = (rn.T @ rn) / max(n_hist - 1, 1)
    corr = np.clip(corr, -1.0, 1.0)
    try:
        eigvals, eigvecs = np.linalg.eigh(corr)
        order = np.argsort(eigvals)[::-1]
        top = order[:2]
        loadings = eigvecs[:, top] * np.sqrt(np.maximum(eigvals[top], 0.0))[None, :]
    except np.linalg.LinAlgError:
        loadings = np.zeros((c_dim, 2))

    base_off = rng.normal(0.0, 0.5, size=(n_syn, 1, c_dim)) * sd[None, None, :]

    ph1 = rng.uniform(0.0, 2 * math.pi, size=(n_syn, 1, c_dim))
    ph2 = rng.uniform(0.0, 2 * math.pi, size=(n_syn, 1, c_dim))
    amp1 = np.exp(rng.normal(0.0, 0.25, size=(n_syn, 1, c_dim)))
    amp2 = np.exp(rng.normal(0.0, 0.25, size=(n_syn, 1, c_dim)))
    p1_j = np.maximum(p1 * (1.0 + rng.normal(0.0, 0.008, size=(n_syn, 1, c_dim))), 4.0)
    p2_j = np.maximum(p2 * (1.0 + rng.normal(0.0, 0.008, size=(n_syn, 1, c_dim))), 8.0)

    t = np.arange(win_len, dtype=np.float64)[None, :, None]  # (1, win_len, 1)

    seas = np.zeros((n_syn, win_len, c_dim), dtype=np.float64)
    idx = 0
    for p_idx in range(2):
        p_base = periods[p_idx]
        if p_base is None or p_base < 4:
            continue
        pj = p1_j if p_idx == 0 else p2_j
        ph = ph1 if p_idx == 0 else ph2
        amp = amp1 if p_idx == 0 else amp2
        for k in range(1, n_harm + 1):
            if idx + 1 >= n_cols:
                break
            a_sin = coefs[:, idx].reshape(1, 1, c_dim)   # (1,1,C)
            a_cos = coefs[:, idx + 1].reshape(1, 1, c_dim)
            idx += 2
            w = 2.0 * math.pi * k / pj                    # (n,1,C)
            arg = w * t + ph                              # (n,win_len,C)
            s = np.sin(arg)
            c_ = np.cos(arg)
            seas = seas + amp * (a_sin * s + a_cos * c_)

    seas_rms_syn = np.sqrt(np.mean(seas * seas, axis=1, keepdims=True)) + 1e-9
    target_rms = seas_rms.reshape(1, 1, c_dim)
    seas = seas * (target_rms / seas_rms_syn)

    trend_ac1 = np.clip(ac1 * 0.85, 0.5, 0.95)
    trend = _ar1_vec(rng, n_syn, win_len, c_dim, trend_ac1, np.ones(c_dim))
    trend = trend * (0.30 * resid_std.reshape(1, 1, c_dim))

    if loadings.shape[1] > 0:
        lat = rng.normal(0.0, 1.0, size=(n_syn, win_len, loadings.shape[1]))
        lat_smooth = np.cumsum(lat, axis=1) / np.sqrt(np.arange(1, win_len + 1))[None, :, None]
        shared = np.einsum('nwc,ck->nwk', lat_smooth, loadings)
        shared = shared * (0.25 * resid_std.reshape(1, 1, c_dim))
    else:
        shared = 0.0

    resid = rng.normal(0.0, 1.0, size=(n_syn, win_len, c_dim)) * (0.10 * resid_std.reshape(1, 1, c_dim))

    drift_slope = rng.normal(0.0, 0.15, size=(n_syn, 1, c_dim)) * resid_std.reshape(1, 1, c_dim)
    drift = drift_slope * (t / win_len)

    windows = base_off + trend + seas + shared + resid + drift

    windows = np.nan_to_num(windows, nan=0.0, posinf=0.0, neginf=0.0)
    w_std = windows.std(axis=(1, 2), keepdims=True)
    bad = (w_std < 1e-4)
    if np.any(bad):
        windows = windows + rng.normal(0.0, 0.1, size=windows.shape) * bad

    return windows.astype(np.float32)
