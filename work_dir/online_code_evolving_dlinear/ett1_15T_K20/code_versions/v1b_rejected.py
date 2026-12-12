import math
import numpy as np


def _estimate_channel_stats(history_norm, p1, p2):
    n, c = history_norm.shape
    mu = history_norm.mean(axis=0)
    sd = history_norm.std(axis=0) + 1e-6
    z = (history_norm - mu) / sd
    ac1 = np.zeros(c)
    acp1 = np.zeros(c)
    acp2 = np.zeros(c)
    for k in range(c):
        x = z[:, k]
        if n > 2:
            ac1[k] = np.corrcoef(x[:-1], x[1:])[0, 1]
        lag1 = min(p1, n - 2)
        if lag1 >= 1:
            acp1[k] = np.corrcoef(x[:-lag1], x[lag1:])[0, 1]
        lag2 = min(p2, n - 2)
        if lag2 >= 1 and lag2 < n - 1:
            acp2[k] = np.corrcoef(x[:-lag2], x[lag2:])[0, 1]
    if n > 4:
        k = 5
        sm = np.apply_along_axis(lambda v: np.convolve(v, np.ones(k) / k, mode="valid"), 0, z)
        if sm.shape[0] > 2:
            cc = np.corrcoef(sm.T)
        else:
            cc = np.eye(c)
    else:
        cc = np.eye(c)
    cc = np.nan_to_num(cc, nan=0.0)
    np.fill_diagonal(cc, 1.0)
    return mu, sd, np.clip(ac1, -0.99, 0.99), np.clip(acp1, -0.99, 0.99), np.clip(acp2, -0.99, 0.99), cc


def _ar1_batch(rng, n_syn, length, phi, sigma):
    phi = float(np.clip(phi, -0.999, 0.999))
    eps = rng.normal(0.0, sigma, size=(n_syn, length))
    out = np.empty_like(eps)
    out[:, 0] = eps[:, 0]
    for t in range(1, length):
        out[:, t] = phi * out[:, t - 1] + eps[:, t]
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
    history_norm = np.asarray(history_norm, dtype=np.float64)
    n_hist, c_dim = history_norm.shape
    win_len = seq_len + pred_len

    mu, sd, ac1, acp1, acp2, cc = _estimate_channel_stats(history_norm, p1, p2)

    # shared slow latent
    try:
        eigvals, eigvecs = np.linalg.eigh(cc)
    except np.linalg.LinAlgError:
        eigvals, eigvecs = np.ones(c_dim), np.eye(c_dim)
    eigvals = np.clip(eigvals, 0.0, None)
    v = eigvecs[:, -1]
    v = v / (np.linalg.norm(v) + 1e-9)

    phi_shared = 0.95
    shared = _ar1_batch(rng, n_syn, win_len, phi_shared, 1.0)
    shared = shared / (shared.std(axis=1, keepdims=True) + 1e-6)
    # shape (n_syn, win_len, 1)
    shared3 = shared[:, :, None]

    # per-channel AR(1) noise -> (n_syn, win_len, C)
    per_ch_noise = np.empty((n_syn, win_len, c_dim), dtype=np.float64)
    for k in range(c_dim):
        phi_k = float(np.clip(ac1[k], -0.95, 0.95))
        sig_k = math.sqrt(max(1.0 - phi_k * phi_k, 1e-3))
        per_ch_noise[:, :, k] = _ar1_batch(rng, n_syn, win_len, phi_k, sig_k)

    # periodic components
    t = np.arange(win_len, dtype=np.float64)  # (win_len,)
    amp1 = np.sqrt(np.clip(np.abs(acp1), 0.0, 0.99))  # (C,)
    amp2 = np.sqrt(np.clip(np.abs(acp2), 0.0, 0.99))

    ph1 = rng.uniform(0.0, 2.0 * math.pi, size=(n_syn, 1, c_dim))
    ph2 = rng.uniform(0.0, 2.0 * math.pi, size=(n_syn, 1, c_dim))
    jit1 = rng.uniform(0.6, 1.4, size=(n_syn, 1, c_dim))
    jit2 = rng.uniform(0.6, 1.4, size=(n_syn, 1, c_dim))
    sgn1 = np.sign(acp1)[None, None, :]
    sgn2 = np.sign(acp2)[None, None, :]

    w1 = 2.0 * math.pi / max(p1, 1)
    w2 = 2.0 * math.pi / max(p2, 1)
    # (1, win_len, 1) + (n_syn, 1, C) -> (n_syn, win_len, C)
    sin1 = np.sin(w1 * t[None, :, None] + ph1)
    sin2 = np.sin(w2 * t[None, :, None] + ph2)
    per1 = amp1[None, None, :] * jit1 * sin1 * sgn1
    per2 = amp2[None, None, :] * jit2 * sin2 * sgn2

    # coupling weight
    off = cc - np.eye(c_dim)
    coupling = float(np.clip(np.mean(np.abs(off)) * 2.0, 0.0, 0.7))
    # (1, 1, C)
    w_shared = (v * coupling)[None, None, :]

    # (n_syn, win_len, C) via explicit broadcast
    signal = (
        w_shared * shared3
        + (1.0 - coupling) * per_ch_noise
        + per1
        + per2
    )

    sig_std = signal.std(axis=1, keepdims=True) + 1e-6
    signal = signal / sig_std
    scale_jit = rng.uniform(0.85, 1.15, size=(n_syn, 1, c_dim))
    signal = signal * scale_jit

    windows = signal * sd[None, None, :] + mu[None, None, :]

    windows = np.nan_to_num(windows, nan=0.0, posinf=0.0, neginf=0.0)
    if windows.std() < 1e-4:
        windows = windows + rng.normal(0.0, 1e-2, size=windows.shape)
    return windows.astype(np.float32)
