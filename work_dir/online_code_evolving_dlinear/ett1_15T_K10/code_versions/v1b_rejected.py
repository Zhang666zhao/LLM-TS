import math
import numpy as np


def _estimate_channel_stats(history_norm, p1, p2):
    """Robust per-channel stats from causal history: AC1, seasonal amplitudes, noise scale."""
    n, c = history_norm.shape
    h = history_norm - history_norm.mean(axis=0, keepdims=True)
    var = np.maximum(h.var(axis=0), 1e-6)
    # lag-1 autocorrelation
    ac1 = np.zeros(c)
    if n > 1:
        ac1 = (h[1:] * h[:-1]).sum(axis=0) / (np.maximum((h[:-1] ** 2).sum(axis=0), 1e-6))
    ac1 = np.clip(ac1, 0.0, 0.999)
    # seasonal amplitude via least-squares fit of sin/cos at p1 and p2
    t = np.arange(n, dtype=np.float64)
    cols = [np.ones_like(t)]
    for p in (p1, p2):
        if p and p > 1:
            w = 2.0 * math.pi / p
            cols.append(np.sin(w * t))
            cols.append(np.cos(w * t))
    A = np.stack(cols, axis=1)
    # ridge-stabilized lstsq per channel
    AtA = A.T @ A + 1e-3 * np.eye(A.shape[1])
    coef = np.linalg.solve(AtA, A.T @ h)  # (k, c)
    amp_p1 = np.sqrt(coef[1] ** 2 + coef[2] ** 2) if A.shape[1] >= 3 else np.zeros(c)
    amp_p2 = np.sqrt(coef[3] ** 2 + coef[4] ** 2) if A.shape[1] >= 5 else np.zeros(c)
    resid = h - A @ coef
    noise = np.sqrt(np.maximum(resid.var(axis=0), 1e-6))
    return ac1, amp_p1, amp_p2, noise, var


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
    """Parametric phase/level/amplitude-diverse stochastic synthesis.

    Each window is drawn i.i.d. as:
      x(t) = base + amp_slow*slow_trend(t) + amp1*sin(2pi t/p1 + phi1)
             + amp2*sin(2pi t/p2 + phi2) + AR(1) noise
    with random base offset, random phases, and amplitude jitter, so the
    training distribution is translation-equivariant and phase-diverse.
    """
    rng = np.random.default_rng(seed)
    n_hist, c_dim = history_norm.shape
    win_len = seq_len + pred_len
    t = np.arange(win_len, dtype=np.float64)

    ac1, amp_p1, amp_p2, noise, var = _estimate_channel_stats(history_norm, p1, p2)

    # Per-window random baseline offset (translation equivariance)
    base = rng.normal(0.0, 1.0, size=(n_syn, 1, c_dim)) * np.sqrt(var)[None, None, :] * 0.6

    # Random phases per window/channel
    phi1 = rng.uniform(0.0, 2.0 * math.pi, size=(n_syn, 1, c_dim))
    phi2 = rng.uniform(0.0, 2.0 * math.pi, size=(n_syn, 1, c_dim))

    # Amplitude jitter (lognormal-ish around estimated amplitude)
    amp1_j = amp_p1[None, None, :] * rng.uniform(0.6, 1.4, size=(n_syn, 1, c_dim))
    amp2_j = amp_p2[None, None, :] * rng.uniform(0.6, 1.4, size=(n_syn, 1, c_dim))

    w1 = 2.0 * math.pi / max(p1, 2)
    w2 = 2.0 * math.pi / max(p2, 2)
    s1 = np.sin(w1 * t[None, :, None] + phi1)
    s2 = np.sin(w2 * t[None, :, None] + phi2)
    seasonal = amp1_j * s1 + amp2_j * s2

    # Slow stochastic trend: random-walk-like smooth component via integrated white noise
    # Build AR(1)-driven trend with per-channel persistence from ac1.
    a = np.clip(ac1, 0.5, 0.995)[None, None, :]
    # innovation scale matched to noise level and persistence
    innov_scale = noise[None, None, :] * np.sqrt(np.maximum(1.0 - a ** 2, 1e-3)) * 0.5
    eps = rng.standard_normal(size=(n_syn, win_len, c_dim))
    # vectorized AR(1) via cumulative product/scaling (no python loop over n_syn)
    # x_t = a*x_{t-1} + eps_t  -> use scan via cumulative products
    # For stability and vectorization, use an IIR-like closed form:
    # x_t = sum_{k=0}^{t} a^{t-k} eps_k. Compute via log-domain cumsum trick.
    # Simpler: use scipy-free recurrence with np.cumprod on powers is O(win_len) python loop
    # over win_len (allowed). Vectorize across n_syn and channels.
    ar = np.empty_like(eps)
    prev = np.zeros((n_syn, c_dim))
    a_flat = a[0, 0, :]
    for ti in range(win_len):
        prev = a_flat * prev + eps[:, ti, :] * innov_scale[0, 0, :]
        ar[:, ti, :] = prev
    # Normalize AR component to unit-ish scale then scale by noise
    ar = ar / np.maximum(ar.std(axis=1, keepdims=True), 1e-6) * noise[None, None, :] * 0.6

    # Add a slow drift component (very low frequency) to mimic slow_ma_var_ratio
    drift_phase = rng.uniform(0.0, 2.0 * math.pi, size=(n_syn, 1, c_dim))
    drift_freq = rng.uniform(0.5, 1.5, size=(n_syn, 1, c_dim)) / max(p2, 2)
    drift = np.sin(2.0 * math.pi * drift_freq * t[None, :, None] + drift_phase)
    drift = drift * noise[None, None, :] * 0.4

    windows = base + seasonal + ar + drift

    # Ensure finite and non-degenerate
    windows = np.nan_to_num(windows, nan=0.0, posinf=0.0, neginf=0.0)
    std = windows.std(axis=1, keepdims=True)
    if np.any(std < 1e-4):
        windows = windows + rng.normal(0.0, 1e-3, size=windows.shape)
    return windows.astype(np.float32)
