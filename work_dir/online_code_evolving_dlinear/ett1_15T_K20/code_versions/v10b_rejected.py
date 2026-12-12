import math
import numpy as np


def _safe_fft_len(n):
    return int(2 ** math.ceil(math.log2(max(n, 8))))


def _estimate_spectral(history_norm, p1, p2, n_fft):
    """Per-channel amplitude spectrum (shape (n_freq, C)) and cross-channel
    coherence matrix (C, C), estimated causally from visible history."""
    n_hist, c_dim = history_norm.shape

    # Detrend with a long moving average to isolate seasonal + residual.
    k = max(3, min(n_hist // 4, 2 * p1 + 1))
    if k % 2 == 0:
        k += 1
    pad = k // 2
    padded = np.pad(history_norm, ((pad, pad), (0, 0)), mode="edge")
    kernel = np.ones(k) / k
    trend = np.empty_like(history_norm)
    for c in range(c_dim):
        trend[:, c] = np.convolve(padded[:, c], kernel, mode="valid")
    resid = history_norm - trend

    seg = min(n_hist, n_fft)
    win = np.hanning(seg)
    n_freq = n_fft // 2 + 1
    amp_spec = np.zeros((n_freq, c_dim))
    coh = np.zeros((c_dim, c_dim))
    n_seg = max(1, n_hist // seg)

    for s in range(n_seg):
        start = s * seg
        end = start + seg
        if end > n_hist:
            start = n_hist - seg
            end = n_hist
        chunk = resid[start:end] * win[:, None]
        F = np.fft.rfft(chunk, n=n_fft, axis=0)  # (n_freq, C)
        amp_spec += np.abs(F) ** 2
        # Cross-spectrum averaged over frequency for coherence.
        P = F[:, :, None] * np.conj(F[:, None, :])  # (n_freq, C, C)
        coh += np.abs(P).mean(axis=0)

    amp_spec /= float(n_seg)
    amp_spec = np.sqrt(amp_spec + 1e-12)  # (n_freq, C)
    coh /= float(n_seg)

    # Normalize coherence to [-1, 1] using per-channel power.
    ch_pow = (amp_spec ** 2).mean(axis=0) + 1e-9  # (C,)
    denom = np.sqrt(np.outer(ch_pow, ch_pow))
    coh = coh / denom
    np.fill_diagonal(coh, 1.0)
    coh = np.clip(coh, -0.999, 0.999)

    resid_std = np.std(resid, axis=0) + 1e-6
    level = np.mean(history_norm, axis=0)
    trend_std = np.std(trend, axis=0) + 1e-6

    return amp_spec, coh, resid_std, level, trend_std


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

    n_fft = _safe_fft_len(max(win_len, 2 * p2, 2 * p1, 64))
    n_freq = n_fft // 2 + 1

    amp_spec, coh, resid_std, level, trend_std = _estimate_spectral(
        history_norm, p1, p2, n_fft
    )

    # Calibrate spectral amplitude so total power matches residual std.
    power = (amp_spec ** 2).sum(axis=0) + 1e-12  # (C,)
    scale = resid_std / np.sqrt(power / float(n_freq))
    amp_spec = amp_spec * scale[None, :]  # (n_freq, C)

    # Cholesky factor of coherence for correlated channel synthesis.
    try:
        L = np.linalg.cholesky(coh + 1e-3 * np.eye(c_dim))
    except np.linalg.LinAlgError:
        L = np.eye(c_dim)

    # Shared latent complex spectrum per window (n_syn, n_freq).
    shared_phase = rng.uniform(0.0, 2.0 * math.pi, size=(n_syn, n_freq))
    shared = np.exp(1j * shared_phase)

    # Per-channel independent phase for uncorrelated component.
    ind_phase = rng.uniform(0.0, 2.0 * math.pi, size=(n_syn, n_freq, c_dim))
    ind = np.exp(1j * ind_phase)

    # Mix shared + independent using coherence loadings (first column of L).
    load = L[:, 0]  # (C,)
    load_norm = np.sqrt(np.sum(load ** 2)) + 1e-9
    w = np.clip(np.abs(load) / load_norm, 0.0, 1.0)  # (C,)

    spec = np.empty((n_syn, n_freq, c_dim), dtype=np.complex128)
    for c in range(c_dim):
        wc = w[c]
        spec[:, :, c] = amp_spec[:, c][None, :] * (
            wc * shared + math.sqrt(max(1.0 - wc * wc, 0.0)) * ind[:, :, c]
        )

    traj = np.fft.irfft(spec, n=n_fft, axis=1)[:, :win_len, :]  # (n_syn, win_len, C)

    # Smooth low-frequency drift (1/f^2 envelope, DC removed).
    f = np.arange(n_freq)
    env = 1.0 / (1.0 + (f / max(1.0, n_fft / max(p2, 1))) ** 2)
    env[0] = 0.0
    low_phase = rng.uniform(0.0, 2.0 * math.pi, size=(n_syn, n_freq))
    low_spec = np.exp(1j * low_phase) * env[None, :]
    drift = np.fft.irfft(low_spec, n=n_fft, axis=1)[:, :win_len]  # (n_syn, win_len)
    drift = drift / (drift.std(axis=1, keepdims=True) + 1e-6)
    drift = drift[:, :, None] * (trend_std[None, None, :] * 0.5)

    # Symmetric per-window level offset around observed mean (no one-sided bias).
    base = level[None, :] + rng.normal(0.0, 1.0, size=(n_syn, c_dim)) * (
        trend_std[None, :] * 0.5
    )

    windows = base[:, None, :] + drift + traj

    windows = np.nan_to_num(windows, nan=0.0, posinf=0.0, neginf=0.0)
    w_std = windows.std(axis=(1, 2), keepdims=True)
    if np.any(w_std < 1e-4):
        windows = windows + rng.normal(0.0, 1e-3, size=windows.shape)

    return windows.astype(np.float32)
