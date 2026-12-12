import math
import numpy as np


def _welch_psd(x, nfft):
    n = x.shape[0]
    x = x - x.mean()
    t = np.arange(n)
    A = np.stack([np.ones(n), t], axis=1)
    coef, *_ = np.linalg.lstsq(A, x, rcond=None)
    x = x - A @ coef
    w = np.hanning(n)
    xw = x * w
    spec = np.fft.rfft(xw, n=nfft)
    psd = (np.abs(spec) ** 2) / (np.sum(w ** 2) + 1e-12)
    return psd


def _estimate_spectral(history_norm, p1, p2, win_len):
    n_hist, c_dim = history_norm.shape
    nfft = 1
    while nfft < max(2 * win_len, 4 * max(p1, p2), 2 * n_hist):
        nfft *= 2
    nfreq = nfft // 2 + 1

    psd = np.zeros((c_dim, nfreq))
    for c in range(c_dim):
        psd[c] = _welch_psd(history_norm[:, c], nfft)

    k_sm = max(3, nfreq // 64)
    if k_sm % 2 == 0:
        k_sm += 1
    pad = k_sm // 2
    log_psd = np.log(psd + 1e-8)
    log_pad = np.pad(log_psd, ((0, 0), (pad, pad)), mode="edge")
    kern = np.ones(k_sm) / k_sm
    log_sm = np.apply_along_axis(lambda v: np.convolve(v, kern, mode="valid"), 1, log_pad)
    psd_sm = np.exp(log_sm)
    psd_sm = psd_sm / (psd_sm.sum(axis=1, keepdims=True) + 1e-12)

    t = np.arange(n_hist)
    A = np.stack([np.ones(n_hist), t], axis=1)
    coef, *_ = np.linalg.lstsq(A, history_norm, rcond=None)
    resid = history_norm - A @ coef
    std = resid.std(axis=0) + 1e-6
    resid_n = resid / std[None, :]
    corr = (resid_n.T @ resid_n) / n_hist
    corr = np.nan_to_num(corr, nan=0.0)
    np.fill_diagonal(corr, 1.0)

    amp_scale = std.copy()
    return psd_sm, corr, amp_scale, nfft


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

    psd_sm, corr, amp_scale, nfft = _estimate_spectral(history_norm, p1, p2, win_len)
    nfreq = psd_sm.shape[1]

    corr_reg = corr + 1e-3 * np.eye(c_dim)
    try:
        L = np.linalg.cholesky(corr_reg)
    except np.linalg.LinAlgError:
        L = np.eye(c_dim)

    # Amplitude spectrum in (nfreq, c_dim) layout for broadcasting.
    amp_spec = np.sqrt(psd_sm).T  # (nfreq, c_dim)

    zr = rng.normal(0.0, 1.0, size=(n_syn, nfreq, c_dim))
    zi = rng.normal(0.0, 1.0, size=(n_syn, nfreq, c_dim))
    zr_m = zr @ L.T
    zi_m = zi @ L.T
    zr_m = zr_m * amp_spec[None, :, :]
    zi_m = zi_m * amp_spec[None, :, :]
    spec = zr_m + 1j * zi_m  # (n_syn, nfreq, c_dim)

    spec[:, 0, :] = spec[:, 0, :].real
    if nfft % 2 == 0:
        spec[:, -1, :] = spec[:, -1, :].real

    time_series = np.fft.irfft(spec, n=nfft, axis=1)  # (n_syn, nfft, c_dim)

    max_off = max(1, nfft - win_len)
    offsets = rng.integers(0, max_off, size=n_syn)
    idx = offsets[:, None] + np.arange(win_len)[None, :]
    idx = idx % nfft
    windows = np.take_along_axis(time_series, idx[:, :, None], axis=1)

    w_std = windows.std(axis=1, keepdims=True) + 1e-6
    windows = windows / w_std
    windows = windows * amp_scale[None, None, :]

    level = history_norm.mean(axis=0)
    level_std = history_norm.std(axis=0) + 1e-6
    offset = rng.normal(0.0, 1.0, size=(n_syn, 1, c_dim)) * level_std[None, None, :] * 0.5
    windows = windows + level[None, None, :] + offset

    windows = np.nan_to_num(windows, nan=0.0, posinf=0.0, neginf=0.0)
    w_std2 = windows.std(axis=(1, 2), keepdims=True)
    if np.any(w_std2 < 1e-4):
        windows = windows + rng.normal(0.0, 1e-3, size=windows.shape)

    return windows.astype(np.float32)
