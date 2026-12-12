import math
import numpy as np


def _acf_target(hist, p1, max_lag):
    """Per-channel sample ACF up to max_lag (biased, normalized)."""
    n, c_dim = hist.shape
    x = hist - hist.mean(axis=0, keepdims=True)
    var = np.sum(x * x, axis=0) + 1e-9
    acf = np.zeros((c_dim, max_lag + 1))
    acf[:, 0] = 1.0
    for k in range(1, max_lag + 1):
        acf[:, k] = np.sum(x[k:] * x[:-k], axis=0) / var
    return acf


def _build_psd(c_dim, win_len, p1, p2, ac1, ac_p1):
    """Construct per-channel real PSD (c_dim, win_len//2+1)."""
    nf = win_len // 2 + 1
    freqs = np.arange(nf, dtype=np.float64) / float(win_len)  # cycles/step
    psd = np.zeros((c_dim, nf))

    # --- Slow OU-like component: Lorentzian from AR(1) coefficient ac1 ---
    a = np.clip(ac1, 0.3, 0.999)
    denom = 1.0 + a[:, None] ** 2 - 2.0 * a[:, None] * np.cos(2.0 * math.pi * freqs[None, :])
    psd += (1.0 - a[:, None] ** 2) / np.maximum(denom, 1e-6)

    # --- Seasonal comb at p1 (harmonics, signed by ac_p1) ---
    f1 = 1.0 / float(p1)
    width1 = 1.5 / float(win_len)
    seas_amp = np.maximum(np.abs(ac_p1), 0.02)
    for h in range(1, 5):
        fh = h * f1
        if fh >= 0.5:
            break
        peak = np.exp(-0.5 * ((freqs - fh) / width1) ** 2)
        peak = peak + np.exp(-0.5 * ((freqs + fh) / width1) ** 2)
        psd += seas_amp[:, None] * (0.6 ** (h - 1)) * peak[None, :] * 2.0

    # --- Secondary period p2 (weak, low-freq) ---
    f2 = 1.0 / float(p2)
    width2 = 2.0 / float(win_len)
    peak2 = np.exp(-0.5 * ((freqs - f2) / width2) ** 2)
    peak2 = peak2 + np.exp(-0.5 * ((freqs + f2) / width2) ** 2)
    psd += 0.15 * peak2[None, :]

    # --- Floor (white noise) ---
    psd += 0.02

    # --- Normalize each channel PSD to unit integral (variance 1) ---
    integ = psd[:, 1:-1].sum(axis=1) * 2.0 + psd[:, 0] + psd[:, -1]
    psd = psd / np.maximum(integ[:, None], 1e-9)
    return psd, freqs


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

    # --- Robust per-channel stats ---
    mu = np.nanmean(hist, axis=0)
    sd = np.nanstd(hist, axis=0)
    sd = np.where(sd < 1e-3, 1.0, sd)

    # --- Target ACF features from history ---
    max_lag = max(p1, 2)
    acf = _acf_target(hist, p1, max_lag)
    ac1 = np.clip(acf[:, 1], 0.3, 0.995)
    ac_p1 = acf[:, min(p1, max_lag)]

    # --- Build per-channel PSD ---
    psd, freqs = _build_psd(c_dim, win_len, p1, p2, ac1, ac_p1)

    # --- Cross-channel correlation via shared low-rank factor ---
    x = hist - mu[None, :]
    if n_hist > c_dim + 2:
        cov = np.cov(x.T) + 1e-6 * np.eye(c_dim)
    else:
        cov = np.diag(sd ** 2) + 1e-6 * np.eye(c_dim)
    d = np.sqrt(np.maximum(np.diag(cov), 1e-9))
    corr = cov / np.outer(d, d)
    corr = np.clip(corr, -0.99, 0.99)
    np.fill_diagonal(corr, 1.0)
    try:
        Lc = np.linalg.cholesky(corr + 1e-6 * np.eye(c_dim))
    except np.linalg.LinAlgError:
        Lc = np.eye(c_dim)

    # --- Spectral synthesis: complex Gaussian per freq, per channel ---
    nf = psd.shape[1]
    amp = np.sqrt(psd / 2.0)  # (C, nf)

    zr = rng.normal(0.0, 1.0, size=(n_syn, nf, c_dim))
    zi = rng.normal(0.0, 1.0, size=(n_syn, nf, c_dim))
    # Correlate across channels: contract channel axis explicitly.
    # zr: (n_syn, nf, C) ; Lc: (C, C) ; result (n_syn, nf, C)
    zr = np.einsum('sfc,dc->sfd', zr, Lc)
    zi = np.einsum('sfc,dc->sfd', zi, Lc)

    # Scale by per-channel amplitude: amp is (C, nf) -> (1, nf, C)
    spec = (zr + 1j * zi) * amp.T[None, :, :]  # (n_syn, nf, C)

    # Enforce Hermitian symmetry for real output
    spec[:, 0, :] = spec[:, 0, :].real
    if win_len % 2 == 0:
        spec[:, -1, :] = spec[:, -1, :].real

    # Inverse FFT along time axis -> real trajectory
    traj = np.fft.irfft(spec, n=win_len, axis=1)  # (n_syn, win_len, C)

    # Normalize each channel trajectory to unit variance then scale by sd
    traj_std = traj.std(axis=1, keepdims=True) + 1e-9
    traj = traj / traj_std * sd[None, None, :]

    # --- Per-window baseline offset (zero-mean, translation-equivariant) ---
    base_off = rng.normal(0.0, 0.4, size=(n_syn, 1, c_dim)) * sd[None, None, :]

    # --- Per-window amplitude modulation (log-normal) ---
    amp_mod = np.exp(rng.normal(0.0, 0.25, size=(n_syn, 1, c_dim)))

    windows = base_off + traj * amp_mod

    # --- Enforce finite & non-degenerate ---
    windows = np.nan_to_num(windows, nan=0.0, posinf=0.0, neginf=0.0)
    w_std = windows.std(axis=(1, 2), keepdims=True)
    bad = (w_std < 1e-4)
    if np.any(bad):
        windows = windows + rng.normal(0.0, 0.1, size=windows.shape) * bad

    return windows.astype(np.float32)
