import math
import numpy as np


def _estimate_psd(hist, p1, p2, n_freq):
    """Estimate per-channel PSD on a log-spaced frequency grid from causal history.
    Returns freqs (n_freq,), psd (n_freq, C), cross_corr (C, C)."""
    n, c_dim = hist.shape
    mu = np.nanmean(hist, axis=0)
    x = hist - mu[None, :]
    # Detrend with a slow moving average to remove nonstationarity
    k = max(5, min(n // 8, 51))
    if k % 2 == 0:
        k += 1
    kernel = np.ones(k) / k
    trend = np.apply_along_axis(lambda v: np.convolve(v, kernel, mode="same"), 0, x)
    resid = x - trend
    # Window (Hann) to reduce leakage
    w = np.hanning(n)[:, None]
    xw = resid * w
    # FFT
    nfft = 1
    while nfft < 2 * n:
        nfft *= 2
    F = np.fft.rfft(xw, n=nfft, axis=0)
    psd_full = (np.abs(F) ** 2) / (nfft * np.sum(w ** 2) / n)
    freqs_full = np.fft.rfftfreq(nfft, d=1.0)
    # Log-spaced target frequencies from 1/(4*win) to 0.5
    fmin = 1.0 / max(4 * n, 8)
    fmax = 0.5
    freqs = np.geomspace(fmin, fmax, n_freq)
    psd = np.zeros((n_freq, c_dim))
    for c in range(c_dim):
        psd[:, c] = np.interp(freqs, freqs_full, psd_full[:, c])
    # Smooth PSD in log-frequency with a small kernel to stabilize
    for c in range(c_dim):
        psd[:, c] = np.convolve(psd[:, c], np.ones(3) / 3.0, mode="same")
    psd = np.maximum(psd, 1e-8)
    # Cross-channel correlation from residual covariance
    if n > c_dim + 2:
        cov = np.cov(resid.T) + 1e-6 * np.eye(c_dim)
    else:
        cov = np.diag(np.var(resid, axis=0)) + 1e-6 * np.eye(c_dim)
    d = np.sqrt(np.maximum(np.diag(cov), 1e-8))
    cross = cov / (d[:, None] * d[None, :])
    return freqs, psd, cross, d


def _spectral_trajectory(rng, n_syn, win_len, freqs, psd, cross, c_dim):
    """Generate smooth GP trajectories via spectral synthesis.
    Each window is a sum of sinusoids at random phases with amplitudes
    sqrt(PSD(f)*df), correlated across channels via cross-corr Cholesky."""
    # Cholesky of cross-channel correlation
    try:
        L = np.linalg.cholesky(cross + 1e-6 * np.eye(c_dim))
    except np.linalg.LinAlgError:
        L = np.eye(c_dim)
    n_freq = len(freqs)
    # df per band (log-spaced)
    df = np.zeros(n_freq)
    df[1:-1] = 0.5 * (freqs[2:] - freqs[:-2])
    df[0] = freqs[1] - freqs[0]
    df[-1] = freqs[-1] - freqs[-2]
    # Amplitude per (freq, channel): sqrt(psd * df)
    amp = np.sqrt(psd * df[:, None])  # (n_freq, C)
    # Random phases per window per freq per channel
    # To preserve cross-channel correlation, use shared latent phases:
    # z ~ N(0, I) per (window, freq, C), then mix via L
    z = rng.normal(0.0, 1.0, size=(n_syn, n_freq, c_dim))
    z_mix = z @ L.T  # (n_syn, n_freq, C)
    # Amplitude scale per (window, freq, C) with log-normal modulation
    amp_mod = np.exp(rng.normal(0.0, 0.25, size=(n_syn, 1, c_dim)))
    # Random phase offset per (window, freq, C)
    phase = rng.uniform(0.0, 2 * math.pi, size=(n_syn, n_freq, c_dim))
    # Time axis
    t = np.arange(win_len, dtype=np.float64)[None, :, None]  # (1, win_len, 1)
    # Build trajectory: sum over freq of amp * z_mix * cos(2*pi*f*t + phase)
    # Vectorize: (n_syn, n_freq, C) * cos(...) -> sum over freq
    # cos term: (n_syn, n_freq, win_len, C) is too big; loop over freq (short)
    out = np.zeros((n_syn, win_len, c_dim))
    for fi in range(n_freq):
        f = freqs[fi]
        a = amp[fi][None, None, :] * amp_mod  # (n_syn, 1, C)
        zm = z_mix[:, fi, :][:, None, :]  # (n_syn, 1, C)
        ph = phase[:, fi, :][:, None, :]  # (n_syn, 1, C)
        arg = 2.0 * math.pi * f * t + ph  # (n_syn, win_len, C)
        out += a * zm * np.cos(arg)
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

    # --- Estimate PSD and cross-channel structure from causal history ---
    n_freq = 48
    freqs, psd, cross, resid_std = _estimate_psd(hist, p1, p2, n_freq)

    # --- Per-window baseline offset (zero-mean, translation equivariant) ---
    base_off = rng.normal(0.0, 0.35, size=(n_syn, 1, c_dim)) * sd[None, None, :]

    # --- Spectral GP trajectory (smooth, continuous across x/y boundary) ---
    traj = _spectral_trajectory(rng, n_syn, win_len, freqs, psd, cross, c_dim)

    # --- Scale trajectory to match observed variance ---
    # The spectral synthesis gives variance ~ sum(psd*df) per channel;
    # normalize so per-channel std matches resid_std
    traj_var = np.var(traj, axis=1, keepdims=True) + 1e-9  # (n_syn, 1, C)
    target_var = (resid_std ** 2)[None, None, :]
    traj = traj * np.sqrt(target_var / traj_var)

    # --- Add a small amount of white noise for realism (not dominating) ---
    white = rng.normal(0.0, 1.0, size=(n_syn, win_len, c_dim))
    white = white * (0.08 * resid_std[None, None, :])

    # --- Compose ---
    windows = base_off + traj + white

    # --- Enforce finite & non-degenerate ---
    windows = np.nan_to_num(windows, nan=0.0, posinf=0.0, neginf=0.0)
    w_std = windows.std(axis=(1, 2), keepdims=True)
    bad = (w_std < 1e-4)
    if np.any(bad):
        windows = windows + rng.normal(0.0, 0.1, size=windows.shape) * bad

    return windows.astype(np.float32)
