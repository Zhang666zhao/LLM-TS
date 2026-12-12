import math
import numpy as np


def _welch_psd(x, nperseg=128):
    """Simple Welch PSD for a 1-D signal. Returns (freqs, psd)."""
    n = x.shape[0]
    if n < nperseg:
        nperseg = max(16, n // 2)
    step = max(1, nperseg // 2)
    window = np.hanning(nperseg)
    segs = []
    for s in range(0, n - nperseg + 1, step):
        seg = x[s:s + nperseg] * window
        segs.append(np.abs(np.fft.rfft(seg)) ** 2)
    if not segs:
        seg = x * np.hanning(n)
        segs = [np.abs(np.fft.rfft(seg)) ** 2]
    psd = np.mean(np.stack(segs, axis=0), axis=0)
    freqs = np.fft.rfftfreq(nperseg)
    return freqs, psd


def _estimate_ac1(x):
    x = x - x.mean()
    d = np.sum(x * x) + 1e-9
    return float(np.clip(np.sum(x[1:] * x[:-1]) / d, 0.3, 0.999))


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

    # --- Per-channel PSD estimated from causal history (Welch) ---
    # Use a fixed FFT length >= win_len for synthesis; estimate PSD at nperseg
    # then interpolate onto the synthesis frequency grid.
    nperseg = min(256, max(64, n_hist // 2))
    freqs_est, _ = _welch_psd(hist[:, 0], nperseg)
    n_freq_syn = win_len // 2 + 1
    freqs_syn = np.fft.rfftfreq(win_len)

    psd_syn = np.zeros((n_freq_syn, c_dim))
    for c in range(c_dim):
        _, psd_c = _welch_psd(hist[:, c], nperseg)
        # Interpolate PSD onto synthesis freqs (log-log interp for stability)
        psd_c = np.maximum(psd_c, 1e-12)
        log_psd = np.log(psd_c)
        # freqs_est starts at 0; freqs_syn also starts at 0
        interp = np.interp(freqs_syn, freqs_est, log_psd)
        psd_syn[:, c] = np.exp(interp)
        # Normalize so total variance matches observed sd^2
        # Parseval: sum of PSD over rfft bins (with proper weights) = var * win_len
        total = psd_syn[0, c] + 2.0 * np.sum(psd_syn[1:-1, c]) + psd_syn[-1, c]
        if total > 1e-12:
            psd_syn[:, c] *= (sd[c] ** 2) * win_len / total

    # --- Cross-channel correlation via shared latent factor ---
    # Compute detrended residual correlation matrix from history
    # (remove slow trend via 25-step MA to isolate fast co-movement)
    k = 25
    if n_hist > k + 2:
        kernel = np.ones(k) / k
        trend = np.apply_along_axis(
            lambda v: np.convolve(v, kernel, mode="valid"), 0, hist
        )
        resid = hist[k - 1:] - trend
        if resid.shape[0] > c_dim + 2:
            corr = np.corrcoef(resid.T)
            corr = np.nan_to_num(corr, nan=0.0)
            np.fill_diagonal(corr, 1.0)
        else:
            corr = np.eye(c_dim)
    else:
        corr = np.eye(c_dim)
    # Regularize and get Cholesky
    corr = 0.7 * corr + 0.3 * np.eye(c_dim)
    try:
        L = np.linalg.cholesky(corr + 1e-6 * np.eye(c_dim))
    except np.linalg.LinAlgError:
        L = np.eye(c_dim)

    # --- Synthesize trajectories via inverse FFT with random phase ---
    # For each window and channel: build complex spectrum with magnitude
    # sqrt(psd/2) and random phase, then irfft. Apply cross-channel mixing
    # via L so fast components are correlated.
    n_syn_f = n_freq_syn
    # Random phases: shape (n_syn, n_freq_syn, c_dim)
    phases = rng.uniform(0.0, 2 * math.pi, size=(n_syn, n_syn_f, c_dim))
    # Magnitude: sqrt(psd * win_len / 2) for non-DC/Nyquist bins
    mag = np.sqrt(np.maximum(psd_syn, 1e-12) * win_len / 2.0)  # (n_freq_syn, C)
    mag = np.broadcast_to(mag[None, :, :], (n_syn, n_syn_f, c_dim)).copy()
    # DC and Nyquist bins: real only, half magnitude
    mag[:, 0, :] = np.sqrt(np.maximum(psd_syn[0, :], 1e-12) * win_len)
    if win_len % 2 == 0:
        mag[:, -1, :] = np.sqrt(np.maximum(psd_syn[-1, :], 1e-12) * win_len)
    # Complex spectrum
    spec = mag * np.exp(1j * phases)
    spec[:, 0, :] = mag[:, 0, :] * np.sign(rng.normal(size=(n_syn, c_dim)))
    if win_len % 2 == 0:
        spec[:, -1, :] = mag[:, -1, :] * np.sign(rng.normal(size=(n_syn, c_dim)))
    # irfft along time axis -> (n_syn, win_len, C)
    traj = np.fft.irfft(spec, n=win_len, axis=1)

    # --- Cross-channel mixing on the fast (high-freq) component ---
    # Split into slow (low-freq) and fast (high-freq) via FFT mask
    spec_slow = spec.copy()
    spec_fast = spec.copy()
    cutoff = max(2, n_freq_syn // 8)
    spec_slow[:, cutoff:, :] = 0.0
    spec_fast[:, :cutoff, :] = 0.0
    slow = np.fft.irfft(spec_slow, n=win_len, axis=1)
    fast = np.fft.irfft(spec_fast, n=win_len, axis=1)
    # Mix fast across channels using L (correlated innovations)
    fast_mixed = fast @ L.T
    # Rescale fast_mixed per channel to preserve variance
    fast_std = fast.std(axis=1, keepdims=True) + 1e-9
    fast_mixed_std = fast_mixed.std(axis=1, keepdims=True) + 1e-9
    fast_mixed = fast_mixed * (fast_std / fast_mixed_std)

    traj = slow + fast_mixed

    # --- Per-window baseline offset (zero-mean, translation equivariance) ---
    base_off = rng.normal(0.0, 0.35, size=(n_syn, 1, c_dim)) * sd[None, None, :]

    # --- Per-window amplitude modulation (log-normal, mild) ---
    amp_mod = np.exp(rng.normal(0.0, 0.15, size=(n_syn, 1, c_dim)))

    windows = base_off + traj * amp_mod

    # --- Enforce finite & non-degenerate ---
    windows = np.nan_to_num(windows, nan=0.0, posinf=0.0, neginf=0.0)
    w_std = windows.std(axis=(1, 2), keepdims=True)
    bad = (w_std < 1e-4)
    if np.any(bad):
        windows = windows + rng.normal(0.0, 0.1, size=windows.shape) * bad

    return windows.astype(np.float32)
