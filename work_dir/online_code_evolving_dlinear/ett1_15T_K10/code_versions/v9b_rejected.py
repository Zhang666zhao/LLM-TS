import math
import numpy as np


def _welch_psd(x, nfft):
    """Welch-averaged periodogram of a 1D signal. Returns (psd, freqs) with
    psd length nfft//2+1."""
    n = x.shape[0]
    if n < nfft:
        # zero-pad single segment
        seg = np.zeros(nfft)
        seg[:n] = x
        segs = seg[None, :]
    else:
        step = max(1, nfft // 2)
        starts = np.arange(0, n - nfft + 1, step)
        if starts.size == 0:
            starts = np.array([0])
        segs = np.stack([x[s:s + nfft] for s in starts], axis=0)
    # Hann window
    w = np.hanning(nfft)
    segs = segs - segs.mean(axis=1, keepdims=True)
    segs = segs * w[None, :]
    spec = np.fft.rfft(segs, n=nfft, axis=1)
    psd = np.mean(np.abs(spec) ** 2, axis=0)
    # Normalize by window power so integral ~ variance
    wpow = np.sum(w ** 2)
    psd = psd / (wpow + 1e-12)
    return psd


def _smooth_psd(psd, k):
    """Log-domain smoothing of a PSD to reduce noise."""
    k = max(3, int(k))
    if k % 2 == 0:
        k += 1
    lp = np.log(psd + 1e-12)
    # circular-ish smoothing: reflect edges
    pad = k // 2
    lp_pad = np.concatenate([lp[pad:0:-1], lp, lp[-2:-pad - 2:-1]]) if pad > 0 else lp
    kernel = np.ones(k) / k
    sm = np.convolve(lp_pad, kernel, mode="valid")
    return np.exp(sm[:psd.shape[0]])


def _estimate_ac1(x):
    x = x - x.mean()
    d = np.sum(x * x) + 1e-9
    return float(np.clip(np.sum(x[1:] * x[:-1]) / d, 0.0, 0.999))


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

    # --- Per-channel standardization for spectral estimation ---
    mu = np.nanmean(hist, axis=0)
    sd = np.nanstd(hist, axis=0)
    sd = np.where(sd < 1e-3, 1.0, sd)
    xc = (hist - mu[None, :]) / sd[None, :]

    # --- FFT size: power of 2 >= win_len, at least 256 for resolution ---
    nfft = 1
    while nfft < max(win_len, 256):
        nfft *= 2
    nfreq = nfft // 2 + 1

    # --- Per-channel Welch PSD ---
    psd = np.empty((c_dim, nfreq))
    for c in range(c_dim):
        psd[c] = _welch_psd(xc[:, c], nfft)
    # Smoothing width: modest, to keep peaks at p1/p2 but denoise
    smooth_k = max(3, nfreq // 64)
    psd_sm = np.empty_like(psd)
    for c in range(c_dim):
        psd_sm[c] = _smooth_psd(psd[c], smooth_k)
    # Ensure strictly positive floor
    psd_sm = np.maximum(psd_sm, 1e-6 * np.mean(psd_sm, axis=1, keepdims=True) + 1e-9)

    # --- Cross-channel coherence from detrended residual ---
    # Use the same segments as Welch; here approximate with global correlation
    # of band-passed residuals (remove slow trend via mean-subtraction only).
    # For robustness, use correlation of first-differenced signal as proxy for
    # high-frequency coherence, and correlation of raw as low-frequency.
    # We build a single cross-channel correlation matrix from the residual.
    # Detrend with a 25-step moving average to mimic DLinear decomposition.
    k = 25
    kk = min(k, n_hist)
    pad = np.concatenate([np.repeat(xc[:1], kk - 1, axis=0), xc], axis=0)
    csum = np.cumsum(pad, axis=0)
    ma = (csum[kk - 1:] - csum[:-(kk - 1)]) / kk
    resid = xc - ma[:n_hist]
    cov = np.cov(resid.T) + 1e-6 * np.eye(c_dim)
    # Normalize to correlation
    d = np.sqrt(np.maximum(np.diag(cov), 1e-9))
    corr = cov / (d[:, None] * d[None, :])
    np.fill_diagonal(corr, 1.0)
    # Shrink toward identity (avoid overfitting small sample)
    shrink = 0.3
    corr_s = (1.0 - shrink) * corr + shrink * np.eye(c_dim)
    # Cholesky
    try:
        Lc = np.linalg.cholesky(corr_s + 1e-6 * np.eye(c_dim))
    except np.linalg.LinAlgError:
        Lc = np.eye(c_dim)

    # --- Per-window random Fourier phases (i.i.d. across n_syn) ---
    # Amplitude spectrum: sqrt(psd_sm[c]) * sqrt(nfft) so that IFFT yields
    # realizations with variance ~ psd integral (Parseval).
    # We sample complex Gaussian coefficients scaled by sqrt(psd).
    # Shape: (n_syn, nfreq, C)
    # Draw real+imag Gaussian, then modulate by sqrt(psd) and apply cross-channel
    # mixing via Lc so channels share coherent phase components.
    zr = rng.normal(0.0, 1.0, size=(n_syn, nfreq, c_dim))
    zi = rng.normal(0.0, 1.0, size=(n_syn, nfreq, c_dim))
    # Apply cross-channel mixing: mix = z @ Lc^T (per frequency, per window)
    # zr, zi shape (n_syn, nfreq, C) -> einsum
    mixr = np.einsum("nfk,ck->nfc", zr, Lc)
    mixi = np.einsum("nfk,ck->nfc", zi, Lc)
    # Scale by sqrt(psd)
    amp = np.sqrt(psd_sm.T)[None, :, :]  # (1, nfreq, C)
    coef = (mixr + 1j * mixi) * amp

    # Enforce Hermitian symmetry for real IFFT:
    # DC and Nyquist must be real
    coef[:, 0, :] = coef[:, 0, :].real
    if nfft % 2 == 0:
        coef[:, -1, :] = coef[:, -1, :].real

    # --- IFFT to time domain: shape (n_syn, nfft, C) ---
    traj = np.fft.irfft(coef, n=nfft, axis=1)
    # Scale: irfft with nfft divides by nfft; multiply by sqrt(nfft) to match
    # Parseval variance (since we scaled coefficient by sqrt(psd) not sqrt(psd*nfft))
    traj = traj * math.sqrt(nfft)

    # --- Extract a random window of length win_len from each trajectory ---
    # Random start offset per window (i.i.d.) — ensures phase diversity
    max_start = nfft - win_len
    if max_start > 0:
        starts = rng.integers(0, max_start + 1, size=n_syn)
    else:
        starts = np.zeros(n_syn, dtype=np.int64)
    # Gather: build index array
    t_idx = starts[:, None] + np.arange(win_len)[None, :]  # (n_syn, win_len)
    t_idx = t_idx % nfft
    # Extract
    windows = np.take_along_axis(
        traj, t_idx[:, :, None], axis=1
    )  # (n_syn, win_len, C)

    # --- Restore per-channel scale ---
    windows = windows * sd[None, None, :]

    # --- Optional small per-window amplitude jitter (log-normal, mean 1) ---
    amp_jit = np.exp(rng.normal(0.0, 0.15, size=(n_syn, 1, c_dim)))
    windows = windows * amp_jit

    # --- Enforce finite & non-degenerate ---
    windows = np.nan_to_num(windows, nan=0.0, posinf=0.0, neginf=0.0)
    w_std = windows.std(axis=(1, 2), keepdims=True)
    bad = (w_std < 1e-4)
    if np.any(bad):
        windows = windows + rng.normal(0.0, 0.1, size=windows.shape) * bad

    return windows.astype(np.float32)
