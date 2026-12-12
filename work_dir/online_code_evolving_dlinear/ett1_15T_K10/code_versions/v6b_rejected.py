import math
import numpy as np


def _estimate_psd(hist, n_fft, c_dim):
    """Estimate per-channel one-sided PSD from causal history via Welch-style
    averaged periodogram with Hann window. Returns (freqs, psd (n_fft//2+1, C))."""
    n, C = hist.shape
    x = hist - hist.mean(axis=0, keepdims=True)
    # Segment length: aim for ~4-8 segments
    seg = min(n, max(64, n // 4))
    seg = int(2 ** math.floor(math.log2(seg)))
    n_seg = max(1, (n - seg) // (seg // 2) + 1) if n > seg else 1
    win = np.hanning(seg)[:, None]
    psd = np.zeros((seg // 2 + 1, C))
    cnt = 0
    starts = np.arange(0, n - seg + 1, seg // 2) if n > seg else np.array([0])
    for s in starts:
        seg_x = x[s:s + seg] * win
        F = np.fft.rfft(seg_x, axis=0)
        psd += (np.abs(F) ** 2) / (np.sum(win ** 2) * seg)
        cnt += 1
    psd /= max(cnt, 1)
    # Resample to n_fft grid (linear interp on frequency)
    f_src = np.fft.rfftfreq(seg)
    f_dst = np.fft.rfftfreq(n_fft)
    psd_out = np.zeros((len(f_dst), C))
    for c in range(C):
        psd_out[:, c] = np.interp(f_dst, f_src, psd[:, c])
    return f_dst, psd_out


def _smooth_psd(psd, n_fft):
    """Light log-domain smoothing to avoid overfitting to noise."""
    k = max(3, n_fft // 64)
    kernel = np.ones(k) / k
    log_psd = np.log(psd + 1e-9)
    pad = np.concatenate([log_psd[-k:], log_psd, log_psd[:k]], axis=0)
    out = np.apply_along_axis(lambda v: np.convolve(v, kernel, mode="valid"), 0, pad)
    return np.exp(out[:len(psd)])


def _spectral_synth(rng, n_syn, win_len, n_fft, psd, c_dim):
    """Draw n_syn independent realizations of a stationary GP whose PSD is `psd`.
    Uses spectral synthesis: fill complex Fourier coefficients with random phases
    and magnitudes sqrt(psd), then irfft. Returns (n_syn, win_len, C) window."""
    # Use a padded FFT length >= win_len for smooth circular convolution
    n_fft_eff = max(n_fft, win_len + 32)
    n_fft_eff = int(2 ** math.ceil(math.log2(n_fft_eff)))
    # Resample psd to n_fft_eff grid
    f_src = np.fft.rfftfreq(n_fft)
    f_dst = np.fft.rfftfreq(n_fft_eff)
    psd_eff = np.zeros((len(f_dst), c_dim))
    for c in range(c_dim):
        psd_eff[:, c] = np.interp(f_dst, f_src, psd[:, c])
    psd_eff = np.maximum(psd_eff, 1e-9)

    half = len(f_dst)
    # Random complex coefficients: magnitude sqrt(psd/2) per real DOF
    # For rfft of real signal: |F[k]|^2 ~ psd[k] * n_fft_eff / 2 for k>0, DC/nyquist special
    # Simpler: draw standard normals, scale by sqrt(psd_eff), then irfft.
    amp = np.sqrt(psd_eff * n_fft_eff)  # (half, C)
    # Random phases
    phase = rng.uniform(0.0, 2 * math.pi, size=(n_syn, half, c_dim))
    # DC and Nyquist must be real (phase=0 or pi)
    phase[:, 0, :] = 0.0
    if n_fft_eff % 2 == 0:
        phase[:, -1, :] = 0.0
    coeff = amp[None, :, :] * np.exp(1j * phase)  # (n_syn, half, C)
    # irfft along time axis
    sig = np.fft.irfft(coeff, n=n_fft_eff, axis=1)  # (n_syn, n_fft_eff, C)
    # Random circular offset per window/channel for phase diversity
    off = rng.integers(0, n_fft_eff, size=(n_syn, c_dim))
    # Gather via roll (vectorized using take_along_axis)
    idx = (np.arange(win_len)[None, :, None] + off[:, None, :]) % n_fft_eff
    sig = np.take_along_axis(sig, idx, axis=1)  # (n_syn, win_len, C)
    return sig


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

    # --- Per-channel stats ---
    mu = np.nanmean(hist, axis=0)
    sd = np.nanstd(hist, axis=0)
    sd = np.where(sd < 1e-3, 1.0, sd)

    # --- Estimate per-channel PSD from causal history ---
    n_fft = 1
    while n_fft < max(win_len, 256):
        n_fft *= 2
    freqs, psd = _estimate_psd(hist, n_fft, c_dim)
    psd = _smooth_psd(psd, n_fft)

    # --- Whiten cross-channel correlation: use a shared latent + per-channel
    #     colored noise to preserve cross-channel structure without forcing
    #     identical phase. Estimate cross-channel correlation from residuals.
    # Simple approach: draw one shared spectral realization + per-channel
    # independent realizations, mix with estimated correlation.
    n_fft_eff = 1
    while n_fft_eff < win_len + 32:
        n_fft_eff *= 2
    f_dst = np.fft.rfftfreq(n_fft_eff)
    half = len(f_dst)
    f_src = np.fft.rfftfreq(n_fft)
    psd_eff = np.zeros((half, c_dim))
    for c in range(c_dim):
        psd_eff[:, c] = np.interp(f_dst, f_src, psd[:, c])
    psd_eff = np.maximum(psd_eff, 1e-9)

    # Cross-channel correlation from history residuals (after removing mean)
    x = hist - mu[None, :]
    # Use detrended (subtract slow MA) to get fast residual correlation
    k = 25
    if n_hist > k + 2:
        ma = np.cumsum(np.concatenate([np.zeros((1, c_dim)), x], axis=0), axis=0)
        ma = (ma[k:] - ma[:-k]) / k
        resid = x[k - 1:] - ma
    else:
        resid = x
    if resid.shape[0] > c_dim + 2:
        corr = np.corrcoef(resid.T)
        corr = np.nan_to_num(corr, nan=0.0)
        np.fill_diagonal(corr, 1.0)
        # Regularize toward identity
        corr = 0.7 * corr + 0.3 * np.eye(c_dim)
        try:
            L = np.linalg.cholesky(corr + 1e-6 * np.eye(c_dim))
        except np.linalg.LinAlgError:
            L = np.eye(c_dim)
    else:
        L = np.eye(c_dim)

    # --- Draw spectral realizations ---
    amp = np.sqrt(psd_eff * n_fft_eff)  # (half, C)
    phase = rng.uniform(0.0, 2 * math.pi, size=(n_syn, half, c_dim))
    phase[:, 0, :] = 0.0
    if n_fft_eff % 2 == 0:
        phase[:, -1, :] = 0.0
    coeff = amp[None, :, :] * np.exp(1j * phase)
    sig = np.fft.irfft(coeff, n=n_fft_eff, axis=1)  # (n_syn, n_fft_eff, C)

    # Apply cross-channel mixing in time domain (preserves per-channel PSD
    # approximately only if mixing is small; use small mixing weight)
    # To be safe, apply mixing to the *standardized* signal then rescale.
    sig_std = sig / (np.sqrt(psd_eff.sum(axis=0) * n_fft_eff / 2)[None, None, :] + 1e-9)
    # Mix: sig_mixed = sig_std @ L^T (only off-diagonal contributions)
    mixed = sig_std @ L.T
    # Rescale back per channel
    sig = mixed * (np.sqrt(psd_eff.sum(axis=0) * n_fft_eff / 2)[None, None, :] + 1e-9)

    # Random circular offset per window (shared across channels to preserve
    # cross-channel phase alignment; per-channel small jitter)
    off_base = rng.integers(0, n_fft_eff, size=(n_syn, 1, 1))
    off_jit = rng.integers(-8, 9, size=(n_syn, 1, c_dim))
    off = (off_base + off_jit) % n_fft_eff
    idx = (np.arange(win_len)[None, :, None] + off) % n_fft_eff
    sig = np.take_along_axis(sig, idx, axis=1)  # (n_syn, win_len, C)

    # --- Per-window amplitude modulation & baseline offset ---
    # Baseline: zero-mean, moderate spread (translation equivariance)
    base_off = rng.normal(0.0, 0.4, size=(n_syn, 1, c_dim)) * sd[None, None, :]
    # Amplitude modulation: log-normal, mild
    amp_mod = np.exp(rng.normal(0.0, 0.25, size=(n_syn, 1, c_dim)))

    windows = base_off + sig * amp_mod

    # --- Enforce finite & non-degenerate ---
    windows = np.nan_to_num(windows, nan=0.0, posinf=0.0, neginf=0.0)
    w_std = windows.std(axis=(1, 2), keepdims=True)
    bad = (w_std < 1e-4)
    if np.any(bad):
        windows = windows + rng.normal(0.0, 0.1, size=windows.shape) * bad

    return windows.astype(np.float32)
