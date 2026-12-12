import math
import numpy as np


def _detrend(x, k):
    """Remove a long moving-average trend from a 2D (n, C) array."""
    n, c = x.shape
    if k % 2 == 0:
        k += 1
    pad = k // 2
    padded = np.pad(x, ((pad, pad), (0, 0)), mode="edge")
    kernel = np.ones(k) / k
    trend = np.apply_along_axis(lambda v: np.convolve(v, kernel, mode="valid"), 0, padded)
    return trend, x - trend


def _estimate_spectral(history_norm, p1, p2, win_len):
    """Estimate per-channel PSD shape and cross-channel coherence."""
    n_hist, c_dim = history_norm.shape
    # Detrend with a long MA to isolate the stationary seasonal+noise part.
    k = max(3, min(n_hist // 3, 3 * p1 + 1))
    trend, resid = _detrend(history_norm, k)

    trend_std = np.std(trend, axis=0) + 1e-6
    level = np.mean(history_norm, axis=0)

    # Compute per-channel PSD of the residual via Welch-style averaging.
    nfft = max(win_len, 64)
    # Use segments of length nfft if possible, else pad.
    seg_len = min(n_hist, nfft)
    # Number of overlapping segments (Hann windowed).
    hop = max(1, seg_len // 2)
    n_seg = max(1, (n_hist - seg_len) // hop + 1) if n_hist >= seg_len else 1
    win = np.hanning(seg_len)
    win_pow = np.sum(win ** 2) + 1e-12
    psd = np.zeros((c_dim, nfft))
    coh_num = np.zeros((c_dim, c_dim, nfft))
    for s in range(n_seg):
        start = s * hop
        seg = resid[start:start + seg_len]
        if seg.shape[0] < seg_len:
            seg = np.pad(seg, ((0, seg_len - seg.shape[0]), (0, 0)), mode="edge")
        seg = (seg - seg.mean(axis=0)) * win[:, None]
        F = np.fft.rfft(seg, n=nfft, axis=0)  # (nfft//2+1, C)
        P = np.abs(F) ** 2  # (nf, C)
        psd[:, :nfft // 2 + 1] += P.T
        # Cross-spectra for coherence.
        for a in range(c_dim):
            Fa = F[:, a]
            coh_num[a, :, :nfft // 2 + 1] += np.real(Fa[None, :] * np.conj(F.T))
    psd /= (n_seg * win_pow)
    coh_num /= (n_seg * win_pow)
    # Symmetrize the PSD across the full length (mirror to negative freqs).
    nf = nfft // 2 + 1
    full_psd = np.zeros((c_dim, nfft))
    full_psd[:, :nf] = psd[:, :nf]
    full_psd[:, nf:] = psd[:, 1:nfft - nf + 1][:, ::-1]
    full_psd = np.maximum(full_psd, 1e-8)

    # Cross-channel coherence magnitude matrix (average over freq).
    coh_full = np.zeros((c_dim, c_dim))
    for a in range(c_dim):
        for b in range(c_dim):
            num = coh_num[a, b, :nf]
            den = np.sqrt(psd[a, :nf] * psd[b, :nf]) * win_pow + 1e-12
            coh_full[a, b] = np.mean(np.abs(num) / den)
    np.fill_diagonal(coh_full, 1.0)
    coh_full = np.clip(coh_full, 0.0, 1.0)

    # Normalize PSD to unit variance (so we can scale by target std later).
    total_var = np.sum(full_psd, axis=1) / nfft + 1e-12
    full_psd = full_psd / total_var[:, None]

    resid_std = np.std(resid, axis=0) + 1e-6
    return level, trend_std, resid_std, full_psd, coh_full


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

    level, trend_std, resid_std, full_psd, coh = _estimate_spectral(
        history_norm, p1, p2, win_len
    )

    # --- Cross-channel latent via Cholesky of coherence matrix ---
    coh_reg = coh + 0.05 * np.eye(c_dim)
    try:
        L = np.linalg.cholesky(coh_reg)
    except np.linalg.LinAlgError:
        L = np.eye(c_dim)

    # --- Random-phase spectral synthesis (shared latent + per-channel filter) ---
    # Generate a shared low-rank latent in the frequency domain with random phase,
    # then per-channel filter it by sqrt(psd) and mix with an independent component
    # whose weight is set by (1 - coherence) to control cross-channel correlation.
    nf = win_len // 2 + 1
    freqs = np.arange(nf) / win_len  # normalized frequency [0, 0.5]

    # Latent: complex Gaussian with random phase, unit magnitude per freq.
    phase = rng.uniform(0, 2 * math.pi, size=(n_syn, nf, c_dim))
    mag = np.sqrt(rng.exponential(1.0, size=(n_syn, nf, c_dim)))
    latent = mag * np.exp(1j * phase)  # (n_syn, nf, C)

    # Mix latent across channels with L (so channels share a common driver).
    latent_mixed = latent @ L.T  # (n_syn, nf, C)

    # Per-channel spectral shaping: multiply by sqrt(psd) at each freq.
    # full_psd is (C, win_len); take the positive half.
    psd_half = full_psd[:, :nf]  # (C, nf)
    shaped = latent_mixed * np.sqrt(psd_half).T[None, :, :]  # (n_syn, nf, C)

    # Add an independent (incoherent) component to break over-correlation.
    indep = (rng.normal(0, 1, size=(n_syn, nf, c_dim))
             + 1j * rng.normal(0, 1, size=(n_syn, nf, c_dim)))
    indep = indep * np.sqrt(psd_half).T[None, :, :] * 0.5

    spec = shaped + indep  # (n_syn, nf, C)

    # Enforce Hermitian symmetry: DC and Nyquist must be real.
    spec[:, 0, :] = np.real(spec[:, 0, :])
    if win_len % 2 == 0:
        spec[:, -1, :] = np.real(spec[:, -1, :])

    # Inverse FFT to time domain (per channel).
    # np.fft.irfft expects (..., nf, C) -> (..., win_len, C).
    resid = np.fft.irfft(spec, n=win_len, axis=1)  # (n_syn, win_len, C)

    # Normalize per-window per-channel to target residual std.
    r_std = resid.std(axis=1, keepdims=True) + 1e-6
    resid = resid / r_std * resid_std[None, None, :]

    # --- Slow trend: low-frequency spectral component with random phase ---
    # Build a smooth trend by low-pass filtering a random walk-like process.
    # Use a few low-frequency sinusoids with random phase (periods >> win_len).
    t = np.arange(win_len)[None, :, None]
    n_low = 3
    trend = np.zeros((n_syn, win_len, c_dim))
    for k in range(n_low):
        period = win_len * (1.5 + 2.0 * k)  # periods longer than window
        phase_t = rng.uniform(0, 2 * math.pi, size=(n_syn, 1, c_dim))
        amp_t = rng.normal(0, 1, size=(n_syn, 1, c_dim)) * trend_std[None, None, :] / math.sqrt(n_low)
        trend += amp_t * np.cos(2 * math.pi * t / period + phase_t)
    # Light smoothing to keep it very low-frequency.
    sm = max(3, min(win_len // 8, 2 * p1 + 1))
    if sm % 2 == 0:
        sm += 1
    pad = sm // 2
    trend_pad = np.pad(trend, ((0, 0), (pad, pad), (0, 0)), mode="edge")
    kern = np.ones(sm) / sm
    trend = np.apply_along_axis(lambda v: np.convolve(v, kern, mode="valid"), 1, trend_pad)

    # --- Baseline offset: random level around observed mean ---
    base = level[None, :] + rng.normal(0.0, 1.0, size=(n_syn, c_dim)) * trend_std[None, :] * 0.5

    # --- Compose and finalize ---
    windows = base[:, None, :] + trend + resid

    windows = np.nan_to_num(windows, nan=0.0, posinf=0.0, neginf=0.0)
    w_std = windows.std(axis=(1, 2), keepdims=True)
    if np.any(w_std < 1e-4):
        windows = windows + rng.normal(0.0, 1e-3, size=windows.shape)

    return windows.astype(np.float32)
