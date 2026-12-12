import math
import numpy as np


def _safe_acf(x, max_lag):
    x = x - x.mean()
    n = x.shape[0]
    denom = float(np.sum(x * x)) + 1e-12
    out = np.zeros(max_lag + 1)
    m = min(max_lag, n - 1)
    for k in range(m + 1):
        out[k] = float(np.sum(x[: n - k] * x[k:])) / denom
    return out


def _estimate_dynamics(history_norm, p1, p2):
    """Return per-channel level, trend_std, seasonal_std, ac1, ac_p1, cross-corr."""
    n_hist, c_dim = history_norm.shape
    # Trend via long moving average (odd kernel).
    k = max(3, min(n_hist // 3, 2 * p1 + 1))
    if k % 2 == 0:
        k += 1
    pad = k // 2
    padded = np.pad(history_norm, ((pad, pad), (0, 0)), mode="edge")
    kern = np.ones(k) / k
    trend = np.empty_like(history_norm)
    for c in range(c_dim):
        trend[:, c] = np.convolve(padded[:, c], kern, mode="valid")
    seasonal = history_norm - trend

    level = np.mean(history_norm, axis=0)
    trend_std = np.std(trend, axis=0) + 1e-6
    seas_std = np.std(seasonal, axis=0) + 1e-6

    max_lag = max(2, min(p1, n_hist // 3))
    ac1 = np.zeros(c_dim)
    ac_p1 = np.zeros(c_dim)
    for c in range(c_dim):
        acf = _safe_acf(seasonal[:, c], max_lag)
        ac1[c] = float(np.clip(acf[1], -0.98, 0.98))
        lag_p1 = min(p1, max_lag)
        ac_p1[c] = float(np.clip(acf[lag_p1], -0.98, 0.98))

    if c_dim > 1 and n_hist > 4:
        corr = np.corrcoef(seasonal.T)
        corr = np.nan_to_num(corr, nan=0.0)
        np.fill_diagonal(corr, 1.0)
    else:
        corr = np.eye(c_dim)

    return level, trend_std, seas_std, ac1, ac_p1, corr, seasonal, trend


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

    (level, trend_std, seas_std, ac1, ac_p1, corr,
     seasonal, trend) = _estimate_dynamics(history_norm, p1, p2)

    # --- Cholesky of cross-channel correlation for shared latent ---
    corr_reg = corr + 1e-2 * np.eye(c_dim)
    try:
        L = np.linalg.cholesky(corr_reg)
    except np.linalg.LinAlgError:
        L = np.eye(c_dim)

    # --- Per-window random spectral warp: generate colored noise via FFT ---
    # Build a per-channel magnitude spectrum from the real seasonal residual,
    # then apply random phase per window. This preserves PSD/ACF structure
    # (including p1 sign) while randomizing phase -> translation equivariance.
    nfft = 1
    while nfft < win_len + 4:
        nfft *= 2
    freqs = np.fft.rfftfreq(nfft)  # cycles per step

    # Estimate per-channel PSD from real seasonal residual.
    psd = np.zeros((c_dim, freqs.shape[0]))
    for c in range(c_dim):
        s = seasonal[:, c]
        s = s - s.mean()
        spec = np.abs(np.fft.rfft(s, n=nfft)) ** 2
        # Smooth PSD lightly to avoid over-fitting single frequencies.
        sm = max(3, nfft // 256)
        if sm % 2 == 0:
            sm += 1
        pad_s = sm // 2
        sp = np.pad(spec, (pad_s, pad_s), mode="edge")
        kern_s = np.ones(sm) / sm
        psd[c] = np.convolve(sp, kern_s, mode="valid")
    psd = psd / (psd.sum(axis=1, keepdims=True) + 1e-12)

    # --- Shared low-rank latent spectrum (cross-channel correlated) ---
    # Generate per-window complex Gaussian noise, correlate across channels,
    # then shape by sqrt(psd).
    # z: (n_syn, nfft//2+1, c_dim) complex
    n_freq = freqs.shape[0]
    zr = rng.normal(0.0, 1.0, size=(n_syn, n_freq, c_dim))
    zi = rng.normal(0.0, 1.0, size=(n_syn, n_freq, c_dim))
    zc = zr + 1j * zi
    # Cross-channel correlation via L (applied on channel axis).
    zc = zc @ L.T  # (n_syn, n_freq, c_dim)
    # Shape by sqrt(psd) per channel.
    amp = np.sqrt(psd).T[None, :, :]  # (1, n_freq, c_dim)
    zc = zc * amp

    # --- Random phase warp: multiply each window's spectrum by exp(i*phi(f)) ---
    # phi(f) = a * f + b (linear phase shift = time shift) + small random jitter.
    # This keeps PSD identical but randomizes phase -> translation equivariance.
    # Random time shift per window/channel (integer + fractional via linear phase).
    shift = rng.uniform(-win_len, win_len, size=(n_syn, 1, c_dim))
    # Linear phase: exp(-2*pi*i*f*shift)
    lin_phase = np.exp(-2j * math.pi * freqs[None, :, None] * shift)
    zc = zc * lin_phase
    # Add small random phase jitter per frequency (keeps PSD approx).
    jitter = rng.normal(0.0, 0.15, size=(n_syn, n_freq, c_dim))
    zc = zc * np.exp(1j * jitter)

    # --- Inverse FFT to time domain ---
    # Build full complex spectrum with Hermitian symmetry.
    full = np.zeros((n_syn, nfft, c_dim), dtype=np.complex128)
    full[:, :n_freq, :] = zc
    if nfft % 2 == 0:
        full[:, n_freq:, :] = np.conj(zc[:, -2:0:-1, :])
    else:
        full[:, n_freq:, :] = np.conj(zc[:, -1:0:-1, :])
    ts = np.fft.ifft(full, axis=1).real  # (n_syn, nfft, c_dim)

    # Normalize per-window per-channel to unit std.
    ts_std = ts.std(axis=1, keepdims=True) + 1e-6
    ts = ts / ts_std
    # Take a random contiguous slice of length win_len.
    max_start = nfft - win_len
    starts = rng.integers(0, max(1, max_start + 1), size=n_syn)
    idx = starts[:, None] + np.arange(win_len)[None, :]  # (n_syn, win_len)
    ts_slice = np.take_along_axis(ts, idx[:, :, None], axis=1)  # (n_syn, win_len, c_dim)

    # --- Amplitude jitter and per-channel scaling to real seasonal std ---
    amp_scale = seas_std[None, None, :] * np.exp(rng.normal(0.0, 0.25, size=(n_syn, 1, c_dim)))
    seasonal_syn = ts_slice * amp_scale

    # --- Baseline: random level near observed mean + slow trend component ---
    # Slow trend: low-frequency colored noise (from low-pass of shared latent).
    # Use the low-frequency part of the same spectral synthesis.
    low_freq_mask = (freqs < 0.5 / max(p2, 1))[None, :, None]
    low_full = np.zeros((n_syn, nfft, c_dim), dtype=np.complex128)
    low_zc = zc * low_freq_mask
    low_full[:, :n_freq, :] = low_zc
    if nfft % 2 == 0:
        low_full[:, n_freq:, :] = np.conj(low_zc[:, -2:0:-1, :])
    else:
        low_full[:, n_freq:, :] = np.conj(low_zc[:, -1:0:-1, :])
    low_ts = np.fft.ifft(low_full, axis=1).real
    low_ts_std = low_ts.std(axis=1, keepdims=True) + 1e-6
    low_ts = low_ts / low_ts_std
    low_slice = np.take_along_axis(low_ts, idx[:, :, None], axis=1)
    trend_scale = trend_std[None, None, :] * np.exp(rng.normal(0.0, 0.3, size=(n_syn, 1, c_dim)))
    trend_syn = low_slice * trend_scale

    # Baseline offset: random per-window level around observed mean.
    base = level[None, :] + rng.normal(0.0, 1.0, size=(n_syn, c_dim)) * trend_std[None, :] * 0.5

    # --- Compose ---
    windows = base[:, None, :] + trend_syn + seasonal_syn

    # --- Ensure finite and non-degenerate ---
    windows = np.nan_to_num(windows, nan=0.0, posinf=0.0, neginf=0.0)
    w_std = windows.std(axis=(1, 2), keepdims=True)
    if np.any(w_std < 1e-4):
        windows = windows + rng.normal(0.0, 1e-3, size=windows.shape)

    return windows.astype(np.float32)
