import math
import numpy as np


def _welch_psd(x, nperseg):
    """Simple vectorized periodogram-averaged PSD for a 1-D series, length nperseg/2+1."""
    n = x.shape[0]
    nperseg = int(min(nperseg, n))
    if nperseg < 8:
        nperseg = 8
    step = max(1, nperseg // 2)
    nseg = 1 + (n - nperseg) // step
    if nseg < 1:
        nseg = 1
    win = np.hanning(nperseg)
    win_norm = np.sum(win ** 2) + 1e-12
    psd = np.zeros(nperseg // 2 + 1)
    for s in range(nseg):
        seg = x[s * step: s * step + nperseg]
        seg = (seg - seg.mean()) * win
        f = np.fft.rfft(seg)
        psd += (f.real ** 2 + f.imag ** 2)
    psd /= (nseg * win_norm)
    return psd


def _estimate_acf_multi(x, max_lag):
    """Vectorized autocorrelation up to max_lag for a 1-D series."""
    n = x.shape[0]
    xc = x - x.mean()
    denom = np.sum(xc * xc) + 1e-12
    lags = np.arange(max_lag + 1)
    acf = np.zeros(max_lag + 1)
    for k in lags:
        if k >= n:
            break
        acf[k] = np.sum(xc[: n - k] * xc[k:]) / denom
    return acf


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

    # --- Estimate per-channel PSD from causal history ---
    # Use a segment length that captures at least ~2 primary periods.
    nperseg = int(min(n_hist, max(64, 4 * p1)))
    nfreq = nperseg // 2 + 1
    psd_all = np.zeros((nfreq, c_dim))
    for c in range(c_dim):
        psd_all[:, c] = _welch_psd(hist[:, c], nperseg)
    # Floor PSD to avoid degenerate spectra
    psd_all = psd_all + 1e-6 * np.mean(psd_all, axis=0, keepdims=True) + 1e-9

    # --- Cross-channel correlation of detrended residuals ---
    # Detrend with a slow causal moving average to isolate co-movement
    k_ma = max(3, p1 // 4)
    if n_hist > k_ma:
        csum = np.cumsum(hist, axis=0)
        csum = np.concatenate([np.zeros((1, c_dim)), csum], axis=0)
        ma = (csum[k_ma:] - csum[:-k_ma]) / k_ma
        resid = hist[k_ma - 1:] - ma
    else:
        resid = hist - mu[None, :]
    if resid.shape[0] > c_dim + 2:
        cov = np.cov(resid.T) + 1e-6 * np.eye(c_dim)
    else:
        cov = np.diag(sd ** 2) * 0.1 + 1e-6 * np.eye(c_dim)
    try:
        L = np.linalg.cholesky(cov)
    except np.linalg.LinAlgError:
        L = np.diag(np.sqrt(np.maximum(np.diag(cov), 1e-6)))

    # --- Build per-channel synthesis spectrum on win_len grid ---
    # Interpolate the estimated PSD onto the win_len frequency grid.
    nfft = win_len
    freqs_est = np.arange(nfreq) / nperseg  # cycles per step
    freqs_syn = np.arange(nfft // 2 + 1) / nfft
    amp_spec = np.zeros((nfft // 2 + 1, c_dim))
    for c in range(c_dim):
        amp_spec[:, c] = np.interp(freqs_syn, freqs_est, psd_all[:, c],
                                   left=psd_all[0, c], right=psd_all[-1, c])
    amp_spec = np.sqrt(np.maximum(amp_spec, 1e-9))

    # --- Per-window random phase (i.i.d. across windows) ---
    # Random phase per frequency and channel, with a shared low-frequency
    # phase jitter across channels to preserve co-movement.
    n_freq = nfft // 2 + 1
    phase = rng.uniform(0.0, 2 * math.pi, size=(n_syn, n_freq, 1))
    phase_ch = rng.uniform(0.0, 2 * math.pi, size=(n_syn, n_freq, c_dim))
    # Mix: mostly shared phase for low freqs, per-channel for high freqs.
    freq_idx = np.arange(n_freq)[None, :, None]
    low_w = np.exp(-freq_idx / max(1.0, 0.05 * n_freq))  # strong at low freq
    phase_eff = low_w * phase + (1.0 - low_w) * phase_ch

    # --- Cross-channel mixing of amplitude (apply L to spectral amplitude) ---
    # Build complex spectrum: amplitude modulated by correlated gains.
    # Correlated gain per window per frequency: g = L @ z
    z = rng.normal(0.0, 1.0, size=(n_syn, n_freq, c_dim))
    g = z @ L.T  # (n_syn, n_freq, c_dim)
    # Normalize gain magnitude to unit scale per channel
    gain_mag = np.sqrt(np.mean(g ** 2, axis=1, keepdims=True)) + 1e-9
    g = g / gain_mag * np.sqrt(np.mean(sd ** 2)) * 0.9

    # Per-window amplitude modulation (log-normal, mild)
    amp_mod = np.exp(rng.normal(0.0, 0.25, size=(n_syn, 1, c_dim)))

    # Compose complex spectrum
    mag = amp_spec[None, :, :] * np.abs(g) * amp_mod
    # Use phase from phase_eff (shared low-freq + per-channel high-freq)
    spec = mag * np.exp(1j * phase_eff)

    # Ensure DC (index 0) is zero-mean per channel (translation equivariance)
    spec[:, 0, :] = 0.0
    # Nyquist must be real for real-valued signal
    if nfft % 2 == 0:
        spec[:, -1, :] = spec[:, -1, :].real + 0j

    # --- Inverse FFT to get trajectories (vectorized across n_syn) ---
    traj = np.fft.irfft(spec, n=nfft, axis=1)  # (n_syn, win_len, c_dim)

    # --- Per-window baseline offset (zero-mean, translation equivariance) ---
    base_off = rng.normal(0.0, 0.35, size=(n_syn, 1, c_dim)) * sd[None, None, :]

    # --- Recent-level alignment: anchor the window start near the last
    # observed normalized level with mild jitter (keeps continuity realistic) ---
    last_level = hist[-1] - mu
    anchor = rng.normal(0.0, 0.15, size=(n_syn, 1, c_dim)) * sd[None, None, :]
    # Blend anchor into first few steps via a decaying ramp
    ramp = np.exp(-np.arange(win_len)[None, :, None] / max(1.0, 0.08 * win_len))
    anchor_full = (last_level[None, None, :] + anchor) * ramp

    windows = traj + base_off + anchor_full

    # --- Enforce finite & non-degenerate ---
    windows = np.nan_to_num(windows, nan=0.0, posinf=0.0, neginf=0.0)
    w_std = windows.std(axis=(1, 2), keepdims=True)
    bad = (w_std < 1e-4)
    if np.any(bad):
        windows = windows + rng.normal(0.0, 0.1, size=windows.shape) * bad

    return windows.astype(np.float32)
