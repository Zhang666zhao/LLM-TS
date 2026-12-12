import math
import numpy as np


def _welch_psd(x, nfft, overlap=0.5):
    """Welch-averaged periodogram of a 1-D signal. Returns (freqs, psd)."""
    n = x.shape[0]
    step = max(1, int(nfft * (1.0 - overlap)))
    win = np.hanning(nfft)
    segs = []
    i = 0
    while i + nfft <= n:
        segs.append(x[i:i + nfft] * win)
        i += step
    if not segs:
        segs = [x[:nfft] * win[:min(nfft, n)]]
    segs = np.stack(segs, axis=0)
    spec = np.fft.rfft(segs, axis=1)
    psd = np.mean(np.abs(spec) ** 2, axis=0)
    freqs = np.fft.rfftfreq(nfft, d=1.0)
    return freqs, psd


def _smooth_log_psd(freqs, psd, nfft):
    """Smooth PSD in log-frequency with a small Gaussian kernel."""
    nf = psd.shape[0]
    logf = np.log10(np.maximum(freqs, 1.0 / nfft))
    # target grid: uniform in log-freq
    lo, hi = logf[1] if nf > 1 else -3.0, logf[-1]
    if hi <= lo:
        return psd.copy()
    grid = np.linspace(lo, hi, nf)
    # interpolate log-psd onto grid
    logp = np.log(np.maximum(psd, 1e-12))
    logp_g = np.interp(grid, logf, logp)
    # gaussian smoothing
    k = max(3, nf // 16)
    if k % 2 == 0:
        k += 1
    xs = np.arange(k) - k // 2
    ker = np.exp(-0.5 * (xs / (k / 4.0)) ** 2)
    ker /= ker.sum()
    logp_s = np.convolve(logp_g, ker, mode="same")
    # back to linear on original freqs
    logp_out = np.interp(logf, grid, logp_s)
    return np.exp(logp_out)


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
    x = hist - mu[None, :]

    # --- Lag-1 autocorrelation per channel ---
    ac1 = np.zeros(c_dim)
    for c in range(c_dim):
        xc = x[:, c]
        denom = np.sum(xc * xc) + 1e-9
        ac1[c] = np.clip(np.sum(xc[1:] * xc[:-1]) / denom, 0.3, 0.999)

    # --- slow_ma_var_ratio per channel (variance of 25-step MA / total var) ---
    k_ma = 25
    slow_ratio = np.zeros(c_dim)
    for c in range(c_dim):
        xc = x[:, c]
        if n_hist > k_ma + 2:
            cs = np.concatenate([[0.0], np.cumsum(xc)])
            ma = (cs[k_ma:] - cs[:-k_ma]) / k_ma
            slow_ratio[c] = np.var(ma) / (np.var(xc) + 1e-9)
        else:
            a = ac1[c]
            s = 1.0
            for k in range(1, k_ma):
                s += 2.0 * (1.0 - k / k_ma) * (a ** k)
            slow_ratio[c] = s / k_ma
    slow_ratio = np.clip(slow_ratio, 0.02, 0.95)

    # --- Estimate per-channel PSD via Welch on the causal history ---
    nfft = min(256, max(64, n_hist // 2))
    if nfft % 2:
        nfft += 1
    nf = nfft // 2 + 1
    psd_all = np.zeros((nf, c_dim))
    for c in range(c_dim):
        freqs, psd = _welch_psd(x[:, c], nfft)
        psd_all[:, c] = _smooth_log_psd(freqs, psd, nfft)
    # Normalize each channel's PSD to unit total power (excluding DC)
    psd_all[0, :] = 0.0
    total = psd_all.sum(axis=0) + 1e-12
    psd_all = psd_all / total[None, :]
    # Scale so that stationary variance matches sd^2
    psd_all = psd_all * (sd ** 2)[None, :]

    # --- Cross-channel correlation from detrended residuals ---
    # Use first differences to remove slow trend, then correlation
    dx = np.diff(x, axis=0) if n_hist > 2 else x
    if dx.shape[0] > c_dim + 2:
        cov = np.cov(dx.T) + 1e-6 * np.eye(c_dim)
    else:
        cov = np.diag(np.var(dx, axis=0) + 1e-6)
    # Correlation matrix
    dstd = np.sqrt(np.maximum(np.diag(cov), 1e-9))
    corr = cov / np.outer(dstd, dstd)
    corr = np.clip(corr, -0.99, 0.99)
    np.fill_diagonal(corr, 1.0)
    try:
        L = np.linalg.cholesky(corr + 1e-6 * np.eye(c_dim))
    except np.linalg.LinAlgError:
        L = np.eye(c_dim)

    # --- Per-channel slow-variance calibration ---
    # Split PSD into low-freq (slow) and high-freq (fast) parts.
    # Low-freq cutoff: freq corresponding to period ~ 2*k_ma (i.e. slow band)
    f_cut = 1.0 / max(2 * k_ma, 8)
    freqs_full = np.fft.rfftfreq(nfft, d=1.0)
    low_mask = freqs_full <= f_cut
    # For each channel, rescale low-freq PSD so its integrated power matches
    # slow_ratio * sd^2 (approximately; MA(25) of a slow process ~ its variance)
    for c in range(c_dim):
        low_power = psd_all[low_mask, c].sum()
        target_low = slow_ratio[c] * sd[c] ** 2
        if low_power > 1e-12:
            scale_low = target_low / low_power
            psd_all[low_mask, c] *= scale_low
        # high-freq: remaining power
        high_power = psd_all[~low_mask, c].sum()
        target_high = max(1.0 - slow_ratio[c], 0.02) * sd[c] ** 2
        if high_power > 1e-12:
            psd_all[~low_mask, c] *= target_high / high_power

    # --- Synthesize windows via inverse FFT with random phases ---
    # For each window and channel: draw complex Gaussian coefficients with
    # variance = psd/2 per real/imag, then irfft.
    # We need win_len samples; use nfft >= win_len for zero-padding safety.
    n_fft_syn = 1
    while n_fft_syn < win_len:
        n_fft_syn *= 2
    nf_syn = n_fft_syn // 2 + 1

    # Interpolate PSD onto the synthesis frequency grid
    freqs_syn = np.fft.rfftfreq(n_fft_syn, d=1.0)
    psd_syn = np.zeros((nf_syn, c_dim))
    for c in range(c_dim):
        psd_syn[:, c] = np.interp(freqs_syn, freqs_full, psd_all[:, c])
    psd_syn[0, :] = 0.0  # zero mean

    # Draw frequency-domain innovations: shape (n_syn, nf_syn, c_dim)
    # Real/imag parts each with variance psd/2, then correlate across channels.
    # Use a shared Cholesky on the cross-channel correlation.
    # We generate independent complex Gaussians per channel then mix.
    scale = np.sqrt(psd_syn / 2.0)  # (nf_syn, c_dim)
    # Independent complex Gaussian: real + i*imag, each N(0,1)
    zr = rng.normal(0.0, 1.0, size=(n_syn, nf_syn, c_dim))
    zi = rng.normal(0.0, 1.0, size=(n_syn, nf_syn, c_dim))
    # Mix across channels via L (correlation)
    zr_mix = zr @ L.T
    zi_mix = zi @ L.T
    # Apply per-channel, per-frequency scale
    coeff = (zr_mix + 1j * zi_mix) * scale[None, :, :]

    # Enforce Hermitian symmetry constraints for DC and Nyquist
    coeff[:, 0, :] = 0.0
    coeff[:, -1, :] = coeff[:, -1, :].real + 0j

    # Inverse real FFT along time axis -> (n_syn, n_fft_syn, c_dim)
    traj = np.fft.irfft(coeff, n=n_fft_syn, axis=1)
    # Take first win_len samples (continuous trajectory)
    traj = traj[:, :win_len, :]

    # --- Per-window amplitude modulation (log-normal, mild) ---
    amp_mod = np.exp(rng.normal(0.0, 0.15, size=(n_syn, 1, c_dim)))
    traj = traj * amp_mod

    # --- Per-window baseline offset (zero-mean, translation equivariant) ---
    base_off = rng.normal(0.0, 0.4, size=(n_syn, 1, c_dim)) * sd[None, None, :]
    traj = traj + base_off

    # --- Enforce finite & non-degenerate ---
    traj = np.nan_to_num(traj, nan=0.0, posinf=0.0, neginf=0.0)
    w_std = traj.std(axis=(1, 2), keepdims=True)
    bad = (w_std < 1e-4)
    if np.any(bad):
        traj = traj + rng.normal(0.0, 0.1, size=traj.shape) * bad

    return traj.astype(np.float32)
