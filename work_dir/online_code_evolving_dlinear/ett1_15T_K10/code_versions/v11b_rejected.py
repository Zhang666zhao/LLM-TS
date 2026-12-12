import math
import numpy as np


def _acf_lag(x, lag):
    """Normalized autocorrelation at given lag for zero-mean series (per channel)."""
    m = x.shape[0]
    if m <= lag:
        return np.zeros(x.shape[1])
    a = x[:m - lag]
    b = x[lag:]
    num = np.sum(a * b, axis=0)
    den = np.sqrt(np.sum(a * a, axis=0) * np.sum(b * b, axis=0)) + 1e-12
    return num / den


def _estimate_spectrum(hist, p1, n_freq, c_dim):
    """Estimate a per-channel PSD on n_freq bins (0..0.5 cycles/step) via Welch
    periodogram with log-frequency smoothing. Returns (freqs, psd (n_freq, C))."""
    n = hist.shape[0]
    x = hist - hist.mean(axis=0, keepdims=True)
    # Detrend by removing a slow moving average (25) to avoid leakage
    k = 25
    if n > k + 4:
        pad = np.concatenate([x[:1].repeat(k // 2, 0), x, x[-1:].repeat(k // 2, 0)], 0)
        ker = np.ones(k) / k
        trend = np.apply_along_axis(lambda v: np.convolve(v, ker, mode="valid"), 0, pad)
        x = x - trend[:n]
    # Welch: segments of length ~ min(n, 256), 50% overlap, Hann window
    seg = int(min(n, 256))
    if seg < 32:
        seg = max(32, n // 2)
    step = max(1, seg // 2)
    win = np.hanning(seg)[:, None]
    nf = seg // 2 + 1
    psd_acc = np.zeros((nf, c_dim))
    cnt = 0
    i = 0
    while i + seg <= n:
        seg_x = x[i:i + seg] * win
        F = np.fft.rfft(seg_x, axis=0)
        psd_acc += (np.abs(F) ** 2)
        cnt += 1
        i += step
    if cnt == 0:
        seg_x = x * win[:x.shape[0]]
        F = np.fft.rfft(seg_x, axis=0)
        psd_acc += np.abs(F) ** 2
        cnt = 1
    psd_acc /= cnt
    freqs_seg = np.arange(nf) / seg  # cycles/step in [0, 0.5]
    # Resample onto target frequency grid via log-freq interpolation
    target_freqs = (np.arange(n_freq) / (2.0 * n_freq))  # (0, 0.5)
    # Use log-frequency for low-freq resolution
    eps = 1e-4
    lf_src = np.log(np.maximum(freqs_seg, eps))
    lf_tgt = np.log(np.maximum(target_freqs, eps))
    psd = np.zeros((n_freq, c_dim))
    for c in range(c_dim):
        v = psd_acc[:, c]
        # smooth in log-freq with a small moving average
        s = np.convolve(v, np.ones(3) / 3.0, mode="same")
        psd[:, c] = np.interp(lf_tgt, lf_src, s)
    psd = np.maximum(psd, 1e-8)
    return target_freqs, psd


def _calibrate_psd(freqs, psd, ac1, acp1, slow_ratio, p1, c_dim):
    """Adjust the empirical PSD so that its implied ac1, ac_p1, and slow-MA
    variance ratio match the observed values. Uses a multiplicative tilt in
    frequency: psd *= exp(a * f + b * f^2) plus a two-pole AR(2) boost."""
    n_freq = freqs.shape[0]
    f = freqs  # 0..0.5
    # Implied acf from psd at lag k: acf(k) = sum(psd * cos(2pi f k)) / sum(psd)
    def implied_acf(psd, lag):
        w = psd
        num = np.sum(w * np.cos(2 * math.pi * f[:, None] * lag), axis=0)
        den = np.sum(w, axis=0) + 1e-12
        return num / den

    # Implied slow-MA(25) variance ratio: (1/25) * sum_{k=-(24)}^{24} (1-|k|/25) acf(k)
    def implied_slow(psd):
        s = np.zeros(c_dim)
        for k in range(-24, 25):
            wgt = 1.0 - abs(k) / 25.0
            s += wgt * implied_acf(psd, k)
        return s / 25.0

    # Iteratively tilt the PSD to match targets. Vectorized over channels.
    # Tilt model: psd *= exp(g1 * f + g2 * f^2). Solve g1,g2 by matching ac1 and ac_p1.
    psd_c = psd.copy()
    for _ in range(6):
        cur_ac1 = implied_acf(psd_c, 1)
        cur_acp1 = implied_acf(psd_c, p1)
        cur_slow = implied_slow(psd_c)
        # Gradient-ish update: increase low-freq weight if ac1 too low, etc.
        # Use simple multiplicative tilt in log-freq domain.
        g1 = np.clip((ac1 - cur_ac1) * 3.0, -2.0, 2.0)
        g2 = np.clip((acp1 - cur_acp1) * 1.5, -2.0, 2.0)
        tilt = np.exp(g1[None, :] * f[:, None] + g2[None, :] * (f[:, None] ** 2))
        psd_c = psd_c * tilt
        # Renormalize so total variance preserved (relative to original)
        tot = np.sum(psd_c, axis=0) + 1e-12
        psd_c = psd_c / tot[None, :]
    # Final slow-ratio calibration: blend in a low-freq pole if needed
    cur_slow = implied_slow(psd_c)
    # Add a low-frequency AR(1)-like component to raise slow-ratio
    delta = np.clip(slow_ratio - cur_slow, -0.5, 0.5)
    # low-freq bump: 1/(1 + (f/f0)^2) with f0 small
    f0 = 0.02
    low = 1.0 / (1.0 + (f / f0) ** 2)
    low = low / (np.sum(low) + 1e-12)
    psd_c = psd_c * (1.0 + 2.0 * delta[None, :] * low[:, None])
    psd_c = np.maximum(psd_c, 1e-10)
    return psd_c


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

    # --- Per-channel autocorrelation targets ---
    x = hist - mu[None, :]
    ac1 = np.clip(_acf_lag(x, 1), 0.5, 0.999)
    acp1 = np.clip(_acf_lag(x, max(2, p1)), -0.95, 0.95)

    # --- Slow-MA(25) variance ratio ---
    k = 25
    if n_hist > k + 4:
        pad = np.concatenate([x[:1].repeat(k // 2, 0), x, x[-1:].repeat(k // 2, 0)], 0)
        ker = np.ones(k) / k
        ma = np.apply_along_axis(lambda v: np.convolve(v, ker, mode="valid"), 0, pad)
        ma = ma[:n_hist]
        slow_ratio = np.var(ma, axis=0) / (np.var(x, axis=0) + 1e-9)
    else:
        slow_ratio = np.full(c_dim, 0.13)
    slow_ratio = np.clip(slow_ratio, 0.02, 0.9)

    # --- Estimate empirical PSD and calibrate to ac1/ac_p1/slow ---
    n_freq = 128
    freqs, psd = _estimate_spectrum(hist, p1, n_freq, c_dim)
    psd = _calibrate_psd(freqs, psd, ac1, acp1, slow_ratio, p1, c_dim)

    # --- Cross-channel correlation via residual covariance ---
    # Detrended residual (remove slow MA) for covariance
    if n_hist > k + 4:
        resid = x - ma
    else:
        resid = x
    if n_hist > c_dim + 2:
        cov = np.cov(resid.T) + 1e-6 * np.eye(c_dim)
    else:
        cov = np.diag(sd ** 2) * 0.1 + 1e-6 * np.eye(c_dim)
    try:
        L = np.linalg.cholesky(cov)
    except np.linalg.LinAlgError:
        L = np.diag(np.sqrt(np.maximum(np.diag(cov), 1e-6)))
    resid_std = np.sqrt(np.maximum(np.diag(cov), 1e-6))

    # --- Sample trajectories in frequency domain ---
    # Build complex spectrum with random phases, Hermitian symmetry for real output.
    # Use rfft of length win_len: bins 0..win_len//2.
    nfft = win_len
    nf = nfft // 2 + 1
    f_bins = np.arange(nf) / nfft  # cycles/step
    # Interpolate calibrated PSD onto fft bins (log-freq)
    eps = 1e-4
    lf_src = np.log(np.maximum(freqs, eps))
    lf_tgt = np.log(np.maximum(f_bins, eps))
    psd_bins = np.zeros((nf, c_dim))
    for c in range(c_dim):
        psd_bins[:, c] = np.interp(lf_tgt, lf_src, psd[:, c])
    psd_bins = np.maximum(psd_bins, 1e-10)

    # Random phase per window per channel per bin
    phase = rng.uniform(0.0, 2 * math.pi, size=(n_syn, nf, c_dim))
    # Amplitude: sqrt(psd_bins / 2) for real signal variance; scale by per-channel std
    amp = np.sqrt(psd_bins[None, :, :] * 0.5) * sd[None, None, :]
    # DC bin: set to zero (we'll add baseline separately, translation equivariance)
    amp[:, 0, :] = 0.0
    # Nyquist bin (if even): real
    if nfft % 2 == 0:
        amp[:, -1, :] = 0.0

    # Complex spectrum
    spec = amp * np.exp(1j * phase)
    # Hermitian symmetry: for rfft, bins 1..nf-2 are complex conjugate pairs
    # Build full spectrum of length nfft
    full = np.zeros((n_syn, nfft, c_dim), dtype=np.complex128)
    full[:, :nf, :] = spec
    if nfft % 2 == 0:
        full[:, nf:, :] = np.conj(spec[:, -2:0:-1, :])
    else:
        full[:, nf:, :] = np.conj(spec[:, -1:0:-1, :])

    # Inverse FFT -> real trajectory
    traj = np.fft.ifft(full, axis=1).real  # (n_syn, nfft, C)
    # Normalize so per-channel std matches target sd
    cur_std = traj.std(axis=1, keepdims=True) + 1e-9
    traj = traj * (sd[None, None, :] / cur_std)

    # --- Cross-channel mixing via Cholesky ---
    # traj currently independent across channels; mix to impose covariance
    # Use L (lower Cholesky of residual cov) normalized by resid_std to get correlation
    corr_L = L / np.maximum(resid_std[None, :], 1e-9)
    traj_mixed = traj @ corr_L.T
    # Re-normalize per-channel std after mixing
    cur_std = traj_mixed.std(axis=1, keepdims=True) + 1e-9
    traj_mixed = traj_mixed * (sd[None, None, :] / cur_std)

    # --- Baseline offset (zero-mean, translation equivariance) ---
    # Small spread so shift-equivariance holds; no one-sided bias
    base_off = rng.normal(0.0, 0.3, size=(n_syn, 1, c_dim)) * sd[None, None, :]

    windows = traj_mixed + base_off

    # --- Enforce finite & non-degenerate ---
    windows = np.nan_to_num(windows, nan=0.0, posinf=0.0, neginf=0.0)
    w_std = windows.std(axis=(1, 2), keepdims=True)
    bad = (w_std < 1e-4)
    if np.any(bad):
        windows = windows + rng.normal(0.0, 0.1, size=windows.shape) * bad

    return windows.astype(np.float32)
