import math
import numpy as np


def _spectral_params(hist, p1, p2):
    """Estimate per-channel power spectral density on a fixed frequency grid
    from the causal history, returning (freqs, psd (F, C), mean, sd)."""
    n, c_dim = hist.shape
    mu = np.nanmean(hist, axis=0)
    sd = np.nanstd(hist, axis=0)
    sd = np.where(sd < 1e-3, 1.0, sd)
    x = hist - mu[None, :]
    # Detrend with a linear fit to avoid DC leakage
    tt = np.arange(n, dtype=np.float64)
    tt = tt - tt.mean()
    denom = np.sum(tt * tt) + 1e-9
    slope = (tt[:, None] * x).sum(axis=0) / denom
    x = x - tt[:, None] * slope[None, :]
    # Window (Hann) then FFT
    win = np.hanning(n)[:, None]
    X = np.fft.rfft(x * win, axis=0)
    F = X.shape[0]
    psd = (np.abs(X) ** 2) / (n * np.sum(win[:, 0] ** 2) + 1e-9)
    # Smooth PSD across frequency (log-domain boxcar) to stabilize
    k = max(3, F // 64)
    if k % 2 == 0:
        k += 1
    pad = k // 2
    logp = np.log(psd + 1e-12)
    logp_pad = np.concatenate([logp[:pad][::-1], logp, logp[-pad:][::-1]], axis=0)
    kern = np.ones(k) / k
    sm = np.apply_along_axis(lambda v: np.convolve(v, kern, mode="valid"), 0, logp_pad)
    psd_s = np.exp(sm[:F])
    freqs = np.fft.rfftfreq(n, d=1.0)
    return freqs, psd_s, mu, sd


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

    # --- Spectral characterization of the causal history ---
    freqs, psd, mu, sd = _spectral_params(hist, p1, p2)
    F = freqs.shape[0]

    # --- Cross-channel correlation from detrended residuals ---
    # Remove slow trend (moving average) to get residual covariance
    k_ma = max(3, p1 // 4)
    if k_ma % 2 == 0:
        k_ma += 1
    kern = np.ones(k_ma) / k_ma
    pad = k_ma // 2
    h_pad = np.concatenate([hist[:pad][::-1], hist, hist[-pad:][::-1]], axis=0)
    trend = np.apply_along_axis(lambda v: np.convolve(v, kern, mode="valid"),
                                0, h_pad)[:n_hist]
    resid = hist - trend
    if n_hist > c_dim + 2:
        cov = np.cov(resid.T)
        cov = cov + 1e-6 * np.eye(c_dim) * np.trace(cov) / c_dim
    else:
        cov = np.diag(sd ** 2) * 0.1 + 1e-6 * np.eye(c_dim)
    # Normalize to correlation, take Cholesky of correlation
    d = np.sqrt(np.maximum(np.diag(cov), 1e-9))
    corr = cov / (d[:, None] * d[None, :])
    corr = 0.5 * (corr + corr.T)
    # Shrink toward identity for stability
    corr = 0.7 * corr + 0.3 * np.eye(c_dim)
    try:
        Lcorr = np.linalg.cholesky(corr + 1e-6 * np.eye(c_dim))
    except np.linalg.LinAlgError:
        Lcorr = np.eye(c_dim)

    # --- Build per-window continuous trajectories via spectral synthesis ---
    # For each window: draw random complex coefficients with magnitude sqrt(psd),
    # random phase, then inverse FFT to get a length-win_len continuous segment.
    # We use a *shared* frequency grid (win_len) and resample the history PSD
    # onto it via interpolation in log-frequency.
    n_fft = win_len
    freqs_w = np.fft.rfftfreq(n_fft, d=1.0)  # (Fw,)
    Fw = freqs_w.shape[0]
    # Interpolate log10 PSD from history grid onto window grid
    log_f_hist = np.log10(np.maximum(freqs[1:], 1e-9))
    log_p_hist = np.log10(np.maximum(psd[1:], 1e-12))  # skip DC
    log_f_w = np.log10(np.maximum(freqs_w[1:], 1e-9))
    # Per-channel interpolation
    log_p_w = np.empty((Fw, c_dim))
    log_p_w[0, :] = log_p_hist[0, :]  # DC from lowest bin
    for c in range(c_dim):
        log_p_w[1:, c] = np.interp(log_f_w, log_f_hist, log_p_hist[:, c])
    # Amplitude spectrum per channel (per window will get random phase)
    amp_w = np.sqrt(10.0 ** log_p_w)  # (Fw, C)

    # Per-window random phases (i.i.d. across n_syn)
    # DC gets a small random baseline offset; Nyquist gets real sign
    phase = rng.uniform(0.0, 2 * math.pi, size=(n_syn, Fw, c_dim))
    # Build complex spectrum: positive freqs
    spec = amp_w[None, :, :] * np.exp(1j * phase)
    # DC (index 0): real only, small random offset
    dc = rng.normal(0.0, 0.5, size=(n_syn, c_dim)) * sd[None, :]
    spec[:, 0, :] = dc + 0j
    # Nyquist bin if win_len even: real
    if win_len % 2 == 0:
        nyq = rng.normal(0.0, amp_w[-1, :][None, :], size=(n_syn, c_dim))
        spec[:, -1, :] = nyq + 0j
    # Inverse real FFT -> (n_syn, win_len, C)
    traj = np.fft.irfft(spec, n=n_fft, axis=1)  # (n_syn, win_len, C)
    # Scale to match target variance per channel (spectral synthesis preserves
    # total variance if amp matches, but windowing/truncation may drift)
    cur_std = traj.std(axis=1, keepdims=True) + 1e-9
    traj = traj * (sd[None, None, :] / cur_std)

    # --- Cross-channel shared latent component (low-rank) ---
    # Draw a shared latent trajectory (length win_len) and project through Lcorr
    # to inject realistic cross-channel correlation.
    shared = rng.normal(0.0, 1.0, size=(n_syn, win_len, c_dim))
    # Smooth shared latent with a small moving average to make it low-frequency
    k_s = max(3, p1 // 8)
    if k_s % 2 == 0:
        k_s += 1
    kern_s = np.ones(k_s) / k_s
    sp = k_s // 2
    shared_pad = np.concatenate(
        [shared[:, :sp, :][:, ::-1, :], shared, shared[:, -sp:, :][:, ::-1, :]],
        axis=1,
    )
    shared_sm = np.apply_along_axis(
        lambda v: np.convolve(v, kern_s, mode="valid"), 1, shared_pad
    )[:, :win_len, :]
    # Project through correlation Cholesky and scale to ~30% of channel std
    shared_proj = shared_sm @ Lcorr.T
    cur_std_s = shared_proj.std(axis=1, keepdims=True) + 1e-9
    shared_proj = shared_proj * (0.3 * sd[None, None, :] / cur_std_s)

    # --- Compose: spectral trajectory + shared latent + tiny per-window offset ---
    # The spectral trajectory already carries per-channel ac1/ac_p1 structure.
    # The shared latent adds cross-channel correlation without breaking per-channel
    # spectral shape (it's low-frequency and small).
    base_off = rng.normal(0.0, 0.4, size=(n_syn, 1, c_dim)) * sd[None, None, :]
    windows = traj + shared_proj + base_off

    # --- Enforce finite & non-degenerate ---
    windows = np.nan_to_num(windows, nan=0.0, posinf=0.0, neginf=0.0)
    w_std = windows.std(axis=(1, 2), keepdims=True)
    bad = (w_std < 1e-4)
    if np.any(bad):
        windows = windows + rng.normal(0.0, 0.1, size=windows.shape) * bad

    return windows.astype(np.float32)
