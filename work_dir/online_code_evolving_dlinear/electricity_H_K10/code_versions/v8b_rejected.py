import math
import numpy as np


def _estimate_spectrum(h, p1, p2):
    """Causally estimate a smoothed log-power spectrum from detrended history."""
    n = h.shape[0]
    idx = np.arange(n, dtype=np.float64)
    if n >= 3:
        lin = np.polyfit(idx, h, 1)
        resid = h - np.polyval(lin, idx)
    else:
        resid = h - h.mean()
    resid = resid - resid.mean()
    # windowed periodogram
    if n >= 8:
        w = np.hanning(n)
        spec = np.abs(np.fft.rfft(resid * w)) ** 2
    else:
        spec = np.abs(np.fft.rfft(resid)) ** 2
    spec = spec + 1e-8
    # smooth in log domain with a short moving average to stabilize
    log_spec = np.log(spec)
    k = 5
    if log_spec.shape[0] > k:
        pad = k // 2
        padded = np.concatenate([log_spec[pad:0:-1], log_spec, log_spec[-2:-pad - 2:-1]])
        kernel = np.ones(k) / k
        smooth = np.convolve(padded, kernel, mode="valid")
        log_spec = smooth[:log_spec.shape[0]]
    return log_spec


def _spectral_trajectory(rng, n_syn, win_len, c_dim, log_spec, sigma):
    """Phase-randomized spectral synthesis matching the causal PSD shape."""
    nfreq = log_spec.shape[0]
    # frequencies of rfft for length nfreq*2-1 approx; we synthesize over win_len directly
    # Build per-window amplitude spectrum by resampling causal log-spec onto rfft bins.
    n_bins = win_len // 2 + 1
    # map causal bins (0..nfreq-1) onto 0..n_bins-1 via linear interp
    src = np.linspace(0.0, 1.0, nfreq)
    dst = np.linspace(0.0, 1.0, n_bins)
    # resample log-spec per channel (c_dim small)
    amp = np.empty((n_syn, n_bins, c_dim), dtype=np.float64)
    for ch in range(c_dim):
        ls = np.interp(dst, src, log_spec[:, ch] if log_spec.ndim > 1 else log_spec)
        # amplitude ~ sqrt(power); add per-window lognormal jitter for diversity
        jitter = rng.normal(0.0, 0.35, size=(n_syn, n_bins))
        a = np.exp(0.5 * (ls[None, :] + jitter))
        amp[:, :, ch] = a
    # random phases (symmetric for real signal)
    ph = rng.uniform(0.0, 2.0 * math.pi, size=(n_syn, n_bins, c_dim))
    # DC and Nyquist must be real
    ph[:, 0, :] = 0.0
    if win_len % 2 == 0:
        ph[:, -1, :] = 0.0
    # build complex spectrum and irfft
    comp = amp * np.exp(1j * ph)
    traj = np.fft.irfft(comp, n=win_len, axis=1)  # (n_syn, win_len, c_dim)
    # normalize per window/channel to unit variance
    sd = traj.std(axis=1, keepdims=True) + 1e-8
    traj = traj / sd
    return traj * sigma


def _ar1(rng, n_syn, n, c_dim, phi):
    eps = rng.normal(0.0, 1.0, size=(n_syn, n, c_dim))
    out = np.empty_like(eps)
    prev = rng.normal(0.0, 1.0, size=(n_syn, 1, c_dim))
    s = math.sqrt(max(1e-6, 1.0 - phi * phi))
    for i in range(n):
        prev = phi * prev + s * eps[:, i:i + 1, :]
        out[:, i:i + 1, :] = prev
    sd = out.std(axis=1, keepdims=True) + 1e-8
    return out / sd


def _integrated_ar1(rng, n_syn, n, c_dim, phi):
    """Slow stochastic level: cumulative sum of AR(1) increments, mean-reverted."""
    inc = _ar1(rng, n_syn, n, c_dim, phi)
    lvl = np.cumsum(inc, axis=1)
    lvl = lvl - lvl.mean(axis=1, keepdims=True)
    sd = lvl.std(axis=1, keepdims=True) + 1e-8
    return lvl / sd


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
    h = history_norm.astype(np.float64)

    # ---- causal scale & level ----
    if n_hist >= 3:
        idx = np.arange(n_hist, dtype=np.float64)
        lin = np.polyfit(idx, h[:, 0], 1)
        resid_h = h[:, 0] - np.polyval(lin, idx)
    else:
        resid_h = h[:, 0] - h[:, 0].mean()
    sigma = float(np.std(resid_h)) + 1e-6
    level0 = float(np.mean(h[:, 0]))

    # ---- causal spectral shape ----
    log_spec = _estimate_spectrum(h[:, 0], p1, p2)  # (nfreq,)

    # ---- main spectral-shape trajectory ----
    traj = _spectral_trajectory(rng, n_syn, win_len, c_dim, log_spec, sigma)

    # ---- slow stochastic level (integrated AR(1)) ----
    slow = _integrated_ar1(rng, n_syn, win_len, c_dim, phi=0.95)
    slow_amp = rng.uniform(0.10, 0.30, size=(n_syn, 1, c_dim)) * sigma
    slow = slow * slow_amp

    # ---- short-memory residual ----
    fast = _ar1(rng, n_syn, win_len, c_dim, phi=0.55)
    fast_amp = rng.uniform(0.05, 0.15, size=(n_syn, 1, c_dim)) * sigma
    fast = fast * fast_amp

    # ---- per-window level offset (NOT batch-centered: preserves equivariance) ----
    lvl = rng.normal(0.0, 0.30 * sigma, size=(n_syn, 1, c_dim))

    # ---- per-window global scale jitter ----
    scale_j = rng.uniform(0.85, 1.15, size=(n_syn, 1, c_dim))

    base = level0 + lvl + scale_j * (traj + slow + fast)

    out = base.astype(np.float32)
    out = np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
    if not np.all(np.isfinite(out)) or float(out.std()) <= 1e-4:
        out = (out + rng.normal(0.0, 0.1, size=out.shape)).astype(np.float32)
    return out
