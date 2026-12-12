import math
import numpy as np


def _ar1_vectorized(rng, n_syn, win_len, phi, sigma):
    """Vectorized AR(1) across n_syn windows. Returns (n_syn, win_len)."""
    eps = rng.normal(0.0, sigma, size=(n_syn, win_len))
    out = np.empty((n_syn, win_len), dtype=np.float64)
    out[:, 0] = eps[:, 0] / max(1e-6, math.sqrt(1.0 - phi * phi))
    for tt in range(1, win_len):
        out[:, tt] = phi * out[:, tt - 1] + eps[:, tt]
    return out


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

    # ---- Global (channel-shared) spectral/ACF estimation from history ----
    # Detrend history to isolate stationary fluctuations, then estimate the
    # power spectrum and lag-1 autocorrelation of the detrended signal.
    x_all = history_norm.astype(np.float64)  # (n_hist, C)
    # Linear detrend per channel (removes slow drift so spectrum reflects cycle).
    t_hist = np.arange(n_hist, dtype=np.float64)
    t_mean = t_hist.mean()
    tc = t_hist - t_mean
    denom = float(np.sum(tc * tc)) + 1e-9
    slopes = (tc[:, None] * (x_all - x_all.mean(axis=0, keepdims=True)).sum(axis=0)[None, :] / denom)
    # slopes shape (n_hist, C) is wrong; recompute cleanly:
    xc = x_all - x_all.mean(axis=0, keepdims=True)
    slope = (tc[:, None] * xc).sum(axis=0) / denom  # (C,)
    intercept = x_all.mean(axis=0) - slope * t_mean  # (C,)
    trend = intercept[None, :] + slope[None, :] * t_hist[:, None]
    detrended = x_all - trend  # (n_hist, C)

    # Power spectrum of detrended signal (use rfft, average over channels).
    F = np.fft.rfft(detrended, axis=0)  # (n_freq, C)
    psd = np.mean(np.abs(F) ** 2, axis=1)  # (n_freq,)
    n_freq = psd.shape[0]
    # Frequencies (cycles per step) for rfft of length n_hist.
    freqs = np.fft.rfftfreq(n_hist, d=1.0)  # (n_freq,)

    # Lag-1 autocorrelation of detrended signal (averaged over channels).
    d = detrended
    d0 = d[:-1]
    d1 = d[1:]
    num = np.mean(d0 * d1)
    den = np.mean(d * d) + 1e-9
    ac1 = float(num / den)
    ac1 = min(max(ac1, 0.3), 0.95)

    # Per-channel level mean and detrended std.
    level_mean = x_all.mean(axis=0)  # (C,)
    det_std = np.std(detrended, axis=0) + 1e-6  # (C,)

    # ---- Build per-window spectral realizations ----
    # For each window we synthesize a random-phase Fourier series whose
    # amplitude is sqrt(psd) scaled to match the target variance, then add a
    # modest short-memory AR(1) residual to fine-tune ac1 toward the real value.
    syn = np.zeros((n_syn, win_len, c_dim), dtype=np.float64)
    t_win = np.arange(win_len, dtype=np.float64)

    # Precompute per-frequency amplitude scale (sqrt of PSD, normalized).
    amp = np.sqrt(psd)  # (n_freq,)
    # Restrict to frequencies with meaningful power; keep DC handled separately.
    # Use frequencies up to Nyquist of the window (0.5 cycles/step) — all rfft
    # freqs already satisfy that.
    # Normalize so that a random-phase realization has unit variance.
    # Variance of sum over k of a_k cos(...) with random phases = sum a_k^2 / 2
    # (excluding DC and Nyquist special cases). We'll just rescale empirically.
    target_var = float(np.mean(det_std ** 2))

    # Random phases: (n_syn, n_freq)
    phases = rng.uniform(0.0, 2.0 * np.pi, size=(n_syn, n_freq))
    # Exclude DC (index 0) from random-phase sum; DC handled by per-window offset.
    # Build the spectral sum vectorized: cos(2*pi*f*t + phase) weighted by amp.
    # (n_syn, win_len) = sum_k amp_k * cos(2*pi*f_k*t + phase_{i,k})
    # To stay vectorized over n_syn without a loop over n_freq (which is ~n_hist/2,
    # too large for a Python loop at high n_hist), we use a matmul-style approach:
    # cos(A + B) = cosA cosB - sinA sinB.
    # ang_t = 2*pi*f_k*t  -> (n_freq, win_len)
    ang_t = 2.0 * np.pi * freqs[:, None] * t_win[None, :]  # (n_freq, win_len)
    cos_t = np.cos(ang_t)  # (n_freq, win_len)
    sin_t = np.sin(ang_t)  # (n_freq, win_len)
    cos_p = np.cos(phases)  # (n_syn, n_freq)
    sin_p = np.sin(phases)  # (n_syn, n_freq)
    # spectral component: (n_syn, win_len)
    # = (cos_p * amp) @ cos_t - (sin_p * amp) @ sin_t
    amp2 = amp.copy()
    amp2[0] = 0.0  # drop DC from the oscillatory sum
    # Also drop Nyquist bin if present (index n_freq-1 when n_hist even) to avoid
    # a non-zero-mean cosine; treat it as noise instead.
    if n_hist % 2 == 0 and n_freq > 1:
        amp2[-1] = 0.0
    cp = cos_p * amp2[None, :]  # (n_syn, n_freq)
    sp = sin_p * amp2[None, :]  # (n_syn, n_freq)
    spec = cp @ cos_t - sp @ sin_t  # (n_syn, win_len)

    # Rescale spectral realization to target variance.
    spec_var = float(np.mean(np.var(spec, axis=1))) + 1e-9
    spec = spec * math.sqrt(target_var / spec_var)

    # ---- Short-memory AR(1) residual to tune ac1 ----
    # The spectral process already has some ac1; add AR(1) with small weight
    # to nudge toward the real ac1 without over-persisting.
    # Use a modest phi and amplitude fraction.
    resid_phi = 0.55
    resid_frac = 0.18
    resid_sigma = math.sqrt(target_var) * resid_frac * math.sqrt(max(1e-6, 1.0 - resid_phi * resid_phi))
    resid = _ar1_vectorized(rng, n_syn, win_len, resid_phi, resid_sigma)

    # ---- Assemble per channel ----
    for c in range(c_dim):
        # Per-window baseline offset: small variation around level_mean[c].
        # Keep it modest so windows are diverse in level but not wildly offset.
        offset_scale = float(det_std[c]) * 0.35
        offsets = level_mean[c] + rng.normal(0.0, offset_scale, size=n_syn)
        # Scale spectral + residual to channel's detrended std.
        chan_scale = float(det_std[c]) / math.sqrt(target_var + 1e-9)
        syn[:, :, c] = (
            offsets[:, None]
            + chan_scale * (spec + resid)
        )

    # ---- Finiteness and non-degeneracy guards ----
    syn = np.nan_to_num(syn, nan=0.0, posinf=0.0, neginf=0.0)
    per_win_std = np.std(syn, axis=1, keepdims=True)
    if np.any(per_win_std < 1e-4):
        syn = syn + rng.normal(0.0, 1e-3, size=syn.shape)

    return syn.astype(np.float32)
