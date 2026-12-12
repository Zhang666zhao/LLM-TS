import math
import numpy as np


def _spectral_synth(rng, base_series, win_len, n_syn, c_dim):
    """Phase-randomized spectral synthesis preserving PSD of base_series per channel."""
    n = base_series.shape[0]
    # detrend to remove slow baseline before spectral synthesis
    t = np.arange(n, dtype=np.float64)
    out = np.zeros((n_syn, win_len, c_dim), dtype=np.float64)
    for c in range(c_dim):
        x = base_series[:, c].astype(np.float64)
        # remove linear trend
        A = np.vstack([t, np.ones_like(t)]).T
        coef, *_ = np.linalg.lstsq(A, x, rcond=None)
        resid = x - A @ coef
        # FFT of residual
        F = np.fft.rfft(resid)
        mag = np.abs(F)
        # random phases (vectorized across n_syn)
        nf = mag.shape[0]
        phases = rng.uniform(0.0, 2.0 * np.pi, size=(n_syn, nf))
        # keep DC phase zero-ish to avoid offset drift; randomize others
        phases[:, 0] = 0.0
        if n % 2 == 0:
            phases[:, -1] = 0.0
        Z = mag[None, :] * np.exp(1j * phases)
        # inverse rfft to get length-n real series
        syn_full = np.fft.irfft(Z, n=n, axis=1)  # (n_syn, n)
        # take a random contiguous slice of length win_len (wrap if needed)
        if win_len <= n:
            starts = rng.integers(0, n - win_len + 1, size=n_syn)
            idx = starts[:, None] + np.arange(win_len)[None, :]
            seg = np.take_along_axis(syn_full, idx, axis=1)
        else:
            reps = int(math.ceil(win_len / n)) + 1
            tiled = np.tile(syn_full, (1, reps))
            starts = rng.integers(0, n, size=n_syn)
            idx = starts[:, None] + np.arange(win_len)[None, :]
            seg = np.take_along_axis(tiled, idx, axis=1)
        out[:, :, c] = seg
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

    # 1) Spectral (phase-randomized) synthesis preserving PSD/ACF of detrended history.
    syn = _spectral_synth(rng, history_norm, win_len, n_syn, c_dim)

    # 2) Add a smooth slowly-varying baseline drawn from observed level distribution.
    #    Estimate per-channel level mean and slow-variation std from history.
    #    Use a low-frequency sinusoid mixture for smoothness (no boundary jumps).
    t = np.arange(win_len, dtype=np.float64)
    # slow trend frequency ~ 1/(2*win_len) to 1/p2
    n_comp = 3
    for c in range(c_dim):
        x = history_norm[:, c].astype(np.float64)
        level_mean = float(np.mean(x))
        # slow variation scale from moving-average residual
        k = max(3, min(win_len, p2 if p2 > 0 else 24))
        ma = np.convolve(x, np.ones(k) / k, mode="same")
        slow_std = float(np.std(x - ma)) + 1e-6
        # random smooth baseline: sum of low-freq sinusoids with random phase/amp
        base = np.zeros((n_syn, win_len), dtype=np.float64)
        for j in range(n_comp):
            freq = rng.uniform(0.5, 2.0, size=n_syn) / max(win_len, 1)
            phase = rng.uniform(0.0, 2.0 * np.pi, size=n_syn)
            amp = rng.normal(0.0, slow_std * 0.5, size=n_syn)
            base += amp[:, None] * np.sin(
                2.0 * np.pi * freq[:, None] * t[None, :] + phase[:, None]
            )
        # random constant offset around level_mean (translation-equivariant)
        offset = level_mean + rng.normal(0.0, slow_std * 0.3, size=n_syn)
        syn[:, :, c] += base + offset[:, None]

    # 3) Small smooth residual jitter to avoid exact periodicity artifacts.
    #    Use a low-pass filtered noise (cumulative smoothing) for smoothness.
    jitter_std = 0.02
    noise = rng.normal(0.0, 1.0, size=(n_syn, win_len, c_dim))
    # simple exponential smoothing along time (vectorized via lfilter-like cumsum)
    alpha = 0.1
    smooth = np.empty_like(noise)
    smooth[:, 0, :] = noise[:, 0, :]
    for tt in range(1, win_len):
        smooth[:, tt, :] = alpha * noise[:, tt, :] + (1.0 - alpha) * smooth[:, tt - 1, :]
    syn = syn + jitter_std * smooth

    # 4) Ensure finite and non-degenerate.
    syn = np.nan_to_num(syn, nan=0.0, posinf=0.0, neginf=0.0)
    # guard against degenerate per-window std
    per_win_std = np.std(syn, axis=1, keepdims=True)
    if np.any(per_win_std < 1e-4):
        syn = syn + rng.normal(0.0, 1e-3, size=syn.shape)

    return syn.astype(np.float32)
