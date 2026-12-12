import math
import numpy as np


def _estimate_harmonics(x, t, periods, n_harm):
    cols = [np.ones_like(t)]
    freqs = []
    for p in periods:
        if p <= 1:
            continue
        for h in range(1, n_harm + 1):
            f = h / float(p)
            if f >= 0.5:
                break
            cols.append(np.cos(2.0 * np.pi * f * t))
            cols.append(np.sin(2.0 * np.pi * f * t))
            freqs.append(f)
    A = np.stack(cols, axis=1)
    coef, *_ = np.linalg.lstsq(A, x, rcond=None)
    return coef, freqs


def _spectral_residual(rng, n_syn, win_len, resid_hist, target_ac1):
    """Generate smooth stochastic residual matching real PSD shape via random-phase
    Fourier synthesis, then rescale to match target ac1 and std."""
    n_hist = resid_hist.shape[0]
    # Estimate power spectrum of detrended residual.
    spec = np.abs(np.fft.rfft(resid_hist - resid_hist.mean())) ** 2
    n_freq = spec.shape[0]
    # Frequency bins for the synthetic window.
    freqs = np.fft.rfftfreq(win_len)
    # Interpolate real PSD onto synthetic frequency grid.
    real_freqs = np.fft.rfftfreq(n_hist)
    if n_freq >= 2:
        log_spec = np.log(spec[1:] + 1e-12)
        log_interp = np.interp(freqs[1:], real_freqs[1:n_freq],
                               log_spec, left=log_spec[0], right=log_spec[-1])
        amp = np.exp(0.5 * log_interp)
    else:
        amp = np.ones(n_freq - 1)
    amp = amp / (np.sqrt(np.sum(amp ** 2)) + 1e-12)

    # Random phases per window per frequency.
    phases = rng.uniform(0.0, 2.0 * np.pi, size=(n_syn, amp.shape[0]))
    cos_part = np.cos(phases) * amp[None, :]
    sin_part = np.sin(phases) * amp[None, :]
    # Build real signal via inverse rfft (vectorized across n_syn).
    Z = cos_part + 1j * sin_part
    Z = np.concatenate([cos_part[:, :1].real,
                        Z], axis=1)  # DC = 0
    # Use irfft along last axis.
    sig = np.fft.irfft(Z, n=win_len, axis=1)
    sig = sig - sig.mean(axis=1, keepdims=True)
    sig_std = sig.std(axis=1, keepdims=True) + 1e-9
    sig = sig / sig_std

    # Match target ac1 by mixing with a white component.
    # ac1 of pure spectral sig:
    ac1_sig = np.mean(sig[:, :-1] * sig[:, 1:], axis=1, keepdims=True)
    ac1_sig = np.clip(ac1_sig, -0.99, 0.99)
    # Solve for white mixing weight w such that ac1 = (1-w)*ac1_sig.
    # ac1 = (1-w)*ac1_sig  => w = 1 - target/ac1_sig
    w = 1.0 - target_ac1 / np.maximum(ac1_sig, 1e-3)
    w = np.clip(w, 0.0, 0.9)
    white = rng.normal(0.0, 1.0, size=(n_syn, win_len))
    white = white - white.mean(axis=1, keepdims=True)
    white = white / (white.std(axis=1, keepdims=True) + 1e-9)
    mixed = (1.0 - w) * sig + w * white
    mixed = mixed - mixed.mean(axis=1, keepdims=True)
    mixed = mixed / (mixed.std(axis=1, keepdims=True) + 1e-9)
    return mixed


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
    t_hist = np.arange(n_hist, dtype=np.float64)
    t_win = np.arange(win_len, dtype=np.float64)

    periods = []
    for p in (p1, p2):
        if p is not None and p > 1:
            periods.append(int(p))
    if not periods:
        periods = [max(2, int(win_len // 4))]

    n_harm = 3
    syn = np.zeros((n_syn, win_len, c_dim), dtype=np.float64)

    for c in range(c_dim):
        x = history_norm[:, c].astype(np.float64)

        coef, freqs = _estimate_harmonics(x, t_hist, periods, n_harm)
        seasonal_hist = coef[0] * np.ones_like(t_hist)
        k_idx = 0
        for f in freqs:
            seasonal_hist += coef[1 + 2 * k_idx] * np.cos(2.0 * np.pi * f * t_hist) + \
                             coef[2 + 2 * k_idx] * np.sin(2.0 * np.pi * f * t_hist)
            k_idx += 1

        resid = x - seasonal_hist
        resid_std = float(np.std(resid)) + 1e-6
        level_mean = float(np.mean(x))
        level_std = float(np.std(x)) + 1e-6

        # --- Seasonal template: phase-coherent across harmonics, small global shift ---
        # Build base seasonal shape over win_len using estimated phases.
        seas_base = np.zeros(win_len, dtype=np.float64)
        k_idx = 0
        for f in freqs:
            a = coef[1 + 2 * k_idx]
            b = coef[2 + 2 * k_idx]
            seas_base += a * np.cos(2.0 * np.pi * f * t_win) + \
                         b * np.sin(2.0 * np.pi * f * t_win)
            k_idx += 1
        seas_std = float(np.std(seas_base)) + 1e-6

        # Per-window global phase shift (preserves shape coherence).
        shift = rng.uniform(0.0, 2.0 * np.pi, size=n_syn)
        # Amplitude modulation per window.
        amp_mod = 1.0 + 0.12 * rng.normal(0.0, 1.0, size=n_syn)
        amp_mod = np.clip(amp_mod, 0.6, 1.4)

        # Apply phase shift via Fourier shift on the seasonal template.
        # Simpler: shift the time axis per window using interpolation.
        # Vectorized: evaluate harmonics with shifted phase.
        seas = np.zeros((n_syn, win_len), dtype=np.float64)
        k_idx = 0
        for f in freqs:
            a = coef[1 + 2 * k_idx]
            b = coef[2 + 2 * k_idx]
            amp = math.sqrt(a * a + b * b)
            base_phase = math.atan2(b, a)
            ang = 2.0 * np.pi * f * t_win[None, :] + (base_phase + shift)[:, None]
            seas += (amp * amp_mod)[:, None] * np.cos(ang)
            k_idx += 1

        # --- Spectral residual matching real PSD and ac1 ---
        target_ac1 = 0.86
        resid_unit = _spectral_residual(rng, n_syn, win_len, resid, target_ac1)
        # Scale to real residual std, slightly boosted for diversity.
        resid_scale = resid_std * (1.0 + 0.1 * rng.normal(0.0, 1.0, size=(n_syn, 1)))
        resid_scale = np.clip(resid_scale, 0.5 * resid_std, 1.5 * resid_std)
        resid_syn = resid_unit * resid_scale

        # --- Level jitter (small, unbiased) ---
        level = level_mean + rng.normal(0.0, 0.12 * level_std, size=n_syn)

        syn[:, :, c] = level[:, None] + seas + resid_syn

    syn = np.nan_to_num(syn, nan=0.0, posinf=0.0, neginf=0.0)
    per_win_std = np.std(syn, axis=1, keepdims=True)
    if np.any(per_win_std < 1e-4):
        syn = syn + rng.normal(0.0, 1e-3, size=syn.shape)

    return syn.astype(np.float32)
