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


def _spectral_residual(rng, n_syn, win_len, psd, t_win):
    """Generate phase-randomized residual with given PSD shape (vectorized)."""
    n_freq = win_len // 2 + 1
    freqs = np.fft.rfftfreq(win_len)
    # Interpolate target PSD onto the rfft grid.
    target = np.interp(freqs, psd[0], psd[1], left=psd[1][0], right=psd[1][-1])
    target = np.maximum(target, 1e-12)
    amp = np.sqrt(target)
    phases = rng.uniform(0.0, 2.0 * np.pi, size=(n_syn, n_freq))
    spec = amp[None, :] * np.exp(1j * phases)
    spec[:, 0] = amp[0] * rng.normal(0.0, 1.0, size=n_syn)  # real DC
    if win_len % 2 == 0:
        spec[:, -1] = amp[-1] * rng.normal(0.0, 1.0, size=n_syn)  # real Nyquist
    out = np.fft.irfft(spec, n=win_len, axis=1)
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

        # Estimate residual PSD from real detrended history.
        n_freq = win_len // 2 + 1
        freqs_grid = np.fft.rfftfreq(win_len)
        # Use a Welch-like estimate on the real residual.
        r_centered = resid - np.mean(resid)
        # Pad/truncate to win_len for FFT resolution.
        if len(r_centered) >= win_len:
            seg = r_centered[:win_len]
        else:
            seg = np.pad(r_centered, (0, win_len - len(r_centered)), mode="edge")
        spec_real = np.abs(np.fft.rfft(seg)) ** 2
        # Smooth the PSD to avoid overfitting single-realization noise.
        k_smooth = 5
        kernel = np.ones(k_smooth) / k_smooth
        psd_smooth = np.convolve(spec_real, kernel, mode="same")
        psd_smooth = np.maximum(psd_smooth, 1e-10)
        # Normalize so total variance matches real residual variance.
        target_var = float(np.var(resid)) + 1e-8
        # Parseval: sum of PSD over rfft bins (with proper weighting) = win_len * var.
        weights = np.ones(n_freq)
        weights[1:-1] = 2.0
        if win_len % 2 == 0:
            weights[-1] = 1.0
        cur_var = float(np.sum(psd_smooth * weights)) / win_len
        psd_smooth = psd_smooth * (target_var / max(cur_var, 1e-12))
        psd = (freqs_grid, psd_smooth)

        # Spectral residual: phase-randomized, real PSD shape, real variance.
        spectral = _spectral_residual(rng, n_syn, win_len, psd, t_win)

        # Coherent seasonal template with a SINGLE global phase shift per window.
        # This preserves p1/p2 phase relationships (unlike per-harmonic jitter).
        seas = np.zeros((n_syn, win_len), dtype=np.float64)
        global_phase = rng.uniform(0.0, 2.0 * np.pi, size=n_syn)
        amp_mod = 1.0 + 0.10 * rng.normal(0.0, 1.0, size=n_syn)
        k_idx = 0
        for f in freqs:
            a = coef[1 + 2 * k_idx]
            b = coef[2 + 2 * k_idx]
            amp = math.sqrt(a * a + b * b)
            base_phase = math.atan2(b, a)
            ang = 2.0 * np.pi * f * t_win[None, :] + (base_phase + global_phase)[:, None]
            seas += (amp * amp_mod)[:, None] * np.cos(ang)
            k_idx += 1

        # Small level jitter (unbiased, matches real level variability).
        level_mean = float(np.mean(x))
        level_std = float(np.std(x)) + 1e-6
        level = level_mean + rng.normal(0.0, 0.10 * level_std, size=n_syn)

        syn[:, :, c] = level[:, None] + seas + spectral

    syn = np.nan_to_num(syn, nan=0.0, posinf=0.0, neginf=0.0)
    per_win_std = np.std(syn, axis=1, keepdims=True)
    if np.any(per_win_std < 1e-4):
        syn = syn + rng.normal(0.0, 1e-3, size=syn.shape)

    return syn.astype(np.float32)
