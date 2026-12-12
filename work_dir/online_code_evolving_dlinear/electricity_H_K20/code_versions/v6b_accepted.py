import math
import numpy as np


def _estimate_harmonics(x, t, periods, n_harm):
    """Least-squares fit of sinusoids at fundamental periods and their harmonics."""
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


def _eval_harmonics(coef, freqs, t):
    """Evaluate fitted harmonic model at times t (vectorized over t)."""
    out = coef[0] * np.ones_like(t)
    k = 0
    for f in freqs:
        out = out + coef[1 + 2 * k] * np.cos(2.0 * np.pi * f * t) + \
              coef[2 + 2 * k] * np.sin(2.0 * np.pi * f * t)
        k += 1
    return out


def _smooth_ar1(rng, n_syn, win_len, phi, sigma):
    """Vectorized AR(1) process across n_syn windows (smooth baseline)."""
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
    t_hist = np.arange(n_hist, dtype=np.float64)

    # Periods to model: fundamentals p1, p2 (guard against degenerate values).
    periods = []
    for p in (p1, p2):
        if p is not None and p > 1:
            periods.append(int(p))
    if not periods:
        periods = [max(2, int(win_len // 4))]

    # Number of harmonics: keep enough to capture real p1/p2 shape but bounded.
    n_harm = 3

    syn = np.zeros((n_syn, win_len, c_dim), dtype=np.float64)
    # Time axis for the synthetic window (arbitrary phase offset per window).
    t_win = np.arange(win_len, dtype=np.float64)

    for c in range(c_dim):
        x = history_norm[:, c].astype(np.float64)

        # --- Fit phase-locked seasonal template on history ---
        coef, freqs = _estimate_harmonics(x, t_hist, periods, n_harm)
        seasonal_hist = _eval_harmonics(coef, freqs, t_hist)
        resid = x - seasonal_hist

        # --- Slow baseline statistics from residual ---
        # Smooth residual via moving average to isolate slow variation scale.
        k = max(3, min(n_hist, int(periods[-1]) if periods else 24))
        ma = np.convolve(resid, np.ones(k) / k, mode="same")
        slow = resid - ma
        slow_std = float(np.std(slow)) + 1e-6
        fast_std = float(np.std(ma)) + 1e-6
        level_mean = float(np.mean(x))

        # AR(1) baseline: phi tuned so characteristic time ~ p2 (slow), amplitude
        # matched to observed slow variation but kept modest to avoid level blow-up.
        phi = math.exp(-1.0 / max(2.0, float(periods[-1])))
        base_sigma = slow_std * math.sqrt(max(1e-6, 1.0 - phi * phi)) * 0.6
        baseline = _smooth_ar1(rng, n_syn, win_len, phi, base_sigma)

        # --- Seasonal component with per-window random phase offset ---
        # A random time-shift per window preserves the exact seasonal shape
        # (phase coherence) while giving phase diversity across windows.
        phase_shift = rng.uniform(0.0, max(periods), size=n_syn)
        # Evaluate harmonic template at shifted times, vectorized over n_syn.
        # Build (n_syn, win_len) by looping over harmonics (few terms).
        seas = np.zeros((n_syn, win_len), dtype=np.float64)
        seas += coef[0] * 0.0  # DC handled via level_mean below
        k_idx = 0
        for f in freqs:
            a = coef[1 + 2 * k_idx]
            b = coef[2 + 2 * k_idx]
            ang = 2.0 * np.pi * f * (t_win[None, :] + phase_shift[:, None])
            seas += a * np.cos(ang) + b * np.sin(ang)
            k_idx += 1

        # --- Fast residual: short-memory AR(1) noise ---
        fast_phi = 0.5
        fast = _smooth_ar1(rng, n_syn, win_len, fast_phi,
                           fast_std * math.sqrt(max(1e-6, 1.0 - fast_phi * fast_phi)) * 0.5)

        # --- Assemble: level + baseline + seasonal + fast noise ---
        level = level_mean + rng.normal(0.0, slow_std * 0.25, size=n_syn)
        syn[:, :, c] = (
            level[:, None]
            + baseline
            + seas
            + fast
        )

    # --- Finiteness and non-degeneracy guards ---
    syn = np.nan_to_num(syn, nan=0.0, posinf=0.0, neginf=0.0)
    per_win_std = np.std(syn, axis=1, keepdims=True)
    if np.any(per_win_std < 1e-4):
        syn = syn + rng.normal(0.0, 1e-3, size=syn.shape)

    return syn.astype(np.float32)
