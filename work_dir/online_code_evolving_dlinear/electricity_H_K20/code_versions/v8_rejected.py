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


def _smooth_ar1(rng, n_syn, win_len, phi, sigma):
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

        # --- Phase-locked seasonal template fit on history ---
        coef, freqs = _estimate_harmonics(x, t_hist, periods, n_harm)
        seasonal_hist = coef[0] * np.ones_like(t_hist)
        k_idx = 0
        for f in freqs:
            seasonal_hist = seasonal_hist + \
                coef[1 + 2 * k_idx] * np.cos(2.0 * np.pi * f * t_hist) + \
                coef[2 + 2 * k_idx] * np.sin(2.0 * np.pi * f * t_hist)
            k_idx += 1
        resid = x - seasonal_hist

        # --- Slow vs fast residual split ---
        k = max(3, min(n_hist, int(periods[-1]) if periods else 24))
        ma = np.convolve(resid, np.ones(k) / k, mode="same")
        slow = resid - ma
        fast = ma
        slow_std = float(np.std(slow)) + 1e-6
        fast_std = float(np.std(fast)) + 1e-6
        level_mean = float(np.mean(x))

        # --- Slow baseline: shorter memory (phi closer to real ac1) ---
        phi = math.exp(-1.0 / max(2.0, float(periods[-1]) * 0.5))
        base_sigma = slow_std * math.sqrt(max(1e-6, 1.0 - phi * phi)) * 0.7
        baseline = _smooth_ar1(rng, n_syn, win_len, phi, base_sigma)

        # --- Seasonal: per-harmonic independent random phase (phase-diverse) ---
        seas = np.zeros((n_syn, win_len), dtype=np.float64)
        k_idx = 0
        for f in freqs:
            a = coef[1 + 2 * k_idx]
            b = coef[2 + 2 * k_idx]
            amp = math.hypot(a, b)
            base_phase = math.atan2(-b, a)  # so a*cos+b*sin = amp*cos(theta - base_phase)
            # independent random phase per harmonic per window
            rphase = rng.uniform(0.0, 2.0 * np.pi, size=n_syn)
            ang = 2.0 * np.pi * f * t_win[None, :] + (base_phase + rphase)[:, None]
            seas += amp * np.cos(ang)
            k_idx += 1

        # --- Fast residual: stronger short-memory AR(1) to match real ac1 ---
        fast_phi = 0.55
        fast_comp = _smooth_ar1(
            rng, n_syn, win_len, fast_phi,
            fast_std * math.sqrt(max(1e-6, 1.0 - fast_phi * fast_phi)) * 0.85,
        )

        # --- Assemble: level + baseline + seasonal + fast noise ---
        level = level_mean + rng.normal(0.0, slow_std * 0.2, size=n_syn)
        syn[:, :, c] = level[:, None] + baseline + seas + fast_comp

    syn = np.nan_to_num(syn, nan=0.0, posinf=0.0, neginf=0.0)
    per_win_std = np.std(syn, axis=1, keepdims=True)
    if np.any(per_win_std < 1e-4):
        syn = syn + rng.normal(0.0, 1e-3, size=syn.shape)

    return syn.astype(np.float32)
