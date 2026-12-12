import math
import numpy as np


def _estimate_harmonics(x, periods, n_harm):
    """Estimate amplitude/phase of harmonics at given periods via least squares."""
    n = x.shape[0]
    t = np.arange(n, dtype=np.float64)
    cols = [np.ones_like(t)]
    for p in periods:
        if p is None or p <= 1:
            continue
        for h in range(1, n_harm + 1):
            w = 2.0 * np.pi * h / float(p)
            cols.append(np.cos(w * t))
            cols.append(np.sin(w * t))
    A = np.vstack(cols).T
    coef, *_ = np.linalg.lstsq(A, x, rcond=None)
    return coef, len(cols)


def _ar1_noise(rng, n_syn, win_len, phi, sigma):
    """Vectorized AR(1) noise across n_syn, length win_len."""
    eps = rng.normal(0.0, sigma, size=(n_syn, win_len))
    out = np.empty_like(eps)
    out[:, 0] = eps[:, 0]
    for t in range(1, win_len):
        out[:, t] = phi * out[:, t - 1] + eps[:, t]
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
    t = np.arange(win_len, dtype=np.float64)

    periods = [p for p in (p1, p2) if p is not None and p > 1]
    n_harm = 3

    syn = np.zeros((n_syn, win_len, c_dim), dtype=np.float64)

    for c in range(c_dim):
        x = history_norm[:, c].astype(np.float64)
        level_mean = float(np.mean(x))

        # --- Seasonal template: phase-locked harmonics estimated from history ---
        coef, ncols = _estimate_harmonics(x, periods, n_harm)
        # Build template over window length using same harmonic basis
        cols = [np.ones(win_len)]
        for p in periods:
            for h in range(1, n_harm + 1):
                w = 2.0 * np.pi * h / float(p)
                cols.append(np.cos(w * t))
                cols.append(np.sin(w * t))
        B = np.vstack(cols).T  # (win_len, ncols)
        # Remove DC from template (baseline handles level)
        coef_dc = coef[0]
        coef_nodc = coef.copy()
        coef_nodc[0] = 0.0
        template = B @ coef_nodc  # (win_len,)

        # Per-window amplitude jitter (scalar per window) to diversify amplitude
        amp_scale = rng.normal(1.0, 0.08, size=n_syn)
        amp_scale = np.clip(amp_scale, 0.7, 1.3)
        # Per-window phase jitter (small) to diversify phase slightly
        phase_jit = rng.normal(0.0, 0.03, size=n_syn)

        # Apply small phase jitter by shifting template via interpolation
        # (cheap: shift by fractional sample using linear interp)
        if np.any(np.abs(phase_jit) > 1e-6):
            # approximate shift in samples using dominant period p1
            shift_samples = phase_jit * (float(p1) / (2.0 * np.pi)) if p1 and p1 > 1 else 0.0
            # build shifted template per window via linear interp on extended template
            ext_t = np.arange(-2, win_len + 2, dtype=np.float64)
            ext_cols = [np.ones_like(ext_t)]
            for p in periods:
                for h in range(1, n_harm + 1):
                    w = 2.0 * np.pi * h / float(p)
                    ext_cols.append(np.cos(w * ext_t))
                    ext_cols.append(np.sin(w * ext_t))
            ext_B = np.vstack(ext_cols).T
            ext_template = ext_B @ coef_nodc
            pos = 2.0 + shift_samples[:, None] + np.arange(win_len)[None, :]
            i0 = np.floor(pos).astype(np.int64)
            frac = pos - i0
            i0 = np.clip(i0, 0, ext_template.shape[0] - 2)
            tmpl_shift = (1.0 - frac) * ext_template[i0] + frac * ext_template[i0 + 1]
            template_win = tmpl_shift  # (n_syn, win_len)
        else:
            template_win = np.broadcast_to(template[None, :], (n_syn, win_len))

        seasonal = amp_scale[:, None] * template_win

        # --- Smooth baseline: AR(1) with high persistence, small sigma ---
        # Estimate slow-variation scale from moving-average residual
        k = max(3, min(n_hist, p2 if p2 and p2 > 0 else 24))
        ma = np.convolve(x, np.ones(k) / k, mode="same")
        slow_std = float(np.std(x - ma)) + 1e-6
        # AR(1) baseline: phi ~ 0.98, sigma chosen so stationary std ~ slow_std*0.4
        phi_base = 0.97
        sigma_base = slow_std * 0.4 * math.sqrt(1.0 - phi_base ** 2)
        baseline = _ar1_noise(rng, n_syn, win_len, phi_base, sigma_base)

        # --- Short-memory residual: AR(1) with moderate persistence ---
        phi_res = 0.6
        sigma_res = slow_std * 0.15 * math.sqrt(1.0 - phi_res ** 2)
        residual = _ar1_noise(rng, n_syn, win_len, phi_res, sigma_res)

        # --- Random constant offset (translation-equivariant, sign-symmetric) ---
        offset = level_mean + rng.normal(0.0, slow_std * 0.25, size=n_syn)

        syn[:, :, c] = seasonal + baseline + residual + offset[:, None]

    # Ensure finite and non-degenerate
    syn = np.nan_to_num(syn, nan=0.0, posinf=0.0, neginf=0.0)
    per_win_std = np.std(syn, axis=1, keepdims=True)
    if np.any(per_win_std < 1e-4):
        syn = syn + rng.normal(0.0, 1e-3, size=syn.shape)

    return syn.astype(np.float32)
