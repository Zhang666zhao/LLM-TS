import math
import numpy as np


def _ar1_noise(rng, n, c, n_syn, phi=0.86):
    """Vectorized AR(1) colored noise, shape (n_syn, n, c), unit variance."""
    # generate via cumulative recursion using scipy-free vectorized approach:
    # use an IIR-like filter implemented with a short loop over time (n is small)
    eps = rng.normal(0.0, 1.0, size=(n_syn, n, c))
    out = np.empty_like(eps)
    out[:, 0, :] = eps[:, 0, :]
    s = math.sqrt(max(1e-6, 1.0 - phi * phi))
    for k in range(1, n):
        out[:, k, :] = phi * out[:, k - 1, :] + s * eps[:, k, :]
    sd = out.std(axis=1, keepdims=True) + 1e-8
    return out / sd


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
    t = np.arange(win_len, dtype=np.float64)[None, :, None]  # (1, win_len, 1)

    # ---- causal scale / level estimation ----
    h = history_norm.astype(np.float64)
    if n_hist >= 3:
        lin = np.polyfit(np.arange(n_hist), h[:, 0], 1)
        trend_h = np.polyval(lin, np.arange(n_hist))
        resid = h[:, 0] - trend_h
    else:
        resid = h[:, 0] - h[:, 0].mean()
    sigma = float(np.std(resid)) + 1e-6
    level0 = float(np.mean(h[:, 0]))

    # ---- per-window random parameters ----
    ph1 = rng.uniform(0.0, 2.0 * math.pi, size=(n_syn, 1, c_dim))
    ph2 = rng.uniform(0.0, 2.0 * math.pi, size=(n_syn, 1, c_dim))
    ph1b = rng.uniform(0.0, 2.0 * math.pi, size=(n_syn, 1, c_dim))
    ph2b = rng.uniform(0.0, 2.0 * math.pi, size=(n_syn, 1, c_dim))

    # amplitudes tuned to real ac_p1 ~0.88 and ac_p1_half ~ -0.54
    a1 = rng.uniform(0.60, 0.90, size=(n_syn, 1, c_dim)) * sigma
    a1h = rng.uniform(0.20, 0.40, size=(n_syn, 1, c_dim)) * sigma  # stronger 2nd harmonic
    a2 = rng.uniform(0.10, 0.30, size=(n_syn, 1, c_dim)) * sigma
    a2h = rng.uniform(0.05, 0.15, size=(n_syn, 1, c_dim)) * sigma

    # slow amplitude modulation (mild)
    mod_period = rng.uniform(2.5 * p2, 4.5 * p2, size=(n_syn, 1, c_dim))
    mod_phase = rng.uniform(0.0, 2.0 * math.pi, size=(n_syn, 1, c_dim))
    mod_depth = rng.uniform(0.03, 0.12, size=(n_syn, 1, c_dim))
    mod = 1.0 + mod_depth * np.sin(2.0 * math.pi * t / mod_period + mod_phase)

    # small per-window level offset (reduced to match slow_ma_var_ratio ~0.07)
    lvl = rng.normal(0.0, 0.15 * sigma, size=(n_syn, 1, c_dim))
    lvl = lvl - lvl.mean(axis=0, keepdims=True)

    # mean-reverting OU trend (smooth, bounded)
    tau = rng.uniform(2.0 * p2, 4.0 * p2, size=(n_syn, 1, c_dim))
    ou_phase = rng.uniform(0.0, 2.0 * math.pi, size=(n_syn, 1, c_dim))
    ou_amp = rng.uniform(0.05, 0.15, size=(n_syn, 1, c_dim)) * sigma
    trend = ou_amp * np.sin(2.0 * math.pi * t / tau + ou_phase)

    # ---- asymmetric seasonal (phase-shifted harmonics create ac_p1_half < 0) ----
    w1 = 2.0 * math.pi / max(1.0, float(p1))
    w2 = 2.0 * math.pi / max(1.0, float(p2))
    # 2nd harmonic phase offset ~ pi/2 relative to fundamental -> sharper peak
    seas = (
        a1 * np.sin(w1 * t + ph1)
        + a1h * np.sin(2.0 * w1 * t + ph1b + 0.5 * math.pi)
        + a2 * np.sin(w2 * t + ph2)
        + a2h * np.sin(2.0 * w2 * t + ph2b)
    ) * mod

    # ---- AR(1) residual matching real ac1 ~0.86 ----
    phi = rng.uniform(0.80, 0.90, size=(n_syn, 1, c_dim))
    # use a single phi per batch for vectorized AR1 (per-window phi would need loop)
    phi_scalar = float(np.mean(phi))
    resid_noise = _ar1_noise(rng, win_len, c_dim, n_syn, phi=phi_scalar)
    resid_noise = resid_noise * (0.15 * sigma)

    # ---- compose ----
    base = level0 + lvl + trend + seas + resid_noise

    # mild per-window scale jitter (reduced)
    scale_j = rng.uniform(0.95, 1.05, size=(n_syn, 1, c_dim))
    base = base * scale_j

    out = base.astype(np.float32)
    out = np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
    if not np.all(np.isfinite(out)) or float(out.std()) <= 1e-4:
        out = (out + rng.normal(0.0, 0.1, size=out.shape)).astype(np.float32)
    return out
