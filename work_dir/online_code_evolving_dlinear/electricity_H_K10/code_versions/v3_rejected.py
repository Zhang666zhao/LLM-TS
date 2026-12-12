import math
import numpy as np


def _ar1_vec(rng, n, c, n_syn, phi):
    """Vectorized AR(1) along time, unit-variance per window/channel. Shape (n_syn, n, c)."""
    eps = rng.normal(0.0, 1.0, size=(n_syn, n, c))
    out = np.empty_like(eps)
    prev = rng.normal(0.0, 1.0, size=(n_syn, 1, c))
    s = math.sqrt(max(1e-6, 1.0 - phi * phi))
    for i in range(n):
        prev = phi * prev + s * eps[:, i:i + 1, :]
        out[:, i:i + 1, :] = prev
    sd = out.std(axis=1, keepdims=True) + 1e-8
    return out / sd


def _harmonic_cycle(t, period, phases, amps):
    """Evaluate a multi-harmonic periodic wave.

    t: (1, win_len, 1); period: float; phases: (K, n_syn, 1, c); amps: (K, n_syn, 1, c).
    Returns (n_syn, win_len, c).
    """
    K = phases.shape[0]
    out = 0.0
    for k in range(K):
        h = k + 1
        out = out + amps[k] * np.sin(2.0 * math.pi * h * t / period + phases[k])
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
    t = np.arange(win_len, dtype=np.float64)[None, :, None]  # (1, win_len, 1)

    h = history_norm.astype(np.float64)

    # ---- causal scale & level ----
    if n_hist >= 3:
        idx = np.arange(n_hist)
        lin = np.polyfit(idx, h[:, 0], 1)
        resid_h = h[:, 0] - np.polyval(lin, idx)
    else:
        resid_h = h[:, 0] - h[:, 0].mean()
    sigma = float(np.std(resid_h)) + 1e-6
    level0 = float(np.mean(h[:, 0]))

    # ---- estimate real ac1 and ac_p1_half from history to calibrate ----
    x = resid_h
    if x.shape[0] > 2:
        xc = x - x.mean()
        denom = float(np.sum(xc * xc)) + 1e-8
        ac1_real = float(np.sum(xc[1:] * xc[:-1]) / denom)
    else:
        ac1_real = 0.86
    ac1_real = float(np.clip(ac1_real, 0.5, 0.95))

    # ---- per-window random parameters ----
    ph1 = rng.uniform(0.0, 2.0 * math.pi, size=(n_syn, 1, c_dim))
    ph2 = rng.uniform(0.0, 2.0 * math.pi, size=(n_syn, 1, c_dim))

    # Multi-harmonic asymmetric cycle for p1 (harmonics 1..3 with tuned phase offsets
    # to produce ac_p1_half ~ -0.54, i.e., a shape that is not a pure sinusoid).
    # Harmonic 1 dominant; harmonics 2,3 add asymmetry.
    K = 3
    # base phases for harmonics relative to fundamental (fixed offsets chosen so
    # the cycle is asymmetric and has negative half-period correlation)
    base_offsets = np.array([0.0, 0.9, -1.4])
    harm_phases = np.empty((K, n_syn, 1, c_dim))
    harm_amps = np.empty((K, n_syn, 1, c_dim))
    for k in range(K):
        harm_phases[k] = ph1[None, :, :, :] * (k + 1) + base_offsets[k] \
            + rng.uniform(-0.3, 0.3, size=(n_syn, 1, c_dim))
    # amplitude profile: fundamental strong, higher harmonics weaker
    a1_base = rng.uniform(0.55, 0.85, size=(n_syn, 1, c_dim)) * sigma
    harm_amps[0] = a1_base
    harm_amps[1] = a1_base * rng.uniform(0.25, 0.45, size=(n_syn, 1, c_dim))
    harm_amps[2] = a1_base * rng.uniform(0.10, 0.22, size=(n_syn, 1, c_dim))

    # p2 secondary: 2-harmonic, weaker
    K2 = 2
    base_offsets2 = np.array([0.0, 0.6])
    harm_phases2 = np.empty((K2, n_syn, 1, c_dim))
    harm_amps2 = np.empty((K2, n_syn, 1, c_dim))
    for k in range(K2):
        harm_phases2[k] = ph2[None, :, :, :] * (k + 1) + base_offsets2[k] \
            + rng.uniform(-0.3, 0.3, size=(n_syn, 1, c_dim))
    a2_base = rng.uniform(0.12, 0.30, size=(n_syn, 1, c_dim)) * sigma
    harm_amps2[0] = a2_base
    harm_amps2[1] = a2_base * rng.uniform(0.20, 0.40, size=(n_syn, 1, c_dim))

    # slowly varying amplitude modulation (weak)
    mod_period = rng.uniform(2.0 * p2, 4.0 * p2, size=(n_syn, 1, c_dim))
    mod_phase = rng.uniform(0.0, 2.0 * math.pi, size=(n_syn, 1, c_dim))
    mod_depth = rng.uniform(0.03, 0.12, size=(n_syn, 1, c_dim))
    mod = 1.0 + mod_depth * np.sin(2.0 * math.pi * t / mod_period + mod_phase)

    # per-window level offset (small, zero-mean across batch to preserve equivariance)
    lvl = rng.normal(0.0, 0.12 * sigma, size=(n_syn, 1, c_dim))
    lvl = lvl - lvl.mean(axis=0, keepdims=True)

    # per-window small linear trend (zero-mean)
    slope = rng.normal(0.0, 0.01 * sigma / max(1.0, win_len), size=(n_syn, 1, c_dim))
    slope = slope - slope.mean(axis=0, keepdims=True)
    trend = slope * t

    # ---- seasonal ----
    seas = _harmonic_cycle(t, float(p1), harm_phases, harm_amps)
    seas = seas + _harmonic_cycle(t, float(p2), harm_phases2, harm_amps2)
    seas = seas * mod

    # ---- colored residual: mix of fast AR(1) and slow AR(1) ----
    # fast component: phi_fast ~ ac1_real (matches lag-1 autocorr)
    phi_fast = float(np.clip(ac1_real, 0.6, 0.92))
    # slow component: phi_slow ~ 0.97 (captures slow-MA variance ratio ~0.07)
    phi_slow = 0.97
    fast = _ar1_vec(rng, win_len, c_dim, n_syn, phi_fast)
    slow = _ar1_vec(rng, win_len, c_dim, n_syn, phi_slow)
    # mix weights: slow contributes ~sqrt(0.07) of variance
    w_slow = math.sqrt(0.07)
    w_fast = math.sqrt(1.0 - 0.07)
    resid = w_fast * fast + w_slow * slow
    # renormalize per-window
    sd = resid.std(axis=1, keepdims=True) + 1e-8
    resid = resid / sd
    resid = resid * (0.20 * sigma)

    # ---- compose ----
    base = level0 + lvl + trend + seas + resid

    # mild per-window global scale jitter (small to preserve equivariance)
    scale_j = rng.uniform(0.95, 1.05, size=(n_syn, 1, c_dim))
    base = base * scale_j

    out = base.astype(np.float32)
    out = np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
    if not np.all(np.isfinite(out)) or float(out.std()) <= 1e-4:
        out = (out + rng.normal(0.0, 0.1, size=out.shape)).astype(np.float32)
    return out
