import math
import numpy as np


def _colored_noise(rng, n_syn, n, c, phi_fast, phi_slow, w_fast, w_slow):
    """Two-timescale colored noise: fast AR(1) + slow AR(1), vectorized over n_syn."""
    eps_f = rng.normal(0.0, 1.0, size=(n_syn, n, c))
    eps_s = rng.normal(0.0, 1.0, size=(n_syn, n, c))
    out_f = np.empty_like(eps_f)
    out_s = np.empty_like(eps_s)
    pf = math.sqrt(max(1e-6, 1.0 - phi_fast * phi_fast))
    ps = math.sqrt(max(1e-6, 1.0 - phi_slow * phi_slow))
    prev_f = rng.normal(0.0, 1.0, size=(n_syn, 1, c)) / pf
    prev_s = rng.normal(0.0, 1.0, size=(n_syn, 1, c)) / ps
    for i in range(n):
        prev_f = phi_fast * prev_f + pf * eps_f[:, i:i + 1, :]
        prev_s = phi_slow * prev_s + ps * eps_s[:, i:i + 1, :]
        out_f[:, i:i + 1, :] = prev_f
        out_s[:, i:i + 1, :] = prev_s
    # normalize each component per-window per-channel
    sd_f = out_f.std(axis=1, keepdims=True) + 1e-8
    sd_s = out_s.std(axis=1, keepdims=True) + 1e-8
    out_f = out_f / sd_f
    out_s = out_s / sd_s
    return w_fast * out_f + w_slow * out_s


def _estimate_scale(history_norm):
    h = history_norm.astype(np.float64)
    n = h.shape[0]
    if n >= 3:
        idx = np.arange(n)
        lin = np.polyfit(idx, h[:, 0], 1)
        resid = h[:, 0] - np.polyval(lin, idx)
    else:
        resid = h[:, 0] - h[:, 0].mean()
    sigma = float(np.std(resid)) + 1e-6
    level0 = float(np.mean(h[:, 0]))
    return sigma, level0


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

    sigma, level0 = _estimate_scale(history_norm)

    p1f = float(max(2, int(p1)))
    p2f = float(max(2, int(p2)))

    # ---- per-window random phases for multi-harmonic seasonal ----
    # p1 harmonics 1..3, p2 harmonics 1..2
    n_h1 = 3
    n_h2 = 2
    ph1 = rng.uniform(0.0, 2.0 * math.pi, size=(n_syn, n_h1, c_dim))
    ph2 = rng.uniform(0.0, 2.0 * math.pi, size=(n_syn, n_h2, c_dim))

    # amplitude envelopes: p1 fundamental dominant, harmonics decaying
    # tuned so ac_p1 ~ 0.887 and ac_p1_half ~ -0.54 (asymmetric shape)
    base_a1 = np.array([1.0, 0.42, 0.20], dtype=np.float64)  # harmonics 1,2,3 of p1
    base_a2 = np.array([0.55, 0.22], dtype=np.float64)      # harmonics 1,2 of p2

    # per-window amplitude jitter (log-normal-ish, keeps diversity)
    jit1 = rng.uniform(0.75, 1.25, size=(n_syn, n_h1, c_dim))
    jit2 = rng.uniform(0.75, 1.25, size=(n_syn, n_h2, c_dim))

    a1 = base_a1[None, :, None] * jit1 * sigma
    a2 = base_a2[None, :, None] * jit2 * sigma

    # ---- build seasonal sum over harmonics (vectorized) ----
    seas = np.zeros((n_syn, win_len, c_dim), dtype=np.float64)
    for k in range(n_h1):
        hk = float(k + 1)
        seas += a1[:, k:k + 1, :] * np.sin(
            2.0 * math.pi * hk * t / p1f + ph1[:, k:k + 1, :]
        )
    for k in range(n_h2):
        hk = float(k + 1)
        seas += a2[:, k:k + 1, :] * np.sin(
            2.0 * math.pi * hk * t / p2f + ph2[:, k:k + 1, :]
        )

    # slowly varying amplitude modulation (envelope)
    mod_period = rng.uniform(2.0 * p2f, 4.0 * p2f, size=(n_syn, 1, c_dim))
    mod_phase = rng.uniform(0.0, 2.0 * math.pi, size=(n_syn, 1, c_dim))
    mod_depth = rng.uniform(0.05, 0.18, size=(n_syn, 1, c_dim))
    mod = 1.0 + mod_depth * np.sin(2.0 * math.pi * t / mod_period + mod_phase)
    seas = seas * mod

    # ---- per-window level offset (zero-mean across batch) ----
    lvl = rng.normal(0.0, 0.30 * sigma, size=(n_syn, 1, c_dim))
    lvl = lvl - lvl.mean(axis=0, keepdims=True)

    # ---- per-window small linear trend (zero-mean) ----
    slope = rng.normal(0.0, 0.015 * sigma / max(1.0, win_len), size=(n_syn, 1, c_dim))
    slope = slope - slope.mean(axis=0, keepdims=True)
    trend = slope * t

    # ---- two-timescale colored residual ----
    # target ac1 ~ 0.862: combine fast (phi=0.55) and slow (phi=0.95) components
    # w_fast=0.55, w_slow=0.45 -> ac1 ~ 0.55*0.55 + 0.45*0.95 ~ 0.73; adjust weights
    # solve: w_f^2*phi_f + w_s^2*phi_s = 0.862, w_f^2 + w_s^2 = 1
    phi_f = 0.55
    phi_s = 0.95
    target_ac1 = 0.862
    # w_s^2 = (target - phi_f) / (phi_s - phi_f)
    ws2 = (target_ac1 - phi_f) / (phi_s - phi_f)
    ws2 = float(np.clip(ws2, 0.05, 0.95))
    w_slow = math.sqrt(ws2)
    w_fast = math.sqrt(max(1e-6, 1.0 - ws2))
    resid = _colored_noise(rng, n_syn, win_len, c_dim, phi_f, phi_s, w_fast, w_slow)
    resid = resid * (0.16 * sigma)

    # ---- compose ----
    base = level0 + lvl + trend + seas + resid

    # per-window global scale jitter
    scale_j = rng.uniform(0.9, 1.1, size=(n_syn, 1, c_dim))
    base = base * scale_j

    out = base.astype(np.float32)
    out = np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
    if not np.all(np.isfinite(out)) or float(out.std()) <= 1e-4:
        out = (out + rng.normal(0.0, 0.1, size=out.shape)).astype(np.float32)
    return out
