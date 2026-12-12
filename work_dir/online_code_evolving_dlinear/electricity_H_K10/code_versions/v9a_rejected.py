import math
import numpy as np


def _ar1_vec(rng, n, c, n_syn, phi, unit_var=True):
    """Vectorized AR(1) along time, shape (n_syn, n, c). Sequential over n only."""
    eps = rng.normal(0.0, 1.0, size=(n_syn, n, c))
    out = np.empty_like(eps)
    sd_eps = math.sqrt(max(1e-6, 1.0 - phi * phi)) if unit_var else 1.0
    prev = rng.normal(0.0, 1.0, size=(n_syn, 1, c))
    if unit_var:
        prev = prev / math.sqrt(max(1e-6, 1.0 - phi * phi))
    for i in range(n):
        prev = phi * prev + sd_eps * eps[:, i:i + 1, :]
        out[:, i:i + 1, :] = prev
    return out


def _harm_amp_decay(k, base, decay):
    return base * (decay ** (k - 1))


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

    # ---- estimate scale & level from causal history (detrended) ----
    if n_hist >= 4:
        idx_h = np.arange(n_hist, dtype=np.float64)
        lin = np.polyfit(idx_h, h[:, 0], 1)
        resid_h = h[:, 0] - np.polyval(lin, idx_h)
    else:
        resid_h = h[:, 0] - h[:, 0].mean()
    sigma = float(np.std(resid_h)) + 1e-6
    level0 = float(np.mean(h[:, 0]))

    # ---- slow level variance ratio (from real history) ----
    # slow_ma_var_ratio ~ 0.074 -> slow component std ~ sqrt(0.074)*sigma
    if n_hist >= 8:
        k = max(3, int(p1))
        # moving-average of detrended history
        ma = np.convolve(resid_h, np.ones(k) / k, mode="valid")
        slow_std = float(np.std(ma)) + 1e-6
        slow_ratio = min(0.5, max(0.02, slow_std / sigma))
    else:
        slow_ratio = 0.27  # sqrt(0.074)

    # ---- per-window random parameters ----
    ph1 = rng.uniform(0.0, 2.0 * math.pi, size=(n_syn, 1, c_dim))
    ph2 = rng.uniform(0.0, 2.0 * math.pi, size=(n_syn, 1, c_dim))

    # ---- multi-harmonic seasonal (phase-randomized) ----
    # p1 harmonics: h1 dominant, h2, h3 with decay; calibrated so ac_p1 ~ 0.887
    # and ac_p1_half ~ -0.54 (asymmetric shape)
    # Choose amplitudes so that the fundamental dominates but harmonics shape it.
    a1_1 = rng.uniform(0.55, 0.75, size=(n_syn, 1, c_dim)) * sigma
    a1_2 = rng.uniform(0.20, 0.32, size=(n_syn, 1, c_dim)) * sigma
    a1_3 = rng.uniform(0.06, 0.14, size=(n_syn, 1, c_dim)) * sigma
    # p2 harmonics (secondary, slow)
    a2_1 = rng.uniform(0.10, 0.22, size=(n_syn, 1, c_dim)) * sigma
    a2_2 = rng.uniform(0.04, 0.10, size=(n_syn, 1, c_dim)) * sigma

    # per-harmonic phase jitter (small, so shape stays coherent)
    j1_2 = rng.uniform(-0.6, 0.6, size=(n_syn, 1, c_dim))
    j1_3 = rng.uniform(-0.9, 0.9, size=(n_syn, 1, c_dim))
    j2_1 = rng.uniform(-0.5, 0.5, size=(n_syn, 1, c_dim))
    j2_2 = rng.uniform(-0.7, 0.7, size=(n_syn, 1, c_dim))

    w1 = 2.0 * math.pi / float(max(2, p1))
    w2 = 2.0 * math.pi / float(max(2, p2))

    seas = (
        a1_1 * np.sin(w1 * t + ph1)
        + a1_2 * np.sin(2.0 * w1 * t + 2.0 * ph1 + j1_2)
        + a1_3 * np.sin(3.0 * w1 * t + 3.0 * ph1 + j1_3)
        + a2_1 * np.sin(w2 * t + ph2 + j2_1)
        + a2_2 * np.sin(2.0 * w2 * t + 2.0 * ph2 + j2_2)
    )

    # ---- slow integrated-AR(1) level (random walk with mean reversion) ----
    # phi_slow ~ 0.98 gives long-memory slow drift; scale to slow_ratio*sigma
    phi_slow = 0.97
    slow = _ar1_vec(rng, win_len, c_dim, n_syn, phi_slow, unit_var=True)
    # normalize per-window to unit std then scale
    sd_slow = slow.std(axis=1, keepdims=True) + 1e-8
    slow = slow / sd_slow
    slow = slow * (slow_ratio * sigma)

    # ---- short-memory AR(1) residual (fast noise) ----
    # target ac1 ~ 0.86 overall; seasonal already contributes; residual phi ~ 0.55
    phi_fast = 0.55
    fast = _ar1_vec(rng, win_len, c_dim, n_syn, phi_fast, unit_var=True)
    sd_fast = fast.std(axis=1, keepdims=True) + 1e-8
    fast = fast / sd_fast
    # residual amplitude: small fraction of sigma
    fast_amp = rng.uniform(0.10, 0.18, size=(n_syn, 1, c_dim)) * sigma
    fast = fast * fast_amp

    # ---- per-window level offset (zero-mean across batch) ----
    lvl = rng.normal(0.0, 0.25 * sigma, size=(n_syn, 1, c_dim))
    lvl = lvl - lvl.mean(axis=0, keepdims=True)

    # ---- per-window small linear trend (zero-mean) ----
    slope = rng.normal(0.0, 0.015 * sigma / max(1.0, win_len), size=(n_syn, 1, c_dim))
    slope = slope - slope.mean(axis=0, keepdims=True)
    trend = slope * t

    # ---- compose as single continuous trajectory ----
    base = level0 + lvl + trend + seas + slow + fast

    # per-window global scale jitter
    scale_j = rng.uniform(0.92, 1.08, size=(n_syn, 1, c_dim))
    base = base * scale_j

    out = base.astype(np.float32)
    out = np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
    if not np.all(np.isfinite(out)) or float(out.std()) <= 1e-4:
        out = (out + rng.normal(0.0, 0.1, size=out.shape)).astype(np.float32)
    return out
