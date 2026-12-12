import math
import numpy as np


def _ar1_vec(rng, n_syn, n, c, phi, sigma):
    """Vectorized AR(1) along time: shape (n_syn, n, c)."""
    eps = rng.normal(0.0, 1.0, size=(n_syn, n, c))
    out = np.empty_like(eps)
    prev = rng.normal(0.0, sigma, size=(n_syn, 1, c))
    step = math.sqrt(max(1e-6, 1.0 - phi * phi)) * sigma
    for i in range(n):
        prev = phi * prev + step * eps[:, i:i + 1, :]
        out[:, i:i + 1, :] = prev
    return out


def _integrated_ar1(rng, n_syn, n, c, phi, sigma):
    """Integrated AR(1) (random-walk-smoothed) along time."""
    inc = _ar1_vec(rng, n_syn, n, c, phi, sigma)
    return np.cumsum(inc, axis=1)


def _harmonic_seasonal(rng, n_syn, n, c, p1, p2, base_amp, decay, n_harm_p1, n_harm_p2):
    """Phase-randomized multi-harmonic seasonal with amplitude decay."""
    t = np.arange(n, dtype=np.float64)[None, :, None]  # (1, n, 1)
    seas = np.zeros((n_syn, n, c), dtype=np.float64)
    # harmonics of p1
    for k in range(1, n_harm_p1 + 1):
        ph = rng.uniform(0.0, 2.0 * math.pi, size=(n_syn, 1, c))
        amp = base_amp * (decay ** (k - 1)) * rng.uniform(0.85, 1.15, size=(n_syn, 1, c))
        seas += amp * np.sin(2.0 * math.pi * k * t / float(p1) + ph)
    # harmonics of p2 (weaker)
    for k in range(1, n_harm_p2 + 1):
        ph = rng.uniform(0.0, 2.0 * math.pi, size=(n_syn, 1, c))
        amp = 0.5 * base_amp * (decay ** (k - 1)) * rng.uniform(0.85, 1.15, size=(n_syn, 1, c))
        seas += amp * np.sin(2.0 * math.pi * k * t / float(p2) + ph)
    return seas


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
    h = history_norm.astype(np.float64)
    n_hist, c_dim = h.shape
    win_len = seq_len + pred_len

    # ---- causal scale estimation from detrended history ----
    if n_hist >= 4:
        idx = np.arange(n_hist, dtype=np.float64)
        lin = np.polyfit(idx, h[:, 0], 1)
        resid_h = h[:, 0] - np.polyval(lin, idx)
    else:
        resid_h = h[:, 0] - h[:, 0].mean()
    sigma = float(np.std(resid_h)) + 1e-6
    level0 = float(np.mean(h[:, 0]))

    # ---- calibrate seasonal amplitude to hit real ac_p1 ≈ 0.887 ----
    # For a sinusoid with amplitude A, ac_p1 = 1 (pure periodicity) - to get
    # realistic 0.887 we mix periodic + AR(1) residual so ac1 ~ 0.86.
    # Allocate variance: seasonal ~ 0.62, slow level ~ 0.28, AR(1) ~ 0.10.
    var_seas = (0.62 * sigma) ** 2
    var_slow = (0.28 * sigma) ** 2
    var_resid = (0.10 * sigma) ** 2

    # ---- seasonal: multi-harmonic with decay tuned to ac_p1_half ≈ -0.54 ----
    # A cosine at p1 has ac at half-lag = cos(pi) = -1; mixing harmonics
    # with decay d gives ac_half ≈ -d. Target d ≈ 0.54.
    base_amp = math.sqrt(2.0 * var_seas)
    seas = _harmonic_seasonal(
        rng, n_syn, win_len, c_dim, max(2, int(p1)), max(2, int(p2)),
        base_amp, 0.54, n_harm_p1=3, n_harm_p2=2,
    )

    # ---- slow integrated-AR(1) level (random-walk-like drift) ----
    slow = _integrated_ar1(
        rng, n_syn, win_len, c_dim,
        phi=0.85, sigma=math.sqrt(var_slow) * math.sqrt(1.0 - 0.85 ** 2),
    )
    # center slow component per-window so no net bias
    slow = slow - slow.mean(axis=1, keepdims=True)

    # ---- short-memory AR(1) residual ----
    resid = _ar1_vec(
        rng, n_syn, win_len, c_dim,
        phi=0.86, sigma=math.sqrt(var_resid) * math.sqrt(1.0 - 0.86 ** 2),
    )

    # ---- compose single continuous trajectory ----
    base = level0 + seas + slow + resid

    # small per-window amplitude jitter (multiplicative on deviations)
    scale_j = rng.uniform(0.92, 1.08, size=(n_syn, 1, c_dim))
    base = level0 + (base - level0) * scale_j

    out = base.astype(np.float32)
    out = np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
    if not np.all(np.isfinite(out)) or float(out.std()) <= 1e-4:
        out = (out + rng.normal(0.0, 0.1, size=out.shape)).astype(np.float32)
    return out
