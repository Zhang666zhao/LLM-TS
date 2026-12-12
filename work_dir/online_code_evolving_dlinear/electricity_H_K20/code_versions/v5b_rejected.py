import math
import numpy as np


def _estimate_harmonics(x, period, n_harm, t):
    """Least-squares fit of sinusoids at k/period for k=1..n_harm. Returns (amps, phases)."""
    n = x.shape[0]
    period = max(int(round(period)), 2)
    amps = np.zeros(n_harm)
    phases = np.zeros(n_harm)
    cols = []
    for k in range(1, n_harm + 1):
        w = 2.0 * np.pi * k / period
        cols.append(np.cos(w * t))
        cols.append(np.sin(w * t))
    A = np.stack(cols, axis=1)  # (n, 2*n_harm)
    # ridge for stability
    AtA = A.T @ A + 1e-6 * np.eye(A.shape[1])
    coef = np.linalg.solve(AtA, A.T @ x)
    for k in range(n_harm):
        c = coef[2 * k]
        s = coef[2 * k + 1]
        amps[k] = math.hypot(c, s)
        phases[k] = math.atan2(-s, c)  # so that amp*cos(w*t + phase)
    return amps, phases


def _smooth_ar1(rng, n_syn, win_len, phi, sigma):
    """Vectorized AR(1) over time for n_syn independent series. Returns (n_syn, win_len)."""
    eps = rng.normal(0.0, sigma, size=(n_syn, win_len))
    out = np.empty_like(eps)
    out[:, 0] = eps[:, 0] / max(1.0 - phi * phi, 1e-6) ** 0.5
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

    p1 = max(int(round(p1)), 2)
    p2 = max(int(round(p2)), 2)

    out = np.zeros((n_syn, win_len, c_dim), dtype=np.float64)

    for c in range(c_dim):
        x = history_norm[:, c].astype(np.float64)
        level_mean = float(np.mean(x))
        level_std = float(np.std(x)) + 1e-6

        # --- 1) Coherent seasonal template: fundamentals p1, p2 with harmonics ---
        # Use up to 3 harmonics per fundamental (enough to capture sharp anti-corr).
        n_h1 = min(3, max(1, p1 // 4))
        n_h2 = min(3, max(1, p2 // 8))
        a1, ph1 = _estimate_harmonics(x, p1, n_h1, t_hist)
        a2, ph2 = _estimate_harmonics(x, p2, n_h2, t_hist)

        # Randomize the *global* phase of each window (translation-equivariance in time),
        # but keep the harmonic ratios/phases locked within each fundamental so half-period
        # anti-correlation is preserved.
        base_phase1 = rng.uniform(0.0, 2.0 * np.pi, size=n_syn)
        base_phase2 = rng.uniform(0.0, 2.0 * np.pi, size=n_syn)

        # amplitude jitter per window (varying amplitudes requirement)
        amp_scale = rng.uniform(0.7, 1.3, size=n_syn)

        seas = np.zeros((n_syn, win_len), dtype=np.float64)
        for k in range(n_h1):
            w = 2.0 * np.pi * (k + 1) / p1
            seas += (a1[k] * amp_scale)[:, None] * np.cos(
                w * t_win[None, :] + (ph1[k] + base_phase1)[:, None]
            )
        for k in range(n_h2):
            w = 2.0 * np.pi * (k + 1) / p2
            seas += (a2[k] * amp_scale)[:, None] * np.cos(
                w * t_win[None, :] + (ph2[k] + base_phase2)[:, None]
            )

        # --- 2) Smooth slow baseline: AR(1) with long correlation (phi ~ 0.9) ---
        # Estimate slow-variation scale from moving-average residual.
        k_ma = max(3, min(n_hist, p2))
        ma = np.convolve(x, np.ones(k_ma) / k_ma, mode="same")
        slow_std = float(np.std(x - ma)) + 1e-6
        phi_slow = 0.92
        slow = _smooth_ar1(rng, n_syn, win_len, phi_slow, slow_std * (1.0 - phi_slow ** 2) ** 0.5)

        # --- 3) Short-memory residual: AR(1) with phi ~ 0.5, small amplitude ---
        resid_std = 0.15 * level_std
        phi_fast = 0.5
        fast = _smooth_ar1(rng, n_syn, win_len, phi_fast, resid_std * (1.0 - phi_fast ** 2) ** 0.5)

        # --- 4) Random constant offset (translation-equivariant across windows) ---
        offset = level_mean + rng.normal(0.0, 0.3 * level_std, size=n_syn)

        out[:, :, c] = seas + slow + fast + offset[:, None]

    # --- 5) Finite / non-degenerate guards ---
    out = np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
    per_win_std = np.std(out, axis=1, keepdims=True)
    bad = per_win_std < 1e-4
    if np.any(bad):
        out = out + rng.normal(0.0, 1e-3, size=out.shape)

    return out.astype(np.float32)
