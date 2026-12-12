import math
import numpy as np


def _estimate_seasonal_template(x, p1, p2, n_harm=3):
    """Least-squares fit of sinusoids at p1, p2 and harmonics -> (amp, phase) pairs.
    Returns list of (period, amplitude, phase) tuples plus residual series."""
    n = x.shape[0]
    t = np.arange(n, dtype=np.float64)
    periods = []
    for base in (p1, p2):
        if base is None or base <= 1:
            continue
        for h in range(1, n_harm + 1):
            per = base / h
            if per >= 2.0 and per <= n / 2.0:
                periods.append(per)
    if not periods:
        return [], x - np.mean(x)
    cols = [np.ones(n)]
    for per in periods:
        w = 2.0 * np.pi / per
        cols.append(np.sin(w * t))
        cols.append(np.cos(w * t))
    A = np.stack(cols, axis=1)
    coef, *_ = np.linalg.lstsq(A, x, rcond=None)
    fit = A @ coef
    resid = x - fit
    # convert sin/cos coefficients to (amp, phase) so we can resample phases
    comps = []
    for i, per in enumerate(periods):
        s = coef[1 + 2 * i]
        c = coef[2 + 2 * i]
        amp = math.hypot(s, c)
        phase = math.atan2(c, s)  # sin(wt+phase) form: s*sin + c*cos = amp*sin(wt+phase)
        comps.append((per, amp, phase))
    return comps, resid


def _fit_ar1(resid):
    """Estimate AR(1) coefficient and innovation std from residual."""
    r = resid.astype(np.float64)
    r = r - np.mean(r)
    if r.shape[0] < 3:
        return 0.0, float(np.std(r) + 1e-6)
    num = float(np.dot(r[1:], r[:-1]))
    den = float(np.dot(r[:-1], r[:-1]) + 1e-9)
    phi = num / den
    phi = float(np.clip(phi, -0.98, 0.98))
    innov = r[1:] - phi * r[:-1]
    sigma = float(np.std(innov) + 1e-6)
    return phi, sigma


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

    out = np.zeros((n_syn, win_len, c_dim), dtype=np.float64)

    for c in range(c_dim):
        x = history_norm[:, c].astype(np.float64)
        level_mean = float(np.mean(x))
        level_std = float(np.std(x) + 1e-6)

        # --- 1) Phase-locked seasonal template from history ---
        comps, resid = _estimate_seasonal_template(x, p1, p2, n_harm=3)

        # --- 2) Smooth baseline: slow AR(1) integrated into a level ---
        # Detrended slow component = moving-average of history minus mean
        k = max(3, min(n_hist, p2 if p2 and p2 > 0 else 24))
        ma = np.convolve(x, np.ones(k) / k, mode="same")
        slow = ma - level_mean
        # AR(1) on slow component
        phi_s, sig_s = _fit_ar1(slow)
        phi_s = float(np.clip(phi_s, 0.5, 0.98))  # keep it smooth
        slow_std = float(np.std(slow) + 1e-6)

        # --- 3) Short-memory residual AR(1) ---
        phi_r, sig_r = _fit_ar1(resid)
        phi_r = float(np.clip(phi_r, -0.95, 0.95))

        # --- 4) Seasonal phase jitter: small random phase offsets per harmonic
        #         (preserves coherent multi-harmonic structure but adds diversity)
        phase_jit_scale = 0.15  # radians std
        # absolute phase reference: align window start to a random phase in [0, p1)
        # so windows span arbitrary seasonal phases (test-time requirement)
        phase0 = rng.uniform(0.0, 2.0 * np.pi, size=n_syn)

        # Build seasonal component: (n_syn, win_len)
        seas = np.zeros((n_syn, win_len), dtype=np.float64)
        for (per, amp, phase) in comps:
            w = 2.0 * np.pi / per
            # per-harmonic phase jitter (shared across window)
            jit = rng.normal(0.0, phase_jit_scale, size=n_syn)
            ph = phase + jit
            seas += amp * np.sin(w * t[None, :] + ph[:, None])

        # --- 5) Baseline: random initial level + AR(1) driven slow process ---
        # Draw initial slow value from observed slow distribution
        s0 = rng.normal(0.0, slow_std, size=n_syn)
        slow_path = np.empty((n_syn, win_len), dtype=np.float64)
        slow_path[:, 0] = s0
        # vectorized AR(1) recursion over win_len (short loop over time, fine)
        innov_s = rng.normal(0.0, sig_s, size=(n_syn, win_len))
        for tt in range(1, win_len):
            slow_path[:, tt] = phi_s * slow_path[:, tt - 1] + innov_s[:, tt]

        # --- 6) Residual AR(1) with random initial condition ---
        r0 = rng.normal(0.0, float(np.std(resid) + 1e-6), size=n_syn)
        res_path = np.empty((n_syn, win_len), dtype=np.float64)
        res_path[:, 0] = r0
        innov_r = rng.normal(0.0, sig_r, size=(n_syn, win_len))
        for tt in range(1, win_len):
            res_path[:, tt] = phi_r * res_path[:, tt - 1] + innov_r[:, tt]

        # --- 7) Random constant offset around observed level (translation-equivariant) ---
        offset = level_mean + rng.normal(0.0, 0.25 * level_std, size=n_syn)

        # --- 8) Compose ---
        win = seas + slow_path + res_path + offset[:, None]
        out[:, :, c] = win

    # --- 9) Finite + non-degenerate guards ---
    out = np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
    per_win_std = np.std(out, axis=1, keepdims=True)
    if np.any(per_win_std < 1e-4):
        out = out + rng.normal(0.0, 1e-3, size=out.shape)

    return out.astype(np.float32)
