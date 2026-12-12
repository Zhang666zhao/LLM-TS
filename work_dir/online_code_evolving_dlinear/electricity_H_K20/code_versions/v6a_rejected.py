import math
import numpy as np


def _estimate_seasonal_template(x, p1, p2, n_harm):
    """Estimate phase-locked harmonic coefficients for fundamentals p1, p2."""
    n = x.shape[0]
    t = np.arange(n, dtype=np.float64)
    # detrend
    A = np.vstack([t, np.ones_like(t)]).T
    coef, *_ = np.linalg.lstsq(A, x, rcond=None)
    resid = x - A @ coef
    comps = []
    for p in (p1, p2):
        if p is None or p < 2:
            continue
        for k in range(1, n_harm + 1):
            period = p / k
            if period < 2.0 or period > n / 2.0:
                continue
            w = 2.0 * np.pi / period
            s = np.sin(w * t)
            c = np.cos(w * t)
            # least-squares amplitude/phase
            M = np.vstack([s, c]).T
            a, *_ = np.linalg.lstsq(M, resid, rcond=None)
            comps.append((w, float(a[0]), float(a[1])))
    return comps, float(coef[0]), float(coef[1])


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
        comps, slope, intercept = _estimate_seasonal_template(x, p1, p2, n_harm=4)

        # --- seasonal component: phase-locked harmonics with per-window phase jitter ---
        seasonal = np.zeros((n_syn, win_len), dtype=np.float64)
        for (w, a_s, a_c) in comps:
            # per-window random phase offset (small) to diversify phase but keep coherence
            dphi = rng.normal(0.0, 0.15, size=n_syn)
            amp = np.sqrt(a_s * a_s + a_c * a_c)
            base_phase = math.atan2(a_c, a_s)
            # amplitude jitter around estimated amplitude
            amp_j = amp * (1.0 + rng.normal(0.0, 0.08, size=n_syn))
            ph = base_phase + dphi
            seasonal += amp_j[:, None] * np.sin(
                w * t[None, :] + ph[:, None]
            )

        # --- smooth baseline: low-frequency sinusoid mixture + random offset ---
        # estimate slow-variation scale from moving-average residual
        k = max(3, min(n_hist, p2 if p2 and p2 > 0 else 24))
        ma = np.convolve(x, np.ones(k) / k, mode="same")
        slow_std = float(np.std(x - ma)) + 1e-6
        level_mean = float(np.mean(x))

        base = np.zeros((n_syn, win_len), dtype=np.float64)
        n_comp = 2
        for j in range(n_comp):
            freq = rng.uniform(0.5, 1.5, size=n_syn) / max(win_len, 1)
            phase = rng.uniform(0.0, 2.0 * np.pi, size=n_syn)
            amp = rng.normal(0.0, slow_std * 0.4, size=n_syn)
            base += amp[:, None] * np.sin(
                2.0 * np.pi * freq[:, None] * t[None, :] + phase[:, None]
            )
        # translation-equivariant random offset around level_mean
        offset = level_mean + rng.normal(0.0, slow_std * 0.25, size=n_syn)
        base += offset[:, None]

        # --- short-memory AR(1) residual (smooth, continuous across x/y) ---
        resid_std = float(np.std(x - ma - np.mean(x - ma))) + 1e-6
        # estimate AR(1) coefficient from detrended residual
        r = x - ma
        r = r - np.mean(r)
        if r.shape[0] > 2 and np.std(r) > 1e-8:
            phi = float(np.clip(np.corrcoef(r[:-1], r[1:])[0, 1], 0.0, 0.95))
        else:
            phi = 0.5
        # generate AR(1) vectorized across n_syn
        eps = rng.normal(0.0, 1.0, size=(n_syn, win_len))
        ar = np.empty_like(eps)
        ar[:, 0] = eps[:, 0]
        innov_scale = math.sqrt(max(1.0 - phi * phi, 1e-6))
        for tt in range(1, win_len):
            ar[:, tt] = phi * ar[:, tt - 1] + innov_scale * eps[:, tt]
        ar *= resid_std * 0.6

        out[:, :, c] = seasonal + base + ar

    # finite / non-degenerate guards
    out = np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
    per_win_std = np.std(out, axis=1, keepdims=True)
    if np.any(per_win_std < 1e-4):
        out = out + rng.normal(0.0, 1e-3, size=out.shape)

    return out.astype(np.float32)
