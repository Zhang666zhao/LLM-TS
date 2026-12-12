import math
import numpy as np


def _fit_seasonal_template(x, p1, p2):
    """Estimate phase-locked harmonic amplitudes/phases for periods p1, p2 and harmonics."""
    n = x.shape[0]
    t = np.arange(n, dtype=np.float64)
    # detrend
    A = np.vstack([t, np.ones_like(t)]).T
    coef, *_ = np.linalg.lstsq(A, x, rcond=None)
    resid = x - A @ coef

    comps = []
    periods = []
    for p in (p1, p2):
        if p and p >= 2:
            for k in range(1, 4):
                per = p / k
                if per >= 2.0:
                    periods.append(per)
    # dedupe near-duplicate periods
    periods = sorted(set(round(p, 6) for p in periods))
    for per in periods:
        w = 2.0 * np.pi / per
        c = np.cos(w * t)
        s = np.sin(w * t)
        M = np.vstack([c, s]).T
        # least squares fit of amplitude
        amp, *_ = np.linalg.lstsq(M, resid, rcond=None)
        comps.append((w, amp[0], amp[1]))
    return comps, coef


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

    syn = np.zeros((n_syn, win_len, c_dim), dtype=np.float64)

    for c in range(c_dim):
        x = history_norm[:, c].astype(np.float64)
        level_mean = float(np.mean(x))
        level_std = float(np.std(x)) + 1e-6

        # --- seasonal template (phase-locked) ---
        comps, lin = _fit_seasonal_template(x, p1, p2)
        season = np.zeros(win_len, dtype=np.float64)
        for w, a, b in comps:
            season += a * np.cos(w * t) + b * np.sin(w * t)
        season_std = float(np.std(season)) + 1e-6

        # --- residual after removing seasonal + linear trend ---
        tt = np.arange(n_hist, dtype=np.float64)
        season_hist = np.zeros(n_hist, dtype=np.float64)
        for w, a, b in comps:
            season_hist += a * np.cos(w * tt) + b * np.sin(w * tt)
        resid = x - season_hist - (lin[0] * tt + lin[1])
        resid_std = float(np.std(resid)) + 1e-6

        # AR(1) coefficient from residual
        if n_hist > 2:
            r0 = float(np.dot(resid, resid))
            r1 = float(np.dot(resid[:-1], resid[1:]))
            phi = max(0.0, min(0.98, r1 / (r0 + 1e-9)))
        else:
            phi = 0.5

        # --- per-window phase jitter (small) to diversify but keep coherence ---
        # random phase offset per window applied to seasonal (translation-equivariant)
        phase_off = rng.uniform(0.0, 2.0 * np.pi, size=n_syn)
        # random amplitude scaling per window
        amp_scale = rng.normal(1.0, 0.15, size=n_syn)
        amp_scale = np.clip(amp_scale, 0.4, 1.8)

        # build seasonal per window: sum harmonics with shared phase offset
        season_w = np.zeros((n_syn, win_len), dtype=np.float64)
        for w, a, b in comps:
            # rotate (a,b) by phase_off
            ca = a * np.cos(phase_off) - b * np.sin(phase_off)
            cb = a * np.sin(phase_off) + b * np.cos(phase_off)
            season_w += (ca[:, None] * np.cos(w * t)[None, :]
                         + cb[:, None] * np.sin(w * t)[None, :])
        season_w *= amp_scale[:, None]

        # --- smooth baseline: AR(1)-driven random walk with mean reversion ---
        # generate AR(1) innovations then integrate lightly for slow drift
        base = np.zeros((n_syn, win_len), dtype=np.float64)
        # slow component: OU-like with long correlation
        slow_phi = 0.995
        slow_std = level_std * 0.15
        eps = rng.normal(0.0, slow_std * math.sqrt(1.0 - slow_phi ** 2),
                         size=(n_syn, win_len))
        # vectorized AR(1) via scipy-free recursion (loop over win_len is fine)
        s = np.zeros((n_syn,), dtype=np.float64)
        for i in range(win_len):
            s = slow_phi * s + eps[:, i]
            base[:, i] = s

        # --- short-memory residual AR(1) ---
        res_std = resid_std * 0.6
        eps2 = rng.normal(0.0, res_std * math.sqrt(1.0 - phi ** 2),
                          size=(n_syn, win_len))
        r = np.zeros((n_syn,), dtype=np.float64)
        noise = np.empty((n_syn, win_len), dtype=np.float64)
        for i in range(win_len):
            r = phi * r + eps2[:, i]
            noise[:, i] = r

        # --- random constant offset (translation-equivariant) ---
        offset = level_mean + rng.normal(0.0, level_std * 0.1, size=n_syn)

        syn[:, :, c] = season_w + base + noise + offset[:, None]

    syn = np.nan_to_num(syn, nan=0.0, posinf=0.0, neginf=0.0)
    per_win_std = np.std(syn, axis=1, keepdims=True)
    if np.any(per_win_std < 1e-4):
        syn = syn + rng.normal(0.0, 1e-3, size=syn.shape)

    return syn.astype(np.float32)
