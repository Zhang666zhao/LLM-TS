import math
import numpy as np


def _harmonic_template(x, periods, n_harm, t_len):
    """Estimate a phase-locked multi-harmonic seasonal template from history."""
    n = x.shape[0]
    t = np.arange(n, dtype=np.float64)
    # remove linear trend + mean for stable harmonic fit
    A = np.vstack([t, np.ones_like(t)]).T
    coef, *_ = np.linalg.lstsq(A, x, rcond=None)
    resid = x - A @ coef
    comps = []
    for p in periods:
        if p <= 1:
            continue
        for h in range(1, n_harm + 1):
            per = p / h
            if per < 2.0:
                continue
            w = 2.0 * np.pi / per
            c = np.cos(w * t)
            s = np.sin(w * t)
            # least-squares projection onto (cos, sin)
            denom = float(np.dot(c, c) + np.dot(s, s)) + 1e-12
            a = float(np.dot(resid, c) / denom)
            b = float(np.dot(resid, s) / denom)
            comps.append((w, a, b))
    return comps


def _eval_template(comps, t, n_syn, rng, phase_jitter):
    """Evaluate harmonic template at times t (1D) for n_syn windows with small phase jitter."""
    out = np.zeros((n_syn, t.shape[0]), dtype=np.float64)
    for (w, a, b) in comps:
        # small per-window phase jitter preserves shape but adds diversity
        ph = rng.normal(0.0, phase_jitter, size=n_syn)
        amp = math.hypot(a, b)
        base_ph = math.atan2(b, a)
        out += amp * np.cos(w * t[None, :] + base_ph + ph[:, None])
    return out


def _ar1_smooth(rng, n_syn, t_len, phi, sigma):
    """Vectorized AR(1) process across n_syn (short loop over time)."""
    e = rng.normal(0.0, sigma, size=(n_syn, t_len))
    out = np.empty_like(e)
    out[:, 0] = e[:, 0]
    for tt in range(1, t_len):
        out[:, tt] = phi * out[:, tt - 1] + e[:, tt]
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

    periods = [p for p in (p1, p2) if p and p > 1]
    if not periods:
        periods = [24]

    syn = np.zeros((n_syn, win_len, c_dim), dtype=np.float64)

    for c in range(c_dim):
        x = history_norm[:, c].astype(np.float64)
        level_mean = float(np.mean(x))

        # --- seasonal template (phase-locked harmonics of p1, p2) ---
        comps = _harmonic_template(x, periods, n_harm=3, t_len=win_len)
        seas = _eval_template(comps, t, n_syn, rng, phase_jitter=0.05)

        # --- slow baseline: AR(1) with long memory, variance from slow-MA residual ---
        k = max(3, min(n_hist, p2 if p2 > 0 else 24))
        ma = np.convolve(x, np.ones(k) / k, mode="same")
        slow_std = float(np.std(x - ma)) + 1e-6
        # long-memory AR(1): phi ~ 0.98 gives smooth slow drift
        phi_slow = 0.98
        sigma_slow = slow_std * math.sqrt(max(1e-6, 1.0 - phi_slow ** 2))
        slow = _ar1_smooth(rng, n_syn, win_len, phi_slow, sigma_slow)

        # --- short-memory residual: AR(1) matching real ac1 ---
        # estimate ac1 of detrended history
        A = np.vstack([np.arange(n_hist, dtype=np.float64),
                       np.ones(n_hist)]).T
        coef, *_ = np.linalg.lstsq(A, x, rcond=None)
        resid = x - A @ coef
        if resid.shape[0] > 1 and np.std(resid) > 1e-8:
            ac1 = float(np.corrcoef(resid[:-1], resid[1:])[0, 1])
        else:
            ac1 = 0.8
        ac1 = float(np.clip(ac1, 0.0, 0.97))
        resid_std = float(np.std(resid)) + 1e-6
        sigma_fast = resid_std * math.sqrt(max(1e-6, 1.0 - ac1 ** 2))
        fast = _ar1_smooth(rng, n_syn, win_len, ac1, sigma_fast)

        # --- random level offset (translation-equivariant) ---
        offset = level_mean + rng.normal(0.0, slow_std * 0.5, size=n_syn)

        syn[:, :, c] = seas + slow + fast + offset[:, None]

    syn = np.nan_to_num(syn, nan=0.0, posinf=0.0, neginf=0.0)
    per_win_std = np.std(syn, axis=1, keepdims=True)
    if np.any(per_win_std < 1e-4):
        syn = syn + rng.normal(0.0, 1e-3, size=syn.shape)

    return syn.astype(np.float32)
