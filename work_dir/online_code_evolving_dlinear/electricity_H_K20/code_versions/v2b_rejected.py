import math
import numpy as np


def _fit_seasonal_amps(x, periods, n_harm):
    """Least-squares fit of sinusoid amplitudes at given periods (vectorized over periods)."""
    n = x.shape[0]
    t = np.arange(n, dtype=np.float64)
    cols = [np.ones(n)]
    for p in periods:
        if p is None or p < 2:
            continue
        for h in range(1, n_harm + 1):
            w = 2.0 * np.pi * h / float(p)
            cols.append(np.cos(w * t))
            cols.append(np.sin(w * t))
    A = np.stack(cols, axis=1)
    coef, *_ = np.linalg.lstsq(A, x, rcond=None)
    return coef, A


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

    # ---- per-channel statistics from history ----
    # detrended residual after removing a linear trend (level + slope)
    t_hist = np.arange(n_hist, dtype=np.float64)
    A_lin = np.stack([t_hist, np.ones(n_hist)], axis=1)

    # seasonal periods to model: p1, p2, and a small set of harmonics handled via n_harm
    periods = []
    if p1 is not None and p1 >= 2:
        periods.append(int(p1))
    if p2 is not None and p2 >= 2 and p2 != p1:
        periods.append(int(p2))
    n_harm = 3  # fundamental + 2 harmonics per period (captures half-period anti-corr)

    # ---- precompute per-channel model params ----
    lin_coef = np.zeros((c_dim, 2))
    seas_coef = np.zeros((c_dim, 1 + 2 * n_harm * len(periods)))
    resid_std = np.zeros(c_dim)
    level_mean = np.zeros(c_dim)
    slope_mean = np.zeros(c_dim)
    slow_std = np.zeros(c_dim)

    for c in range(c_dim):
        x = history_norm[:, c].astype(np.float64)
        # linear trend
        lc, *_ = np.linalg.lstsq(A_lin, x, rcond=None)
        lin_coef[c] = lc
        level_mean[c] = lc[1]
        slope_mean[c] = lc[0]
        # seasonal fit on detrended
        detrend = x - A_lin @ lc
        sc, A_seas = _fit_seasonal_amps(detrend, periods, n_harm)
        seas_coef[c] = sc
        resid = detrend - A_seas @ sc
        resid_std[c] = float(np.std(resid)) + 1e-3
        # slow variation scale: std of a moving-average of residual (smooth component)
        k = max(3, min(n_hist, (p2 if p2 and p2 >= 2 else 24)))
        ma = np.convolve(resid, np.ones(k) / k, mode="same")
        slow_std[c] = float(np.std(ma)) + 1e-3

    # ---- build synthetic windows ----
    t = np.arange(win_len, dtype=np.float64)
    syn = np.zeros((n_syn, win_len, c_dim), dtype=np.float64)

    # seasonal basis over the window (same construction as fit)
    seas_cols = [np.ones(win_len)]
    for p in periods:
        for h in range(1, n_harm + 1):
            w = 2.0 * np.pi * h / float(p)
            seas_cols.append(np.cos(w * t))
            seas_cols.append(np.sin(w * t))
    A_seas_win = np.stack(seas_cols, axis=1)  # (win_len, n_basis)

    # random-walk baseline: cumulative sum of small Gaussian steps, then smoothed
    # to keep it slowly varying (low-frequency). Vectorized across n_syn.
    # We use a small number of random low-frequency sinusoids for the baseline
    # (smooth by construction, no boundary jumps, translation-equivariant).
    n_slow = 3
    slow_phases = rng.uniform(0.0, 2.0 * np.pi, size=(n_syn, c_dim, n_slow))
    slow_freqs = rng.uniform(0.5, 2.5, size=(n_syn, c_dim, n_slow)) / max(win_len, 1)
    slow_amps = rng.normal(0.0, 1.0, size=(n_syn, c_dim, n_slow))

    for c in range(c_dim):
        # --- baseline: level + slope*t + slow sinusoids ---
        base = np.zeros((n_syn, win_len), dtype=np.float64)
        # anchor at the center of the window so x and y share the same level
        anchor = level_mean[c] + rng.normal(0.0, slow_std[c] * 0.5, size=n_syn)
        slope = slope_mean[c] + rng.normal(0.0, abs(slope_mean[c]) * 0.3 + slow_std[c] / max(win_len, 1) * 0.5, size=n_syn)
        base += anchor[:, None] + slope[:, None] * (t[None, :] - win_len / 2.0)
        for j in range(n_slow):
            amp = slow_amps[:, c, j] * slow_std[c] * 0.6
            base += amp[:, None] * np.sin(
                2.0 * np.pi * slow_freqs[:, c, j, None] * t[None, :] + slow_phases[:, c, j, None]
            )

        # --- seasonal: coherent harmonics with amplitude jitter + phase drift ---
        # base amplitudes from fit; add multiplicative jitter and small phase drift
        sc = seas_coef[c]  # (n_basis,)
        # coefficient vector per window: sc[None,:] * (1 + jitter) for cos/sin pairs
        # keep DC (index 0) fixed at 0 (level handled by baseline)
        coef = np.tile(sc[None, :], (n_syn, 1))
        # jitter amplitudes (skip DC)
        amp_jitter = rng.normal(0.0, 0.15, size=(n_syn, coef.shape[1]))
        amp_jitter[:, 0] = 0.0
        coef = coef * (1.0 + amp_jitter)
        # phase drift: rotate cos/sin pairs by a small random phase
        # group into (cos, sin) pairs after DC
        n_pairs = (coef.shape[1] - 1) // 2
        for k in range(n_pairs):
            dphi = rng.normal(0.0, 0.08, size=n_syn)
            ci = 1 + 2 * k
            si = 2 + 2 * k
            c0 = coef[:, ci].copy()
            s0 = coef[:, si].copy()
            coef[:, ci] = c0 * np.cos(dphi) - s0 * np.sin(dphi)
            coef[:, si] = c0 * np.sin(dphi) + s0 * np.cos(dphi)
        seas = coef @ A_seas_win.T  # (n_syn, win_len)

        # --- residual: smooth AR(1)-like noise (low-pass) ---
        noise = rng.normal(0.0, 1.0, size=(n_syn, win_len))
        # exponential smoothing along time (vectorized loop over win_len only)
        alpha = 0.15
        smooth = np.empty_like(noise)
        smooth[:, 0] = noise[:, 0]
        for tt in range(1, win_len):
            smooth[:, tt] = alpha * noise[:, tt] + (1.0 - alpha) * smooth[:, tt - 1]
        # normalize smoothed variance to resid_std
        sstd = np.std(smooth, axis=1, keepdims=True) + 1e-6
        resid = smooth / sstd * resid_std[c] * 0.7

        syn[:, :, c] = base + seas + resid

    # ---- guards ----
    syn = np.nan_to_num(syn, nan=0.0, posinf=0.0, neginf=0.0)
    per_win_std = np.std(syn, axis=1, keepdims=True)
    if np.any(per_win_std < 1e-4):
        syn = syn + rng.normal(0.0, 1e-3, size=syn.shape)

    return syn.astype(np.float32)
