import math
import numpy as np


def _harmonic_template(x, periods, n_harm):
    """Estimate amplitude/phase of harmonics of given periods from series x (len n)."""
    n = x.shape[0]
    t = np.arange(n, dtype=np.float64)
    comps = []
    for p in periods:
        if p is None or p < 2:
            continue
        for k in range(1, n_harm + 1):
            w = 2.0 * np.pi * k / float(p)
            c = np.cos(w * t)
            s = np.sin(w * t)
            # least squares fit of [c, s]
            A = np.vstack([c, s]).T
            coef, *_ = np.linalg.lstsq(A, x, rcond=None)
            comps.append((w, float(coef[0]), float(coef[1])))
    return comps


def _smooth_ar1(rng, n_syn, win_len, phi, sigma, c_dim):
    """Vectorized AR(1) smooth noise across n_syn windows."""
    eps = rng.normal(0.0, sigma, size=(n_syn, win_len, c_dim))
    out = np.empty_like(eps)
    out[:, 0, :] = eps[:, 0, :]
    # stationary init
    out[:, 0, :] = rng.normal(0.0, sigma / math.sqrt(max(1e-6, 1.0 - phi * phi)),
                              size=(n_syn, c_dim))
    for tt in range(1, win_len):
        out[:, tt, :] = phi * out[:, tt - 1, :] + eps[:, tt, :]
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

    # ---- per-channel statistics from history ----
    periods = [p for p in (p1, p2) if p and p >= 2]
    n_harm = 3
    syn = np.zeros((n_syn, win_len, c_dim), dtype=np.float64)

    for c in range(c_dim):
        x = history_norm[:, c].astype(np.float64)
        n = x.shape[0]
        tt = np.arange(n, dtype=np.float64)

        # remove linear trend for stable harmonic estimation
        A = np.vstack([tt, np.ones_like(tt)]).T
        coef, *_ = np.linalg.lstsq(A, x, rcond=None)
        trend = A @ coef
        resid = x - trend

        # harmonic template (phase-locked waveform)
        comps = _harmonic_template(resid, periods, n_harm)
        # residual after removing harmonics -> smooth baseline + noise
        recon = np.zeros_like(resid)
        for (w, a, b) in comps:
            recon += a * np.cos(w * tt) + b * np.sin(w * tt)
        slow = resid - recon

        # slow baseline: AR(1) with phi from autocorrelation of slow component
        if n > 2:
            s0 = slow[:-1]
            s1 = slow[1:]
            denom = float(np.dot(s0, s0)) + 1e-9
            phi = float(np.dot(s0, s1)) / denom
            phi = min(max(phi, 0.0), 0.98)
        else:
            phi = 0.9
        slow_std = float(np.std(slow)) + 1e-6
        # innovation sigma to match stationary variance
        sigma = slow_std * math.sqrt(max(1e-6, 1.0 - phi * phi))

        # ---- build seasonal component with random phase shift ----
        # random phase offset per window (translation-equivariant in time)
        phase_shift = rng.uniform(0.0, 2.0 * np.pi, size=n_syn)
        # small per-window amplitude modulation to diversify amplitude
        amp_mod = rng.normal(1.0, 0.08, size=n_syn)
        amp_mod = np.clip(amp_mod, 0.7, 1.3)

        seasonal = np.zeros((n_syn, win_len), dtype=np.float64)
        for (w, a, b) in comps:
            # a*cos(w t + phi) + b*sin(w t + phi) with per-window phase
            ph = phase_shift[:, None]
            seasonal += amp_mod[:, None] * (
                a * np.cos(w * t[None, :] + ph) + b * np.sin(w * t[None, :] + ph)
            )

        # ---- smooth baseline: AR(1) drawn fresh per window ----
        base = _smooth_ar1(rng, n_syn, win_len, phi, sigma, 1)[:, :, 0]

        # ---- random constant offset around observed level ----
        level_mean = float(np.mean(x))
        offset = level_mean + rng.normal(0.0, slow_std * 0.25, size=n_syn)

        syn[:, :, c] = seasonal + base + offset[:, None]

    # ---- tiny smooth residual jitter for realism (kept small) ----
    jitter_std = 0.01
    noise = rng.normal(0.0, 1.0, size=(n_syn, win_len, c_dim))
    smooth = np.empty_like(noise)
    smooth[:, 0, :] = noise[:, 0, :]
    alpha = 0.15
    for tt in range(1, win_len):
        smooth[:, tt, :] = alpha * noise[:, tt, :] + (1.0 - alpha) * smooth[:, tt - 1, :]
    syn = syn + jitter_std * smooth

    # ---- finite / non-degenerate guards ----
    syn = np.nan_to_num(syn, nan=0.0, posinf=0.0, neginf=0.0)
    per_win_std = np.std(syn, axis=1, keepdims=True)
    if np.any(per_win_std < 1e-4):
        syn = syn + rng.normal(0.0, 1e-3, size=syn.shape)

    return syn.astype(np.float32)
