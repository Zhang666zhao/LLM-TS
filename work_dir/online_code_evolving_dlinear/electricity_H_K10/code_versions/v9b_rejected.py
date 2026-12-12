import math
import numpy as np


def _ar1(rng, n, n_syn, c, phi):
    """Vectorized AR(1) along time, unit-variance per window/channel."""
    eps = rng.normal(0.0, 1.0, size=(n_syn, n, c))
    out = np.empty_like(eps)
    prev = rng.normal(0.0, 1.0, size=(n_syn, 1, c))
    s = math.sqrt(max(1e-6, 1.0 - phi * phi))
    for i in range(n):
        prev = phi * prev + s * eps[:, i:i + 1, :]
        out[:, i:i + 1, :] = prev
    sd = out.std(axis=1, keepdims=True) + 1e-8
    return out / sd


def _integrated_ar1(rng, n, n_syn, c, phi):
    """Slow stochastic level: cumulative sum of a low-pass AR(1), then demeaned."""
    ar = _ar1(rng, n, n_syn, c, phi)
    lvl = np.cumsum(ar, axis=1)
    # detrend linearly per window/channel to remove drift
    t = np.arange(n, dtype=np.float64)[None, :, None]
    tm = t.mean()
    tc = t - tm
    denom = float(np.sum((tc[:, :, 0] ** 2))) + 1e-9
    slope = np.sum(lvl * tc, axis=1, keepdims=True) / denom
    lvl = lvl - slope * tc
    sd = lvl.std(axis=1, keepdims=True) + 1e-8
    return lvl / sd


def _spectral_seasonal(rng, n, n_syn, c, p1, p2, amps, freqs):
    """Sum of phase-randomized sinusoids at causal spectral peaks."""
    t = np.arange(n, dtype=np.float64)[None, :, None]
    out = np.zeros((n_syn, n, c), dtype=np.float64)
    nf = len(freqs)
    if nf == 0:
        return out
    for k in range(nf):
        f = freqs[k]
        a = amps[k]
        ph = rng.uniform(0.0, 2.0 * math.pi, size=(n_syn, 1, c))
        aj = a * rng.uniform(0.85, 1.15, size=(n_syn, 1, c))
        out += aj * np.sin(2.0 * math.pi * f * t + ph)
    sd = out.std(axis=1, keepdims=True) + 1e-8
    return out / sd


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

    h = history_norm.astype(np.float64)

    # ---- causal detrending & scale estimate ----
    idx = np.arange(n_hist, dtype=np.float64)
    if n_hist >= 4:
        A = np.stack([idx, np.ones_like(idx)], axis=1)
        coef, *_ = np.linalg.lstsq(A, h, rcond=None)
        resid_h = h - A @ coef
    else:
        resid_h = h - h.mean(axis=0, keepdims=True)
    sigma = float(np.std(resid_h)) + 1e-6
    level0 = float(np.mean(h))

    # ---- causal periodogram on detrended history (channel 0) ----
    r0 = resid_h[:, 0]
    n = r0.shape[0]
    r0 = r0 - r0.mean()
    win = np.hanning(n) if n > 8 else np.ones(n)
    spec = np.abs(np.fft.rfft(r0 * win)) ** 2
    freqs_bin = np.fft.rfftfreq(n, d=1.0)
    # candidate frequencies: harmonics of p1, p2 and their combination
    cand = []
    for hk in range(1, 4):
        cand.append((hk / float(p1), 1.0 / hk))
    for hk in range(1, 3):
        cand.append((hk / float(p2), 1.0 / (hk + 1)))
    # pick frequencies, amplitude from periodogram magnitude near that freq
    freqs = []
    amps = []
    for f, wgt in cand:
        if f <= 0 or f >= 0.5:
            continue
        # nearest bin
        b = int(np.argmin(np.abs(freqs_bin - f)))
        mag = math.sqrt(max(0.0, spec[b])) / max(1.0, n * 0.5)
        freqs.append(f)
        amps.append(wgt * mag)
    if len(freqs) == 0:
        freqs = [1.0 / max(2, p1)]
        amps = [1.0]
    freqs = np.asarray(freqs)
    amps = np.asarray(amps, dtype=np.float64)
    # normalize amps to unit-ish scale
    amps = amps / (np.sum(amps) + 1e-8)

    # ---- per-window parameters ----
    # seasonal amplitude (dominant component)
    a_seas = rng.uniform(0.55, 0.95, size=(n_syn, 1, c_dim)) * sigma
    # slow level amplitude
    a_slow = rng.uniform(0.15, 0.35, size=(n_syn, 1, c_dim)) * sigma
    # short residual amplitude
    a_res = rng.uniform(0.10, 0.22, size=(n_syn, 1, c_dim)) * sigma

    # per-window offset (zero-mean across batch)
    lvl = rng.normal(0.0, 0.30 * sigma, size=(n_syn, 1, c_dim))
    lvl = lvl - lvl.mean(axis=0, keepdims=True)

    # ---- seasonal (spectral) ----
    seas = _spectral_seasonal(rng, win_len, n_syn, c_dim, p1, p2, amps, freqs)

    # ---- slow integrated level ----
    slow = _integrated_ar1(rng, win_len, n_syn, c_dim, phi=0.92)

    # ---- short AR(1) residual ----
    res = _ar1(rng, win_len, n_syn, c_dim, phi=0.55)

    # ---- compose one continuous trajectory ----
    base = (
        level0
        + lvl
        + a_seas * seas
        + a_slow * slow
        + a_res * res
    )

    # per-window global scale jitter
    scale_j = rng.uniform(0.92, 1.08, size=(n_syn, 1, c_dim))
    base = base * scale_j

    out = base.astype(np.float32)
    out = np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
    if (not np.all(np.isfinite(out)) or float(out.std()) <= 1e-4
            or not np.all(np.isfinite(out))):
        out = (out + rng.normal(0.0, 0.1, size=out.shape)).astype(np.float32)
    return out
