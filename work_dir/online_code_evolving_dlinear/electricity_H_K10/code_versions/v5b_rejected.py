import math
import numpy as np


def _periodogram_shape(x, n_freq):
    """Normalized power-spectrum envelope of detrended signal, length n_freq."""
    n = x.shape[0]
    if n < 8:
        return np.ones(n_freq, dtype=np.float64) / n_freq
    idx = np.arange(n)
    lin = np.polyfit(idx, x, 1)
    r = x - np.polyval(lin, idx)
    # window to reduce leakage
    w = 0.5 - 0.5 * np.cos(2.0 * math.pi * idx / max(1, n - 1))
    r = r * w
    spec = np.abs(np.fft.rfft(r)) ** 2
    spec = spec[1:]  # drop DC
    if spec.size == 0:
        return np.ones(n_freq, dtype=np.float64) / n_freq
    # resample to n_freq bins by cumulative interpolation
    src = np.linspace(0.0, 1.0, spec.size)
    dst = np.linspace(0.0, 1.0, n_freq)
    amp = np.interp(dst, src, np.sqrt(spec))
    # smooth envelope
    k = np.array([0.25, 0.5, 0.25])
    amp = np.convolve(amp, k, mode="same")
    amp = np.maximum(amp, 1e-6)
    return amp / amp.mean()


def _ar1(rng, n_syn, n, c, phi):
    eps = rng.normal(0.0, 1.0, size=(n_syn, n, c))
    out = np.empty_like(eps)
    prev = rng.normal(0.0, 1.0, size=(n_syn, 1, c))
    s = math.sqrt(max(1e-6, 1.0 - phi * phi))
    for i in range(n):
        prev = phi * prev + s * eps[:, i:i + 1, :]
        out[:, i:i + 1, :] = prev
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

    # ---- causal scale / level ----
    if n_hist >= 4:
        idx = np.arange(n_hist)
        lin = np.polyfit(idx, h[:, 0], 1)
        resid_h = h[:, 0] - np.polyval(lin, idx)
    else:
        resid_h = h[:, 0] - h[:, 0].mean()
    sigma = float(np.std(resid_h)) + 1e-6
    level0 = float(np.mean(h[:, 0]))

    # ---- spectral envelope from causal history (per channel) ----
    n_freq = min(64, max(8, win_len // 4))
    env = np.zeros((c_dim, n_freq), dtype=np.float64)
    for ch in range(c_dim):
        env[ch] = _periodogram_shape(h[:, ch], n_freq)

    # frequency bins (cycles per step), spanning 1/win_len .. 0.5
    freqs = (np.arange(n_freq) + 1) / (2.0 * n_freq)  # in (0, 0.5]

    t = np.arange(win_len, dtype=np.float64)[None, :, None]  # (1, win_len, 1)

    # ---- per-window random phases for each spectral component ----
    # shape (n_syn, n_freq, c)
    phases = rng.uniform(0.0, 2.0 * math.pi, size=(n_syn, n_freq, c_dim))

    # amplitude multiplier per component (Rayleigh-ish jitter)
    amp_jit = rng.uniform(0.6, 1.4, size=(n_syn, n_freq, c_dim))

    # ---- build seasonal via spectral sum (vectorized over n_syn) ----
    # For each (freq, channel): amp = env[ch, f] * amp_jit * sigma
    # contribution = amp * cos(2*pi*f*t + phase)
    # We need sum over freq -> shape (n_syn, win_len, c)
    # Use einsum-free broadcasting: loop over n_freq (small, <=64)
    seas = np.zeros((n_syn, win_len, c_dim), dtype=np.float64)
    two_pi = 2.0 * math.pi
    for f_i in range(n_freq):
        f = freqs[f_i]
        # (n_syn, 1, c)
        a = amp_jit[:, f_i, :] * env[None, :, f_i].T * sigma  # careful: env is (c, n_freq)
        # fix: env[ch, f_i] -> (c,) ; broadcast with amp_jit[:, f_i, :] (n_syn, c)
        a = amp_jit[:, f_i, :] * env[:, f_i][None, :] * sigma  # (n_syn, c)
        ph = phases[:, f_i, :]  # (n_syn, c)
        # cos over time: (n_syn, win_len, c)
        arg = two_pi * f * t + ph[:, None, :]
        seas += a[:, None, :] * np.cos(arg)

    # normalize seasonal to unit-ish std per window/channel
    seas_sd = seas.std(axis=1, keepdims=True) + 1e-8
    seas = seas / seas_sd * (0.55 * sigma)  # target seasonal std ~ 0.55 sigma

    # ---- slow amplitude modulation (realistic envelope drift) ----
    mod_period = rng.uniform(2.0 * max(p2, 8), 4.0 * max(p2, 8), size=(n_syn, 1, c_dim))
    mod_phase = rng.uniform(0.0, two_pi, size=(n_syn, 1, c_dim))
    mod = 1.0 + 0.12 * np.sin(two_pi * t / mod_period + mod_phase)
    seas = seas * mod

    # ---- smooth stochastic level (random walk with mean reversion) ----
    # integrate low-pass AR(1) to get a smooth trend
    phi_lvl = 0.97
    lvl_noise = _ar1(rng, n_syn, win_len, c_dim, phi_lvl)
    # cumulative smooth trend (small amplitude)
    trend_amp = 0.10 * sigma
    # use a slow sinusoid instead to avoid drift bias
    tr_period = rng.uniform(3.0 * win_len, 6.0 * win_len, size=(n_syn, 1, c_dim))
    tr_phase = rng.uniform(0.0, two_pi, size=(n_syn, 1, c_dim))
    trend = trend_amp * np.sin(two_pi * t / tr_period + tr_phase)
    # remove per-window mean so no constant offset
    trend = trend - trend.mean(axis=1, keepdims=True)

    # ---- AR(1) residual matching real ac1 ~ 0.86 ----
    phi = 0.86
    resid = _ar1(rng, n_syn, win_len, c_dim, phi) * (0.20 * sigma)

    # ---- per-window level offset (zero-mean across batch) ----
    lvl = rng.normal(0.0, 0.30 * sigma, size=(n_syn, 1, c_dim))
    lvl = lvl - lvl.mean(axis=0, keepdims=True)

    # ---- per-window scale jitter ----
    scale_j = rng.uniform(0.92, 1.08, size=(n_syn, 1, c_dim))

    base = level0 + lvl + trend + seas + resid
    base = base * scale_j

    out = base.astype(np.float32)
    out = np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
    if (not np.all(np.isfinite(out)) or float(out.std()) <= 1e-4
            or float(np.std(out[:, seq_len:, :] - out[:, :pred_len, :])) < 1e-6):
        out = (out + rng.normal(0.0, 0.1, size=out.shape)).astype(np.float32)
    return out
