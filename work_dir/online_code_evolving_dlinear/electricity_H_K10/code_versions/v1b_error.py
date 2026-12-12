import math
import numpy as np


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

    hist = history_norm.astype(np.float64)
    diffs = np.diff(hist, axis=0) if n_hist > 1 else np.zeros((1, c_dim))
    ch_std = np.std(hist, axis=0) + 1e-6
    diff_std = np.std(diffs, axis=0) + 1e-6

    # Vectorized AR(1) coefficient estimate per channel
    if n_hist > 2:
        xc = hist - hist.mean(axis=0, keepdims=True)
        num = np.sum(xc[:-1] * xc[1:], axis=0)
        den = np.sum(xc * xc, axis=0) + 1e-9
        ac1 = np.clip(num / den, 0.0, 0.95)
    else:
        ac1 = np.full(c_dim, 0.5)

    t = np.arange(win_len, dtype=np.float64)
    T = t[None, :, None]  # (1, win_len, 1)

    # Per-window random parameters (vectorized over n_syn)
    phase1 = rng.uniform(0, 2 * np.pi, size=(n_syn, c_dim))
    phase2 = rng.uniform(0, 2 * np.pi, size=(n_syn, c_dim))
    phase1b = rng.uniform(0, 2 * np.pi, size=(n_syn, c_dim))
    phase2b = rng.uniform(0, 2 * np.pi, size=(n_syn, c_dim))

    amp_scale = ch_std[None, :] * rng.lognormal(mean=0.0, sigma=0.35, size=(n_syn, c_dim))
    baseline = rng.normal(0.0, 0.6, size=(n_syn, c_dim)) * ch_std[None, :]

    a1 = amp_scale * rng.uniform(0.35, 0.65, size=(n_syn, c_dim))
    a1b = amp_scale * rng.uniform(0.10, 0.30, size=(n_syn, c_dim))
    a2 = amp_scale * rng.uniform(0.15, 0.35, size=(n_syn, c_dim))
    a2b = amp_scale * rng.uniform(0.05, 0.15, size=(n_syn, c_dim))

    phase_slow = rng.uniform(0, 2 * np.pi, size=(n_syn, c_dim))
    slow_period = rng.uniform(1.5 * win_len, 4.0 * win_len, size=(n_syn, c_dim))
    a_slow = amp_scale * rng.uniform(0.05, 0.20, size=(n_syn, c_dim))

    omega1 = 2 * np.pi / max(p1, 1)
    omega2 = 2 * np.pi / max(p2, 1)

    seasonal = (
        a1[:, None, :] * np.sin(omega1 * T + phase1[:, None, :])
        + a1b[:, None, :] * np.sin(2 * omega1 * T + phase1b[:, None, :])
        + a2[:, None, :] * np.sin(omega2 * T + phase2[:, None, :])
        + a2b[:, None, :] * np.sin(2 * omega2 * T + phase2b[:, None, :])
    )

    slow_omega = 2 * np.pi / slow_period
    trend = a_slow[:, None, :] * np.sin(slow_omega[:, None, :] * T + phase_slow[:, None, :])

    # --- Fully vectorized smooth stochastic field ---
    # Build smooth noise as a sum of a few random-phase sinusoids at
    # low frequencies (continuous across x/y boundary, no jumps).
    n_comp = 4
    freqs = rng.uniform(0.5, 3.0, size=(n_syn, c_dim, n_comp)) / win_len
    phases = rng.uniform(0, 2 * np.pi, size=(n_syn, c_dim, n_comp))
    amps = rng.uniform(0.3, 1.0, size=(n_syn, c_dim, n_comp))
    # (n_syn, c_dim, n_comp, win_len) -> sum over comps
    # Use einsum to keep it fast and memory-light
    noise = np.einsum(
        "scf,scf->scf",
        amps,
        np.sin(
            2 * np.pi * freqs[:, :, :, None] * t[None, None, None, :]
            + phases[:, :, :, None]
        ),
    ).sum(axis=2)  # (n_syn, c_dim, win_len)

    # Add a small white-noise component for realism (vectorized)
    white = rng.normal(0.0, 1.0, size=(n_syn, c_dim, win_len))
    noise = noise + 0.15 * white

    # Normalize per (n_syn, c_dim) to unit std, then scale
    noise_std = np.std(noise, axis=2, keepdims=True) + 1e-6
    noise_scale = diff_std[None, :] * rng.uniform(0.6, 1.2, size=(n_syn, c_dim))
    noise = noise / noise_std * noise_scale[:, :, None]
    noise = noise.transpose(0, 2, 1)  # (n_syn, win_len, c_dim)

    window = baseline[:, None, :] + trend + seasonal + noise

    window = np.nan_to_num(window, nan=0.0, posinf=0.0, neginf=0.0)

    wstd = np.std(window, axis=1, keepdims=True)
    if np.any(wstd < 1e-4):
        window = window + rng.normal(0.0, 0.01, size=window.shape)

    return window.astype(np.float32)
