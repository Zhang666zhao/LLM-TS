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
    t = np.arange(win_len, dtype=np.float64)[None, :, None]  # (1, L, 1)

    # ---- Estimate per-channel scale & spectral character from history ----
    h = history_norm.astype(np.float64)
    if n_hist > 5:
        k5 = np.ones(5) / 5.0
        trend = np.empty_like(h)
        for c in range(c_dim):
            trend[:, c] = np.convolve(h[:, c], k5, mode="same")
        resid = h - trend
        base_std = float(np.std(resid)) + 1e-6
    else:
        base_std = float(np.std(h)) + 1e-6

    ac1 = np.zeros(c_dim)
    for c in range(c_dim):
        x = h[:, c] - h[:, c].mean()
        v = float(np.dot(x, x)) + 1e-9
        ac1[c] = float(np.dot(x[:-1], x[1:])) / v if n_hist > 2 else 0.7
    ac1 = np.clip(ac1, 0.3, 0.98)

    # ---- Per-window random parameters (i.i.d. across n_syn) ----
    level = rng.normal(0.0, 1.0, size=(n_syn, 1, c_dim)) * base_std * 1.5
    slope = rng.normal(0.0, 1.0, size=(n_syn, 1, c_dim)) * base_std * 0.02

    amp1 = np.abs(rng.normal(0.0, 1.0, size=(n_syn, 1, c_dim))) * base_std * 1.0
    amp2 = np.abs(rng.normal(0.0, 1.0, size=(n_syn, 1, c_dim))) * base_std * 0.6
    amp3 = np.abs(rng.normal(0.0, 1.0, size=(n_syn, 1, c_dim))) * base_std * 0.3

    ph1 = rng.uniform(0.0, 2.0 * math.pi, size=(n_syn, 1, c_dim))
    ph2 = rng.uniform(0.0, 2.0 * math.pi, size=(n_syn, 1, c_dim))
    ph3 = rng.uniform(0.0, 2.0 * math.pi, size=(n_syn, 1, c_dim))
    ph1b = rng.uniform(0.0, 2.0 * math.pi, size=(n_syn, 1, c_dim))
    ph2b = rng.uniform(0.0, 2.0 * math.pi, size=(n_syn, 1, c_dim))

    # Effective periods (jittered per window/channel)
    P1 = np.maximum(2.0, float(p1) * (1.0 + rng.normal(0.0, 0.03, size=(n_syn, 1, c_dim))))
    P2 = np.maximum(3.0, float(p2) * (1.0 + rng.normal(0.0, 0.03, size=(n_syn, 1, c_dim))))

    two_pi = 2.0 * math.pi
    seasonal = (
        amp1 * np.sin(two_pi * t / P1 + ph1)
        + amp1 * 0.5 * np.sin(two_pi * 2.0 * t / P1 + ph1b)
        + amp2 * np.sin(two_pi * t / P2 + ph2)
        + amp2 * 0.4 * np.sin(two_pi * 2.0 * t / P2 + ph2b)
        + amp3 * np.sin(two_pi * 3.0 * t / P1 + ph3)
    )

    # ---- Smooth AR(1)-like colored noise, per-window phi ----
    # Per-window phi drawn around the history-derived ac1 (per channel)
    phi = np.clip(
        ac1[None, None, :] + rng.normal(0.0, 0.05, size=(n_syn, 1, c_dim)),
        0.3, 0.98,
    )  # (n_syn, 1, C)

    e = rng.normal(0.0, 1.0, size=(n_syn, win_len, c_dim))
    max_phi = float(np.max(phi))
    klen = int(min(win_len, max(8, math.ceil(6.0 / max(1e-3, 1.0 - max_phi)))))
    k = np.arange(klen, dtype=np.float64)[None, :, None]  # (1, klen, 1)
    kern = phi ** k  # (n_syn, klen, C)

    noise = np.zeros((n_syn, win_len, c_dim), dtype=np.float64)
    for kk in range(klen):
        if kk == 0:
            noise += e * kern[:, 0:1, :]
        else:
            noise[:, kk:, :] += e[:, : win_len - kk, :] * kern[:, kk:kk + 1, :]

    nstd = np.std(noise, axis=1, keepdims=True) + 1e-6
    noise = noise / nstd * base_std * 0.6

    # ---- Compose continuous trajectory ----
    traj = level + slope * t + seasonal + noise  # (n_syn, L, C)

    # Center each window (removes per-window bias -> sign-symmetry friendly)
    traj = traj - traj.mean(axis=1, keepdims=True)

    # Per-window amplitude scaling
    scale = np.abs(rng.normal(1.0, 0.25, size=(n_syn, 1, 1)))
    traj = traj * scale

    traj = np.nan_to_num(traj, nan=0.0, posinf=0.0, neginf=0.0)
    if float(np.std(traj)) < 1e-4:
        traj = traj + rng.normal(0.0, 1e-2, size=traj.shape)
    return traj.astype(np.float32)
