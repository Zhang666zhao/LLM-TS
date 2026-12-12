import math
import numpy as np


def _harmonic_basis(n, p1, p2, n_harm1=3, n_harm2=2):
    """Return (n, K) matrix of harmonic basis columns at p1 and p2."""
    t = np.arange(n, dtype=np.float64)
    cols = []
    for k in range(1, n_harm1 + 1):
        cols.append(np.sin(2 * math.pi * k * t / p1))
        cols.append(np.cos(2 * math.pi * k * t / p1))
    for k in range(1, n_harm2 + 1):
        cols.append(np.sin(2 * math.pi * k * t / p2))
        cols.append(np.cos(2 * math.pi * k * t / p2))
    return np.stack(cols, axis=1)


def _fit_harmonics(hist, p1, p2):
    """Least-squares fit of harmonic basis per channel; returns coef (K, C),
    basis (n, K), residual covariance, and per-channel residual std."""
    n, c_dim = hist.shape
    B = _harmonic_basis(n, p1, p2)
    # Add intercept
    B1 = np.concatenate([np.ones((n, 1)), B], axis=1)
    # Solve per channel
    coef, *_ = np.linalg.lstsq(B1, hist, rcond=None)  # (K+1, C)
    fit = B1 @ coef
    resid = hist - fit
    cov = np.cov(resid.T) + 1e-6 * np.eye(c_dim) if n > c_dim + 2 else np.diag(np.var(resid, axis=0) + 1e-6)
    return coef, B, resid, cov


def _ar1_process(rng, n, win_len, c_dim, ac1, scale):
    """Stationary AR(1) with zero mean, shape (n, win_len, C)."""
    a = np.clip(ac1, 0.3, 0.999)[None, :]
    b = np.sqrt(np.maximum(1.0 - a * a, 1e-6)) * scale[None, :]
    innov = rng.normal(0.0, 1.0, size=(n, win_len, c_dim))
    out = np.empty((n, win_len, c_dim), dtype=np.float64)
    prev = rng.normal(0.0, 1.0, size=(n, c_dim)) * scale[None, :]
    out[:, 0, :] = prev
    for t in range(1, win_len):
        prev = a * prev + b * innov[:, t, :]
        out[:, t, :] = prev
    return out


def _ma_var_ratio(ac1, k=25):
    """Variance ratio of k-step moving average to total variance for AR(1)."""
    a = ac1
    s = 1.0
    for i in range(1, k):
        s += 2.0 * (1.0 - i / k) * (a ** i)
    return s / k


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
    hist = np.asarray(history_norm, dtype=np.float64)
    n_hist, c_dim = hist.shape
    win_len = seq_len + pred_len

    # --- Per-channel stats ---
    mu = np.nanmean(hist, axis=0)
    sd = np.nanstd(hist, axis=0)
    sd = np.where(sd < 1e-3, 1.0, sd)

    # --- Lag-1 autocorrelation ---
    ac1 = np.zeros(c_dim)
    for c in range(c_dim):
        x = hist[:, c] - mu[c]
        denom = np.sum(x * x) + 1e-9
        ac1[c] = np.clip(np.sum(x[1:] * x[:-1]) / denom, 0.4, 0.995)

    # --- Fit harmonic seasonal model (fundamental + harmonics at p1, p2) ---
    coef, B, resid, cov = _fit_harmonics(hist, p1, p2)
    # coef shape (K+1, C): first row is intercept, rest are harmonic coefs
    intercept = coef[0]  # (C,)
    harm_coef = coef[1:]  # (K, C)

    # Residual std per channel
    resid_std = np.sqrt(np.maximum(np.diag(cov), 1e-6))

    # Cholesky of residual covariance for correlated fast noise
    try:
        L = np.linalg.cholesky(cov)
    except np.linalg.LinAlgError:
        L = np.diag(np.sqrt(np.maximum(np.diag(cov), 1e-6)))

    # --- Per-window random parameters (i.i.d.) ---
    # Baseline offset (zero-mean, translation-equivariant)
    base_off = rng.normal(0.0, 0.5, size=(n_syn, 1, c_dim)) * sd[None, None, :]

    # Random phase per window per channel for primary seasonal
    ph1 = rng.uniform(0.0, 2 * math.pi, size=(n_syn, 1, c_dim))
    # Random phase for secondary seasonal
    ph2 = rng.uniform(0.0, 2 * math.pi, size=(n_syn, 1, c_dim))

    # Amplitude modulation (log-normal, moderate)
    amp_mod = np.exp(rng.normal(0.0, 0.25, size=(n_syn, 1, c_dim)))

    # Slight period jitter
    p1_j = p1 * (1.0 + rng.normal(0.0, 0.005, size=(n_syn, 1, c_dim)))
    p1_j = np.maximum(p1_j, 8.0)
    p2_j = p2 * (1.0 + rng.normal(0.0, 0.005, size=(n_syn, 1, c_dim)))
    p2_j = np.maximum(p2_j, 16.0)

    # --- Time axis ---
    t = np.arange(win_len, dtype=np.float64)[None, :, None]  # (1, win_len, 1)

    # --- Reconstruct seasonal waveform with per-window phase/amp ---
    # Build harmonic basis per window using jittered periods and phases.
    # We use the fitted harmonic coefficients but apply phase shift and
    # amplitude modulation. For each harmonic k at p1:
    #   sin(2pi k (t + phase_shift)/p1_j)  ~ sin(2pi k t/p1_j + phi_k)
    # We approximate by shifting the phase of each harmonic by k*ph1.
    seasonal = np.zeros((n_syn, win_len, c_dim), dtype=np.float64)
    n_harm1 = 3
    n_harm2 = 2
    idx = 0
    for k in range(1, n_harm1 + 1):
        sin_coef = harm_coef[idx]      # (C,)
        cos_coef = harm_coef[idx + 1]
        idx += 2
        # sin(2pi k t/p1_j + k*ph1) = sin(A)cos(k*ph1) + cos(A)sin(k*ph1)
        A = 2 * math.pi * k * t / p1_j  # (n_syn, win_len, C)
        kphi = k * ph1
        s = np.sin(A) * np.cos(kphi) + np.cos(A) * np.sin(kphi)
        c = np.cos(A) * np.cos(kphi) - np.sin(A) * np.sin(kphi)
        seasonal += s * sin_coef[None, None, :] + c * cos_coef[None, None, :]
    for k in range(1, n_harm2 + 1):
        sin_coef = harm_coef[idx]
        cos_coef = harm_coef[idx + 1]
        idx += 2
        A = 2 * math.pi * k * t / p2_j
        kphi = k * ph2
        s = np.sin(A) * np.cos(kphi) + np.cos(A) * np.sin(kphi)
        c = np.cos(A) * np.cos(kphi) - np.sin(A) * np.sin(kphi)
        seasonal += s * sin_coef[None, None, :] + c * cos_coef[None, None, :]

    seasonal = seasonal * amp_mod

    # --- Slow AR(1) trend calibrated to slow_ma_var_ratio ---
    # Target slow variance fraction ~ 0.13 of total variance (typical for ETTm1)
    slow_ratio = _ma_var_ratio(ac1, k=25)
    target_slow_var = 0.13 * sd ** 2
    ou_scale = np.sqrt(np.maximum(target_slow_var / np.maximum(slow_ratio, 1e-3), 1e-6))
    slow = _ar1_process(rng, n_syn, win_len, c_dim, ac1, ou_scale)

    # --- Correlated fast residual noise ---
    z = rng.normal(0.0, 1.0, size=(n_syn, win_len, c_dim))
    fast = z @ L.T
    # Scale fast noise to a fraction of residual std (avoid over-noising)
    fast = fast * 0.6

    # --- Compose ---
    windows = base_off + seasonal + slow + fast

    # --- Enforce finite & non-degenerate ---
    windows = np.nan_to_num(windows, nan=0.0, posinf=0.0, neginf=0.0)
    w_std = windows.std(axis=(1, 2), keepdims=True)
    bad = (w_std < 1e-4)
    if np.any(bad):
        windows = windows + rng.normal(0.0, 0.1, size=windows.shape) * bad

    return windows.astype(np.float32)
