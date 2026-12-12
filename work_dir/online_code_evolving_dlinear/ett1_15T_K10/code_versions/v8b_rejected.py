import math
import numpy as np


def _welch_psd(x, nperseg):
    """Simple vectorized-over-channels Welch PSD. x: (N, C). Returns freqs (F,), psd (F, C)."""
    n, c = x.shape
    nperseg = int(min(max(16, nperseg), n))
    step = max(1, nperseg // 2)
    nseg = max(1, (n - nperseg) // step + 1)
    win = np.hanning(nperseg)
    win_pow = np.sum(win ** 2)
    freqs = np.fft.rfftfreq(nperseg)
    psd = np.zeros((freqs.shape[0], c), dtype=np.float64)
    count = 0
    for s in range(nseg):
        a = s * step
        seg = x[a:a + nperseg]
        if seg.shape[0] < nperseg:
            break
        seg = seg - seg.mean(axis=0, keepdims=True)
        seg = seg * win[:, None]
        F = np.fft.rfft(seg, axis=0)
        psd += (np.abs(F) ** 2)
        count += 1
    if count == 0:
        count = 1
    psd /= (count * win_pow)
    return freqs, psd


def _smooth_log_psd(psd, freqs):
    """Smooth PSD in log-frequency / log-power space to reduce variance while
    preserving the overall 1/f + seasonal structure."""
    F, C = psd.shape
    out = np.empty_like(psd)
    # log-frequency grid
    eps = 1e-12
    lf = np.log(np.maximum(freqs, eps))
    for c in range(C):
        p = np.maximum(psd[:, c], 1e-12)
        lp = np.log(p)
        # local linear regression in log-f with a small window (kernel smoothing)
        k = max(3, F // 40)
        if k % 2 == 0:
            k += 1
        half = k // 2
        # pad by edge
        lfp = np.pad(lf, half, mode="edge")
        lpp = np.pad(lp, half, mode="edge")
        # moving average of log-power in log-f (approximate)
        kern = np.hanning(k)
        kern /= kern.sum()
        sm = np.convolve(lpp, kern, mode="valid")
        out[:, c] = np.exp(sm)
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
    hist = np.asarray(history_norm, dtype=np.float64)
    n_hist, c_dim = hist.shape
    win_len = seq_len + pred_len

    # Per-channel robust stats
    mu = np.nanmean(hist, axis=0)
    sd = np.nanstd(hist, axis=0)
    sd = np.where(sd < 1e-3, 1.0, sd)

    # Lag-1 autocorrelation per channel (causal)
    ac1 = np.zeros(c_dim)
    for c in range(c_dim):
        x = hist[:, c] - mu[c]
        denom = np.sum(x * x) + 1e-9
        ac1[c] = np.clip(np.sum(x[1:] * x[:-1]) / denom, 0.5, 0.998)

    # --- Estimate per-channel PSD from causal history ---
    nperseg = int(min(max(64, 2 * p1), n_hist))
    freqs, psd = _welch_psd(hist - mu[None, :], nperseg)
    psd = _smooth_log_psd(psd, freqs)

    # --- Build target PSD on the FFT grid of length win_len ---
    nfft = win_len
    f_target = np.fft.rfftfreq(nfft)  # cycles per step, 0..0.5
    F = f_target.shape[0]

    # Interpolate smoothed PSD onto target freq grid (log-f interpolation)
    eps = 1e-12
    lf_src = np.log(np.maximum(freqs, eps))
    lf_dst = np.log(np.maximum(f_target, eps))
    # Ensure monotonic source grid
    order = np.argsort(lf_src)
    lf_src_s = lf_src[order]
    # For f=0 handle separately
    target_psd = np.empty((F, c_dim), dtype=np.float64)
    for c in range(c_dim):
        psd_s = np.maximum(psd[order, c], 1e-12)
        lp = np.log(psd_s)
        # np.interp needs increasing x; clip dst into range
        dst = np.clip(lf_dst, lf_src_s[0], lf_src_s[-1])
        target_psd[:, c] = np.exp(np.interp(dst, lf_src_s, lp))
        # For f=0 (DC) we set to the smallest positive freq value to avoid
        # spurious constant offset (translation equivariance)
        target_psd[0, c] = target_psd[1, c] if F > 1 else 0.0

    # --- Enforce a fitted AR(1) low-frequency floor so ac1 matches observed ---
    # AR(1) PSD: sigma^2 * (1-a^2) / |1 - a e^{-i w}|^2
    # We add a small floor proportional to this to lift very low frequencies.
    w = 2.0 * math.pi * f_target
    for c in range(c_dim):
        a = ac1[c]
        ar_psd = (1.0 - a * a) / (1.0 - 2.0 * a * np.cos(w) + a * a + 1e-12)
        # Normalize AR PSD so its integral matches target integral
        tgt_mean = np.mean(target_psd[1:, c]) if F > 1 else 1.0
        ar_mean = np.mean(ar_psd[1:]) if F > 1 else 1.0
        ar_psd = ar_psd * (tgt_mean / max(ar_mean, 1e-12))
        # Blend: emphasize AR at low freq, keep target at mid/high
        blend = 0.5 * ar_psd + 0.5 * target_psd[:, c]
        blend[0] = 0.0
        target_psd[:, c] = np.maximum(blend, 1e-12)

    # --- Per-window random phase and amplitude ---
    # Random phases in [0, 2pi) for each (window, freq, channel)
    phase = rng.uniform(0.0, 2.0 * math.pi, size=(n_syn, F, c_dim))
    # Per-window log-normal amplitude scale (mild)
    amp_scale = np.exp(rng.normal(0.0, 0.25, size=(n_syn, 1, c_dim)))

    # Complex spectrum: amplitude = sqrt(psd) * amp_scale, phase random
    # For real signal, use Hermitian symmetry: only positive freqs matter,
    # the irfft will reconstruct real part automatically.
    amp = np.sqrt(target_psd)[None, :, :] * amp_scale
    spec = amp * np.exp(1j * phase)
    # Zero DC to remove constant offset (translation equivariance)
    spec[:, 0, :] = 0.0
    # Nyquist (if even nfft) must be real
    if nfft % 2 == 0 and F > 1:
        spec[:, -1, :] = np.real(spec[:, -1, :])

    # --- Inverse real FFT to get continuous trajectories ---
    # irfft over axis=1 (freq axis)
    traj = np.fft.irfft(spec, n=nfft, axis=1)  # (n_syn, win_len, C)

    # --- Rescale per channel to match observed sd ---
    traj_std = traj.std(axis=1, keepdims=True) + 1e-9
    traj = traj * (sd[None, None, :] / traj_std)

    # --- Small per-window baseline offset (zero-mean, moderate) ---
    base_off = rng.normal(0.0, 0.4, size=(n_syn, 1, c_dim)) * sd[None, None, :]

    windows = base_off + traj

    # --- Enforce finite & non-degenerate ---
    windows = np.nan_to_num(windows, nan=0.0, posinf=0.0, neginf=0.0)
    w_std = windows.std(axis=(1, 2), keepdims=True)
    bad = (w_std < 1e-4)
    if np.any(bad):
        windows = windows + rng.normal(0.0, 0.1, size=windows.shape) * bad

    return windows.astype(np.float32)
