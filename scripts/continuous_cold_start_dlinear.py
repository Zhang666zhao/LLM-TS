"""Online Feedback-Driven Code-Evolving Synthesis Agent (CodeEvo-TS, 336 -> 192).

Strict Zero-Spoiler Continuous Cold-Start Protocol:
  - Stage 1 (strictly pre-test continuous calibration, visible_end + pred_len <= test_region_start):
      At step t=0, synthesis starts strictly from a minimal naive seed function v0
      (overlapping window bootstrap + 0.05 Gaussian jitter).
      At steps t=1..11, deepseek-v4.1-flash inspects purely objective, strictly causal
      diagnostics (visible history statistics, online POGT errors, structural audit,
      paired expanding-window causal backtest MSE, and prior evolution archive) and
      writes revised Python `synthesize_windows(...)` code.
      Candidate code passes an AST security sandbox, micro-probe speed validator, and
      paired causal Ridge-DLinear backtest gate (accept if strictly better, else reject).
      At each step, the active code synthesizes 5,000 windows to train lt_lib PyTorch DLinear.
  - Stage 2 (full-scale n_target deployment & untouched test evaluation):
      Loads the evolved Python synthesizer verbatim from `evolved_synthesizer.py`, generates
      exact `meta["n_target"]` windows (30,839 on electricity_H; 44,282 on ett1_15T / ETTm1),
      trains lt_lib DLinear, and evaluates against ColdStart_K_Baseline,
      Stage1_Continuous_Baseline, and Oracle_FullReal_5000 on BOTH official test.npy (100)
      and the entire continuous test region [test_region_start, T).
"""

from __future__ import annotations

import argparse
import ast
import json
import math
import os
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
LT_LIB_SRC = REPO_ROOT / "lt_lib" / "src"
DEFAULT_OUTPUT_ROOT = REPO_ROOT / "work_dir" / "online_code_evolving_dlinear"
DEFAULT_BASE_URL = "https://ark.cn-beijing.volces.com/api/coding/v3"
DEFAULT_MODEL = "deepseek-v4.1-flash"
FALLBACK_MODELS = ["ark-code-latest", "deepseek-v4-flash", "deepseek-v4-pro"]

DATASET_REGISTRY: dict[str, dict[str, Any]] = {
    "electricity_H": {
        "data_dir": Path(r"d:\metacaster\data\GIFT-Eval\test\electricity_H"),
        "start_idx": 28051,
        "p1": 24,
        "p2": 168,
        "freq": "H",
        "domain": "energy",
        "test_region_start": 31252,
    },
    "ett1_15T": {
        "data_dir": Path(r"d:\metacaster\data\GIFT-Eval\test\ett1_15T"),
        "start_idx": 40000,
        "p1": 96,
        "p2": 672,
        "freq": "15T",
        "domain": "energy (ETTm1 transformer oil temp)",
        "test_region_start": 44709,
    },
}

HORIZON_BUCKETS: tuple[tuple[str, int, int], ...] = (
    ("near", 0, 48),
    ("mid", 48, 96),
    ("far", 96, 192),
)

ALLOWED_IMPORT_PREFIXES = (
    "numpy",
    "math",
    "scipy",
)

FORBIDDEN_CALLS = {
    "open",
    "exec",
    "eval",
    "compile",
    "__import__",
    "input",
    "breakpoint",
    "globals",
    "locals",
    "vars",
    "getattr",
    "setattr",
    "delattr",
}

FORBIDDEN_ATTRS = {
    "__subclasses__",
    "__globals__",
    "__builtins__",
    "__code__",
    "__import__",
    "__class__",
    "__bases__",
}

SEED_SYNTHESIZER_CODE = '''import math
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
    """v0 starter: naive overlapping-window bootstrap with small Gaussian jitter."""
    rng = np.random.default_rng(seed)
    n_hist, c_dim = history_norm.shape
    win_len = seq_len + pred_len
    nw = max(1, n_hist - win_len + 1)
    starts = rng.integers(0, nw, size=n_syn)
    idx = starts[:, None] + np.arange(win_len)[None, :]
    windows = history_norm[idx] + rng.normal(0.0, 0.05, size=(n_syn, win_len, c_dim))
    return windows.astype(np.float32)
'''


@dataclass(frozen=True)
class WindowStepContext:
    """Strictly causal multivariate observation slice at step t."""

    step: int
    start_idx: int
    visible_end: int
    target_start: int
    target_end: int
    history_raw: np.ndarray  # (N_t, C)
    mu_t: np.ndarray  # (1, C)
    sigma_t: np.ndarray  # (1, C)
    history_norm: np.ndarray  # (N_t, C)
    x_real: np.ndarray  # (nw, seq_len, C)
    y_real: np.ndarray  # (nw, pred_len, C)
    x_eval: np.ndarray  # (1, seq_len, C)


def load_series_and_meta(data_dir: Path) -> tuple[np.ndarray, dict[str, Any]]:
    """Load 2D multivariate time series (T, C) and metadata."""
    data_dir = Path(data_dir)
    raw_path = data_dir / "raw.npy"
    meta_path = data_dir / "meta.json"
    if not raw_path.is_file():
        raise FileNotFoundError(f"Missing raw.npy at {raw_path}")
    if not meta_path.is_file():
        raise FileNotFoundError(f"Missing meta.json at {meta_path}")
    raw = np.load(raw_path)
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if raw.ndim == 1:
        series = raw[:, None].astype(np.float64, copy=True)
    elif raw.ndim == 2:
        series = raw.astype(np.float64, copy=True)
    else:
        raise ValueError(f"Unsupported raw.npy shape {raw.shape}")
    return series, meta


def build_causal_step_context(
    visible_series: np.ndarray,
    *,
    step: int,
    start_idx: int,
    init_len: int,
    seq_len: int,
    pred_len: int,
    eval_stride: int,
    test_region_start: int | None = None,
) -> WindowStepContext:
    """Slice strictly causal history [start_idx, visible_end) and vectorized sliding windows."""
    visible_end = start_idx + init_len + step * eval_stride
    assert len(visible_series) == visible_end, (
        f"Expected visible_series truncated at {visible_end}, got {len(visible_series)}"
    )
    target_start = visible_end
    target_end = visible_end + pred_len
    if test_region_start is not None:
        assert target_end <= test_region_start, (
            f"Stage 1 target_end={target_end} overlaps test_region_start={test_region_start}"
        )

    history_raw = visible_series[start_idx:visible_end].copy()
    expected_len = init_len + step * eval_stride
    assert len(history_raw) == expected_len, (
        f"Expected history length {expected_len}, got {len(history_raw)}"
    )
    assert target_start not in range(start_idx, visible_end), (
        "Future target index leaked into visible window"
    )
    win_len = seq_len + pred_len
    assert len(history_raw) >= win_len, (
        f"History length {len(history_raw)} must be >= {win_len}"
    )

    mu_t = np.mean(history_raw, axis=0, keepdims=True)
    sigma_t = np.std(history_raw, axis=0, keepdims=True) + 1e-5
    history_norm = (history_raw - mu_t) / sigma_t

    nw = len(history_norm) - win_len + 1
    idx_arr = np.arange(win_len)[None, :] + np.arange(nw)[:, None]
    wins = history_norm[idx_arr]
    x_real = wins[:, :seq_len, :].astype(np.float32)
    y_real = wins[:, seq_len:, :].astype(np.float32)
    x_eval = history_norm[-seq_len:, :].astype(np.float32)[None, :, :]

    return WindowStepContext(
        step=step,
        start_idx=start_idx,
        visible_end=visible_end,
        target_start=target_start,
        target_end=target_end,
        history_raw=history_raw,
        mu_t=mu_t,
        sigma_t=sigma_t,
        history_norm=history_norm,
        x_real=x_real,
        y_real=y_real,
        x_eval=x_eval,
    )


def _compute_dir_acc(pred: np.ndarray, truth: np.ndarray, anchor: np.ndarray) -> float:
    """Compute directional hit rate relative to forecast-origin anchor."""
    true_delta = truth - anchor[None, :]
    pred_delta = pred - anchor[None, :]
    same_sign = (true_delta * pred_delta) > 0
    both_flat = (np.abs(true_delta) < 1e-6) & (np.abs(pred_delta) < 1e-6)
    return float(np.mean(same_sign | both_flat))


def evaluate_prediction_vs_truth(
    *,
    pred_raw: np.ndarray,
    truth_raw: np.ndarray,
    anchor_raw: np.ndarray,
    norm_scale: np.ndarray,
) -> dict[str, Any]:
    """Evaluate a (pred_len, C) prediction against observed ground truth."""
    err_raw = pred_raw - truth_raw
    err_std = err_raw / norm_scale[None, :]

    std_mse = float(np.mean(err_std**2))
    std_mae = float(np.mean(np.abs(err_std)))
    raw_mse = float(np.mean(err_raw**2))
    raw_mae = float(np.mean(np.abs(err_raw)))
    raw_rmse = float(np.sqrt(raw_mse))
    dir_acc = _compute_dir_acc(pred_raw, truth_raw, anchor_raw)

    buckets: dict[str, dict[str, float]] = {}
    for bname, lo, hi in HORIZON_BUCKETS:
        if hi <= len(truth_raw):
            b_err_std = err_std[lo:hi]
            b_err_raw = err_raw[lo:hi]
            buckets[bname] = {
                "std_mse": round(float(np.mean(b_err_std**2)), 6),
                "std_mae": round(float(np.mean(np.abs(b_err_std))), 6),
                "raw_mae": round(float(np.mean(np.abs(b_err_raw))), 4),
                "dir_acc": round(
                    _compute_dir_acc(pred_raw[lo:hi], truth_raw[lo:hi], anchor_raw),
                    4,
                ),
            }

    return {
        "std_mse": round(std_mse, 6),
        "std_mae": round(std_mae, 6),
        "raw_mse": round(raw_mse, 4),
        "raw_mae": round(raw_mae, 4),
        "raw_rmse": round(raw_rmse, 4),
        "dir_acc": round(dir_acc, 4),
        "bias_std": round(float(np.mean(err_std)), 4),
        "per_channel_std_mse": [round(float(v), 5) for v in np.mean(err_std**2, axis=0)],
        "buckets": buckets,
    }


def collect_causal_feedback(
    *,
    visible_series: np.ndarray,
    past_forecasts: list[dict[str, Any]],
    start_idx: int,
    eval_stride: int,
    pred_len: int,
    channels: int,
) -> dict[str, Any]:
    """Compute strictly causal online POGT & matured bucket feedback (normalized by causal sigma_vis)."""
    visible_end = len(visible_series)
    zero_bias = np.zeros(channels, dtype=np.float64)
    if not past_forecasts:
        return {
            "has_feedback": False,
            "recent_pogt_pred_bias_norm": zero_bias,
            "summary_text": "Cold-start step 0: no prior forecasts have observed ground truth yet.",
            "stats": {},
        }

    vis_slice = visible_series[start_idx:visible_end]
    sigma_vis = np.std(vis_slice, axis=0) + 1e-5

    bucket_pred_sq: dict[str, list[float]] = {b[0]: [] for b in HORIZON_BUCKETS}
    near_k_pred_sq: list[float] = []
    per_step_records: list[dict[str, Any]] = []

    for pf in past_forecasts:
        t_start = int(pf["target_start"])
        k_obs = min(pred_len, visible_end - t_start)
        if k_obs <= 0:
            continue
        assert t_start + k_obs <= visible_end, "POGT leakage assertion failed"

        y_obs = visible_series[t_start : t_start + k_obs]
        p_obs = pf["pred_raw"][:k_obs]
        anchor = pf["y_last_raw"]
        sigma_s = pf["sigma_t"][0]

        p_err_norm = (p_obs - y_obs) / sigma_vis[None, :]
        p_bias_norm = (p_obs - y_obs) / sigma_s[None, :]
        p_dir = _compute_dir_acc(p_obs, y_obs, anchor)

        k_imm = min(eval_stride, k_obs)
        near_k_pred_sq.append(float(np.mean(p_err_norm[:k_imm] ** 2)))

        for bname, lo, hi in HORIZON_BUCKETS:
            if k_obs >= hi:
                bucket_pred_sq[bname].append(float(np.mean(p_err_norm[lo:hi] ** 2)))

        per_step_records.append(
            {
                "step": int(pf["step"]),
                "k_obs": int(k_obs),
                "pred_mse_causal": round(float(np.mean(p_err_norm**2)), 4),
                "pred_bias_norm": round(float(np.mean(p_bias_norm)), 4),
                "pred_dir_acc": round(p_dir, 3),
            }
        )

    slice_start = max(start_idx, visible_end - eval_stride)
    bias_accum = np.zeros(channels, dtype=np.float64)
    weight_sum = 0.0
    recent_pfs = past_forecasts[-4:]
    for idx, pf in enumerate(recent_pfs):
        t_start = int(pf["target_start"])
        t_end = t_start + pred_len
        ov_lo = max(t_start, slice_start)
        ov_hi = min(t_end, visible_end)
        if ov_hi <= ov_lo:
            continue
        y_sl = visible_series[ov_lo:ov_hi]
        p_sl = pf["pred_raw"][ov_lo - t_start : ov_hi - t_start]
        sigma_s = pf["sigma_t"][0]
        w = 0.5 ** (len(recent_pfs) - 1 - idx)
        bias_accum += w * np.mean((p_sl - y_sl) / sigma_s[None, :], axis=0)
        weight_sum += w

    recent_bias = np.clip(bias_accum / weight_sum, -1.5, 1.5) if weight_sum > 0 else zero_bias

    pf_last = past_forecasts[-1]
    t_s = int(pf_last["target_start"])
    k_last = min(eval_stride, visible_end - t_s)
    y_last_obs = visible_series[t_s : t_s + k_last]
    p_last_obs = pf_last["pred_raw"][:k_last]
    sigma_last = pf_last["sigma_t"][0]

    p_mse_imm = float(np.mean(((p_last_obs - y_last_obs) / sigma_vis[None, :]) ** 2))
    p_bias_imm = float(np.mean((p_last_obs - y_last_obs) / sigma_last[None, :]))
    p_dir_imm = _compute_dir_acc(p_last_obs, y_last_obs, pf_last["y_last_raw"])

    bucket_summary = {}
    for bname, _, _ in HORIZON_BUCKETS:
        if bucket_pred_sq[bname]:
            bucket_summary[bname] = {
                "n_matured": len(bucket_pred_sq[bname]),
                "pred_mse_causal": round(float(np.mean(bucket_pred_sq[bname])), 4),
            }

    recent_lines = [
        f"step={r['step']}(obs={r['k_obs']}/192): mse={r['pred_mse_causal']:.4f}, dir={r['pred_dir_acc']:.3f}"
        for r in per_step_records[-4:]
    ]
    summary_text = (
        f"Observed forecasts={len(per_step_records)} | Immediate POGT(step={pf_last['step']}, 1..{k_last}): "
        f"mse={p_mse_imm:.4f}, dir={p_dir_imm:.3f}\n"
        f"Matured horizon buckets (causal norm MSE): {json.dumps(bucket_summary)}\n"
        "Recent POGT trajectory:\n" + "\n".join(recent_lines)
    )

    return {
        "has_feedback": True,
        "recent_pogt_pred_bias_norm": recent_bias,
        "summary_text": summary_text,
        "stats": {
            "last_step_pogt_pred_mse": round(p_mse_imm, 5),
            "last_step_pogt_pred_dir": round(p_dir_imm, 4),
            "last_step_pogt_pred_bias": round(p_bias_imm, 4),
            "mean_imm_pred_mse": round(float(np.mean(near_k_pred_sq)), 5),
            "matured_buckets": bucket_summary,
        },
    }


def _is_allowed_import(name: str) -> bool:
    return any(name == p or name.startswith(p + ".") for p in ALLOWED_IMPORT_PREFIXES)


def _validate_code_ast(code_str: str) -> None:
    """Static AST security and API-contract check for LLM-generated synthesizers."""
    try:
        tree = ast.parse(code_str)
    except SyntaxError as exc:
        raise ValueError(f"SyntaxError at line {exc.lineno}: {exc.msg}") from exc

    has_entry = False
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "synthesize_windows":
            has_entry = True
        if isinstance(node, ast.Import):
            for alias in node.names:
                if not _is_allowed_import(alias.name):
                    raise ValueError(f"Disallowed import: {alias.name}")
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if not _is_allowed_import(mod):
                raise ValueError(f"Disallowed import from: {mod}")
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id in FORBIDDEN_CALLS:
                raise ValueError(f"Disallowed builtin call: {node.func.id}")
        elif isinstance(node, ast.Attribute):
            if node.attr in FORBIDDEN_ATTRS:
                raise ValueError(f"Disallowed attribute access: {node.attr}")

    if not has_entry:
        raise ValueError("Missing required function `def synthesize_windows(...)`")


def compile_synthesizer(code_str: str) -> Callable[..., np.ndarray]:
    """Validate AST and compile LLM synthesizer inside a restricted namespace."""
    _validate_code_ast(code_str)

    def _safe_import(name: str, globals=None, locals=None, fromlist=(), level=0):
        if level != 0 or not _is_allowed_import(name):
            raise ImportError(f"Import of '{name}' is forbidden in synthesis sandbox.")
        return __import__(name, globals, locals, fromlist, level)

    safe_builtins = {
        "abs": abs,
        "all": all,
        "any": any,
        "bool": bool,
        "dict": dict,
        "enumerate": enumerate,
        "float": float,
        "int": int,
        "isinstance": isinstance,
        "len": len,
        "list": list,
        "max": max,
        "min": min,
        "pow": pow,
        "range": range,
        "round": round,
        "set": set,
        "slice": slice,
        "sorted": sorted,
        "str": str,
        "sum": sum,
        "tuple": tuple,
        "zip": zip,
        "ValueError": ValueError,
        "TypeError": TypeError,
        "__import__": _safe_import,
    }
    namespace: dict[str, Any] = {
        "__builtins__": safe_builtins,
        "np": np,
        "math": math,
    }
    exec(compile(code_str, "<evolved_synthesizer>", "exec"), namespace)
    fn = namespace.get("synthesize_windows")
    if not callable(fn):
        raise ValueError("`synthesize_windows` is not callable.")
    return fn


def probe_and_synthesize(
    fn: Callable[..., np.ndarray],
    history_norm: np.ndarray,
    *,
    start_idx: int,
    p1: int,
    p2: int,
    seq_len: int,
    pred_len: int,
    n_syn: int,
    seed: int,
    max_probe_sec: float = 0.65,
    chunk_size: int = 4096,
) -> tuple[np.ndarray, float]:
    """Run micro-probe latency/shape validation and chunked vectorized synthesis."""
    win_len = seq_len + pred_len
    c_dim = history_norm.shape[1]

    # Micro-probe on small batch first to reject unvectorized slow Python loops fast
    n_probe = min(64, n_syn)
    t_p0 = time.perf_counter()
    probe = fn(history_norm.copy(), start_idx, p1, p2, seq_len, pred_len, n_probe, seed)
    probe_dt = time.perf_counter() - t_p0
    if probe_dt > max_probe_sec:
        raise TimeoutError(
            f"Synthesizer too slow: n_syn={n_probe} took {probe_dt:.2f}s > {max_probe_sec:.2f}s; "
            "vectorize across the batch dimension n_syn instead of looping over samples."
        )
    if not isinstance(probe, np.ndarray):
        raise TypeError(f"Expected np.ndarray, got {type(probe).__name__}")
    if probe.shape != (n_probe, win_len, c_dim):
        raise ValueError(f"Expected shape ({n_probe}, {win_len}, {c_dim}), got {probe.shape}")
    if not np.all(np.isfinite(probe)):
        raise ValueError("Micro-probe produced NaN or Inf values.")
    if float(np.std(probe)) <= 1e-4:
        raise ValueError("Micro-probe produced degenerate constant output (std <= 1e-4).")

    if n_syn <= n_probe:
        return probe[:n_syn].astype(np.float32, copy=False), probe_dt

    t0 = time.perf_counter()
    out = np.empty((n_syn, win_len, c_dim), dtype=np.float32)
    h_copy = history_norm.copy()
    chunk_idx = 0
    for s0 in range(0, n_syn, chunk_size):
        bs = min(chunk_size, n_syn - s0)
        part = fn(h_copy, start_idx, p1, p2, seq_len, pred_len, bs, seed + chunk_idx * 1009)
        if not isinstance(part, np.ndarray) or part.shape != (bs, win_len, c_dim):
            raise ValueError(
                f"Chunk {chunk_idx} expected shape ({bs}, {win_len}, {c_dim}), "
                f"got {getattr(part, 'shape', type(part).__name__)}"
            )
        if not np.all(np.isfinite(part)):
            raise ValueError(f"Chunk {chunk_idx} produced NaN or Inf values.")
        out[s0 : s0 + bs] = part.astype(np.float32, copy=False)
        chunk_idx += 1

    if float(np.std(out)) <= 1e-4:
        raise ValueError("Generated dataset has degenerate variance (std <= 1e-4).")
    total_dt = time.perf_counter() - t0
    return out, total_dt


def _ridge_dlinear_fit(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    *,
    lam: float = 1e-2,
    kernel_size: int = 25,
) -> np.ndarray:
    """Closed-form Ridge solution for channel-shared DLinear(individual=False)."""
    n_s, seq_len, c_dim = x_tr.shape
    pred_len = y_tr.shape[1]
    pad = (kernel_size - 1) // 2
    x_flat = np.transpose(x_tr, (0, 2, 1)).reshape(n_s * c_dim, seq_len).astype(np.float64)
    y_flat = np.transpose(y_tr, (0, 2, 1)).reshape(n_s * c_dim, pred_len).astype(np.float64)
    front = np.repeat(x_flat[:, :1], pad, axis=1)
    end = np.repeat(x_flat[:, -1:], pad, axis=1)
    xp = np.concatenate([front, x_flat, end], axis=1)
    cs = np.cumsum(np.pad(xp, ((0, 0), (1, 0))), axis=1)
    trend = (cs[:, kernel_size:] - cs[:, :-kernel_size]) / float(kernel_size)
    seas = x_flat - trend
    phi = np.concatenate([seas, trend, np.ones((n_s * c_dim, 1), dtype=np.float64)], axis=1)
    reg = lam * (n_s * c_dim) * np.eye(2 * seq_len + 1, dtype=np.float64)
    reg[-1, -1] = 0.0
    return np.linalg.solve(phi.T @ phi + reg, phi.T @ y_flat)


def _ridge_dlinear_predict(
    weights: np.ndarray,
    x_in: np.ndarray,
    *,
    kernel_size: int = 25,
) -> np.ndarray:
    """Predict using closed-form channel-shared DLinear Ridge weights."""
    n_s, seq_len, c_dim = x_in.shape
    pad = (kernel_size - 1) // 2
    x_flat = np.transpose(x_in, (0, 2, 1)).reshape(n_s * c_dim, seq_len).astype(np.float64)
    front = np.repeat(x_flat[:, :1], pad, axis=1)
    end = np.repeat(x_flat[:, -1:], pad, axis=1)
    xp = np.concatenate([front, x_flat, end], axis=1)
    cs = np.cumsum(np.pad(xp, ((0, 0), (1, 0))), axis=1)
    trend = (cs[:, kernel_size:] - cs[:, :-kernel_size]) / float(kernel_size)
    seas = x_flat - trend
    phi = np.concatenate([seas, trend, np.ones((n_s * c_dim, 1), dtype=np.float64)], axis=1)
    pred = phi @ weights
    return np.transpose(pred.reshape(n_s, c_dim, -1), (0, 2, 1))


def _structural_audit(
    wins_syn: np.ndarray, hist_norm: np.ndarray, *, p1: int, p2: int, seq_len: int
) -> dict[str, Any]:
    """Compute objective structural, spectral, and multi-lag ACF audit of synthetic windows."""
    n_sub = min(512, len(wins_syn))
    sub = wins_syn[:n_sub].astype(np.float64)
    win_len = sub.shape[1]
    c_dim = hist_norm.shape[1]

    syn_means = np.mean(sub, axis=1)  # (n_sub, C)
    syn_level_std = float(np.mean(np.std(syn_means, axis=0)))

    if c_dim > 1:
        corr_real = np.corrcoef(hist_norm.astype(np.float64).T)
        corr_syn = np.corrcoef(sub.reshape(-1, c_dim).T)
        corr_real = np.nan_to_num(corr_real, nan=0.0, posinf=0.0, neginf=0.0)
        corr_syn = np.nan_to_num(corr_syn, nan=0.0, posinf=0.0, neginf=0.0)
        tri_c = np.triu_indices(c_dim, k=1)
        cross_ch_corr_mae = float(np.mean(np.abs(corr_syn - corr_real)[tri_c]))
    else:
        cross_ch_corr_mae = 0.0

    # Objective normalized log10 PSD MAE over frequencies 1..min(64, win_len//2)
    h_tail = hist_norm[-min(len(hist_norm), win_len) :].astype(np.float64)
    r_fft = np.abs(np.fft.rfft(h_tail - np.mean(h_tail, axis=0, keepdims=True), axis=0)) ** 2 + 1e-6
    r_psd = r_fft / np.sum(r_fft, axis=0, keepdims=True)
    s_fft = np.mean(np.abs(np.fft.rfft(sub - np.mean(sub, axis=1, keepdims=True), axis=1)) ** 2, axis=0) + 1e-6
    s_psd = s_fft / np.sum(s_fft, axis=0, keepdims=True)
    k_max = min(65, r_psd.shape[0], s_psd.shape[0])
    psd_log10_mae = (
        float(np.mean(np.abs(np.log10(s_psd[1:k_max]) - np.log10(r_psd[1:k_max]))))
        if k_max > 1
        else 0.0
    )

    b_jump = float(
        np.mean(np.abs(sub[:, seq_len, :] - sub[:, seq_len - 1, :]))
        / (np.mean(np.abs(np.diff(sub[:, :seq_len, :], axis=1))) + 1e-6)
    )
    syn_y_minus_x_mean_abs = float(
        np.mean(np.abs(np.mean(sub[:, seq_len:, :], axis=(0, 1)) - np.mean(sub[:, :seq_len, :], axis=(0, 1))))
    )

    # 10th percentile pairwise normalized L2 distance across 128 windows (detect duplicates)
    m_pair = min(128, n_sub)
    flat = sub[:m_pair].reshape(m_pair, -1) / math.sqrt(float(win_len * c_dim))
    sq = np.sum(flat**2, axis=1, keepdims=True)
    d2 = np.maximum(0.0, sq + sq.T - 2.0 * (flat @ flat.T))
    tri = d2[np.triu_indices(m_pair, k=1)]
    pair_l2_p10 = float(np.percentile(np.sqrt(tri), 10)) if len(tri) > 0 else 0.0

    def _pair_corr(a: np.ndarray, b: np.ndarray) -> float:
        if np.std(a) <= 1e-6 or np.std(b) <= 1e-6:
            return 0.0
        val = float(np.corrcoef(a, b)[0, 1])
        return val if math.isfinite(val) else 0.0

    max_valid_lag = min(len(hist_norm) - 5, win_len - 5)
    cand_lags = sorted(set(l for l in (1, max(2, p1 // 4), max(2, p1 // 2), p1, p2) if 1 <= l < max_valid_lag))
    acf_diffs: list[float] = []
    half_lag = max(2, p1 // 2)

    real_ac1, syn_ac1 = [], []
    real_ac_half, syn_ac_half = [], []
    real_acp, syn_acp = [], []
    for c in range(c_dim):
        hc = hist_norm[:, c].astype(np.float64)
        real_ac1.append(round(_pair_corr(hc[:-1], hc[1:]), 3))
        syn_ac1.append(round(_pair_corr(sub[:, :-1, c].ravel(), sub[:, 1:, c].ravel()), 3))
        if half_lag < max_valid_lag:
            real_ac_half.append(round(_pair_corr(hc[:-half_lag], hc[half_lag:]), 3))
            syn_ac_half.append(round(_pair_corr(sub[:, :-half_lag, c].ravel(), sub[:, half_lag:, c].ravel()), 3))
        else:
            real_ac_half.append(0.0)
            syn_ac_half.append(0.0)
        if p1 < max_valid_lag:
            real_acp.append(round(_pair_corr(hc[:-p1], hc[p1:]), 3))
            syn_acp.append(round(_pair_corr(sub[:, :-p1, c].ravel(), sub[:, p1:, c].ravel()), 3))
        else:
            real_acp.append(0.0)
            syn_acp.append(0.0)
        for lag in cand_lags:
            r_l = _pair_corr(hc[:-lag], hc[lag:])
            s_l = _pair_corr(sub[:, :-lag, c].ravel(), sub[:, lag:, c].ravel())
            acf_diffs.append(abs(s_l - r_l))

    acf_multi_lag_mae = float(np.mean(acf_diffs)) if acf_diffs else 0.0

    return {
        "syn_level_std": round(syn_level_std, 4),
        "cross_ch_corr_mae": round(cross_ch_corr_mae, 4),
        "psd_log10_mae": round(psd_log10_mae, 4),
        "acf_multi_lag_mae": round(acf_multi_lag_mae, 4),
        "boundary_jump_ratio": round(b_jump, 4),
        "syn_y_minus_x_mean_abs": round(syn_y_minus_x_mean_abs, 4),
        "syn_pairwise_l2_p10": round(pair_l2_p10, 4),
        "real_ac1": real_ac1,
        "syn_ac1": syn_ac1,
        "real_ac_p1_half": real_ac_half,
        "syn_ac_p1_half": syn_ac_half,
        "real_ac_p1": real_acp,
        "syn_ac_p1": syn_acp,
    }


def evaluate_candidate_causal_backtest(
    fn: Callable[..., np.ndarray],
    *,
    visible_series: np.ndarray,
    start_idx: int,
    init_len: int,
    step: int,
    eval_stride: int,
    p1: int,
    p2: int,
    seq_len: int,
    pred_len: int,
    n_val_syn: int = 2500,
) -> dict[str, Any]:
    """Strictly causal pure-TSTR expanding-window & equivariance Ridge-DLinear backtest over visible_series[:visible_end]."""
    assert step >= 1, "Causal backtest requires at least step >= 1"
    visible_end = start_idx + init_len + step * eval_stride
    assert len(visible_series) == visible_end, (
        f"Leakage check failed: visible_series len={len(visible_series)} != {visible_end}"
    )

    vis = visible_series[start_idx:visible_end].copy()
    sigma_vis = np.std(vis, axis=0) + 1e-5
    c_dim = vis.shape[1]
    win_len = seq_len + pred_len

    # Fold 1: Pure-TSTR cold-start generalization backtest (train strictly on synthetic windows from vis[:init_len])
    hist_k = vis[:init_len]
    mu_k = np.mean(hist_k, axis=0, keepdims=True)
    sd_k = np.std(hist_k, axis=0, keepdims=True) + 1e-5
    hk_norm = (hist_k - mu_k) / sd_k

    wins_sk, synth_sec = probe_and_synthesize(
        fn,
        hk_norm,
        start_idx=start_idx,
        p1=p1,
        p2=p2,
        seq_len=seq_len,
        pred_len=pred_len,
        n_syn=n_val_syn,
        seed=777,
    )
    w1 = _ridge_dlinear_fit(wins_sk[:, :seq_len, :], wins_sk[:, seq_len:, :], lam=1e-2, kernel_size=25)
    w1_trend_gain_mean = float(np.mean(w1[seq_len : 2 * seq_len].sum(axis=0)))
    w1_trend_weight_norm = float(np.linalg.norm(w1[seq_len : 2 * seq_len]))
    w1_bias_rms = float(np.sqrt(np.mean(w1[-1] ** 2)))

    if len(vis) - init_len >= pred_len:
        origins_f1 = list(range(init_len, len(vis) - pred_len + 1, 8))
    else:
        origins_f1 = list(range(init_len, len(vis), 8))

    f1_raw_wsum = 0.0
    f1_shift_wsum = 0.0
    f1_sign_wsum = 0.0
    f1_weight_tot = 0.0
    sq_ch_accum = np.zeros(c_dim, dtype=np.float64)
    bucket_sq: dict[str, list[float]] = {b[0]: [] for b in HORIZON_BUCKETS}

    for o in origins_f1:
        k_obs = min(pred_len, len(vis) - o)
        if k_obs <= 0:
            continue
        assert o + k_obs <= len(vis), "Fold 1 evaluation exceeded causal visible slice"
        w_o = float(k_obs)
        x_in = ((vis[o - seq_len : o] - mu_k) / sd_k)[None, :, :]
        y_true = vis[o : o + k_obs]
        pr0 = _ridge_dlinear_predict(w1, x_in, kernel_size=25)[0, :k_obs] * sd_k + mu_k
        err = (pr0 - y_true) / sigma_vis[None, :]
        sq = err**2
        f1_raw_wsum += w_o * float(np.mean(sq))
        sq_ch_accum += w_o * np.mean(sq, axis=0)
        for bname, lo, hi in HORIZON_BUCKETS:
            hi_obs = min(hi, k_obs)
            if hi_obs > lo:
                bucket_sq[bname].append(float(np.mean(sq[lo:hi_obs])))

        shift_errs = []
        for delta in (-1.2, 1.2):
            pr_d = _ridge_dlinear_predict(w1, x_in + delta, kernel_size=25)[0, :k_obs] * sd_k + mu_k
            y_d = y_true + delta * sd_k
            shift_errs.append(float(np.mean(((pr_d - y_d) / sigma_vis[None, :]) ** 2)))
        f1_shift_wsum += w_o * 0.5 * (shift_errs[0] + shift_errs[1])

        y_norm = (y_true - mu_k) / sd_k
        pr_neg = _ridge_dlinear_predict(w1, -x_in, kernel_size=25)[0, :k_obs]
        err_neg = (pr_neg - (-y_norm)) * (sd_k / sigma_vis[None, :])
        f1_sign_wsum += w_o * float(np.mean(err_neg**2))
        f1_weight_tot += w_o

    denom_f1 = max(1.0, f1_weight_tot)
    fold1_mse = f1_raw_wsum / denom_f1
    fold1_shift_eq_mse = f1_shift_wsum / denom_f1
    fold1_sign_sym_mse = f1_sign_wsum / denom_f1
    fold1_gen = 0.45 * fold1_mse + 0.40 * fold1_shift_eq_mse + 0.15 * fold1_sign_sym_mse
    per_ch_mse = [round(float(v), 5) for v in (sq_ch_accum / denom_f1)]

    # Fold 2: Pure-TSTR growing-history exact full-pred_len causal holdout
    fold2_mse: float | None = None
    fold2_shift_eq_mse: float | None = None
    if step >= 8 and (len(vis) - init_len >= pred_len + 64):
        mid = init_len + (len(vis) - init_len - pred_len) // 2
        pref = vis[:mid]
        mu_p = np.mean(pref, axis=0, keepdims=True)
        sd_p = np.std(pref, axis=0, keepdims=True) + 1e-5
        hp_norm = (pref - mu_p) / sd_p
        wins_sp, _ = probe_and_synthesize(
            fn,
            hp_norm,
            start_idx=start_idx,
            p1=p1,
            p2=p2,
            seq_len=seq_len,
            pred_len=pred_len,
            n_syn=n_val_syn,
            seed=888,
        )
        w2 = _ridge_dlinear_fit(wins_sp[:, :seq_len, :], wins_sp[:, seq_len:, :], lam=1e-2, kernel_size=25)
        sq_f2_raw: list[float] = []
        sq_f2_shift: list[float] = []
        sq_f2_sign: list[float] = []
        for o in range(mid, len(vis) - pred_len + 1, 8):
            assert o + pred_len <= len(vis), "Fold 2 evaluation exceeded causal visible slice"
            x_in2 = ((vis[o - seq_len : o] - mu_p) / sd_p)[None, :, :]
            y_true2 = vis[o : o + pred_len]
            pr2 = _ridge_dlinear_predict(w2, x_in2, kernel_size=25)[0] * sd_p + mu_p
            err2 = (pr2 - y_true2) / sigma_vis[None, :]
            sq_f2_raw.append(float(np.mean(err2**2)))

            shift_errs2 = []
            for delta in (-1.2, 1.2):
                pr2_d = _ridge_dlinear_predict(w2, x_in2 + delta, kernel_size=25)[0] * sd_p + mu_p
                y2_d = y_true2 + delta * sd_p
                shift_errs2.append(float(np.mean(((pr2_d - y2_d) / sigma_vis[None, :]) ** 2)))
            sq_f2_shift.append(0.5 * (shift_errs2[0] + shift_errs2[1]))

            y2_norm = (y_true2 - mu_p) / sd_p
            pr2_neg = _ridge_dlinear_predict(w2, -x_in2, kernel_size=25)[0]
            err2_neg = (pr2_neg - (-y2_norm)) * (sd_p / sigma_vis[None, :])
            sq_f2_sign.append(float(np.mean(err2_neg**2)))

        fold2_mse = float(np.mean(sq_f2_raw))
        fold2_shift_eq_mse = float(np.mean(sq_f2_shift))
        fold2_sign_sym_mse = float(np.mean(sq_f2_sign))
        fold2_gen = 0.45 * fold2_mse + 0.40 * fold2_shift_eq_mse + 0.15 * fold2_sign_sym_mse
        fitness = 0.65 * fold1_gen + 0.35 * fold2_gen
    else:
        fitness = fold1_gen

    audit = _structural_audit(wins_sk, hk_norm, p1=p1, p2=p2, seq_len=seq_len)
    buckets_out = {
        b: round(float(np.mean(vals)), 5) for b, vals in bucket_sq.items() if vals
    }

    return {
        "fitness": round(float(fitness), 6),
        "fold1_mse": round(fold1_mse, 6),
        "fold1_shift_eq_mse": round(fold1_shift_eq_mse, 6),
        "fold1_sign_sym_mse": round(fold1_sign_sym_mse, 6),
        "fold2_mse": round(fold2_mse, 6) if fold2_mse is not None else None,
        "fold2_shift_eq_mse": round(fold2_shift_eq_mse, 6) if fold2_shift_eq_mse is not None else None,
        "w1_trend_gain_mean": round(w1_trend_gain_mean, 4),
        "w1_trend_weight_norm": round(w1_trend_weight_norm, 4),
        "w1_bias_rms": round(w1_bias_rms, 4),
        "per_channel_mse": per_ch_mse,
        "buckets": buckets_out,
        "synth_sec": round(synth_sec, 3),
        "audit": audit,
    }


def _moving_avg_edge(arr: np.ndarray, w: int) -> np.ndarray:
    w = max(1, int(w))
    if w <= 1 or len(arr) <= 1:
        return arr.copy()
    pad_l = w // 2
    pad_r = w - 1 - pad_l
    ap = np.pad(arr, ((pad_l, pad_r), (0, 0)), mode="edge")
    cs = np.cumsum(np.pad(ap, ((1, 0), (0, 0))), axis=0)
    return (cs[w:] - cs[:-w]) / float(w)


def compute_causal_history_diagnostics(
    history_norm: np.ndarray, *, p1: int, p2: int, seq_len: int, pred_len: int
) -> dict[str, Any]:
    """Compute strictly objective descriptive diagnostics from current visible history_norm."""
    n, c_dim = history_norm.shape
    win_len = seq_len + pred_len
    nw = max(0, n - win_len + 1)
    ma_p1 = _moving_avg_edge(history_norm, p1)
    detr = history_norm - ma_p1

    channels = []
    for c in range(c_dim):
        x = history_norm[:, c]
        d = detr[:, c]
        ac1 = float(np.corrcoef(x[:-1], x[1:])[0, 1]) if np.std(x[:-1]) > 1e-6 else 0.0
        ac_p1 = (
            float(np.corrcoef(x[:-p1], x[p1:])[0, 1])
            if (n > p1 + 5 and np.std(x[:-p1]) > 1e-6)
            else 0.0
        )
        ma_var_ratio = float(np.var(ma_p1[:, c]) / (np.var(x) + 1e-8))
        detr_ac_p1 = (
            float(np.corrcoef(d[:-p1], d[p1:])[0, 1])
            if (n > p1 + 5 and np.std(d[:-p1]) > 1e-6 and np.std(d[p1:]) > 1e-6)
            else 0.0
        )
        rec_shift = float(np.mean(x[-min(n, p1) :]) - np.mean(x))
        channels.append(
            {
                "ch": c,
                "ac1": round(ac1 if math.isfinite(ac1) else 0.0, 3),
                "ac_p1": round(ac_p1 if math.isfinite(ac_p1) else 0.0, 3),
                "slow_ma_var_ratio": round(ma_var_ratio, 3),
                "detrended_lag_p1_corr": round(detr_ac_p1 if math.isfinite(detr_ac_p1) else 0.0, 3),
                "recent_level_shift": round(rec_shift, 3),
            }
        )

    return {
        "visible_len": n,
        "channels": c_dim,
        "p1": p1,
        "p2": p2,
        "real_overlapping_windows_nw": nw,
        "n_cycles_p1": round(n / float(p1), 2),
        "n_cycles_p2": round(n / float(p2), 2),
        "per_channel_profile": channels,
    }


def train_dlinear_model(
    x_train: np.ndarray,
    y_train: np.ndarray,
    *,
    c_in: int,
    seq_len: int,
    pred_len: int,
    seed: int,
    kernel_size: int = 25,
    epochs: int = 15,
    batch_size: int = 256,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
):
    """Train lt_lib DLinear from scratch with fixed seed and return (model, last_loss)."""
    if str(LT_LIB_SRC) not in sys.path:
        sys.path.insert(0, str(LT_LIB_SRC))
    import torch
    from models.dlinear.model import Model as DLinearModel

    torch.set_num_threads(4)
    torch.manual_seed(seed)
    np.random.seed(seed)

    model = DLinearModel(
        c_in=c_in,
        seq_len=seq_len,
        pred_len=pred_len,
        kernel_size=kernel_size,
        individual=False,
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    x_tensor = torch.from_numpy(x_train).float()
    y_tensor = torch.from_numpy(y_train).float()
    n_samples = x_tensor.size(0)

    gen = torch.Generator()
    gen.manual_seed(seed)

    model.train()
    last_loss = 0.0
    for _ in range(epochs):
        perm = torch.randperm(n_samples, generator=gen)
        for start in range(0, n_samples, batch_size):
            idx = perm[start : start + batch_size]
            optimizer.zero_grad()
            out = model(x_tensor[idx])
            loss = (out - y_tensor[idx]).pow(2).mean()
            loss.backward()
            optimizer.step()
            last_loss = float(loss.detach().item())

    model.eval()
    return model, last_loss


def predict_batched(model: Any, x_arr: np.ndarray, batch_size: int = 512) -> np.ndarray:
    """Run batched inference on (N, seq_len, C) returning float64 (N, pred_len, C)."""
    import torch

    preds = []
    with torch.no_grad():
        for s in range(0, len(x_arr), batch_size):
            xb = torch.from_numpy(x_arr[s : s + batch_size]).float()
            preds.append(model(xb).cpu().numpy().astype(np.float64))
    return np.concatenate(preds, axis=0)


def _get_ark_api_key() -> str:
    key = os.environ.get("ARK_API_KEY") or os.environ.get("OPENAI_API_KEY")
    if not key:
        raise EnvironmentError(
            "Missing ARK_API_KEY (or OPENAI_API_KEY) environment variable."
        )
    return key.strip()


def build_ark_client(base_url: str):
    """Initialize OpenAI-compatible client for Volcano Ark."""
    from openai import OpenAI

    return OpenAI(
        api_key=_get_ark_api_key(),
        base_url=base_url,
        timeout=90.0,
    )


def call_ark_text(
    client: Any,
    *,
    model: str,
    system_prompt: str,
    user_prompt: str,
    temperature: float = 0.3,
    max_tokens: int = 4096,
    max_retries: int = 3,
) -> tuple[str, dict[str, Any]]:
    """Call Volcano Ark model with thinking disabled and return raw content + token usage."""
    last_exc: Exception | None = None
    for attempt in range(1, max_retries + 1):
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=temperature,
                max_tokens=max_tokens,
                extra_body={"thinking": {"type": "disabled"}},
            )
            content = resp.choices[0].message.content or ""
            if not content.strip():
                raise ValueError(
                    f"Empty message.content (finish_reason={resp.choices[0].finish_reason})"
                )
            usage = {
                "prompt_tokens": getattr(resp.usage, "prompt_tokens", None),
                "completion_tokens": getattr(resp.usage, "completion_tokens", None),
                "total_tokens": getattr(resp.usage, "total_tokens", None),
            }
            return content, usage
        except Exception as exc:
            last_exc = exc
            if attempt < max_retries:
                time.sleep(1.5 * attempt)
    raise RuntimeError(f"Ark API call failed after {max_retries} attempts: {last_exc}")


def _extract_json_object(text: str) -> dict[str, Any]:
    cleaned = text.strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*\})\s*```", cleaned, flags=re.DOTALL)
    if fence_match:
        cleaned = fence_match.group(1)
    else:
        brace_start = cleaned.find("{")
        brace_end = cleaned.rfind("}")
        if brace_start != -1 and brace_end != -1 and brace_end > brace_start:
            cleaned = cleaned[brace_start : brace_end + 1]
    data = json.loads(cleaned)
    if not isinstance(data, dict):
        raise ValueError("Parsed response is not a JSON object")
    return data


def _parse_code_evolution_response(text: str) -> tuple[str, str, str]:
    """Parse DIAGNOSIS, HYPOTHESIS, and Python code block from LLM response."""
    diag_m = re.search(
        r"DIAGNOSIS:\s*(.+?)(?=\n\s*HYPOTHESIS:|\n```|\Z)",
        text,
        flags=re.DOTALL | re.IGNORECASE,
    )
    hyp_m = re.search(
        r"HYPOTHESIS:\s*(.+?)(?=\n```|\Z)",
        text,
        flags=re.DOTALL | re.IGNORECASE,
    )
    code_m = re.search(r"```(?:python)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if not code_m:
        raise ValueError("Response did not contain a ```python ... ``` code block.")
    diagnosis = diag_m.group(1).strip() if diag_m else ""
    hypothesis = hyp_m.group(1).strip() if hyp_m else ""
    code = code_m.group(1).strip() + "\n"
    return diagnosis, hypothesis, code


def run_check_api(base_url: str, model: str) -> None:
    """Verify Volcano Ark connectivity."""
    client = build_ark_client(base_url)
    candidates = [model] + [m for m in FALLBACK_MODELS if m != model]
    sys_p = 'Output ONLY valid JSON: {"status": "ok", "note": "ready"}.'
    usr_p = "Ping check."
    errors: dict[str, str] = {}
    for cand in candidates:
        try:
            txt, usage = call_ark_text(
                client,
                model=cand,
                system_prompt=sys_p,
                user_prompt=usr_p,
                temperature=0.1,
                max_tokens=256,
                max_retries=1,
            )
            parsed = _extract_json_object(txt)
            print(
                json.dumps(
                    {
                        "api_check": "PASS",
                        "base_url": base_url,
                        "resolved_model": cand,
                        "parsed": parsed,
                        "usage": usage,
                    },
                    ensure_ascii=False,
                    indent=2,
                )
            )
            return
        except Exception as exc:
            errors[cand] = str(exc)
    print(json.dumps({"api_check": "FAIL", "errors": errors}, indent=2))
    raise SystemExit(1)


def _build_code_evolution_prompt(
    *,
    ctx: WindowStepContext,
    dataset_name: str,
    ds_cfg: dict[str, Any],
    hist_diag: dict[str, Any],
    causal_fb: dict[str, Any],
    best_version: str,
    best_code: str,
    best_bt: dict[str, Any],
    archive: list[dict[str, Any]],
    seq_len: int,
    pred_len: int,
    mode: str = "refine",
    pool_leaderboard: list[dict[str, Any]] | None = None,
) -> tuple[str, str]:
    """Zero-spoiler prompt presenting purely objective causal metrics & incumbent code."""
    system_prompt = (
        "You are an autonomous Time-Series Synthesis Researcher evolving Python data-generation code "
        "to maximize the generalization accuracy of a downstream DLinear forecaster.\n\n"
        "Downstream model facts:\n"
        f"- Architecture: channel-shared DLinear(seq_len={seq_len}, pred_len={pred_len}, kernel_size=25, individual=False).\n"
        "- For each input window x of shape (seq_len, C), DLinear decomposes each channel into trend = MovingAvg25(x) "
        "and seasonal = x - trend, applies two shared linear maps across time steps (seq_len -> pred_len), and sums them.\n"
        "- At test time, every window is normalized using the causal training prefix (mu, sigma) and evaluated on unseen horizons.\n"
        "- Training-window semantics: Each output row W[i] of shape (seq_len + pred_len, C) is a complete synthetic training pair "
        "(x_i = W[i, :seq_len], y_i = W[i, seq_len:]) used to train a time-invariant sliding-window forecaster. "
        "It is NOT a single-origin forecast anchored at the end of history_norm.\n"
        "- Generalization requirements: At test time, DLinear is evaluated on unseen future windows spanning arbitrary phases, "
        "unseen baseline levels/offsets, and varying amplitudes. Therefore, synthetic windows should form a diverse, realistic "
        "distribution of continuous trajectories where x and y evolve smoothly under the same underlying stochastic dynamics "
        "(without artificial step jumps or one-sided bias offsets added only to y).\n\n"
        "Function contract you MUST satisfy:\n"
        "```python\n"
        "def synthesize_windows(\n"
        "    history_norm: np.ndarray,  # shape (N_t, C), normalized causal observed history\n"
        "    start_idx: int,\n"
        "    p1: int,                   # nominal primary period in steps\n"
        "    p2: int,                   # nominal secondary period in steps\n"
        "    seq_len: int,\n"
        "    pred_len: int,\n"
        "    n_syn: int,\n"
        "    seed: int,\n"
        ") -> np.ndarray:               # float32 array of shape (n_syn, seq_len + pred_len, C)\n"
        "```\n"
        "- Allowed libraries ONLY: `numpy`, `math`, `scipy`.\n"
        "- Performance constraint: MUST be vectorized across `n_syn` (a micro-probe with n_syn=64 must finish < 0.65s). "
        "Never write Python `for` loops over `n_syn`; short loops over `pred_len`/`seq_len` or `C` are fine.\n"
        "- Strict causality: rely only on `history_norm` and passed arguments; no file/network/external access.\n"
        "- Distribution invariance: Each output row W[i] must be drawn i.i.d. so the per-window distribution "
        "does not depend on `n_syn` (this function is invoked with varying `n_syn` from 64 up to 4096-window chunks).\n"
        "- Output ALL values finite (`np.isfinite`) and non-degenerate (`std > 1e-4`).\n\n"
        "Selection rule:\n"
        "- Your code is evaluated on a strictly causal paired TSTR backtest (`fitness`) where Ridge-DLinear models "
        "are trained purely on your synthesized windows and evaluated on causal real future horizons "
        "(`fold1_mse`, `fold2_mse`), causal translation-equivariance error under shifted inputs/targets "
        "(`fold1_shift_eq_mse`), and causal sign-symmetry error detecting spurious constant bias offsets "
        "(`fold1_sign_sym_mse`). Only a candidate that strictly beats the incumbent fitness is accepted.\n\n"
        "Required response format (strictly follow this exact structure):\n"
        "DIAGNOSIS: <2-3 sentences identifying concrete flaws in the incumbent code from the objective metrics & audit>\n"
        "HYPOTHESIS: <1-2 sentences stating the algorithmic hypothesis you are implementing>\n"
        "```python\n"
        "<complete standalone module containing `synthesize_windows`>\n"
        "```"
    )

    archive_lines = []
    for item in archive[-10:]:
        f_txt = f"{item['cand_fitness']:.4f}" if item.get("cand_fitness") is not None else "N/A"
        inc_txt = f"{item['incumbent_fitness']:.4f}" if item.get("incumbent_fitness") is not None else "N/A"
        m_tag = item.get("mode", "refine")
        line = (
            f"- Step {item['step']:02d} ({item['candidate_id']}/{m_tag}) [{item['status']}]: "
            f"fitness={f_txt} vs incumbent={inc_txt} | hyp={item['hypothesis']}"
        )
        if item.get("error"):
            line += f" | error={item['error'][:140]}"
        archive_lines.append(line)
    archive_block = "\n".join(archive_lines) if archive_lines else "(none yet — step 1 is the first evolution step)"

    action_instruction = (
        "EXPLORATION MODE: Write a fundamentally different standalone `synthesize_windows` design from scratch "
        "rather than incrementally patching the incumbent code's template. Aim to overcome any structural limitations "
        "seen in the incumbent's metrics and audit."
        if mode == "explore"
        else "Propose an improved `synthesize_windows` implementation that addresses the observed diagnostic "
        "bottlenecks and beats the incumbent on the causal backtest."
    )

    leaderboard_block = ""
    if pool_leaderboard:
        lb_lines = []
        for entry in pool_leaderboard[:5]:
            bt_e = entry["bt"]
            f2_txt = f"{bt_e['fold2_mse']:.4f}" if bt_e.get("fold2_mse") is not None else "N/A"
            sh2_txt = f"{bt_e['fold2_shift_eq_mse']:.4f}" if bt_e.get("fold2_shift_eq_mse") is not None else "N/A"
            lb_lines.append(
                f"- {entry['version']}: fitness={bt_e['fitness']:.4f} | f1={bt_e['fold1_mse']:.4f}, "
                f"sh1={bt_e['fold1_shift_eq_mse']:.4f}, f2={f2_txt}, sh2={sh2_txt} | "
                f"wt_gain={bt_e['w1_trend_gain_mean']:.3f}, wt_norm={bt_e['w1_trend_weight_norm']:.2f}"
            )
        leaderboard_block = (
            f"Accepted Pool Re-Scored at Step {ctx.step} (strictly causal):\n"
            + "\n".join(lb_lines)
            + "\n\n"
        )

    user_prompt = (
        f"Dataset: {dataset_name} ({ds_cfg['domain']}), freq={ds_cfg['freq']}, step={ctx.step}.\n"
        f"Causal Visible History Profile:\n{json.dumps(hist_diag, ensure_ascii=False, indent=2)}\n\n"
        f"Current Incumbent Version: `{best_version}`\n"
        f"Incumbent Step-{ctx.step} Causal Backtest Evaluation:\n"
        f"{json.dumps({k: v for k, v in best_bt.items() if k != 'synth_sec'}, ensure_ascii=False, indent=2)}\n\n"
        f"Incumbent Online Real-Time POGT Feedback:\n{causal_fb['summary_text']}\n\n"
        f"{leaderboard_block}"
        f"Evolution Archive (most recent 10 attempts):\n{archive_block}\n\n"
        f"Current Incumbent Code (`{best_version}`):\n```python\n{best_code.strip()}\n```\n\n"
        f"{action_instruction}"
    )
    return system_prompt, user_prompt


def _attempt_compile_and_eval_candidate(
    *,
    code_str: str,
    visible_series: np.ndarray,
    start_idx: int,
    init_len: int,
    step: int,
    eval_stride: int,
    p1: int,
    p2: int,
    seq_len: int,
    pred_len: int,
    n_val_syn: int,
) -> tuple[Callable[..., np.ndarray], dict[str, Any]]:
    fn = compile_synthesizer(code_str)
    bt = evaluate_candidate_causal_backtest(
        fn,
        visible_series=visible_series,
        start_idx=start_idx,
        init_len=init_len,
        step=step,
        eval_stride=eval_stride,
        p1=p1,
        p2=p2,
        seq_len=seq_len,
        pred_len=pred_len,
        n_val_syn=n_val_syn,
    )
    return fn, bt


def _summarize_steps(records: list[dict[str, Any]], norm_scale: np.ndarray) -> dict[str, Any]:
    """Compute overall, 3-phase (Early/Mid/Late), and horizon-bucket metrics."""
    n = len(records)
    if n == 0:
        return {}

    def _agg(sub: list[dict[str, Any]], key: str = "dlinear_eval") -> dict[str, Any]:
        std_mse = float(np.mean([r[key]["std_mse"] for r in sub]))
        std_mae = float(np.mean([r[key]["std_mae"] for r in sub]))
        raw_mse = float(np.mean([r[key]["raw_mse"] for r in sub]))
        raw_mae = float(np.mean([r[key]["raw_mae"] for r in sub]))
        raw_rmse = float(np.sqrt(raw_mse))
        dir_acc = float(np.mean([r[key]["dir_acc"] for r in sub]))
        bias_std = float(np.mean([r[key]["bias_std"] for r in sub]))

        buckets: dict[str, dict[str, float]] = {}
        for bname, _, _ in HORIZON_BUCKETS:
            if all(bname in r[key].get("buckets", {}) for r in sub):
                buckets[bname] = {
                    "std_mse": round(float(np.mean([r[key]["buckets"][bname]["std_mse"] for r in sub])), 6),
                    "std_mae": round(float(np.mean([r[key]["buckets"][bname]["std_mae"] for r in sub])), 6),
                    "raw_mae": round(float(np.mean([r[key]["buckets"][bname]["raw_mae"] for r in sub])), 4),
                    "dir_acc": round(float(np.mean([r[key]["buckets"][bname]["dir_acc"] for r in sub])), 4),
                }

        return {
            "count": len(sub),
            "std_mse": round(std_mse, 6),
            "std_mae": round(std_mae, 6),
            "raw_mae": round(raw_mae, 4),
            "raw_rmse": round(raw_rmse, 4),
            "raw_mse": round(raw_mse, 4),
            "dir_acc": round(dir_acc, 4),
            "bias_std": round(bias_std, 4),
            "buckets": buckets,
        }

    third = max(1, n // 3)
    phases = {
        "early": _agg(records[:third]),
        "mid": _agg(records[third : 2 * third]),
        "late": _agg(records[2 * third :]),
    }

    return {
        "n_steps": n,
        "norm_scale": [round(float(v), 6) for v in norm_scale],
        "overall": _agg(records),
        "phases": phases,
    }


def _resolve_run_settings(args: argparse.Namespace) -> tuple[Path, int, int, int, int, dict[str, Any], Path]:
    ds_cfg = DATASET_REGISTRY[args.dataset]
    data_dir = Path(args.data_dir) if args.data_dir is not None else ds_cfg["data_dir"]
    start_idx = args.start_idx if args.start_idx is not None else int(ds_cfg["start_idx"])
    p1 = args.p1 if args.p1 is not None else int(ds_cfg["p1"])
    p2 = args.p2 if args.p2 is not None else int(ds_cfg["p2"])
    test_region_start = int(ds_cfg["test_region_start"])
    out_dir = (
        Path(args.output_dir)
        if args.output_dir is not None
        else DEFAULT_OUTPUT_ROOT / f"{args.dataset}_K{args.k_init}"
    )
    return data_dir, start_idx, p1, p2, test_region_start, ds_cfg, out_dir


def run_stage1_baseline(args: argparse.Namespace) -> None:
    """Run Stage 1 strictly causal continuous-window baseline (pre-test region)."""
    data_dir, start_idx, p1, p2, test_region_start, ds_cfg, out_dir = _resolve_run_settings(args)
    series, meta = load_series_and_meta(data_dir)
    norm_scale = np.asarray(meta["normalization_scale"], dtype=np.float64)
    c_in = series.shape[1]
    init_len = args.seq_len + args.pred_len + args.k_init - 1

    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "baseline_steps.jsonl"
    summary_path = out_dir / "baseline_summary.json"

    records: list[dict[str, Any]] = []
    with log_path.open("w", encoding="utf-8") as handle:
        for step in range(args.n_steps):
            visible_end = start_idx + init_len + step * args.eval_stride
            visible_series = series[:visible_end].copy()
            ctx = build_causal_step_context(
                visible_series,
                step=step,
                start_idx=start_idx,
                init_len=init_len,
                seq_len=args.seq_len,
                pred_len=args.pred_len,
                eval_stride=args.eval_stride,
                test_region_start=test_region_start,
            )
            model, train_loss = train_dlinear_model(
                ctx.x_real,
                ctx.y_real,
                c_in=c_in,
                seq_len=args.seq_len,
                pred_len=args.pred_len,
                seed=args.seed,
                kernel_size=args.kernel_size,
                epochs=args.base_epochs,
                batch_size=args.base_batch_size,
                lr=args.base_lr,
                weight_decay=args.weight_decay,
            )
            pred_norm = predict_batched(model, ctx.x_eval, batch_size=1)[0]
            pred_raw = pred_norm * ctx.sigma_t + ctx.mu_t

            truth_raw = series[ctx.target_start : ctx.target_end]
            dlinear_eval = evaluate_prediction_vs_truth(
                pred_raw=pred_raw,
                truth_raw=truth_raw,
                anchor_raw=ctx.history_raw[-1],
                norm_scale=norm_scale,
            )

            rec = {
                "step": step,
                "dataset": args.dataset,
                "k_init": args.k_init,
                "visible_range": [ctx.start_idx, ctx.visible_end],
                "target_range": [ctx.target_start, ctx.target_end],
                "history_len": int(len(ctx.history_raw)),
                "n_real_windows": int(len(ctx.x_real)),
                "train_loss": round(train_loss, 6),
                "dlinear_eval": dlinear_eval,
            }
            records.append(rec)
            handle.write(json.dumps(rec, ensure_ascii=False) + "\n")
            handle.flush()

            print(
                f"[Stage1 Baseline {args.dataset} K={args.k_init} step {step:02d}] "
                f"vis=[{ctx.start_idx},{ctx.visible_end}) nw={len(ctx.x_real)} "
                f"std_mse={dlinear_eval['std_mse']:.4f} std_mae={dlinear_eval['std_mae']:.4f}"
            )

    summary = _summarize_steps(records, norm_scale)
    summary["config"] = {
        "dataset": args.dataset,
        "channels": c_in,
        "p1": p1,
        "p2": p2,
        "domain": ds_cfg["domain"],
        "freq": ds_cfg["freq"],
        "start_idx": start_idx,
        "test_region_start": test_region_start,
        "k_init": args.k_init,
        "init_len": init_len,
        "seq_len": args.seq_len,
        "pred_len": args.pred_len,
        "eval_stride": args.eval_stride,
        "n_steps": args.n_steps,
        "seed": args.seed,
    }
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[{args.dataset} K={args.k_init}] Stage1 Baseline Overall:", json.dumps(summary["overall"], indent=2))


def run_stage1_agent(args: argparse.Namespace) -> None:
    """Run Stage 1 Online Code-Evolving Synthesis Agent (CodeEvo-TS)."""
    data_dir, start_idx, p1, p2, test_region_start, ds_cfg, out_dir = _resolve_run_settings(args)
    series, meta = load_series_and_meta(data_dir)
    norm_scale = np.asarray(meta["normalization_scale"], dtype=np.float64)
    c_in = series.shape[1]
    init_len = args.seq_len + args.pred_len + args.k_init - 1

    out_dir.mkdir(parents=True, exist_ok=True)
    versions_dir = out_dir / "code_versions"
    versions_dir.mkdir(parents=True, exist_ok=True)

    log_path = out_dir / "agent_steps.jsonl"
    traj_path = out_dir / "agent_trajectories.npz"
    summary_path = out_dir / "agent_summary.json"
    evolved_path = out_dir / "evolved_synthesizer.py"

    client = build_ark_client(args.base_url)

    records: list[dict[str, Any]] = []
    past_forecasts: list[dict[str, Any]] = []
    evolution_archive: list[dict[str, Any]] = []

    best_code = SEED_SYNTHESIZER_CODE
    best_version = "v0"
    accepted_pool: dict[str, str] = {"v0": SEED_SYNTHESIZER_CODE}
    consecutive_rejects = 0
    (versions_dir / "v0_seed.py").write_text(SEED_SYNTHESIZER_CODE, encoding="utf-8")

    with log_path.open("w", encoding="utf-8") as handle:
        for step in range(args.n_steps):
            visible_end = start_idx + init_len + step * args.eval_stride
            visible_series = series[:visible_end].copy()

            ctx = build_causal_step_context(
                visible_series,
                step=step,
                start_idx=start_idx,
                init_len=init_len,
                seq_len=args.seq_len,
                pred_len=args.pred_len,
                eval_stride=args.eval_stride,
                test_region_start=test_region_start,
            )
            hist_diag = compute_causal_history_diagnostics(
                ctx.history_norm,
                p1=p1,
                p2=p2,
                seq_len=args.seq_len,
                pred_len=args.pred_len,
            )
            causal_fb = collect_causal_feedback(
                visible_series=visible_series,
                past_forecasts=past_forecasts,
                start_idx=start_idx,
                eval_stride=args.eval_stride,
                pred_len=args.pred_len,
                channels=c_in,
            )

            evo_info: dict[str, Any]
            if step == 0:
                best_fn = compile_synthesizer(best_code)
                evo_info = {
                    "candidate_id": "v0",
                    "status": "SEED",
                    "active_version": best_version,
                    "incumbent_fitness": None,
                    "cand_fitness": None,
                    "diagnosis": "Cold-start step 0: using minimal naive v0 seed synthesizer before any feedback.",
                    "hypothesis": "Establish genuine naive cold-start synthesis baseline at t=0.",
                    "error": None,
                    "usage": {},
                }
            else:
                if step == 1:
                    vers_to_score = ["v0"]
                else:
                    recent_non_v0 = [v for v in accepted_pool.keys() if v != "v0" and v != best_version][-5:]
                    vers_to_score = [best_version] + recent_non_v0

                scored_pool: list[dict[str, Any]] = []
                for ver_s in vers_to_score:
                    fn_s = compile_synthesizer(accepted_pool[ver_s])
                    bt_s = evaluate_candidate_causal_backtest(
                        fn_s,
                        visible_series=visible_series,
                        start_idx=start_idx,
                        init_len=init_len,
                        step=step,
                        eval_stride=args.eval_stride,
                        p1=p1,
                        p2=p2,
                        seq_len=args.seq_len,
                        pred_len=args.pred_len,
                        n_val_syn=args.n_val_syn,
                    )
                    scored_pool.append({"version": ver_s, "fn": fn_s, "bt": bt_s})

                scored_pool.sort(key=lambda e: e["bt"]["fitness"])
                current_inc_entry = next(e for e in scored_pool if e["version"] == best_version)
                top_entry = scored_pool[0]
                if top_entry["version"] != best_version and top_entry["bt"]["fitness"] < current_inc_entry["bt"]["fitness"]:
                    best_version = top_entry["version"]
                    best_code = accepted_pool[best_version]
                    inc_fn = top_entry["fn"]
                    best_bt = top_entry["bt"]
                    print(
                        f"[Stage1 CodeEvo {args.dataset} K={args.k_init} step {step:02d}] "
                        f"synced incumbent -> {best_version} (fitness={best_bt['fitness']:.4f})"
                    )
                else:
                    inc_fn = current_inc_entry["fn"]
                    best_bt = current_inc_entry["bt"]

                pool_leaderboard = [{"version": e["version"], "bt": e["bt"]} for e in scored_pool]

                if step in (1, 2) or consecutive_rejects >= 2:
                    cand_specs = [("refine", f"v{step}a"), ("explore", f"v{step}b")]
                else:
                    cand_specs = [("refine", f"v{step}")]

                total_usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
                attempts: list[dict[str, Any]] = []
                for mode, cid in cand_specs:
                    sys_prompt, usr_prompt = _build_code_evolution_prompt(
                        ctx=ctx,
                        dataset_name=args.dataset,
                        ds_cfg=ds_cfg,
                        hist_diag=hist_diag,
                        causal_fb=causal_fb,
                        best_version=best_version,
                        best_code=best_code,
                        best_bt=best_bt,
                        archive=evolution_archive,
                        seq_len=args.seq_len,
                        pred_len=args.pred_len,
                        mode=mode,
                        pool_leaderboard=pool_leaderboard,
                    )
                    temp = args.temperature if mode == "refine" else min(0.65, args.temperature + 0.25)
                    diag, hyp, c_code, c_bt, c_fn, c_err = "", "", "", None, None, None
                    try:
                        raw_txt, u1 = call_ark_text(
                            client,
                            model=args.model,
                            system_prompt=sys_prompt,
                            user_prompt=usr_prompt,
                            temperature=temp,
                            max_tokens=4096,
                        )
                        for k_u in total_usage:
                            total_usage[k_u] += int(u1.get(k_u) or 0)
                        diag, hyp, c_code = _parse_code_evolution_response(raw_txt)
                        c_fn, c_bt = _attempt_compile_and_eval_candidate(
                            code_str=c_code,
                            visible_series=visible_series,
                            start_idx=start_idx,
                            init_len=init_len,
                            step=step,
                            eval_stride=args.eval_stride,
                            p1=p1,
                            p2=p2,
                            seq_len=args.seq_len,
                            pred_len=args.pred_len,
                            n_val_syn=args.n_val_syn,
                        )
                    except Exception as exc1:
                        first_err = f"{type(exc1).__name__}: {exc1}"
                        try:
                            repair_prompt = (
                                f"Your proposed `{cid}` ({mode}) code failed validation with error:\n{first_err}\n\n"
                                f"Broken code:\n```python\n{c_code if c_code else '(parse failed)'}\n```\n\n"
                                f"Fix the bug cleanly and return DIAGNOSIS, HYPOTHESIS, and a corrected ```python``` block "
                                f"(vectorized over n_syn so n_syn=64 finishes < 0.65s)."
                            )
                            raw_txt2, u2 = call_ark_text(
                                client,
                                model=args.model,
                                system_prompt=sys_prompt,
                                user_prompt=repair_prompt,
                                temperature=0.2,
                                max_tokens=4096,
                            )
                            for k_u in total_usage:
                                total_usage[k_u] += int(u2.get(k_u) or 0)
                            d2, h2, c_code = _parse_code_evolution_response(raw_txt2)
                            diag = diag or d2
                            hyp = hyp or h2
                            c_fn, c_bt = _attempt_compile_and_eval_candidate(
                                code_str=c_code,
                                visible_series=visible_series,
                                start_idx=start_idx,
                                init_len=init_len,
                                step=step,
                                eval_stride=args.eval_stride,
                                p1=p1,
                                p2=p2,
                                seq_len=args.seq_len,
                                pred_len=args.pred_len,
                                n_val_syn=args.n_val_syn,
                            )
                        except Exception as exc2:
                            c_err = f"repair_failed: {type(exc2).__name__}: {exc2} (initial: {first_err})"
                            c_bt = None
                            c_fn = None

                    attempts.append(
                        {
                            "candidate_id": cid,
                            "mode": mode,
                            "diagnosis": diag,
                            "hypothesis": hyp,
                            "code": c_code,
                            "bt": c_bt,
                            "fn": c_fn,
                            "error": c_err,
                        }
                    )

                valid_attempts = [a for a in attempts if a["bt"] is not None]
                chosen = (
                    min(valid_attempts, key=lambda a: a["bt"]["fitness"])
                    if valid_attempts
                    else attempts[0]
                )
                cand_id = chosen["candidate_id"]
                cand_bt = chosen["bt"]
                cand_code = chosen["code"]
                cand_fn = chosen["fn"]
                diagnosis = chosen["diagnosis"]
                hypothesis = chosen["hypothesis"]
                err_msg = chosen["error"]

                if cand_bt is not None and cand_bt["fitness"] < best_bt["fitness"] * 0.998:
                    status = "ACCEPTED"
                    best_code = cand_code
                    best_version = cand_id
                    best_fn = cand_fn
                    accepted_pool[cand_id] = cand_code
                    consecutive_rejects = 0
                    (versions_dir / f"{cand_id}_accepted.py").write_text(cand_code, encoding="utf-8")
                    for a in attempts:
                        if a["candidate_id"] != cand_id and a["code"]:
                            tag = "rejected" if a["bt"] is not None else "error"
                            (versions_dir / f"{a['candidate_id']}_{tag}.py").write_text(a["code"], encoding="utf-8")
                elif valid_attempts:
                    status = "REJECTED"
                    best_fn = inc_fn
                    consecutive_rejects += 1
                    for a in attempts:
                        if a["code"]:
                            tag = "rejected" if a["bt"] is not None else "error"
                            (versions_dir / f"{a['candidate_id']}_{tag}.py").write_text(a["code"], encoding="utf-8")
                else:
                    status = "ERROR"
                    best_fn = inc_fn
                    consecutive_rejects += 1
                    for a in attempts:
                        if a["code"]:
                            (versions_dir / f"{a['candidate_id']}_error.py").write_text(a["code"], encoding="utf-8")

                for a in attempts:
                    if a["bt"] is None:
                        a_status = "ERROR"
                    elif status == "ACCEPTED" and a["candidate_id"] == cand_id:
                        a_status = "ACCEPTED"
                    else:
                        a_status = "REJECTED"
                    evolution_archive.append(
                        {
                            "step": step,
                            "candidate_id": a["candidate_id"],
                            "mode": a["mode"],
                            "status": a_status,
                            "incumbent_fitness": best_bt["fitness"],
                            "cand_fitness": a["bt"]["fitness"] if a["bt"] else None,
                            "hypothesis": a["hypothesis"][:240],
                            "error": a["error"],
                        }
                    )

                evo_info = {
                    "candidate_id": cand_id,
                    "status": status,
                    "active_version": best_version,
                    "incumbent_fitness": best_bt["fitness"],
                    "cand_fitness": cand_bt["fitness"] if cand_bt else None,
                    "incumbent_backtest": best_bt,
                    "cand_backtest": cand_bt,
                    "diagnosis": diagnosis,
                    "hypothesis": hypothesis,
                    "error": err_msg,
                    "usage": total_usage,
                    "candidates": [
                        {
                            "candidate_id": a["candidate_id"],
                            "mode": a["mode"],
                            "cand_fitness": a["bt"]["fitness"] if a["bt"] else None,
                            "hypothesis": a["hypothesis"][:240],
                            "error": a["error"],
                        }
                        for a in attempts
                    ],
                }

            # Generate n_syn_online windows with currently active best synthesizer & train actual PyTorch DLinear
            wins_syn, synth_sec = probe_and_synthesize(
                best_fn,
                ctx.history_norm,
                start_idx=ctx.start_idx,
                p1=p1,
                p2=p2,
                seq_len=args.seq_len,
                pred_len=args.pred_len,
                n_syn=args.n_syn_online,
                seed=args.seed + step * 997,
            )
            x_syn = wins_syn[:, : args.seq_len, :]
            y_syn = wins_syn[:, args.seq_len :, :]
            x_all = np.concatenate([ctx.x_real, x_syn], axis=0)
            y_all = np.concatenate([ctx.y_real, y_syn], axis=0)

            model, train_loss = train_dlinear_model(
                x_all,
                y_all,
                c_in=c_in,
                seq_len=args.seq_len,
                pred_len=args.pred_len,
                seed=args.seed,
                kernel_size=args.kernel_size,
                epochs=args.online_epochs,
                batch_size=args.online_batch_size,
                lr=args.online_lr,
                weight_decay=args.weight_decay,
            )
            pred_norm = predict_batched(model, ctx.x_eval, batch_size=1)[0]
            pred_raw = pred_norm * ctx.sigma_t + ctx.mu_t

            past_forecasts.append(
                {
                    "step": step,
                    "target_start": ctx.target_start,
                    "pred_raw": pred_raw.copy(),
                    "y_last_raw": ctx.history_raw[-1].copy(),
                    "mu_t": ctx.mu_t.copy(),
                    "sigma_t": ctx.sigma_t.copy(),
                }
            )
            np.savez(
                traj_path,
                preds=np.stack([pf["pred_raw"] for pf in past_forecasts], axis=0).astype(np.float32),
                y_last=np.stack([pf["y_last_raw"] for pf in past_forecasts], axis=0).astype(np.float32),
                mu=np.concatenate([pf["mu_t"] for pf in past_forecasts], axis=0).astype(np.float32),
                sigma=np.concatenate([pf["sigma_t"] for pf in past_forecasts], axis=0).astype(np.float32),
            )

            truth_raw = series[ctx.target_start : ctx.target_end]
            dlinear_eval = evaluate_prediction_vs_truth(
                pred_raw=pred_raw,
                truth_raw=truth_raw,
                anchor_raw=ctx.history_raw[-1],
                norm_scale=norm_scale,
            )

            rec = {
                "step": step,
                "dataset": args.dataset,
                "k_init": args.k_init,
                "visible_range": [ctx.start_idx, ctx.visible_end],
                "target_range": [ctx.target_start, ctx.target_end],
                "history_len": int(len(ctx.history_raw)),
                "n_real_windows": int(len(ctx.x_real)),
                "n_syn_windows": int(len(x_syn)),
                "online_synth_sec": round(synth_sec, 3),
                "train_loss": round(train_loss, 6),
                "evolution": evo_info,
                "dlinear_eval": dlinear_eval,
            }
            records.append(rec)
            handle.write(json.dumps(rec, ensure_ascii=False) + "\n")
            handle.flush()

            cand_f_str = (
                f"{evo_info['cand_fitness']:.4f}"
                if evo_info["cand_fitness"] is not None
                else ("ERR" if evo_info["status"] == "ERROR" else "SEED")
            )
            inc_f_str = (
                f"{evo_info['incumbent_fitness']:.4f}"
                if evo_info["incumbent_fitness"] is not None
                else "N/A"
            )
            print(
                f"[Stage1 CodeEvo {args.dataset} K={args.k_init} step {step:02d}] "
                f"vis=[{ctx.start_idx},{ctx.visible_end}) status={evo_info['status']:8s} "
                f"active={evo_info['active_version']:3s} bt(cand={cand_f_str} vs inc={inc_f_str}) | "
                f"step_std_mse={dlinear_eval['std_mse']:.4f}"
            )

    # End-of-Stage-1 strictly causal final selection across ALL accepted versions on full Stage 1 pre-test slice
    final_step = args.n_steps - 1
    final_visible_end = start_idx + init_len + final_step * args.eval_stride
    final_vis_series = series[:final_visible_end].copy()
    final_eval_scores: dict[str, float] = {}
    best_final_ver = best_version
    best_final_score = float("inf")
    for ver, code_txt in accepted_pool.items():
        fn_v = compile_synthesizer(code_txt)
        bt_v = evaluate_candidate_causal_backtest(
            fn_v,
            visible_series=final_vis_series,
            start_idx=start_idx,
            init_len=init_len,
            step=final_step,
            eval_stride=args.eval_stride,
            p1=p1,
            p2=p2,
            seq_len=args.seq_len,
            pred_len=args.pred_len,
            n_val_syn=args.n_val_syn,
        )
        final_eval_scores[ver] = bt_v["fitness"]
        if bt_v["fitness"] < best_final_score:
            best_final_score = bt_v["fitness"]
            best_final_ver = ver

    final_evolved_code = accepted_pool[best_final_ver]
    evolved_path.write_text(final_evolved_code, encoding="utf-8")

    summary = _summarize_steps(records, norm_scale)
    summary["evolution_summary"] = {
        "accepted_versions": list(accepted_pool.keys()),
        "n_accepted": len(accepted_pool) - 1,
        "final_selected_version": best_final_ver,
        "final_causal_backtest_scores": final_eval_scores,
        "archive": evolution_archive,
    }
    summary["config"] = {
        "dataset": args.dataset,
        "channels": c_in,
        "p1": p1,
        "p2": p2,
        "model": args.model,
        "base_url": args.base_url,
        "start_idx": start_idx,
        "test_region_start": test_region_start,
        "k_init": args.k_init,
        "init_len": init_len,
        "seq_len": args.seq_len,
        "pred_len": args.pred_len,
        "eval_stride": args.eval_stride,
        "n_steps": args.n_steps,
        "n_syn_online": args.n_syn_online,
        "n_val_syn": args.n_val_syn,
        "seed": args.seed,
    }
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"\n[{args.dataset} K={args.k_init}] Stage1 CodeEvo Overall ({best_final_ver} selected, "
        f"{len(accepted_pool)-1} upgrades accepted):",
        json.dumps(summary["overall"], indent=2),
    )


def _evaluate_model_on_test_suites(
    *,
    model: Any,
    c_mu: np.ndarray,
    c_sd: np.ndarray,
    test_raw: np.ndarray,
    cont_test_raw: np.ndarray,
    meta_mu: np.ndarray,
    meta_sd: np.ndarray,
    seq_len: int,
) -> dict[str, Any]:
    """Evaluate trained DLinear model on official test.npy (100) and entire continuous test region."""
    c_mu_3d = np.asarray(c_mu, dtype=np.float64).reshape(1, 1, -1)
    c_sd_3d = np.asarray(c_sd, dtype=np.float64).reshape(1, 1, -1)
    meta_sd_3d = np.asarray(meta_sd, dtype=np.float64).reshape(1, 1, -1)

    results: dict[str, Any] = {}
    for suite_name, arr_raw in (("test_npy_100", test_raw), ("continuous_test_region", cont_test_raw)):
        x_in = ((arr_raw[:, :seq_len, :] - c_mu_3d) / c_sd_3d).astype(np.float32)
        pred_norm = predict_batched(model, x_in, batch_size=512)
        pred_raw = pred_norm * c_sd_3d + c_mu_3d
        truth_raw = arr_raw[:, seq_len:, :]

        err_raw = pred_raw - truth_raw
        err_std = err_raw / meta_sd_3d
        anchor_raw = arr_raw[:, seq_len - 1 : seq_len, :]
        true_delta = truth_raw - anchor_raw
        pred_delta = pred_raw - anchor_raw
        dir_acc = float(
            np.mean(
                ((true_delta * pred_delta) > 0)
                | ((np.abs(true_delta) < 1e-6) & (np.abs(pred_delta) < 1e-6))
            )
        )

        buckets = {}
        for bname, lo, hi in HORIZON_BUCKETS:
            b_std = err_std[:, lo:hi, :]
            buckets[bname] = {
                "std_mse": round(float(np.mean(b_std**2)), 6),
                "std_mae": round(float(np.mean(np.abs(b_std))), 6),
            }

        results[suite_name] = {
            "n_windows": int(len(arr_raw)),
            "std_mse": round(float(np.mean(err_std**2)), 6),
            "std_mae": round(float(np.mean(np.abs(err_std))), 6),
            "raw_mae": round(float(np.mean(np.abs(err_raw))), 4),
            "raw_rmse": round(float(np.sqrt(np.mean(err_raw**2))), 4),
            "dir_acc": round(dir_acc, 4),
            "per_channel_std_mse": [round(float(v), 5) for v in np.mean(err_std**2, axis=(0, 1))],
            "buckets": buckets,
        }
    return results


def run_stage2_fullscale(args: argparse.Namespace) -> None:
    """Synthesize n_target windows using evolved_synthesizer.py and evaluate all 5 models."""
    data_dir, start_idx, p1, p2, _, _, out_dir = _resolve_run_settings(args)
    series, meta = load_series_and_meta(data_dir)
    meta_mu = np.asarray(meta["normalization_mean"], dtype=np.float64)
    meta_sd = np.asarray(meta["normalization_scale"], dtype=np.float64)
    n_target = int(meta["n_target"])
    c_in = series.shape[1]
    win_len = args.seq_len + args.pred_len
    init_len = win_len + args.k_init - 1

    evolved_path = out_dir / "evolved_synthesizer.py"
    summary_path = out_dir / "agent_summary.json"
    if not evolved_path.is_file():
        raise FileNotFoundError(f"Missing evolved_synthesizer.py at {evolved_path}")
    evolved_code = evolved_path.read_text(encoding="utf-8")
    evolved_fn = compile_synthesizer(evolved_code)

    agent_summary = json.loads(summary_path.read_text(encoding="utf-8"))
    selected_ver = agent_summary["evolution_summary"]["final_selected_version"]
    agent_records = [
        json.loads(line)
        for line in (out_dir / "agent_steps.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    stage1_visible_end = int(agent_records[-1]["visible_range"][1])

    test_win_std = np.load(data_dir / "test.npy").astype(np.float64)
    test_raw = test_win_std * meta_sd[None, None, :] + meta_mu[None, None, :]
    test_idx = np.load(data_dir / "test_idx.npy")
    test_region_start = int(test_idx.min())
    assert stage1_visible_end + args.pred_len <= test_region_start, (
        f"Leakage check failed: Stage 1 visible_end={stage1_visible_end} overlaps test_region_start={test_region_start}"
    )

    cont_len = len(series) - test_region_start - win_len + 1
    cont_idx = np.arange(win_len)[None, :] + (test_region_start + np.arange(cont_len))[:, None]
    cont_test_raw = series[cont_idx]

    def _build_windows_from_slice(hist_raw: np.ndarray):
        mu_c = np.mean(hist_raw, axis=0, keepdims=True)
        sd_c = np.std(hist_raw, axis=0, keepdims=True) + 1e-5
        h_norm = (hist_raw - mu_c) / sd_c
        nw = len(h_norm) - win_len + 1
        idx_a = np.arange(win_len)[None, :] + np.arange(nw)[:, None]
        wins = h_norm[idx_a]
        return (
            wins[:, : args.seq_len, :].astype(np.float32),
            wins[:, args.seq_len :, :].astype(np.float32),
            h_norm,
            mu_c,
            sd_c,
        )

    hist_k = series[start_idx : start_idx + init_len].copy()
    x_real_k, y_real_k, h_norm_k, mu_k, sd_k = _build_windows_from_slice(hist_k)
    assert len(x_real_k) == args.k_init

    hist_s1 = series[start_idx:stage1_visible_end].copy()
    x_real_s1, y_real_s1, h_norm_s1, mu_s1, sd_s1 = _build_windows_from_slice(hist_s1)

    model_results: dict[str, Any] = {}

    # 1. ColdStart_K_Baseline
    t0 = time.time()
    m_k, _ = train_dlinear_model(
        x_real_k,
        y_real_k,
        c_in=c_in,
        seq_len=args.seq_len,
        pred_len=args.pred_len,
        seed=args.seed,
        kernel_size=args.kernel_size,
        epochs=args.base_epochs,
        batch_size=min(args.base_batch_size, len(x_real_k)),
        lr=args.base_lr,
        weight_decay=args.weight_decay,
    )
    res_k = _evaluate_model_on_test_suites(
        model=m_k,
        c_mu=mu_k[0],
        c_sd=sd_k[0],
        test_raw=test_raw,
        cont_test_raw=cont_test_raw,
        meta_mu=meta_mu,
        meta_sd=meta_sd,
        seq_len=args.seq_len,
    )
    res_k.update({"n_train_real": int(len(x_real_k)), "n_train_syn": 0, "elapsed_sec": round(time.time() - t0, 2)})
    model_results["ColdStart_K_Baseline"] = res_k

    # 2. Stage1_Continuous_Baseline
    t0 = time.time()
    m_s1, _ = train_dlinear_model(
        x_real_s1,
        y_real_s1,
        c_in=c_in,
        seq_len=args.seq_len,
        pred_len=args.pred_len,
        seed=args.seed,
        kernel_size=args.kernel_size,
        epochs=args.base_epochs,
        batch_size=args.base_batch_size,
        lr=args.base_lr,
        weight_decay=args.weight_decay,
    )
    res_s1 = _evaluate_model_on_test_suites(
        model=m_s1,
        c_mu=mu_s1[0],
        c_sd=sd_s1[0],
        test_raw=test_raw,
        cont_test_raw=cont_test_raw,
        meta_mu=meta_mu,
        meta_sd=meta_sd,
        seq_len=args.seq_len,
    )
    res_s1.update({"n_train_real": int(len(x_real_s1)), "n_train_syn": 0, "elapsed_sec": round(time.time() - t0, 2)})
    model_results["Stage1_Continuous_Baseline"] = res_s1

    # 3. Agent_CodeEvo_FullScale_K (K real + n_target synthetic from K history using evolved_synthesizer.py)
    t0 = time.time()
    wins_syn_k, _ = probe_and_synthesize(
        evolved_fn,
        h_norm_k,
        start_idx=start_idx,
        p1=p1,
        p2=p2,
        seq_len=args.seq_len,
        pred_len=args.pred_len,
        n_syn=n_target,
        seed=args.seed + 1001,
    )
    m_ag_k, _ = train_dlinear_model(
        np.concatenate([x_real_k, wins_syn_k[:, : args.seq_len, :]], axis=0),
        np.concatenate([y_real_k, wins_syn_k[:, args.seq_len :, :]], axis=0),
        c_in=c_in,
        seq_len=args.seq_len,
        pred_len=args.pred_len,
        seed=args.seed,
        kernel_size=args.kernel_size,
        epochs=args.fullscale_epochs,
        batch_size=args.fullscale_batch_size,
        lr=args.fullscale_lr,
        weight_decay=args.weight_decay,
    )
    res_ag_k = _evaluate_model_on_test_suites(
        model=m_ag_k,
        c_mu=mu_k[0],
        c_sd=sd_k[0],
        test_raw=test_raw,
        cont_test_raw=cont_test_raw,
        meta_mu=meta_mu,
        meta_sd=meta_sd,
        seq_len=args.seq_len,
    )
    res_ag_k.update({"n_train_real": int(len(x_real_k)), "n_train_syn": int(n_target), "elapsed_sec": round(time.time() - t0, 2)})
    model_results["Agent_CodeEvo_FullScale_K"] = res_ag_k

    # 4. Agent_CodeEvo_FullScale_Stage1 (Stage-1 real + n_target synthetic from Stage-1 history using evolved_synthesizer.py)
    t0 = time.time()
    wins_syn_s1, _ = probe_and_synthesize(
        evolved_fn,
        h_norm_s1,
        start_idx=start_idx,
        p1=p1,
        p2=p2,
        seq_len=args.seq_len,
        pred_len=args.pred_len,
        n_syn=n_target,
        seed=args.seed + 2002,
    )
    m_ag_s1, _ = train_dlinear_model(
        np.concatenate([x_real_s1, wins_syn_s1[:, : args.seq_len, :]], axis=0),
        np.concatenate([y_real_s1, wins_syn_s1[:, args.seq_len :, :]], axis=0),
        c_in=c_in,
        seq_len=args.seq_len,
        pred_len=args.pred_len,
        seed=args.seed,
        kernel_size=args.kernel_size,
        epochs=args.fullscale_epochs,
        batch_size=args.fullscale_batch_size,
        lr=args.fullscale_lr,
        weight_decay=args.weight_decay,
    )
    res_ag_s1 = _evaluate_model_on_test_suites(
        model=m_ag_s1,
        c_mu=mu_s1[0],
        c_sd=sd_s1[0],
        test_raw=test_raw,
        cont_test_raw=cont_test_raw,
        meta_mu=meta_mu,
        meta_sd=meta_sd,
        seq_len=args.seq_len,
    )
    res_ag_s1.update({"n_train_real": int(len(x_real_s1)), "n_train_syn": int(n_target), "elapsed_sec": round(time.time() - t0, 2)})
    model_results["Agent_CodeEvo_FullScale_Stage1"] = res_ag_s1

    # 5. Oracle_FullReal_5000
    t0 = time.time()
    train_idx = np.load(data_dir / "train_idx.npy")
    wins_oracle = np.stack(
        [(series[int(p) : int(p) + win_len] - meta_mu[None, :]) / meta_sd[None, :] for p in train_idx],
        axis=0,
    ).astype(np.float32)
    m_oracle, _ = train_dlinear_model(
        wins_oracle[:, : args.seq_len, :],
        wins_oracle[:, args.seq_len :, :],
        c_in=c_in,
        seq_len=args.seq_len,
        pred_len=args.pred_len,
        seed=args.seed,
        kernel_size=args.kernel_size,
        epochs=15,
        batch_size=128,
        lr=1e-3,
        weight_decay=args.weight_decay,
    )
    res_oracle = _evaluate_model_on_test_suites(
        model=m_oracle,
        c_mu=meta_mu,
        c_sd=meta_sd,
        test_raw=test_raw,
        cont_test_raw=cont_test_raw,
        meta_mu=meta_mu,
        meta_sd=meta_sd,
        seq_len=args.seq_len,
    )
    res_oracle.update({"n_train_real": int(len(train_idx)), "n_train_syn": 0, "elapsed_sec": round(time.time() - t0, 2)})
    model_results["Oracle_FullReal_5000"] = res_oracle

    output = {
        "group": out_dir.name,
        "dataset": args.dataset,
        "k_init": args.k_init,
        "n_target_synthetic": n_target,
        "evolved_version": selected_ver,
        "stage1_visible_range": [start_idx, stage1_visible_end],
        "test_region_start": test_region_start,
        "models": model_results,
    }
    (out_dir / "stage2_fullscale_results.json").write_text(
        json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print(f"\n=== Stage 2 Full-Scale CodeEvo Results: {out_dir.name} (ver={selected_ver}, n_target={n_target}) ===")
    for mname, mres in model_results.items():
        t100 = mres["test_npy_100"]
        tcont = mres["continuous_test_region"]
        print(
            f"  {mname:30s} | real={mres['n_train_real']:4d} syn={mres['n_train_syn']:5d} | "
            f"test.npy(100) MSE={t100['std_mse']:.4f} MAE={t100['std_mae']:.4f} | "
            f"ContTest({tcont['n_windows']}) MSE={tcont['std_mse']:.4f} MAE={tcont['std_mae']:.4f}"
        )


def compare_group_stage1(out_dir: Path, data_dir: Path) -> dict[str, Any]:
    """Compare Stage 1 baseline vs CodeEvo-TS Agent for one group."""
    base_records = [
        json.loads(line)
        for line in (out_dir / "baseline_steps.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    agent_records = [
        json.loads(line)
        for line in (out_dir / "agent_steps.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    _, meta = load_series_and_meta(data_dir)
    norm_scale = np.asarray(meta["normalization_scale"], dtype=np.float64)

    base_summary = _summarize_steps(base_records, norm_scale)
    agent_summary = _summarize_steps(agent_records, norm_scale)

    base_mses = np.array([r["dlinear_eval"]["std_mse"] for r in base_records])
    agent_mses = np.array([r["dlinear_eval"]["std_mse"] for r in agent_records])
    b_mse = base_summary["overall"]["std_mse"]
    a_mse = agent_summary["overall"]["std_mse"]
    b_mae = base_summary["overall"]["std_mae"]
    a_mae = agent_summary["overall"]["std_mae"]

    phase_comp = {}
    for ph in ("early", "mid", "late"):
        bm, am = base_summary["phases"][ph]["std_mse"], agent_summary["phases"][ph]["std_mse"]
        phase_comp[ph] = {
            "baseline_std_mse": bm,
            "agent_std_mse": am,
            "std_mse_improvement_pct": round((bm - am) / max(bm, 1e-8) * 100.0, 2),
        }

    return {
        "n_steps": len(base_records),
        "baseline_overall": base_summary["overall"],
        "agent_overall": agent_summary["overall"],
        "overall_improvement": {
            "std_mse_improvement_pct": round((b_mse - a_mse) / max(b_mse, 1e-8) * 100.0, 2),
            "std_mae_improvement_pct": round((b_mae - a_mae) / max(b_mae, 1e-8) * 100.0, 2),
            "win_rate_mse": round(float(np.mean(agent_mses < base_mses)), 4),
            "step_wins_mse": int(np.sum(agent_mses < base_mses)),
        },
        "phase_comparison": phase_comp,
        "step_std_mse": {
            "baseline": [round(float(v), 5) for v in base_mses],
            "agent": [round(float(v), 5) for v in agent_mses],
        },
    }


def run_compare_all(args: argparse.Namespace) -> None:
    """Aggregate Stage 1 and Stage 2 full-scale CodeEvo results across all 4 groups."""
    root_dir = Path(args.root_dir)
    groups = [
        ("electricity_H", 10),
        ("electricity_H", 20),
        ("ett1_15T", 10),
        ("ett1_15T", 20),
    ]
    all_summary: dict[str, Any] = {}
    for ds_name, k_val in groups:
        gkey = f"{ds_name}_K{k_val}"
        g_dir = root_dir / gkey
        if not (g_dir / "stage2_fullscale_results.json").is_file():
            print(f"[WARN] Skipping incomplete group {g_dir}")
            continue
        stage1 = compare_group_stage1(g_dir, DATASET_REGISTRY[ds_name]["data_dir"])
        agent_meta = json.loads((g_dir / "agent_summary.json").read_text(encoding="utf-8"))
        stage2 = json.loads((g_dir / "stage2_fullscale_results.json").read_text(encoding="utf-8"))

        mods = stage2["models"]
        improvements = {}
        for suite in ("test_npy_100", "continuous_test_region"):
            bk = mods["ColdStart_K_Baseline"][suite]["std_mse"]
            bs1 = mods["Stage1_Continuous_Baseline"][suite]["std_mse"]
            ak = mods["Agent_CodeEvo_FullScale_K"][suite]["std_mse"]
            as1 = mods["Agent_CodeEvo_FullScale_Stage1"][suite]["std_mse"]
            improvements[suite] = {
                "fullscale_K_vs_ColdStartK_mse_pct": round((bk - ak) / max(bk, 1e-8) * 100.0, 2),
                "fullscale_Stage1_vs_Stage1Base_mse_pct": round((bs1 - as1) / max(bs1, 1e-8) * 100.0, 2),
            }
        all_summary[gkey] = {
            "stage1": stage1,
            "evolution_summary": agent_meta["evolution_summary"],
            "stage2": stage2,
            "stage2_improvements": improvements,
        }

    out_path = root_dir / "all_groups_fullscale_summary.json"
    out_path.write_text(json.dumps(all_summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved aggregated summary to {out_path}\n")
    for gkey, data in all_summary.items():
        s1 = data["stage1"]
        s2_m = data["stage2"]["models"]
        imp = data["stage2_improvements"]
        ver = data["evolution_summary"]["final_selected_version"]
        n_acc = data["evolution_summary"]["n_accepted"]
        print(
            f"{gkey:18s} ({ver}, +{n_acc} acc) | S1 Base={s1['baseline_overall']['std_mse']:.4f} -> Agent={s1['agent_overall']['std_mse']:.4f} "
            f"({s1['overall_improvement']['std_mse_improvement_pct']:+.1f}%) | "
            f"test.npy: K_Base={s2_m['ColdStart_K_Baseline']['test_npy_100']['std_mse']:.4f} -> "
            f"FullK={s2_m['Agent_CodeEvo_FullScale_K']['test_npy_100']['std_mse']:.4f} ({imp['test_npy_100']['fullscale_K_vs_ColdStartK_mse_pct']:+.1f}%), "
            f"S1_Base={s2_m['Stage1_Continuous_Baseline']['test_npy_100']['std_mse']:.4f} -> "
            f"FullS1={s2_m['Agent_CodeEvo_FullScale_Stage1']['test_npy_100']['std_mse']:.4f} ({imp['test_npy_100']['fullscale_Stage1_vs_Stage1Base_mse_pct']:+.1f}%)"
        )


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--mode",
        required=True,
        choices=["check-api", "stage1-baseline", "stage1-agent", "stage2-fullscale", "compare-all"],
        help="Execution mode",
    )
    p.add_argument("--dataset", default="electricity_H", choices=sorted(DATASET_REGISTRY.keys()))
    p.add_argument("--k-init", type=int, default=10)
    p.add_argument("--data-dir", type=Path, default=None)
    p.add_argument("--output-dir", type=Path, default=None)
    p.add_argument("--root-dir", type=Path, default=DEFAULT_OUTPUT_ROOT)
    p.add_argument("--base-url", type=str, default=DEFAULT_BASE_URL)
    p.add_argument("--model", type=str, default=DEFAULT_MODEL)
    p.add_argument("--temperature", type=float, default=0.3)
    p.add_argument("--start-idx", type=int, default=None)
    p.add_argument("--p1", type=int, default=None)
    p.add_argument("--p2", type=int, default=None)
    p.add_argument("--seq-len", type=int, default=336)
    p.add_argument("--pred-len", type=int, default=192)
    p.add_argument("--eval-stride", type=int, default=32)
    p.add_argument("--n-steps", type=int, default=12)
    p.add_argument("--n-syn-online", type=int, default=5000)
    p.add_argument("--n-val-syn", type=int, default=2500)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--kernel-size", type=int, default=25)
    p.add_argument("--base-epochs", type=int, default=25)
    p.add_argument("--base-batch-size", type=int, default=64)
    p.add_argument("--base-lr", type=float, default=5e-3)
    p.add_argument("--online-epochs", type=int, default=15)
    p.add_argument("--online-batch-size", type=int, default=256)
    p.add_argument("--online-lr", type=float, default=1e-3)
    p.add_argument("--fullscale-epochs", type=int, default=12)
    p.add_argument("--fullscale-batch-size", type=int, default=256)
    p.add_argument("--fullscale-lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    return p


def main() -> None:
    args = _build_parser().parse_args()
    if args.mode == "check-api":
        run_check_api(args.base_url, args.model)
    elif args.mode == "stage1-baseline":
        run_stage1_baseline(args)
    elif args.mode == "stage1-agent":
        run_stage1_agent(args)
    elif args.mode == "stage2-fullscale":
        run_stage2_fullscale(args)
    elif args.mode == "compare-all":
        run_compare_all(args)


if __name__ == "__main__":
    main()
