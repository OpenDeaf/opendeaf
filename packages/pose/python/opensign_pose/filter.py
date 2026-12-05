"""One-Euro smoothing and canonical 24 FPS resampling for Python pose pipelines."""

from __future__ import annotations

import math
import numpy as np

from .schema import CANONICAL_FPS


def one_euro_smooth_array(
    seq: np.ndarray,
    fps: float = CANONICAL_FPS,
    min_cutoff: float = 1.5,
    beta: float = 0.08,
    d_cutoff: float = 1.0,
) -> np.ndarray:
    """Vectorized One-Euro low-pass filter over time axis 0 for an arbitrary array [T, ...]."""
    arr = np.asarray(seq, dtype=np.float32)
    if arr.shape[0] <= 1:
        return arr.copy()

    dt = 1.0 / max(fps, 1e-4)
    out = np.empty_like(arr)
    out[0] = arr[0]
    prev_val = arr[0].copy()
    prev_deriv = np.zeros_like(prev_val)

    tau_d = 1.0 / (2.0 * math.pi * d_cutoff)
    alpha_d = 1.0 / (1.0 + tau_d / dt)

    for t in range(1, arr.shape[0]):
        raw_deriv = (arr[t] - prev_val) / dt
        deriv = alpha_d * raw_deriv + (1.0 - alpha_d) * prev_deriv
        cutoff = min_cutoff + beta * np.abs(deriv)
        tau = 1.0 / (2.0 * math.pi * cutoff)
        alpha = 1.0 / (1.0 + tau / dt)
        filtered = alpha * arr[t] + (1.0 - alpha) * prev_val
        out[t] = filtered
        prev_val = filtered
        prev_deriv = deriv
    return out


def resample_sequence(seq: np.ndarray, src_fps: float, dst_fps: float = CANONICAL_FPS) -> np.ndarray:
    """Linearly resample [T, ...] sequence from src_fps to dst_fps."""
    arr = np.asarray(seq, dtype=np.float32)
    t_in = arr.shape[0]
    if t_in <= 1 or abs(src_fps - dst_fps) < 1e-3:
        return arr.copy()

    duration = (t_in - 1) / max(src_fps, 1e-4)
    t_out = max(2, int(round(duration * dst_fps)) + 1)
    src_times = np.linspace(0.0, duration, t_in, dtype=np.float32)
    dst_times = np.linspace(0.0, duration, t_out, dtype=np.float32)

    flat = arr.reshape(t_in, -1)
    out_flat = np.empty((t_out, flat.shape[1]), dtype=np.float32)
    for col in range(flat.shape[1]):
        out_flat[:, col] = np.interp(dst_times, src_times, flat[:, col])
    return out_flat.reshape((t_out,) + arr.shape[1:])
