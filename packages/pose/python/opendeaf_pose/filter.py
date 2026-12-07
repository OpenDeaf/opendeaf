"""One-Euro smoothing and canonical 24 FPS resampling for Python pose pipelines."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Literal, overload
import numpy as np

from .schema import CANONICAL_FPS

RESAMPLE_TRANSFORM_VERSION = "fixed_grid_v2"
ResampleTransformVersion = Literal["fixed_grid_v2", "legacy_linspace_v1"]


@dataclass(frozen=True)
class ResampledSequence:
    """Resampled pose tensor paired with explicit measured vs interpolated frame support."""

    values: np.ndarray
    timestamps_s: np.ndarray
    measured_mask: np.ndarray
    interpolated_mask: np.ndarray
    supported_mask: np.ndarray
    transform_version: str = RESAMPLE_TRANSFORM_VERSION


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


def _validate_fps(fps: float, name: str) -> float:
    val = float(fps)
    if not math.isfinite(val) or val <= 0.0:
        raise ValueError(f"{name} must be a positive finite number, got {fps!r}")
    return val


@overload
def resample_sequence(
    seq: np.ndarray,
    src_fps: float,
    dst_fps: float = CANONICAL_FPS,
    *,
    observed_mask: np.ndarray | None = None,
    return_support: Literal[False] = False,
    transform_version: ResampleTransformVersion = RESAMPLE_TRANSFORM_VERSION,
) -> np.ndarray: ...


@overload
def resample_sequence(
    seq: np.ndarray,
    src_fps: float,
    dst_fps: float = CANONICAL_FPS,
    *,
    observed_mask: np.ndarray | None = None,
    return_support: Literal[True],
    transform_version: ResampleTransformVersion = RESAMPLE_TRANSFORM_VERSION,
) -> ResampledSequence: ...


def resample_sequence(
    seq: np.ndarray,
    src_fps: float,
    dst_fps: float = CANONICAL_FPS,
    *,
    observed_mask: np.ndarray | None = None,
    return_support: bool = False,
    transform_version: ResampleTransformVersion = RESAMPLE_TRANSFORM_VERSION,
) -> np.ndarray | ResampledSequence:
    """Linearly resample `[T, ...]` sequence from `src_fps` onto the fixed `dst_fps` target grid.

    Under `fixed_grid_v2` (default), output timestamps are exact `k / dst_fps` ticks inside
    `[0, (T - 1) / src_fps]` (`t_out = floor((T - 1) * dst_fps / src_fps + 1e-9) + 1`),
    preventing endpoint stretch and half-tick `round()` divergence across Python/TypeScript.
    Exact source ticks are marked `measured_mask=True`; interior ticks strictly between two
    observed source samples are marked `interpolated_mask=True`.
    """
    src_rate = _validate_fps(src_fps, "src_fps")
    dst_rate = _validate_fps(dst_fps, "dst_fps")
    if transform_version not in ("fixed_grid_v2", "legacy_linspace_v1"):
        raise ValueError(f"Unknown resample transform_version: {transform_version!r}")

    arr = np.asarray(seq, dtype=np.float32)
    t_in = arr.shape[0]
    if observed_mask is not None:
        obs = np.asarray(observed_mask, dtype=bool)
        if obs.shape != (t_in,):
            raise ValueError(f"Expected observed_mask shape ({t_in},), got {obs.shape}")
    else:
        obs = np.ones((t_in,), dtype=bool)

    if t_in == 0:
        empty_vals = arr.copy()
        if return_support:
            empty_bool = np.zeros((0,), dtype=bool)
            return ResampledSequence(
                values=empty_vals,
                timestamps_s=np.zeros((0,), dtype=np.float64),
                measured_mask=empty_bool,
                interpolated_mask=empty_bool.copy(),
                supported_mask=empty_bool.copy(),
                transform_version=transform_version,
            )
        return empty_vals

    if t_in <= 1 or abs(src_rate - dst_rate) < 1e-6:
        out_vals = arr.copy()
        if observed_mask is not None:
            out_vals[~obs] = 0.0
        if return_support:
            return ResampledSequence(
                values=out_vals,
                timestamps_s=np.arange(t_in, dtype=np.float64) / dst_rate,
                measured_mask=obs.copy(),
                interpolated_mask=np.zeros((t_in,), dtype=bool),
                supported_mask=obs.copy(),
                transform_version=transform_version,
            )
        return out_vals

    duration = (t_in - 1) / src_rate
    flat = arr.reshape(t_in, -1).astype(np.float64, copy=False)
    width = flat.shape[1]

    if transform_version == "legacy_linspace_v1":
        t_out = max(2, int(round(duration * dst_rate)) + 1)
        src_times = np.linspace(0.0, duration, t_in, dtype=np.float64)
        dst_times = np.linspace(0.0, duration, t_out, dtype=np.float64)
        out_flat = np.empty((t_out, width), dtype=np.float32)
        for col in range(width):
            out_flat[:, col] = np.interp(dst_times, src_times, flat[:, col]).astype(np.float32)
        out_vals = out_flat.reshape((t_out,) + arr.shape[1:])
        if not return_support:
            return out_vals
        measured = np.zeros((t_out,), dtype=bool)
        interpolated = np.zeros((t_out,), dtype=bool)
        for k, t_k in enumerate(dst_times):
            src_pos = t_k * src_rate
            nearest = int(round(src_pos))
            if 0 <= nearest < t_in and abs(src_pos - nearest) <= 1e-7:
                measured[k] = bool(obs[nearest])
            else:
                lo = min(int(math.floor(src_pos)), t_in - 1)
                hi = min(lo + 1, t_in - 1)
                interpolated[k] = bool(obs[lo] and obs[hi])
        return ResampledSequence(
            values=out_vals,
            timestamps_s=dst_times,
            measured_mask=measured,
            interpolated_mask=interpolated,
            supported_mask=measured | interpolated,
            transform_version=transform_version,
        )

    # Fixed absolute target grid: t_k = k / dst_rate, strictly within [0, duration].
    t_out = max(1, int(math.floor(duration * dst_rate + 1e-9)) + 1)
    dst_times = np.arange(t_out, dtype=np.float64) / dst_rate
    out_flat = np.zeros((t_out, width), dtype=np.float32)
    measured = np.zeros((t_out,), dtype=bool)
    interpolated = np.zeros((t_out,), dtype=bool)

    ratio = src_rate / dst_rate
    for k in range(t_out):
        src_pos = k * ratio
        nearest = int(round(src_pos))
        if 0 <= nearest < t_in and abs(src_pos - nearest) <= 1e-7:
            if obs[nearest]:
                out_flat[k] = flat[nearest].astype(np.float32)
                measured[k] = True
            continue

        lo = int(math.floor(src_pos))
        hi = min(lo + 1, t_in - 1)
        alpha = src_pos - lo
        if obs[lo] and obs[hi]:
            out_flat[k] = ((1.0 - alpha) * flat[lo] + alpha * flat[hi]).astype(np.float32)
            interpolated[k] = True

    out_vals = out_flat.reshape((t_out,) + arr.shape[1:])
    if return_support:
        return ResampledSequence(
            values=out_vals,
            timestamps_s=dst_times,
            measured_mask=measured,
            interpolated_mask=interpolated,
            supported_mask=measured | interpolated,
            transform_version=transform_version,
        )
    return out_vals
