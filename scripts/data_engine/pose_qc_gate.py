"""Deterministic Section 3.4 Video & 3D Pose Quality Control Gate (Keep / Quarantine / Reject).

Evaluates rig-agnostic 3D sign language motion captures (opendeaf.vrm55.v1: rot6d + ARKit-52 NMMs)
and source video frames without external CV/PyTorch runtime dependencies (pure NumPy):
  1. Video resolution (min(width, height) >= 192px)
  2. Frame rate (FPS >= 24 Keep, [20, 24) Quarantine, < 20 Reject)
  3. Laplacian blur ratio (pure-NumPy 2D discrete Laplacian variance)
  4. 2D RTMW/DWPose torso (>= 0.65) and hand (>= 0.50) keypoint confidence
  5. 3D->2D normalized reprojection error (<= 0.04)
  6. 3D bone-length temporal coefficient of variation (CV <= 5%)
  7. 3D wrist teleportation (> 15 cm / frame)
  8. SO(3) wrist gimbal flip (> 60 deg / frame, exact rot6d -> SO(3) geodesic step)
  9. Optional SignCLIP audio/subtitle-to-sign alignment lag ([+0.5s, +5.0s])
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import yaml


# Exact 55-bone parent hierarchy matching models/opendeaf-motion/opendeaf_motion/rig.py
OPENDEAF_VRM55_PARENT_INDICES: tuple[int, ...] = (
    -1, 0, 1, 2, 3, 4,          # 0..5: hips..head
    3, 6, 7, 8,                 # 6..9: left arm (9 = leftHand/wrist)
    3, 10, 11, 12,              # 10..13: right arm (13 = rightHand/wrist)
    0, 14, 15, 16,              # 14..17: left leg
    0, 18, 19, 20,              # 18..21: right leg
    5, 5, 5,                    # 22..24: eyes & jaw
    9, 25, 26,                  # 25..27: left thumb
    9, 28, 29,                  # 28..30: left index
    9, 31, 32,                  # 31..33: left middle
    9, 34, 35,                  # 34..36: left ring
    9, 37, 38,                  # 37..39: left little
    13, 40, 41,                 # 40..42: right thumb
    13, 43, 44,                 # 43..45: right index
    13, 46, 47,                 # 46..48: right middle
    13, 49, 50,                 # 49..51: right ring
    13, 52, 53,                 # 52..54: right little
)
OPENDEAF_VRM55_BONE_EDGES: tuple[tuple[int, int], ...] = tuple(
    (parent, child)
    for child, parent in enumerate(OPENDEAF_VRM55_PARENT_INDICES)
    if parent >= 0
)
LEFT_WRIST_BONE_INDEX = 9
RIGHT_WRIST_BONE_INDEX = 13


class QCDecision(str, Enum):
    """Deterministic clip disposition emitted by the Pose QC gate."""

    KEEP = "Keep"
    QUARANTINE = "Quarantine"
    REJECT = "Reject"


@dataclass(frozen=True)
class PoseQCThresholds:
    """Section 3.4 deterministic thresholds (loadable directly from country YAML configs)."""

    version: str = "section3.4.v1"
    min_resolution_px: int = 192
    min_fps_keep: float = 24.0
    min_fps_reject: float = 20.0
    laplacian_variance_threshold: float = 50.0
    max_blur_ratio_keep: float = 0.15
    max_blur_ratio_quarantine: float = 0.30
    min_torso_conf_keep: float = 0.65
    min_torso_conf_reject: float = 0.50
    min_hand_conf_keep: float = 0.50
    min_hand_conf_reject: float = 0.35
    max_reproj_error_keep: float = 0.04
    max_reproj_error_quarantine: float = 0.06
    max_bone_length_cv_keep: float = 0.05
    max_bone_length_cv_quarantine: float = 0.08
    left_wrist_bone_index: int = LEFT_WRIST_BONE_INDEX
    right_wrist_bone_index: int = RIGHT_WRIST_BONE_INDEX
    max_wrist_teleport_m_keep: float = 0.15
    max_wrist_teleport_m_quarantine: float = 0.25
    max_wrist_teleport_ratio_quarantine: float = 0.02
    max_wrist_gimbal_deg_keep: float = 60.0
    max_wrist_gimbal_deg_quarantine: float = 90.0
    max_wrist_gimbal_ratio_quarantine: float = 0.02
    signclip_min_lag_keep: float = 0.5
    signclip_max_lag_keep: float = 5.0
    signclip_min_lag_quarantine: float = 0.0
    signclip_max_lag_quarantine: float = 7.0

    @classmethod
    def from_yaml(cls, config_path: str | Path) -> PoseQCThresholds:
        raw = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
        qc = raw.get("pose_qc", raw)
        blur = qc.get("laplacian_blur", {})
        rtmw = qc.get("rtmw_confidence", {})
        reproj = qc.get("reprojection_3d", {})
        bone = qc.get("bone_length_cv", {})
        wrist = qc.get("wrist_kinematics", {})
        sclip = qc.get("signclip_alignment", {})

        return cls(
            version=str(qc.get("version", cls.version)),
            min_resolution_px=int(qc.get("min_resolution_px", cls.min_resolution_px)),
            min_fps_keep=float(qc.get("min_fps_keep", cls.min_fps_keep)),
            min_fps_reject=float(qc.get("min_fps_reject", cls.min_fps_reject)),
            laplacian_variance_threshold=float(
                blur.get("variance_threshold", cls.laplacian_variance_threshold)
            ),
            max_blur_ratio_keep=float(
                blur.get("max_blur_ratio_keep", cls.max_blur_ratio_keep)
            ),
            max_blur_ratio_quarantine=float(
                blur.get("max_blur_ratio_quarantine", cls.max_blur_ratio_quarantine)
            ),
            min_torso_conf_keep=float(
                rtmw.get("min_torso_conf_keep", cls.min_torso_conf_keep)
            ),
            min_torso_conf_reject=float(
                rtmw.get("min_torso_conf_reject", cls.min_torso_conf_reject)
            ),
            min_hand_conf_keep=float(
                rtmw.get("min_hand_conf_keep", cls.min_hand_conf_keep)
            ),
            min_hand_conf_reject=float(
                rtmw.get("min_hand_conf_reject", cls.min_hand_conf_reject)
            ),
            max_reproj_error_keep=float(
                reproj.get("max_error_keep", cls.max_reproj_error_keep)
            ),
            max_reproj_error_quarantine=float(
                reproj.get("max_error_quarantine", cls.max_reproj_error_quarantine)
            ),
            max_bone_length_cv_keep=float(
                bone.get("max_cv_keep", cls.max_bone_length_cv_keep)
            ),
            max_bone_length_cv_quarantine=float(
                bone.get("max_cv_quarantine", cls.max_bone_length_cv_quarantine)
            ),
            left_wrist_bone_index=int(
                wrist.get("left_wrist_bone_index", cls.left_wrist_bone_index)
            ),
            right_wrist_bone_index=int(
                wrist.get("right_wrist_bone_index", cls.right_wrist_bone_index)
            ),
            max_wrist_teleport_m_keep=float(
                wrist.get("max_teleport_m_per_frame_keep", cls.max_wrist_teleport_m_keep)
            ),
            max_wrist_teleport_m_quarantine=float(
                wrist.get(
                    "max_teleport_m_per_frame_quarantine",
                    cls.max_wrist_teleport_m_quarantine,
                )
            ),
            max_wrist_teleport_ratio_quarantine=float(
                wrist.get(
                    "max_teleport_frame_ratio_quarantine",
                    cls.max_wrist_teleport_ratio_quarantine,
                )
            ),
            max_wrist_gimbal_deg_keep=float(
                wrist.get(
                    "max_gimbal_flip_deg_per_frame_keep", cls.max_wrist_gimbal_deg_keep
                )
            ),
            max_wrist_gimbal_deg_quarantine=float(
                wrist.get(
                    "max_gimbal_flip_deg_per_frame_quarantine",
                    cls.max_wrist_gimbal_deg_quarantine,
                )
            ),
            max_wrist_gimbal_ratio_quarantine=float(
                wrist.get(
                    "max_gimbal_flip_frame_ratio_quarantine",
                    cls.max_wrist_gimbal_ratio_quarantine,
                )
            ),
            signclip_min_lag_keep=float(
                sclip.get("min_lag_sec_keep", cls.signclip_min_lag_keep)
            ),
            signclip_max_lag_keep=float(
                sclip.get("max_lag_sec_keep", cls.signclip_max_lag_keep)
            ),
            signclip_min_lag_quarantine=float(
                sclip.get("min_lag_sec_quarantine", cls.signclip_min_lag_quarantine)
            ),
            signclip_max_lag_quarantine=float(
                sclip.get("max_lag_sec_quarantine", cls.signclip_max_lag_quarantine)
            ),
        )


@dataclass(frozen=True)
class PoseClipInput:
    """Input measurements and/or raw motion/video tensors for a single sign clip."""

    clip_id: str
    width: int
    height: int
    fps: float
    # Blur input (provide one of video_frames, laplacian_variances, or blur_ratio)
    video_frames: np.ndarray | None = None
    laplacian_variances: np.ndarray | Sequence[float] | None = None
    blur_ratio: float | None = None
    # 2D RTMW/DWPose keypoint confidence (scalar or array)
    torso_conf: float | np.ndarray | Sequence[float] | None = None
    hand_conf: float | np.ndarray | Sequence[float] | None = None
    # 3D->2D reprojection error (scalar/array, or raw projected_2d + observed_2d + bbox_scale)
    reproj_error_3d: float | np.ndarray | Sequence[float] | None = None
    projected_2d: np.ndarray | None = None
    observed_2d: np.ndarray | None = None
    bbox_scale: float | np.ndarray | None = None
    # 3D joints (T, J, 3) in meters + optional explicit bone edges / precomputed CV
    joints_3d: np.ndarray | None = None
    bone_edges: Sequence[tuple[int, int]] | None = None
    bone_length_cv: float | None = None
    # Wrist positions (T, 3) or (T, 2, 3) in meters (inferred from joints_3d if omitted)
    wrist_positions_3d: np.ndarray | None = None
    # Wrist rotations as rot6d ((T, 6), (T, 2, 6), or full (T, 55, 6)) or SO(3) ((T, 3, 3) / (T, 2, 3, 3))
    wrist_rotations: np.ndarray | None = None
    # Optional SignCLIP subtitle/audio-to-sign alignment lag in seconds
    signclip_lag_sec: float | None = None
    rig_format: str = "opendeaf.vrm55.v1 (rot6d+ARKit-52)"


@dataclass(frozen=True)
class PoseQCAuditRecord:
    """Auditable Keep / Quarantine / Reject verdict with exact numeric metrics."""

    clip_id: str
    decision: QCDecision
    metrics: dict[str, float | int | None]
    passed_checks: tuple[str, ...]
    quarantine_checks: tuple[str, ...]
    failed_checks: tuple[str, ...]
    reasons: tuple[str, ...]
    thresholds_version: str
    rig_format: str

    def to_dict(self) -> dict[str, Any]:
        out = asdict(self)
        out["decision"] = self.decision.value
        return out


# ---------------------------------------------------------------------------
# Pure-NumPy Mathematical Primitives (Laplacian Blur, Bone CV, SO(3) Geodesics)
# ---------------------------------------------------------------------------
def compute_laplacian_variance(frame: np.ndarray) -> float:
    """Compute 2D discrete 4-neighbor Laplacian variance on a grayscale or RGB frame."""
    arr = np.asarray(frame, dtype=np.float64)
    if arr.ndim == 3:
        if arr.shape[-1] >= 3:
            gray = 0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]
        else:
            gray = arr[..., 0]
    elif arr.ndim == 2:
        gray = arr
    else:
        raise ValueError(f"Expected 2D or 3D image frame, got shape {arr.shape}")

    if gray.shape[0] < 3 or gray.shape[1] < 3:
        return 0.0

    lap = (
        gray[:-2, 1:-1]
        + gray[2:, 1:-1]
        + gray[1:-1, :-2]
        + gray[1:-1, 2:]
        - 4.0 * gray[1:-1, 1:-1]
    )
    return float(np.var(lap))


def compute_blur_ratio(
    frames: np.ndarray, *, variance_threshold: float = 50.0
) -> tuple[float, np.ndarray]:
    """Compute blurry-frame ratio over a batch of video frames (T, H, W) or (T, H, W, 3)."""
    arr = np.asarray(frames)
    if arr.ndim not in (3, 4) or arr.shape[0] == 0:
        raise ValueError(f"Expected (T, H, W[, C]) non-empty frames, got shape {arr.shape}")
    variances = np.array(
        [compute_laplacian_variance(arr[t]) for t in range(arr.shape[0])],
        dtype=np.float64,
    )
    ratio = float(np.mean(variances < variance_threshold))
    return ratio, variances


def compute_normalized_reprojection_error(
    projected_2d: np.ndarray,
    observed_2d: np.ndarray,
    bbox_scale: float | np.ndarray,
) -> float:
    """Mean 2D Euclidean reprojection error normalized by signer bounding-box scale."""
    p = np.asarray(projected_2d, dtype=np.float64)
    o = np.asarray(observed_2d, dtype=np.float64)
    if p.shape != o.shape or p.shape[-1] != 2:
        raise ValueError(f"Mismatched 2D keypoint shapes: {p.shape} vs {o.shape}")
    scale = np.asarray(bbox_scale, dtype=np.float64)
    if np.any(scale <= 0):
        raise ValueError("bbox_scale must be strictly positive")
    dists = np.linalg.norm(p - o, axis=-1)
    if scale.ndim == 1 and dists.ndim >= 2:
        scale = scale.reshape((-1,) + (1,) * (dists.ndim - 1))
    return float(np.mean(dists / scale))


def compute_bone_length_cv(
    joints_3d: np.ndarray,
    bone_edges: Sequence[tuple[int, int]] | None = None,
) -> tuple[float, dict[tuple[int, int], float]]:
    """Compute temporal coefficient of variation (std/mean) across tracked 3D bones."""
    pts = np.asarray(joints_3d, dtype=np.float64)
    if pts.ndim != 3 or pts.shape[-1] != 3 or pts.shape[0] < 2:
        raise ValueError(f"Expected joints_3d of shape (T>=2, J, 3), got {pts.shape}")

    num_joints = pts.shape[1]
    if bone_edges is None:
        if num_joints == len(OPENDEAF_VRM55_PARENT_INDICES):
            edges = OPENDEAF_VRM55_BONE_EDGES
        else:
            edges = tuple((i, i + 1) for i in range(num_joints - 1))
    else:
        edges = tuple(bone_edges)

    per_edge: dict[tuple[int, int], float] = {}
    for parent, child in edges:
        if parent < 0 or child < 0 or parent >= num_joints or child >= num_joints:
            continue
        lengths = np.linalg.norm(pts[:, child, :] - pts[:, parent, :], axis=-1)
        mean_len = float(np.mean(lengths))
        if mean_len <= 1e-8:
            per_edge[(parent, child)] = float("inf")
        else:
            per_edge[(parent, child)] = float(np.std(lengths) / mean_len)

    max_cv = max(per_edge.values()) if per_edge else 0.0
    return max_cv, per_edge


def rot6d_to_matrix_np(rot6d: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Convert 6D continuous rotations (..., 6) to proper SO(3) matrices (..., 3, 3)."""
    r6 = np.asarray(rot6d, dtype=np.float64)
    if r6.shape[-1] != 6:
        raise ValueError(f"Expected last dim 6 for rot6d, got shape {r6.shape}")
    a1 = r6[..., 0:3]
    a2 = r6[..., 3:6]

    b1 = a1 / np.maximum(np.linalg.norm(a1, axis=-1, keepdims=True), eps)
    proj = np.sum(b1 * a2, axis=-1, keepdims=True) * b1
    u2 = a2 - proj
    b2 = u2 / np.maximum(np.linalg.norm(u2, axis=-1, keepdims=True), eps)
    b3 = np.cross(b1, b2)
    return np.stack((b1, b2, b3), axis=-1)


def matrix_to_rot6d_np(rot_mats: np.ndarray) -> np.ndarray:
    """Extract first two columns of SO(3) rotation matrices (..., 3, 3) -> (..., 6)."""
    m = np.asarray(rot_mats, dtype=np.float64)
    if m.shape[-2:] != (3, 3):
        raise ValueError(f"Expected trailing shape (3, 3), got {m.shape}")
    return np.concatenate((m[..., :, 0], m[..., :, 1]), axis=-1)


def axis_angle_to_matrix_np(axis: Sequence[float], angle_deg: float) -> np.ndarray:
    """Rodrigues formula for constructing exact SO(3) test/verification matrices."""
    v = np.asarray(axis, dtype=np.float64)
    norm = float(np.linalg.norm(v))
    if norm <= 1e-12:
        return np.eye(3, dtype=np.float64)
    kx, ky, kz = v / norm
    rad = math.radians(angle_deg)
    c = math.cos(rad)
    s = math.sin(rad)
    K = np.array([[0.0, -kz, ky], [kz, 0.0, -kx], [-ky, kx, 0.0]], dtype=np.float64)
    return np.eye(3, dtype=np.float64) + s * K + (1.0 - c) * (K @ K)


def geodesic_angle_deg(r_prev: np.ndarray, r_next: np.ndarray) -> np.ndarray:
    """Exact SO(3) geodesic angular displacement in degrees between rotation matrices."""
    rel = np.matmul(np.swapaxes(r_prev, -1, -2), r_next)
    trace = rel[..., 0, 0] + rel[..., 1, 1] + rel[..., 2, 2]
    cos_theta = np.clip((trace - 1.0) * 0.5, -1.0, 1.0)
    return np.degrees(np.arccos(cos_theta))


def compute_wrist_teleport_stats(
    wrist_positions_3d: np.ndarray,
    *,
    threshold_m: float = 0.15,
) -> dict[str, float | int]:
    """Compute per-frame 3D Euclidean wrist displacement statistics in meters."""
    pos = np.asarray(wrist_positions_3d, dtype=np.float64)
    if pos.ndim == 2 and pos.shape[-1] == 3:
        pos = pos[:, None, :]
    elif pos.ndim != 3 or pos.shape[-1] != 3:
        raise ValueError(
            f"Expected wrist_positions_3d shape (T, 3) or (T, W, 3), got {pos.shape}"
        )
    if pos.shape[0] < 2:
        return {"max_step_m": 0.0, "teleport_frames": 0, "teleport_ratio": 0.0}

    diffs = np.linalg.norm(pos[1:] - pos[:-1], axis=-1)  # (T-1, W)
    frame_max = np.max(diffs, axis=-1)  # (T-1,)
    exceeded = frame_max > threshold_m
    return {
        "max_step_m": float(np.max(frame_max)),
        "teleport_frames": int(np.sum(exceeded)),
        "teleport_ratio": float(np.mean(exceeded)),
    }


def compute_wrist_gimbal_flip_stats(
    wrist_rotations: np.ndarray,
    *,
    threshold_deg: float = 60.0,
    left_wrist_idx: int = LEFT_WRIST_BONE_INDEX,
    right_wrist_idx: int = RIGHT_WRIST_BONE_INDEX,
) -> dict[str, float | int]:
    """Compute per-frame SO(3) geodesic wrist angular velocity stats in deg/frame."""
    arr = np.asarray(wrist_rotations, dtype=np.float64)
    if arr.ndim == 2 and arr.shape[-1] == 6:
        mats = rot6d_to_matrix_np(arr)[:, None, :, :]
    elif arr.ndim == 3 and arr.shape[-1] == 6:
        if arr.shape[1] > max(left_wrist_idx, right_wrist_idx):
            arr = arr[:, [left_wrist_idx, right_wrist_idx], :]
        mats = rot6d_to_matrix_np(arr)
    elif arr.ndim == 3 and arr.shape[-2:] == (3, 3):
        mats = arr[:, None, :, :]
    elif arr.ndim == 4 and arr.shape[-2:] == (3, 3):
        if arr.shape[1] > max(left_wrist_idx, right_wrist_idx):
            arr = arr[:, [left_wrist_idx, right_wrist_idx], :, :]
        mats = arr
    else:
        raise ValueError(f"Unsupported wrist_rotations shape: {arr.shape}")

    if mats.shape[0] < 2:
        return {"max_step_deg": 0.0, "flip_frames": 0, "flip_ratio": 0.0}

    angles = geodesic_angle_deg(mats[:-1], mats[1:])  # (T-1, W)
    frame_max = np.max(angles, axis=-1)
    exceeded = frame_max > threshold_deg
    return {
        "max_step_deg": float(np.max(frame_max)),
        "flip_frames": int(np.sum(exceeded)),
        "flip_ratio": float(np.mean(exceeded)),
    }


def _all_finite(*values: Any) -> bool:
    for v in values:
        if v is None:
            continue
        arr = np.asarray(v, dtype=np.float64)
        if not np.all(np.isfinite(arr)):
            return False
    return True


def _scalar_mean(val: float | np.ndarray | Sequence[float]) -> float:
    arr = np.asarray(val, dtype=np.float64)
    return float(np.mean(arr))


# ---------------------------------------------------------------------------
# Deterministic Pose QC Gate Evaluator
# ---------------------------------------------------------------------------
class PoseQCGate:
    """Section 3.4 deterministic 3D motion & video QC gate returning Keep / Quarantine / Reject."""

    def __init__(self, thresholds: PoseQCThresholds | None = None) -> None:
        self.thresholds = thresholds or PoseQCThresholds()

    @classmethod
    def from_yaml(cls, config_path: str | Path) -> PoseQCGate:
        return cls(PoseQCThresholds.from_yaml(config_path))

    def evaluate(self, clip: PoseClipInput) -> PoseQCAuditRecord:
        th = self.thresholds
        passed: list[str] = []
        quarantined: list[str] = []
        failed: list[str] = []
        reasons: list[str] = []
        metrics: dict[str, float | int | None] = {
            "width": int(clip.width),
            "height": int(clip.height),
            "min_dim_px": int(min(clip.width, clip.height)),
            "fps": float(clip.fps),
        }

        # 0. Finite-value safety gate (immediate reject on NaN / Inf)
        if not _all_finite(
            clip.fps,
            clip.video_frames,
            clip.laplacian_variances,
            clip.blur_ratio,
            clip.torso_conf,
            clip.hand_conf,
            clip.reproj_error_3d,
            clip.projected_2d,
            clip.observed_2d,
            clip.bbox_scale,
            clip.joints_3d,
            clip.bone_length_cv,
            clip.wrist_positions_3d,
            clip.wrist_rotations,
            clip.signclip_lag_sec,
        ):
            failed.append("finite_values")
            reasons.append("Non-finite (NaN/Inf) value detected in clip tensors or metrics.")
            return PoseQCAuditRecord(
                clip_id=clip.clip_id,
                decision=QCDecision.REJECT,
                metrics=metrics,
                passed_checks=tuple(passed),
                quarantine_checks=tuple(quarantined),
                failed_checks=tuple(failed),
                reasons=tuple(reasons),
                thresholds_version=th.version,
                rig_format=clip.rig_format,
            )
        passed.append("finite_values")

        # 1. Resolution (>= 192px)
        min_dim = min(clip.width, clip.height)
        if min_dim < th.min_resolution_px:
            failed.append("resolution")
            reasons.append(
                f"Resolution min(w,h)={min_dim}px < {th.min_resolution_px}px minimum."
            )
        else:
            passed.append("resolution")

        # 2. FPS
        if clip.fps < th.min_fps_reject:
            failed.append("fps")
            reasons.append(f"FPS {clip.fps:.2f} < {th.min_fps_reject:.2f} reject limit.")
        elif clip.fps < th.min_fps_keep:
            quarantined.append("fps")
            reasons.append(
                f"FPS {clip.fps:.2f} below {th.min_fps_keep:.2f} Keep threshold (quarantined)."
            )
        else:
            passed.append("fps")

        # 3. Laplacian blur ratio
        blur_ratio: float | None = None
        if clip.video_frames is not None:
            blur_ratio, variances = compute_blur_ratio(
                clip.video_frames, variance_threshold=th.laplacian_variance_threshold
            )
            metrics["laplacian_var_mean"] = round(float(np.mean(variances)), 4)
        elif clip.laplacian_variances is not None:
            variances = np.asarray(clip.laplacian_variances, dtype=np.float64)
            blur_ratio = float(np.mean(variances < th.laplacian_variance_threshold))
            metrics["laplacian_var_mean"] = round(float(np.mean(variances)), 4)
        elif clip.blur_ratio is not None:
            blur_ratio = float(clip.blur_ratio)

        metrics["blur_ratio"] = round(blur_ratio, 4) if blur_ratio is not None else None
        if blur_ratio is not None:
            if blur_ratio > th.max_blur_ratio_quarantine:
                failed.append("laplacian_blur")
                reasons.append(
                    f"Laplacian blur ratio {blur_ratio:.3f} > {th.max_blur_ratio_quarantine:.3f}."
                )
            elif blur_ratio > th.max_blur_ratio_keep:
                quarantined.append("laplacian_blur")
                reasons.append(
                    f"Laplacian blur ratio {blur_ratio:.3f} > {th.max_blur_ratio_keep:.3f} (quarantined)."
                )
            else:
                passed.append("laplacian_blur")

        # 4. 2D RTMW torso & hand confidence
        if clip.torso_conf is not None:
            torso = _scalar_mean(clip.torso_conf)
            metrics["torso_conf"] = round(torso, 4)
            if torso < th.min_torso_conf_reject:
                failed.append("torso_conf")
                reasons.append(
                    f"2D torso confidence {torso:.3f} < {th.min_torso_conf_reject:.3f}."
                )
            elif torso < th.min_torso_conf_keep:
                quarantined.append("torso_conf")
                reasons.append(
                    f"2D torso confidence {torso:.3f} < {th.min_torso_conf_keep:.3f} (quarantined)."
                )
            else:
                passed.append("torso_conf")

        if clip.hand_conf is not None:
            hand = _scalar_mean(clip.hand_conf)
            metrics["hand_conf"] = round(hand, 4)
            if hand < th.min_hand_conf_reject:
                failed.append("hand_conf")
                reasons.append(
                    f"2D hand confidence {hand:.3f} < {th.min_hand_conf_reject:.3f}."
                )
            elif hand < th.min_hand_conf_keep:
                quarantined.append("hand_conf")
                reasons.append(
                    f"2D hand confidence {hand:.3f} < {th.min_hand_conf_keep:.3f} (quarantined)."
                )
            else:
                passed.append("hand_conf")

        # 5. 3D->2D reprojection error (<= 0.04)
        reproj_err: float | None = None
        if clip.reproj_error_3d is not None:
            reproj_err = _scalar_mean(clip.reproj_error_3d)
        elif (
            clip.projected_2d is not None
            and clip.observed_2d is not None
            and clip.bbox_scale is not None
        ):
            reproj_err = compute_normalized_reprojection_error(
                clip.projected_2d, clip.observed_2d, clip.bbox_scale
            )

        metrics["reproj_error_3d"] = round(reproj_err, 5) if reproj_err is not None else None
        if reproj_err is not None:
            if reproj_err > th.max_reproj_error_quarantine:
                failed.append("reproj_error_3d")
                reasons.append(
                    f"3D reprojection error {reproj_err:.4f} > {th.max_reproj_error_quarantine:.4f}."
                )
            elif reproj_err > th.max_reproj_error_keep:
                quarantined.append("reproj_error_3d")
                reasons.append(
                    f"3D reprojection error {reproj_err:.4f} > {th.max_reproj_error_keep:.4f} (quarantined)."
                )
            else:
                passed.append("reproj_error_3d")

        # 6. 3D bone-length CV (<= 5%)
        bone_cv: float | None = None
        if clip.joints_3d is not None:
            bone_cv, _ = compute_bone_length_cv(clip.joints_3d, bone_edges=clip.bone_edges)
        elif clip.bone_length_cv is not None:
            bone_cv = float(clip.bone_length_cv)

        metrics["bone_length_cv"] = (
            round(bone_cv, 5) if (bone_cv is not None and math.isfinite(bone_cv)) else bone_cv
        )
        if bone_cv is not None:
            if not math.isfinite(bone_cv) or bone_cv > th.max_bone_length_cv_quarantine:
                failed.append("bone_length_cv")
                reasons.append(
                    f"Bone-length CV {bone_cv:.4f} > {th.max_bone_length_cv_quarantine:.4f}."
                )
            elif bone_cv > th.max_bone_length_cv_keep:
                quarantined.append("bone_length_cv")
                reasons.append(
                    f"Bone-length CV {bone_cv:.4f} > {th.max_bone_length_cv_keep:.4f} (quarantined)."
                )
            else:
                passed.append("bone_length_cv")

        # 7. 3D wrist teleportation (> 15 cm/frame = 0.15 m/frame)
        wrist_pos = clip.wrist_positions_3d
        if wrist_pos is None and clip.joints_3d is not None:
            pts = np.asarray(clip.joints_3d, dtype=np.float64)
            if pts.ndim == 3 and pts.shape[1] > max(
                th.left_wrist_bone_index, th.right_wrist_bone_index
            ):
                wrist_pos = pts[:, [th.left_wrist_bone_index, th.right_wrist_bone_index], :]

        if wrist_pos is not None:
            tp = compute_wrist_teleport_stats(
                wrist_pos, threshold_m=th.max_wrist_teleport_m_keep
            )
            metrics["wrist_max_step_m"] = round(float(tp["max_step_m"]), 5)
            metrics["wrist_teleport_frames"] = int(tp["teleport_frames"])
            metrics["wrist_teleport_ratio"] = round(float(tp["teleport_ratio"]), 5)

            max_step = float(tp["max_step_m"])
            tp_ratio = float(tp["teleport_ratio"])
            if max_step > th.max_wrist_teleport_m_keep:
                if (
                    max_step > th.max_wrist_teleport_m_quarantine
                    or tp_ratio > th.max_wrist_teleport_ratio_quarantine
                ):
                    failed.append("wrist_teleport")
                    reasons.append(
                        f"Wrist teleport {max_step * 100:.1f} cm/frame (ratio={tp_ratio:.3f}) exceeds limit."
                    )
                else:
                    quarantined.append("wrist_teleport")
                    reasons.append(
                        f"Isolated wrist teleport {max_step * 100:.1f} cm/frame > {th.max_wrist_teleport_m_keep * 100:.1f} cm/frame (quarantined)."
                    )
            else:
                passed.append("wrist_teleport")

        # 8. Wrist gimbal flip (> 60 deg/frame via exact SO(3) geodesic angle)
        if clip.wrist_rotations is not None:
            gf = compute_wrist_gimbal_flip_stats(
                clip.wrist_rotations,
                threshold_deg=th.max_wrist_gimbal_deg_keep,
                left_wrist_idx=th.left_wrist_bone_index,
                right_wrist_idx=th.right_wrist_bone_index,
            )
            metrics["wrist_max_gimbal_deg"] = round(float(gf["max_step_deg"]), 3)
            metrics["wrist_gimbal_flip_frames"] = int(gf["flip_frames"])
            metrics["wrist_gimbal_flip_ratio"] = round(float(gf["flip_ratio"]), 5)

            max_deg = float(gf["max_step_deg"])
            gf_ratio = float(gf["flip_ratio"])
            if max_deg > th.max_wrist_gimbal_deg_keep:
                if (
                    max_deg > th.max_wrist_gimbal_deg_quarantine
                    or gf_ratio > th.max_wrist_gimbal_ratio_quarantine
                ):
                    failed.append("wrist_gimbal_flip")
                    reasons.append(
                        f"Wrist gimbal flip {max_deg:.1f} deg/frame (ratio={gf_ratio:.3f}) exceeds limit."
                    )
                else:
                    quarantined.append("wrist_gimbal_flip")
                    reasons.append(
                        f"Isolated wrist gimbal flip {max_deg:.1f} deg/frame > {th.max_wrist_gimbal_deg_keep:.1f} deg/frame (quarantined)."
                    )
            else:
                passed.append("wrist_gimbal_flip")

        # 9. Optional SignCLIP lag [+0.5s, +5.0s]
        if clip.signclip_lag_sec is not None:
            lag = float(clip.signclip_lag_sec)
            metrics["signclip_lag_sec"] = round(lag, 3)
            if th.signclip_min_lag_keep <= lag <= th.signclip_max_lag_keep:
                passed.append("signclip_lag")
            elif th.signclip_min_lag_quarantine <= lag <= th.signclip_max_lag_quarantine:
                quarantined.append("signclip_lag")
                reasons.append(
                    f"SignCLIP lag {lag:.2f}s outside [{th.signclip_min_lag_keep}, {th.signclip_max_lag_keep}]s (quarantined)."
                )
            else:
                failed.append("signclip_lag")
                reasons.append(
                    f"SignCLIP lag {lag:.2f}s outside [{th.signclip_min_lag_quarantine}, {th.signclip_max_lag_quarantine}]s."
                )

        if failed:
            decision = QCDecision.REJECT
        elif quarantined:
            decision = QCDecision.QUARANTINE
        else:
            decision = QCDecision.KEEP

        return PoseQCAuditRecord(
            clip_id=clip.clip_id,
            decision=decision,
            metrics=metrics,
            passed_checks=tuple(passed),
            quarantine_checks=tuple(quarantined),
            failed_checks=tuple(failed),
            reasons=tuple(reasons),
            thresholds_version=th.version,
            rig_format=clip.rig_format,
        )

    def evaluate_batch(self, clips: Sequence[PoseClipInput]) -> dict[str, Any]:
        """Run QC across a batch of clips and return summary counts + audit records."""
        records = [self.evaluate(c) for c in clips]
        counts = {d.value: 0 for d in QCDecision}
        for rec in records:
            counts[rec.decision.value] += 1
        return {
            "total": len(records),
            "counts": counts,
            "keep_ids": [r.clip_id for r in records if r.decision is QCDecision.KEEP],
            "quarantine_ids": [
                r.clip_id for r in records if r.decision is QCDecision.QUARANTINE
            ],
            "reject_ids": [r.clip_id for r in records if r.decision is QCDecision.REJECT],
            "records": [r.to_dict() for r in records],
        }
