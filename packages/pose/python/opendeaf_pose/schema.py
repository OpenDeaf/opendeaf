"""Frozen constants and Pydantic schemas for `opendeaf.pose.v1`.

Exact byte/index parity with `packages/pose/ts/src/schema.ts`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Optional

import numpy as np
from pydantic import BaseModel, Field

SCHEMA_VERSION = "opendeaf.pose.v1"
CANONICAL_FPS = 24

BODY_JOINT_NAMES: tuple[str, ...] = (
    "nose",
    "neck",
    "left_eye",
    "right_eye",
    "left_ear",
    "right_ear",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "mid_hip",
)

HAND_JOINT_NAMES: tuple[str, ...] = (
    "wrist",
    "thumb_cmc",
    "thumb_mcp",
    "thumb_ip",
    "thumb_tip",
    "index_mcp",
    "index_pip",
    "index_dip",
    "index_tip",
    "middle_mcp",
    "middle_pip",
    "middle_dip",
    "middle_tip",
    "ring_mcp",
    "ring_pip",
    "ring_dip",
    "ring_tip",
    "pinky_mcp",
    "pinky_pip",
    "pinky_dip",
    "pinky_tip",
)

FINGERTIP_INDICES: tuple[int, ...] = (4, 8, 12, 16, 20)
HAND_KEY_VELOCITY_INDICES: tuple[int, ...] = (0, 4, 8, 12, 16, 20, 9)

GEOMETRIC_FACE_RATIO_NAMES: tuple[str, ...] = (
    "left_brow_height",
    "right_brow_height",
    "brow_furrow",
    "left_eye_open",
    "right_eye_open",
    "mouth_width",
    "mouth_open",
    "mouth_aspect",
    "lip_pucker",
    "lip_corner_asym",
)

ARKIT_BLENDSHAPE_NAMES: tuple[str, ...] = (
    "browDownLeft", "browDownRight", "browInnerUp", "browOuterUpLeft", "browOuterUpRight",
    "cheekPuff", "cheekSquintLeft", "cheekSquintRight", "eyeBlinkLeft", "eyeBlinkRight",
    "eyeLookDownLeft", "eyeLookDownRight", "eyeLookInLeft", "eyeLookInRight",
    "eyeLookOutLeft", "eyeLookOutRight", "eyeLookUpLeft", "eyeLookUpRight",
    "eyeSquintLeft", "eyeSquintRight", "eyeWideLeft", "eyeWideRight",
    "jawForward", "jawLeft", "jawOpen", "jawRight",
    "mouthClose", "mouthDimpleLeft", "mouthDimpleRight", "mouthFrownLeft", "mouthFrownRight",
    "mouthFunnel", "mouthLeft", "mouthLowerDownLeft", "mouthLowerDownRight",
    "mouthPressLeft", "mouthPressRight", "mouthPucker", "mouthRight",
    "mouthRollLower", "mouthRollUpper", "mouthShrugLower", "mouthShrugUpper",
    "mouthSmileLeft", "mouthSmileRight", "mouthStretchLeft", "mouthStretchRight",
    "mouthUpperUpLeft", "mouthUpperUpRight", "noseSneerLeft", "noseSneerRight", "tongueOut",
)

PRIORITY_SIGN_LANGUAGES: tuple[str, ...] = ("hksl", "csl", "asl", "family")

NUM_BODY_JOINTS = 13
NUM_HAND_JOINTS = 21
NUM_CONTACT_DISTS = 15
NUM_ARKIT_BLENDSHAPES = 52
NUM_FACE_RATIOS = 10

BODY_DIM = 78
HAND_DIM = 102
FACE_DIM = 74
TOTAL_FRAME_DIM = BODY_DIM + HAND_DIM * 2 + FACE_DIM  # 356

BODY_SLICE = slice(0, BODY_DIM)
LEFT_HAND_SLICE = slice(BODY_DIM, BODY_DIM + HAND_DIM)
RIGHT_HAND_SLICE = slice(BODY_DIM + HAND_DIM, BODY_DIM + HAND_DIM * 2)
FACE_SLICE = slice(BODY_DIM + HAND_DIM * 2, TOTAL_FRAME_DIM)


SupportState = Literal["measured", "derived", "generated", "unknown"]


class ClipProvenance(BaseModel):
    source: str
    extractor_version: str = "opendeaf-0.1"
    license: str = "private-local"
    allow_public_training: bool = False
    allow_commercial_redistribution: bool = False
    consent_note: Optional[str] = None
    # Legacy records without explicit support metadata decode conservatively as "unknown".
    measurement_support: SupportState = "unknown"
    stream_kind: Optional[str] = None


def decode_legacy_provenance(data: dict) -> ClipProvenance:
    """Decode legacy provenance metadata, defaulting absent measurement support to 'unknown'."""
    payload = dict(data)
    if payload.get("measurement_support") is None:
        payload["measurement_support"] = "unknown"
    return ClipProvenance.model_validate(payload)


@dataclass
class CanonicalPoseClip:
    """In-memory vectorized representation of a 24 FPS canonical sign clip.

    Attributes:
        features: float32 array of shape [T, 356]
        confidence: float32 array of shape [T, 4] for (body, left_hand, right_hand, face)
        has_3d: bool array of shape [T]
        has_left_hand: bool array of shape [T]
        has_right_hand: bool array of shape [T]
        has_arkit_face: bool array of shape [T]
        has_face_ratios: bool array of shape [T]
    """

    clip_id: str
    sign_language: str
    features: np.ndarray
    confidence: np.ndarray
    has_3d: np.ndarray
    has_left_hand: np.ndarray
    has_right_hand: np.ndarray
    has_arkit_face: np.ndarray
    has_face_ratios: np.ndarray
    provenance: ClipProvenance
    fps: int = CANONICAL_FPS
    spoken_language: Optional[str] = None
    written_script: Optional[str] = None
    handedness: Literal["right", "left", "ambidextrous", "unknown"] = "unknown"
    clip_origin: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float32))
    clip_scale: float = 1.0
    left_palm_scale: float = 0.22
    right_palm_scale: float = 0.22
    schema_version: str = SCHEMA_VERSION
    frame_measured_mask: Optional[np.ndarray] = None

    @property
    def num_frames(self) -> int:
        return int(self.features.shape[0])

    @property
    def measurement_support(self) -> SupportState:
        return self.provenance.measurement_support

    def validate_shapes(self) -> None:
        if not isinstance(self.features, np.ndarray):
            raise ValueError(f"Expected features to be numpy.ndarray, got {type(self.features).__name__}")
        if self.features.ndim != 2 or self.features.shape[1] != TOTAL_FRAME_DIM:
            raise ValueError(f"Expected features shape [T, {TOTAL_FRAME_DIM}], got {self.features.shape}")
        if not np.issubdtype(self.features.dtype, np.floating):
            raise ValueError(f"Expected floating features dtype, got {self.features.dtype}")
        if not bool(np.all(np.isfinite(self.features))):
            raise ValueError("features must contain only finite values")

        t = int(self.features.shape[0])
        if not isinstance(self.confidence, np.ndarray):
            raise ValueError(f"Expected confidence to be numpy.ndarray, got {type(self.confidence).__name__}")
        if self.confidence.shape != (t, 4):
            raise ValueError(f"Expected confidence shape [{t}, 4], got {self.confidence.shape}")
        if not np.issubdtype(self.confidence.dtype, np.floating):
            raise ValueError(f"Expected floating confidence dtype, got {self.confidence.dtype}")
        if not bool(np.all(np.isfinite(self.confidence))):
            raise ValueError("confidence must contain only finite values")
        if t > 0 and (float(np.min(self.confidence)) < 0.0 or float(np.max(self.confidence)) > 1.0):
            raise ValueError("confidence values must lie in [0.0, 1.0]")

        mask_fields: tuple[tuple[str, np.ndarray], ...] = (
            ("has_3d", self.has_3d),
            ("has_left_hand", self.has_left_hand),
            ("has_right_hand", self.has_right_hand),
            ("has_arkit_face", self.has_arkit_face),
            ("has_face_ratios", self.has_face_ratios),
        )
        for name, mask in mask_fields:
            if not isinstance(mask, np.ndarray):
                raise ValueError(f"Expected {name} to be numpy.ndarray, got {type(mask).__name__}")
            if mask.shape != (t,):
                raise ValueError(f"Expected {name} shape ({t},), got {mask.shape}")
            if mask.dtype != np.bool_:
                raise ValueError(f"Expected {name} dtype bool, got {mask.dtype}")

        if self.frame_measured_mask is not None:
            if not isinstance(self.frame_measured_mask, np.ndarray):
                raise ValueError(
                    f"Expected frame_measured_mask to be numpy.ndarray, got {type(self.frame_measured_mask).__name__}"
                )
            if self.frame_measured_mask.shape != (t,):
                raise ValueError(
                    f"Expected frame_measured_mask shape ({t},), got {self.frame_measured_mask.shape}"
                )
            if self.frame_measured_mask.dtype != np.bool_:
                raise ValueError(
                    f"Expected frame_measured_mask dtype bool, got {self.frame_measured_mask.dtype}"
                )

        if not isinstance(self.clip_origin, np.ndarray) or self.clip_origin.shape != (3,):
            raise ValueError(f"Expected clip_origin shape (3,), got {getattr(self.clip_origin, 'shape', None)}")
        if not np.issubdtype(self.clip_origin.dtype, np.floating) or not bool(np.all(np.isfinite(self.clip_origin))):
            raise ValueError("clip_origin must contain 3 finite floating values")

        for scalar_name, scalar_val in (
            ("clip_scale", self.clip_scale),
            ("left_palm_scale", self.left_palm_scale),
            ("right_palm_scale", self.right_palm_scale),
        ):
            if isinstance(scalar_val, bool) or not np.isfinite(scalar_val) or scalar_val <= 0.0:
                raise ValueError(f"{scalar_name} must be a positive finite number, got {scalar_val!r}")
        if type(self.fps) is not int or self.fps <= 0:
            raise ValueError(f"fps must be a positive integer, got {self.fps!r}")
