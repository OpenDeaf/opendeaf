"""Frozen constants and Pydantic schemas for `opensign.pose.v1`.

Exact byte/index parity with `packages/pose/ts/src/schema.ts`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Optional

import numpy as np
from pydantic import BaseModel, Field

SCHEMA_VERSION = "opensign.pose.v1"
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


class ClipProvenance(BaseModel):
    source: str
    extractor_version: str = "opensign-0.1"
    license: str = "private-local"
    allow_public_training: bool = False
    allow_commercial_redistribution: bool = False
    consent_note: Optional[str] = None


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

    @property
    def num_frames(self) -> int:
        return int(self.features.shape[0])

    def validate_shapes(self) -> None:
        t = self.features.shape[0]
        if self.features.ndim != 2 or self.features.shape[1] != TOTAL_FRAME_DIM:
            raise ValueError(f"Expected features shape [T, {TOTAL_FRAME_DIM}], got {self.features.shape}")
        if self.confidence.shape != (t, 4):
            raise ValueError(f"Expected confidence shape [{t}, 4], got {self.confidence.shape}")
