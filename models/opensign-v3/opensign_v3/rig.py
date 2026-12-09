"""Canonical 55-bone ``opensign.vrm55.v1`` rig, SO(3) Lie operators, and differentiable FK.

Matches ``packages/pose/spec/motion-v3/rig-vrm55.json`` and
``docs/OPENDEAF-100X-SOTA-BLUEPRINT.md`` Section 5 bit-for-bit:
  - Right-handed signer space in meters (+X signer-left, +Y up, +Z signer-forward).
  - Exact 55-bone topological ordering (parent[i] < i for all i > 0).
  - Local delta rotations represented as the first two columns of a 3x3 rotation matrix
    (Gram-Schmidt orthonormalization + right-handed cross product).
  - Single-owner 4-branch part factorization:
      * body       : 135D = root_xyz (3) + bones 0..21 (22 * 6)
      * left_hand  :  90D = bones 25..39 (15 * 6)
      * right_hand :  90D = bones 40..54 (15 * 6)
      * face       :  70D = bones 22..24 (3 * 6: leftEye, rightEye, jaw) + 52 ARKit weights
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Final, Literal

import torch
import torch.nn as nn
import torch.nn.functional as F

SCHEMA_ID: Final[str] = "opendeaf.motion.v3"
RIG_ID: Final[str] = "opensign.vrm55.v1"
RIG_HASH: Final[str] = "b879a2ad1a7405ee5ff22e4da811a7b67e0d48468c55419d5bceb7c95849e6de"
CANONICAL_FPS: Final[int] = 30
NUM_BONES: Final[int] = 55
NUM_FACE_CHANNELS: Final[int] = 52
IDENTITY_ROT6D: Final[tuple[float, ...]] = (1.0, 0.0, 0.0, 0.0, 1.0, 0.0)


@dataclass(frozen=True)
class BoneSpec:
    """Immutable specification of a single bone in ``opensign.vrm55.v1``."""

    index: int
    name: str
    parent: int  # -1 for root (hips)
    rest_offset_m: tuple[float, float, float]
    rest_direction: tuple[float, float, float]
    length_m: float


# Exact 55-bone hierarchy from packages/pose/spec/motion-v3/rig-vrm55.json.
BONE_SPECS: Final[tuple[BoneSpec, ...]] = (
    # Spine & head (0..5)
    BoneSpec(0, "hips", -1, (0.0, 0.0, 0.0), (0.0, 1.0, 0.0), 0.1),
    BoneSpec(1, "spine", 0, (0.0, 0.1, 0.0), (0.0, 1.0, 0.0), 0.14),
    BoneSpec(2, "chest", 1, (0.0, 0.14, 0.0), (0.0, 1.0, 0.0), 0.13),
    BoneSpec(3, "upperChest", 2, (0.0, 0.13, 0.0), (0.0, 1.0, 0.0), 0.11),
    BoneSpec(4, "neck", 3, (0.0, 0.11, 0.0), (0.0, 1.0, 0.0), 0.09),
    BoneSpec(5, "head", 4, (0.0, 0.09, 0.0), (0.0, 1.0, 0.0), 0.17),
    # Left arm (6..9)
    BoneSpec(6, "leftShoulder", 3, (0.05, 0.075, 0.0), (1.0, 0.0, 0.0), 0.13),
    BoneSpec(7, "leftUpperArm", 6, (0.13, 0.0, 0.0), (1.0, 0.0, 0.0), 0.28),
    BoneSpec(8, "leftLowerArm", 7, (0.28, 0.0, 0.0), (1.0, 0.0, 0.0), 0.25),
    BoneSpec(9, "leftHand", 8, (0.25, 0.0, 0.0), (1.0, 0.0, 0.0), 0.09),
    # Right arm (10..13)
    BoneSpec(10, "rightShoulder", 3, (-0.05, 0.075, 0.0), (-1.0, 0.0, 0.0), 0.13),
    BoneSpec(11, "rightUpperArm", 10, (-0.13, 0.0, 0.0), (-1.0, 0.0, 0.0), 0.28),
    BoneSpec(12, "rightLowerArm", 11, (-0.28, 0.0, 0.0), (-1.0, 0.0, 0.0), 0.25),
    BoneSpec(13, "rightHand", 12, (-0.25, 0.0, 0.0), (-1.0, 0.0, 0.0), 0.09),
    # Left leg (14..17)
    BoneSpec(14, "leftUpperLeg", 0, (0.09, -0.025, 0.0), (0.0, -1.0, 0.0), 0.42),
    BoneSpec(15, "leftLowerLeg", 14, (0.0, -0.42, 0.0), (0.0, -1.0, 0.0), 0.4),
    BoneSpec(16, "leftFoot", 15, (0.0, -0.4, 0.0), (0.0, -0.28, 0.96), 0.15),
    BoneSpec(17, "leftToes", 16, (0.0, -0.042, 0.144), (0.0, 0.0, 1.0), 0.08),
    # Right leg (18..21)
    BoneSpec(18, "rightUpperLeg", 0, (-0.09, -0.025, 0.0), (0.0, -1.0, 0.0), 0.42),
    BoneSpec(19, "rightLowerLeg", 18, (0.0, -0.42, 0.0), (0.0, -1.0, 0.0), 0.4),
    BoneSpec(20, "rightFoot", 19, (0.0, -0.4, 0.0), (0.0, -0.28, 0.96), 0.15),
    BoneSpec(21, "rightToes", 20, (0.0, -0.042, 0.144), (0.0, 0.0, 1.0), 0.08),
    # Eyes & jaw (22..24)
    BoneSpec(22, "leftEye", 5, (0.032, 0.09, 0.075), (0.0, 0.0, 1.0), 0.012),
    BoneSpec(23, "rightEye", 5, (-0.032, 0.09, 0.075), (0.0, 0.0, 1.0), 0.012),
    BoneSpec(24, "jaw", 5, (0.0, 0.045, 0.015), (0.0, -0.6, 0.8), 0.075),
    # Left fingers (25..39)
    BoneSpec(25, "leftThumbMetacarpal", 9, (0.024, 0.0, 0.029), (0.8, 0.0, 0.6), 0.035),
    BoneSpec(26, "leftThumbProximal", 25, (0.028, 0.0, 0.021), (0.8, 0.0, 0.6), 0.03),
    BoneSpec(27, "leftThumbDistal", 26, (0.024, 0.0, 0.018), (0.8, 0.0, 0.6), 0.023),
    BoneSpec(28, "leftIndexProximal", 9, (0.09, 0.0, 0.026), (1.0, 0.0, 0.0), 0.044),
    BoneSpec(29, "leftIndexIntermediate", 28, (0.044, 0.0, 0.0), (1.0, 0.0, 0.0), 0.026),
    BoneSpec(30, "leftIndexDistal", 29, (0.026, 0.0, 0.0), (1.0, 0.0, 0.0), 0.019),
    BoneSpec(31, "leftMiddleProximal", 9, (0.09, 0.0, 0.008), (1.0, 0.0, 0.0), 0.048),
    BoneSpec(32, "leftMiddleIntermediate", 31, (0.048, 0.0, 0.0), (1.0, 0.0, 0.0), 0.03),
    BoneSpec(33, "leftMiddleDistal", 32, (0.03, 0.0, 0.0), (1.0, 0.0, 0.0), 0.022),
    BoneSpec(34, "leftRingProximal", 9, (0.09, 0.0, -0.012), (1.0, 0.0, 0.0), 0.044),
    BoneSpec(35, "leftRingIntermediate", 34, (0.044, 0.0, 0.0), (1.0, 0.0, 0.0), 0.028),
    BoneSpec(36, "leftRingDistal", 35, (0.028, 0.0, 0.0), (1.0, 0.0, 0.0), 0.02),
    BoneSpec(37, "leftLittleProximal", 9, (0.09, 0.0, -0.031), (1.0, 0.0, 0.0), 0.035),
    BoneSpec(38, "leftLittleIntermediate", 37, (0.035, 0.0, 0.0), (1.0, 0.0, 0.0), 0.022),
    BoneSpec(39, "leftLittleDistal", 38, (0.022, 0.0, 0.0), (1.0, 0.0, 0.0), 0.016),
    # Right fingers (40..54)
    BoneSpec(40, "rightThumbMetacarpal", 13, (-0.024, 0.0, 0.029), (-0.8, 0.0, 0.6), 0.035),
    BoneSpec(41, "rightThumbProximal", 40, (-0.028, 0.0, 0.021), (-0.8, 0.0, 0.6), 0.03),
    BoneSpec(42, "rightThumbDistal", 41, (-0.024, 0.0, 0.018), (-0.8, 0.0, 0.6), 0.023),
    BoneSpec(43, "rightIndexProximal", 13, (-0.09, 0.0, 0.026), (-1.0, 0.0, 0.0), 0.044),
    BoneSpec(44, "rightIndexIntermediate", 43, (-0.044, 0.0, 0.0), (-1.0, 0.0, 0.0), 0.026),
    BoneSpec(45, "rightIndexDistal", 44, (-0.026, 0.0, 0.0), (-1.0, 0.0, 0.0), 0.019),
    BoneSpec(46, "rightMiddleProximal", 13, (-0.09, 0.0, 0.008), (-1.0, 0.0, 0.0), 0.048),
    BoneSpec(47, "rightMiddleIntermediate", 46, (-0.048, 0.0, 0.0), (-1.0, 0.0, 0.0), 0.03),
    BoneSpec(48, "rightMiddleDistal", 47, (-0.03, 0.0, 0.0), (-1.0, 0.0, 0.0), 0.022),
    BoneSpec(49, "rightRingProximal", 13, (-0.09, 0.0, -0.012), (-1.0, 0.0, 0.0), 0.044),
    BoneSpec(50, "rightRingIntermediate", 49, (-0.044, 0.0, 0.0), (-1.0, 0.0, 0.0), 0.028),
    BoneSpec(51, "rightRingDistal", 50, (-0.028, 0.0, 0.0), (-1.0, 0.0, 0.0), 0.02),
    BoneSpec(52, "rightLittleProximal", 13, (-0.09, 0.0, -0.031), (-1.0, 0.0, 0.0), 0.035),
    BoneSpec(53, "rightLittleIntermediate", 52, (-0.035, 0.0, 0.0), (-1.0, 0.0, 0.0), 0.022),
    BoneSpec(54, "rightLittleDistal", 53, (-0.022, 0.0, 0.0), (-1.0, 0.0, 0.0), 0.016),
)

BONE_NAMES: Final[tuple[str, ...]] = tuple(b.name for b in BONE_SPECS)
BONE_INDEX: Final[dict[str, int]] = {b.name: b.index for b in BONE_SPECS}
PARENT_INDICES: Final[tuple[int, ...]] = tuple(b.parent for b in BONE_SPECS)
REST_OFFSETS_M: Final[tuple[tuple[float, float, float], ...]] = tuple(b.rest_offset_m for b in BONE_SPECS)
REST_DIRECTIONS: Final[tuple[tuple[float, float, float], ...]] = tuple(b.rest_direction for b in BONE_SPECS)
BONE_LENGTHS_M: Final[tuple[float, ...]] = tuple(b.length_m for b in BONE_SPECS)

# Exact 52 ARKit face channels (packages/pose/ts/src/schema.ts:74 & rig-vrm55.json)
FACE_CHANNELS: Final[tuple[str, ...]] = (
    "browDownLeft",
    "browDownRight",
    "browInnerUp",
    "browOuterUpLeft",
    "browOuterUpRight",
    "cheekPuff",
    "cheekSquintLeft",
    "cheekSquintRight",
    "eyeBlinkLeft",
    "eyeBlinkRight",
    "eyeLookDownLeft",
    "eyeLookDownRight",
    "eyeLookInLeft",
    "eyeLookInRight",
    "eyeLookOutLeft",
    "eyeLookOutRight",
    "eyeLookUpLeft",
    "eyeLookUpRight",
    "eyeSquintLeft",
    "eyeSquintRight",
    "eyeWideLeft",
    "eyeWideRight",
    "jawForward",
    "jawLeft",
    "jawOpen",
    "jawRight",
    "mouthClose",
    "mouthDimpleLeft",
    "mouthDimpleRight",
    "mouthFrownLeft",
    "mouthFrownRight",
    "mouthFunnel",
    "mouthLeft",
    "mouthLowerDownLeft",
    "mouthLowerDownRight",
    "mouthPressLeft",
    "mouthPressRight",
    "mouthPucker",
    "mouthRight",
    "mouthRollLower",
    "mouthRollUpper",
    "mouthShrugLower",
    "mouthShrugUpper",
    "mouthSmileLeft",
    "mouthSmileRight",
    "mouthStretchLeft",
    "mouthStretchRight",
    "mouthUpperUpLeft",
    "mouthUpperUpRight",
    "noseSneerLeft",
    "noseSneerRight",
    "tongueOut",
)

# 16-bit contact word channels: low 8 bits = contact, high 8 bits = observed/known mask.
# Matches packages/pose/spec/motion-v3/golden/generate.py (0x2501 -> L_face contact; L_opp_palm & R_torso no-contact).
CONTACT_CHANNEL_NAMES: Final[tuple[str, ...]] = (
    "L_face",
    "L_torso",
    "L_opp_palm",
    "L_own_palm",
    "R_face",
    "R_torso",
    "R_opp_palm",
    "R_own_palm",
)
CONTACT_BIT: Final[dict[str, int]] = {name: i for i, name in enumerate(CONTACT_CHANNEL_NAMES)}

# Key landmark / anatomical bone index groups
HIPS_IDX: Final[int] = 0
SPINE_IDX: Final[int] = 1
CHEST_IDX: Final[int] = 2
UPPER_CHEST_IDX: Final[int] = 3
NECK_IDX: Final[int] = 4
HEAD_IDX: Final[int] = 5
LEFT_SHOULDER_IDX: Final[int] = 6
LEFT_UPPER_ARM_IDX: Final[int] = 7
LEFT_LOWER_ARM_IDX: Final[int] = 8
LEFT_HAND_IDX: Final[int] = 9
RIGHT_SHOULDER_IDX: Final[int] = 10
RIGHT_UPPER_ARM_IDX: Final[int] = 11
RIGHT_LOWER_ARM_IDX: Final[int] = 12
RIGHT_HAND_IDX: Final[int] = 13

# Single-owner 4-branch bone index partition (pairwise disjoint, union = 0..54)
BODY_BONE_INDICES: Final[tuple[int, ...]] = tuple(range(0, 22))       # 22 bones -> 132D + 3D root = 135D
FACE_BONE_INDICES: Final[tuple[int, ...]] = (22, 23, 24)              #  3 bones ->  18D + 52D ARKit = 70D
LEFT_HAND_BONE_INDICES: Final[tuple[int, ...]] = tuple(range(25, 40))  # 15 bones ->  90D
RIGHT_HAND_BONE_INDICES: Final[tuple[int, ...]] = tuple(range(40, 55)) # 15 bones ->  90D

# Clash 3: 6-group observability face sub-partition (pairwise disjoint, union = FACE_BONE_INDICES + 0..51)
UPPER_FACE_BONE_INDICES: Final[tuple[int, ...]] = (24,)               # jaw
GAZE_BONE_INDICES: Final[tuple[int, ...]] = (22, 23)                  # leftEye, rightEye
UPPER_FACE_ARKIT_INDICES: Final[tuple[int, ...]] = tuple(range(0, 10)) + tuple(range(18, 51))  # 43 channels
GAZE_ARKIT_INDICES: Final[tuple[int, ...]] = tuple(range(10, 18))     # 8 eyeLook* channels
TONGUE_ARKIT_INDEX: Final[int] = 51                                   # tongueOut

BODY_BRANCH_DIM: Final[int] = 3 + len(BODY_BONE_INDICES) * 6          # 135
LEFT_HAND_BRANCH_DIM: Final[int] = len(LEFT_HAND_BONE_INDICES) * 6    #  90
RIGHT_HAND_BRANCH_DIM: Final[int] = len(RIGHT_HAND_BONE_INDICES) * 6  #  90
FACE_BRANCH_DIM: Final[int] = len(FACE_BONE_INDICES) * 6 + NUM_FACE_CHANNELS  # 70
UPPER_FACE_BRANCH_DIM: Final[int] = len(UPPER_FACE_BONE_INDICES) * 6 + len(UPPER_FACE_ARKIT_INDICES)  # 49
GAZE_BRANCH_DIM: Final[int] = len(GAZE_BONE_INDICES) * 6 + len(GAZE_ARKIT_INDICES)                    # 20
TONGUE_BRANCH_DIM: Final[int] = 1                                                                      #  1
FRAME_FLAT_DIM: Final[int] = (
    BODY_BRANCH_DIM + LEFT_HAND_BRANCH_DIM + RIGHT_HAND_BRANCH_DIM + FACE_BRANCH_DIM
)  # 385


def _autocast_disabled(tensor: torch.Tensor):
    """Return an FP32-island context manager with AMP autocast disabled for ``tensor.device``."""
    device_type = tensor.device.type
    if device_type not in ("cuda", "cpu", "xpu", "mps", "hpu", "privateuseone"):
        device_type = "cpu"
    return torch.amp.autocast(device_type=device_type, enabled=False)


def _work_float_dtype(*tensors: torch.Tensor) -> torch.dtype:
    """Select FP64 if all input floating tensors are FP64, else FP32."""
    if tensors and all(t.dtype == torch.float64 for t in tensors):
        return torch.float64
    return torch.float32

# Distal phalanx bone indices (5 per hand: thumb, index, middle, ring, little)
LEFT_DISTAL_INDICES: Final[tuple[int, ...]] = (27, 30, 33, 36, 39)
RIGHT_DISTAL_INDICES: Final[tuple[int, ...]] = (42, 45, 48, 51, 54)

# Finger joint categories for anatomical ROM checks
LEFT_FINGER_MCP_INDICES: Final[tuple[int, ...]] = (28, 31, 34, 37)
RIGHT_FINGER_MCP_INDICES: Final[tuple[int, ...]] = (43, 46, 49, 52)
LEFT_FINGER_HINGE_INDICES: Final[tuple[int, ...]] = (29, 30, 32, 33, 35, 36, 38, 39)
RIGHT_FINGER_HINGE_INDICES: Final[tuple[int, ...]] = (44, 45, 47, 48, 50, 51, 53, 54)
LEFT_THUMB_INDICES: Final[tuple[int, ...]] = (25, 26, 27)
RIGHT_THUMB_INDICES: Final[tuple[int, ...]] = (40, 41, 42)


# Source indices in destination (VRM wire) order, excluding the standalone MANO wrist.
VRM15_FROM_MANO15: Final = (12, 13, 14, 0, 1, 2, 3, 4, 5, 9, 10, 11, 6, 7, 8)
VRM55_FROM_SMPLX: Final = (
    0, 3, 6, 9, 12, 15, 13, 16, 18, 20, 14, 17, 19, 21,
    1, 4, 7, 10, 2, 5, 8, 11, 23, 24, 22,
    *(25 + i for i in VRM15_FROM_MANO15), *(40 + i for i in VRM15_FROM_MANO15),
)


def _tip_offsets(indices: tuple[int, ...]) -> tuple[tuple[float, ...], ...]:
    return tuple(tuple(x * BONE_LENGTHS_M[i] for x in REST_DIRECTIONS[i]) for i in indices)


LEFT_FINGERTIP_OFFSETS_M: Final = _tip_offsets(LEFT_DISTAL_INDICES)
RIGHT_FINGERTIP_OFFSETS_M: Final = _tip_offsets(RIGHT_DISTAL_INDICES)


def rest_offsets_tensor(
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Return ``[55, 3]`` canonical bone rest offsets in meters."""
    return torch.tensor(REST_OFFSETS_M, device=device, dtype=dtype)


def rest_directions_tensor(
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Return ``[55, 3]`` canonical bone unit rest directions."""
    return torch.tensor(REST_DIRECTIONS, device=device, dtype=dtype)


def bone_lengths_tensor(
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Return ``[55]`` canonical bone lengths in meters."""
    return torch.tensor(BONE_LENGTHS_M, device=device, dtype=dtype)


def identity_rot6d(
    *batch_shape: int,
    num_bones: int = NUM_BONES,
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Return canonical identity 6D rotations ``[*batch_shape, num_bones, 6]``."""
    base = torch.tensor(IDENTITY_ROT6D, device=device, dtype=dtype)
    view_shape = (1,) * (len(batch_shape) + 1) + (6,)
    return base.view(view_shape).expand(*batch_shape, num_bones, 6).clone()


def unpack_contact_word(contact_word: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Decode u16 ``contact_word`` tensor ``[...]`` into ``(contact_bits, known_bits)``.

    Both returned tensors have shape ``[..., 8]`` and dtype ``torch.bool``.
    Channel ordering matches :data:`CONTACT_CHANNEL_NAMES`:
    ``[L_face, L_torso, L_opp_palm, L_own_palm, R_face, R_torso, R_opp_palm, R_own_palm]``.
    """
    cw = contact_word.to(torch.int64)
    shifts = torch.arange(8, device=cw.device, dtype=torch.int64)
    contact_bits = ((cw.unsqueeze(-1) >> shifts) & 1).bool()
    known_bits = ((cw.unsqueeze(-1) >> (shifts + 8)) & 1).bool()
    return contact_bits, known_bits


def pack_contact_word(contact_bits: torch.Tensor, known_bits: torch.Tensor) -> torch.Tensor:
    """Encode boolean/0-1 ``[..., 8]`` contact & known masks into a u16-valued int64 tensor."""
    shifts = torch.arange(8, device=contact_bits.device, dtype=torch.int64)
    c = (contact_bits.to(torch.int64) & 1) << shifts
    k = (known_bits.to(torch.int64) & 1) << (shifts + 8)
    return (c | k).sum(dim=-1)


def unpack_bone_mask(bone_mask: torch.Tensor) -> torch.Tensor:
    """Decode u64 ``bone_mask`` tensor ``[...]`` into ``[..., 55]`` boolean mask."""
    bm = bone_mask.to(torch.int64)
    shifts = torch.arange(NUM_BONES, device=bm.device, dtype=torch.int64)
    return ((bm.unsqueeze(-1) >> shifts) & 1).bool()


def unpack_face_mask(face_mask_word: torch.Tensor) -> torch.Tensor:
    """Expand a packed integer word to 52 observed-channel flags in wire order."""
    if face_mask_word.is_floating_point() or face_mask_word.is_complex() or face_mask_word.dtype == torch.bool:
        raise ValueError("Packed face_mask must contain integer words")
    word = face_mask_word.to(torch.int64)
    if ((word >> NUM_FACE_CHANNELS) != 0).any():
        raise ValueError("Reserved face_mask bits 52..63 must be zero")
    shifts = torch.arange(NUM_FACE_CHANNELS, device=word.device)
    return ((word.unsqueeze(-1) >> shifts) & 1).bool()


def rot6d_to_matrix(rot6d: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Differentiable Gram-Schmidt reconstruction from 6D rotation to ``SO(3)``.

    Follows the exact ``opendeaf.motion.v3`` wire convention: ``rot6d[..., 0:3]`` and
    ``rot6d[..., 3:6]`` are the first two **columns** of the 3x3 rotation matrix.

    P0-02 hardened FP32 island:
      - Executes with AMP autocast disabled in FP32 (preserving FP64 if given FP64).
      - Uses actual vector norms (``c1_norm``, ``c2_norm``) and detects relative
        collinearity (``1e-5`` threshold) as well as degenerate/zero vectors.
      - Uses deterministic ``one_hot(argmin(|c1|))`` orthogonal fallback plus a
        right-handed cross-product rebuild so collinear/zero inputs achieve exact
        ``det_err = 0.0`` and ``orth_err = 0.0`` with strictly finite gradients.

    Args:
        rot6d: Tensor of shape ``[..., 6]``.
        eps: Numerical floor for safe normalization.

    Returns:
        Proper orthonormal rotation matrices of shape ``[..., 3, 3]`` with ``det(R) = +1``.
    """
    if rot6d.shape[-1] != 6:
        raise ValueError(f"Expected last dim 6 for rot6d, got {rot6d.shape[-1]}")
    orig_dtype = rot6d.dtype
    with _autocast_disabled(rot6d):
        work_dtype = _work_float_dtype(rot6d)
        r6 = rot6d.to(work_dtype)
        a1 = r6[..., 0:3]
        a2 = r6[..., 3:6]

        norm_floor = max(float(eps), 1e-6)
        norm_floor_sq = norm_floor * norm_floor

        a1_sq = (a1 * a1).sum(dim=-1, keepdim=True)
        bad_a1 = a1_sq <= norm_floor_sq
        safe_a1_sq = torch.where(bad_a1, torch.ones_like(a1_sq), a1_sq)
        c1_norm = torch.sqrt(safe_a1_sq)
        e1 = torch.zeros_like(a1)
        e1[..., 0] = 1.0
        c1 = torch.where(bad_a1, e1, a1 / c1_norm)

        proj = (c1 * a2).sum(dim=-1, keepdim=True) * c1
        u2 = a2 - proj
        a2_sq = (a2 * a2).sum(dim=-1, keepdim=True)
        u2_sq = (u2 * u2).sum(dim=-1, keepdim=True)

        # Relative collinearity threshold 1e-5 (squared: 1e-10) + absolute floor
        collinear = (
            (a2_sq <= norm_floor_sq)
            | (u2_sq <= norm_floor_sq)
            | (u2_sq <= (1e-10 * a2_sq))
        )
        safe_u2_sq = torch.where(collinear, torch.ones_like(u2_sq), u2_sq)
        c2_norm = torch.sqrt(safe_u2_sq)
        c2_gs = u2 / c2_norm

        # Deterministic orthogonal fallback: one_hot(argmin(|c1|))
        min_axis = c1.detach().abs().argmin(dim=-1)
        fb = F.one_hot(min_axis, num_classes=3).to(dtype=work_dtype, device=c1.device)
        fb_orth = fb - (c1 * fb).sum(dim=-1, keepdim=True) * c1
        fb_norm = torch.sqrt((fb_orth * fb_orth).sum(dim=-1, keepdim=True).clamp(min=1e-12))
        c2_fb = fb_orth / fb_norm

        c2_raw = torch.where(collinear, c2_fb, c2_gs)
        # Right-handed cross-product rebuild guarantees exact unit orthogonality and det = +1
        c3_raw = torch.linalg.cross(c1, c2_raw, dim=-1)
        c3_sq = (c3_raw * c3_raw).sum(dim=-1, keepdim=True)
        safe_c3_sq = torch.where(c3_sq <= 1e-12, torch.ones_like(c3_sq), c3_sq)
        c3 = c3_raw / torch.sqrt(safe_c3_sq)
        c2 = torch.linalg.cross(c3, c1, dim=-1)

        mat = torch.stack((c1, c2, c3), dim=-1)
    return mat.to(orig_dtype)


def matrix_to_rot6d(rot_mats: torch.Tensor) -> torch.Tensor:
    """Extract canonical 6D representation (first two columns) from ``[..., 3, 3]`` matrices."""
    if rot_mats.shape[-2:] != (3, 3):
        raise ValueError(f"Expected trailing shape (3, 3), got {rot_mats.shape[-2:]}")
    return torch.cat((rot_mats[..., :, 0], rot_mats[..., :, 1]), dim=-1)


class AnatomicalHand21Decoder(nn.Module):
    """Bound hand logits and return wire rotations [..., 90] and joint angles [..., 21]."""

    num_dof: Final[int] = 21

    def __init__(
        self, side: Literal["left", "right"], softplus_beta: float = 12.0, couple_dip: bool = True
    ) -> None:
        super().__init__()
        if side not in ("left", "right") or softplus_beta <= 0:
            raise ValueError("Expected left/right hand and positive softplus_beta")
        self.side_sign = 1 if side == "left" else -1
        self.beta = softplus_beta
        self.couple_dip = couple_dip
        lo = [-30, -60, -20, -15, -20]
        hi = [80, 45, 75, 75, 85]
        for abd_lo, abd_hi in ((-22, 22), (-20, 20), (-20, 20), (-28, 22)):
            lo.extend((-20, abd_lo, -5, -10))
            hi.extend((95, abd_hi, 105, 85))
        self.register_buffer("lo", torch.deg2rad(torch.tensor(lo).float()))
        self.register_buffer("hi", torch.deg2rad(torch.tensor(hi).float()))
        indices = LEFT_HAND_BONE_INDICES if side == "left" else RIGHT_HAND_BONE_INDICES
        direction = torch.tensor([REST_DIRECTIONS[i] for i in indices])
        up = direction.new_tensor((0, 1, 0)).expand_as(direction)
        basis = torch.stack((torch.linalg.cross(direction, -up), up, direction), dim=-1)
        self.register_buffer("basis", basis)

    def forward(self, logits_21: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if logits_21.shape[-1] != 21:
            raise ValueError("Expected 21 hand logits")
        with _autocast_disabled(logits_21):
            u = logits_21.to(_work_float_dtype(logits_21))
            lo, hi = self.lo.to(u), self.hi.to(u)
            span = hi - lo

            # Written as a sigmoid difference to give exactly zero at neutral logits.
            def shifted(logits, neutral, low, width):
                bias = torch.logit(((neutral - low) / width).clamp(0.001, 0.999))
                return neutral + width * ((logits + bias).sigmoid() - bias.sigmoid())

            independent = shifted(u, torch.zeros_like(lo), lo, span)
            angles = independent.clone()
            # Subtract softplus(0) so tendon and saddle coupling also preserve neutral.
            rest = math.log(2.0) / self.beta
            opp = (0.55 * F.softplus(independent[..., 0], beta=self.beta)
                   + 0.45 * F.softplus(-independent[..., 1], beta=self.beta) - rest)
            opp = opp.clamp(0, math.radians(65))
            angles[..., 2] = shifted(u[..., 2], opp, lo[2], span[2])
            if self.couple_dip:
                dip = slice(8, 21, 4)
                pip = independent[..., 7:21:4]
                nominal = 0.65 * (F.softplus(pip, beta=self.beta) - rest)
                angles[..., dip] = shifted(u[..., dip], nominal, lo[dip], span[dip])

            flex = angles[..., [0, 3, 4, 5, 7, 8, 9, 11, 12, 13, 15, 16, 17, 19, 20]]
            abd = torch.zeros_like(flex)
            abd[..., ::3] = -self.side_sign * angles[..., [1, 6, 10, 14, 18]]
            opp = torch.zeros_like(flex)
            opp[..., 0] = self.side_sign * angles[..., 2]

            # Intrinsic X-Y-Z composition in each side's right-handed anatomical basis.
            cx, sx = flex.cos(), flex.sin()
            cy, sy = abd.cos(), abd.sin()
            cz, sz = opp.cos(), opp.sin()
            anat = torch.stack((
                cy * cz, -cy * sz, sy,
                cx * sz + sx * sy * cz, cx * cz - sx * sy * sz, -sx * cy,
                sx * sz - cx * sy * cz, sx * cz + cx * sy * sz, cx * cy,
            ), dim=-1).unflatten(-1, (3, 3))
            basis = self.basis.to(u)
            eye = torch.eye(3, device=u.device, dtype=u.dtype)
            local = eye + basis @ (anat - eye) @ basis.transpose(-1, -2)
            wire = matrix_to_rot6d(local).flatten(-2)
        return wire.to(logits_21.dtype), angles.to(logits_21.dtype)


def _rot_x_mat(angle: torch.Tensor) -> torch.Tensor:
    c, s = angle.cos(), angle.sin()
    z, o = torch.zeros_like(angle), torch.ones_like(angle)
    return torch.stack(
        (
            torch.stack((o, z, z), dim=-1),
            torch.stack((z, c, -s), dim=-1),
            torch.stack((z, s, c), dim=-1),
        ),
        dim=-2,
    )


def _rot_z_mat(angle: torch.Tensor) -> torch.Tensor:
    c, s = angle.cos(), angle.sin()
    z, o = torch.zeros_like(angle), torch.ones_like(angle)
    return torch.stack(
        (
            torch.stack((c, -s, z), dim=-1),
            torch.stack((s, c, z), dim=-1),
            torch.stack((z, z, o), dim=-1),
        ),
        dim=-2,
    )


class AnatomicalHand22Decoder(nn.Module):
    """Clash 4: Zero-twist transverse swing 22-DOF hand decoder (``[..., 22] -> [..., 90]``).

    DOF layout (``3 + 2 + 1 + 16 = 22``):
      - ``0..2``: Thumb CMC (3 DOF: flex ``[-30, 80]``, abd ``[-60, 45]``, pronation/twist ``[-20, 75]`` deg)
      - ``3..4``: Thumb MCP (2 DOF: zero-twist transverse swing ``f in [-20, 75]``, ``a in [-25, 25]`` deg
        in pronated basis ``B_s(psi_MCP)`` with ``psi_MCP = +50 deg`` mirror-tied by side ``s in {+1, -1}``)
      - ``5``   : Thumb IP  (1 DOF: flex ``i in [-20, 85]`` deg in ``B_s(psi_IP)`` with ``psi_IP = +20 deg``)
      - ``6..21``: 4 fingers x 4 DOF (MCP flex/abd zero-twist transverse swing + PIP flex + DIP flex)

    Guarantees exact ``0.000 deg`` false axial twist across the entire thumb MCP swing grid,
    exact neutral identity at zero logits, and exact bilateral X-mirror symmetry.
    """

    num_dof: Final[int] = 22

    def __init__(
        self,
        side: Literal["left", "right"],
        softplus_beta: float = 12.0,
        couple_dip: bool = True,
        psi_mcp_deg: float = 50.0,
        psi_ip_deg: float = 20.0,
    ) -> None:
        super().__init__()
        if side not in ("left", "right") or softplus_beta <= 0:
            raise ValueError("Expected left/right hand and positive softplus_beta")
        self.side = side
        self.side_sign = 1 if side == "left" else -1
        self.beta = softplus_beta
        self.couple_dip = couple_dip
        self.psi_mcp_deg = float(psi_mcp_deg)
        self.psi_ip_deg = float(psi_ip_deg)

        # Thumb: CMC (flex, abd, twist), MCP (flex, abd), IP (flex)
        lo = [-30.0, -60.0, -20.0, -20.0, -25.0, -20.0]
        hi = [80.0, 45.0, 75.0, 75.0, 25.0, 85.0]
        # 4 fingers (index, middle, ring, little): MCP flex, MCP abd, PIP flex, DIP flex
        for abd_lo, abd_hi in ((-22.0, 22.0), (-20.0, 20.0), (-20.0, 20.0), (-28.0, 22.0)):
            lo.extend((-20.0, abd_lo, -5.0, -10.0))
            hi.extend((95.0, abd_hi, 105.0, 85.0))
        self.register_buffer("lo", torch.deg2rad(torch.tensor(lo, dtype=torch.float32)))
        self.register_buffer("hi", torch.deg2rad(torch.tensor(hi, dtype=torch.float32)))

        indices = LEFT_HAND_BONE_INDICES if side == "left" else RIGHT_HAND_BONE_INDICES
        direction = torch.tensor([REST_DIRECTIONS[i] for i in indices], dtype=torch.float32)
        up = direction.new_tensor((0.0, 1.0, 0.0)).expand_as(direction)
        basis = torch.stack((torch.linalg.cross(direction, -up), up, direction), dim=-1)  # [15, 3, 3]
        # Pronated thumb MCP & IP frames: B_s(psi) = B_s(0) @ R_z(s * psi)
        psi_mcp = torch.tensor(self.side_sign * math.radians(self.psi_mcp_deg), dtype=torch.float32)
        psi_ip = torch.tensor(self.side_sign * math.radians(self.psi_ip_deg), dtype=torch.float32)
        basis_eff = basis.clone()
        basis_eff[1] = basis[1] @ _rot_z_mat(psi_mcp)
        basis_eff[2] = basis[2] @ _rot_z_mat(psi_ip)
        self.register_buffer("basis", basis)
        self.register_buffer("basis_eff", basis_eff)

    def angles_to_matrices(self, angles_22: torch.Tensor) -> torch.Tensor:
        """Map anatomical joint angles ``[..., 22]`` (radians) to ``[..., 15, 3, 3]`` local matrices."""
        if angles_22.shape[-1] != 22:
            raise ValueError(f"Expected 22 hand angles, got {angles_22.shape[-1]}")
        with _autocast_disabled(angles_22):
            q = angles_22.to(_work_float_dtype(angles_22))
            s = float(self.side_sign)
            zero = torch.zeros_like(q[..., 0])

            # 1. Thumb CMC (bone 0): zero-twist transverse swing * axial pronation twist
            w_cmc = torch.stack((q[..., 0], -s * q[..., 1], zero), dim=-1)
            anat_cmc = so3_exp(w_cmc) @ _rot_z_mat(s * q[..., 2])

            # 2. Thumb MCP (bone 1): exact zero-twist transverse swing exp([(f, -s*a, 0)]_x)
            w_mcp = torch.stack((q[..., 3], -s * q[..., 4], zero), dim=-1)
            anat_mcp = so3_exp(w_mcp)

            # 3. Thumb IP (bone 2): pure hinge R_x(i)
            anat_ip = _rot_x_mat(q[..., 5])

            # 4. Four fingers (bones 3..14): MCP zero-twist transverse swing + PIP/DIP hinges
            finger_anats: list[torch.Tensor] = []
            for f_idx in range(4):
                base = 6 + 4 * f_idx
                w_fmcp = torch.stack((q[..., base], -s * q[..., base + 1], zero), dim=-1)
                finger_anats.append(so3_exp(w_fmcp))
                finger_anats.append(_rot_x_mat(q[..., base + 2]))
                finger_anats.append(_rot_x_mat(q[..., base + 3]))

            anat = torch.stack((anat_cmc, anat_mcp, anat_ip, *finger_anats), dim=-3)  # [..., 15, 3, 3]
            basis = self.basis_eff.to(q)
            eye = torch.eye(3, device=q.device, dtype=q.dtype)
            local = eye + basis @ (anat - eye) @ basis.transpose(-1, -2)
        return local

    def forward(self, logits_22: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if logits_22.shape[-1] != 22:
            raise ValueError(f"Expected 22 hand logits, got {logits_22.shape[-1]}")
        with _autocast_disabled(logits_22):
            u = logits_22.to(_work_float_dtype(logits_22))
            lo, hi = self.lo.to(u), self.hi.to(u)
            span = hi - lo

            def shifted(logits, neutral, low, width):
                bias = torch.logit(((neutral - low) / width).clamp(0.001, 0.999))
                return neutral + width * ((logits + bias).sigmoid() - bias.sigmoid())

            independent = shifted(u, torch.zeros_like(lo), lo, span)
            angles = independent.clone()
            rest = math.log(2.0) / self.beta
            opp = (
                0.55 * F.softplus(independent[..., 0], beta=self.beta)
                + 0.45 * F.softplus(-independent[..., 1], beta=self.beta)
                - rest
            ).clamp(0.0, math.radians(65.0))
            angles[..., 2] = shifted(u[..., 2], opp, lo[2], span[2])
            if self.couple_dip:
                dip = slice(9, 22, 4)
                pip = independent[..., 8:22:4]
                nominal = 0.65 * (F.softplus(pip, beta=self.beta) - rest)
                angles[..., dip] = shifted(u[..., dip], nominal, lo[dip], span[dip])

            local = self.angles_to_matrices(angles)
            wire = matrix_to_rot6d(local).flatten(-2)
        return wire.to(logits_22.dtype), angles.to(logits_22.dtype)


def gauge_fix_thumb_cmc_mcp(
    R_cmc: torch.Tensor,
    R_mcp: torch.Tensor,
    side: Literal["left", "right"] = "left",
    *,
    cmc_twist_min_deg: float = -20.0,
    cmc_twist_max_deg: float = 75.0,
    return_info: bool = False,
) -> tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
    """Clash 4 ROM-bounded collinear gauge-fix transferring thumb MCP axial twist into CMC.

    Computes signed axial twist ``tau_CMC`` and ``tau_MCP`` about the canonical thumb bone axis
    ``u = REST_DIRECTIONS[25 or 40]`` (mirror-tied by ``side``), then applies:
        ``tau_push = clip(tau_MCP, cmc_twist_min - tau_CMC, cmc_twist_max - tau_CMC)``
        ``R_CMC' = R_CMC @ R_tw(s * tau_push)``
        ``R_MCP' = R_tw(-s * tau_push) @ R_MCP``

    Because ``REST_OFFSETS_M[26/41]`` is collinear with ``u``, ``R_CMC' @ R_MCP' == R_CMC @ R_MCP``
    and the MCP pivot position is preserved to machine precision, while any clamped residual
    ``tau_MCP - tau_push`` remains intact in FK.
    """
    if side not in ("left", "right"):
        raise ValueError(f"Expected side 'left' or 'right', got {side!r}")
    is_rot6d = R_cmc.shape[-1] == 6
    orig_dtype = R_cmc.dtype
    with _autocast_disabled(R_cmc):
        work_dtype = _work_float_dtype(R_cmc, R_mcp)
        M_cmc = rot6d_to_matrix(R_cmc.to(work_dtype)) if is_rot6d else R_cmc.to(work_dtype)
        M_mcp = rot6d_to_matrix(R_mcp.to(work_dtype)) if is_rot6d else R_mcp.to(work_dtype)

        s = 1.0 if side == "left" else -1.0
        idx = LEFT_THUMB_INDICES[0] if side == "left" else RIGHT_THUMB_INDICES[0]
        d = torch.tensor(REST_DIRECTIONS[idx], device=M_cmc.device, dtype=work_dtype)
        up = torch.tensor((0.0, 1.0, 0.0), device=M_cmc.device, dtype=work_dtype)
        B = torch.stack((torch.linalg.cross(d, -up), up, d), dim=-1)  # [3, 3]
        Bt = B.transpose(-1, -2)

        # Signed axial twist angle phi about d (right-handed), then signed pronation tau = s * phi
        A_cmc = Bt @ M_cmc @ B
        A_mcp = Bt @ M_mcp @ B
        tau_cmc = s * torch.atan2(A_cmc[..., 1, 0] - A_cmc[..., 0, 1], A_cmc[..., 0, 0] + A_cmc[..., 1, 1])
        tau_mcp = s * torch.atan2(A_mcp[..., 1, 0] - A_mcp[..., 0, 1], A_mcp[..., 0, 0] + A_mcp[..., 1, 1])

        lo = math.radians(cmc_twist_min_deg)
        hi = math.radians(cmc_twist_max_deg)
        tau_push = torch.clamp(tau_mcp, min=lo - tau_cmc, max=hi - tau_cmc)
        tau_residual = tau_mcp - tau_push

        R_push = so3_exp((s * tau_push).unsqueeze(-1) * d)
        R_unpush = so3_exp((-s * tau_push).unsqueeze(-1) * d)
        M_cmc_new = M_cmc @ R_push
        M_mcp_new = R_unpush @ M_mcp

        out_cmc = (matrix_to_rot6d(M_cmc_new) if is_rot6d else M_cmc_new).to(orig_dtype)
        out_mcp = (matrix_to_rot6d(M_mcp_new) if is_rot6d else M_mcp_new).to(orig_dtype)

    if return_info:
        return out_cmc, out_mcp, {
            "tau_cmc": tau_cmc,
            "tau_mcp": tau_mcp,
            "tau_push": tau_push,
            "tau_residual": tau_residual,
        }
    return out_cmc, out_mcp


def hat(omega: torch.Tensor) -> torch.Tensor:
    """Map rotation vectors ``[..., 3]`` to skew-symmetric ``so(3)`` matrices ``[..., 3, 3]``."""
    wx, wy, wz = omega.unbind(dim=-1)
    zero = torch.zeros_like(wx)
    row0 = torch.stack((zero, -wz, wy), dim=-1)
    row1 = torch.stack((wz, zero, -wx), dim=-1)
    row2 = torch.stack((-wy, wx, zero), dim=-1)
    return torch.stack((row0, row1, row2), dim=-2)


def vee(skew: torch.Tensor) -> torch.Tensor:
    """Extract ``[..., 3]`` vector from skew-symmetric ``[..., 3, 3]`` matrix."""
    wx = 0.5 * (skew[..., 2, 1] - skew[..., 1, 2])
    wy = 0.5 * (skew[..., 0, 2] - skew[..., 2, 0])
    wz = 0.5 * (skew[..., 1, 0] - skew[..., 0, 1])
    return torch.stack((wx, wy, wz), dim=-1)


def so3_exp(omega: torch.Tensor) -> torch.Tensor:
    """Differentiable exponential map ``so(3) -> SO(3)`` via Rodrigues' formula.

    P1-03 FP32 island: executes with AMP autocast disabled in FP32 (preserving FP64 if given FP64).
    Uses Taylor series below ``theta^2 < 1e-6`` with safe clamping before ``sqrt`` and
    division so forward and backward passes are strictly NaN-free at ``omega = 0``.

    Args:
        omega: Axis-angle rotation vectors ``[..., 3]`` in radians.

    Returns:
        Orthonormal rotation matrices ``[..., 3, 3]`` with ``det(R) = +1``.
    """
    orig_dtype = omega.dtype
    with _autocast_disabled(omega):
        w = omega.to(_work_float_dtype(omega))

        theta_sq = (w * w).sum(dim=-1, keepdim=True)
        small = theta_sq < 1e-6
        safe_theta_sq = torch.where(small, torch.ones_like(theta_sq), theta_sq)
        theta = torch.sqrt(safe_theta_sq)

        coeff_a = torch.where(
            small,
            1.0 - theta_sq / 6.0 + (theta_sq * theta_sq) / 120.0,
            torch.sin(theta) / theta,
        ).unsqueeze(-1)
        coeff_b = torch.where(
            small,
            0.5 - theta_sq / 24.0 + (theta_sq * theta_sq) / 720.0,
            (1.0 - torch.cos(theta)) / safe_theta_sq,
        ).unsqueeze(-1)

        K = hat(w)
        eye = torch.eye(3, device=w.device, dtype=w.dtype).expand_as(K)
        rot = eye + coeff_a * K + coeff_b * (K @ K)
    return rot.to(orig_dtype)


def so3_log(rot_mats: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    """Differentiable logarithm map ``SO(3) -> so(3)`` via Shepperd's quaternion extraction.

    P1-03 FP32 island:
      - Executes with AMP autocast disabled in FP32 (preserving FP64 if given FP64).
      - Uses Shepperd's 4-branch well-conditioned quaternion extraction (all radicands >= 1 on
        the selected branch) so ``cos(theta/2)`` stays linear in ``(pi - theta)`` near half-turns,
        completely eliminating the FP32 ``-pi + 5e-7`` sign-flip discontinuity and BF16 half-turn
        collapse while maintaining ``max_err < 1e-5`` near ``0`` and near ``+/-pi`` with finite grads.
    """
    if rot_mats.shape[-2:] != (3, 3):
        raise ValueError(f"Expected trailing shape (3, 3), got {rot_mats.shape[-2:]}")
    del eps  # Retained for backward-compatible signature

    orig_dtype = rot_mats.dtype
    with _autocast_disabled(rot_mats):
        work_dtype = _work_float_dtype(rot_mats)
        R = rot_mats.to(work_dtype)

        r00, r01, r02 = R[..., 0, 0], R[..., 0, 1], R[..., 0, 2]
        r10, r11, r12 = R[..., 1, 0], R[..., 1, 1], R[..., 1, 2]
        r20, r21, r22 = R[..., 2, 0], R[..., 2, 1], R[..., 2, 2]
        tr = r00 + r11 + r22

        d0 = 1.0 + tr
        d1 = 1.0 + r00 - r11 - r22
        d2 = 1.0 - r00 + r11 - r22
        d3 = 1.0 - r00 - r11 + r22
        best = torch.stack((d0, d1, d2, d3), dim=-1).argmax(dim=-1)

        s0 = 2.0 * torch.sqrt(torch.where(best == 0, d0.clamp(min=1e-12), torch.ones_like(d0)))
        s1 = 2.0 * torch.sqrt(torch.where(best == 1, d1.clamp(min=1e-12), torch.ones_like(d1)))
        s2 = 2.0 * torch.sqrt(torch.where(best == 2, d2.clamp(min=1e-12), torch.ones_like(d2)))
        s3 = 2.0 * torch.sqrt(torch.where(best == 3, d3.clamp(min=1e-12), torch.ones_like(d3)))

        q0 = torch.stack((0.25 * s0, (r21 - r12) / s0, (r02 - r20) / s0, (r10 - r01) / s0), dim=-1)
        q1 = torch.stack(((r21 - r12) / s1, 0.25 * s1, (r01 + r10) / s1, (r02 + r20) / s1), dim=-1)
        q2 = torch.stack(((r02 - r20) / s2, (r01 + r10) / s2, 0.25 * s2, (r12 + r21) / s2), dim=-1)
        q3 = torch.stack(((r10 - r01) / s3, (r02 + r20) / s3, (r12 + r21) / s3, 0.25 * s3), dim=-1)

        q_all = torch.stack((q0, q1, q2, q3), dim=-2)  # [..., 4, 4]
        idx = best.unsqueeze(-1).unsqueeze(-1).expand(*R.shape[:-2], 1, 4)
        q = torch.gather(q_all, dim=-2, index=idx).squeeze(-2)  # [..., 4] = (w, x, y, z)
        q_norm = torch.sqrt((q * q).sum(dim=-1, keepdim=True).clamp(min=1e-12))
        q = q / q_norm

        qw = q[..., 0:1]
        qv = q[..., 1:4]

        # Canonical hemisphere: qw >= 0; only fall back to deterministic hemisphere tie-break at exact qw == 0
        qx, qy, qz = qv[..., 0:1], qv[..., 1:2], qv[..., 2:3]
        canon_pos = torch.where(
            qx.abs() > 1e-6,
            qx > 0.0,
            torch.where(qy.abs() > 1e-6, qy > 0.0, qz >= 0.0),
        )
        flip = torch.where(qw.abs() > 1e-12, qw < 0.0, ~canon_pos)
        qw = torch.where(flip, -qw, qw)
        qv = torch.where(flip, -qv, qv)

        r_sq = (qv * qv).sum(dim=-1, keepdim=True)
        small = r_sq < 1e-6
        safe_r_sq = torch.where(small, torch.ones_like(r_sq), r_sq)
        r = torch.sqrt(safe_r_sq)

        # Small-angle Taylor: 2 * atan2(r, qw) / r = (2 / qw) * (1 - u^2/3 + u^4/5), u = r / qw
        qw_safe = torch.where(small, qw.clamp(min=0.5), torch.ones_like(qw))
        u_sq = r_sq / (qw_safe * qw_safe)
        scale_small = (2.0 / qw_safe) * (1.0 - u_sq / 3.0 + (u_sq * u_sq) / 5.0)
        scale_general = 2.0 * torch.atan2(r, qw) / r

        omega = torch.where(small, scale_small, scale_general) * qv
    return omega.to(orig_dtype)


def random_so3(
    *shape: int,
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float32,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Sample uniformly distributed (Haar measure) rotation matrices on ``SO(3)``.

    Uses normalized 4D Gaussian unit quaternions -> exact orthonormal 3x3 rotation matrices.
    """
    work_dtype = torch.float32 if dtype in (torch.float16, torch.bfloat16) else dtype
    q = torch.randn(*shape, 4, device=device, dtype=work_dtype, generator=generator)
    q = F.normalize(q, dim=-1, eps=1e-12)
    x, y, z, w = q.unbind(dim=-1)

    r00 = 1.0 - 2.0 * (y * y + z * z)
    r01 = 2.0 * (x * y - z * w)
    r02 = 2.0 * (x * z + y * w)
    r10 = 2.0 * (x * y + z * w)
    r11 = 1.0 - 2.0 * (x * x + z * z)
    r12 = 2.0 * (y * z - x * w)
    r20 = 2.0 * (x * z - y * w)
    r21 = 2.0 * (y * z + x * w)
    r22 = 1.0 - 2.0 * (x * x + y * y)

    row0 = torch.stack((r00, r01, r02), dim=-1)
    row1 = torch.stack((r10, r11, r12), dim=-1)
    row2 = torch.stack((r20, r21, r22), dim=-1)
    return torch.stack((row0, row1, row2), dim=-2).to(dtype)


def _build_fk_levels() -> tuple[tuple[tuple[int, ...], tuple[int, ...]], ...]:
    depths = [0] * NUM_BONES
    for idx, parent in enumerate(PARENT_INDICES):
        depths[idx] = 0 if parent < 0 else depths[parent] + 1
    levels: list[tuple[tuple[int, ...], tuple[int, ...]]] = []
    for d in range(1, max(depths) + 1):
        ch = tuple(i for i, dd in enumerate(depths) if dd == d)
        pa = tuple(PARENT_INDICES[i] for i in ch)
        levels.append((ch, pa))
    return tuple(levels)


_FK_LEVELS: Final = _build_fk_levels()


def forward_kinematics_from_matrices(
    root_xyz: torch.Tensor,
    local_rot_mats: torch.Tensor,
    return_world_rotations: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Differentiable 55-bone Forward Kinematics from 3x3 local rotation matrices.

    P0-04 FP32 island: executes with AMP autocast disabled in FP32 (preserving FP64 if both
    inputs are FP64) so BF16/FP16 callers experience zero precision collapse or FK jerk inflation.
    Uses depth-grouped batched transforms (10 tree levels instead of 55 serial iterations) with
    bit-exact kinematic equivalence.

    Args:
        root_xyz: Root (hips) world translation in meters, shape ``[..., 3]`` (e.g. ``[B, T, 3]``).
        local_rot_mats: Local bone delta rotations, shape ``[..., 55, 3, 3]``.
        return_world_rotations: If True, returns ``(positions, world_rotations)``.

    Returns:
        World joint positions ``[..., 55, 3]`` in meters (and optionally world rotations ``[..., 55, 3, 3]``).
    """
    if root_xyz.shape[-1] != 3:
        raise ValueError(f"Expected root_xyz last dim 3, got {root_xyz.shape[-1]}")
    if local_rot_mats.shape[-3:] != (NUM_BONES, 3, 3):
        raise ValueError(
            f"Expected local_rot_mats trailing shape ({NUM_BONES}, 3, 3), got {local_rot_mats.shape[-3:]}"
        )
    if root_xyz.shape[:-1] != local_rot_mats.shape[:-3]:
        raise ValueError(
            f"Batch shape mismatch: root_xyz {root_xyz.shape[:-1]} vs local_rot_mats {local_rot_mats.shape[:-3]}"
        )

    with _autocast_disabled(local_rot_mats):
        work_dtype = _work_float_dtype(root_xyz, local_rot_mats)
        root_f = root_xyz.to(work_dtype)
        rots_f = local_rot_mats.to(work_dtype)
        offsets = rest_offsets_tensor(device=rots_f.device, dtype=work_dtype)

        world_rots: list[torch.Tensor | None] = [None] * NUM_BONES
        world_pos: list[torch.Tensor | None] = [None] * NUM_BONES
        world_rots[0] = rots_f[..., 0, :, :]
        world_pos[0] = root_f + offsets[0]

        for ch, pa in _FK_LEVELS:
            parent_r = torch.stack([world_rots[p] for p in pa], dim=-3)  # type: ignore[misc]
            parent_p = torch.stack([world_pos[p] for p in pa], dim=-2)   # type: ignore[misc]
            local_r = rots_f[..., ch, :, :]
            cur_r = torch.matmul(parent_r, local_r)
            cur_p = parent_p + torch.einsum("...kij,kj->...ki", parent_r, offsets[list(ch)])
            for ci, r_i, p_i in zip(ch, cur_r.unbind(dim=-3), cur_p.unbind(dim=-2), strict=True):
                world_rots[ci] = r_i
                world_pos[ci] = p_i

        positions = torch.stack(world_pos, dim=-2)  # type: ignore[arg-type]
        if return_world_rotations:
            return positions, torch.stack(world_rots, dim=-3)  # type: ignore[arg-type]
        return positions


def forward_kinematics(
    root_xyz: torch.Tensor,
    rot6d: torch.Tensor,
    return_world_rotations: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Differentiable 55-bone Forward Kinematics from root translation & 6D rotations (FP32 island).

    Args:
        root_xyz: World root translation in meters, shape ``[B, T, 3]`` (or ``[..., 3]``).
        rot6d: Local 6D delta rotations for all 55 bones, shape ``[B, T, 55, 6]`` (or ``[..., 55, 6]``).
        return_world_rotations: If True, returns ``(positions, world_rotations)``.

    Returns:
        World joint positions ``[B, T, 55, 3]`` (or ``[..., 55, 3]``) with exact bone-length preservation.
    """
    if rot6d.shape[-2:] != (NUM_BONES, 6):
        raise ValueError(f"Expected rot6d trailing shape ({NUM_BONES}, 6), got {rot6d.shape[-2:]}")
    with _autocast_disabled(rot6d):
        work_dtype = _work_float_dtype(root_xyz, rot6d)
        local_mats = rot6d_to_matrix(rot6d.to(work_dtype))
        return forward_kinematics_from_matrices(
            root_xyz.to(work_dtype),
            local_mats,
            return_world_rotations=return_world_rotations,
        )


def fk_positions(root_xyz: torch.Tensor, rot: torch.Tensor) -> torch.Tensor:
    """Return FP32/FP64 world joint positions ``[..., 55, 3]`` from rot6d or 3x3 rotation matrices."""
    if rot.ndim >= 3 and rot.shape[-2:] == (3, 3):
        out = forward_kinematics_from_matrices(root_xyz, rot, return_world_rotations=False)
    else:
        out = forward_kinematics(root_xyz, rot, return_world_rotations=False)
    assert isinstance(out, torch.Tensor)
    return out


def fk_transforms(root_xyz: torch.Tensor, rot: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return FP32/FP64 ``(positions, world_rotations)`` from rot6d or 3x3 rotation matrices."""
    if rot.ndim >= 3 and rot.shape[-2:] == (3, 3):
        out = forward_kinematics_from_matrices(root_xyz, rot, return_world_rotations=True)
    else:
        out = forward_kinematics(root_xyz, rot, return_world_rotations=True)
    assert isinstance(out, tuple)
    return out


def compute_all_fingertips(
    positions: torch.Tensor, world_rotations: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return left and right terminal points in meters, thumb through little finger (FP32 island)."""
    with _autocast_disabled(positions):
        work_dtype = _work_float_dtype(positions, world_rotations)
        pos_f = positions.to(work_dtype)
        rot_f = world_rotations.to(work_dtype)

        def tips(indices, offsets):
            distal_rot = rot_f[..., indices, :, :]
            return pos_f[..., indices, :] + torch.einsum(
                "...fij,fj->...fi", distal_rot, distal_rot.new_tensor(offsets)
            )

        return tips(LEFT_DISTAL_INDICES, LEFT_FINGERTIP_OFFSETS_M), tips(RIGHT_DISTAL_INDICES, RIGHT_FINGERTIP_OFFSETS_M)


def compute_hand_end_effectors(
    positions: torch.Tensor,
    world_rotations: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Compute world-space fingertips, palm centers, and forearm sample points (FP32 island)."""
    with _autocast_disabled(positions):
        work_dtype = _work_float_dtype(positions, world_rotations)
        pos_f = positions.to(work_dtype)
        rot_f = world_rotations.to(work_dtype)
        left_tips, right_tips = compute_all_fingertips(pos_f, rot_f)

        # Palm centers: halfway along the metacarpal span (0.045 m along hand rest direction, slight -Y toward palm face)
        left_palm_local = torch.tensor([0.045, -0.012, 0.0], device=pos_f.device, dtype=work_dtype)
        right_palm_local = torch.tensor([-0.045, -0.012, 0.0], device=pos_f.device, dtype=work_dtype)
        left_palm = pos_f[..., LEFT_HAND_IDX, :] + torch.matmul(
            rot_f[..., LEFT_HAND_IDX, :, :], left_palm_local
        )
        right_palm = pos_f[..., RIGHT_HAND_IDX, :] + torch.matmul(
            rot_f[..., RIGHT_HAND_IDX, :, :], right_palm_local
        )

        left_forearm_mid = 0.5 * (pos_f[..., LEFT_LOWER_ARM_IDX, :] + pos_f[..., LEFT_HAND_IDX, :])
        right_forearm_mid = 0.5 * (pos_f[..., RIGHT_LOWER_ARM_IDX, :] + pos_f[..., RIGHT_HAND_IDX, :])

        return {
            "left_fingertips": left_tips,
            "right_fingertips": right_tips,
            "left_palm": left_palm,
            "right_palm": right_palm,
            "left_forearm_mid": left_forearm_mid,
            "right_forearm_mid": right_forearm_mid,
        }


def pack_frame_branches(
    root_xyz: torch.Tensor,
    rot6d: torch.Tensor,
    face_weights: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Partition a canonical motion tensor into the 4 single-owner VAE branch tensors.

    Args:
        root_xyz: ``[..., 3]``
        rot6d: ``[..., 55, 6]``
        face_weights: ``[..., 52]``

    Returns:
        ``(body_135, left_hand_90, right_hand_90, face_70)``
    """
    prefix = root_xyz.shape[:-1]
    body_rot = rot6d[..., list(BODY_BONE_INDICES), :].reshape(*prefix, -1)
    lh_rot = rot6d[..., list(LEFT_HAND_BONE_INDICES), :].reshape(*prefix, -1)
    rh_rot = rot6d[..., list(RIGHT_HAND_BONE_INDICES), :].reshape(*prefix, -1)
    face_rot = rot6d[..., list(FACE_BONE_INDICES), :].reshape(*prefix, -1)

    body = torch.cat((root_xyz, body_rot), dim=-1)
    face = torch.cat((face_rot, face_weights), dim=-1)
    return body, lh_rot, rh_rot, face


def unpack_frame_branches(
    body: torch.Tensor,
    left_hand: torch.Tensor,
    right_hand: torch.Tensor,
    face: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Reassemble 4 branch tensors ``(135, 90, 90, 70)`` into ``(root_xyz, rot6d, face_weights)``."""
    prefix = body.shape[:-1]
    root_xyz = body[..., :3]
    body_rot = body[..., 3:].reshape(*prefix, len(BODY_BONE_INDICES), 6)
    face_rot = face[..., : len(FACE_BONE_INDICES) * 6].reshape(*prefix, len(FACE_BONE_INDICES), 6)
    face_weights = face[..., len(FACE_BONE_INDICES) * 6 :]
    lh_rot = left_hand.reshape(*prefix, len(LEFT_HAND_BONE_INDICES), 6)
    rh_rot = right_hand.reshape(*prefix, len(RIGHT_HAND_BONE_INDICES), 6)

    # Exact canonical bone ordering: 0..21 (body), 22..24 (face), 25..39 (LH), 40..54 (RH)
    rot6d = torch.cat((body_rot, face_rot, lh_rot, rh_rot), dim=-2)
    return root_xyz, rot6d, face_weights


def pack_flat_frame(
    root_xyz: torch.Tensor,
    rot6d: torch.Tensor,
    face_weights: torch.Tensor,
) -> torch.Tensor:
    """Pack canonical frame components into a single ``[..., 385]`` vector."""
    prefix = root_xyz.shape[:-1]
    return torch.cat((root_xyz, rot6d.reshape(*prefix, NUM_BONES * 6), face_weights), dim=-1)


def unpack_flat_frame(frame_385: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Unpack ``[..., 385]`` flat canonical frame vector into ``(root_xyz, rot6d, face_weights)``."""
    prefix = frame_385.shape[:-1]
    root_xyz = frame_385[..., :3]
    rot6d = frame_385[..., 3 : 3 + NUM_BONES * 6].reshape(*prefix, NUM_BONES, 6)
    face_weights = frame_385[..., 3 + NUM_BONES * 6 :]
    return root_xyz, rot6d, face_weights


def pack_frame_6groups(
    root_xyz: torch.Tensor,
    rot6d: torch.Tensor,
    face_weights: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Clash 3: Partition canonical motion into the 6 disjoint observability groups.

    Returns:
        ``(body_135, left_hand_90, right_hand_90, upper_face_49, gaze_20, tongue_1)``
        summing to exact ``385D``:
          - ``body``       : 135D = root_xyz (3) + bones 0..21 (132)
          - ``left_hand``  :  90D = bones 25..39 (90)
          - ``right_hand`` :  90D = bones 40..54 (90)
          - ``upper_face`` :  49D = jaw bone 24 (6) + 43 non-eyeLook/non-tongue ARKit
          - ``gaze``       :  20D = eye bones 22..23 (12) + 8 eyeLook* ARKit (10..17)
          - ``tongue``     :   1D = tongueOut ARKit (slot 51)
    """
    prefix = root_xyz.shape[:-1]
    body_rot = rot6d[..., list(BODY_BONE_INDICES), :].reshape(*prefix, -1)
    lh_rot = rot6d[..., list(LEFT_HAND_BONE_INDICES), :].reshape(*prefix, -1)
    rh_rot = rot6d[..., list(RIGHT_HAND_BONE_INDICES), :].reshape(*prefix, -1)
    jaw_rot = rot6d[..., list(UPPER_FACE_BONE_INDICES), :].reshape(*prefix, -1)
    eye_rot = rot6d[..., list(GAZE_BONE_INDICES), :].reshape(*prefix, -1)

    body = torch.cat((root_xyz, body_rot), dim=-1)
    upper_face = torch.cat((jaw_rot, face_weights[..., list(UPPER_FACE_ARKIT_INDICES)]), dim=-1)
    gaze = torch.cat((eye_rot, face_weights[..., list(GAZE_ARKIT_INDICES)]), dim=-1)
    tongue = face_weights[..., TONGUE_ARKIT_INDEX : TONGUE_ARKIT_INDEX + 1]
    return body, lh_rot, rh_rot, upper_face, gaze, tongue


def unpack_frame_6groups(
    body: torch.Tensor,
    left_hand: torch.Tensor,
    right_hand: torch.Tensor,
    upper_face: torch.Tensor,
    gaze: torch.Tensor,
    tongue: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Clash 3: Reassemble the 6 observability branch tensors into ``(root_xyz, rot6d, face_weights)``."""
    prefix = body.shape[:-1]
    root_xyz = body[..., :3]
    body_rot = body[..., 3:].reshape(*prefix, len(BODY_BONE_INDICES), 6)
    eye_rot = gaze[..., : len(GAZE_BONE_INDICES) * 6].reshape(*prefix, len(GAZE_BONE_INDICES), 6)
    jaw_rot = upper_face[..., : len(UPPER_FACE_BONE_INDICES) * 6].reshape(*prefix, len(UPPER_FACE_BONE_INDICES), 6)
    lh_rot = left_hand.reshape(*prefix, len(LEFT_HAND_BONE_INDICES), 6)
    rh_rot = right_hand.reshape(*prefix, len(RIGHT_HAND_BONE_INDICES), 6)

    # Canonical bone ordering: 0..21 (body), 22..23 (eyes), 24 (jaw), 25..39 (LH), 40..54 (RH)
    rot6d = torch.cat((body_rot, eye_rot, jaw_rot, lh_rot, rh_rot), dim=-2)

    # Reassemble 52 ARKit weights in exact wire order: 0..9, 10..17 (gaze), 18..50, 51 (tongue)
    uf_arkit = upper_face[..., len(UPPER_FACE_BONE_INDICES) * 6 :]
    gaze_arkit = gaze[..., len(GAZE_BONE_INDICES) * 6 :]
    face_weights = torch.cat((uf_arkit[..., :10], gaze_arkit, uf_arkit[..., 10:], tongue), dim=-1)
    return root_xyz, rot6d, face_weights


# ---------------------------------------------------------------------------
# Clash 1: Causal Lie-Group One-Euro Filter on SO(3) + Scalar Companion
# ---------------------------------------------------------------------------


def _one_euro_alpha(cutoff_hz: torch.Tensor | float, dt: float) -> torch.Tensor | float:
    tau = 1.0 / (2.0 * math.pi * cutoff_hz)
    return dt / (dt + tau)


class CausalLieOneEuroFilter:
    """Strictly causal Lie-group One-Euro filter on ``SO(3)`` with scalar root/face companion.

    Update equation (Clash 1 frozen v5.0 contract):
        ``delta_t = Log((R_{t-1}^filt)^T R_t^raw)``
        ``omega_hat_t = alpha_d * (delta_t / dt) + (1 - alpha_d) * omega_hat_{t-1}``
        ``f_{c,t} = f_min + beta_oe * ||omega_hat_t||_2``
        ``alpha_t = dt / (dt + (2*pi*f_{c,t})^{-1})``
        ``R_t^filt = R_{t-1}^filt exp(alpha_t * delta_t)``

    Zero future lookahead (strictly causal). Automatically resets on generation changes
    or explicit :meth:`reset` calls.
    """

    def __init__(
        self,
        f_min: float = 5.0,
        beta_oe: float = 11.0,
        f_d: float = 3.0,
        fps: float = float(CANONICAL_FPS),
        *,
        bone_f_min: Sequence[float] | None = None,
        bone_beta_oe: Sequence[float] | None = None,
        root_f_min: float | None = None,
        root_beta_oe: float | None = None,
        face_f_min: float | None = None,
        face_beta_oe: float | None = None,
    ) -> None:
        if f_min <= 0.0 or beta_oe < 0.0 or f_d <= 0.0 or fps <= 0.0:
            raise ValueError("Expected positive f_min, f_d, fps and nonnegative beta_oe")
        self.f_min = float(f_min)
        self.beta_oe = float(beta_oe)
        self.f_d = float(f_d)
        self.default_dt = 1.0 / float(fps)
        self.bone_f_min = None if bone_f_min is None else tuple(float(v) for v in bone_f_min)
        self.bone_beta_oe = None if bone_beta_oe is None else tuple(float(v) for v in bone_beta_oe)
        self.root_f_min = self.f_min if root_f_min is None else float(root_f_min)
        self.root_beta_oe = self.beta_oe if root_beta_oe is None else float(root_beta_oe)
        self.face_f_min = self.f_min if face_f_min is None else float(face_f_min)
        self.face_beta_oe = self.beta_oe if face_beta_oe is None else float(face_beta_oe)

        self._generation: int | None = None
        self._r_prev: torch.Tensor | None = None
        self._omega_prev: torch.Tensor | None = None
        self._root_prev: torch.Tensor | None = None
        self._droot_prev: torch.Tensor | None = None
        self._face_prev: torch.Tensor | None = None
        self._dface_prev: torch.Tensor | None = None

    @classmethod
    def calm_signing(cls, fps: float = float(CANONICAL_FPS)) -> "CausalLieOneEuroFilter":
        """Zoned anti-shake filter: rock-steady torso/head/hips, smooth arms, crisp fingers."""
        f_min_j = [2.8] * NUM_BONES
        beta_j = [3.2] * NUM_BONES
        # Hips, spine, chest, upperChest, neck, head (0..5)
        for i in range(0, 6):
            f_min_j[i], beta_j[i] = 1.1, 0.8
        # Shoulders (6, 10)
        for i in (6, 10):
            f_min_j[i], beta_j[i] = 1.4, 1.2
        # Upper/lower arms & wrists (7..9, 11..13)
        for i in (7, 8, 9, 11, 12, 13):
            f_min_j[i], beta_j[i] = 2.0, 2.2
        # Legs & feet (14..21)
        for i in range(14, 22):
            f_min_j[i], beta_j[i] = 0.8, 0.5
        # Eyes & jaw (22..24)
        for i in (22, 23, 24):
            f_min_j[i], beta_j[i] = 2.2, 2.0
        return cls(
            f_min=2.8,
            beta_oe=3.2,
            f_d=2.5,
            fps=fps,
            bone_f_min=f_min_j,
            bone_beta_oe=beta_j,
            root_f_min=0.9,
            root_beta_oe=0.6,
            face_f_min=2.2,
            face_beta_oe=2.0,
        )

    def reset(self, generation: int | None = None) -> None:
        """Clear filter state (call on discontinuity, seek, or generation change)."""
        self._generation = generation
        self._r_prev = None
        self._omega_prev = None
        self._root_prev = None
        self._droot_prev = None
        self._face_prev = None
        self._dface_prev = None

    def _step_scalar(
        self,
        x_raw: torch.Tensor,
        x_prev: torch.Tensor | None,
        dx_prev: torch.Tensor | None,
        dt: float,
        *,
        f_min: float | None = None,
        beta_oe: float | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if x_prev is None or dx_prev is None or x_prev.shape != x_raw.shape:
            return x_raw.clone(), torch.zeros_like(x_raw)
        alpha_d = float(_one_euro_alpha(self.f_d, dt))
        dx_raw = (x_raw - x_prev) / dt
        dx_hat = alpha_d * dx_raw + (1.0 - alpha_d) * dx_prev
        f_c = (self.f_min if f_min is None else f_min) + (self.beta_oe if beta_oe is None else beta_oe) * dx_hat.abs()
        alpha = _one_euro_alpha(f_c, dt)
        x_filt = x_prev + alpha * (x_raw - x_prev)
        return x_filt, dx_hat

    @torch.no_grad()
    def step(
        self,
        rot: torch.Tensor,
        root: torch.Tensor | None = None,
        face: torch.Tensor | None = None,
        *,
        dt: float | None = None,
        generation: int | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        """Filter a single frame causally.

        Args:
            rot: ``[..., J, 3, 3]`` rotation matrices OR ``[..., J, 6]`` 6D rotations.
            root: Optional ``[..., 3]`` root translation.
            face: Optional ``[..., C]`` scalar face weights.
            dt: Frame interval in seconds (defaults to ``1 / fps``).
            generation: Optional stream generation counter; changing it triggers :meth:`reset`.
        """
        if generation is not None and generation != self._generation:
            self.reset(generation=generation)
        step_dt = self.default_dt if dt is None else float(dt)
        if step_dt <= 0.0:
            raise ValueError(f"Expected positive dt, got {step_dt}")

        is_rot6d = rot.shape[-1] == 6
        orig_dtype = rot.dtype
        with _autocast_disabled(rot):
            work_dtype = _work_float_dtype(rot)
            R_raw = rot6d_to_matrix(rot.to(work_dtype)) if is_rot6d else rot.to(work_dtype)
            if self._r_prev is None or self._omega_prev is None or self._r_prev.shape != R_raw.shape:
                R_filt = R_raw.clone()
                omega_hat = torch.zeros((*R_raw.shape[:-2], 3), device=R_raw.device, dtype=work_dtype)
            else:
                R_prev = self._r_prev.to(device=R_raw.device, dtype=work_dtype)
                omega_prev = self._omega_prev.to(device=R_raw.device, dtype=work_dtype)
                delta = so3_log(torch.matmul(R_prev.transpose(-1, -2), R_raw))
                omega_raw = delta / step_dt
                alpha_d = float(_one_euro_alpha(self.f_d, step_dt))
                omega_hat = alpha_d * omega_raw + (1.0 - alpha_d) * omega_prev
                speed = torch.linalg.vector_norm(omega_hat, dim=-1, keepdim=True)
                if self.bone_f_min is not None and len(self.bone_f_min) == R_raw.shape[-3]:
                    f_min_t = torch.tensor(self.bone_f_min, device=R_raw.device, dtype=work_dtype).unsqueeze(-1)
                else:
                    f_min_t = self.f_min
                if self.bone_beta_oe is not None and len(self.bone_beta_oe) == R_raw.shape[-3]:
                    beta_t = torch.tensor(self.bone_beta_oe, device=R_raw.device, dtype=work_dtype).unsqueeze(-1)
                else:
                    beta_t = self.beta_oe
                f_c = f_min_t + beta_t * speed
                alpha_t = _one_euro_alpha(f_c, step_dt)
                R_filt = torch.matmul(R_prev, so3_exp(alpha_t * delta))
                # Re-orthonormalize via exact 6D rebuild so multi-thousand-frame drift stays < 1e-6
                R_filt = rot6d_to_matrix(matrix_to_rot6d(R_filt))

            self._r_prev = R_filt.detach().clone()
            self._omega_prev = omega_hat.detach().clone()
            rot_out = (matrix_to_rot6d(R_filt) if is_rot6d else R_filt).to(orig_dtype)

            root_out = None
            if root is not None:
                rf, drf = self._step_scalar(
                    root.to(work_dtype),
                    None if self._root_prev is None else self._root_prev.to(device=root.device, dtype=work_dtype),
                    None if self._droot_prev is None else self._droot_prev.to(device=root.device, dtype=work_dtype),
                    step_dt,
                    f_min=self.root_f_min,
                    beta_oe=self.root_beta_oe,
                )
                self._root_prev = rf.detach().clone()
                self._droot_prev = drf.detach().clone()
                root_out = rf.to(root.dtype)

            face_out = None
            if face is not None:
                ff, dff = self._step_scalar(
                    face.to(work_dtype),
                    None if self._face_prev is None else self._face_prev.to(device=face.device, dtype=work_dtype),
                    None if self._dface_prev is None else self._dface_prev.to(device=face.device, dtype=work_dtype),
                    step_dt,
                    f_min=self.face_f_min,
                    beta_oe=self.face_beta_oe,
                )
                self._face_prev = ff.detach().clone()
                self._dface_prev = dff.detach().clone()
                face_out = ff.to(face.dtype)

        if root is None and face is None:
            return rot_out
        return rot_out, root_out, face_out

    @torch.no_grad()
    def filter_sequence(
        self,
        rot_seq: torch.Tensor,
        root_seq: torch.Tensor | None = None,
        face_seq: torch.Tensor | None = None,
        *,
        time_dim: int = 0,
        dt: float | None = None,
        reset_before: bool = False,
        generation: int | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        """Causally filter a sequence or contiguous streaming chunk frame-by-frame."""
        if reset_before:
            self.reset(generation=generation)
        elif generation is not None and generation != self._generation:
            self.reset(generation=generation)

        num_frames = rot_seq.shape[time_dim]
        rots_out: list[torch.Tensor] = []
        roots_out: list[torch.Tensor] = []
        faces_out: list[torch.Tensor] = []

        for t_idx in range(num_frames):
            r_t = rot_seq.select(time_dim, t_idx)
            p_t = None if root_seq is None else root_seq.select(time_dim, t_idx)
            f_t = None if face_seq is None else face_seq.select(time_dim, t_idx)
            res = self.step(r_t, root=p_t, face=f_t, dt=dt, generation=generation)
            if root_seq is None and face_seq is None:
                assert isinstance(res, torch.Tensor)
                rots_out.append(res)
            else:
                assert isinstance(res, tuple)
                rots_out.append(res[0])
                if res[1] is not None:
                    roots_out.append(res[1])
                if res[2] is not None:
                    faces_out.append(res[2])

        rot_cat = torch.stack(rots_out, dim=time_dim)
        if root_seq is None and face_seq is None:
            return rot_cat
        root_cat = torch.stack(roots_out, dim=time_dim) if roots_out else None
        face_cat = torch.stack(faces_out, dim=time_dim) if faces_out else None
        return rot_cat, root_cat, face_cat


# ---------------------------------------------------------------------------
# Clash 6: Minimum-Swing Listing's Law Eye Gaze Helpers
# ---------------------------------------------------------------------------


def _quat_xyzw_to_matrix(q: torch.Tensor) -> torch.Tensor:
    """Convert unit quaternion ``[..., 4]`` in ``(x, y, z, w)`` order to ``[..., 3, 3]``."""
    x, y, z, w = q.unbind(dim=-1)
    r00 = 1.0 - 2.0 * (y * y + z * z)
    r01 = 2.0 * (x * y - z * w)
    r02 = 2.0 * (x * z + y * w)
    r10 = 2.0 * (x * y + z * w)
    r11 = 1.0 - 2.0 * (x * x + z * z)
    r12 = 2.0 * (y * z - x * w)
    r20 = 2.0 * (x * z - y * w)
    r21 = 2.0 * (y * z + x * w)
    r22 = 1.0 - 2.0 * (x * x + y * y)
    return torch.stack(
        (
            torch.stack((r00, r01, r02), dim=-1),
            torch.stack((r10, r11, r12), dim=-1),
            torch.stack((r20, r21, r22), dim=-1),
        ),
        dim=-2,
    )


def compute_listing_eye_quaternions(
    target_world: torch.Tensor,
    head_rot: torch.Tensor,
    left_eye_pos: torch.Tensor,
    right_eye_pos: torch.Tensor,
    *,
    r_min: float = 0.35,
    max_yaw_deg: float = 30.0,
    max_pitch_deg: float = 20.0,
    prev_left_quat: torch.Tensor | None = None,
    prev_right_quat: torch.Tensor | None = None,
    dt: float = 1.0 / float(CANONICAL_FPS),
    max_saccade_deg_per_s: float = 400.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Clash 6: Exact minimum-swing Listing's Law eye quaternions ``(q_left, q_right)``.

    Returns unit quaternions in ``(x, y, z, w)`` convention satisfying ``q_z == 0`` identically:
      1. Applies cyclopean near-field floor ``r_min = 0.35 m`` around midpoint ``E_m = 0.5*(E_L + E_R)``.
      2. Transforms each eye ray into head-local coordinates: ``d_i = R_H^T normalize(g_s - E_i)``.
      3. Clamps into anatomical gaze cone ``+/-max_yaw_deg`` (30 deg) yaw, ``+/-max_pitch_deg`` (20 deg) pitch.
      4. Optionally applies ``max_saccade_deg_per_s`` (400 deg/s) great-circle saccade limiter on ``S^2``.
      5. Computes exact minimum-swing quaternion ``q_i = normalize(e_z x d_i, 1 + e_z . d_i)`` with ``q_z == 0``.
    """
    orig_dtype = target_world.dtype
    with _autocast_disabled(target_world):
        work_dtype = _work_float_dtype(target_world, head_rot, left_eye_pos, right_eye_pos)
        g = target_world.to(work_dtype)
        R_h = head_rot.to(work_dtype)
        e_l = left_eye_pos.to(work_dtype)
        e_r = right_eye_pos.to(work_dtype)

        e_mid = 0.5 * (e_l + e_r)
        v_cyc = g - e_mid
        r_cyc = torch.linalg.vector_norm(v_cyc, dim=-1, keepdim=True)
        head_fwd = R_h[..., :, 2]
        v_hat = torch.where(r_cyc > 1e-8, v_cyc / r_cyc.clamp(min=1e-8), head_fwd)
        g_safe = e_mid + r_cyc.clamp(min=float(r_min)) * v_hat

        max_yaw = math.radians(max_yaw_deg)
        max_pitch = math.radians(max_pitch_deg)
        max_step = math.radians(max_saccade_deg_per_s) * float(dt)

        def _eye_quat(eye_pos: torch.Tensor, prev_q: torch.Tensor | None) -> torch.Tensor:
            ray = g_safe - eye_pos
            ray_norm = torch.linalg.vector_norm(ray, dim=-1, keepdim=True)
            w_dir = torch.where(ray_norm > 1e-8, ray / ray_norm.clamp(min=1e-8), head_fwd)
            # Head-local direction d_i = R_H^T @ w_dir
            d_loc = torch.einsum("...ji,...j->...i", R_h, w_dir)
            dx, dy, dz = d_loc[..., 0], d_loc[..., 1], d_loc[..., 2]

            yaw = torch.atan2(dx, dz).clamp(-max_yaw, max_yaw)
            horiz = torch.sqrt((dx * dx + dz * dz).clamp(min=1e-16))
            pitch = torch.atan2(dy, horiz).clamp(-max_pitch, max_pitch)
            cp = pitch.cos()
            d_clamped = torch.stack((cp * yaw.sin(), pitch.sin(), cp * yaw.cos()), dim=-1)

            if prev_q is not None and max_saccade_deg_per_s > 0.0 and dt > 0.0:
                pq = prev_q.to(device=d_clamped.device, dtype=work_dtype)
                pq = pq / torch.linalg.vector_norm(pq, dim=-1, keepdim=True).clamp(min=1e-12)
                d_prev = _quat_xyzw_to_matrix(pq)[..., :, 2]
                dot = (d_prev * d_clamped).sum(dim=-1, keepdim=True).clamp(-1.0, 1.0)
                cross = torch.linalg.cross(d_prev, d_clamped, dim=-1)
                sin_a = torch.linalg.vector_norm(cross, dim=-1, keepdim=True)
                ang = torch.atan2(sin_a, dot)
                need_limit = ang > max_step
                axis = torch.where(sin_a > 1e-8, cross / sin_a.clamp(min=1e-8), torch.zeros_like(cross))
                tangent = torch.linalg.cross(axis, d_prev, dim=-1)
                d_step = d_prev * math.cos(max_step) + tangent * math.sin(max_step)
                d_step = d_step / torch.linalg.vector_norm(d_step, dim=-1, keepdim=True).clamp(min=1e-12)
                d_clamped = torch.where(need_limit, d_step, d_clamped)

            # Listing minimum-swing quaternion: q = normalize((-d_y, d_x, 0, 1 + d_z)) -> q_z == 0 identically!
            qx = -d_clamped[..., 1]
            qy = d_clamped[..., 0]
            qz = torch.zeros_like(qx)
            qw = 1.0 + d_clamped[..., 2]
            raw = torch.stack((qx, qy, qz, qw), dim=-1)
            q_norm = torch.linalg.vector_norm(raw, dim=-1, keepdim=True).clamp(min=1e-12)
            q = raw / q_norm
            # Force exact IEEE 0.0 in z component
            return torch.stack((q[..., 0], q[..., 1], torch.zeros_like(q[..., 2]), q[..., 3]), dim=-1)

        q_left = _eye_quat(e_l, prev_left_quat)
        q_right = _eye_quat(e_r, prev_right_quat)
    return q_left.to(orig_dtype), q_right.to(orig_dtype)


def compute_listing_eye_matrices(
    target_world: torch.Tensor,
    head_rot: torch.Tensor,
    left_eye_pos: torch.Tensor,
    right_eye_pos: torch.Tensor,
    *,
    r_min: float = 0.35,
    max_yaw_deg: float = 30.0,
    max_pitch_deg: float = 20.0,
    prev_left_quat: torch.Tensor | None = None,
    prev_right_quat: torch.Tensor | None = None,
    dt: float = 1.0 / float(CANONICAL_FPS),
    max_saccade_deg_per_s: float = 400.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Clash 6: Exact minimum-swing Listing's Law eye rotation matrices ``(R_left, R_right)``."""
    orig_dtype = target_world.dtype
    with _autocast_disabled(target_world):
        work_dtype = _work_float_dtype(target_world, head_rot, left_eye_pos, right_eye_pos)
        q_l, q_r = compute_listing_eye_quaternions(
            target_world.to(work_dtype),
            head_rot.to(work_dtype),
            left_eye_pos.to(work_dtype),
            right_eye_pos.to(work_dtype),
            r_min=r_min,
            max_yaw_deg=max_yaw_deg,
            max_pitch_deg=max_pitch_deg,
            prev_left_quat=prev_left_quat,
            prev_right_quat=prev_right_quat,
            dt=dt,
            max_saccade_deg_per_s=max_saccade_deg_per_s,
        )
        R_l = _quat_xyzw_to_matrix(q_l)
        R_r = _quat_xyzw_to_matrix(q_r)
    return R_l.to(orig_dtype), R_r.to(orig_dtype)


# ---------------------------------------------------------------------------
# Clash 7: Smooth C^infinity Dual-Portal Scalar Tongue Gate
# ---------------------------------------------------------------------------


def smooth_cinf_step(t: torch.Tensor) -> torch.Tensor:
    """Exact ``C^infinity`` smooth step ``S(t) = sigmoid(-1/t + 1/(1-t))`` on ``(0, 1)``.

    Returns exact ``0.0`` for ``t <= 0``, exact ``1.0`` for ``t >= 1``, and smooth
    ``sigmoid(-1/t + 1/(1-t))`` on ``(0, 1)`` with strictly finite gradients everywhere.
    """
    orig_dtype = t.dtype
    with _autocast_disabled(t):
        tf = t.to(_work_float_dtype(t))
        in_open = (tf > 0.0) & (tf < 1.0)
        t_safe = torch.where(in_open, tf, torch.full_like(tf, 0.5))
        exponent = (-1.0 / t_safe + 1.0 / (1.0 - t_safe)).clamp(-60.0, 60.0)
        s = torch.sigmoid(exponent)
        out = torch.where(tf <= 0.0, torch.zeros_like(tf), torch.where(tf >= 1.0, torch.ones_like(tf), s))
    return out.to(orig_dtype)


def dual_portal_tongue_gate(
    jaw_open: torch.Tensor | float,
    mouth_close: torch.Tensor | float,
    mouth_funnel: torch.Tensor | float,
    mouth_pucker: torch.Tensor | float,
    tongue_raw: torch.Tensor | float,
    *,
    rig_capability: str = "articulated_55",
    incisor_lo: float = 0.05,
    incisor_hi: float = 0.20,
    lip_height_lo: float = 0.02,
    lip_height_hi: float = 0.10,
    lip_width_lo: float = 0.15,
    lip_width_hi: float = 0.35,
) -> torch.Tensor:
    """Clash 7: Multiplicative smooth ``C^infinity`` 2-portal (incisor + 2D lip ellipse) tongue gate.

    Zeroes exterior tongue protrusion when teeth are clenched (``jaw_open`` near 0),
    lips are sealed (``mouth_close`` sealing ``jaw_open``), or lips are pursed (``mouth_pucker``),
    without modifying ``jaw_open`` or blocking open apertures (e.g. ``jawOpen=0.6, mouthClose=0.8``).
    Disables visible protrusion completely when ``rig_capability == "legacy_54_welded_teeth"``.
    """
    ref_tensors = [x for x in (jaw_open, mouth_close, mouth_funnel, mouth_pucker, tongue_raw) if isinstance(x, torch.Tensor)]
    device = ref_tensors[0].device if ref_tensors else torch.device("cpu")
    orig_dtype = ref_tensors[0].dtype if ref_tensors else torch.float32
    work_dtype = torch.float64 if (ref_tensors and all(x.dtype == torch.float64 for x in ref_tensors)) else torch.float32

    def _as_t(val: torch.Tensor | float) -> torch.Tensor:
        if isinstance(val, torch.Tensor):
            return val.to(device=device, dtype=work_dtype)
        return torch.tensor(float(val), device=device, dtype=work_dtype)

    with torch.amp.autocast(
        device_type=device.type if device.type in ("cuda", "cpu", "xpu", "mps", "hpu", "privateuseone") else "cpu",
        enabled=False,
    ):
        jaw = _as_t(jaw_open).clamp(0.0, 1.0)
        close = _as_t(mouth_close).clamp(0.0, 1.0)
        funnel = _as_t(mouth_funnel).clamp(0.0, 1.0)
        pucker = _as_t(mouth_pucker).clamp(0.0, 1.0)
        tongue = _as_t(tongue_raw).clamp(0.0, 1.0)

        jaw, close, funnel, pucker, tongue = torch.broadcast_tensors(jaw, close, funnel, pucker, tongue)

        if rig_capability == "legacy_54_welded_teeth":
            return torch.zeros_like(tongue).to(orig_dtype)

        # Portal 1: incisor vertical clearance driven by jaw opening
        t_inc = (jaw - incisor_lo) / max(incisor_hi - incisor_lo, 1e-6)
        g_inc = smooth_cinf_step(t_inc)

        # Portal 2a: 2D lip ellipse vertical clearance (mouthClose seals proportionally against jawOpen)
        h_lip = jaw * (1.0 - close) + 0.12 * funnel * jaw
        t_lip_h = (h_lip - lip_height_lo) / max(lip_height_hi - lip_height_lo, 1e-6)
        g_lip_h = smooth_cinf_step(t_lip_h)

        # Portal 2b: 2D lip ellipse horizontal aperture width (pucker/funnel narrow horizontal opening)
        w_lip = (1.0 - 0.90 * pucker - 0.35 * funnel).clamp(min=0.0)
        t_lip_w = (w_lip - lip_width_lo) / max(lip_width_hi - lip_width_lo, 1e-6)
        g_lip_w = smooth_cinf_step(t_lip_w)

        gate = g_inc * g_lip_h * g_lip_w
        out = tongue * gate
    return out.to(orig_dtype)
