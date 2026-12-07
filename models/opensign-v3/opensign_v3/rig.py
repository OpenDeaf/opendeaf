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

BODY_BRANCH_DIM: Final[int] = 3 + len(BODY_BONE_INDICES) * 6          # 135
LEFT_HAND_BRANCH_DIM: Final[int] = len(LEFT_HAND_BONE_INDICES) * 6    #  90
RIGHT_HAND_BRANCH_DIM: Final[int] = len(RIGHT_HAND_BONE_INDICES) * 6  #  90
FACE_BRANCH_DIM: Final[int] = len(FACE_BONE_INDICES) * 6 + NUM_FACE_CHANNELS  # 70
FRAME_FLAT_DIM: Final[int] = (
    BODY_BRANCH_DIM + LEFT_HAND_BRANCH_DIM + RIGHT_HAND_BRANCH_DIM + FACE_BRANCH_DIM
)  # 385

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
    Promotes fp16/bf16 internally to fp32 for accurate orthonormalization.

    Args:
        rot6d: Tensor of shape ``[..., 6]``.
        eps: Numerical floor for safe normalization.

    Returns:
        Proper orthonormal rotation matrices of shape ``[..., 3, 3]`` with ``det(R) = +1``.
    """
    if rot6d.shape[-1] != 6:
        raise ValueError(f"Expected last dim 6 for rot6d, got {rot6d.shape[-1]}")
    orig_dtype = rot6d.dtype
    r6 = rot6d.float() if orig_dtype in (torch.float16, torch.bfloat16) else rot6d
    a1 = r6[..., 0:3]
    a2 = r6[..., 3:6]

    c1 = F.normalize(a1, dim=-1, eps=eps)
    proj = (c1 * a2).sum(dim=-1, keepdim=True) * c1
    c2 = F.normalize(a2 - proj, dim=-1, eps=eps)
    c3 = torch.linalg.cross(c1, c2, dim=-1)
    return torch.stack((c1, c2, c3), dim=-1).to(orig_dtype)


def matrix_to_rot6d(rot_mats: torch.Tensor) -> torch.Tensor:
    """Extract canonical 6D representation (first two columns) from ``[..., 3, 3]`` matrices."""
    if rot_mats.shape[-2:] != (3, 3):
        raise ValueError(f"Expected trailing shape (3, 3), got {rot_mats.shape[-2:]}")
    return torch.cat((rot_mats[..., :, 0], rot_mats[..., :, 1]), dim=-1)


class AnatomicalHand21Decoder(nn.Module):
    """Bound hand logits and return wire rotations [..., 90] and joint angles [..., 21]."""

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
        u = logits_21.float() if logits_21.dtype in (torch.float16, torch.bfloat16) else logits_21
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
        return matrix_to_rot6d(local).flatten(-2).to(logits_21.dtype), angles.to(logits_21.dtype)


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

    Uses Taylor series below ``theta^2 < 1e-6`` with safe clamping before ``sqrt`` and
    division so forward and backward passes are strictly NaN-free at ``omega = 0``.
    Promotes fp16/bf16 internally to fp32 for trigonometric accuracy.

    Args:
        omega: Axis-angle rotation vectors ``[..., 3]`` in radians.

    Returns:
        Orthonormal rotation matrices ``[..., 3, 3]`` with ``det(R) = +1``.
    """
    orig_dtype = omega.dtype
    w = omega.float() if orig_dtype in (torch.float16, torch.bfloat16) else omega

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
    """Differentiable logarithm map ``SO(3) -> so(3)`` with safe near-0 and near-pi handling.

    Returns body-frame axis-angle vectors ``omega = A^vee`` of shape ``[..., 3]`` with
    ``||omega|| in [0, pi]`` such that ``so3_exp(so3_log(R)) == R``.
    Promotes fp16/bf16 internally to fp32 to prevent underflow near 0 and pi.

    Handles three regimes smoothly:
      1. Small angles (``theta < 1e-3``): series expansion ``v * (1 + ||v||^2/6 + 3||v||^4/40)``.
      2. General angles (``1e-3 <= theta <= pi - 1e-2``): ``(theta / sin(theta)) * v`` where
         ``v = vee(R - R^T) / 2`` (``||v|| = sin(theta)``) and ``theta = atan2(||v||, (tr(R)-1)/2)``.
      3. Near-pi (``theta > pi - 1e-2``): extracts the unit rotation axis from the largest
         diagonal column of ``S = 0.5*(R + R^T) - cos(theta)*I = (1 - cos(theta)) u u^T``,
         orienting ``u`` consistently with ``v`` (or a deterministic canonical hemisphere
         at exact ``theta = pi`` where ``+pi*u`` and ``-pi*u`` coincide).
    """
    if rot_mats.shape[-2:] != (3, 3):
        raise ValueError(f"Expected trailing shape (3, 3), got {rot_mats.shape[-2:]}")

    orig_dtype = rot_mats.dtype
    R = rot_mats.float() if orig_dtype in (torch.float16, torch.bfloat16) else rot_mats

    # v = 0.5 * vee(R - R^T), so ||v|| = sin(theta) for R in SO(3).
    v = vee(R)  # [..., 3], ||v|| = sin(theta)
    v_sq = (v * v).sum(dim=-1, keepdim=True)
    trace = R[..., 0, 0] + R[..., 1, 1] + R[..., 2, 2]
    cos_theta = (0.5 * (trace - 1.0)).clamp(-1.0, 1.0).unsqueeze(-1)

    sin_theta_safe = torch.sqrt(v_sq + eps * eps)
    theta = torch.atan2(sin_theta_safe, cos_theta)

    # Regime 1: small angle (cos_theta > 0.9999995, i.e., theta < 1e-3)
    small = (cos_theta > 0.9999995) & (v_sq < 1e-6)
    omega_small = v * (1.0 + v_sq / 6.0 + (3.0 / 40.0) * (v_sq * v_sq))

    # Regime 2: general angle
    safe_sin = torch.where(
        v_sq > 1e-10,
        torch.sqrt(torch.where(v_sq > 1e-10, v_sq, torch.ones_like(v_sq))),
        torch.ones_like(v_sq),
    )
    omega_general = (theta / safe_sin) * v

    # Regime 3: near-pi (cos_theta < -0.99995, or BF16/FP16 quantized half-turn with near-zero skew)
    near_pi = (cos_theta < -0.99995) | ((cos_theta < -0.98) & (v_sq < 1e-4))
    eye = torch.eye(3, device=R.device, dtype=R.dtype)
    sym = 0.5 * (R + R.transpose(-1, -2)) - cos_theta.unsqueeze(-1) * eye
    diag = torch.diagonal(sym, dim1=-2, dim2=-1)  # [..., 3]
    best_idx = diag.argmax(dim=-1)  # [...]
    gather_idx = best_idx.unsqueeze(-1).unsqueeze(-1).expand(*sym.shape[:-1], 1)
    axis_raw = torch.gather(sym, dim=-1, index=gather_idx).squeeze(-1)
    axis_norm = torch.sqrt((axis_raw * axis_raw).sum(dim=-1, keepdim=True).clamp(min=eps * eps))
    axis = axis_raw / axis_norm

    dot_v = (axis * v).sum(dim=-1, keepdim=True)
    ax, ay, az = axis[..., 0:1], axis[..., 1:2], axis[..., 2:3]
    canon_pos = torch.where(
        ax.abs() > 1e-5,
        ax > 0,
        torch.where(ay.abs() > 1e-5, ay > 0, az >= 0),
    )
    use_v_sign = dot_v.abs() > 1e-7
    sign_positive = torch.where(use_v_sign, dot_v >= 0.0, canon_pos)
    axis = torch.where(sign_positive, axis, -axis)
    theta_near_pi = torch.atan2(torch.sqrt(v_sq + 1e-16), cos_theta)
    omega_near_pi = theta_near_pi * axis

    omega = torch.where(small, omega_small, torch.where(near_pi, omega_near_pi, omega_general))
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


def forward_kinematics_from_matrices(
    root_xyz: torch.Tensor,
    local_rot_mats: torch.Tensor,
    return_world_rotations: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Differentiable 55-bone Forward Kinematics from 3x3 local rotation matrices.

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

    offsets = rest_offsets_tensor(device=local_rot_mats.device, dtype=local_rot_mats.dtype)

    world_rots: list[torch.Tensor] = []
    world_pos: list[torch.Tensor] = []

    for idx, parent in enumerate(PARENT_INDICES):
        local_r = local_rot_mats[..., idx, :, :]
        if parent < 0:
            world_rots.append(local_r)
            world_pos.append(root_xyz + offsets[idx])
        else:
            parent_r = world_rots[parent]
            parent_p = world_pos[parent]
            # R_world[i] = R_world[p] @ R_local[i]
            # p_world[i] = p_world[p] + R_world[p] @ offset[i]
            world_rots.append(torch.matmul(parent_r, local_r))
            delta = torch.matmul(parent_r, offsets[idx])
            world_pos.append(parent_p + delta)

    positions = torch.stack(world_pos, dim=-2)
    if return_world_rotations:
        return positions, torch.stack(world_rots, dim=-3)
    return positions


def forward_kinematics(
    root_xyz: torch.Tensor,
    rot6d: torch.Tensor,
    return_world_rotations: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Differentiable 55-bone Forward Kinematics from root translation & 6D rotations.

    Args:
        root_xyz: World root translation in meters, shape ``[B, T, 3]`` (or ``[..., 3]``).
        rot6d: Local 6D delta rotations for all 55 bones, shape ``[B, T, 55, 6]`` (or ``[..., 55, 6]``).
        return_world_rotations: If True, returns ``(positions, world_rotations)``.

    Returns:
        World joint positions ``[B, T, 55, 3]`` (or ``[..., 55, 3]``) with exact bone-length preservation.
    """
    if rot6d.shape[-2:] != (NUM_BONES, 6):
        raise ValueError(f"Expected rot6d trailing shape ({NUM_BONES}, 6), got {rot6d.shape[-2:]}")
    local_mats = rot6d_to_matrix(rot6d)
    return forward_kinematics_from_matrices(
        root_xyz,
        local_mats,
        return_world_rotations=return_world_rotations,
    )


def compute_all_fingertips(
    positions: torch.Tensor, world_rotations: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return left and right terminal points in meters, thumb through little finger."""
    def tips(indices, offsets):
        distal_rot = world_rotations[..., indices, :, :]
        return positions[..., indices, :] + torch.einsum(
            "...fij,fj->...fi", distal_rot, distal_rot.new_tensor(offsets)
        )

    return tips(LEFT_DISTAL_INDICES, LEFT_FINGERTIP_OFFSETS_M), tips(RIGHT_DISTAL_INDICES, RIGHT_FINGERTIP_OFFSETS_M)


def compute_hand_end_effectors(
    positions: torch.Tensor,
    world_rotations: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Compute world-space fingertips, palm centers, and forearm sample points.

    Args:
        positions: World joint positions ``[..., 55, 3]``.
        world_rotations: World bone rotation matrices ``[..., 55, 3, 3]``.

    Returns:
        Dictionary containing:
          - ``left_fingertips``  : ``[..., 5, 3]``
          - ``right_fingertips`` : ``[..., 5, 3]``
          - ``left_palm``        : ``[..., 3]``
          - ``right_palm``       : ``[..., 3]``
          - ``left_forearm_mid`` : ``[..., 3]``
          - ``right_forearm_mid``: ``[..., 3]``
    """
    left_tips, right_tips = compute_all_fingertips(positions, world_rotations)

    # Palm centers: halfway along the metacarpal span (0.045 m along hand rest direction, slight -Y toward palm face)
    left_palm_local = torch.tensor([0.045, -0.012, 0.0], device=positions.device, dtype=positions.dtype)
    right_palm_local = torch.tensor([-0.045, -0.012, 0.0], device=positions.device, dtype=positions.dtype)
    left_palm = positions[..., LEFT_HAND_IDX, :] + torch.matmul(
        world_rotations[..., LEFT_HAND_IDX, :, :], left_palm_local
    )
    right_palm = positions[..., RIGHT_HAND_IDX, :] + torch.matmul(
        world_rotations[..., RIGHT_HAND_IDX, :, :], right_palm_local
    )

    left_forearm_mid = 0.5 * (positions[..., LEFT_LOWER_ARM_IDX, :] + positions[..., LEFT_HAND_IDX, :])
    right_forearm_mid = 0.5 * (positions[..., RIGHT_LOWER_ARM_IDX, :] + positions[..., RIGHT_HAND_IDX, :])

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
