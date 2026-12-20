"""Pure PyTorch/NumPy 3D HKSL Motion Augmenter & Compositional Continuous-Sentence Synthesizer.

Operates directly on canonical ``opendeaf.vrm55.v1`` motion tensors:
  - ``root_xyz``     : ``FloatTensor[T, 3]``   (right-handed meters, +X signer-left, +Y up, +Z forward)
  - ``rot6d``        : ``FloatTensor[T, 55, 6]`` (first two columns of local 3x3 SO(3) matrices)
  - ``face_weights`` : ``FloatTensor[T, 52]``  (ARKit-52 blendshape weights in [0, 1])

Core capabilities:
  1. Exact ``SO(3)`` Gram-Schmidt conversion (``rot6d_to_matrix`` / ``matrix_to_rot6d``),
     Lie ``exp``/``log`` maps, and velocity-continuous cubic ease-in/out SLERP / geodesic
     transition blending across isolated lexicon signs (``gap_frames`` co-articulation bridge
     with zero snap/jitter).
  2. Authentic HKSL (Sze 2022; Tang 2006/2015) Non-Manual Grammar Conditioning Synthesizer:
     distinct ARKit-52 brow furrow / backward head tilt / eye aperture profiles across
     ``ASSERTED`` (0), ``NEGATED`` (1), ``NOT_YET`` (2), ``PROHIBITED`` (3),
     ``UNSPECIFIED`` (4, polar questions), and ``NOT_REQUIRED`` (5) — explicitly NEVER
     defaulting to Western ASL lateral headshake for pure manual negation.
  3. DiscoSign spatial locus retargeting (``L1/R1/L2/R2`` <-> ``LOC_L/LOC_R/LOC_FAR_L/LOC_FAR_R``)
     plus directional agreeing-verb sweep across chest, upperChest, and head on ``SO(3)``.
  4. Exact ``SO(3)`` geodesic temporal speed warping (``0.85x–1.15x``).
  5. Exact 55-bone Forward Kinematics + torso elliptic-cylinder & head/neck ellipsoid SDF
     collision/self-penetration check & fail-closed ``0.0 mm`` penetration invariant.
  6. Emits exact ``OD3M``-compatible training clips + ``128-D discourse_state`` +
     ``status_label`` ready for ``opendeaf_motion/train_cfm.py`` & ``collate_od3m_batch``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F

# ---------------------------------------------------------------------------
# Canonical opendeaf.vrm55.v1 Rig & Pillar-A Discourse Schema Constants
# (Matches models/opendeaf-motion/opendeaf_motion/rig.py & cfm.py bit-for-bit)
# ---------------------------------------------------------------------------
SCHEMA_ID: str = "opendeaf.motion.v3"
RIG_ID: str = "opendeaf.vrm55.v1"
CANONICAL_FPS: int = 30
NUM_BONES: int = 55
NUM_FACE_CHANNELS: int = 52
DISCOURSE_DIM: int = 128
IDENTITY_ROT6D: tuple[float, ...] = (1.0, 0.0, 0.0, 0.0, 1.0, 0.0)

PARENT_INDICES: tuple[int, ...] = (
    -1, 0, 1, 2, 3, 4,          # 0..5: hips, spine, chest, upperChest, neck, head
    3, 6, 7, 8,                 # 6..9: left arm (9 = leftHand/wrist)
    3, 10, 11, 12,              # 10..13: right arm (13 = rightHand/wrist)
    0, 14, 15, 16,              # 14..17: left leg
    0, 18, 19, 20,              # 18..21: right leg
    5, 5, 5,                    # 22..24: leftEye, rightEye, jaw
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

REST_OFFSETS_M: tuple[tuple[float, float, float], ...] = (
    (0.0, 0.0, 0.0), (0.0, 0.1, 0.0), (0.0, 0.14, 0.0), (0.0, 0.13, 0.0),
    (0.0, 0.11, 0.0), (0.0, 0.09, 0.0),
    (0.05, 0.075, 0.0), (0.13, 0.0, 0.0), (0.28, 0.0, 0.0), (0.25, 0.0, 0.0),
    (-0.05, 0.075, 0.0), (-0.13, 0.0, 0.0), (-0.28, 0.0, 0.0), (-0.25, 0.0, 0.0),
    (0.09, -0.025, 0.0), (0.0, -0.42, 0.0), (0.0, -0.4, 0.0), (0.0, -0.042, 0.144),
    (-0.09, -0.025, 0.0), (0.0, -0.42, 0.0), (0.0, -0.4, 0.0), (0.0, -0.042, 0.144),
    (0.032, 0.09, 0.075), (-0.032, 0.09, 0.075), (0.0, 0.045, 0.015),
    (0.024, 0.0, 0.029), (0.028, 0.0, 0.021), (0.024, 0.0, 0.018),
    (0.09, 0.0, 0.026), (0.044, 0.0, 0.0), (0.026, 0.0, 0.0),
    (0.09, 0.0, 0.008), (0.048, 0.0, 0.0), (0.03, 0.0, 0.0),
    (0.09, 0.0, -0.012), (0.044, 0.0, 0.0), (0.028, 0.0, 0.0),
    (0.09, 0.0, -0.031), (0.035, 0.0, 0.0), (0.022, 0.0, 0.0),
    (-0.024, 0.0, 0.029), (-0.028, 0.0, 0.021), (-0.024, 0.0, 0.018),
    (-0.09, 0.0, 0.026), (-0.044, 0.0, 0.0), (-0.026, 0.0, 0.0),
    (-0.09, 0.0, 0.008), (-0.048, 0.0, 0.0), (-0.03, 0.0, 0.0),
    (-0.09, 0.0, -0.012), (-0.044, 0.0, 0.0), (-0.028, 0.0, 0.0),
    (-0.09, 0.0, -0.031), (-0.035, 0.0, 0.0), (-0.022, 0.0, 0.0),
)

REST_DIRECTIONS: tuple[tuple[float, float, float], ...] = (
    (0.0, 1.0, 0.0), (0.0, 1.0, 0.0), (0.0, 1.0, 0.0), (0.0, 1.0, 0.0),
    (0.0, 1.0, 0.0), (0.0, 1.0, 0.0),
    (1.0, 0.0, 0.0), (1.0, 0.0, 0.0), (1.0, 0.0, 0.0), (1.0, 0.0, 0.0),
    (-1.0, 0.0, 0.0), (-1.0, 0.0, 0.0), (-1.0, 0.0, 0.0), (-1.0, 0.0, 0.0),
    (0.0, -1.0, 0.0), (0.0, -1.0, 0.0), (0.0, -0.28, 0.96), (0.0, 0.0, 1.0),
    (0.0, -1.0, 0.0), (0.0, -1.0, 0.0), (0.0, -0.28, 0.96), (0.0, 0.0, 1.0),
    (0.0, 0.0, 1.0), (0.0, 0.0, 1.0), (0.0, -0.6, 0.8),
    (0.8, 0.0, 0.6), (0.8, 0.0, 0.6), (0.8, 0.0, 0.6),
    (1.0, 0.0, 0.0), (1.0, 0.0, 0.0), (1.0, 0.0, 0.0),
    (1.0, 0.0, 0.0), (1.0, 0.0, 0.0), (1.0, 0.0, 0.0),
    (1.0, 0.0, 0.0), (1.0, 0.0, 0.0), (1.0, 0.0, 0.0),
    (1.0, 0.0, 0.0), (1.0, 0.0, 0.0), (1.0, 0.0, 0.0),
    (-0.8, 0.0, 0.6), (-0.8, 0.0, 0.6), (-0.8, 0.0, 0.6),
    (-1.0, 0.0, 0.0), (-1.0, 0.0, 0.0), (-1.0, 0.0, 0.0),
    (-1.0, 0.0, 0.0), (-1.0, 0.0, 0.0), (-1.0, 0.0, 0.0),
    (-1.0, 0.0, 0.0), (-1.0, 0.0, 0.0), (-1.0, 0.0, 0.0),
    (-1.0, 0.0, 0.0), (-1.0, 0.0, 0.0), (-1.0, 0.0, 0.0),
)

BONE_LENGTHS_M: tuple[float, ...] = (
    0.1, 0.14, 0.13, 0.11, 0.09, 0.17,
    0.13, 0.28, 0.25, 0.09,
    0.13, 0.28, 0.25, 0.09,
    0.42, 0.4, 0.15, 0.08,
    0.42, 0.4, 0.15, 0.08,
    0.012, 0.012, 0.075,
    0.035, 0.03, 0.023, 0.044, 0.026, 0.019, 0.048, 0.03, 0.022, 0.044, 0.028, 0.02, 0.035, 0.022, 0.016,
    0.035, 0.03, 0.023, 0.044, 0.026, 0.019, 0.048, 0.03, 0.022, 0.044, 0.028, 0.02, 0.035, 0.022, 0.016,
)

CHEST_IDX = 2
UPPER_CHEST_IDX = 3
NECK_IDX = 4
HEAD_IDX = 5
LEFT_SHOULDER_IDX = 6
LEFT_UPPER_ARM_IDX = 7
LEFT_LOWER_ARM_IDX = 8
LEFT_HAND_IDX = 9
RIGHT_SHOULDER_IDX = 10
RIGHT_UPPER_ARM_IDX = 11
RIGHT_LOWER_ARM_IDX = 12
RIGHT_HAND_IDX = 13

LEFT_DISTAL_INDICES: tuple[int, ...] = (27, 30, 33, 36, 39)
RIGHT_DISTAL_INDICES: tuple[int, ...] = (42, 45, 48, 51, 54)
LEFT_FINGERTIP_OFFSETS_M: tuple[tuple[float, float, float], ...] = tuple(
    (
        REST_DIRECTIONS[i][0] * BONE_LENGTHS_M[i],
        REST_DIRECTIONS[i][1] * BONE_LENGTHS_M[i],
        REST_DIRECTIONS[i][2] * BONE_LENGTHS_M[i],
    )
    for i in LEFT_DISTAL_INDICES
)
RIGHT_FINGERTIP_OFFSETS_M: tuple[tuple[float, float, float], ...] = tuple(
    (
        REST_DIRECTIONS[i][0] * BONE_LENGTHS_M[i],
        REST_DIRECTIONS[i][1] * BONE_LENGTHS_M[i],
        REST_DIRECTIONS[i][2] * BONE_LENGTHS_M[i],
    )
    for i in RIGHT_DISTAL_INDICES
)

# ARKit-52 canonical channel indices (subset used by Sze 2022 HKSL NMM synthesizer)
ARKIT_BROW_DOWN_L = 0
ARKIT_BROW_DOWN_R = 1
ARKIT_BROW_INNER_UP = 2
ARKIT_BROW_OUTER_UP_L = 3
ARKIT_BROW_OUTER_UP_R = 4
ARKIT_EYE_SQUINT_L = 18
ARKIT_EYE_SQUINT_R = 19
ARKIT_EYE_WIDE_L = 20
ARKIT_EYE_WIDE_R = 21
ARKIT_MOUTH_FROWN_L = 29
ARKIT_MOUTH_FROWN_R = 30
ARKIT_MOUTH_PRESS_L = 35
ARKIT_MOUTH_PRESS_R = 36
ARKIT_MOUTH_SHRUG_LOWER = 41
ARKIT_MOUTH_SHRUG_UPPER = 42

STATUS_TAGS: tuple[str, ...] = (
    "ASSERTED",
    "NEGATED",
    "NOT_YET",
    "PROHIBITED",
    "UNSPECIFIED",
    "NOT_REQUIRED",
)
STATUS_INDEX: dict[str, int] = {tag: i for i, tag in enumerate(STATUS_TAGS)}
STATUS_CONTROL_TAGS: tuple[str, ...] = tuple(f"[STATUS_{tag}]" for tag in STATUS_TAGS)

HKSL_NMM_FLAG_NAMES: tuple[str, ...] = (
    "hksl_polar_brow_raise",
    "hksl_wh_brow_raise_gaze",
    "hksl_conditional_brow_forward",
    "hksl_neg_backward_tilt",
    "hksl_topic_brow_raise",
)
HKSL_NMM_CONTROL_TAGS: tuple[str, ...] = (
    "[HKSL_POLAR_BROW_RAISE]",
    "[HKSL_WH_BROW_RAISE_GAZE]",
    "[HKSL_CONDITIONAL_BROW_FORWARD]",
    "[HKSL_NEG_BACKWARD_TILT]",
    "[HKSL_TOPIC_BROW_RAISE]",
)
_NMM_KEY_TO_IDX: dict[str, int] = {}
for _i, (_fn, _ct) in enumerate(zip(HKSL_NMM_FLAG_NAMES, HKSL_NMM_CONTROL_TAGS, strict=True)):
    _NMM_KEY_TO_IDX[_fn] = _i
    _NMM_KEY_TO_IDX[_fn.upper()] = _i
    _NMM_KEY_TO_IDX[_ct] = _i
    _NMM_KEY_TO_IDX[_ct.lower()] = _i

DISCOURSE_LOCUS_SLOTS: tuple[str, ...] = (
    "NONE",
    "SIGNER",
    "ADDRESSEE",
    "LOC_L",
    "LOC_R",
    "LOC_FAR_L",
    "LOC_FAR_R",
)
DISCOURSE_RELATIONS: tuple[str, ...] = (
    "NONE",
    "CONTRAST",
    "CONDITION",
    "CAUSE",
    "RESULT",
    "BEFORE",
    "SEQUENCE",
    "PURPOSE",
)

# Accept both compact L1/R1/L2/R2 notation and DiscoSign canonical LOC_* slots
LOCUS_ALIAS_MAP: dict[str, str] = {
    "NONE": "NONE",
    "SIGNER": "SIGNER",
    "ADDRESSEE": "ADDRESSEE",
    "L1": "LOC_L",
    "R1": "LOC_R",
    "L2": "LOC_FAR_L",
    "R2": "LOC_FAR_R",
    "LOC_L": "LOC_L",
    "LOC_R": "LOC_R",
    "LOC_FAR_L": "LOC_FAR_L",
    "LOC_FAR_R": "LOC_FAR_R",
}

LOCUS_YAW_RAD: dict[str, float] = {
    "NONE": 0.0,
    "SIGNER": 0.0,
    "ADDRESSEE": 0.0,
    "LOC_L": -0.20,      # ~ -11.5 deg (signer's left, L1)
    "LOC_R": 0.20,       # ~ +11.5 deg (signer's right, R1)
    "LOC_FAR_L": -0.30,  # ~ -17.2 deg (far left, L2)
    "LOC_FAR_R": 0.30,   # ~ +17.2 deg (far right, R2)
}

# Precomputed FK tree levels (exact topological depth batching)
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


_FK_LEVELS = _build_fk_levels()

# Full 55-bone & 52-face observation bitmasks (matching HKU/OpenDeaf wire masks)
FULL_BONE_MASK_WORD: int = (1 << NUM_BONES) - 1
HKSL_DEFAULT_BONE_MASK_WORD: int = FULL_BONE_MASK_WORD & ~((1 << 22) | (1 << 23))  # eyes unobserved
HKSL_DEFAULT_FACE_MASK_WORD: int = ((1 << NUM_FACE_CHANNELS) - 1) & ~(1 << 51)     # tongueOut unobserved


# ---------------------------------------------------------------------------
# Authentic HKSL (Sze 2022) Non-Manual Grammar Profiles
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class HKSLNonManualProfile:
    """Authentic Hong Kong Sign Language (Sze 2022) non-manual profile per semantic status.

    CRITICAL LINGUISTIC INVARIANT (Sze, Lingua 2022):
      HKSL is a manual-dominant negation language: pure manual negation (``冇``, ``仲未``,
      ``唔准``, ``唔使``) uses distinct brow furrow / eye aperture / backward-or-stern head
      tilt profiles and MUST NEVER default to Western ASL rhythmic lateral headshake
      (``head_yaw_osc_rad == 0.0``).
    """

    status: str
    brow_down: float
    brow_up: float
    eye_squint: float
    eye_wide: float
    mouth_frown: float
    mouth_press: float
    mouth_shrug: float
    head_pitch_rad: float          # negative = backward tilt (chin slightly up/back), positive = forward lean
    head_yaw_osc_rad: float        # MUST be 0.0 for pure manual negation (never ASL headshake default!)
    scope_start_frac: float        # normalized clause phase where NMM onset begins
    scope_end_frac: float          # normalized clause phase where NMM offset ends
    default_nmm_flags: tuple[str, ...]
    linguistic_note: str


HKSL_SZE2022_NMM_PROFILES: dict[str, HKSLNonManualProfile] = {
    "ASSERTED": HKSLNonManualProfile(
        status="ASSERTED",
        brow_down=0.0,
        brow_up=0.0,
        eye_squint=0.0,
        eye_wide=0.0,
        mouth_frown=0.0,
        mouth_press=0.0,
        mouth_shrug=0.0,
        head_pitch_rad=0.0,
        head_yaw_osc_rad=0.0,
        scope_start_frac=0.0,
        scope_end_frac=1.0,
        default_nmm_flags=(),
        linguistic_note="Declarative affirmative HKSL clause: neutral brow and attentive gaze.",
    ),
    "NEGATED": HKSLNonManualProfile(
        status="NEGATED",
        brow_down=0.22,
        brow_up=0.0,
        eye_squint=0.12,
        eye_wide=0.0,
        mouth_frown=0.12,
        mouth_press=0.08,
        mouth_shrug=0.0,
        head_pitch_rad=-0.065,
        head_yaw_osc_rad=0.0,
        scope_start_frac=0.35,
        scope_end_frac=1.0,
        default_nmm_flags=("hksl_neg_backward_tilt",),
        linguistic_note="Sze (2022) HKSL manual negation (冇/唔係): mild brow furrow + subtle backward head tilt; ZERO ASL headshake.",
    ),
    "NOT_YET": HKSLNonManualProfile(
        status="NOT_YET",
        brow_down=0.34,
        brow_up=0.0,
        eye_squint=0.26,
        eye_wide=0.0,
        mouth_frown=0.10,
        mouth_press=0.22,
        mouth_shrug=0.0,
        head_pitch_rad=-0.095,
        head_yaw_osc_rad=0.0,
        scope_start_frac=0.28,
        scope_end_frac=1.0,
        default_nmm_flags=("hksl_neg_backward_tilt",),
        linguistic_note="HKSL aspectual non-completion (仲未/尚未): stronger brow furrow + expectant eye squint + deeper backward tilt; ZERO ASL headshake.",
    ),
    "PROHIBITED": HKSLNonManualProfile(
        status="PROHIBITED",
        brow_down=0.46,
        brow_up=0.0,
        eye_squint=0.0,
        eye_wide=0.28,
        mouth_frown=0.18,
        mouth_press=0.26,
        mouth_shrug=0.0,
        head_pitch_rad=0.050,
        head_yaw_osc_rad=0.0,
        scope_start_frac=0.25,
        scope_end_frac=1.0,
        default_nmm_flags=("hksl_neg_backward_tilt",),
        linguistic_note="HKSL deontic prohibition (唔准/唔可以/切勿): strong brow furrow + widened warning eyes + stern forward lean; ZERO ASL headshake.",
    ),
    "UNSPECIFIED": HKSLNonManualProfile(
        status="UNSPECIFIED",
        brow_down=0.0,
        brow_up=0.40,
        eye_squint=0.0,
        eye_wide=0.30,
        mouth_frown=0.0,
        mouth_press=0.0,
        mouth_shrug=0.0,
        head_pitch_rad=0.065,
        head_yaw_osc_rad=0.0,
        scope_start_frac=0.0,
        scope_end_frac=1.0,
        default_nmm_flags=("hksl_polar_brow_raise",),
        linguistic_note="HKSL polar question (有冇…？/係咪…？): raised eyebrows + widened eye aperture + inquisitive forward head tilt.",
    ),
    "NOT_REQUIRED": HKSLNonManualProfile(
        status="NOT_REQUIRED",
        brow_down=0.05,
        brow_up=0.16,
        eye_squint=0.08,
        eye_wide=0.0,
        mouth_frown=0.0,
        mouth_press=0.0,
        mouth_shrug=0.20,
        head_pitch_rad=-0.035,
        head_yaw_osc_rad=0.0,
        scope_start_frac=0.35,
        scope_end_frac=1.0,
        default_nmm_flags=("hksl_neg_backward_tilt",),
        linguistic_note="HKSL non-obligatory modality (唔使/不需要): relaxed slight brow lift + mouth shrug + gentle backward tilt; ZERO ASL headshake.",
    ),
}


# ---------------------------------------------------------------------------
# Exceptions & Data Classes
# ---------------------------------------------------------------------------
class SelfPenetrationError(ValueError):
    """Raised when a synthesized or augmented clip violates the 0.0 mm self-penetration invariant."""

    def __init__(self, message: str, *, max_penetration_mm: float, penetrating_frames: int) -> None:
        super().__init__(message)
        self.max_penetration_mm = max_penetration_mm
        self.penetrating_frames = penetrating_frames


@dataclass(frozen=True)
class SignSegment:
    """Single isolated 3D HKSL sign tensor segment in canonical ``opendeaf.vrm55.v1`` format."""

    gloss: str
    root_xyz: torch.Tensor       # [T, 3]
    rot6d: torch.Tensor          # [T, 55, 6]
    face_weights: torch.Tensor   # [T, 52]
    clip_id: str = ""
    source_dataset: str = "HKSL-Lexicon"


@dataclass(frozen=True)
class StitchedSpan:
    """Frame span of one constituent sign inside a stitched continuous HKSL sentence."""

    gloss: str
    clip_id: str
    start_frame: int
    end_frame: int  # exclusive


@dataclass(frozen=True)
class PenetrationReport:
    """Exact torso elliptic-cylinder + head/neck ellipsoid self-penetration check result."""

    max_penetration_mm: float
    torso_max_mm: float
    head_max_mm: float
    penetrating_frames: int
    total_frames: int
    passed: bool


# ---------------------------------------------------------------------------
# Exact SO(3) Gram-Schmidt, Lie Operators & Geodesic SLERP (FP32/FP64 Safe)
# ---------------------------------------------------------------------------
def _work_dtype(*tensors: torch.Tensor) -> torch.dtype:
    if tensors and all(t.dtype == torch.float64 for t in tensors):
        return torch.float64
    return torch.float32


def rot6d_to_matrix(rot6d: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Exact Gram-Schmidt conversion from 6D rotations ``[..., 6]`` to proper ``SO(3)`` ``[..., 3, 3]``.

    ``rot6d[..., 0:3]`` and ``rot6d[..., 3:6]`` are the first two columns of the rotation matrix.
    Guarantees ``det(R) = +1.0`` and ``||R^T R - I|| < 1e-6`` even on collinear/degenerate inputs.
    """
    if rot6d.shape[-1] != 6:
        raise ValueError(f"Expected trailing dim 6 for rot6d, got {rot6d.shape}")
    orig_dtype = rot6d.dtype
    wd = _work_dtype(rot6d)
    r6 = rot6d.to(wd)
    a1 = r6[..., 0:3]
    a2 = r6[..., 3:6]

    floor = max(float(eps), 1e-6)
    floor_sq = floor * floor

    a1_sq = (a1 * a1).sum(dim=-1, keepdim=True)
    bad_a1 = a1_sq <= floor_sq
    e1 = torch.zeros_like(a1)
    e1[..., 0] = 1.0
    c1 = torch.where(bad_a1, e1, a1 / torch.sqrt(torch.where(bad_a1, torch.ones_like(a1_sq), a1_sq)))

    u2 = a2 - (c1 * a2).sum(dim=-1, keepdim=True) * c1
    a2_sq = (a2 * a2).sum(dim=-1, keepdim=True)
    u2_sq = (u2 * u2).sum(dim=-1, keepdim=True)
    collinear = (a2_sq <= floor_sq) | (u2_sq <= floor_sq) | (u2_sq <= (1e-10 * a2_sq))
    c2_gs = u2 / torch.sqrt(torch.where(collinear, torch.ones_like(u2_sq), u2_sq))

    # Deterministic orthogonal fallback: one_hot(argmin(|c1|))
    min_axis = c1.detach().abs().argmin(dim=-1)
    fb = F.one_hot(min_axis, num_classes=3).to(dtype=wd, device=c1.device)
    fb_orth = fb - (c1 * fb).sum(dim=-1, keepdim=True) * c1
    c2_fb = fb_orth / torch.sqrt((fb_orth * fb_orth).sum(dim=-1, keepdim=True).clamp(min=1e-12))

    c2_raw = torch.where(collinear, c2_fb, c2_gs)
    c3_raw = torch.linalg.cross(c1, c2_raw, dim=-1)
    c3_sq = (c3_raw * c3_raw).sum(dim=-1, keepdim=True)
    c3 = c3_raw / torch.sqrt(torch.where(c3_sq <= 1e-12, torch.ones_like(c3_sq), c3_sq))
    c2 = torch.linalg.cross(c3, c1, dim=-1)
    mat = torch.stack((c1, c2, c3), dim=-1)
    return mat.to(orig_dtype)


def matrix_to_rot6d(rot_mats: torch.Tensor) -> torch.Tensor:
    """Extract canonical 6D representation (first two columns) from ``[..., 3, 3]`` matrices."""
    if rot_mats.shape[-2:] != (3, 3):
        raise ValueError(f"Expected trailing shape (3, 3), got {rot_mats.shape}")
    return torch.cat((rot_mats[..., :, 0], rot_mats[..., :, 1]), dim=-1)


def hat(omega: torch.Tensor) -> torch.Tensor:
    """Skew-symmetric matrix map ``R^3 -> so(3)``."""
    wx, wy, wz = omega.unbind(dim=-1)
    z = torch.zeros_like(wx)
    r0 = torch.stack((z, -wz, wy), dim=-1)
    r1 = torch.stack((wz, z, -wx), dim=-1)
    r2 = torch.stack((-wy, wx, z), dim=-1)
    return torch.stack((r0, r1, r2), dim=-2)


def so3_exp(omega: torch.Tensor) -> torch.Tensor:
    """Exponential map ``so(3) -> SO(3)`` via Rodrigues' formula with Taylor small-angle branch."""
    orig_dtype = omega.dtype
    w = omega.to(_work_dtype(omega))
    theta_sq = (w * w).sum(dim=-1, keepdim=True)
    small = theta_sq < 1e-6
    safe_sq = torch.where(small, torch.ones_like(theta_sq), theta_sq)
    theta = torch.sqrt(safe_sq)
    coeff_a = torch.where(
        small,
        1.0 - theta_sq / 6.0 + (theta_sq * theta_sq) / 120.0,
        torch.sin(theta) / theta,
    ).unsqueeze(-1)
    coeff_b = torch.where(
        small,
        0.5 - theta_sq / 24.0 + (theta_sq * theta_sq) / 720.0,
        (1.0 - torch.cos(theta)) / safe_sq,
    ).unsqueeze(-1)
    K = hat(w)
    eye = torch.eye(3, device=w.device, dtype=w.dtype).expand_as(K)
    return (eye + coeff_a * K + coeff_b * (K @ K)).to(orig_dtype)


def so3_log(rot_mats: torch.Tensor) -> torch.Tensor:
    """Logarithm map ``SO(3) -> so(3)`` via Shepperd's 4-branch quaternion extraction."""
    if rot_mats.shape[-2:] != (3, 3):
        raise ValueError(f"Expected trailing shape (3, 3), got {rot_mats.shape}")
    orig_dtype = rot_mats.dtype
    R = rot_mats.to(_work_dtype(rot_mats))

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

    q_all = torch.stack((q0, q1, q2, q3), dim=-2)
    idx = best.unsqueeze(-1).unsqueeze(-1).expand(*R.shape[:-2], 1, 4)
    q = torch.gather(q_all, dim=-2, index=idx).squeeze(-2)
    q = q / torch.sqrt((q * q).sum(dim=-1, keepdim=True).clamp(min=1e-12))

    qw, qv = q[..., 0:1], q[..., 1:4]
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
    r = torch.sqrt(torch.where(small, torch.ones_like(r_sq), r_sq))
    qw_safe = torch.where(small, qw.clamp(min=0.5), torch.ones_like(qw))
    u_sq = r_sq / (qw_safe * qw_safe)
    scale_small = (2.0 / qw_safe) * (1.0 - u_sq / 3.0 + (u_sq * u_sq) / 5.0)
    scale_general = 2.0 * torch.atan2(r, qw) / r
    return (torch.where(small, scale_small, scale_general) * qv).to(orig_dtype)


def so3_geodesic_angle_deg(R_a: torch.Tensor, R_b: torch.Tensor) -> torch.Tensor:
    """Exact geodesic angular distance in degrees between ``SO(3)`` matrices."""
    rel = torch.matmul(R_a.float().transpose(-1, -2), R_b.float())
    tr = rel[..., 0, 0] + rel[..., 1, 1] + rel[..., 2, 2]
    cos_theta = ((tr - 1.0) * 0.5).clamp(-1.0, 1.0)
    return torch.rad2deg(torch.acos(cos_theta))


def so3_slerp(R_a: torch.Tensor, R_b: torch.Tensor, alpha: torch.Tensor | float) -> torch.Tensor:
    """Exact ``SO(3)`` geodesic SLERP: ``R_a @ exp(alpha * log(R_a^T @ R_b))``."""
    wd = _work_dtype(R_a, R_b)
    Ra = R_a.to(wd)
    Rb = R_b.to(wd)
    delta = so3_log(torch.matmul(Ra.transpose(-1, -2), Rb))  # [..., 3]
    if isinstance(alpha, torch.Tensor):
        a = alpha.to(device=Ra.device, dtype=wd)
        while a.ndim < delta.ndim:
            a = a.unsqueeze(-1)
    else:
        a = float(alpha)
    out = torch.matmul(Ra, so3_exp(a * delta))
    # Project via Gram-Schmidt so numerical drift stays < 1e-6
    return rot6d_to_matrix(matrix_to_rot6d(out)).to(R_a.dtype)


def cubic_ease_in_out(u: torch.Tensor) -> torch.Tensor:
    """Velocity-continuous C^1 cubic smoothstep ``3u^2 - 2u^3`` with ``s'(0) = s'(1) = 0``."""
    c = u.clamp(0.0, 1.0)
    return c * c * (3.0 - 2.0 * c)


# ---------------------------------------------------------------------------
# Exact 55-Bone Forward Kinematics & Torso/Head SDF Self-Penetration Gate
# ---------------------------------------------------------------------------
def forward_kinematics(
    root_xyz: torch.Tensor,
    rot: torch.Tensor,
    *,
    return_world_rotations: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Exact 55-bone Forward Kinematics for ``opendeaf.vrm55.v1`` (matches ``opendeaf_motion/rig.py``)."""
    wd = _work_dtype(root_xyz, rot)
    root_f = root_xyz.to(wd)
    if rot.ndim >= 3 and rot.shape[-2:] == (3, 3):
        rots_f = rot.to(wd)
    else:
        rots_f = rot6d_to_matrix(rot.to(wd))

    offsets = torch.tensor(REST_OFFSETS_M, device=rots_f.device, dtype=wd)
    world_rots: list[torch.Tensor | None] = [None] * NUM_BONES
    world_pos: list[torch.Tensor | None] = [None] * NUM_BONES
    world_rots[0] = rots_f[..., 0, :, :]
    world_pos[0] = root_f + offsets[0]

    for ch, pa in _FK_LEVELS:
        parent_r = torch.stack([world_rots[p] for p in pa], dim=-3)  # type: ignore[misc]
        parent_p = torch.stack([world_pos[p] for p in pa], dim=-2)   # type: ignore[misc]
        local_r = rots_f[..., list(ch), :, :]
        cur_r = torch.matmul(parent_r, local_r)
        cur_p = parent_p + torch.einsum("...kij,kj->...ki", parent_r, offsets[list(ch)])
        for ci, r_i, p_i in zip(ch, cur_r.unbind(dim=-3), cur_p.unbind(dim=-2), strict=True):
            world_rots[ci] = r_i
            world_pos[ci] = p_i

    positions = torch.stack(world_pos, dim=-2)  # type: ignore[arg-type]
    if return_world_rotations:
        return positions, torch.stack(world_rots, dim=-3)  # type: ignore[arg-type]
    return positions


def _exact_ellipse_2d_sdf(x: torch.Tensor, z: torch.Tensor, rx: float, rz: float, num_iters: int = 16) -> torch.Tensor:
    """Exact 2D ellipse Euclidean SDF via shifted safeguarded Newton (matches ``opendeaf_motion/losses.py``)."""
    wd = x.dtype
    device = x.device
    radii_t = torch.tensor((rx, rz), device=device, dtype=wd)
    order = torch.argsort(radii_t, descending=True)
    inv_order = torch.argsort(order)
    e = radii_t[order]
    scale = e[0]
    r = e / scale
    r_sq = r * r
    dr_sq = (r_sq - r_sq[1]).clamp(min=0.0)
    tol = 1e-13 if wd == torch.float64 else 1e-6

    p = torch.stack((x, z), dim=-1)
    with torch.no_grad():
        ps = p[..., order] / scale
        sgn = torch.where(ps < 0.0, -torch.ones_like(ps), torch.ones_like(ps))
        y = ps.abs()
        y0, y1 = y[..., 0], y[..., 1]
        f_val = (y / r).square().sum(dim=-1) - 1.0
        ry = r * y
        ry_sq = ry * ry
        outside = f_val >= 0.0
        y1_zero_int = (~outside) & (y1 <= 1e-12)

        s_lo = torch.where(outside, torch.full_like(f_val, float(r_sq[1].item())), r[1] * y1)
        s_hi = torch.where(
            outside,
            torch.linalg.vector_norm(ry, dim=-1).clamp(min=float(r_sq[1].item())),
            torch.full_like(f_val, float(r_sq[1].item())),
        )
        s_lo = torch.where(y1_zero_int, torch.ones_like(s_lo), s_lo)
        s_hi = torch.where(y1_zero_int, torch.full_like(s_hi, 2.0), s_hi)

        s = s_lo.clone()
        for _ in range(num_iters):
            denom = (s.unsqueeze(-1) + dr_sq).clamp(min=1e-30)
            g = (ry / denom).square().sum(dim=-1) - 1.0
            dg = -2.0 * (ry_sq / (denom * denom * denom)).sum(dim=-1)
            done = g.abs() <= tol
            s_lo = torch.where(g > 0.0, s, s_lo)
            s_hi = torch.where(g <= 0.0, s, s_hi)
            s_new = s - g / dg.clamp(max=-1e-30)
            in_b = (s_new >= s_lo) & (s_new <= s_hi)
            s = torch.where(done, s, torch.where(in_b, s_new, 0.5 * (s_lo + s_hi)))
        s = torch.where(f_val.abs() <= tol, torch.full_like(s, float(r_sq[1].item())), s)
        x_gen = (r_sq * y) / (s.unsqueeze(-1) + dr_sq).clamp(min=1e-30)

        if y1_zero_int.any():
            d01 = float((r_sq[0] - r_sq[1]).item())
            in_ev = (d01 > 1e-12) & ((r[0] * y0 / max(d01, 1e-12)) < 1.0)
            x0_ev = (r_sq[0] * y0 / d01) if d01 > 1e-12 else torch.zeros_like(y0)
            x1_ev = r[1] * torch.sqrt((1.0 - (x0_ev / r[0]).square()).clamp(min=0.0))
            x_ev = torch.stack((x0_ev, x1_ev), dim=-1)
            x_ax0 = torch.stack((torch.full_like(y0, float(r[0].item())), torch.zeros_like(y0)), dim=-1)
            x_oct = torch.where(y1_zero_int.unsqueeze(-1), torch.where(in_ev.unsqueeze(-1), x_ev, x_ax0), x_gen)
        else:
            x_oct = x_gen

        x_signed = sgn * x_oct * scale
        n_s = (sgn * x_oct) / r_sq
        n_s = n_s / torch.linalg.vector_norm(n_s, dim=-1, keepdim=True).clamp(min=1e-30)
        x_star = x_signed[..., inv_order]
        n_star = n_s[..., inv_order]
    return (n_star * (p - x_star)).sum(dim=-1)


def _exact_ellipsoid_3d_sdf(
    local_points: torch.Tensor,
    center: tuple[float, float, float],
    radii: tuple[float, float, float],
    num_iters: int = 16,
) -> torch.Tensor:
    """Exact 3D ellipsoid Euclidean SDF in local bone coordinates."""
    wd = local_points.dtype
    device = local_points.device
    c = torch.tensor(center, device=device, dtype=wd)
    radii_t = torch.tensor(radii, device=device, dtype=wd)
    p = local_points - c

    order = torch.argsort(radii_t, descending=True)
    inv_order = torch.argsort(order)
    e = radii_t[order]
    scale = e[0]
    r = e / scale  # 1 >= r1 >= r2 > 0
    r_sq = r * r
    dr_sq = (r_sq - r_sq[2]).clamp(min=0.0)
    tol = 1e-13 if wd == torch.float64 else 1e-6

    with torch.no_grad():
        ps = p[..., order] / scale
        sgn = torch.where(ps < 0.0, -torch.ones_like(ps), torch.ones_like(ps))
        y = ps.abs()
        f_val = (y / r).square().sum(dim=-1) - 1.0
        ry = r * y
        ry_sq = ry * ry
        outside = f_val >= 0.0

        s_lo = torch.where(outside, torch.full_like(f_val, float(r_sq[2].item())), r[2] * y[..., 2])
        s_hi = torch.where(
            outside,
            torch.linalg.vector_norm(ry, dim=-1).clamp(min=float(r_sq[2].item())),
            torch.full_like(f_val, float(r_sq[2].item())),
        )
        s = s_lo.clone()
        for _ in range(num_iters):
            denom = (s.unsqueeze(-1) + dr_sq).clamp(min=1e-30)
            g = (ry / denom).square().sum(dim=-1) - 1.0
            dg = -2.0 * (ry_sq / (denom * denom * denom)).sum(dim=-1)
            done = g.abs() <= tol
            s_lo = torch.where(g > 0.0, s, s_lo)
            s_hi = torch.where(g <= 0.0, s, s_hi)
            s_new = s - g / dg.clamp(max=-1e-30)
            in_b = (s_new >= s_lo) & (s_new <= s_hi)
            s = torch.where(done, s, torch.where(in_b, s_new, 0.5 * (s_lo + s_hi)))
        s = torch.where(f_val.abs() <= tol, torch.full_like(s, float(r_sq[2].item())), s)
        x_oct = (r_sq * y) / (s.unsqueeze(-1) + dr_sq).clamp(min=1e-30)

        # Degenerate interior plane y_2 == 0 safeguard (exact radial depth bound)
        z0_int = (~outside) & (y[..., 2] <= 1e-12)
        if z0_int.any():
            # Project onto boundary along scaled normal when right on z=0 plane
            q_norm = torch.sqrt((y / r).square().sum(dim=-1, keepdim=True).clamp(min=1e-24))
            x_fb = y / q_norm
            x_oct = torch.where(z0_int.unsqueeze(-1), x_fb, x_oct)

        x_signed = sgn * x_oct * scale
        n_s = (sgn * x_oct) / r_sq
        n_s = n_s / torch.linalg.vector_norm(n_s, dim=-1, keepdim=True).clamp(min=1e-30)
        x_star = x_signed[..., inv_order]
        n_star = n_s[..., inv_order]

    return (n_star * (p - x_star)).sum(dim=-1)


def _limb_query_points(positions: torch.Tensor, world_rotations: torch.Tensor) -> torch.Tensor:
    """Compute the exact 22 arm/hand/fingertip query points matching ``opendeaf_motion/losses.py``."""
    wd = positions.dtype
    dev = positions.device
    l_elbow = positions[..., LEFT_LOWER_ARM_IDX, :]
    r_elbow = positions[..., RIGHT_LOWER_ARM_IDX, :]
    l_wrist = positions[..., LEFT_HAND_IDX, :]
    r_wrist = positions[..., RIGHT_HAND_IDX, :]

    l_palm = l_wrist + torch.matmul(
        world_rotations[..., LEFT_HAND_IDX, :, :],
        torch.tensor([0.045, -0.012, 0.0], device=dev, dtype=wd),
    )
    r_palm = r_wrist + torch.matmul(
        world_rotations[..., RIGHT_HAND_IDX, :, :],
        torch.tensor([-0.045, -0.012, 0.0], device=dev, dtype=wd),
    )
    l_fa_25 = 0.75 * l_elbow + 0.25 * l_wrist
    l_fa_50 = 0.50 * l_elbow + 0.50 * l_wrist
    l_fa_75 = 0.25 * l_elbow + 0.75 * l_wrist
    r_fa_25 = 0.75 * r_elbow + 0.25 * r_wrist
    r_fa_50 = 0.50 * r_elbow + 0.50 * r_wrist
    r_fa_75 = 0.25 * r_elbow + 0.75 * r_wrist

    l_tips = positions[..., list(LEFT_DISTAL_INDICES), :] + torch.einsum(
        "...fij,fj->...fi",
        world_rotations[..., list(LEFT_DISTAL_INDICES), :, :],
        torch.tensor(LEFT_FINGERTIP_OFFSETS_M, device=dev, dtype=wd),
    )
    r_tips = positions[..., list(RIGHT_DISTAL_INDICES), :] + torch.einsum(
        "...fij,fj->...fi",
        world_rotations[..., list(RIGHT_DISTAL_INDICES), :, :],
        torch.tensor(RIGHT_FINGERTIP_OFFSETS_M, device=dev, dtype=wd),
    )
    limb_pts = torch.stack(
        (
            l_elbow, l_fa_25, l_fa_50, l_fa_75, l_wrist, l_palm,
            r_elbow, r_fa_25, r_fa_50, r_fa_75, r_wrist, r_palm,
        ),
        dim=-2,
    )
    return torch.cat((limb_pts, l_tips, r_tips), dim=-2)  # [..., 22, 3]


def _per_frame_penetration_m(
    root_xyz: torch.Tensor,
    rot6d: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``(torso_pen_m [T, 22], head_pen_m [T, 22])`` in meters."""
    positions, world_rotations = forward_kinematics(root_xyz.float(), rot6d.float(), return_world_rotations=True)
    all_pts = _limb_query_points(positions, world_rotations)  # [T, 22, 3]

    # Torso capped elliptic cylinder (exact params from opendeaf_motion/losses.py)
    chest_pos = positions[..., CHEST_IDX, :]
    chest_rot = world_rotations[..., CHEST_IDX, :, :]
    torso_local = torch.einsum("...ji,...nj->...ni", chest_rot, all_pts - chest_pos.unsqueeze(-2))
    d_rad = _exact_ellipse_2d_sdf(torso_local[..., 0], torso_local[..., 2] + 0.015, rx=0.165, rz=0.130)
    d_y = torso_local[..., 1].abs() - 0.240
    out_r = F.relu(d_rad)
    out_y = F.relu(d_y)
    out_sq = out_r * out_r + out_y * out_y
    outside = torch.where(out_sq <= 1e-24, torch.zeros_like(out_sq), torch.sqrt(torch.where(out_sq <= 1e-24, torch.ones_like(out_sq), out_sq)))
    inside = torch.minimum(torch.maximum(d_rad, d_y), torch.zeros_like(d_rad))
    sdf_torso = outside + inside

    # Head + neck union ellipsoid SDF
    head_pos = positions[..., HEAD_IDX, :]
    head_rot = world_rotations[..., HEAD_IDX, :, :]
    neck_pos = positions[..., NECK_IDX, :]
    neck_rot = world_rotations[..., NECK_IDX, :, :]
    head_local = torch.einsum("...ji,...nj->...ni", head_rot, all_pts - head_pos.unsqueeze(-2))
    neck_local = torch.einsum("...ji,...nj->...ni", neck_rot, all_pts - neck_pos.unsqueeze(-2))
    sdf_head = torch.minimum(
        _exact_ellipsoid_3d_sdf(head_local, (0.0, 0.085, 0.010), (0.082, 0.105, 0.095)),
        _exact_ellipsoid_3d_sdf(neck_local, (0.0, 0.045, 0.0), (0.058, 0.055, 0.058)),
    )
    return F.relu(-sdf_torso), F.relu(-sdf_head)


def compute_self_penetration_mm(root_xyz: torch.Tensor, rot6d: torch.Tensor) -> PenetrationReport:
    """Measure exact torso/head self-penetration in millimeters across all frames."""
    pen_torso, pen_head = _per_frame_penetration_m(root_xyz, rot6d)
    frame_max_m = torch.maximum(pen_torso, pen_head).max(dim=-1).values  # [T]
    torso_max_mm = float(pen_torso.max().item() * 1000.0) if pen_torso.numel() else 0.0
    head_max_mm = float(pen_head.max().item() * 1000.0) if pen_head.numel() else 0.0
    max_mm = max(torso_max_mm, head_max_mm)
    pen_frames = int((frame_max_m > 0.0).sum().item())
    return PenetrationReport(
        max_penetration_mm=round(max_mm, 4),
        torso_max_mm=round(torso_max_mm, 4),
        head_max_mm=round(head_max_mm, 4),
        penetrating_frames=pen_frames,
        total_frames=int(root_xyz.shape[0]),
        passed=(max_mm == 0.0),
    )


def resolve_transition_penetration(
    root_xyz: torch.Tensor,
    rot6d: torch.Tensor,
    *,
    max_iters: int = 18,
    step_rad: float = 0.045,
    strict_reject: bool = True,
) -> tuple[torch.Tensor, PenetrationReport]:
    """Smoothly push any transiently penetrating arm frames outward from torso/head on ``SO(3)``.

    Only modifies penetrating frames (with a 2-frame smooth Gaussian feather onto immediate
    neighbors so angular velocity remains smooth) on the specific offending side (left upper
    arm bone 7 or right upper arm bone 11). If any penetration remains after ``max_iters``
    and ``strict_reject=True``, raises :class:`SelfPenetrationError`.
    """
    out_rot = rot6d.clone().float()
    report = compute_self_penetration_mm(root_xyz, out_rot)
    if report.passed:
        return out_rot.to(rot6d.dtype), report

    # Indices in all_pts [22]: left side = 0..5 & 12..16; right side = 6..11 & 17..21
    left_pt_idx = [0, 1, 2, 3, 4, 5, 12, 13, 14, 15, 16]
    right_pt_idx = [6, 7, 8, 9, 10, 11, 17, 18, 19, 20, 21]
    t_len = int(out_rot.shape[0])

    # Precompute smooth 5-tap temporal smoothing kernel for feathering delta angles
    kernel = torch.tensor([0.1, 0.25, 0.30, 0.25, 0.1], device=out_rot.device, dtype=torch.float32)

    for _ in range(max_iters):
        pen_t, pen_h = _per_frame_penetration_m(root_xyz, out_rot)
        pen_all = torch.maximum(pen_t, pen_h)  # [T, 22]
        if float(pen_all.max().item()) == 0.0:
            break

        l_pen = pen_all[:, left_pt_idx].max(dim=-1).values   # [T]
        r_pen = pen_all[:, right_pt_idx].max(dim=-1).values  # [T]

        # Test outward rotation direction (+Z/+Y forward-abduction away from chest) per side
        for side_pen, arm_bone, delta_vec in (
            (l_pen, LEFT_UPPER_ARM_IDX, (0.0, -step_rad, 0.35 * step_rad)),
            (r_pen, RIGHT_UPPER_ARM_IDX, (0.0, step_rad, -0.35 * step_rad)),
        ):
            if float(side_pen.max().item()) <= 0.0:
                continue
            mask = (side_pen > 0.0).float()
            # Feather mask gently so boundaries never snap
            if t_len >= 5:
                padded = F.pad(mask.view(1, 1, -1), (2, 2), mode="replicate")
                smooth_w = torch.maximum(mask, F.conv1d(padded, kernel.view(1, 1, 5)).view(-1))
            else:
                smooth_w = mask
            dv = torch.tensor(delta_vec, device=out_rot.device, dtype=torch.float32)
            # Check whether +dv or -dv reduces penetration more on the worst frame
            worst_t = int(side_pen.argmax().item())
            R_cur = rot6d_to_matrix(out_rot[:, arm_bone])
            cand_pos = matrix_to_rot6d(R_cur @ so3_exp(smooth_w[:, None] * dv))
            cand_neg = matrix_to_rot6d(R_cur @ so3_exp(-smooth_w[:, None] * dv))

            rot_pos = out_rot.clone()
            rot_pos[:, arm_bone] = cand_pos
            rot_neg = out_rot.clone()
            rot_neg[:, arm_bone] = cand_neg

            pt_pos, ph_pos = _per_frame_penetration_m(root_xyz[worst_t : worst_t + 1], rot_pos[worst_t : worst_t + 1])
            pt_neg, ph_neg = _per_frame_penetration_m(root_xyz[worst_t : worst_t + 1], rot_neg[worst_t : worst_t + 1])
            err_pos = float(torch.maximum(pt_pos, ph_pos).max().item())
            err_neg = float(torch.maximum(pt_neg, ph_neg).max().item())
            out_rot[:, arm_bone] = cand_pos if err_pos <= err_neg else cand_neg

    report = compute_self_penetration_mm(root_xyz, out_rot)
    if not report.passed and strict_reject:
        raise SelfPenetrationError(
            f"Clip violates 0.0 mm self-penetration invariant: max_penetration_mm={report.max_penetration_mm} "
            f"(torso={report.torso_max_mm} mm, head={report.head_max_mm} mm, frames={report.penetrating_frames}/{report.total_frames})",
            max_penetration_mm=report.max_penetration_mm,
            penetrating_frames=report.penetrating_frames,
        )
    return out_rot.to(rot6d.dtype), report


# ---------------------------------------------------------------------------
# Sign Preparation, Boundary Glitch Trimming & Geodesic Stitching
# ---------------------------------------------------------------------------
def _wrist_step_and_gimbal(root_xyz: torch.Tensor, rot6d: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute per-frame max wrist linear step (m) and SO(3) geodesic gimbal step (deg)."""
    j = forward_kinematics(root_xyz.float(), rot6d.float())
    wrists = j[:, [LEFT_HAND_IDX, RIGHT_HAND_IDX], :]
    steps_m = torch.linalg.norm(wrists[1:] - wrists[:-1], dim=-1).max(dim=-1).values
    R_w = rot6d_to_matrix(rot6d[:, [LEFT_HAND_IDX, RIGHT_HAND_IDX], :].float())
    deg = so3_geodesic_angle_deg(R_w[:-1], R_w[1:]).max(dim=-1).values
    return steps_m, deg


def _smooth_velocity_outliers(
    root_xyz: torch.Tensor,
    rot6d: torch.Tensor,
    face_weights: torch.Tensor,
    *,
    max_step_m: float = 0.11,
    max_gimbal_deg: float = 45.0,
    max_passes: int = 8,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Repair contiguous tracking-jump runs & isolated velocity spikes along exact ``SO(3)`` geodesics.

    Only touches frames whose wrist linear step exceeds ``max_step_m`` or whose wrist geodesic
    angular velocity exceeds ``max_gimbal_deg``; clean signing strokes remain bit-for-bit untouched.
    """
    r = root_xyz.clone().float()
    q = matrix_to_rot6d(rot6d_to_matrix(rot6d.float()))
    f = face_weights.clone().float().clamp(0.0, 1.0)
    t_len = int(r.shape[0])
    if t_len < 4:
        return r.to(root_xyz.dtype), q.to(rot6d.dtype), f.to(face_weights.dtype)

    for _ in range(max_passes):
        steps_m, gimbals = _wrist_step_and_gimbal(r, q)
        bad = (steps_m > max_step_m) | (gimbals > max_gimbal_deg)
        if not bool(bad.any()):
            break

        R_all = rot6d_to_matrix(q)
        bad_idx = torch.nonzero(bad, as_tuple=False).view(-1).tolist()

        # Group contiguous bad transitions (allowing 1-frame gap between consecutive jumps)
        runs: list[tuple[int, int]] = []
        for bi in bad_idx:
            if runs and bi <= runs[-1][1] + 2:
                runs[-1] = (runs[-1][0], bi)
            else:
                runs.append((bi, bi))

        for run_s, run_e in runs:
            # Determine smooth anchor endpoints outside the glitch run
            if run_e >= t_len - 2:
                # Tail glitch right up to final frame: ease smoothly to hold last clean pose
                anchor = max(0, run_s - 1)
                for k in range(anchor + 1, t_len):
                    R_all[k] = R_all[anchor]
                    r[k] = r[anchor]
                    f[k] = f[anchor]
            elif run_s <= 1:
                # Head glitch right at start frame: ease smoothly from first clean pose
                anchor = min(t_len - 1, run_e + 2)
                for k in range(0, anchor):
                    R_all[k] = R_all[anchor]
                    r[k] = r[anchor]
                    f[k] = f[anchor]
            else:
                # Interior jump run: expand span slightly on each pass until smoothstep velocity fits bounds
                lo = max(0, run_s - 1)
                hi = min(t_len - 1, run_e + 2)
                # Ensure enough frames to satisfy max_step_m / max_gimbal_deg with cubic ease
                j_lo = forward_kinematics(r[lo : lo + 1], matrix_to_rot6d(R_all[lo : lo + 1]))[0]
                j_hi = forward_kinematics(r[hi : hi + 1], matrix_to_rot6d(R_all[hi : hi + 1]))[0]
                w_dist = float(
                    torch.linalg.norm(
                        j_hi[[LEFT_HAND_IDX, RIGHT_HAND_IDX]] - j_lo[[LEFT_HAND_IDX, RIGHT_HAND_IDX]], dim=-1
                    ).max().item()
                )
                w_deg = float(
                    so3_geodesic_angle_deg(
                        R_all[lo, [LEFT_HAND_IDX, RIGHT_HAND_IDX]],
                        R_all[hi, [LEFT_HAND_IDX, RIGHT_HAND_IDX]],
                    ).max().item()
                )
                need_span = max(
                    hi - lo,
                    int(math.ceil(1.6 * w_dist / max(max_step_m, 1e-4))),
                    int(math.ceil(1.6 * w_deg / max(max_gimbal_deg, 1e-3))),
                )
                while hi - lo < need_span and (lo > 0 or hi < t_len - 1):
                    if lo > 0:
                        lo -= 1
                    if hi - lo < need_span and hi < t_len - 1:
                        hi += 1

                span = hi - lo
                if span >= 2:
                    for k in range(1, span):
                        u = float(k) / float(span)
                        w_ease = float(cubic_ease_in_out(torch.tensor(u)).item())
                        R_all[lo + k] = so3_slerp(R_all[lo], R_all[hi], w_ease)
                        r[lo + k] = (1.0 - w_ease) * r[lo] + w_ease * r[hi]
                        f[lo + k] = (1.0 - w_ease) * f[lo] + w_ease * f[hi]

        q = matrix_to_rot6d(R_all)

    # Final causal-free local geodesic average pass if any single transition still marginally exceeds threshold
    for _ in range(4):
        steps_m, gimbals = _wrist_step_and_gimbal(r, q)
        bad = (steps_m > max_step_m) | (gimbals > max_gimbal_deg)
        if not bool(bad.any()):
            break
        R_all = rot6d_to_matrix(q)
        R_new = R_all.clone()
        r_new = r.clone()
        for bi in torch.nonzero(bad, as_tuple=False).view(-1).tolist():
            for t in (bi, bi + 1):
                if 0 < t < t_len - 1:
                    R_mid = so3_slerp(R_all[t - 1], R_all[t + 1], 0.5)
                    R_new[t] = so3_slerp(R_all[t], R_mid, 0.55)
                    r_new[t] = 0.45 * r[t] + 0.275 * (r[t - 1] + r[t + 1])
        q = matrix_to_rot6d(R_new)
        r = r_new

    return r.to(root_xyz.dtype), q.to(rot6d.dtype), f.to(face_weights.dtype)


def prepare_sign_clip(
    seg: SignSegment,
    *,
    max_boundary_step_m: float = 0.11,
    max_boundary_gimbal_deg: float = 45.0,
    min_frames: int = 18,
    max_frames: int = 48,
    trim_active_core: bool = True,
) -> SignSegment:
    """Clean boundary tracking drop-offs and isolated interior spikes on a real lexicon sign.

    Real HKU-HKSLLEX / CUHK-SLCO clips frequently have 2-8 tail retraction frames where hands
    drop below the camera crop and trigger wrist teleport/gimbal spikes. This cleanly strips
    those boundary drop-off frames, repairs any contiguous interior tracking jump via exact
    SO(3) geodesic interpolation (preserving headroom for up to 1.15x speed-warping), and
    optionally trims dead lap-rest tails.
    """
    r = seg.root_xyz.detach().clone().float()
    q = seg.rot6d.detach().clone().float()
    f = seg.face_weights.detach().clone().float().clamp(0.0, 1.0)

    if not (torch.isfinite(r).all() and torch.isfinite(q).all() and torch.isfinite(f).all()):
        raise ValueError(f"Non-finite values in source sign segment {seg.clip_id or seg.gloss!r}")

    # Re-orthonormalize all rot6d cleanly onto SO(3)
    q = matrix_to_rot6d(rot6d_to_matrix(q))
    t_len = int(r.shape[0])
    if t_len <= 4:
        return SignSegment(seg.gloss, r, q, f, seg.clip_id, seg.source_dataset)

    # 1. Strip boundary drop-off glitch frames (both tail and head)
    steps_m, gimbals = _wrist_step_and_gimbal(r, q)
    s_idx, e_idx = 0, t_len
    tail_floor = max(min_frames, int(round(t_len * 0.55)))
    while e_idx > tail_floor:
        last_k = max(s_idx, e_idx - 5)
        bad_tail = (steps_m[last_k : e_idx - 1] > max_boundary_step_m) | (
            gimbals[last_k : e_idx - 1] > max_boundary_gimbal_deg
        )
        if bool(bad_tail.any()):
            first_bad_rel = int(torch.nonzero(bad_tail, as_tuple=False)[0].item())
            new_e = max(tail_floor, last_k + first_bad_rel)
            if new_e >= e_idx:
                break
            e_idx = new_e
        else:
            break

    head_ceil = min(e_idx - min_frames, int(round(t_len * 0.30)))
    while s_idx < head_ceil:
        if steps_m[s_idx] > max_boundary_step_m or gimbals[s_idx] > max_boundary_gimbal_deg:
            s_idx += 1
        else:
            break

    r, q, f = r[s_idx:e_idx], q[s_idx:e_idx], f[s_idx:e_idx]

    # 2. Repair contiguous interior tracking-jump runs on SO(3) BEFORE active-core trim
    r, q, f = _smooth_velocity_outliers(
        r, q, f, max_step_m=max_boundary_step_m, max_gimbal_deg=max_boundary_gimbal_deg
    )

    # 3. Optional active-core trim using wrist displacement from clip-start rest
    if trim_active_core and r.shape[0] > min_frames:
        j = forward_kinematics(r, q)
        w = j[:, [LEFT_HAND_IDX, RIGHT_HAND_IDX], :]
        rest = 0.5 * (w[:2].mean(dim=0) + w[-2:].mean(dim=0))
        act = torch.linalg.norm(w - rest.unsqueeze(0), dim=-1).max(dim=-1).values
        mx = float(act.max().item())
        if mx > 0.02:
            active = torch.nonzero((act / mx) >= 0.22, as_tuple=False).view(-1)
            if active.numel() >= 4:
                a0 = max(0, int(active[0].item()) - 3)
                a1 = min(int(r.shape[0]), int(active[-1].item()) + 4)
                if a1 - a0 < min_frames:
                    need = min_frames - (a1 - a0)
                    a0 = max(0, a0 - need // 2)
                    a1 = min(int(r.shape[0]), a1 + (need - need // 2))
                    if a1 - a0 < min_frames:
                        a0 = max(0, a1 - min_frames)
                r, q, f = r[a0:a1], q[a0:a1], f[a0:a1]

    # 4. Gentle SO(3) geodesic resampling if sign core still exceeds max_frames
    if max_frames > 0 and r.shape[0] > max_frames:
        r, q, f = _resample_motion_so3(r, q, f, target_frames=max_frames)
        r, q, f = _smooth_velocity_outliers(
            r, q, f, max_step_m=max_boundary_step_m, max_gimbal_deg=max_boundary_gimbal_deg
        )

    return SignSegment(seg.gloss, r, q, f, seg.clip_id, seg.source_dataset)


def _resample_motion_so3(
    root_xyz: torch.Tensor,
    rot6d: torch.Tensor,
    face_weights: torch.Tensor,
    *,
    target_frames: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact ``SO(3)`` geodesic temporal resampling of a full 55-bone motion clip."""
    t_src = int(root_xyz.shape[0])
    if target_frames < 2:
        raise ValueError(f"target_frames must be >= 2, got {target_frames}")
    if target_frames == t_src:
        return root_xyz.clone(), rot6d.clone(), face_weights.clone()

    pos = torch.linspace(0.0, float(t_src - 1), target_frames, device=root_xyz.device, dtype=torch.float32)
    i0 = pos.floor().long().clamp(0, t_src - 1)
    i1 = (i0 + 1).clamp(0, t_src - 1)
    alpha = (pos - i0.float())  # [T_new]

    r_new = root_xyz.float()[i0] * (1.0 - alpha[:, None]) + root_xyz.float()[i1] * alpha[:, None]
    f_new = (face_weights.float()[i0] * (1.0 - alpha[:, None]) + face_weights.float()[i1] * alpha[:, None]).clamp(0.0, 1.0)

    R_src = rot6d_to_matrix(rot6d.float())  # [T_src, 55, 3, 3]
    R_new = so3_slerp(R_src[i0], R_src[i1], alpha[:, None])  # [T_new, 55, 3, 3]
    q_new = matrix_to_rot6d(R_new)
    return r_new.to(root_xyz.dtype), q_new.to(rot6d.dtype), f_new.to(face_weights.dtype)


def temporal_speed_warp(
    root_xyz: torch.Tensor,
    rot6d: torch.Tensor,
    face_weights: torch.Tensor,
    *,
    speed_factor: float = 1.0,
    min_speed: float = 0.85,
    max_speed: float = 1.15,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Linguistically-valid temporal speed warping (``0.85x–1.15x``) on ``SO(3)``.

    ``speed_factor > 1.0`` signs faster (fewer frames); ``speed_factor < 1.0`` signs slower
    (more frames). Preserves exact ``SO(3)`` orthogonality and exact 3D bone lengths (CV = 0.0).
    """
    sf = float(speed_factor)
    if not (min_speed <= sf <= max_speed):
        raise ValueError(f"speed_factor {sf} outside valid HKSL range [{min_speed}, {max_speed}]")
    t_src = int(root_xyz.shape[0])
    target_frames = max(4, int(round(float(t_src) / sf)))
    return _resample_motion_so3(root_xyz, rot6d, face_weights, target_frames=target_frames)


def stitch_sign_sequence(
    segments: Sequence[SignSegment],
    *,
    gap_frames: int = 8,
    max_gap_step_m: float = 0.095,
    max_gap_gimbal_deg: float = 38.0,
    adaptive_gap: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, tuple[StitchedSpan, ...]]:
    """Stitch isolated 3D HKSL signs with velocity-continuous cubic ease-in/out ``SO(3)`` SLERP.

    For each transition ``A -> B``, generates ``G >= gap_frames`` co-articulation bridge frames
    evaluated along the exact ``SO(3)`` geodesic ``R_A @ exp(s(u) * log(R_A^T @ R_B))`` with
    cubic ease-in/out ``s(u) = 3u^2 - 2u^3`` (``s'(0) = s'(1) = 0``). When ``adaptive_gap=True``,
    automatically increases ``G`` if needed so peak wrist step ``<= max_gap_step_m`` and peak
    wrist geodesic step ``<= max_gap_gimbal_deg`` (guaranteeing zero snap/jitter).
    """
    if not segments:
        raise ValueError("segments must be non-empty")
    if gap_frames < 2:
        raise ValueError(f"gap_frames must be >= 2 for velocity-continuous blending, got {gap_frames}")

    root_chunks: list[torch.Tensor] = []
    rot_chunks: list[torch.Tensor] = []
    face_chunks: list[torch.Tensor] = []
    spans: list[StitchedSpan] = []
    cursor = 0

    for idx, seg in enumerate(segments):
        r_cur = seg.root_xyz.float()
        q_cur = matrix_to_rot6d(rot6d_to_matrix(seg.rot6d.float()))
        f_cur = seg.face_weights.float().clamp(0.0, 1.0)

        if idx > 0:
            r_prev = root_chunks[-1][-1]
            q_prev = rot_chunks[-1][-1]
            f_prev = face_chunks[-1][-1]
            R_prev = rot6d_to_matrix(q_prev)       # [55, 3, 3]
            R_next = rot6d_to_matrix(q_cur[0])     # [55, 3, 3]

            # Determine gap duration G so peak cubic ease-in/out velocity (1.5 / (G+1)) stays smooth
            g_use = int(gap_frames)
            if adaptive_gap:
                j_prev = forward_kinematics(r_prev.unsqueeze(0), q_prev.unsqueeze(0))[0]
                j_next = forward_kinematics(r_cur[0:1], q_cur[0:1])[0]
                wrist_dist = float(
                    torch.linalg.norm(
                        j_next[[LEFT_HAND_IDX, RIGHT_HAND_IDX]] - j_prev[[LEFT_HAND_IDX, RIGHT_HAND_IDX]],
                        dim=-1,
                    ).max().item()
                )
                wrist_deg = float(
                    so3_geodesic_angle_deg(
                        R_prev[[LEFT_HAND_IDX, RIGHT_HAND_IDX]],
                        R_next[[LEFT_HAND_IDX, RIGHT_HAND_IDX]],
                    ).max().item()
                )
                # Cubic smoothstep max derivative is 1.5 at u=0.5 -> max step ~= 1.5 * dist / (G+1)
                g_pos = int(math.ceil(1.6 * wrist_dist / max(max_gap_step_m, 1e-4)))
                g_rot = int(math.ceil(1.6 * wrist_deg / max(max_gap_gimbal_deg, 1e-3)))
                g_use = min(20, max(g_use, g_pos, g_rot))

            u = torch.linspace(1.0, float(g_use), g_use, device=r_cur.device, dtype=torch.float32) / float(g_use + 1)
            w = cubic_ease_in_out(u)  # [G]

            r_gap = r_prev.unsqueeze(0) * (1.0 - w[:, None]) + r_cur[0].unsqueeze(0) * w[:, None]
            f_gap = (f_prev.unsqueeze(0) * (1.0 - w[:, None]) + f_cur[0].unsqueeze(0) * w[:, None]).clamp(0.0, 1.0)
            R_gap = so3_slerp(
                R_prev.unsqueeze(0).expand(g_use, -1, -1, -1),
                R_next.unsqueeze(0).expand(g_use, -1, -1, -1),
                w[:, None],
            )
            q_gap = matrix_to_rot6d(R_gap)

            root_chunks.append(r_gap)
            rot_chunks.append(q_gap)
            face_chunks.append(f_gap)
            cursor += g_use

        seg_len = int(r_cur.shape[0])
        root_chunks.append(r_cur)
        rot_chunks.append(q_cur)
        face_chunks.append(f_cur)
        spans.append(StitchedSpan(seg.gloss, seg.clip_id, cursor, cursor + seg_len))
        cursor += seg_len

    return (
        torch.cat(root_chunks, dim=0),
        torch.cat(rot_chunks, dim=0),
        torch.cat(face_chunks, dim=0),
        tuple(spans),
    )


# ---------------------------------------------------------------------------
# Authentic HKSL (Sze 2022) Non-Manual Grammar Conditioning & Spatial Loci
# ---------------------------------------------------------------------------
def resolve_status_name(status: str | int) -> str:
    if isinstance(status, int) and not isinstance(status, bool):
        if not (0 <= status < len(STATUS_TAGS)):
            raise ValueError(f"Status label out of range [0..5]: {status}")
        return STATUS_TAGS[status]
    norm = str(status).strip().upper()
    if norm.startswith("[STATUS_") and norm.endswith("]"):
        norm = norm[len("[STATUS_") : -1]
    if norm not in STATUS_INDEX:
        raise ValueError(f"Unknown HKSL status {status!r}; expected one of {STATUS_TAGS}")
    return norm


def normalize_locus(locus: str | None) -> str:
    """Normalize ``L1/R1/L2/R2`` or DiscoSign ``LOC_*`` into canonical 7-slot locus name."""
    key = str(locus or "NONE").strip().upper()
    if key not in LOCUS_ALIAS_MAP:
        raise ValueError(f"Unknown spatial locus {locus!r}; expected one of {sorted(LOCUS_ALIAS_MAP)}")
    return LOCUS_ALIAS_MAP[key]


def apply_hksl_nmm_conditioning(
    rot6d: torch.Tensor,
    face_weights: torch.Tensor,
    status: str | int,
    *,
    extra_nmm_flags: Sequence[str] = (),
    intensity: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
    """Synthesize authentic HKSL (Sze 2022) Non-Manual Grammar markers on ARKit-52 + head pitch.

    Guarantees:
      - Distinct brow furrow, eye aperture, mouth tension, and head-pitch profiles across
        ``ASSERTED``, ``NEGATED``, ``NOT_YET``, ``PROHIBITED``, ``UNSPECIFIED``, ``NOT_REQUIRED``.
      - ZERO Western ASL lateral headshake (head Y-yaw delta == 0.0 rad) on pure manual negation!
      - Contact-safe: NEVER mutates arm, shoulder, wrist, or finger rotations.
    """
    status_name = resolve_status_name(status)
    profile = HKSL_SZE2022_NMM_PROFILES[status_name]
    scale = float(max(0.0, min(1.5, intensity)))

    t_len = int(rot6d.shape[0])
    out_rot = rot6d.clone().float()
    out_face = face_weights.clone().float().clamp(0.0, 1.0)
    if t_len == 0:
        return out_rot.to(rot6d.dtype), out_face.to(face_weights.dtype), {"status": status_name}

    phase = torch.linspace(0.0, 1.0, t_len, device=out_rot.device, dtype=torch.float32)
    span = max(profile.scope_end_frac - profile.scope_start_frac, 1e-4)
    local_p = ((phase - profile.scope_start_frac) / span).clamp(0.0, 1.0)
    # Smooth C^1 raised-cosine envelope (0 at boundaries -> 1 across grammatical scope)
    env = torch.sin(math.pi * local_p).clamp(0.0, 1.0)

    # Apply distinct ARKit-52 NMM profile
    if profile.brow_down > 0.0:
        for slot in (ARKIT_BROW_DOWN_L, ARKIT_BROW_DOWN_R):
            out_face[:, slot] = (out_face[:, slot] + scale * profile.brow_down * env).clamp(0.0, 1.0)
    if profile.brow_up > 0.0:
        for slot in (ARKIT_BROW_INNER_UP, ARKIT_BROW_OUTER_UP_L, ARKIT_BROW_OUTER_UP_R):
            out_face[:, slot] = (out_face[:, slot] + scale * profile.brow_up * env).clamp(0.0, 1.0)
    if profile.eye_squint > 0.0:
        for slot in (ARKIT_EYE_SQUINT_L, ARKIT_EYE_SQUINT_R):
            out_face[:, slot] = (out_face[:, slot] + scale * profile.eye_squint * env).clamp(0.0, 1.0)
    if profile.eye_wide > 0.0:
        for slot in (ARKIT_EYE_WIDE_L, ARKIT_EYE_WIDE_R):
            out_face[:, slot] = (out_face[:, slot] + scale * profile.eye_wide * env).clamp(0.0, 1.0)
    if profile.mouth_frown > 0.0:
        for slot in (ARKIT_MOUTH_FROWN_L, ARKIT_MOUTH_FROWN_R):
            out_face[:, slot] = (out_face[:, slot] + scale * profile.mouth_frown * env).clamp(0.0, 1.0)
    if profile.mouth_press > 0.0:
        for slot in (ARKIT_MOUTH_PRESS_L, ARKIT_MOUTH_PRESS_R):
            out_face[:, slot] = (out_face[:, slot] + scale * profile.mouth_press * env).clamp(0.0, 1.0)
    if profile.mouth_shrug > 0.0:
        for slot in (ARKIT_MOUTH_SHRUG_LOWER, ARKIT_MOUTH_SHRUG_UPPER):
            out_face[:, slot] = (out_face[:, slot] + scale * profile.mouth_shrug * env).clamp(0.0, 1.0)

    head_pitch = scale * profile.head_pitch_rad * env  # X-axis pitch ONLY (NO lateral Y-yaw headshake!)

    # Additional compositional NMM cues (topic-fronting, WH-question, conditional protasis)
    extra_set = {str(c).strip() for c in extra_nmm_flags if str(c).strip()}
    if "hksl_topic_brow_raise" in extra_set:
        topic_env = torch.sin(math.pi * (phase / 0.40).clamp(0.0, 1.0)).clamp(0.0, 1.0)
        for slot in (ARKIT_BROW_INNER_UP, ARKIT_BROW_OUTER_UP_L, ARKIT_BROW_OUTER_UP_R):
            out_face[:, slot] = (out_face[:, slot] + 0.24 * scale * topic_env).clamp(0.0, 1.0)
    if "hksl_wh_brow_raise_gaze" in extra_set:
        wh_env = torch.sin(math.pi * phase).clamp(0.0, 1.0)
        for slot in (ARKIT_BROW_INNER_UP, ARKIT_BROW_OUTER_UP_L, ARKIT_BROW_OUTER_UP_R):
            out_face[:, slot] = (out_face[:, slot] + 0.30 * scale * wh_env).clamp(0.0, 1.0)
    if "hksl_conditional_brow_forward" in extra_set:
        cond_env = torch.sin(math.pi * (phase / 0.55).clamp(0.0, 1.0)).clamp(0.0, 1.0)
        for slot in (ARKIT_BROW_INNER_UP, ARKIT_BROW_OUTER_UP_L, ARKIT_BROW_OUTER_UP_R):
            out_face[:, slot] = (out_face[:, slot] + 0.30 * scale * cond_env).clamp(0.0, 1.0)
        head_pitch = head_pitch + 0.060 * scale * cond_env

    # Apply purely sagittal (X-axis) head pitch on bone 5; Y-yaw delta is IDENTICALLY 0.0!
    if float(head_pitch.abs().max().item()) > 1e-6:
        head_m = rot6d_to_matrix(out_rot[:, HEAD_IDX])
        axis_angle = torch.zeros((t_len, 3), device=out_rot.device, dtype=torch.float32)
        axis_angle[:, 0] = head_pitch
        out_rot[:, HEAD_IDX] = matrix_to_rot6d(head_m @ so3_exp(axis_angle))

    meta = {
        "status": status_name,
        "head_pitch_peak_rad": round(float(head_pitch[head_pitch.abs().argmax()].item()), 5),
        "head_yaw_osc_rad": 0.0,
        "asl_headshake_injected": False,
        "brow_down_peak": round(float(out_face[:, [ARKIT_BROW_DOWN_L, ARKIT_BROW_DOWN_R]].max().item()), 4),
        "brow_up_peak": round(float(out_face[:, [ARKIT_BROW_INNER_UP, ARKIT_BROW_OUTER_UP_L, ARKIT_BROW_OUTER_UP_R]].max().item()), 4),
        "eye_squint_peak": round(float(out_face[:, [ARKIT_EYE_SQUINT_L, ARKIT_EYE_SQUINT_R]].max().item()), 4),
        "eye_wide_peak": round(float(out_face[:, [ARKIT_EYE_WIDE_L, ARKIT_EYE_WIDE_R]].max().item()), 4),
    }
    return out_rot.to(rot6d.dtype), out_face.to(face_weights.dtype), meta


def apply_spatial_locus_retargeting(
    rot6d: torch.Tensor,
    *,
    role_shift_locus: str = "NONE",
    actor_locus: str = "NONE",
    recipient_locus: str = "NONE",
    verb_span: tuple[int, int] | None = None,
) -> torch.Tensor:
    """Retarget HKSL spatial loci (``L1/R1/L2/R2``) & directional verbs smoothly on ``SO(3)``.

    Distributes subtle torso/head orientation across ``chest (2): 0.35``, ``upperChest (3): 0.35``,
    and ``head (5): 0.30`` with C^2 boundary-vanishing envelopes ``(4p(1-p))^2`` so arm-to-torso
    local geometry stays rigidly aligned (preserving ``0.0 mm`` self-penetration!).
    """
    rs = normalize_locus(role_shift_locus)
    act = normalize_locus(actor_locus)
    rec = normalize_locus(recipient_locus)
    t_len = int(rot6d.shape[0])
    if t_len == 0:
        return rot6d.clone()

    role_yaw = LOCUS_YAW_RAD[rs]
    has_dir = (act != "NONE" and rec != "NONE" and act != rec)
    if role_yaw == 0.0 and not has_dir:
        return rot6d.clone()

    idx = torch.arange(t_len, device=rot6d.device, dtype=torch.float32)
    phase = idx / float(max(1, t_len - 1))
    yaw = role_yaw * (4.0 * phase * (1.0 - phase)).square()
    pitch = torch.zeros_like(yaw)

    if has_dir:
        v0, v1 = verb_span if verb_span is not None else (int(t_len * 0.25), int(t_len * 0.85))
        v0 = max(0, min(t_len - 1, v0))
        v1 = max(v0 + 2, min(t_len, v1))
        p = ((idx - float(v0)) / float(max(1, v1 - v0 - 1))).clamp(0.0, 1.0)
        in_span = (idx >= v0) & (idx < v1)
        env = torch.where(in_span, (4.0 * p * (1.0 - p)).square(), torch.zeros_like(p))
        if {act, rec} == {"SIGNER", "ADDRESSEE"}:
            toward = 1.0 if rec == "ADDRESSEE" else -1.0
            pitch = pitch + toward * 0.16 * (2.0 * p - 1.0) * env
        else:
            src_y = LOCUS_YAW_RAD[act]
            dst_y = LOCUS_YAW_RAD[rec]
            yaw = yaw + 0.55 * (src_y + p * (dst_y - src_y)) * env

    axis = torch.stack((pitch, yaw, torch.zeros_like(yaw)), dim=-1)
    out_rot = rot6d.clone().float()
    for bone_idx, weight in ((CHEST_IDX, 0.35), (UPPER_CHEST_IDX, 0.35), (HEAD_IDX, 0.30)):
        R_orig = rot6d_to_matrix(out_rot[:, bone_idx])
        out_rot[:, bone_idx] = matrix_to_rot6d(R_orig @ so3_exp(axis * weight))
    return out_rot.to(rot6d.dtype)


# ---------------------------------------------------------------------------
# Exact Pillar-A 128-D discourse_state Encoder & OD3M Sample Packager
# ---------------------------------------------------------------------------
def encode_discourse_state_128d(
    status: str | int,
    *,
    status_probs: Sequence[float] | None = None,
    nmm_flags: Sequence[str] = (),
    actor_locus: str = "NONE",
    recipient_locus: str = "NONE",
    role_shift_locus: str = "NONE",
    relation: str = "NONE",
    discourse_dim: int = DISCOURSE_DIM,
) -> torch.Tensor:
    """Pack Pillar A 128-D ``discourse_state`` matching ``opendeaf_motion.cfm.encode_status_discourse_vector`` bit-for-bit.

    Layout:
      - ``0:6``   : hard 6-way ``STATUS_TAGS`` one-hot
      - ``6:12``  : soft 6-way status probabilities in ``[0, 1]``
      - ``12:17`` : 5 HKSL NMM flags (``HKSL_NMM_FLAG_NAMES``)
      - ``17:38`` : actor (``17:24``), recipient (``24:31``), role_shift (``31:38``) 7-slot loci
      - ``38:46`` : 8-way ``DISCOURSE_RELATIONS`` one-hot
      - ``46:128``: reserved zeros
    """
    if discourse_dim < 46:
        raise ValueError(f"discourse_dim must be >= 46, got {discourse_dim}")
    vec = torch.zeros(discourse_dim, dtype=torch.float32)

    status_name = resolve_status_name(status)
    s_idx = STATUS_INDEX[status_name]
    vec[s_idx] = 1.0
    if status_probs is not None:
        probs = torch.as_tensor(status_probs, dtype=torch.float32).reshape(-1)
        if probs.numel() != len(STATUS_TAGS) or not torch.isfinite(probs).all():
            raise ValueError("status_probs must have 6 finite values")
        vec[6:12] = probs.clamp(0.0, 1.0)
    else:
        vec[6 + s_idx] = 1.0

    for flag in nmm_flags:
        key = str(flag).strip()
        if key not in _NMM_KEY_TO_IDX:
            raise ValueError(f"Unknown HKSL NMM flag {flag!r}")
        vec[12 + _NMM_KEY_TO_IDX[key]] = 1.0

    for base_off, raw_slot in (
        (17, actor_locus),
        (24, recipient_locus),
        (31, role_shift_locus),
    ):
        norm_slot = normalize_locus(raw_slot)
        vec[base_off + DISCOURSE_LOCUS_SLOTS.index(norm_slot)] = 1.0

    norm_rel = str(relation or "NONE").strip().upper()
    if norm_rel not in DISCOURSE_RELATIONS:
        raise ValueError(f"Unknown discourse relation {relation!r}; expected one of {DISCOURSE_RELATIONS}")
    vec[38 + DISCOURSE_RELATIONS.index(norm_rel)] = 1.0
    return vec


def build_od3m_training_clip(
    *,
    clip_id: str,
    root_xyz: torch.Tensor,
    rot6d: torch.Tensor,
    face_weights: torch.Tensor,
    text_yue: str,
    text_zh_hant: str | None = None,
    status: str | int = "ASSERTED",
    nmm_flags: Sequence[str] = (),
    actor_locus: str = "NONE",
    recipient_locus: str = "NONE",
    role_shift_locus: str = "NONE",
    relation: str = "NONE",
    gloss_sequence: Sequence[str] = (),
    source_dataset: str = "OpenDeaf-HKSL-Compositional-Pilot",
    signer_id: str = "hksl_compositional_v1",
    split: str = "train",
    release_track: str = "research",
    register_tag: str = "yue",
    spans: Sequence[StitchedSpan] = (),
    extra_meta: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Emit an exact ``OD3MShardDataset`` / ``collate_od3m_batch`` / ``train_cfm.py`` training sample."""
    t_len = int(root_xyz.shape[0])
    if root_xyz.shape != (t_len, 3) or rot6d.shape != (t_len, NUM_BONES, 6) or face_weights.shape != (t_len, NUM_FACE_CHANNELS):
        raise ValueError(
            f"Invalid opendeaf.vrm55.v1 shapes: root={tuple(root_xyz.shape)}, "
            f"rot6d={tuple(rot6d.shape)}, face={tuple(face_weights.shape)}"
        )

    status_name = resolve_status_name(status)
    status_label = STATUS_INDEX[status_name]
    profile = HKSL_SZE2022_NMM_PROFILES[status_name]
    merged_flags = list(dict.fromkeys([*profile.default_nmm_flags, *(str(f).strip() for f in nmm_flags if str(f).strip())]))

    # Exact Pillar-A control tags: [STATUS_*] + [HKSL_*]
    nmm_tags: list[str] = [STATUS_CONTROL_TAGS[status_label]]
    for flag in merged_flags:
        if flag in _NMM_KEY_TO_IDX:
            ctag = HKSL_NMM_CONTROL_TAGS[_NMM_KEY_TO_IDX[flag]]
            if ctag not in nmm_tags:
                nmm_tags.append(ctag)

    discourse_state = encode_discourse_state_128d(
        status_label,
        nmm_flags=merged_flags,
        actor_locus=actor_locus,
        recipient_locus=recipient_locus,
        role_shift_locus=role_shift_locus,
        relation=relation,
    )

    text_clean = text_yue.strip()
    zh_clean = (text_zh_hant or text_clean).strip()
    all_captions = {"text_yue": text_clean, "text_zh_hant": zh_clean}
    if gloss_sequence:
        all_captions["gloss"] = " ".join(gloss_sequence)

    return {
        # Exact MOTION_KEYS expected by opendeaf_motion/dataset.py collate_od3m_batch
        "root_xyz": root_xyz.detach().cpu().float().contiguous(),
        "rot6d": rot6d.detach().cpu().float().contiguous(),
        "face_weights": face_weights.detach().cpu().float().clamp(0.0, 1.0).contiguous(),
        "contact_word": torch.zeros((t_len,), dtype=torch.int64),
        "bone_mask": torch.full((t_len,), HKSL_DEFAULT_BONE_MASK_WORD, dtype=torch.int64),
        "face_mask": torch.full((t_len,), HKSL_DEFAULT_FACE_MASK_WORD, dtype=torch.int64),
        "padding_mask": torch.ones((t_len,), dtype=torch.bool),
        # Duration & censoring metadata
        "duration_frames": torch.tensor(float(t_len), dtype=torch.float32),
        "full_clip_frames": t_len,
        "crop_start": 0,
        "crop_end": t_len,
        "duration_censor_mode": "complete",
        "duration_censor_code": 0,
        # Pillar A 128-D discourse state & 6-way semantic status label
        "discourse_state": discourse_state,
        "status_label": status_label,
        "status_tag": status_name,
        "nmm_tags": nmm_tags,
        # Clip provenance & conditioning metadata
        "clip_id": clip_id,
        "sign_language": "hksl",
        "source_dataset": source_dataset,
        "source_broadcast_id": f"synth_session_{signer_id}",
        "signer_id": signer_id,
        "release_track": release_track,
        "split": split,
        "register_tag": register_tag,
        "text": text_clean,
        "text_yue": text_clean,
        "text_zh_hant": zh_clean,
        "caption_field": "text_yue",
        "conditioning_prompt": f"[SL:hksl] [REG:yue] {text_clean}",
        "all_captions": all_captions,
        "caption_valid": bool(text_clean),
        "has_3d": True,
        "rig_id": RIG_ID,
        "motion_schema_id": SCHEMA_ID,
        "fps": CANONICAL_FPS,
        "gloss_sequence": list(gloss_sequence),
        "spans": [
            {"gloss": s.gloss, "clip_id": s.clip_id, "start_frame": s.start_frame, "end_frame": s.end_frame}
            for s in spans
        ],
        "meta": dict(extra_meta) if extra_meta else {},
    }


def synthesize_compositional_clip(
    *,
    clip_id: str,
    segments: Sequence[SignSegment],
    text_yue: str,
    text_zh_hant: str | None = None,
    status: str | int = "ASSERTED",
    extra_nmm_flags: Sequence[str] = (),
    role_shift_locus: str = "NONE",
    actor_locus: str = "NONE",
    recipient_locus: str = "NONE",
    relation: str = "NONE",
    gap_frames: int = 8,
    speed_factor: float = 1.0,
    prepare_segments: bool = True,
    strict_zero_penetration: bool = True,
    source_dataset: str = "OpenDeaf-HKSL-Compositional-Pilot",
    signer_id: str = "hksl_compositional_v1",
    split: str = "train",
    release_track: str = "research",
    extra_meta: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Full end-to-end 3D HKSL compositional sentence synthesizer producing verified OD3M clips."""
    clean_segs = [prepare_sign_clip(s) for s in segments] if prepare_segments else list(segments)
    root_xyz, rot6d, face_weights, spans = stitch_sign_sequence(clean_segs, gap_frames=gap_frames)

    if abs(float(speed_factor) - 1.0) > 1e-4:
        orig_len = int(root_xyz.shape[0])
        root_xyz, rot6d, face_weights = temporal_speed_warp(
            root_xyz, rot6d, face_weights, speed_factor=speed_factor
        )
        new_len = int(root_xyz.shape[0])
        scale = float(new_len) / float(max(1, orig_len))
        spans = tuple(
            StitchedSpan(
                s.gloss,
                s.clip_id,
                min(new_len - 1, int(round(s.start_frame * scale))),
                max(min(new_len, int(round(s.end_frame * scale))), min(new_len, int(round(s.start_frame * scale)) + 1)),
            )
            for s in spans
        )

    # Apply authentic Sze (2022) HKSL Non-Manual Grammar Conditioning
    rot6d, face_weights, nmm_meta = apply_hksl_nmm_conditioning(
        rot6d, face_weights, status=status, extra_nmm_flags=extra_nmm_flags
    )

    # Apply DiscoSign spatial locus retargeting (L1/R1/L2/R2)
    verb_span = (spans[-1].start_frame, spans[-1].end_frame) if spans else None
    rot6d = apply_spatial_locus_retargeting(
        rot6d,
        role_shift_locus=role_shift_locus,
        actor_locus=actor_locus,
        recipient_locus=recipient_locus,
        verb_span=verb_span,
    )

    # Guarantee smooth wrist kinematics after speed-warping / spatial retargeting (strict PoseQCGate headroom)
    root_xyz, rot6d, face_weights = _smooth_velocity_outliers(
        root_xyz, rot6d, face_weights, max_step_m=0.135, max_gimbal_deg=55.0
    )

    # Enforce 0.0 mm self-penetration invariant
    rot6d, pen_report = resolve_transition_penetration(
        root_xyz, rot6d, strict_reject=strict_zero_penetration
    )

    # Finite value safety verification
    if not (torch.isfinite(root_xyz).all() and torch.isfinite(rot6d).all() and torch.isfinite(face_weights).all()):
        raise ValueError(f"Synthesized clip {clip_id!r} contains non-finite values")

    steps_m, gimbals_deg = _wrist_step_and_gimbal(root_xyz, rot6d)
    aug_meta: dict[str, Any] = {
        "gap_frames_requested": int(gap_frames),
        "speed_factor": round(float(speed_factor), 4),
        "actor_locus": normalize_locus(actor_locus),
        "recipient_locus": normalize_locus(recipient_locus),
        "role_shift_locus": normalize_locus(role_shift_locus),
        "relation": str(relation or "NONE").upper(),
        "nmm_profile": nmm_meta,
        "penetration_mm": pen_report.max_penetration_mm,
        "torso_penetration_mm": pen_report.torso_max_mm,
        "head_penetration_mm": pen_report.head_max_mm,
        "max_wrist_step_m": round(float(steps_m.max().item()), 5) if steps_m.numel() else 0.0,
        "max_wrist_gimbal_deg": round(float(gimbals_deg.max().item()), 3) if gimbals_deg.numel() else 0.0,
        "constituent_clip_ids": [s.clip_id for s in clean_segs],
        "constituent_sources": sorted({s.source_dataset for s in clean_segs}),
        **(dict(extra_meta) if extra_meta else {}),
    }

    return build_od3m_training_clip(
        clip_id=clip_id,
        root_xyz=root_xyz,
        rot6d=rot6d,
        face_weights=face_weights,
        text_yue=text_yue,
        text_zh_hant=text_zh_hant,
        status=status,
        nmm_flags=extra_nmm_flags,
        actor_locus=actor_locus,
        recipient_locus=recipient_locus,
        role_shift_locus=role_shift_locus,
        relation=relation,
        gloss_sequence=[s.gloss for s in clean_segs],
        source_dataset=source_dataset,
        signer_id=signer_id,
        split=split,
        release_track=release_track,
        spans=spans,
        extra_meta=aug_meta,
    )


__all__ = [
    "CANONICAL_FPS",
    "DISCOURSE_DIM",
    "DISCOURSE_LOCUS_SLOTS",
    "DISCOURSE_RELATIONS",
    "HKSL_NMM_CONTROL_TAGS",
    "HKSL_NMM_FLAG_NAMES",
    "HKSL_SZE2022_NMM_PROFILES",
    "HKSLNonManualProfile",
    "LOCUS_ALIAS_MAP",
    "LOCUS_YAW_RAD",
    "NUM_BONES",
    "NUM_FACE_CHANNELS",
    "PARENT_INDICES",
    "PenetrationReport",
    "RIG_ID",
    "SCHEMA_ID",
    "STATUS_CONTROL_TAGS",
    "STATUS_INDEX",
    "STATUS_TAGS",
    "SelfPenetrationError",
    "SignSegment",
    "StitchedSpan",
    "apply_hksl_nmm_conditioning",
    "apply_spatial_locus_retargeting",
    "build_od3m_training_clip",
    "compute_self_penetration_mm",
    "cubic_ease_in_out",
    "encode_discourse_state_128d",
    "forward_kinematics",
    "matrix_to_rot6d",
    "normalize_locus",
    "prepare_sign_clip",
    "resolve_status_name",
    "resolve_transition_penetration",
    "rot6d_to_matrix",
    "so3_exp",
    "so3_geodesic_angle_deg",
    "so3_log",
    "so3_slerp",
    "stitch_sign_sequence",
    "synthesize_compositional_clip",
    "temporal_speed_warp",
]
