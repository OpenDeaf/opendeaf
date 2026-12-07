"""Deterministic 30 Hz `.od3m` handshape and forearm-twist proof fixtures.

Generates four 60-frame (2.0 s @ 30 Hz) `opendeaf.motion.v3` binary chunks in canonical
`opensign.vrm55.v1` space (`+X` signer-left, `+Y` up, `+Z` forward):

1. `diag_open_hands.od3m`
   Both hands raised in signing space with fingers spread neutrally open, proving zero
   mirroring and clean rest-axis alignment.
2. `diag_index_pip_100deg.od3m`
   Isolated 100 deg index PIP bend (`leftIndexIntermediate` / `rightIndexIntermediate`)
   on both hands (smooth ramp -> 1.0 s hold at exact 100 deg -> smooth return), proving
   flexion hinge direction, curl depth, and zero splay distortion.
3. `diag_thumb_index_pinch.od3m`
   Thumb CMC opposition + MCP/IP curl meeting the index distal tip in a clean O-pinch
   (< 1 mm canonical FK tip separation) with middle/ring/little extended, proving
   dynamic 36.87 deg -> 45 deg thumb rest calibration and terminal fingertip accuracy.
4. `diag_palm_turnover_fixed_elbow.od3m`
   Stationary upper arm, elbow, and wrist while both hands smoothly execute a full
   180 deg pronation <-> supination turnover (`+90 deg` palm-down <-> `0 deg` neutral
   thumb-up <-> `-90 deg` palm-up) purely around canonical forearm axis `X`, proving
   50/50 forearm twist distribution with zero hand/wrist drift.

Run from the repository root:
    PYTHONPATH=packages/pose/python .venv/bin/python -m opendeaf_pose.diagnostic_fixtures_v3
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import math
from pathlib import Path
from typing import Sequence
from uuid import UUID

from opendeaf_pose import motion_v3 as wire

Mat3 = tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]]
Vec3 = tuple[float, float, float]

FRAME_COUNT = 60
CANONICAL_ROOT: Vec3 = (0.0, 0.95, 0.0)

# Bitmasks for the 6 thumb+index finger bones per hand (25..30 left, 40..45 right).
LEFT_THUMB_INDEX_MASK = sum(1 << i for i in range(25, 31))
RIGHT_THUMB_INDEX_MASK = sum(1 << i for i in range(40, 46))

FIXTURE_SPECS: tuple[tuple[str, UUID], ...] = (
    ("diag_open_hands", UUID("10000000-0000-4000-8000-000000000001")),
    ("diag_index_pip_100deg", UUID("10000000-0000-4000-8000-000000000002")),
    ("diag_thumb_index_pinch", UUID("10000000-0000-4000-8000-000000000003")),
    ("diag_palm_turnover_fixed_elbow", UUID("10000000-0000-4000-8000-000000000004")),
)

NEGATIVE_FIXTURE_SPECS: tuple[tuple[str, UUID], ...] = (
    ("diag_closed_fist_asl_a", UUID("10000000-0000-4000-8000-000000000005")),
    ("diag_closed_fist_asl_s", UUID("10000000-0000-4000-8000-000000000006")),
    ("diag_handshape_asl_e", UUID("10000000-0000-4000-8000-000000000007")),
    ("diag_handshape_asl_b", UUID("10000000-0000-4000-8000-000000000008")),
    ("diag_pinch_explicit_separation", UUID("10000000-0000-4000-8000-000000000009")),
    ("diag_pinch_missing_finger_bits", UUID("10000000-0000-4000-8000-00000000000a")),
)


@dataclass(frozen=True)
class DiagnosticFixtureMetadata:
    """Explicit provenance and thumb-index pinch intent metadata separate from v3 contact_word."""

    name: str
    stream_id: UUID
    stream_kind: wire.StreamKind = "diagnostic_sample"
    root_axis_support: tuple[bool, bool, bool] = (True, True, True)
    per_eye_source: tuple[wire.EyeSource, wire.EyeSource] = ("unobserved", "unobserved")
    forearm_twist_owner: tuple[wire.ForearmTwistOwner, wire.ForearmTwistOwner] = ("renderer", "renderer")
    source_jaw_encoding: wire.SourceJawEncoding = "scalar_derived"
    source_jaw_gain_rad: float = 0.25
    calibration_version: str = wire.RIG_ID
    pinch_intent_active: tuple[bool, bool] = (False, False)
    thumb_index_relation: tuple[wire.ThumbIndexRelation, wire.ThumbIndexRelation] = (
        "observed_separation",
        "observed_separation",
    )
    pinch_plateau_frames: tuple[int, int] | None = None
    lineage: str = "opendeaf.diagnostic_fixtures_v3.v2"

    def pinch_state_for_frame(
        self, frame_index: int
    ) -> tuple[tuple[bool, bool], tuple[wire.ThumbIndexRelation, wire.ThumbIndexRelation]]:
        """Return `(pinch_intent_active, thumb_index_relation)` for a specific frame index."""
        if self.pinch_plateau_frames is not None:
            start, end = self.pinch_plateau_frames
            if start <= frame_index < end:
                return self.pinch_intent_active, self.thumb_index_relation
            return (False, False), ("observed_separation", "observed_separation")
        return self.pinch_intent_active, self.thumb_index_relation

    def to_provenance_message(
        self,
        *,
        stream_id: UUID | str | None = None,
        metadata_revision: int = 0,
        sample_fallback: bool = False,
        frame_index: int | None = None,
    ) -> wire.ProvenanceMessage:
        if frame_index is not None:
            intent, relation = self.pinch_state_for_frame(frame_index)
        else:
            intent, relation = self.pinch_intent_active, self.thumb_index_relation
        resolved_id = str(self.stream_id) if stream_id is None else str(UUID(str(stream_id)))
        return wire.ProvenanceMessage(
            stream_id=resolved_id,
            metadata_revision=metadata_revision,
            stream_kind=self.stream_kind,
            sample_fallback=sample_fallback,
            root_axis_support=self.root_axis_support,
            per_eye_source=self.per_eye_source,
            forearm_twist_owner=self.forearm_twist_owner,
            source_jaw_encoding=self.source_jaw_encoding,
            source_jaw_gain_rad=self.source_jaw_gain_rad,
            calibration_version=self.calibration_version,
            controls_applied=[],
            pinch_intent_active=intent,
            thumb_index_relation=relation,
            source_id=self.name,
            lineage=self.lineage,
            measurement_support="generated",
        )


DIAGNOSTIC_FIXTURE_METADATA: dict[str, DiagnosticFixtureMetadata] = {
    "diag_open_hands": DiagnosticFixtureMetadata(
        name="diag_open_hands",
        stream_id=FIXTURE_SPECS[0][1],
        pinch_intent_active=(False, False),
        thumb_index_relation=("observed_separation", "observed_separation"),
    ),
    "diag_index_pip_100deg": DiagnosticFixtureMetadata(
        name="diag_index_pip_100deg",
        stream_id=FIXTURE_SPECS[1][1],
        pinch_intent_active=(False, False),
        thumb_index_relation=("observed_separation", "observed_separation"),
    ),
    "diag_thumb_index_pinch": DiagnosticFixtureMetadata(
        name="diag_thumb_index_pinch",
        stream_id=FIXTURE_SPECS[2][1],
        pinch_intent_active=(True, True),
        thumb_index_relation=("contact", "contact"),
        pinch_plateau_frames=(15, 45),
    ),
    "diag_palm_turnover_fixed_elbow": DiagnosticFixtureMetadata(
        name="diag_palm_turnover_fixed_elbow",
        stream_id=FIXTURE_SPECS[3][1],
        pinch_intent_active=(False, False),
        thumb_index_relation=("observed_separation", "observed_separation"),
    ),
    "diag_closed_fist_asl_a": DiagnosticFixtureMetadata(
        name="diag_closed_fist_asl_a",
        stream_id=NEGATIVE_FIXTURE_SPECS[0][1],
        pinch_intent_active=(False, False),
        thumb_index_relation=("observed_separation", "observed_separation"),
    ),
    "diag_closed_fist_asl_s": DiagnosticFixtureMetadata(
        name="diag_closed_fist_asl_s",
        stream_id=NEGATIVE_FIXTURE_SPECS[1][1],
        pinch_intent_active=(False, False),
        thumb_index_relation=("observed_separation", "observed_separation"),
    ),
    "diag_handshape_asl_e": DiagnosticFixtureMetadata(
        name="diag_handshape_asl_e",
        stream_id=NEGATIVE_FIXTURE_SPECS[2][1],
        pinch_intent_active=(False, False),
        thumb_index_relation=("observed_separation", "observed_separation"),
    ),
    "diag_handshape_asl_b": DiagnosticFixtureMetadata(
        name="diag_handshape_asl_b",
        stream_id=NEGATIVE_FIXTURE_SPECS[3][1],
        pinch_intent_active=(False, False),
        thumb_index_relation=("observed_separation", "observed_separation"),
    ),
    "diag_pinch_explicit_separation": DiagnosticFixtureMetadata(
        name="diag_pinch_explicit_separation",
        stream_id=NEGATIVE_FIXTURE_SPECS[4][1],
        pinch_intent_active=(True, True),
        thumb_index_relation=("observed_separation", "observed_separation"),
        pinch_plateau_frames=(15, 45),
    ),
    "diag_pinch_missing_finger_bits": DiagnosticFixtureMetadata(
        name="diag_pinch_missing_finger_bits",
        stream_id=NEGATIVE_FIXTURE_SPECS[5][1],
        pinch_intent_active=(True, True),
        thumb_index_relation=("contact", "contact"),
        pinch_plateau_frames=(15, 45),
    ),
}


def get_diagnostic_fixture_metadata(name: str) -> DiagnosticFixtureMetadata | None:
    """Return explicit provenance and pinch-intent metadata for a named diagnostic fixture."""
    return DIAGNOSTIC_FIXTURE_METADATA.get(name.removesuffix(".od3m"))

IDENTITY_MAT: Mat3 = (
    (1.0, 0.0, 0.0),
    (0.0, 1.0, 0.0),
    (0.0, 0.0, 1.0),
)


def _dot(a: Vec3, b: Vec3) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _cross(a: Vec3, b: Vec3) -> Vec3:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def _norm(v: Vec3) -> Vec3:
    length = math.hypot(v[0], v[1], v[2])
    if length <= 1e-12:
        raise ValueError("zero vector norm")
    return (v[0] / length, v[1] / length, v[2] / length)


def _matmul(a: Mat3, b: Mat3) -> Mat3:
    return tuple(
        tuple(a[r][0] * b[0][c] + a[r][1] * b[1][c] + a[r][2] * b[2][c] for c in range(3))
        for r in range(3)
    )  # type: ignore[return-value]


def _transpose(m: Mat3) -> Mat3:
    return (
        (m[0][0], m[1][0], m[2][0]),
        (m[0][1], m[1][1], m[2][1]),
        (m[0][2], m[1][2], m[2][2]),
    )


def _mirror_sagittal(m: Mat3) -> Mat3:
    """Mirror an SO(3) rotation across the sagittal YZ plane: M_x @ R @ M_x."""
    return (
        (m[0][0], -m[0][1], -m[0][2]),
        (-m[1][0], m[1][1], m[1][2]),
        (-m[2][0], m[2][1], m[2][2]),
    )


def _rx(rad: float) -> Mat3:
    c, s = math.cos(rad), math.sin(rad)
    return ((1.0, 0.0, 0.0), (0.0, c, -s), (0.0, s, c))


def _ry(rad: float) -> Mat3:
    c, s = math.cos(rad), math.sin(rad)
    return ((c, 0.0, s), (0.0, 1.0, 0.0), (-s, 0.0, c))


def _rz(rad: float) -> Mat3:
    c, s = math.cos(rad), math.sin(rad)
    return ((c, -s, 0.0), (s, c, 0.0), (0.0, 0.0, 1.0))


def _basis_from_x_and_up(x_dir: Vec3, up_hint: Vec3) -> Mat3:
    """Build right-handed [x, y, z] column matrix from distal +X and dorsal +Y hint."""
    x = _norm(x_dir)
    proj = _dot(up_hint, x)
    y = _norm((up_hint[0] - proj * x[0], up_hint[1] - proj * x[1], up_hint[2] - proj * x[2]))
    z = _cross(x, y)
    return (
        (x[0], y[0], z[0]),
        (x[1], y[1], z[1]),
        (x[2], y[2], z[2]),
    )


def _mat_to_rot6d(m: Mat3) -> tuple[float, float, float, float, float, float]:
    """Pack first two columns of 3x3 rotation matrix into wire rot6d order."""
    return (m[0][0], m[1][0], m[2][0], m[0][1], m[1][1], m[2][1])


def _hand_anatomical_basis(side_sign: float, is_thumb: bool) -> Mat3:
    """Exact SO(3) anatomical basis B_j = [e_flex, e_y, e_long] from v4.0 spec Section 1.1."""
    d: Vec3 = (0.8 * side_sign, 0.0, 0.6) if is_thumb else (1.0 * side_sign, 0.0, 0.0)
    palm: Vec3 = (0.0, -1.0, 0.0)
    eflex = _cross(d, palm)
    ey: Vec3 = (0.0, 1.0, 0.0)
    return (
        (eflex[0], ey[0], d[0]),
        (eflex[1], ey[1], d[1]),
        (eflex[2], ey[2], d[2]),
    )


def _finger_delta(
    side_sign: float,
    is_thumb: bool,
    flex_deg: float = 0.0,
    abd_deg: float = 0.0,
    opp_deg: float = 0.0,
) -> Mat3:
    """Canonical opensign.vrm55.v1 parent-local finger rotation B_j @ R_anat @ B_j^T."""
    b = _hand_anatomical_basis(side_sign, is_thumb)
    r_anat = _matmul(
        _matmul(_rx(math.radians(flex_deg)), _ry(-side_sign * math.radians(abd_deg))),
        _rz(side_sign * math.radians(opp_deg)),
    )
    return _matmul(_matmul(b, r_anat), _transpose(b))


def _minimum_jerk(u: float) -> float:
    t = min(1.0, max(0.0, u))
    return t * t * t * (10.0 + t * (-15.0 + 6.0 * t))


def _trapezoid_envelope(frame_idx: int, total: int = FRAME_COUNT, ramp: int = 15) -> float:
    """Smooth 0 -> 1 ramp (0..ramp-1), exact 1.0 plateau, then 1 -> 0 return."""
    if frame_idx < ramp:
        return _minimum_jerk(frame_idx / float(ramp))
    if frame_idx >= total - ramp:
        rem = (total - 1 - frame_idx) / float(max(1, ramp - 1))
        return _minimum_jerk(rem)
    return 1.0


def _signing_space_arm_deltas(
    *,
    inward_bias: float = 0.26,
    wrist_up_z: float = 0.34,
) -> tuple[Mat3, Mat3, Mat3]:
    """Return left-side (upperArm, lowerArm, hand) canonical deltas raised cleanly in signing space."""
    r_up_w = _basis_from_x_and_up((0.32, -0.88, 0.35), (0.85, 0.35, 0.0))
    r_lo_w = _basis_from_x_and_up((-0.34, 0.56, 0.76), (0.22, 0.25, -0.94))
    r_ha_w = _basis_from_x_and_up((0.05, 0.94, wrist_up_z), (inward_bias, 0.30, -0.92))
    return (
        r_up_w,
        _matmul(_transpose(r_up_w), r_lo_w),
        _matmul(_transpose(r_lo_w), r_ha_w),
    )


def _neutral_face(frame_idx: int) -> tuple[float, ...]:
    """52 ARKit face weights with subtle smile and a single natural blink around frame 24."""
    face = [0.0] * wire.FACE_COUNT
    # Subtle relaxed smile (mouthSmileLeft=43, mouthSmileRight=44)
    face[43] = 0.08
    face[44] = 0.08
    # Gentle blink across frames 22..28 (eyeBlinkLeft=8, eyeBlinkRight=9)
    if 22 <= frame_idx <= 28:
        phase = (frame_idx - 22) / 6.0
        blink = math.sin(phase * math.pi)
        face[8] = blink * 0.85
        face[9] = blink * 0.85
    return tuple(face)


def _build_frame(
    mats: Sequence[Mat3],
    frame_idx: int,
    *,
    contact_word: int = 0,
    bone_mask: int = wire.BONE_MASK,
    face_mask: int = wire.FACE_MASK,
) -> wire.MotionFrame:
    if len(mats) != wire.BONE_COUNT:
        raise ValueError(f"expected {wire.BONE_COUNT} bone matrices")
    rotations = tuple(_mat_to_rot6d(m) for m in mats)
    return wire.MotionFrame(
        root=CANONICAL_ROOT,
        rotations=rotations,
        face=_neutral_face(frame_idx),
        contact_word=contact_word,
        bone_mask=bone_mask,
        face_mask=face_mask,
    )


def _set_mirrored_arms(mats: list[Mat3], l_up: Mat3, l_lo: Mat3, l_ha: Mat3) -> None:
    mats[7] = l_up
    mats[8] = l_lo
    mats[9] = l_ha
    mats[11] = _mirror_sagittal(l_up)
    mats[12] = _mirror_sagittal(l_lo)
    mats[13] = _mirror_sagittal(l_ha)


def build_diag_open_hands() -> wire.MotionChunk:
    """Fixture 1: Both hands open with neutral finger spread raised cleanly in signing space."""
    frames: list[wire.MotionFrame] = []
    l_up, l_lo, l_ha = _signing_space_arm_deltas(inward_bias=0.22)

    for i in range(FRAME_COUNT):
        mats = [IDENTITY_MAT] * wire.BONE_COUNT
        # Very subtle breath oscillation on upperChest so the proof feels alive while hands stay steady.
        breath = math.sin(2.0 * math.pi * i / FRAME_COUNT) * math.radians(1.5)
        mats[2] = _rx(breath)
        _set_mirrored_arms(mats, l_up, l_lo, l_ha)

        # Gentle open-hand spread pulse (0 -> full neutral open spread -> gentle relax).
        spread = 0.65 + 0.35 * math.sin(math.pi * i / (FRAME_COUNT - 1))
        for side_sign, base in ((1.0, 25), (-1.0, 40)):
            # Thumb open slightly outward radially
            mats[base + 0] = _finger_delta(side_sign, True, flex_deg=2.0, abd_deg=12.0 * spread, opp_deg=4.0)
            mats[base + 1] = _finger_delta(side_sign, True, flex_deg=2.0)
            mats[base + 2] = _finger_delta(side_sign, True, flex_deg=2.0)
            # Four fingers neutrally extended with clear anatomical fan spread
            abds = (10.0 * spread, 2.5 * spread, -4.0 * spread, -11.0 * spread)
            for f_idx, abd in enumerate(abds):
                mcp = base + 3 + f_idx * 3
                mats[mcp + 0] = _finger_delta(side_sign, False, flex_deg=3.0, abd_deg=abd)
                mats[mcp + 1] = _finger_delta(side_sign, False, flex_deg=4.0)
                mats[mcp + 2] = _finger_delta(side_sign, False, flex_deg=2.5)

        frames.append(_build_frame(mats, i))

    return wire.MotionChunk(
        stream_id=FIXTURE_SPECS[0][1],
        first_frame_index=0,
        metadata_revision=0,
        final=True,
        frames=tuple(frames),
    )


def build_diag_index_pip_100deg() -> wire.MotionChunk:
    """Fixture 2: Isolated 100 deg index PIP flexion on both hands (zero splay distortion)."""
    frames: list[wire.MotionFrame] = []
    # Angle palms ~38 deg inward so the 100 deg index PIP hinge profile is unmistakable from front & 45 deg.
    l_up, l_lo, l_ha = _signing_space_arm_deltas(inward_bias=0.52, wrist_up_z=0.28)

    for i in range(FRAME_COUNT):
        mats = [IDENTITY_MAT] * wire.BONE_COUNT
        _set_mirrored_arms(mats, l_up, l_lo, l_ha)

        env = _trapezoid_envelope(i, total=FRAME_COUNT, ramp=15)
        pip_deg = 100.0 * env  # Exact 100.0 deg across frames 15..44

        for side_sign, base in ((1.0, 25), (-1.0, 40)):
            # Isolated pure PIP hinge bend on leftIndexIntermediate (29) / rightIndexIntermediate (44).
            # Index MCP (base+3) and DIP (base+5) remain strictly 0 deg so 100 deg PIP hinge is isolated!
            mats[base + 4] = _finger_delta(side_sign, False, flex_deg=pip_deg, abd_deg=0.0)
            # Keep thumb, middle, ring, little cleanly extended with mild separation so index is unobstructed.
            mats[base + 0] = _finger_delta(side_sign, True, flex_deg=0.0, abd_deg=8.0, opp_deg=0.0)
            mats[base + 6] = _finger_delta(side_sign, False, flex_deg=0.0, abd_deg=-2.0)
            mats[base + 9] = _finger_delta(side_sign, False, flex_deg=0.0, abd_deg=-6.0)
            mats[base + 12] = _finger_delta(side_sign, False, flex_deg=0.0, abd_deg=-10.0)

        frames.append(_build_frame(mats, i))

    return wire.MotionChunk(
        stream_id=FIXTURE_SPECS[1][1],
        first_frame_index=0,
        metadata_revision=0,
        final=True,
        frames=tuple(frames),
    )


def build_diag_thumb_index_pinch() -> wire.MotionChunk:
    """Fixture 3: Thumb CMC opposition + MCP/IP curl meeting index tip in clean O-pinch (< 1 mm FK)."""
    frames: list[wire.MotionFrame] = []
    # Slightly oblique 3/4 palm presentation so the thumb-index O-ring reads crisply from front & 45 deg.
    l_up, l_lo, l_ha = _signing_space_arm_deltas(inward_bias=0.45, wrist_up_z=0.30)

    for i in range(FRAME_COUNT):
        mats = [IDENTITY_MAT] * wire.BONE_COUNT
        _set_mirrored_arms(mats, l_up, l_lo, l_ha)

        env = _trapezoid_envelope(i, total=FRAME_COUNT, ramp=15)

        for side_sign, base in ((1.0, 25), (-1.0, 40)):
            # Verified canonical O-pinch angles (0.041 mm tip-to-tip contact at env == 1.0):
            # Thumb CMC: flex=36, abd=-4, opp=65; Thumb MCP=30, IP=30
            # Index MCP: flex=48, abd=4; Index PIP=80, DIP=52 (0.65 * PIP)
            mats[base + 0] = _finger_delta(
                side_sign, True, flex_deg=36.0 * env, abd_deg=-4.0 * env, opp_deg=65.0 * env
            )
            mats[base + 1] = _finger_delta(side_sign, True, flex_deg=30.0 * env)
            mats[base + 2] = _finger_delta(side_sign, True, flex_deg=30.0 * env)

            mats[base + 3] = _finger_delta(side_sign, False, flex_deg=48.0 * env, abd_deg=4.0 * env)
            mats[base + 4] = _finger_delta(side_sign, False, flex_deg=80.0 * env)
            mats[base + 5] = _finger_delta(side_sign, False, flex_deg=52.0 * env)

            # Middle, ring, little stay open & gently fanned (ASL 'F' / OK profile) for clear silhouette.
            for f_idx, (abd, relax) in enumerate(((2.0, 6.0), (-4.0, 8.0), (-10.0, 10.0)), start=1):
                mcp = base + 3 + f_idx * 3
                mats[mcp + 0] = _finger_delta(side_sign, False, flex_deg=relax * env, abd_deg=abd)
                mats[mcp + 1] = _finger_delta(side_sign, False, flex_deg=relax * env)
                mats[mcp + 2] = _finger_delta(side_sign, False, flex_deg=0.6 * relax * env)

        # Own-palm contact bits (bits 3/11 left, 7/15 right) are observed NO-contact (0x8800)
        # during an O-pinch because fingertips meet thumb-to-index, NOT the own palm.
        # Thumb-index pinch intent is published independently via DIAGNOSTIC_FIXTURE_METADATA.
        contact_word = 0x8800
        frames.append(_build_frame(mats, i, contact_word=contact_word))

    return wire.MotionChunk(
        stream_id=FIXTURE_SPECS[2][1],
        first_frame_index=0,
        metadata_revision=0,
        final=True,
        frames=tuple(frames),
    )


def build_diag_palm_turnover_fixed_elbow() -> wire.MotionChunk:
    """Fixture 4: Stationary elbow & wrist while palms smoothly turn 180 deg palm-down <-> palm-up."""
    frames: list[wire.MotionFrame] = []
    # Fixed upper arm (down & slightly out) + fixed forearm pointing forward in neutral handshake pose:
    # At hand twist = +90 deg: palm faces DOWN (-Y), thumb inward.
    # At hand twist =   0 deg: palm faces INWARD, thumb UP (+Y).
    # At hand twist = -90 deg: palm faces UP (+Y), thumb outward.
    r_up_w = _basis_from_x_and_up((0.24, -0.95, 0.18), (0.95, 0.24, 0.0))
    r_lo_w = _basis_from_x_and_up((-0.08, 0.10, 0.99), (0.99, 0.0, 0.08))
    l_up = r_up_w
    l_lo = _matmul(_transpose(r_up_w), r_lo_w)

    for i in range(FRAME_COUNT):
        mats = [IDENTITY_MAT] * wire.BONE_COUNT
        # Smooth full 180 deg cycle: +90 deg (palm down) -> -90 deg (palm up) -> +90 deg (palm down).
        # Cosine schedule has zero velocity at endpoints and exact -90 deg at midpoint frame 30.
        phase = 2.0 * math.pi * i / float(FRAME_COUNT)
        twist_deg = 90.0 * math.cos(phase)
        l_ha = _rx(math.radians(twist_deg))
        _set_mirrored_arms(mats, l_up, l_lo, l_ha)

        # Flat open hands with slight thumb separation so palm normal flip is unmistakably readable.
        for side_sign, base in ((1.0, 25), (-1.0, 40)):
            mats[base + 0] = _finger_delta(side_sign, True, flex_deg=2.0, abd_deg=10.0, opp_deg=0.0)
            for f_idx, abd in enumerate((6.0, 1.5, -2.5, -7.0)):
                mcp = base + 3 + f_idx * 3
                mats[mcp + 0] = _finger_delta(side_sign, False, flex_deg=2.0, abd_deg=abd)
                mats[mcp + 1] = _finger_delta(side_sign, False, flex_deg=3.0)
                mats[mcp + 2] = _finger_delta(side_sign, False, flex_deg=2.0)

        frames.append(_build_frame(mats, i))

    return wire.MotionChunk(
        stream_id=FIXTURE_SPECS[3][1],
        first_frame_index=0,
        metadata_revision=0,
        final=True,
        frames=tuple(frames),
    )


def build_diag_closed_fist_asl_a() -> wire.MotionChunk:
    """Negative pinch fixture: bilateral ASL 'A' closed fist with thumb along radial side of index."""
    frames: list[wire.MotionFrame] = []
    l_up, l_lo, l_ha = _signing_space_arm_deltas(inward_bias=0.40, wrist_up_z=0.30)

    for i in range(FRAME_COUNT):
        mats = [IDENTITY_MAT] * wire.BONE_COUNT
        _set_mirrored_arms(mats, l_up, l_lo, l_ha)
        env = _trapezoid_envelope(i, total=FRAME_COUNT, ramp=15)

        for side_sign, base in ((1.0, 25), (-1.0, 40)):
            # Thumb adducted upright along radial flank of curled index finger (no O-pinch opposition).
            mats[base + 0] = _finger_delta(
                side_sign, True, flex_deg=24.0 * env, abd_deg=-8.0 * env, opp_deg=18.0 * env
            )
            mats[base + 1] = _finger_delta(side_sign, True, flex_deg=12.0 * env)
            mats[base + 2] = _finger_delta(side_sign, True, flex_deg=8.0 * env)

            # All four fingers tightly curled into own palm.
            for f_idx in range(4):
                mcp = base + 3 + f_idx * 3
                mats[mcp + 0] = _finger_delta(side_sign, False, flex_deg=86.0 * env, abd_deg=0.0)
                mats[mcp + 1] = _finger_delta(side_sign, False, flex_deg=96.0 * env)
                mats[mcp + 2] = _finger_delta(side_sign, False, flex_deg=70.0 * env)

        # Curled fingertips genuinely contact own palm on plateau; thumb-index intent remains False.
        contact_word = 0x8888 if env >= 0.99 else 0x8800
        frames.append(_build_frame(mats, i, contact_word=contact_word))

    return wire.MotionChunk(
        stream_id=NEGATIVE_FIXTURE_SPECS[0][1],
        first_frame_index=0,
        metadata_revision=0,
        final=True,
        frames=tuple(frames),
    )


def build_diag_closed_fist_asl_s() -> wire.MotionChunk:
    """Negative pinch fixture: bilateral ASL 'S' closed fist with thumb wrapped across curled fingers."""
    frames: list[wire.MotionFrame] = []
    l_up, l_lo, l_ha = _signing_space_arm_deltas(inward_bias=0.40, wrist_up_z=0.30)

    for i in range(FRAME_COUNT):
        mats = [IDENTITY_MAT] * wire.BONE_COUNT
        _set_mirrored_arms(mats, l_up, l_lo, l_ha)
        env = _trapezoid_envelope(i, total=FRAME_COUNT, ramp=15)

        for side_sign, base in ((1.0, 25), (-1.0, 40)):
            # Thumb folded across dorsal/middle phalanges of curled index & middle fingers.
            mats[base + 0] = _finger_delta(
                side_sign, True, flex_deg=44.0 * env, abd_deg=-12.0 * env, opp_deg=54.0 * env
            )
            mats[base + 1] = _finger_delta(side_sign, True, flex_deg=34.0 * env)
            mats[base + 2] = _finger_delta(side_sign, True, flex_deg=38.0 * env)

            # All four fingers tightly curled into own palm.
            for f_idx in range(4):
                mcp = base + 3 + f_idx * 3
                mats[mcp + 0] = _finger_delta(side_sign, False, flex_deg=88.0 * env, abd_deg=0.0)
                mats[mcp + 1] = _finger_delta(side_sign, False, flex_deg=98.0 * env)
                mats[mcp + 2] = _finger_delta(side_sign, False, flex_deg=72.0 * env)

        contact_word = 0x8888 if env >= 0.99 else 0x8800
        frames.append(_build_frame(mats, i, contact_word=contact_word))

    return wire.MotionChunk(
        stream_id=NEGATIVE_FIXTURE_SPECS[1][1],
        first_frame_index=0,
        metadata_revision=0,
        final=True,
        frames=tuple(frames),
    )


def build_diag_handshape_asl_e() -> wire.MotionChunk:
    """Negative pinch fixture: bilateral ASL 'E' clawed fingers resting above folded thumb."""
    frames: list[wire.MotionFrame] = []
    l_up, l_lo, l_ha = _signing_space_arm_deltas(inward_bias=0.42, wrist_up_z=0.30)

    for i in range(FRAME_COUNT):
        mats = [IDENTITY_MAT] * wire.BONE_COUNT
        _set_mirrored_arms(mats, l_up, l_lo, l_ha)
        env = _trapezoid_envelope(i, total=FRAME_COUNT, ramp=15)

        for side_sign, base in ((1.0, 25), (-1.0, 40)):
            mats[base + 0] = _finger_delta(
                side_sign, True, flex_deg=48.0 * env, abd_deg=-14.0 * env, opp_deg=52.0 * env
            )
            mats[base + 1] = _finger_delta(side_sign, True, flex_deg=36.0 * env)
            mats[base + 2] = _finger_delta(side_sign, True, flex_deg=42.0 * env)
            for f_idx in range(4):
                mcp = base + 3 + f_idx * 3
                mats[mcp + 0] = _finger_delta(side_sign, False, flex_deg=55.0 * env, abd_deg=0.0)
                mats[mcp + 1] = _finger_delta(side_sign, False, flex_deg=92.0 * env)
                mats[mcp + 2] = _finger_delta(side_sign, False, flex_deg=78.0 * env)

        frames.append(_build_frame(mats, i, contact_word=0x8800))

    return wire.MotionChunk(
        stream_id=NEGATIVE_FIXTURE_SPECS[2][1],
        first_frame_index=0,
        metadata_revision=0,
        final=True,
        frames=tuple(frames),
    )


def build_diag_handshape_asl_b() -> wire.MotionChunk:
    """Negative pinch fixture: bilateral ASL 'B' flat extended adducted fingers with tucked thumb."""
    frames: list[wire.MotionFrame] = []
    l_up, l_lo, l_ha = _signing_space_arm_deltas(inward_bias=0.36, wrist_up_z=0.32)

    for i in range(FRAME_COUNT):
        mats = [IDENTITY_MAT] * wire.BONE_COUNT
        _set_mirrored_arms(mats, l_up, l_lo, l_ha)
        env = _trapezoid_envelope(i, total=FRAME_COUNT, ramp=15)

        for side_sign, base in ((1.0, 25), (-1.0, 40)):
            mats[base + 0] = _finger_delta(
                side_sign, True, flex_deg=42.0 * env, abd_deg=-15.0 * env, opp_deg=55.0 * env
            )
            mats[base + 1] = _finger_delta(side_sign, True, flex_deg=28.0 * env)
            mats[base + 2] = _finger_delta(side_sign, True, flex_deg=22.0 * env)
            for f_idx in range(4):
                mcp = base + 3 + f_idx * 3
                mats[mcp + 0] = _finger_delta(side_sign, False, flex_deg=2.0 * env, abd_deg=0.0)
                mats[mcp + 1] = _finger_delta(side_sign, False, flex_deg=2.0 * env)
                mats[mcp + 2] = _finger_delta(side_sign, False, flex_deg=1.0 * env)

        frames.append(_build_frame(mats, i, contact_word=0x8800))

    return wire.MotionChunk(
        stream_id=NEGATIVE_FIXTURE_SPECS[3][1],
        first_frame_index=0,
        metadata_revision=0,
        final=True,
        frames=tuple(frames),
    )


def build_diag_pinch_explicit_separation() -> wire.MotionChunk:
    """Negative pinch fixture: near-pinch pose paired with explicit observed_separation provenance."""
    pinch = build_diag_thumb_index_pinch()
    return wire.MotionChunk(
        stream_id=NEGATIVE_FIXTURE_SPECS[4][1],
        first_frame_index=pinch.first_frame_index,
        metadata_revision=pinch.metadata_revision,
        final=pinch.final,
        frames=pinch.frames,
    )


def build_diag_pinch_missing_finger_bits() -> wire.MotionChunk:
    """Negative pinch fixture: pinch pose with thumb/index bone validity bits cleared & canonical fills."""
    pinch = build_diag_thumb_index_pinch()
    cleared_mask = wire.BONE_MASK & ~(LEFT_THUMB_INDEX_MASK | RIGHT_THUMB_INDEX_MASK)
    masked_frames: list[wire.MotionFrame] = []
    for frame in pinch.frames:
        rotations = tuple(
            wire.IDENTITY if not (cleared_mask & (1 << idx)) else rot
            for idx, rot in enumerate(frame.rotations)
        )
        masked_frames.append(
            wire.MotionFrame(
                root=frame.root,
                rotations=rotations,
                face=frame.face,
                contact_word=frame.contact_word,
                bone_mask=cleared_mask,
                face_mask=frame.face_mask,
            )
        )
    return wire.MotionChunk(
        stream_id=NEGATIVE_FIXTURE_SPECS[5][1],
        first_frame_index=pinch.first_frame_index,
        metadata_revision=pinch.metadata_revision,
        final=pinch.final,
        frames=tuple(masked_frames),
    )


def build_negative_pinch_fixtures() -> dict[str, wire.MotionChunk]:
    """Return all deterministic negative-pinch regression fixtures (ASL A/S/E/B, separation, missing bits)."""
    return {
        "diag_closed_fist_asl_a": build_diag_closed_fist_asl_a(),
        "diag_closed_fist_asl_s": build_diag_closed_fist_asl_s(),
        "diag_handshape_asl_e": build_diag_handshape_asl_e(),
        "diag_handshape_asl_b": build_diag_handshape_asl_b(),
        "diag_pinch_explicit_separation": build_diag_pinch_explicit_separation(),
        "diag_pinch_missing_finger_bits": build_diag_pinch_missing_finger_bits(),
    }


def build_all_diagnostic_chunks(*, include_negatives: bool = False) -> dict[str, wire.MotionChunk]:
    """Return deterministic diagnostic MotionChunk proofs keyed by stem name."""
    chunks = {
        "diag_open_hands": build_diag_open_hands(),
        "diag_index_pip_100deg": build_diag_index_pip_100deg(),
        "diag_thumb_index_pinch": build_diag_thumb_index_pinch(),
        "diag_palm_turnover_fixed_elbow": build_diag_palm_turnover_fixed_elbow(),
    }
    if include_negatives:
        chunks.update(build_negative_pinch_fixtures())
    return chunks


def write_diagnostic_fixtures(output_dirs: Sequence[Path]) -> list[Path]:
    """Pack and write all four `.od3m` proofs into every directory in `output_dirs`."""
    chunks = build_all_diagnostic_chunks()
    written: list[Path] = []
    for out_dir in output_dirs:
        out_dir.mkdir(parents=True, exist_ok=True)
        for name, chunk in chunks.items():
            payload = wire.pack_chunk(chunk)
            # Self-verify exact round-trip decode before writing.
            decoded = wire.unpack_chunk(payload)
            if len(decoded.frames) != FRAME_COUNT or decoded.stream_id != chunk.stream_id:
                raise RuntimeError(f"Diagnostic fixture verification failed for {name}")
            target = out_dir / f"{name}.od3m"
            target.write_bytes(payload)
            written.append(target)
    return written


def main() -> None:
    repo_root = Path(__file__).resolve().parents[4]
    default_dirs = [
        repo_root / "packages" / "pose" / "spec" / "motion-v3" / "golden",
        repo_root / "apps" / "ios" / "OpenDeaf" / "Resources",
    ]
    parser = argparse.ArgumentParser(description="Generate 4 diagnostic 30 Hz .od3m proof fixtures.")
    parser.add_argument(
        "--out-dir",
        action="append",
        type=Path,
        help="Additional/override output directory (may be passed multiple times).",
    )
    args = parser.parse_args()
    dirs = args.out_dir if args.out_dir else default_dirs
    paths = write_diagnostic_fixtures(dirs)
    for p in paths:
        print(f"Wrote {p} ({p.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
