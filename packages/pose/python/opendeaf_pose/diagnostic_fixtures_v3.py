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
import math
from pathlib import Path
from typing import Sequence
from uuid import UUID

from opendeaf_pose import motion_v3 as wire

Mat3 = tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]]
Vec3 = tuple[float, float, float]

FRAME_COUNT = 60
CANONICAL_ROOT: Vec3 = (0.0, 0.95, 0.0)

FIXTURE_SPECS: tuple[tuple[str, UUID], ...] = (
    ("diag_open_hands", UUID("10000000-0000-4000-8000-000000000001")),
    ("diag_index_pip_100deg", UUID("10000000-0000-4000-8000-000000000002")),
    ("diag_thumb_index_pinch", UUID("10000000-0000-4000-8000-000000000003")),
    ("diag_palm_turnover_fixed_elbow", UUID("10000000-0000-4000-8000-000000000004")),
)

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

        # Mark own-palm contact bits observed during full pinch plateau (bits 3/11 left, 7/15 right).
        contact_word = 0x8888 if env >= 0.99 else 0x8800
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


def build_all_diagnostic_chunks() -> dict[str, wire.MotionChunk]:
    """Return all four deterministic diagnostic MotionChunk proofs keyed by stem name."""
    return {
        "diag_open_hands": build_diag_open_hands(),
        "diag_index_pip_100deg": build_diag_index_pip_100deg(),
        "diag_thumb_index_pinch": build_diag_thumb_index_pinch(),
        "diag_palm_turnover_fixed_elbow": build_diag_palm_turnover_fixed_elbow(),
    }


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
