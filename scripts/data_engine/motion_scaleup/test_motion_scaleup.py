"""Comprehensive Automated Test Suite for Track 4 HKSL 3D Motion Scale-Up Pipeline.

Verifies:
  1. LicenseFirewall(BuildMode.OPEN_WEIGHTS_COMMERCIAL) fail-closed blocking of CC-BY-NC,
     SMPL-X, MANO, WiLoR, share-alike, and unverified broadcast scrapes; allowlist of
     opendeaf.vrm55.v1, Meta MHR, NAVER Anny, VRM 1.0 + capture_protocol.yaml validation.
  2. Exact SO(3) Gram-Schmidt conversion, Lie exp/log, and velocity-continuous cubic
     ease-in/out SLERP geodesic blending continuity.
  3. Authentic HKSL Sze (2022) non-manual grammar profiles across NEGATED / NOT_YET /
     PROHIBITED / UNSPECIFIED / NOT_REQUIRED with ZERO Western ASL headshake default on
     pure manual negation.
  4. Spatial locus retargeting (L1/R1/L2/R2) & temporal speed warping (0.85x-1.15x).
  5. Zero NaN & 0.0 mm torso/head self-penetration invariant + active penetration rejection.
  6. OD3M + 128-D discourse_state + status_label compatibility with opendeaf_motion.
  7. Real 4,234-sign lexicon bank PoseQCGate acceptance & generated 250-clip pilot pack integrity.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
from pathlib import Path
import sys
import unittest

import numpy as np
from safetensors.torch import load_file
import torch

_TEST_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _TEST_DIR.parent.parent.parent
_OPENDEAF_MOTION_ROOT = _REPO_ROOT / "models" / "opendeaf-motion"
for _p in (str(_REPO_ROOT), str(_OPENDEAF_MOTION_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from scripts.data_engine.license_guard import BuildMode, LicenseTier, LicenseViolationError
from scripts.data_engine.pose_qc_gate import PoseClipInput, PoseQCGate, QCDecision
from scripts.data_engine.motion_scaleup.source_catalog import (
    COMMERCIAL_SAFE_RIGS,
    MotionSourceRegistry,
    MotionSourceSpec,
    build_default_hksl_motion_catalog,
    is_commercial_safe_rig,
    load_capture_protocol,
    validate_capture_protocol,
)
from scripts.data_engine.motion_scaleup.hksl_motion_augmenter import (
    ARKIT_BROW_DOWN_L,
    ARKIT_BROW_DOWN_R,
    ARKIT_BROW_INNER_UP,
    ARKIT_EYE_SQUINT_L,
    ARKIT_EYE_SQUINT_R,
    ARKIT_EYE_WIDE_L,
    ARKIT_EYE_WIDE_R,
    HEAD_IDX,
    HKSL_SZE2022_NMM_PROFILES,
    IDENTITY_ROT6D,
    LEFT_HAND_IDX,
    LEFT_UPPER_ARM_IDX,
    NUM_BONES,
    NUM_FACE_CHANNELS,
    RIGHT_HAND_IDX,
    RIGHT_UPPER_ARM_IDX,
    STATUS_TAGS,
    SelfPenetrationError,
    SignSegment,
    apply_hksl_nmm_conditioning,
    apply_spatial_locus_retargeting,
    compute_self_penetration_mm,
    encode_discourse_state_128d,
    forward_kinematics,
    matrix_to_rot6d,
    normalize_locus,
    prepare_sign_clip,
    resolve_transition_penetration,
    rot6d_to_matrix,
    so3_exp,
    so3_geodesic_angle_deg,
    so3_log,
    so3_slerp,
    stitch_sign_sequence,
    synthesize_compositional_clip,
    temporal_speed_warp,
)
from scripts.data_engine.motion_scaleup.run_scaleup_audit import (
    DEFAULT_LEXICON_PATH,
    DEFAULT_OUTPUT_DIR,
    DEFAULT_VAE_DIR,
)

DEFAULT_HK_YAML = _REPO_ROOT / "scripts/data_engine/configs/hk_hksl.yaml"


def _make_neutral_segment(
    gloss: str,
    num_frames: int = 24,
    *,
    arm_pitch_rad: float = 0.0,
    arm_yaw_rad: float = 0.0,
    wrist_roll_rad: float = 0.0,
) -> SignSegment:
    """Create a clean, collision-free VRM55 test segment with arms comfortably forward/outward."""
    root = torch.zeros((num_frames, 3), dtype=torch.float32)
    ident = torch.tensor(IDENTITY_ROT6D, dtype=torch.float32).view(1, 1, 6).expand(num_frames, NUM_BONES, 6).clone()
    phase = torch.linspace(0.0, 1.0, num_frames)
    bell = torch.sin(math.pi * phase)

    # Gently raise arms forward away from torso (0.0 mm penetration)
    l_axis = torch.zeros((num_frames, 3))
    l_axis[:, 1] = -0.35 - 0.15 * bell + arm_yaw_rad
    l_axis[:, 2] = -0.25 + arm_pitch_rad
    r_axis = torch.zeros((num_frames, 3))
    r_axis[:, 1] = 0.35 + 0.15 * bell - arm_yaw_rad
    r_axis[:, 2] = 0.25 - arm_pitch_rad
    ident[:, LEFT_UPPER_ARM_IDX] = matrix_to_rot6d(so3_exp(l_axis))
    ident[:, RIGHT_UPPER_ARM_IDX] = matrix_to_rot6d(so3_exp(r_axis))

    if abs(wrist_roll_rad) > 1e-6:
        w_axis = torch.zeros((num_frames, 3))
        w_axis[:, 0] = wrist_roll_rad * bell
        ident[:, RIGHT_HAND_IDX] = matrix_to_rot6d(so3_exp(w_axis))

    face = torch.zeros((num_frames, NUM_FACE_CHANNELS), dtype=torch.float32)
    return SignSegment(gloss=gloss, root_xyz=root, rot6d=ident, face_weights=face, clip_id=f"test_{gloss}")


class TestSourceCatalogAndProtocol(unittest.TestCase):
    """Tests commercial-safe Tier-A LicenseFirewall enforcement & capture_protocol.yaml."""

    def test_commercial_firewall_blocks_nc_rigs_and_scrapes(self) -> None:
        registry = build_default_hksl_motion_catalog(build_mode=BuildMode.OPEN_WEIGHTS_COMMERCIAL)
        audit = registry.audit_catalog(build_mode=BuildMode.OPEN_WEIGHTS_COMMERCIAL, raise_on_violation=False)

        blocked_ids = set(audit["blocked_ids"])
        allowed_ids = set(audit["allowed_ids"])

        # Must block CC-BY-NC, academic-only, share-alike, SMPL-X, MANO, WiLoR, and broadcast scrapes
        for must_block in (
            "signverse_2m_ccbync",
            "tvb_hksl_news_research",
            "cuhk_slco_hksl_nc",
            "smplx_lifted_sign_corpus_blocked",
            "mano_hand_pose_corpus_blocked",
            "wilor_lifted_hands_blocked",
            "unverified_tv_broadcast_scrape",
            "wikimedia_commons_hksl_ccbysa",
            "hkslbta_hksl_bible_pending",
            "hksar_isd_sign_news_pending",
            "rthk_hksl_programs_pending",
            "hksfd_sign_direct_pending",
            "hksl_from_deaf_star_pending",
            "sign_aip_multiview_hksl_pending",
            "macau_ias_macslbank_pending",
        ):
            self.assertIn(must_block, blocked_ids, f"Expected {must_block} to be blocked in commercial mode")
            with self.assertRaises(LicenseViolationError):
                registry.check_source(registry.get(must_block), build_mode=BuildMode.OPEN_WEIGHTS_COMMERCIAL, raise_on_violation=True)

        # Must allow all commercial-safe Tier-A sources across the 4 approved rigs
        for must_allow in (
            "opendeaf_hksl_studio_ccby4_v1",
            "opendeaf_hksl_community_cc0_v1",
            "opendeaf_hksl_mhr_civic_numerals_v1",
            "opendeaf_hksl_anny_handshape_v1",
            "opendeaf_vrm1_retarget_calibration_cc0",
            "popsign_asl_transfer_vrm55",
            "global_signbank_lexical_metadata",
        ):
            self.assertIn(must_allow, allowed_ids, f"Expected Tier-A source {must_allow} to be allowed")

        # Every allowed pose-mesh source MUST use an allowlisted commercial rig
        for src in registry.get_commercial_safe_sources():
            if src.contains_pose_mesh:
                self.assertTrue(is_commercial_safe_rig(src.rig_backend), f"Unsafe rig {src.rig_backend}")

    def test_fail_closed_unknown_rig_and_unconsented_capture(self) -> None:
        registry = MotionSourceRegistry(build_mode=BuildMode.OPEN_WEIGHTS_COMMERCIAL)
        unknown_rig = MotionSourceSpec(
            dataset_id="unknown_mesh_rig_claim",
            name="Unknown Proprietary Mesh",
            license_spdx="CC-BY-4.0",
            declared_tier=LicenseTier.A,
            source_url="https://example.org/unknown-rig",
            attribution="Example Attribution",
            contains_pose_mesh=True,
            rig_backend="PROPRIETARY-RIG-V2",
            consent_verified=True,
        )
        with self.assertRaises(LicenseViolationError):
            registry.check_source(unknown_rig, raise_on_violation=True)

        unconsented = MotionSourceSpec(
            dataset_id="unconsented_studio_capture",
            name="Studio Capture Without Consent",
            license_spdx="CC-BY-4.0",
            declared_tier=LicenseTier.A,
            source_url="https://example.org/no-consent",
            attribution="Example Studio",
            kind="hksl_studio_capture",
            contains_pose_mesh=True,
            rig_backend="opendeaf.vrm55.v1",
            consent_verified=False,
        )
        with self.assertRaises(LicenseViolationError):
            registry.check_source(unconsented, raise_on_violation=True)

        # Verify explicit rig helper allowlist vs blocklist
        for ok_rig in ("opendeaf.vrm55.v1", "Meta MHR", "NAVER Anny", "VRM 1.0"):
            self.assertTrue(is_commercial_safe_rig(ok_rig))
        for bad_rig in ("SMPL-X", "SMPL", "MANO", "WiLoR", "", None, "UnknownRig"):
            self.assertFalse(is_commercial_safe_rig(bad_rig))

    def test_capture_protocol_yaml_valid_and_fail_closed(self) -> None:
        spec = load_capture_protocol()
        summary = validate_capture_protocol(spec)
        self.assertTrue(summary["valid"])
        self.assertEqual(set(summary["allowed_commercial_rigs"]), {"opendeaf.vrm55.v1", "Meta MHR", "NAVER Anny", "VRM 1.0"})
        self.assertIn("SMPL-X", summary["forbidden_rigs_hard_block"])
        self.assertIn("MANO", summary["forbidden_rigs_hard_block"])
        self.assertIn("WILOR", summary["forbidden_rigs_hard_block"])

        # Corrupting penetration threshold must fail validation
        bad_spec = copy.deepcopy(spec)
        bad_spec["pose_extraction_and_lifting_qc"]["lifting_and_retargeting"]["kinematic_invariants"]["max_self_penetration_mm"] = 5.0
        with self.assertRaises(ValueError):
            validate_capture_protocol(bad_spec)


class TestSO3AndGeodesicStitching(unittest.TestCase):
    """Tests exact SO(3) Gram-Schmidt, Lie exp/log, and velocity-continuous SLERP blending."""

    def test_so3_gram_schmidt_and_lie_roundtrip(self) -> None:
        torch.manual_seed(42)
        # Random 6D vectors + deliberate collinear & zero edge cases
        r6 = torch.randn((128, 6), dtype=torch.float64)
        r6[0] = torch.zeros(6, dtype=torch.float64)
        r6[1] = torch.tensor([1.0, 2.0, 3.0, 2.0, 4.0, 6.0], dtype=torch.float64)  # exactly collinear

        R = rot6d_to_matrix(r6)
        eye = torch.eye(3, dtype=torch.float64).expand_as(R)
        orth_err = (R.transpose(-1, -2) @ R - eye).abs().max().item()
        det_err = (torch.linalg.det(R) - 1.0).abs().max().item()
        self.assertLess(orth_err, 1e-12)
        self.assertLess(det_err, 1e-12)

        # Round-trip rot6d -> R -> rot6d -> R
        R2 = rot6d_to_matrix(matrix_to_rot6d(R))
        self.assertLess((R - R2).abs().max().item(), 1e-12)

        # Lie exp <-> log roundtrip across small, medium, and near-pi angles
        angles = torch.tensor([0.0, 1e-5, 0.25, 1.5, math.pi - 1e-3], dtype=torch.float64)
        axes = torch.tensor([[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0], [1, -2, 3]], dtype=torch.float64)
        axes = axes / axes.norm(dim=-1, keepdim=True)
        omegas = axes * angles[:, None]
        R_exp = so3_exp(omegas)
        w_log = so3_log(R_exp)
        self.assertLess((so3_exp(w_log) - R_exp).abs().max().item(), 1e-10)

        # Geodesic SLERP exact midpoint
        R_a = so3_exp(torch.tensor([[0.0, 0.0, 0.0]], dtype=torch.float64))
        R_b = so3_exp(torch.tensor([[0.0, math.radians(100.0), 0.0]], dtype=torch.float64))
        R_mid = so3_slerp(R_a, R_b, 0.5)
        deg_a = float(so3_geodesic_angle_deg(R_a, R_mid).item())
        deg_b = float(so3_geodesic_angle_deg(R_mid, R_b).item())
        self.assertAlmostEqual(deg_a, 50.0, places=3)
        self.assertAlmostEqual(deg_b, 50.0, places=3)

    def test_geodesic_cubic_ease_stitching_smoothness(self) -> None:
        # Two signs with large wrist/arm orientation jump (~95 deg)
        s1 = _make_neutral_segment("sign_a", 22, arm_pitch_rad=-0.25, arm_yaw_rad=-0.25, wrist_roll_rad=-0.8)
        s2 = _make_neutral_segment("sign_b", 22, arm_pitch_rad=0.35, arm_yaw_rad=0.35, wrist_roll_rad=0.9)
        root, rot6d, face, spans = stitch_sign_sequence([s1, s2], gap_frames=8, adaptive_gap=True)

        self.assertEqual(len(spans), 2)
        gap_start = spans[0].end_frame
        gap_end = spans[1].start_frame
        self.assertGreaterEqual(gap_end - gap_start, 8)

        # Verify PoseQCGate accepts the stitched sequence with smooth velocity & zero bone stretch
        qc = PoseQCGate.from_yaml(DEFAULT_HK_YAML)
        j = forward_kinematics(root, rot6d)
        rec = qc.evaluate(
            PoseClipInput(
                clip_id="stitched_smooth_test",
                width=1280,
                height=720,
                fps=30.0,
                joints_3d=j.numpy(),
                wrist_rotations=rot6d.numpy(),
            )
        )
        self.assertEqual(rec.decision, QCDecision.KEEP, f"Unexpected QC decision: {rec.reasons}")
        self.assertLessEqual(float(rec.metrics["wrist_max_step_m"]), 0.15)
        self.assertLessEqual(float(rec.metrics["wrist_max_gimbal_deg"]), 60.0)
        self.assertAlmostEqual(float(rec.metrics["bone_length_cv"]), 0.0, places=5)

        # Verify cubic ease-in/out velocity peaks in middle of gap and tapers gently at gap edges
        R_rarm = rot6d_to_matrix(rot6d[gap_start - 1 : gap_end + 1, RIGHT_UPPER_ARM_IDX])
        gap_ang = so3_geodesic_angle_deg(R_rarm[:-1], R_rarm[1:])
        mid = len(gap_ang) // 2
        self.assertGreater(float(gap_ang[mid]), float(gap_ang[0]))
        self.assertGreater(float(gap_ang[mid]), float(gap_ang[-1]))


class TestHKSLSze2022NonManuals(unittest.TestCase):
    """Tests authentic HKSL (Sze 2022) NMM profiles and strict NO-ASL-headshake guarantee."""

    def test_distinct_status_profiles_and_zero_asl_headshake(self) -> None:
        base = _make_neutral_segment("base", 40)
        outputs: dict[str, tuple[torch.Tensor, torch.Tensor, dict]] = {}
        for st in STATUS_TAGS:
            r_out, f_out, meta = apply_hksl_nmm_conditioning(base.rot6d, base.face_weights, status=st)
            outputs[st] = (r_out, f_out, meta)

            # Arm, wrist, and finger rotations must remain 100% untouched (contact-safe!)
            self.assertTrue(torch.allclose(r_out[:, 6:14], base.rot6d[:, 6:14], atol=1e-6))
            self.assertTrue(torch.allclose(r_out[:, 25:], base.rot6d[:, 25:], atol=1e-6))

            # CRITICAL Sze (2022) INVARIANT: ZERO Western ASL lateral headshake (Y-yaw delta == 0)!
            R_before = rot6d_to_matrix(base.rot6d[:, HEAD_IDX])
            R_after = rot6d_to_matrix(r_out[:, HEAD_IDX])
            delta_omega = so3_log(R_before.transpose(-1, -2) @ R_after)  # [T, 3] = (pitch_x, yaw_y, roll_z)
            max_yaw_rad = float(delta_omega[:, 1].abs().max().item())
            max_roll_rad = float(delta_omega[:, 2].abs().max().item())
            self.assertLess(max_yaw_rad, 1e-6, f"ASL lateral headshake leaked on status {st}: max_yaw={max_yaw_rad}")
            self.assertLess(max_roll_rad, 1e-6, f"Unexpected head roll on status {st}")
            self.assertFalse(meta["asl_headshake_injected"])
            self.assertEqual(HKSL_SZE2022_NMM_PROFILES[st].head_yaw_osc_rad, 0.0)

        # Verify linguistic distinctions:
        # 1. NEGATED: subtle backward tilt (< 0) + mild brow furrow
        _, f_neg, m_neg = outputs["NEGATED"]
        self.assertLess(m_neg["head_pitch_peak_rad"], -0.04)
        self.assertGreater(m_neg["brow_down_peak"], 0.15)

        # 2. NOT_YET: stronger brow furrow + stronger eye squint + deeper backward tilt than NEGATED
        _, f_ny, m_ny = outputs["NOT_YET"]
        self.assertGreater(m_ny["brow_down_peak"], m_neg["brow_down_peak"] + 0.08)
        self.assertGreater(m_ny["eye_squint_peak"], m_neg["eye_squint_peak"] + 0.10)
        self.assertLess(m_ny["head_pitch_peak_rad"], m_neg["head_pitch_peak_rad"] - 0.02)

        # 3. PROHIBITED: strong brow furrow + widened alert warning eyes + positive forward lean
        _, f_proh, m_proh = outputs["PROHIBITED"]
        self.assertGreater(m_proh["brow_down_peak"], 0.40)
        self.assertGreater(m_proh["eye_wide_peak"], 0.22)
        self.assertGreater(m_proh["head_pitch_peak_rad"], 0.03)

        # 4. UNSPECIFIED polar question: raised brows + widened eyes + ZERO brow furrow
        _, f_pol, m_pol = outputs["UNSPECIFIED"]
        self.assertGreater(m_pol["brow_up_peak"], 0.35)
        self.assertGreater(m_pol["eye_wide_peak"], 0.25)
        self.assertEqual(m_pol["brow_down_peak"], 0.0)

        # 5. All 6 statuses are pairwise distinct in ARKit-52 face trajectories
        for i, s_a in enumerate(STATUS_TAGS):
            for s_b in STATUS_TAGS[i + 1 :]:
                diff = float((outputs[s_a][1] - outputs[s_b][1]).abs().max().item())
                self.assertGreater(diff, 0.05, f"Statuses {s_a} and {s_b} are not sufficiently distinct")


class TestSpatialAndTemporalAugmentation(unittest.TestCase):
    """Tests L1/R1/L2/R2 spatial locus retargeting and 0.85x-1.15x SO(3) speed warping."""

    def test_spatial_loci_and_speed_warp(self) -> None:
        self.assertEqual(normalize_locus("L1"), "LOC_L")
        self.assertEqual(normalize_locus("R1"), "LOC_R")
        self.assertEqual(normalize_locus("L2"), "LOC_FAR_L")
        self.assertEqual(normalize_locus("R2"), "LOC_FAR_R")

        base = _make_neutral_segment("give", 36)
        r_l1 = apply_spatial_locus_retargeting(base.rot6d, role_shift_locus="L1", actor_locus="L1", recipient_locus="R1")
        r_r1 = apply_spatial_locus_retargeting(base.rot6d, role_shift_locus="R1", actor_locus="R1", recipient_locus="L1")

        # Opposite loci produce opposite-sign head yaw at clause midpoint
        mid = 18
        w_l1 = so3_log(rot6d_to_matrix(base.rot6d[mid, HEAD_IDX]).T @ rot6d_to_matrix(r_l1[mid, HEAD_IDX]))
        w_r1 = so3_log(rot6d_to_matrix(base.rot6d[mid, HEAD_IDX]).T @ rot6d_to_matrix(r_r1[mid, HEAD_IDX]))
        self.assertLess(float(w_l1[1].item()), -0.02)
        self.assertGreater(float(w_r1[1].item()), 0.02)

        # Temporal speed warping in [0.85, 1.15]
        r_slow, q_slow, f_slow = temporal_speed_warp(base.root_xyz, base.rot6d, base.face_weights, speed_factor=0.85)
        r_fast, q_fast, f_fast = temporal_speed_warp(base.root_xyz, base.rot6d, base.face_weights, speed_factor=1.15)
        self.assertGreater(r_slow.shape[0], base.root_xyz.shape[0])
        self.assertLess(r_fast.shape[0], base.root_xyz.shape[0])

        # Exact SO(3) & zero bone-length drift preserved after speed warp
        qc = PoseQCGate.from_yaml(DEFAULT_HK_YAML)
        j_fast = forward_kinematics(r_fast, q_fast)
        rec = qc.evaluate(PoseClipInput(clip_id="fast_warp", width=1280, height=720, fps=30.0, joints_3d=j_fast.numpy(), wrist_rotations=q_fast.numpy()))
        self.assertEqual(rec.decision, QCDecision.KEEP)
        self.assertAlmostEqual(float(rec.metrics["bone_length_cv"]), 0.0, places=5)

        # Out-of-bounds speed factor must fail closed
        with self.assertRaises(ValueError):
            temporal_speed_warp(base.root_xyz, base.rot6d, base.face_weights, speed_factor=0.50)
        with self.assertRaises(ValueError):
            temporal_speed_warp(base.root_xyz, base.rot6d, base.face_weights, speed_factor=1.40)


class TestZeroPenetrationAndOD3M(unittest.TestCase):
    """Tests 0.0 mm self-penetration invariant, rejection of collisions, and OD3M/128D parity."""

    def test_penetration_detection_rejection_and_resolution(self) -> None:
        from opendeaf_motion.losses import body_penetration_and_contact_loss

        # 1. Clean neutral pose has 0.0 mm penetration
        seg = _make_neutral_segment("clean", 20)
        rep_clean = compute_self_penetration_mm(seg.root_xyz, seg.rot6d)
        self.assertTrue(rep_clean.passed)
        self.assertEqual(rep_clean.max_penetration_mm, 0.0)

        # 2. Construct severe torso penetration: fold right arm straight into chest center
        bad_rot = torch.tensor(IDENTITY_ROT6D, dtype=torch.float32).view(1, 1, 6).expand(20, NUM_BONES, 6).clone()
        bad_rot[:, RIGHT_UPPER_ARM_IDX] = matrix_to_rot6d(so3_exp(torch.tensor([[0.0, 0.0, 1.35]]).expand(20, 3)))
        bad_rot[:, 12] = matrix_to_rot6d(so3_exp(torch.tensor([[0.0, 0.0, 1.45]]).expand(20, 3)))

        rep_bad = compute_self_penetration_mm(seg.root_xyz, bad_rot)
        ref_pen_mm = float(body_penetration_and_contact_loss(seg.root_xyz.unsqueeze(0), bad_rot.unsqueeze(0))["max_penetration_m"].item()) * 1000.0
        self.assertFalse(rep_bad.passed)
        self.assertGreater(rep_bad.max_penetration_mm, 50.0)
        self.assertAlmostEqual(rep_bad.max_penetration_mm, ref_pen_mm, delta=0.01)

        # Strict rejection raises SelfPenetrationError when unresolvable (max_iters=0)
        with self.assertRaises(SelfPenetrationError):
            resolve_transition_penetration(seg.root_xyz, bad_rot, max_iters=0, strict_reject=True)

        # 3. Shallow transition graze (~20 mm on 4 frames) resolves smoothly to exact 0.0 mm
        graze_rot = torch.tensor(IDENTITY_ROT6D, dtype=torch.float32).view(1, 1, 6).expand(20, NUM_BONES, 6).clone()
        graze_rot[:, RIGHT_UPPER_ARM_IDX] = matrix_to_rot6d(so3_exp(torch.tensor([[0.0, 0.25, 1.15]]).expand(20, 3)))
        graze_rot[8:12, RIGHT_UPPER_ARM_IDX] = matrix_to_rot6d(so3_exp(torch.tensor([[0.0, -0.05, 1.35]]).expand(4, 3)))
        graze_rot[8:12, 12] = matrix_to_rot6d(so3_exp(torch.tensor([[0.0, 0.0, 0.85]]).expand(4, 3)))
        self.assertGreater(compute_self_penetration_mm(seg.root_xyz, graze_rot).max_penetration_mm, 10.0)
        fixed_rot, rep_fixed = resolve_transition_penetration(seg.root_xyz, graze_rot, max_iters=25, strict_reject=True)
        self.assertTrue(rep_fixed.passed)
        self.assertEqual(rep_fixed.max_penetration_mm, 0.0)
        self.assertTrue(torch.isfinite(fixed_rot).all())

    def test_discourse_state_128d_and_collate_od3m_batch(self) -> None:
        from opendeaf_motion.cfm import encode_status_discourse_vector
        from opendeaf_motion.dataset import collate_od3m_batch

        for st in STATUS_TAGS:
            ref = encode_status_discourse_vector(
                st,
                nmm_flags=["hksl_neg_backward_tilt"] if st in ("NEGATED", "NOT_YET") else [],
                actor_locus="LOC_L",
                recipient_locus="LOC_R",
                role_shift_locus="LOC_FAR_L",
                relation="CONTRAST",
            )
            ours = encode_discourse_state_128d(
                st,
                nmm_flags=["hksl_neg_backward_tilt"] if st in ("NEGATED", "NOT_YET") else [],
                actor_locus="L1",
                recipient_locus="R1",
                role_shift_locus="L2",
                relation="CONTRAST",
            )
            self.assertEqual(tuple(ours.shape), (128,))
            self.assertEqual(float((ref - ours).abs().max().item()), 0.0)

        c1 = synthesize_compositional_clip(
            clip_id="od3m_batch_1",
            segments=[_make_neutral_segment("我", 20), _make_neutral_segment("沒有", 20)],
            text_yue="我冇去。",
            status="NEGATED",
            role_shift_locus="L1",
        )
        c2 = synthesize_compositional_clip(
            clip_id="od3m_batch_2",
            segments=[_make_neutral_segment("我", 22), _make_neutral_segment("尚未", 24)],
            text_yue="我仲未去。",
            status="NOT_YET",
            role_shift_locus="R1",
        )
        batch = collate_od3m_batch([c1, c2])
        self.assertEqual(tuple(batch["discourse_state"].shape), (2, 128))
        self.assertEqual(batch["status_label"].tolist(), [1, 2])
        self.assertEqual(batch["rot6d"].shape[0], 2)
        self.assertEqual(tuple(batch["rot6d"].shape[2:]), (55, 6))
        self.assertEqual(tuple(batch["face_weights"].shape[2:]), (52,))


class TestRealLexiconAndPilotOutputs(unittest.TestCase):
    """Tests PoseQCGate acceptance on real 4,234-sign lexicon clips & generated 250-clip pilot pack."""

    def test_real_lexicon_clips_stitched_pass_pose_qc_gate(self) -> None:
        if not DEFAULT_LEXICON_PATH.is_file() or not DEFAULT_VAE_DIR.is_dir():
            self.skipTest("External SSD lexicon bank or VAE checkpoint not mounted")

        from opendeaf_motion._pipeline import load_vae

        bank = torch.load(DEFAULT_LEXICON_PATH, map_location="cpu", weights_only=False)
        vae = load_vae(DEFAULT_VAE_DIR, device="cpu")
        stats = load_file(str(DEFAULT_VAE_DIR / "latent_stats.safetensors"))
        mean, std = stats["latent_mean"].float(), stats["latent_std"].float()
        qc = PoseQCGate.from_yaml(DEFAULT_HK_YAML)

        def _dec(key: str) -> SignSegment:
            e = bank["entries"][key][0]
            cid = str(e["clip_id"])
            z = bank["latents_by_clip"][cid].float()
            with torch.no_grad():
                d = vae.decode((z * std + mean).unsqueeze(0))
            return prepare_sign_clip(
                SignSegment(key, d.root_xyz[0].float(), d.rot6d[0].float(), d.face_weights[0].float(), cid, str(e["source_dataset"]))
            )

        # Includes real 沒有 (previously tail-noisy), 尚未, 醫生, 五, 十
        neg_clip = synthesize_compositional_clip(
            clip_id="real_neg_test",
            segments=[_dec("今日"), _dec("病人"), _dec("食藥"), _dec("沒有")],
            text_yue="病人今日冇食藥。",
            status="NEGATED",
            speed_factor=1.02,
        )
        ny_clip = synthesize_compositional_clip(
            clip_id="real_notyet_test",
            segments=[_dec("今日"), _dec("病人"), _dec("食藥"), _dec("尚未")],
            text_yue="病人今日仲未食藥。",
            status="NOT_YET",
            speed_factor=1.02,
        )
        num_clip = synthesize_compositional_clip(
            clip_id="real_num_test",
            segments=[_dec("醫院"), _dec("五"), _dec("十"), _dec("錢")],
            text_yue="醫院五十蚊。",
            status="ASSERTED",
            role_shift_locus="L1",
            speed_factor=0.95,
        )

        for clip in (neg_clip, ny_clip, num_clip):
            r, q, f = clip["root_xyz"], clip["rot6d"], clip["face_weights"]
            self.assertTrue(torch.isfinite(r).all() and torch.isfinite(q).all() and torch.isfinite(f).all())
            pen = compute_self_penetration_mm(r, q)
            self.assertEqual(pen.max_penetration_mm, 0.0)
            j = forward_kinematics(r, q)
            res = qc.evaluate(PoseClipInput(clip_id=clip["clip_id"], width=1280, height=720, fps=30.0, joints_3d=j.numpy(), wrist_rotations=q.numpy()))
            self.assertEqual(res.decision, QCDecision.KEEP, f"Real clip {clip['clip_id']} failed QC: {res.reasons}")
            self.assertFalse(clip["meta"]["nmm_profile"]["asl_headshake_injected"])

        # Minimal pair face separation on real decoded signs
        self.assertGreater(
            ny_clip["meta"]["nmm_profile"]["eye_squint_peak"],
            neg_clip["meta"]["nmm_profile"]["eye_squint_peak"] + 0.05,
        )

    def test_generated_scaleup_audit_and_pilot_250_artifacts(self) -> None:
        report_path = DEFAULT_OUTPUT_DIR / "scaleup_audit_report.json"
        receipt_path = DEFAULT_OUTPUT_DIR / "compositional_pilot_250_receipt.json"
        pilot_pt_path = DEFAULT_OUTPUT_DIR / "compositional_pilot_250.pt"
        if not report_path.is_file():
            self.skipTest("Run run_scaleup_audit.py first to materialize SSD artifacts")

        report = json.loads(report_path.read_text(encoding="utf-8"))
        receipt = json.loads(receipt_path.read_text(encoding="utf-8"))

        # Verify all 10 domains audited
        self.assertEqual(len(report["domains"]), 10)
        self.assertGreaterEqual(report["lexicon_inventory"]["total_latent_clips"], 4234)

        # Verify 250-clip pilot pack receipt gates
        self.assertTrue(receipt["all_gates_passed"])
        self.assertEqual(receipt["num_clips"], 250)
        self.assertEqual(receipt["qc_summary"]["pose_qc_decisions"].get("Keep"), 250)
        self.assertEqual(receipt["qc_summary"]["nan_or_inf_clips"], 0)
        self.assertEqual(receipt["qc_summary"]["max_penetration_mm"], 0.0)
        self.assertEqual(receipt["qc_summary"]["asl_headshake_default_violations"], 0)
        self.assertTrue(receipt["qc_summary"]["collate_od3m_batch_verified"])
        self.assertTrue(receipt["eval_zero_overlap_check"]["zero_overlap_passed"])

        # Verify SHA-256 of compositional_pilot_250.pt matches receipt
        actual_sha = hashlib.sha256(pilot_pt_path.read_bytes()).hexdigest()
        self.assertEqual(actual_sha, receipt["artifact_sha256"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
