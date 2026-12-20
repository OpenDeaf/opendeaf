"""Comprehensive PyTorch unit test suite for OpenDeaf v3.1 Track D (`opendeaf_motion`)."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pytest
import torch
import yaml

import opendeaf_motion.losses as motion_losses
from opendeaf_motion.eval_collapse import evaluate_caption_intervention, target_faithfulness_ratio
from opendeaf_motion import (
    AnatomicalHand21Decoder, LEFT_FINGERTIP_OFFSETS_M, RIGHT_FINGERTIP_OFFSETS_M,
    VRM15_FROM_MANO15, VRM55_FROM_SMPLX, CFMSampleOutput, OpenDeafMotionLoss,
    MotionLossWeights, compute_all_fingertips, compute_minimal_pair_separation_loss,
    unpack_face_mask,
    BODY_BRANCH_DIM,
    BONE_INDEX,
    BONE_LENGTHS_M,
    BONE_NAMES,
    BONE_SPECS,
    CFMConfig,
    CONTACT_BIT,
    FACE_BRANCH_DIM,
    FACE_CHANNELS,
    FRAME_FLAT_DIM,
    LEFT_HAND_BRANCH_DIM,
    NUM_BONES,
    NUM_FACE_CHANNELS,
    PARENT_INDICES,
    REST_DIRECTIONS,
    REST_OFFSETS_M,
    RIG_HASH,
    RIG_ID,
    RIGHT_HAND_BRANCH_DIM,
    ChunkFlowMatchingHead,
    DurationPredictor,
    MotionVAE,
    MotionVAEConfig,
    body_penetration_and_contact_loss,
    compute_hand_end_effectors,
    fk_position_and_velocity_loss,
    forward_kinematics,
    forward_kinematics_from_matrices,
    head_neck_ellipsoid_sdf,
    identity_rot6d,
    make_tapered_stroke_mask,
    matrix_to_rot6d,
    pack_contact_word,
    pack_flat_frame,
    pack_frame_branches,
    physiological_rom_loss,
    random_so3,
    rest_offsets_tensor,
    rot6d_to_matrix,
    rotation_geodesic_loss,
    so3_exp,
    so3_log,
    torso_elliptic_cylinder_sdf,
    unpack_contact_word,
    unpack_frame_branches,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
MODEL_ROOT = Path(__file__).resolve().parents[1]
RIG_SPEC_PATH = REPO_ROOT / "packages" / "pose" / "spec" / "motion-v3" / "rig-vrm55.json"


def _axis_angle_mat(axis: tuple[float, float, float], deg: float, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    vec = torch.tensor(axis, dtype=dtype)
    vec = vec / vec.norm()
    return so3_exp(vec * math.radians(deg))


def _assert_orthonormal_so3(R: torch.Tensor, atol: float = 1e-4) -> None:
    assert torch.isfinite(R).all(), "Rotation matrix contains NaN or Inf"
    eye = torch.eye(3, device=R.device, dtype=R.dtype).expand_as(R)
    ortho_err = (torch.matmul(R.transpose(-1, -2), R) - eye).abs().max().item()
    assert ortho_err < atol, f"Max orthonormality error {ortho_err} >= {atol}"
    det = torch.linalg.det(R)
    det_err = (det - 1.0).abs().max().item()
    assert det_err < atol, f"Max determinant error {det_err} >= {atol}"


# ---------------------------------------------------------------------------
# 1. Canonical Rig Parity & SO(3) Operators
# ---------------------------------------------------------------------------


def test_rig_matches_canonical_json_spec_and_wire_contract() -> None:
    spec = json.loads(RIG_SPEC_PATH.read_text(encoding="utf-8"))
    assert spec["rig_id"] == RIG_ID
    assert spec["rig_hash"] == RIG_HASH
    assert len(spec["bones"]) == NUM_BONES == 55
    assert len(spec["face_channels"]) == NUM_FACE_CHANNELS == 52
    assert tuple(spec["face_channels"]) == FACE_CHANNELS

    for idx, bone in enumerate(spec["bones"]):
        expected_parent = -1 if bone["parent"] is None else int(bone["parent"])
        assert BONE_NAMES[idx] == bone["name"]
        assert PARENT_INDICES[idx] == expected_parent
        assert BONE_SPECS[idx].index == idx
        assert list(REST_OFFSETS_M[idx]) == pytest.approx(bone["rest_offset_m"], abs=1e-9)
        assert list(REST_DIRECTIONS[idx]) == pytest.approx(bone["rest_direction"], abs=1e-9)
        assert BONE_LENGTHS_M[idx] == pytest.approx(bone["length_m"], abs=1e-9)
        if idx > 0:
            assert expected_parent < idx, "Bone list must be topologically ordered"

    # Single-owner 4-branch partition check
    assert (BODY_BRANCH_DIM, LEFT_HAND_BRANCH_DIM, RIGHT_HAND_BRANCH_DIM, FACE_BRANCH_DIM) == (135, 90, 90, 70)
    assert FRAME_FLAT_DIM == 385

    # Exact parity with packages/pose/python/opendeaf_pose/motion_v3.py
    pose_py = str(REPO_ROOT / "packages" / "pose" / "python")
    if pose_py not in sys.path:
        sys.path.insert(0, pose_py)
    from opendeaf_pose import motion_v3 as wire

    turns = [
        wire.IDENTITY,
        (0.0, 1.0, 0.0, -1.0, 0.0, 0.0),
        (0.0, 0.0, -1.0, 0.0, 1.0, 0.0),
        (1.0, 0.0, 0.0, 0.0, 0.0, 1.0),
        (0.6, 0.8, 0.0, -0.7, 0.6, 0.25),
    ]
    for r6 in turns:
        ref = torch.tensor(wire.rotation_matrix(r6), dtype=torch.float64)
        got = rot6d_to_matrix(torch.tensor(r6, dtype=torch.float64))
        assert torch.allclose(got, ref, atol=1e-6), f"Mismatch for {r6}: {got} vs {ref}"
        _assert_orthonormal_so3(got, atol=1e-6)

    # Exact contact word decoding parity (0x2501 from golden/generate.py)
    c_bits, k_bits = unpack_contact_word(torch.tensor(0x2501))
    assert bool(k_bits[CONTACT_BIT["L_face"]]) and bool(c_bits[CONTACT_BIT["L_face"]])
    assert bool(k_bits[CONTACT_BIT["L_opp_palm"]]) and not bool(c_bits[CONTACT_BIT["L_opp_palm"]])
    assert bool(k_bits[CONTACT_BIT["R_torso"]]) and not bool(c_bits[CONTACT_BIT["R_torso"]])
    assert int(k_bits.sum().item()) == 3
    assert int(pack_contact_word(c_bits, k_bits).item()) == 0x2501


def test_branch_pack_unpack_exact_roundtrip() -> None:
    torch.manual_seed(0)
    root = torch.randn(2, 5, 3)
    rot6d = matrix_to_rot6d(random_so3(2, 5, NUM_BONES))
    face = torch.rand(2, 5, NUM_FACE_CHANNELS)

    body, lh, rh, face_b = pack_frame_branches(root, rot6d, face)
    assert body.shape == (2, 5, 135)
    assert lh.shape == (2, 5, 90)
    assert rh.shape == (2, 5, 90)
    assert face_b.shape == (2, 5, 70)

    root2, rot6d2, face2 = unpack_frame_branches(body, lh, rh, face_b)
    assert torch.allclose(root2, root)
    assert torch.allclose(rot6d2, rot6d)
    assert torch.allclose(face2, face)


def test_so3_exp_log_roundtrip_and_near_pi_gradients() -> None:
    torch.manual_seed(7)
    # Test zero, tiny, general random, near-pi, and exact-pi rotations
    omegas = torch.stack(
        [
            torch.tensor([0.0, 0.0, 0.0]),
            torch.tensor([1e-5, -2e-5, 1.5e-5]),
            torch.tensor([0.7, -0.4, 0.9]),
            torch.tensor([math.pi - 1e-4, 0.0, 0.0]),
            torch.tensor([0.0, math.pi, 0.0]),
            torch.tensor([0.0, 0.0, math.pi]),
            torch.tensor([1.0, 1.0, 1.0]) * (math.pi / math.sqrt(3.0)),
            torch.tensor([-0.3, 0.8, -0.5]) / math.sqrt(0.09 + 0.64 + 0.25) * (math.pi - 5e-5),
        ],
        dim=0,
    ).to(torch.float64)

    R_expected = so3_exp(omegas)
    _assert_orthonormal_so3(R_expected, atol=1e-10)
    omega_rec = so3_log(R_expected)
    assert torch.isfinite(omega_rec).all()
    R_rec = so3_exp(omega_rec)
    assert torch.allclose(R_rec, R_expected, atol=1e-5), f"Max diff: {(R_rec - R_expected).abs().max()}"

    # Random uniform SO(3) batch
    R_rand = random_so3(64, dtype=torch.float64)
    _assert_orthonormal_so3(R_rand, atol=1e-10)
    R_rand_rec = so3_exp(so3_log(R_rand))
    assert torch.allclose(R_rand_rec, R_rand, atol=1e-6)

    # Gradient finiteness at omega=0 and near-pi
    w_param = omegas.clone().detach().requires_grad_(True)
    R_out = so3_exp(w_param)
    w_back = so3_log(R_out)
    loss = (R_out.pow(2).sum() + w_back.pow(2).sum())
    loss.backward()
    assert w_param.grad is not None and torch.isfinite(w_param.grad).all()


# ---------------------------------------------------------------------------
# 2. Differentiable 55-Bone Forward Kinematics & Exact Bone Length Preservation
# ---------------------------------------------------------------------------


def test_fk_exact_bone_length_preservation_and_gradients() -> None:
    torch.manual_seed(42)
    B, T = 3, 10
    root_xyz = torch.randn(B, T, 3, requires_grad=True)
    # Arbitrary large rotations across all 55 bones
    raw_rot6d = (matrix_to_rot6d(random_so3(B, T, NUM_BONES)) + 0.15 * torch.randn(B, T, NUM_BONES, 6))
    rot6d = raw_rot6d.detach().requires_grad_(True)

    positions = forward_kinematics(root_xyz, rot6d)
    assert positions.shape == (B, T, NUM_BONES, 3)
    assert torch.isfinite(positions).all()

    rest_offsets = rest_offsets_tensor(dtype=positions.dtype)
    expected_lengths = rest_offsets.norm(dim=-1)  # [55]

    for idx in range(1, NUM_BONES):
        parent = PARENT_INDICES[idx]
        actual_len = (positions[:, :, idx, :] - positions[:, :, parent, :]).norm(dim=-1)
        max_stretch = (actual_len - expected_lengths[idx]).abs().max().item()
        assert max_stretch < 1e-5, f"Bone {BONE_NAMES[idx]} stretched by {max_stretch} m!"

    # Verify differentiability back into root_xyz and rot6d
    positions.pow(2).mean().backward()
    assert root_xyz.grad is not None and torch.isfinite(root_xyz.grad).all()
    assert rot6d.grad is not None and torch.isfinite(rot6d.grad).all()
    assert rot6d.grad.abs().sum().item() > 0.0


# ---------------------------------------------------------------------------
# 3. Torso / Head SDF Penetration & Known/Contact-Masked Surface Reward
# ---------------------------------------------------------------------------


def test_torso_head_sdf_penetration_and_intentional_contact_separation() -> None:
    root = torch.zeros(1, 1, 3)
    rot_ident = identity_rot6d(1, 1)

    # (A) Rest T-pose must have zero penetration
    rest_out = body_penetration_and_contact_loss(root, rot_ident)
    assert rest_out["penetration"].item() == pytest.approx(0.0, abs=1e-7)

    # (B) Relaxed arms-down pose (arms hanging beside torso) must also have zero penetration
    R_relaxed = torch.eye(3).view(1, 1, 1, 3, 3).repeat(1, 1, NUM_BONES, 1, 1)
    R_relaxed[0, 0, BONE_INDEX["leftUpperArm"]] = _axis_angle_mat((0, 0, 1), -85.0)
    R_relaxed[0, 0, BONE_INDEX["rightUpperArm"]] = _axis_angle_mat((0, 0, 1), 85.0)
    relaxed_out = body_penetration_and_contact_loss(root, R_relaxed)
    assert relaxed_out["penetration"].item() == pytest.approx(0.0, abs=1e-7)

    # (C) Direct comparison: hand in front of chest vs forced inside chest (z < 0)
    pos_rest, wrot_rest = forward_kinematics_from_matrices(
        root, rot6d_to_matrix(rot_ident), return_world_rotations=True
    )
    chest_p = pos_rest[..., BONE_INDEX["chest"], :]
    chest_R = wrot_rest[..., BONE_INDEX["chest"], :, :]

    # Verify SDF signs directly: inside chest (z=-0.04) < 0; chest front surface (z=+0.115) ~= 0; in front (z=+0.28) > 0
    probe_pts = torch.tensor(
        [[[[0.0, 0.30, -0.04], [0.0, 0.30, 0.115], [0.0, 0.30, 0.28]]]], dtype=torch.float32
    ).squeeze(0)  # [1, 1, 3, 3]
    sdf_vals = torso_elliptic_cylinder_sdf(probe_pts, chest_p, chest_R)[0, 0]
    assert sdf_vals[0].item() < -0.08, f"Expected deep negative SDF inside chest, got {sdf_vals[0].item()}"
    assert abs(sdf_vals[1].item()) < 1e-4, f"Expected ~0 SDF on chest front surface, got {sdf_vals[1].item()}"
    assert sdf_vals[2].item() > 0.15, f"Expected positive SDF in front of chest, got {sdf_vals[2].item()}"

    # Construct kinematic arm poses via shoulder/elbow rotations:
    # Pose 1: Left arm reaching IN FRONT of chest (normal signing space, z > +0.25 m)
    R_front = torch.eye(3).view(1, 1, 1, 3, 3).repeat(1, 1, NUM_BONES, 1, 1)
    R_front[0, 0, BONE_INDEX["leftUpperArm"]] = _axis_angle_mat((0, 1, 0), -70.0) @ _axis_angle_mat((0, 0, 1), -35.0)
    R_front[0, 0, BONE_INDEX["leftLowerArm"]] = _axis_angle_mat((0, 1, 0), -55.0)
    pos_front = forward_kinematics_from_matrices(root, R_front)
    assert pos_front[0, 0, BONE_INDEX["leftHand"], 2].item() > 0.20  # Confirmed in front of chest
    front_loss = body_penetration_and_contact_loss(root, R_front)
    assert front_loss["penetration"].item() == pytest.approx(0.0, abs=1e-6)

    # Pose 2: Left arm forced INSIDE the chest (z < 0 inside torso cylinder)
    R_inside = torch.eye(3).view(1, 1, 1, 3, 3).repeat(1, 1, NUM_BONES, 1, 1)
    R_inside[0, 0, BONE_INDEX["leftUpperArm"]] = _axis_angle_mat((0, 1, 0), 20.0) @ _axis_angle_mat((0, 0, 1), -55.0)
    R_inside[0, 0, BONE_INDEX["leftLowerArm"]] = _axis_angle_mat((0, 0, 1), -125.0) @ _axis_angle_mat((0, 1, 0), 10.0)
    R_inside_var = matrix_to_rot6d(R_inside).detach().requires_grad_(True)
    pos_inside = forward_kinematics(root, R_inside_var)
    # Confirm wrist actually went into torso with z < 0
    wrist_z = pos_inside[0, 0, BONE_INDEX["leftHand"], 2].item()
    assert wrist_z < 0.0, f"Test setup expected wrist z < 0, got {wrist_z}"
    inside_loss = body_penetration_and_contact_loss(root, R_inside_var)
    assert inside_loss["torso_penetration"].item() > 0.5, (
        f"Expected strong torso penetration penalty, got {inside_loss['torso_penetration'].item()}"
    )
    inside_loss["penetration"].backward()
    assert R_inside_var.grad is not None and torch.isfinite(R_inside_var.grad).all()
    assert R_inside_var.grad.abs().sum().item() > 0.0

    # Pose 3: Hand forced inside the head triggers head_penetration strongly
    pos_in_head = pos_rest.clone()
    shift_head = torch.tensor([0.0, 0.655, 0.010]) - pos_in_head[0, 0, BONE_INDEX["leftHand"]]
    pos_in_head[0, 0, BONE_INDEX["leftHand"]] = pos_in_head[0, 0, BONE_INDEX["leftHand"]] + shift_head
    for idx in range(25, 40):
        pos_in_head[0, 0, idx] = pos_in_head[0, 0, idx] + shift_head
    head_clip_loss = body_penetration_and_contact_loss(positions=pos_in_head, world_rotations=wrot_rest)
    assert head_clip_loss["head_penetration"].item() > 0.25

    # (D) Intentional labeled contact reward vs unknown / observed-no-contact masking
    # Orient left hand from in front of chest (pointing -Z toward sternum via R_y(+90 deg)) so
    # the longest fingertip (middle) touches the front chest surface (z = +0.115 m) without clipping!
    def _pose_with_left_hand_at(target_xyz: tuple[float, float, float]) -> tuple[torch.Tensor, torch.Tensor]:
        pos = pos_rest.clone()
        wrot = wrot_rest.clone()
        R_hand = _axis_angle_mat((0, 1, 0), 90.0)  # +X finger axis -> -Z (pointing back toward chest)
        wrist_rest = pos_rest[0, 0, BONE_INDEX["leftHand"]]
        # Rotate wrist + all 15 left finger bones rigidly around wrist
        for idx in (BONE_INDEX["leftHand"], *range(25, 40)):
            rel = pos_rest[0, 0, idx] - wrist_rest
            pos[0, 0, idx] = wrist_rest + R_hand @ rel
            wrot[0, 0, idx] = R_hand @ wrot_rest[0, 0, idx]
        # Compute current left middle fingertip world position and shift rigidly to target_xyz
        ee_cur = compute_hand_end_effectors(pos, wrot)
        mid_tip = ee_cur["left_fingertips"][0, 0, 2]  # middle finger tip (longest finger)
        shift = torch.tensor(target_xyz) - mid_tip
        for idx in (BONE_INDEX["leftHand"], *range(25, 40)):
            pos[0, 0, idx] = pos[0, 0, idx] + shift
        # Place elbow comfortably in front & to the left of the torso
        pos[0, 0, BONE_INDEX["leftLowerArm"]] = torch.tensor([0.28, target_xyz[1] - 0.05, target_xyz[2] + 0.22])
        return pos, wrot

    pos_touch, wrot_touch = _pose_with_left_hand_at((0.0, 0.28, 0.115))  # Exact front chest surface (SDF=0)
    pos_far, wrot_far = _pose_with_left_hand_at((0.0, 0.28, 0.30))       # 18.5 cm in front of chest

    cw_l_torso_active = torch.tensor([[0x0202]])   # known bit 1 (0x0200) AND contact bit 1 (0x0002)
    cw_l_torso_unknown = torch.tensor([[0x0002]])  # known=0, contact=1 -> MUST be ignored!
    cw_l_torso_nocontact = torch.tensor([[0x0200]])  # known=1, contact=0 -> MUST NOT attract!

    loss_touch_active = body_penetration_and_contact_loss(
        positions=pos_touch, world_rotations=wrot_touch, contact_word=cw_l_torso_active
    )
    loss_far_active = body_penetration_and_contact_loss(
        positions=pos_far, world_rotations=wrot_far, contact_word=cw_l_torso_active
    )
    loss_far_unknown = body_penetration_and_contact_loss(
        positions=pos_far, world_rotations=wrot_far, contact_word=cw_l_torso_unknown
    )
    loss_far_nocontact = body_penetration_and_contact_loss(
        positions=pos_far, world_rotations=wrot_far, contact_word=cw_l_torso_nocontact
    )

    # Touching chest surface with labeled contact -> zero penetration AND ~zero contact error!
    assert loss_touch_active["penetration"].item() < 1e-4
    assert loss_touch_active["contact"].item() < 1e-3
    # Far from chest with labeled contact -> strong contact loss pulling fingertip to surface!
    assert loss_far_active["contact"].item() > 0.4
    assert loss_touch_active["contact"].item() < 0.01 * loss_far_active["contact"].item()
    # Unknown or observed-no-contact -> strictly zero contact loss!
    assert loss_far_unknown["contact"].item() == pytest.approx(0.0, abs=1e-7)
    assert loss_far_nocontact["contact"].item() == pytest.approx(0.0, abs=1e-7)

    near_separated = body_penetration_and_contact_loss(
        positions=pos_touch, world_rotations=wrot_touch, contact_word=cw_l_torso_nocontact)
    near_unknown = body_penetration_and_contact_loss(
        positions=pos_touch, world_rotations=wrot_touch, contact_word=cw_l_torso_unknown)
    assert near_separated["separation"].item() == pytest.approx(0.02 + 10 * 0.02**2, abs=2e-6)
    assert near_separated["total"] > near_unknown["total"]
    assert near_unknown["separation"] == loss_touch_active["separation"] == loss_far_nocontact["separation"] == 0

    # Also verify head/neck ellipsoid SDF catches head clipping & recognizes chin surface touch
    head_p = pos_rest[..., BONE_INDEX["head"], :]
    head_R = wrot_rest[..., BONE_INDEX["head"], :, :]
    neck_p = pos_rest[..., BONE_INDEX["neck"], :]
    neck_R = wrot_rest[..., BONE_INDEX["neck"], :, :]
    head_probes = torch.tensor([[[0.0, 0.655, 0.010], [0.0, 0.580, 0.080], [0.0, 0.655, 0.250]]])
    head_sdf = head_neck_ellipsoid_sdf(head_probes.unsqueeze(0), head_p, head_R, neck_p, neck_R)[0, 0]
    assert head_sdf[0].item() < -0.07  # Center of skull -> deeply negative
    assert abs(head_sdf[1].item()) < 0.015  # Chin surface -> near 0
    assert head_sdf[2].item() > 0.12  # In front of face -> positive


# ---------------------------------------------------------------------------
# 4. Physiological Head/Neck ROM & Finger Hyperextension Loss
# ---------------------------------------------------------------------------


def test_physiological_rom_head_owl_neck_vs_normal_nod_and_finger_hyperextension() -> None:
    # (A) Normal +/-20 deg head nods, +/-30 deg yaw, +/-15 deg roll -> ZERO penalty
    R_normal = torch.eye(3).view(1, 1, 1, 3, 3).repeat(1, 2, NUM_BONES, 1, 1)
    R_normal[0, 0, BONE_INDEX["head"]] = _axis_angle_mat((1, 0, 0), 20.0)
    R_normal[0, 1, BONE_INDEX["head"]] = _axis_angle_mat((1, 0, 0), -20.0)
    # Normal curled signing fingers (+80 deg flexion into palm)
    for finger_name in ("leftIndexProximal", "leftIndexIntermediate", "leftIndexDistal"):
        R_normal[0, 0, BONE_INDEX[finger_name]] = _axis_angle_mat((0, 0, 1), -80.0)
    for finger_name in ("rightIndexProximal", "rightIndexIntermediate", "rightIndexDistal"):
        R_normal[0, 0, BONE_INDEX[finger_name]] = _axis_angle_mat((0, 0, 1), 80.0)

    out_normal = physiological_rom_loss(R_normal)
    assert out_normal["head_neck_rom"].item() == pytest.approx(0.0, abs=1e-6)
    assert out_normal["finger_hyperextension"].item() == pytest.approx(0.0, abs=1e-6)
    assert out_normal["total"].item() == pytest.approx(0.0, abs=1e-6)

    # (B) 120 deg owl-neck twist on head alone -> strong head_neck_rom penalty
    R_owl = torch.eye(3).view(1, 1, 1, 3, 3).repeat(1, 1, NUM_BONES, 1, 1)
    R_owl[0, 0, BONE_INDEX["head"]] = _axis_angle_mat((0, 1, 0), 120.0)
    rot6d_owl = matrix_to_rot6d(R_owl).detach().requires_grad_(True)
    out_owl = physiological_rom_loss(rot6d_owl)
    assert out_owl["head_neck_rom"].item() > 2.0
    out_owl["total"].backward()
    assert rot6d_owl.grad is not None and torch.isfinite(rot6d_owl.grad).all()

    # (C) Split owl-neck (60 deg neck + 60 deg head = 120 deg combined) -> caught!
    R_split_owl = torch.eye(3).view(1, 1, 1, 3, 3).repeat(1, 1, NUM_BONES, 1, 1)
    R_split_owl[0, 0, BONE_INDEX["neck"]] = _axis_angle_mat((0, 1, 0), 60.0)
    R_split_owl[0, 0, BONE_INDEX["head"]] = _axis_angle_mat((0, 1, 0), 60.0)
    out_split = physiological_rom_loss(R_split_owl)
    assert out_split["head_neck_rom"].item() > 1.5

    # (D) Backward finger hyperextension (-55 deg toward dorsum +Y on both hands) -> strongly penalized
    R_hyper = torch.eye(3).view(1, 1, 1, 3, 3).repeat(1, 1, NUM_BONES, 1, 1)
    R_hyper[0, 0, BONE_INDEX["leftMiddleIntermediate"]] = _axis_angle_mat((0, 0, 1), 55.0)   # left backward
    R_hyper[0, 0, BONE_INDEX["rightMiddleIntermediate"]] = _axis_angle_mat((0, 0, 1), -55.0)  # right backward
    rot6d_hyper = matrix_to_rot6d(R_hyper).detach().requires_grad_(True)
    out_hyper = physiological_rom_loss(rot6d_hyper)
    assert out_hyper["finger_hyperextension"].item() > 0.05
    out_hyper["total"].backward()
    assert rot6d_hyper.grad is not None and torch.isfinite(rot6d_hyper.grad).all()


def test_geodesic_and_fk_position_velocity_jerk_losses() -> None:
    torch.manual_seed(11)
    B, T = 2, 8
    root_tgt = torch.randn(B, T, 3) * 0.05
    R_tgt = random_so3(B, T, NUM_BONES)

    # Identical inputs -> zero geodesic and zero FK pos/vel error
    geo_zero = rotation_geodesic_loss(R_tgt, R_tgt)
    assert geo_zero.item() < 1e-5
    fk_zero = fk_position_and_velocity_loss(root_tgt, R_tgt, root_tgt, R_tgt, jerk_reg_weight=0.0)
    assert fk_zero["total"].item() < 1e-5
    assert fk_zero["body_mpjpe_mm"].item() < 1e-2
    assert fk_zero["hand_mpjpe_mm"].item() < 1e-2

    # Smooth vs jittery sequence -> jittery sequence has higher jerk loss
    omega_smooth = torch.linspace(0.0, 0.3, T).view(1, T, 1, 1).expand(B, T, NUM_BONES, 3)
    jitter = torch.tensor([0.0, 0.15, -0.15, 0.15, -0.15, 0.15, -0.15, 0.0]).view(1, T, 1, 1)
    R_smooth = so3_exp(omega_smooth)
    R_jitter = so3_exp(omega_smooth + jitter)
    fk_smooth = fk_position_and_velocity_loss(root_tgt, R_smooth, root_tgt, R_smooth)
    fk_jitter = fk_position_and_velocity_loss(root_tgt, R_jitter, root_tgt, R_smooth)
    assert fk_jitter["jerk"].item() > fk_smooth["jerk"].item()

    # Z-masking when has_3d=False: perturbing root Z alone produces zero root loss when has_3d=False
    root_z_shift = root_tgt.clone()
    root_z_shift[..., 2] += 0.5
    fk_2d = fk_position_and_velocity_loss(
        root_z_shift, R_tgt, root_tgt, R_tgt, has_3d=torch.tensor([False, False]), jerk_reg_weight=0.0
    )
    assert fk_2d["root_pos"].item() == pytest.approx(0.0, abs=1e-6)


# ---------------------------------------------------------------------------
# 5. Stage 1 Continuous 30 Hz 4-Branch Motion VAE
# ---------------------------------------------------------------------------


def test_stage1_vae_param_count_causality_and_grad_flow() -> None:
    torch.manual_seed(101)
    # Load stage1_spark.yaml and verify config parity
    cfg_yaml = yaml.safe_load((MODEL_ROOT / "configs" / "stage1_spark.yaml").read_text(encoding="utf-8"))
    cfg = MotionVAEConfig.from_dict(cfg_yaml["model"])
    assert cfg.latent_dim == 112
    assert cfg.frame_dim == 385

    vae = MotionVAE(cfg)
    counts = vae.count_parameters()
    # Both hand modes fit the Stage 1 Spark parameter budget.
    assert 6_350_000 <= counts["total"] <= 6_650_000, f"Unexpected VAE param count: {counts}"

    # Verify zero vector quantization modules exist
    for name, mod in vae.named_modules():
        assert "quant" not in name.lower() and "codebook" not in name.lower(), f"Found VQ module: {name} ({mod})"

    B, T = 2, 12  # 2 streaming chunks of 6 frames @ 30 Hz
    root = torch.randn(B, T, 3) * 0.05
    rot6d = identity_rot6d(B, T)
    face = torch.rand(B, T, NUM_FACE_CHANNELS)
    contact_word = torch.full((B, T), 0x0200, dtype=torch.int64)

    out = vae(root, rot6d, face, sample_posterior=True)
    assert out.encoded.z.shape == (B, T, 112)
    assert out.decoded.root_xyz.shape == (B, T, 3)
    assert out.decoded.rot6d.shape == (B, T, NUM_BONES, 6)
    assert out.decoded.face_weights.shape == (B, T, NUM_FACE_CHANNELS)
    assert torch.isfinite(out.encoded.z).all()
    assert torch.isfinite(out.decoded.rot6d).all()
    assert (out.decoded.face_weights >= 0.0).all() and (out.decoded.face_weights <= 1.0).all()
    _assert_orthonormal_so3(rot6d_to_matrix(out.decoded.rot6d))

    # Block-causal streaming check: mutating chunk 2 (frames 6..11) must NOT alter chunk 1 (frames 0..5)
    vae.eval()
    root_mut = root.clone()
    root_mut[:, 6:, :] += 5.0
    out_a = vae(root, rot6d, face, sample_posterior=False)
    out_b = vae(root_mut, rot6d, face, sample_posterior=False)
    assert torch.allclose(out_a.encoded.mu[:, :6, :], out_b.encoded.mu[:, :6, :], atol=1e-5)
    assert torch.allclose(out_a.decoded.root_xyz[:, :6, :], out_b.decoded.root_xyz[:, :6, :], atol=1e-5)

    # Full physics + FK + ROM + KL loss backward gradient flow
    vae.train()
    losses = vae.compute_loss(root, rot6d, face, contact_word=contact_word)
    assert torch.isfinite(losses["total"])
    losses["total"].backward()

    grads_present = 0
    for name, p in vae.named_parameters():
        assert p.grad is not None, f"Missing gradient on {name}"
        assert torch.isfinite(p.grad).all(), f"Non-finite gradient on {name}"
        if p.grad.abs().sum().item() > 0:
            grads_present += 1
    assert grads_present == sum(1 for _ in vae.parameters())


# ---------------------------------------------------------------------------
# 6. Stage 2 Duration-Conditioned Chunk Flow Matching Head (C1 & C2)
# ---------------------------------------------------------------------------


def test_stage2_cfm_default_30m_config_and_tapered_mask() -> None:
    cfg_yaml = yaml.safe_load((MODEL_ROOT / "configs" / "stage2_pilot.yaml").read_text(encoding="utf-8"))
    cfg_c1 = CFMConfig.from_dict(cfg_yaml["model"])
    head_c1 = ChunkFlowMatchingHead(cfg_c1)
    c1_counts = head_c1.count_parameters()
    assert 28_000_000 <= c1_counts["total"] <= 34_000_000, f"Unexpected C1 param count: {c1_counts}"

    cfg_c2 = CFMConfig.from_dict({**cfg_yaml["model"], "mode": "so3_tangent"})
    head_c2 = ChunkFlowMatchingHead(cfg_c2)
    c2_counts = head_c2.count_parameters()
    assert 28_000_000 <= c2_counts["total"] <= 34_000_000, f"Unexpected C2 param count: {c2_counts}"

    # Verify SignRR raised-cosine tapered stroke mask
    tmask = make_tapered_stroke_mask(seq_len=16, stroke_start=6, stroke_end=11, taper_frames=3)
    assert tmask.shape == (16, 1)
    assert (tmask[:3] == 0.0).all()
    assert (tmask[3:6] > 0.0).all() and (tmask[3:6] < 1.0).all()
    assert (tmask[6:11] == 1.0).all()
    assert (tmask[11:14] > 0.0).all() and (tmask[11:14] < 1.0).all()
    assert (tmask[14:] == 0.0).all()


def test_stage2_cfm_euclidean_fk_train_and_sample() -> None:
    torch.manual_seed(202)
    vae = MotionVAE(MotionVAEConfig(d_model=64, d_ff=128, n_heads=4, num_enc_layers=1, num_dec_layers=1))
    cfm = ChunkFlowMatchingHead(CFMConfig.small(mode="euclidean_fk"))

    B, T, L = 2, 12, 10
    cond_tokens = torch.randn(B, L, 128)
    cond_mask = torch.ones(B, L, dtype=torch.bool)
    discourse_state = torch.randn(B, 32)

    root = torch.randn(B, T, 3) * 0.05
    rot6d = identity_rot6d(B, T)
    face = torch.rand(B, T, NUM_FACE_CHANNELS)
    with torch.no_grad():
        target_latents = vae.encode(root, rot6d, face, sample_posterior=False).mu

    anchor_mask = make_tapered_stroke_mask(T, 4, 8, taper_frames=2).unsqueeze(0).expand(B, T, 1)
    anchor_latents = target_latents + 0.05 * torch.randn_like(target_latents)
    contact_word = torch.full((B, T), 0x0101, dtype=torch.int64)

    losses = cfm.compute_loss(
        cond_tokens,
        target_latents=target_latents,
        target_root_xyz=root,
        target_rot=rot6d,
        target_face_weights=face,
        vae=vae,
        target_duration_frames=torch.tensor([12.0, 10.0]),
        discourse_state=discourse_state,
        anchor_latents=anchor_latents,
        anchor_mask=anchor_mask,
        cond_mask=cond_mask,
        contact_word=contact_word,
    )
    assert torch.isfinite(losses["total"])
    assert "fm_loss" in losses and "duration_loss" in losses and "phys_penetration" in losses
    losses["total"].backward()

    for name, p in cfm.named_parameters():
        assert p.grad is not None, f"Missing grad on {name}"
        assert torch.isfinite(p.grad).all(), f"Non-finite grad on {name}"

    # 4-step and 8-step ODE sampling (Euler and Midpoint) -> valid orthonormal rotations & zero NaNs
    cfm.eval()
    vae.eval()
    for steps, solver in ((4, "euler"), (8, "euler"), (4, "midpoint")):
        sampled = cfm.sample(
            cond_tokens,
            duration_frames=T,
            num_steps=steps,
            solver=solver,
            discourse_state=discourse_state,
            anchor_latents=anchor_latents,
            anchor_mask=anchor_mask,
            cond_mask=cond_mask,
            vae=vae,
        )
        assert sampled.latents is not None and sampled.latents.shape == (B, T, 112)
        assert sampled.root_xyz is not None and torch.isfinite(sampled.root_xyz).all()
        assert sampled.rot_mats is not None and sampled.rot_mats.shape == (B, T, NUM_BONES, 3, 3)
        _assert_orthonormal_so3(sampled.rot_mats, atol=1e-4)
        assert sampled.face_weights is not None
        assert (sampled.face_weights >= 0.0).all() and (sampled.face_weights <= 1.0).all()

    # Also test automatic duration prediction during sampling (duration_frames=None)
    auto_sampled = cfm.sample(cond_tokens, duration_frames=None, num_steps=4, vae=vae)
    assert auto_sampled.rot_mats is not None
    _assert_orthonormal_so3(auto_sampled.rot_mats, atol=1e-4)


def test_stage2_cfm_so3_tangent_train_near_pi_and_sample() -> None:
    torch.manual_seed(303)
    cfm = ChunkFlowMatchingHead(CFMConfig.small(mode="so3_tangent"))

    B, T, L = 2, 12, 8
    cond_tokens = torch.randn(B, L, 128)
    discourse_state = torch.randn(B, 32)
    root = torch.randn(B, T, 3) * 0.05
    R_target = random_so3(B, T, NUM_BONES)
    # Inject exact 180-deg (pi) rotations to stress-test near-pi SO(3) log/exp flow!
    R_target[0, 0, 0] = _axis_angle_mat((1, 0, 0), 180.0)
    R_target[0, 1, 5] = _axis_angle_mat((0, 1, 0), 180.0)
    R_target[1, 2, 9] = _axis_angle_mat((0, 0, 1), 180.0)
    face = torch.rand(B, T, NUM_FACE_CHANNELS)

    anchor_mask = make_tapered_stroke_mask(T, 3, 9, taper_frames=2).unsqueeze(0).expand(B, T, 1)
    anchor_flat = pack_flat_frame(root, matrix_to_rot6d(R_target), face)

    losses = cfm.compute_loss(
        cond_tokens,
        target_root_xyz=root,
        target_rot=R_target,
        target_face_weights=face,
        target_duration_frames=torch.tensor([12.0, 12.0]),
        discourse_state=discourse_state,
        anchor_latents=anchor_flat,
        anchor_mask=anchor_mask,
    )
    assert torch.isfinite(losses["total"])
    assert torch.isfinite(losses["so3_loss"])
    losses["total"].backward()

    for name, p in cfm.named_parameters():
        assert p.grad is not None, f"Missing grad on {name}"
        assert torch.isfinite(p.grad).all(), f"Non-finite grad on {name}"

    # 4-step and 8-step Lie-group ODE sampling (Euler and Midpoint)
    cfm.eval()
    for steps, solver in ((4, "euler"), (8, "euler"), (4, "midpoint"), (8, "midpoint")):
        sampled = cfm.sample(
            cond_tokens,
            duration_frames=T,
            num_steps=steps,
            solver=solver,
            discourse_state=discourse_state,
            anchor_latents=anchor_flat,
            anchor_mask=anchor_mask,
        )
        assert sampled.root_xyz is not None and sampled.root_xyz.shape == (B, T, 3)
        assert torch.isfinite(sampled.root_xyz).all()
        assert sampled.rot6d is not None and sampled.rot6d.shape == (B, T, NUM_BONES, 6)
        assert sampled.rot_mats is not None and sampled.rot_mats.shape == (B, T, NUM_BONES, 3, 3)
        _assert_orthonormal_so3(sampled.rot_mats, atol=1e-4)
        assert sampled.face_weights is not None
        assert (sampled.face_weights >= 0.0).all() and (sampled.face_weights <= 1.0).all()
        # Verify FK bone lengths remain exact on sampled rotations!
        pos = forward_kinematics(sampled.root_xyz, sampled.rot6d)
        assert torch.isfinite(pos).all()


def test_bf16_mixed_precision_stability() -> None:
    """Ensure Stage 1 VAE and Stage 2 CFM (C1 & C2) stay strictly finite under Spark BF16."""
    torch.manual_seed(404)
    B, T, L = 2, 8, 6
    root = (torch.randn(B, T, 3) * 0.05).to(torch.bfloat16)
    rot6d = identity_rot6d(B, T, dtype=torch.bfloat16)
    face = torch.rand(B, T, NUM_FACE_CHANNELS, dtype=torch.bfloat16)
    cond = torch.randn(B, L, 128, dtype=torch.bfloat16)

    vae = MotionVAE(
        MotionVAEConfig(d_model=64, d_ff=128, n_heads=4, num_enc_layers=1, num_dec_layers=1)
    ).to(torch.bfloat16)
    vae_losses = vae.compute_loss(root, rot6d, face)
    assert torch.isfinite(vae_losses["total"])
    vae_losses["total"].backward()

    cfm_c2 = ChunkFlowMatchingHead(CFMConfig.small(mode="so3_tangent")).to(torch.bfloat16)
    c2_losses = cfm_c2.compute_loss(
        cond, target_root_xyz=root, target_rot=rot6d, target_face_weights=face
    )
    assert torch.isfinite(c2_losses["total"])
    c2_losses["total"].backward()

    cfm_c2.eval()
    out = cfm_c2.sample(cond, duration_frames=T, num_steps=4)
    assert out.rot_mats is not None
    _assert_orthonormal_so3(out.rot_mats.float(), atol=5e-3)



def _small_vae(**kwargs):
    return MotionVAE(MotionVAEConfig(d_model=32, d_ff=64, n_heads=2, num_enc_layers=1, num_dec_layers=1, **kwargs))


def _small_cfm(mode, **kwargs):
    return ChunkFlowMatchingHead(CFMConfig(mode=mode, cond_dim=12, discourse_dim=8, d_model=32,
                                           d_ff=64, n_heads=2, num_layers=1, **kwargs))


@pytest.mark.parametrize("mode", ["euclidean_fk", "so3_tangent"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_caption_mask_zero_leak_and_zero_projected_bias(mode, dtype):
    torch.manual_seed(48)
    head = _small_cfm(mode).to(dtype).eval()
    mask = torch.tensor([[False, False, False], [True, False, True]])
    tokens = torch.randn(2, 3, 12, dtype=dtype, requires_grad=True)
    replacement = torch.randn_like(tokens) * 7
    state = torch.randn(2, 4, head.config.state_in_dim, dtype=dtype)
    time = torch.tensor([0.4, 0.6], dtype=dtype)
    duration = torch.tensor([47, 52], dtype=dtype)
    discourse = torch.randn(2, 8, dtype=dtype)
    anchors = dict(anchor_mask=torch.ones(2, 4, 1, dtype=dtype), anchor_latents=state * 0.2)
    def predict(text, valid):
        d = head.predict_duration(text, discourse, valid)
        v = head(state, time, text, duration, cond_mask=valid, discourse_state=discourse, **anchors)
        return torch.stack((d.mu_log_d, d.log_std_log_d), -1), v

    d, v = predict(tokens, mask)
    d_swap, v_swap = predict(replacement, mask)
    assert torch.equal(d[0], d_swap[0]) and torch.equal(v[0], v_swap[0])
    for output in (d, v):
        grad, = torch.autograd.grad(output.float().square().sum(), tokens, retain_graph=True)
        assert torch.isfinite(grad).all() and torch.count_nonzero(grad[~mask]) == 0
        assert grad[mask].abs().max() > 0
    assert not torch.equal(d[1], d_swap[1]) and not torch.equal(v[1], v_swap[1])
    d_empty, v_empty = predict(tokens[:, :0], mask[:, :0])
    torch.testing.assert_close(d_empty[0], d[0], atol=0, rtol=0)
    torch.testing.assert_close(v_empty[0], v[0], atol=0, rtol=0)
    with torch.no_grad():
        head.blocks[0].cross_proj.bias.add_(torch.arange(32).to(dtype) * 4)
    _, v_bias = predict(tokens, mask)
    assert torch.equal(v_bias[0], v[0])
    assert not torch.equal(v_bias[1], v[1])


@pytest.mark.parametrize("frames", [3, 52])
@pytest.mark.parametrize("path", ["vae", "euclidean_fk", "so3_tangent"])
def test_packed_face_mask_real_loss_and_gradient_parity(frames, path):
    torch.manual_seed(49)
    words = torch.tensor([[1 << 51, 0] + [(1 << 51) | 1] * (frames - 2)])
    dense = torch.zeros(1, frames, 52, dtype=torch.bool)
    dense[..., 0] = (words & 1).bool()
    dense[..., 51] = (words >> 51).bool()
    assert torch.equal(unpack_face_mask(words), dense)
    valid = torch.ones(1, frames, dtype=torch.bool)
    valid[:, -1] = False
    vae = _small_vae().eval()
    root, rot, face = torch.zeros(1, frames, 3), identity_rot6d(1, frames), torch.rand(1, frames, 52)
    tokens, latents = torch.randn(1, 3, 12), torch.randn(1, frames, 112)
    head = _small_cfm("euclidean_fk" if path == "vae" else path).eval()
    def evaluate(mask):
        torch.manual_seed(53)
        if path == "vae":
            # Capture the face branch output so the mask is tested at the predicted channels.
            model, layer = vae, vae.face_branch.out_proj
        elif path == "euclidean_fk":
            model, layer = head, vae.face_branch.out_proj
        else:
            model, layer = head, head.out_proj
        captured = []
        hook = layer.register_forward_hook(lambda mod, args, out: captured.append(out))
        try:
            if path == "vae":
                losses = model.compute_loss(root, rot, face, face_mask=mask, padding_mask=valid, sample_posterior=False)
                loss = losses["face"]
            else:
                losses = model.compute_loss(tokens, target_latents=latents, vae=vae, target_root_xyz=root,
                                            target_rot=rot, target_face_weights=face, face_mask=mask,
                                            padding_mask=valid, t=torch.tensor([0.5]))
                loss = losses["phys_face" if path == "euclidean_fk" else "face_fm_loss"]
            grad, = torch.autograd.grad(loss, captured[0])
            return loss.detach(), grad[..., -52:]
        finally:
            hook.remove()
    loss, grad = evaluate(words)
    loss_dense, grad_dense = evaluate(dense)
    assert torch.equal(loss, loss_dense) and torch.equal(grad, grad_dense)
    observed = dense & valid[..., None]
    assert torch.count_nonzero(grad[~observed]) == 0 and torch.all(grad[observed] != 0)
    assert loss.dtype == torch.float32


def test_face_mask_validation_empty_half_precision_and_none():
    for bit in range(52, 64):
        with pytest.raises(ValueError, match="Reserved"):
            unpack_face_mask(torch.tensor(1 << bit, dtype=torch.uint64))
    ref = torch.zeros(1, 3, 52, dtype=torch.float16)
    for invalid in (torch.zeros(1, 3), torch.ones(1, 3, dtype=torch.bool), torch.ones(3, 52), torch.ones(1, 1, 52)):
        with pytest.raises(ValueError):
            motion_losses._normalize_face_mask(invalid, ref, None)
    assert motion_losses._normalize_face_mask(None, ref, None).eq(1).all()
    assert motion_losses._masked_mean(ref, torch.zeros_like(ref)).item() == 0


@pytest.mark.parametrize("distal", [27, 30, 33, 36, 39, 42, 45, 48, 51, 54])
def test_isolated_terminal_tip_fk_metric_mask_and_backward(distal):
    root = torch.zeros(1, 4, 3)
    target = identity_rot6d(1, 4)
    bent = target.clone()
    bent[:, -1, distal] = matrix_to_rot6d(_axis_angle_mat((0, 0, 1), 90))
    bent.requires_grad_()
    pre = forward_kinematics(root, bent, True)
    gt = forward_kinematics(root, target, True)
    assert torch.equal(pre[0], gt[0])  # rotating a terminal articulation cannot move any pivot
    tip_delta = torch.cat(compute_all_fingertips(*pre), -2) - torch.cat(compute_all_fingertips(*gt), -2)
    displacement = tip_delta.norm(dim=-1) * 1000
    assert displacement.count_nonzero() == 1
    if distal == 30:
        assert displacement.max().item() == pytest.approx(26.8701, abs=0.001)
        one = fk_position_and_velocity_loss(root[:, -1:], bent[:, -1:], root[:, -1:], target[:, -1:])
        assert one["hand_mpjpe_mm"].item() == pytest.approx(.67175, abs=1e-4)
    with patch.object(motion_losses, "forward_kinematics_from_matrices", wraps=forward_kinematics_from_matrices) as spy:
        losses = OpenDeafMotionLoss()(root, bent, root, target)
        assert spy.call_count == 2
        cached = fk_position_and_velocity_loss(root, bent, root, target, pred_fk=pre, target_fk=gt)
        assert spy.call_count == 2
    standalone = fk_position_and_velocity_loss(root, bent, root, target)
    for key in standalone:
        torch.testing.assert_close(cached[key], standalone[key])
    assert losses["hand_mpjpe_mm"].item() == pytest.approx(displacement.max().item() / (4 * 40), abs=1e-5)
    for key in ("hand_pos", "pinch", "pinch_mae_mm", "velocity", "jerk"):
        assert cached[key].item() > 0
    losses["fk_total"].backward()
    assert torch.isfinite(bent.grad).all() and bent.grad[..., distal, :].abs().max() > 0
    mask = torch.ones(1, 4, NUM_BONES, dtype=torch.bool)
    mask[..., distal] = False
    masked = fk_position_and_velocity_loss(root, bent, root, target, bone_mask=mask)
    for key in ("hand_pos", "pinch", "pinch_mae_mm", "hand_mpjpe_mm", "velocity", "jerk"):
        assert masked[key].item() == 0


@pytest.mark.parametrize("angle,allowed", [(89, True), (90, True), (100, True), (109, True), (120, False), (-25, False)])
def test_mirrored_pip_orthogonal_projection(angle, allowed):
    for joint, sign in [(29, -1), (44, 1)]:
        rotations = identity_rot6d(1, 1)
        rotations[..., joint, :] = matrix_to_rot6d(_axis_angle_mat((0, 0, sign), angle))
        rotations.requires_grad_()
        penalty = physiological_rom_loss(rotations)["finger_hyperextension"]
        assert (penalty.item() == 0) == allowed
        penalty.backward()
        assert torch.isfinite(rotations.grad).all()


@pytest.mark.parametrize("side,sign", [("left", 1), ("right", -1)])
def test_thumb_opposition_and_hinge_splay_twist(side, sign):
    rotations = identity_rot6d(1, 1)
    # +Y on the left and -Y on the right swing the thumb along the palm towards -Z.
    for name in ("ThumbProximal", "ThumbDistal"):
        rotations[..., BONE_INDEX[side + name], :] = matrix_to_rot6d(_axis_angle_mat((0, sign, 0), 45))
    cmc = BONE_INDEX[side + "ThumbMetacarpal"]
    axis = REST_DIRECTIONS[cmc]
    rotations[..., cmc, :] = matrix_to_rot6d(_axis_angle_mat(axis, sign * 68))
    assert physiological_rom_loss(rotations)["total"].item() == 0
    for axis, angle in [((1, 0, 0), 22), ((0, 1, 0), 30), ((0, 0, 1), 180)]:
        rot = rotations.clone()
        rot[..., BONE_INDEX[side + "IndexIntermediate"], :] = matrix_to_rot6d(_axis_angle_mat(axis, angle))
        rot.requires_grad_()
        penalty = physiological_rom_loss(rot)["total"]
        assert penalty > 0
        penalty.backward()
        assert torch.isfinite(rot.grad).all()


def test_anatomical_decoder_bounds_couplings_and_mirror():
    torch.manual_seed(52)
    values = torch.randn(3, 4, 21, requires_grad=True)
    mirror = torch.diag(torch.tensor([-1., 1., 1.]))
    outputs = []
    for side, sign in (("left", 1), ("right", -1)):
        decoder = AnatomicalHand21Decoder(side)
        neutral, neutral_angles = decoder(torch.zeros_like(values))
        assert torch.equal(neutral.unflatten(-1, (15, 6)), identity_rot6d(3, 4, num_bones=15))
        assert neutral_angles.count_nonzero() == 0
        wire, angles = decoder(values)
        assert ((decoder.lo <= angles) & (angles <= decoder.hi)).all()
        cols = wire.unflatten(-1, (15, 6))
        c1, c2 = cols[..., :3], cols[..., 3:]
        raw = torch.stack((c1, c2, torch.linalg.cross(c1, c2)), -1)
        _assert_orthonormal_so3(raw)
        outputs.append(raw)
        grad, = torch.autograd.grad(wire.square().sum() + angles.sum(), values)
        assert torch.isfinite(grad).all() and grad.abs().amin() > 0
        bends = torch.zeros(1, 21)
        bends[:, [0, 3, 4, 5, 7, 8]] = 2
        bent, q = decoder(bends)
        assert q[0, 2] > 0 and q[0, 8] > 0
        R = rot6d_to_matrix(bent.reshape(15, 6))
        fingers = R[3:6] @ torch.tensor([float(sign), 0, 0])
        assert (fingers[:, 1] < 0).all() and fingers[:, 2].abs().max() < 1e-6
        # Pure PIP activation induces DIP flexion only when coupling is enabled.
        bends.zero_()
        bends[:, 7] = 3
        assert decoder(bends)[1][0, 8] > 0
        assert AnatomicalHand21Decoder(side, couple_dip=False)(bends)[1][0, 8] == 0
    torch.testing.assert_close(outputs[1], mirror @ outputs[0] @ mirror)


def test_permutations_offsets_and_vae_modes(monkeypatch):
    monkeypatch.syspath_prepend(str(REPO_ROOT / "packages" / "pose" / "python"))
    from opendeaf_pose import motion_v3 as wire

    expected_mano = (12, 13, 14, 0, 1, 2, 3, 4, 5, 9, 10, 11, 6, 7, 8)
    expected_body = (0, 3, 6, 9, 12, 15, 13, 16, 18, 20, 14, 17, 19, 21, 1, 4, 7, 10, 2, 5, 8, 11, 23, 24, 22)
    assert VRM15_FROM_MANO15 == expected_mano
    assert VRM55_FROM_SMPLX == expected_body + tuple(i + 25 for i in expected_mano) + tuple(i + 40 for i in expected_mano)
    assert sorted(VRM55_FROM_SMPLX) == list(range(55))
    left = torch.tensor([[.0184, 0, .0138], [.019, 0, 0], [.022, 0, 0], [.020, 0, 0], [.016, 0, 0]])
    torch.testing.assert_close(torch.tensor(LEFT_FINGERTIP_OFFSETS_M), left)
    torch.testing.assert_close(torch.tensor(RIGHT_FINGERTIP_OFFSETS_M), left * torch.tensor([-1, 1, 1]))
    for mode, count in (("anatomical_21", 6_472_151), ("rot6d_90", 6_489_953)):
        vae = MotionVAE(MotionVAEConfig(hand_decoder_mode=mode))
        assert sum(p.numel() for p in vae.parameters() if p.requires_grad) == count
        assert vae.left_hand_branch.in_proj.in_features == 90
        decoded = vae.decode(torch.zeros(1, 2, 112))
        assert decoded.left_hand.shape == decoded.right_hand.shape == (1, 2, 90)
        frame = wire.MotionFrame(root=decoded.root_xyz[0, 0].tolist(), rotations=decoded.rot6d[0, 0].tolist(),
                                 face=decoded.face_weights[0, 0].tolist(),
                                 bone_mask=(1 << 55) - 1, face_mask=(1 << 52) - 1)
        payload = wire.encode_frame(frame)
        assert len(payload) == 800
        torch.testing.assert_close(torch.tensor(wire.decode_frame(payload).rotations),
                                   decoded.rot6d[0, 0].detach(), rtol=5e-4, atol=1e-5)
        if mode == "anatomical_21":
            assert decoded.left_hand_angles.shape == decoded.right_hand_angles.shape == (1, 2, 21)
        else:
            assert decoded.left_hand_angles is decoded.right_hand_angles is None


@pytest.mark.parametrize("mode", ["euclidean_fk", "so3_tangent"])
@pytest.mark.parametrize("solver,window_fraction", [("euler", .75), ("midpoint", 1.)])
def test_ode_part_guidance_on_each_solver_evaluation(monkeypatch, mode, solver, window_fraction):
    head = _small_cfm(mode).eval()
    batch, frames = 2, 3
    tokens = torch.randn(batch, 2, 12)
    valid = torch.tensor([[True, False], [False, False]])
    def field(x, t, text, duration, *, cond_mask, **kwargs):
        strength = cond_mask.any(-1).view(-1, 1, 1) * 0.05
        return strength.expand(-1, x.size(1), head.config.velocity_out_dim)
    monkeypatch.setattr(head, "forward", field)
    monkeypatch.setattr(head, "_sample_so3_prior",
                        lambda b, n, **kw: torch.eye(3).expand(b, n, 55, 3, 3).clone())
    def rollout(mask):
        return head.sample(tokens, cond_mask=mask, duration_frames=frames, num_steps=4, solver=solver,
                           generator=torch.Generator().manual_seed(7))
    sample, null = rollout(valid), rollout(torch.zeros_like(valid))
    def weighted(weight):
        return .05 * (1 + window_fraction * (weight - 1))
    if mode == "euclidean_fk":
        scales = torch.tensor([1.6]*32 + [3.2]*64 + [2.2]*16)
        torch.testing.assert_close((sample.latents - null.latents)[0], weighted(scales).expand(frames, -1))
        assert torch.equal(sample.latents[1], null.latents[1])
    else:
        torch.testing.assert_close((sample.root_xyz - null.root_xyz)[0],
                                   torch.full((frames, 3), weighted(1.6)))
        scales = torch.tensor([1.6]*22 + [2.2]*3 + [3.2]*30)
        omega = weighted(scales[:, None]).expand(55, 3)
        torch.testing.assert_close(sample.rot_mats[0], so3_exp(omega).expand(frames, -1, -1, -1))
        interior = (null.face_weights[0] > .1) & (null.face_weights[0] < .8)
        assert interior.any()
        torch.testing.assert_close((sample.face_weights - null.face_weights)[0][interior],
                                   torch.full_like(null.face_weights[0][interior], weighted(2.2)))
        assert torch.equal(sample.rot_mats[1], null.rot_mats[1])


def test_minimal_pair_exact_hinge_and_collapse_floor():
    u_a, u_b = torch.eye(2)
    margin = .25
    z = torch.tensor([[.03, .08], [.8, -.3], [.1, .4]], requires_grad=True)
    vectors = (u_a.expand_as(z), u_b.expand_as(z))
    collapsed = compute_minimal_pair_separation_loss(z, z, *vectors, margin)
    assert collapsed.item() >= 2 * margin
    a, b = torch.zeros_like(z, requires_grad=True), torch.zeros_like(z, requires_grad=True)
    loss = compute_minimal_pair_separation_loss(a, b, *vectors, margin)
    assert loss.item() == 2 * margin
    loss.backward()
    assert a.grad[:, 0].max() < 0 and b.grad[:, 0].min() > 0
    assert compute_minimal_pair_separation_loss(*vectors, *vectors, margin) == 0


@pytest.mark.parametrize("mode", ["euclidean_fk", "so3_tangent"])
def test_pair_training_hook_shares_state_noise_time_and_dropout(monkeypatch, mode):
    torch.manual_seed(14)
    cfm = _small_cfm(mode, dropout=.2, caption_dropout_prob=0, anchor_dropout_prob=.5).train()
    tokens = torch.randn(2, 3, 12)
    frames = 4
    kwargs = dict(target_latents=torch.randn(2, frames, 112), target_root_xyz=torch.randn(2, frames, 3),
                  target_rot=identity_rot6d(2, frames), target_face_weights=torch.rand(2, frames, 52),
                  t=torch.tensor([.2, .7]), fk_loss_weight=0, pair_indices=torch.tensor([1, 0]),
                  anchor_latents=torch.randn(2, frames, cfm.config.state_in_dim),
                  anchor_mask=torch.ones(2, frames, 1))
    calls = []
    original = cfm.forward
    def traced(state, t, text, duration, **kw):
        calls.append((state, t, text, duration, torch.random.get_rng_state().clone()))
        return original(state, t, text, duration, **kw)
    monkeypatch.setattr(cfm, "forward", traced)
    projector = torch.nn.Linear(cfm.config.velocity_out_dim, 8, bias=False)
    losses = cfm.compute_loss(tokens, **kwargs, pair_projection=projector)
    assert len(calls) == 2
    for i in [0, 1, 3, 4]:
        assert torch.equal(calls[0][i], calls[1][i])
    assert torch.equal(calls[1][2], tokens.flip(0))
    torch.testing.assert_close(losses["total"], losses["fm_loss"] + .25*losses["duration_loss"] + .15*losses["pair_loss"])
    losses["pair_loss"].backward()
    for grad in (cfm.out_proj.weight.grad, projector.weight.grad):
        assert torch.isfinite(grad).all() and grad.abs().max() > 0
    with pytest.raises(ValueError, match="derangement"):
        cfm.compute_loss(tokens, **{**kwargs, "pair_indices": torch.arange(2)})


@pytest.mark.parametrize("responsive", [False, True])
def test_caption_intervention_detects_collapse_and_faithful_response(responsive):
    class ControlledHead(torch.nn.Module):
        def forward(self, state, time, text, duration, *, cond_mask, **kwargs):
            # Depend on motion history with exactly the same path in both arms.
            return state + responsive * (text * cond_mask[..., None]).sum(1)[:, None]

        def sample(self, text, *, duration_frames, cond_mask, generator, **kwargs):
            # Same seed must give the same additive perturbation on both arms.
            z = responsive * (text * cond_mask[..., None]).sum(1)[:, None].expand(-1, 3, -1)
            assert generator.initial_seed() == 13
            return CFMSampleOutput(duration_frames, latents=z)

    head = ControlledHead().train()
    state = torch.randn(4, 3, 2)
    mask = torch.tensor([[1, 0], [1, 0], [1, 1], [1, 1]], dtype=torch.bool)
    caps = torch.tensor([[1., 0.], [-1., 0.], [0., 1.], [0., -1.]])[:, None].repeat(1, 2, 1)
    target = (caps * mask[..., None]).sum(1)[:, None].expand(-1, 3, -1)
    args = dict(state_t=state, t=torch.full((4,), .5), cond_tokens=caps, cond_mask=mask,
                target_velocity=state + target, target_motion=CFMSampleOutput(torch.full((4,), 3.), latents=target),
                velocity_std=2., seed=13)
    metrics = evaluate_caption_intervention(head, **args)
    assert head.training
    assert metrics["null_max_abs_diff"] == 0
    assert metrics["passes_faithfulness_gate"] is responsive
    if responsive:
        assert metrics["velocity_shift_rms"] == pytest.approx(math.sqrt(5.))
        assert metrics["nll_shift"] == pytest.approx(5. / 8)
        assert metrics["velocity_win_rate"] == 1 and metrics["target_faithfulness_ratio"] == 0
    else:
        assert metrics["velocity_shift_rms"] == metrics["nll_shift"] == metrics["velocity_win_rate"] == 0
        assert metrics["target_faithfulness_ratio"] == pytest.approx(1.)
    with pytest.raises(ValueError, match="preserve caption length"):
        evaluate_caption_intervention(head, **args, foil_indices=torch.tensor([2, 3, 0, 1]))


@pytest.mark.parametrize("mode", ["euclidean_fk", "so3_tangent"])
def test_caption_intervention_real_model_frozen_encoder_and_geometry(mode):
    torch.manual_seed(16)
    cfm = _small_cfm(mode)
    vae = _small_vae().eval()
    root, rot, face = torch.randn(2, 4, 3), identity_rot6d(2, 4), torch.rand(2, 4, 52)
    target = CFMSampleOutput(torch.tensor([3., 4.]), root_xyz=root, rot6d=rot, face_weights=face)
    metrics = evaluate_caption_intervention(
        cfm, state_t=torch.randn(2, 4, cfm.config.state_in_dim), cond_tokens=torch.randn(2, 3, 12),
        target_velocity=torch.randn(2, 4, cfm.config.velocity_out_dim), target_motion=target,
        vae=vae, t=torch.full((2,), .5), num_steps=2,
        minimal_pair_targets={"locus": torch.tensor([-1, 0]), "tip": torch.tensor([1, -1]), "nmm": torch.tensor([3, 51])})
    assert metrics["null_max_abs_diff"] == 0
    assert metrics["hand_swap_mm"] > 0 and metrics["body_swap_mm"] > 0
    assert metrics["locus_delta_mm"] > 0 and metrics["tip_delta_mm"] > 0
    assert "nmm_delta" in metrics and 0 <= metrics["minimal_pair_win_rate"] <= 1
    assert all(math.isfinite(v) for v in metrics.values())
    assert cfm.training and not vae.training


def test_faithfulness_uses_ratio_of_means_and_deranged_gt():
    pred = torch.tensor([[0.], [2.], [6.]])
    gt = torch.tensor([[0.], [4.], [8.]])
    assert target_faithfulness_ratio(pred, gt, torch.tensor([1, 2, 0])).item() == pytest.approx(4/16)
    with pytest.raises(ValueError, match="permutation"):
        target_faithfulness_ratio(pred, gt, torch.tensor([0, 2, 1]))


def test_default_motion_criterion_reuse_and_per_call_overrides():
    vae, cfm = _small_vae().eval(), _small_cfm("so3_tangent").eval()
    root, rot, face = torch.zeros(1, 3, 3), identity_rot6d(1, 3), torch.zeros(1, 3, 52)
    def vae_loss(**kwargs):
        return vae.compute_loss(root, rot, face, sample_posterior=False, kl_weight=0., **kwargs)
    def cfm_loss(**kwargs):
        return cfm.compute_loss(torch.zeros(1, 2, 12), target_root_xyz=root, target_rot=rot,
                                target_face_weights=face, **kwargs)
    zero = MotionLossWeights(geodesic=0, fk=0, penetration=0, contact=0, rom=0, face=0)
    for model, loss, weight_key, total in [
        (vae, vae_loss, "loss_weights", "total"), (cfm, cfm_loss, "motion_loss_weights", "phys_total")
    ]:
        with patch.object(model.motion_criterion, "forward", wraps=model.motion_criterion.forward) as cached:
            assert loss()[total] > 0
            assert loss(**{weight_key: zero})[total] == 0
            assert loss()[total] > 0
            assert cached.call_count == 2


def test_mirrored_pad_to_pad_pinch_fixture():
    # Independent parent-local rotations, without using the anatomical decoder.
    # The thumb pad faces the index pad and the two terminal points touch.
    root = torch.zeros(1, 1, 3)
    rotations = rot6d_to_matrix(identity_rot6d(1, 1))
    y, minus_z = (0, 1, 0), (0, 0, -1)
    left_cmc = (_axis_angle_mat((.6, 0, -.8), 38.01) @ _axis_angle_mat(y, 30.17)
                @ _axis_angle_mat((.8, 0, .6), 21.24))
    digits = [left_cmc, _axis_angle_mat(y, -11.67), _axis_angle_mat(y, 39.92),
              *(_axis_angle_mat(minus_z, a) for a in (31.85, 84.39, 76.60))]
    mirror = torch.diag(torch.tensor([-1., 1., 1.]))
    rotations[..., 25:31, :, :] = torch.stack(digits)
    rotations[..., 40:46, :, :] = mirror @ torch.stack(digits) @ mirror
    pos, world = forward_kinematics_from_matrices(root, rotations, True)
    for tips, thumb, index in zip(compute_all_fingertips(pos, world), (27, 42), (30, 45)):
        assert (tips[..., 0, :] - tips[..., 1, :]).norm() < 0.0002
        # Pad normal at rest is -Y for both digits.
        assert (world[..., thumb, :, 1] * world[..., index, :, 1]).sum() < -.65
    assert physiological_rom_loss(rotations)["finger_hyperextension"].item() == 0


def test_cached_semantic_embeddings_and_clean_latent_pair_projection():
    torch.manual_seed(5)
    head = _small_cfm("euclidean_fk").eval()
    tokens = torch.randn(2, 3, 12)
    labels = torch.eye(2, requires_grad=True)
    projection = torch.nn.Linear(112, 2)
    out = head.compute_loss(tokens, target_latents=torch.randn(2, 4, 112), pair_indices=torch.tensor([1, 0]),
                            pair_representation="latent", pair_projection=projection, pair_target_embeddings=labels,
                            pair_margin=2, t=torch.tensor([.5, .4]))
    out["pair_loss"].backward()
    assert labels.grad is None
    assert projection.weight.grad.abs().max() > 0
    assert head.out_proj.weight.grad.abs().max() > 0


def test_eval_checkpoint_cli_with_cached_batch(monkeypatch, capsys):
    from opendeaf_motion.eval_collapse import main
    head = _small_cfm("euclidean_fk")
    # The CLI uses tensor-only checkpoints. Exercise its normal file-loading path.
    with TemporaryDirectory(dir=MODEL_ROOT) as directory:
        weights, data = Path(directory) / "head.pt", Path(directory) / "clips.pt"
        torch.save({"config": head.config.to_dict(), "state_dict": head.state_dict()}, weights)
        torch.save(dict(state_t=torch.randn(2, 4, 112), t=torch.tensor([.5, .25]),
                        cond_tokens=torch.randn(2, 3, 12), target_velocity=torch.randn(2, 4, 112),
                        target_motion=dict(duration_frames=torch.tensor([3., 3.]), latents=torch.randn(2, 4, 112)),
                        anchor_mask=torch.ones(2, 4, 1), anchor_latents=torch.zeros(2, 4, 112)), data)
        monkeypatch.setattr(sys, "argv", ["eval_collapse", "--cfm", str(weights), "--batch", str(data), "--steps", "2"])
        main()
        metrics = json.loads(capsys.readouterr().out)
    assert metrics["null_max_abs_diff"] == 0
    assert metrics["velocity_shift_rms"] > 0 and math.isfinite(metrics["target_faithfulness_ratio"])


def test_bounded_decoder_rom_uses_its_own_hinge_coordinates():
    vae = _small_vae().eval()
    with torch.no_grad():
        vae.left_hand_branch.out_proj.weight.zero_()
        vae.left_hand_branch.out_proj.bias[3:5].fill_(7)  # strong, in-range intrinsic thumb flexion
    root, rot, face = torch.zeros(1, 3, 3), identity_rot6d(1, 3), torch.zeros(1, 3, 52)
    samples = vae(root, rot, face, sample_posterior=False)
    free_rom = physiological_rom_loss(samples.decoded.rot6d)["finger_hyperextension"]
    assert free_rom > 0
    losses = vae.compute_loss(root, rot, face, sample_posterior=False)
    assert losses["finger_hyperextension"] == 0 and losses["rom_total"] == losses["head_neck_rom"]
    # Free rot6d predictions still receive the measured anatomical penalty.
    ablation = _small_vae(hand_decoder_mode="rot6d_90").eval()
    with torch.no_grad():
        ablation.left_hand_branch.out_proj.weight.zero_()
        ablation.left_hand_branch.out_proj.bias.copy_(samples.decoded.left_hand[0, 0])
    assert ablation.compute_loss(root, rot, face, sample_posterior=False)["finger_hyperextension"] > 0
