"""Physics, contact, and kinematic geometry losses for OpenDeaf v3.1 (``opensign.vrm55.v1``).

Implements the four Track D supervision pillars that solve torso clipping, floating
contacts, bone stretching, and unnatural head/finger articulations:
  1. :func:`rotation_geodesic_loss`: SO(3) geodesic error masked by observed bones.
  2. :func:`fk_position_and_velocity_loss`: Root-aligned body + wrist-aligned hand 3D FK
     position, temporal velocity, and jerk smoothness (calibrated in meters / mm).
  3. :func:`body_penetration_and_contact_loss`: Differentiable torso/chest elliptic-cylinder
     SDF + head/neck ellipsoid SDF that strongly penalizes any elbow, forearm, wrist, palm,
     or fingertip penetrating inside the torso/head (``SDF < 0``, ``L_pen``), while
     separately rewarding surface touch (``|SDF| ~= 0``) ONLY on channels where BOTH the
     16-bit contact word's ``known`` bit (high byte) AND ``contact`` bit (low byte) are 1.
  4. :func:`physiological_rom_loss`: Penalizes head/neck pitch > +/-28 deg, yaw > +/-45 deg,
     roll > +/-20 deg, and anatomically impossible finger hyperextension or joint twist.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from .rig import (
    CHEST_IDX,
    HEAD_IDX,
    HIPS_IDX,
    LEFT_DISTAL_INDICES,
    LEFT_FINGER_HINGE_INDICES,
    LEFT_FINGER_MCP_INDICES,
    LEFT_HAND_BONE_INDICES,
    LEFT_HAND_IDX,
    LEFT_LOWER_ARM_IDX,
    LEFT_THUMB_INDICES,
    NECK_IDX,
    NUM_BONES,
    NUM_FACE_CHANNELS,
    RIGHT_DISTAL_INDICES,
    RIGHT_FINGER_HINGE_INDICES,
    RIGHT_FINGER_MCP_INDICES,
    RIGHT_HAND_BONE_INDICES,
    RIGHT_HAND_IDX,
    RIGHT_LOWER_ARM_IDX,
    RIGHT_THUMB_INDICES,
    compute_all_fingertips,
    compute_hand_end_effectors,
    forward_kinematics_from_matrices,
    rest_directions_tensor,
    rot6d_to_matrix,
    unpack_face_mask,
    unpack_bone_mask,
    unpack_contact_word,
    vee,
)

# Body + head + eye/jaw indices for root-aligned FK supervision (0..24)
_BODY_AND_HEAD_INDICES: tuple[int, ...] = tuple(range(0, 25))


def _ensure_rot_matrices(rot: torch.Tensor) -> torch.Tensor:
    """Accept either 6D rotations ``[..., B, 6]`` or 3x3 matrices ``[..., B, 3, 3]``."""
    if rot.ndim >= 2 and rot.shape[-2:] == (3, 3):
        return rot
    if rot.shape[-1] == 6:
        return rot6d_to_matrix(rot)
    raise ValueError(f"Expected rot shape [..., 6] or [..., 3, 3], got {tuple(rot.shape)}")


def _normalize_bone_mask(
    bone_mask: torch.Tensor | None,
    batch_shape: tuple[int, ...],
    num_bones: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Convert optional bool/float ``[..., 55]`` or u64 bitmask ``[...]`` to float ``[..., 55]``."""
    if bone_mask is None:
        return torch.ones(*batch_shape, num_bones, device=device, dtype=dtype)
    if bone_mask.shape == batch_shape and not bone_mask.is_floating_point() and bone_mask.dtype != torch.bool:
        return unpack_bone_mask(bone_mask).to(device=device, dtype=dtype)
    return bone_mask.to(device=device, dtype=dtype)


def _normalize_face_mask(
    face_mask: torch.Tensor | None, reference: torch.Tensor, frame_mask: torch.Tensor | None
) -> torch.Tensor:
    """Return FP32 per-channel weights for [batch, time, 52] face supervision."""
    if reference.ndim != 3 or reference.shape[-1] != NUM_FACE_CHANNELS:
        raise ValueError("Expected face tensor of shape [B,T,52]")
    if face_mask is None:
        weights = torch.ones_like(reference, dtype=torch.float32)
    elif face_mask.shape == reference.shape[:-1]:
        weights = unpack_face_mask(face_mask).to(device=reference.device, dtype=torch.float32)
    elif face_mask.shape == reference.shape:
        weights = face_mask.to(device=reference.device, dtype=torch.float32)
    else:
        raise ValueError("Expected face_mask of shape [B,T] or [B,T,52]")
    if frame_mask is not None:
        if frame_mask.shape != reference.shape[:2]:
            raise ValueError("Expected frame_mask of shape [B,T]")
        weights = weights * frame_mask.to(weights).unsqueeze(-1)
    return weights


def _masked_mean(
    values: torch.Tensor,
    mask: torch.Tensor,
    eps: float = 1e-8,
    sample_weight: torch.Tensor | None = None,
) -> torch.Tensor:
    """Safe masked mean that returns 0.0 (with valid zero grad) when mask is empty.

    When ``sample_weight`` (shape ``[B]``) is supplied, applies per-sample weighting to
    the numerator while dividing by the unweighted valid count so low-weight timesteps
    are not renormalized back up.
    """
    if values.dtype in (torch.float16, torch.bfloat16):
        values = values.float()
    mask_f = mask.to(dtype=values.dtype, device=values.device)
    denom = mask_f.sum()
    if sample_weight is not None:
        sw = sample_weight.to(dtype=values.dtype, device=values.device).view(
            -1, *([1] * (values.ndim - 1))
        )
        return (values * mask_f * sw).sum() / denom.clamp(min=eps)
    return (values * mask_f).sum() / denom.clamp(min=eps)


def _safe_atan2(y: torch.Tensor, x: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    """Differentiable atan2 that avoids NaN gradients at the (0, 0) singularity."""
    near_zero = (x.abs() < eps) & (y.abs() < eps)
    x_safe = torch.where(near_zero, torch.full_like(x, eps), x)
    return torch.atan2(y, x_safe)


def rotation_geodesic_loss(
    pred_rot: torch.Tensor,
    target_rot: torch.Tensor,
    bone_mask: torch.Tensor | None = None,
    frame_mask: torch.Tensor | None = None,
    bone_weights: torch.Tensor | None = None,
    eps: float = 1e-6,
    *,
    sample_weight: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute masked SO(3) geodesic rotation error in radians.

    Uses ``atan2(sqrt(||vee(R_rel)||^2 + eps^2), (tr(R_rel)-1)/2) - atan2(eps, 1)``
    where ``R_rel = R_pred^T R_target`` so both ``theta = 0`` and ``theta = pi`` have
    bounded, NaN-free gradients.

    Args:
        pred_rot: Predicted rotations ``[..., 55, 6]`` or ``[..., 55, 3, 3]``.
        target_rot: Target rotations ``[..., 55, 6]`` or ``[..., 55, 3, 3]``.
        bone_mask: Optional observed bone mask ``[..., 55]`` (bool/float) or u64 bitmask ``[...]``.
        frame_mask: Optional valid frame mask ``[...]``.
        bone_weights: Optional per-bone weights ``[55]``.
        eps: Numerical smoothing floor near zero geodesic angle.

    Returns:
        Scalar mean SO(3) geodesic error in radians over observed joints and frames.
    """
    R_pred = _ensure_rot_matrices(pred_rot)
    R_tgt = _ensure_rot_matrices(target_rot)

    orig_dtype = R_pred.dtype
    if orig_dtype in (torch.float16, torch.bfloat16):
        R_pred = R_pred.float()
        R_tgt = R_tgt.float()

    R_rel = torch.matmul(R_pred.transpose(-1, -2), R_tgt)
    v = vee(R_rel)  # ||v|| = sin(theta)
    v_sq = (v * v).sum(dim=-1)
    trace = R_rel[..., 0, 0] + R_rel[..., 1, 1] + R_rel[..., 2, 2]
    cos_theta = (0.5 * (trace - 1.0)).clamp(-1.0, 1.0)

    sin_theta_smooth = torch.sqrt(v_sq + eps * eps)
    angle = (torch.atan2(sin_theta_smooth, cos_theta) - math.atan2(eps, 1.0)).clamp(min=0.0)

    batch_shape = R_pred.shape[:-3]
    num_bones = R_pred.shape[-3]
    weight = _normalize_bone_mask(bone_mask, batch_shape, num_bones, R_pred.device, R_pred.dtype)
    if frame_mask is not None:
        weight = weight * frame_mask.to(device=R_pred.device, dtype=R_pred.dtype).unsqueeze(-1)
    if bone_weights is not None:
        weight = weight * bone_weights.to(device=R_pred.device, dtype=R_pred.dtype)

    return _masked_mean(angle, weight, sample_weight=sample_weight).to(orig_dtype)


def fk_position_and_velocity_loss(
    pred_root: torch.Tensor,
    pred_rot: torch.Tensor,
    target_root: torch.Tensor,
    target_rot: torch.Tensor,
    bone_mask: torch.Tensor | None = None,
    frame_mask: torch.Tensor | None = None,
    has_3d: torch.Tensor | None = None,
    root_weight: float = 1.0,
    body_weight: float = 1.0,
    hand_weight: float = 1.5,
    velocity_weight: float = 1.0,
    jerk_weight: float = 0.5,
    jerk_reg_weight: float = 0.1,
    huber_beta: float = 0.02,
    *,
    pred_fk: tuple[torch.Tensor, torch.Tensor] | None = None,
    target_fk: tuple[torch.Tensor, torch.Tensor] | None = None,
    sample_weight: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """Differentiable 55-bone FK position, velocity, and jerk smoothness loss.

    Computes calibrated common-unit (meters / millimeters) errors:
      - Root translation error.
      - Root-aligned body & head FK error (bones 0..24 relative to ``hips``).
      - Wrist-aligned left & right hand FK error (bones 25..39 relative to ``leftHand``;
        bones 40..54 relative to ``rightHand``).
      - First-order velocity consistency (``T >= 2``) and third-order jerk consistency +
        smoothness regularization (``T >= 4``).
      - Masks Z coordinates automatically on clips where ``has_3d`` is False.

    Args:
        pred_root: ``[B, T, 3]`` predicted root translations in meters.
        pred_rot: ``[B, T, 55, 6]`` or ``[B, T, 55, 3, 3]`` predicted bone rotations.
        target_root: ``[B, T, 3]`` target root translations in meters.
        target_rot: ``[B, T, 55, 6]`` or ``[B, T, 55, 3, 3]`` target bone rotations.
        bone_mask: Optional ``[B, T, 55]`` bool/float or ``[B, T]`` u64 bitmask.
        frame_mask: Optional ``[B, T]`` valid frame mask.
        has_3d: Optional ``[B]`` or ``[B, T]`` bool mask (False masks out Z supervision).

    Returns:
        Dict with keys ``total``, ``root_pos``, ``body_pos``, ``hand_pos``, ``velocity``,
        ``jerk``, ``body_mpjpe_mm``, and ``hand_mpjpe_mm``.
    """
    if pred_fk is None:
        pred_fk = forward_kinematics_from_matrices(pred_root, _ensure_rot_matrices(pred_rot), True)
    if target_fk is None:
        target_fk = forward_kinematics_from_matrices(target_root, _ensure_rot_matrices(target_rot), True)
    pred_pos, _ = pred_fk
    target_pos, _ = target_fk
    batch_shape = pred_pos.shape[:-2]  # (B, T)
    device, dtype = pred_pos.device, pred_pos.dtype

    bmask = _normalize_bone_mask(bone_mask, batch_shape, NUM_BONES, device, dtype)
    if frame_mask is not None:
        fmask = frame_mask.to(device=device, dtype=dtype)
        bmask = bmask * fmask.unsqueeze(-1)
    else:
        fmask = torch.ones(*batch_shape, device=device, dtype=dtype)

    # Axis mask [..., 1, 3] for 2D vs 3D Z-supervision hygiene
    axis_mask = torch.ones(*batch_shape, 1, 3, device=device, dtype=dtype)
    if has_3d is not None:
        h3 = has_3d.to(device=device, dtype=dtype)
        while h3.ndim < len(batch_shape):
            h3 = h3.unsqueeze(-1)
        h3 = h3.expand(*batch_shape)
        axis_mask = torch.stack(
            (torch.ones_like(h3), torch.ones_like(h3), h3), dim=-1
        ).unsqueeze(-2)  # [..., 1, 3]

    # Root-aligned body (0..24)
    body_idx = list(_BODY_AND_HEAD_INDICES)
    pred_body = pred_pos[..., body_idx, :] - pred_pos[..., HIPS_IDX : HIPS_IDX + 1, :]
    tgt_body = target_pos[..., body_idx, :] - target_pos[..., HIPS_IDX : HIPS_IDX + 1, :]
    body_mask = bmask[..., body_idx].unsqueeze(-1) * axis_mask

    # Twenty points per wrist, including terminal phalanges. Pinches require both tips.
    hand_indices = (LEFT_HAND_BONE_INDICES, RIGHT_HAND_BONE_INDICES)
    distal_indices = (LEFT_DISTAL_INDICES, RIGHT_DISTAL_INDICES)

    def hand_features(fk):
        pos, world_rot = fk
        hands, pinches = [], []
        for pivots, wrist, tips in zip(hand_indices, (LEFT_HAND_IDX, RIGHT_HAND_IDX),
                                       compute_all_fingertips(pos, world_rot)):
            points = torch.cat((pos[..., pivots, :], tips), dim=-2)
            hands.append(points - pos[..., wrist:wrist + 1, :])
            pinches.append(torch.linalg.vector_norm((tips[..., 1:, :] - tips[..., :1, :]) * axis_mask, dim=-1))
        return torch.cat(hands, dim=-2), torch.cat(pinches, dim=-1)

    pred_hands, pred_pinches = hand_features(pred_fk)
    tgt_hands, tgt_pinches = hand_features(target_fk)
    hand_observed = torch.cat(
        [
            bmask[..., pivots + tips] * bmask[..., wrist : wrist + 1]
            for pivots, tips, wrist in zip(hand_indices, distal_indices, (LEFT_HAND_IDX, RIGHT_HAND_IDX))
        ],
        dim=-1,
    )
    hand_mask = hand_observed.unsqueeze(-1) * axis_mask
    # Apply reconstruction weights once, after intersecting temporal observations.
    tip_weights = bmask.new_tensor(([1.0] * 15 + [2.0] * 5) * 2).unsqueeze(-1)
    pinch_mask = torch.cat(
        [
            bmask[..., tips[0], None] * bmask[..., tips[1:]] * bmask[..., wrist : wrist + 1]
            for tips, wrist in zip(distal_indices, (LEFT_HAND_IDX, RIGHT_HAND_IDX))
        ],
        dim=-1,
    )
    pinch_loss = _masked_mean(
        F.smooth_l1_loss(pred_pinches, tgt_pinches, beta=huber_beta, reduction="none"),
        pinch_mask,
        sample_weight=sample_weight,
    )

    # Smooth-L1 losses in meters
    root_err = F.smooth_l1_loss(pred_root, target_root, beta=huber_beta, reduction="none")
    root_loss = _masked_mean(root_err, fmask.unsqueeze(-1) * axis_mask.squeeze(-2), sample_weight=sample_weight)

    body_err = F.smooth_l1_loss(pred_body, tgt_body, beta=huber_beta, reduction="none")
    body_loss = _masked_mean(body_err, body_mask, sample_weight=sample_weight)

    hand_err = F.smooth_l1_loss(pred_hands, tgt_hands, beta=huber_beta, reduction="none")
    hand_loss = _masked_mean(hand_err, hand_mask * tip_weights, sample_weight=sample_weight)

    # Calibrated millimeter MPJPE diagnostics (common units across body and hands)
    body_l2 = torch.sqrt((((pred_body - tgt_body) * axis_mask) ** 2).sum(dim=-1) + 1e-12)
    hand_l2 = torch.linalg.vector_norm((pred_hands - tgt_hands) * axis_mask, dim=-1)
    body_mpjpe_mm = _masked_mean(body_l2 * 1000.0, bmask[..., body_idx])
    hand_mpjpe_mm = _masked_mean(hand_l2 * 1000.0, hand_observed)

    # Temporal velocity (first difference) and jerk smoothness (third difference)
    zero = pred_pos.new_zeros(())
    if pred_pos.ndim >= 4 and pred_pos.shape[-3] >= 2:
        t_dim = -3
        # Combine root-aligned body + wrist-aligned hands for clean articulated dynamics
        pred_rel = torch.cat((pred_body, pred_hands), dim=-2)
        tgt_rel = torch.cat((tgt_body, tgt_hands), dim=-2)
        rel_mask = torch.cat((body_mask, hand_mask), dim=-2)

        temporal_weights = torch.cat((tip_weights.new_ones(len(body_idx), 1), tip_weights))
        pred_vel = pred_rel.diff(n=1, dim=t_dim)
        tgt_vel = tgt_rel.diff(n=1, dim=t_dim)
        vel_mask = rel_mask.narrow(t_dim, 1, rel_mask.shape[t_dim] - 1) * rel_mask.narrow(
            t_dim, 0, rel_mask.shape[t_dim] - 1
        )
        vel_loss = _masked_mean(
            F.smooth_l1_loss(pred_vel, tgt_vel, beta=huber_beta, reduction="none"),
            vel_mask * temporal_weights,
            sample_weight=sample_weight,
        )

        if pred_pos.shape[t_dim] >= 4:
            pred_jerk = pred_rel.diff(n=3, dim=t_dim)
            tgt_jerk = tgt_rel.diff(n=3, dim=t_dim)
            m0 = rel_mask.narrow(t_dim, 0, rel_mask.shape[t_dim] - 3)
            m1 = rel_mask.narrow(t_dim, 1, rel_mask.shape[t_dim] - 3)
            m2 = rel_mask.narrow(t_dim, 2, rel_mask.shape[t_dim] - 3)
            m3 = rel_mask.narrow(t_dim, 3, rel_mask.shape[t_dim] - 3)
            jerk_mask = m0 * m1 * m2 * m3 * temporal_weights
            jerk_match = _masked_mean(
                F.smooth_l1_loss(pred_jerk, tgt_jerk, beta=huber_beta, reduction="none"),
                jerk_mask,
                sample_weight=sample_weight,
            )
            jerk_reg = _masked_mean(
                F.smooth_l1_loss(pred_jerk, torch.zeros_like(pred_jerk), beta=huber_beta, reduction="none"),
                jerk_mask,
                sample_weight=sample_weight,
            )
            jerk_loss = jerk_match + jerk_reg_weight * jerk_reg
        else:
            jerk_loss = zero
    else:
        vel_loss = zero
        jerk_loss = zero

    total = (
        root_weight * root_loss
        + body_weight * body_loss
        + hand_weight * (hand_loss + pinch_loss)
        + velocity_weight * vel_loss
        + jerk_weight * jerk_loss
    )
    return {
        "total": total,
        "root_pos": root_loss,
        "body_pos": body_loss,
        "hand_pos": hand_loss,
        "pinch": pinch_loss,
        "pinch_mae_mm": 1000 * _masked_mean((pred_pinches - tgt_pinches).abs(), pinch_mask),
        "velocity": vel_loss,
        "jerk": jerk_loss,
        "body_mpjpe_mm": body_mpjpe_mm,
        "hand_mpjpe_mm": hand_mpjpe_mm,
    }


def torso_elliptic_cylinder_sdf(
    points: torch.Tensor,
    chest_pos: torch.Tensor,
    chest_rot: torch.Tensor,
    rx: float = 0.165,
    rz: float = 0.130,
    hy: float = 0.240,
    z_offset: float = -0.015,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Differentiable signed distance to the signer's torso/chest capped elliptic cylinder.

    Anchored to ``chest`` (index 2, rest ``y = 0.24 m`` above hips):
      - ``rx = 0.165 m`` half-width (inside shoulder joints at ``+/-0.18 m``, zero false positives).
      - ``rz = 0.130 m`` with ``z_offset = -0.015 m`` -> front sternum at ``z = +0.115 m``,
        back at ``z = -0.145 m``.
      - ``hy = 0.240 m`` -> spans hips (``y_local = -0.24``) to neck base (``y_local = +0.24``).

    Args:
        points: Query world coordinates ``[..., N, 3]`` in meters.
        chest_pos: World position of ``chest`` bone ``[..., 3]``.
        chest_rot: World rotation matrix of ``chest`` bone ``[..., 3, 3]``.

    Returns:
        Signed distance in meters, shape ``[..., N]`` (``< 0`` inside torso, ``= 0`` surface, ``> 0`` outside).
    """
    rel = points - chest_pos.unsqueeze(-2)
    # Transform into chest local frame: q_local = R_chest^T @ (q - p_chest)
    local = torch.einsum("...ji,...nj->...ni", chest_rot, rel)

    x = local[..., 0]
    y = local[..., 1]
    z = local[..., 2] - z_offset

    ux = x / rx
    uz = z / rz
    r_min = min(rx, rz)

    k0 = torch.sqrt(ux * ux + uz * uz + eps * eps)
    k1 = torch.sqrt((ux / rx) ** 2 + (uz / rz) ** 2 + (eps / r_min) ** 2)
    d_rad = k0 * (k0 - 1.0) / k1

    d_y = y.abs() - hy

    outside = torch.sqrt(F.relu(d_rad).pow(2) + F.relu(d_y).pow(2) + eps * eps) - eps
    inside = torch.minimum(torch.maximum(d_rad, d_y), torch.zeros_like(d_rad))
    return outside + inside


def _ellipsoid_sdf(
    local_points: torch.Tensor,
    center: tuple[float, float, float],
    radii: tuple[float, float, float],
    eps: float = 1e-6,
) -> torch.Tensor:
    """Gradient-normalized differentiable 3D ellipsoid SDF in local bone coordinates."""
    cx, cy, cz = center
    rx, ry, rz = radii
    r_min = min(rx, ry, rz)

    ux = (local_points[..., 0] - cx) / rx
    uy = (local_points[..., 1] - cy) / ry
    uz = (local_points[..., 2] - cz) / rz

    k0 = torch.sqrt(ux * ux + uy * uy + uz * uz + eps * eps)
    k1 = torch.sqrt((ux / rx) ** 2 + (uy / ry) ** 2 + (uz / rz) ** 2 + (eps / r_min) ** 2)
    return k0 * (k0 - 1.0) / k1


def head_neck_ellipsoid_sdf(
    points: torch.Tensor,
    head_pos: torch.Tensor,
    head_rot: torch.Tensor,
    neck_pos: torch.Tensor,
    neck_rot: torch.Tensor,
    head_center: tuple[float, float, float] = (0.0, 0.085, 0.010),
    head_radii: tuple[float, float, float] = (0.082, 0.105, 0.095),
    neck_center: tuple[float, float, float] = (0.0, 0.045, 0.0),
    neck_radii: tuple[float, float, float] = (0.058, 0.055, 0.058),
    eps: float = 1e-6,
) -> torch.Tensor:
    """Differentiable union SDF of the signer's head and neck ellipsoids in meters.

    In ``opensign.vrm55.v1``, the chin sits at ``(0, 0.0, 0.075)`` in ``head`` local space
    and eyes at ``(+/-0.032, 0.09, 0.075)``; the head ellipsoid surface passes right through
    the chin and nose front (~``z = +0.076..+0.105 m``) so intentional chin/cheek contact
    achieves ``|SDF| ~= 0`` with zero penetration.

    Args:
        points: Query world coordinates ``[..., N, 3]``.
        head_pos, head_rot: ``head`` bone world pos ``[..., 3]`` & rot ``[..., 3, 3]``.
        neck_pos, neck_rot: ``neck`` bone world pos ``[..., 3]`` & rot ``[..., 3, 3]``.

    Returns:
        Signed distance in meters, shape ``[..., N]`` (``< 0`` inside head/neck).
    """
    head_local = torch.einsum("...ji,...nj->...ni", head_rot, points - head_pos.unsqueeze(-2))
    neck_local = torch.einsum("...ji,...nj->...ni", neck_rot, points - neck_pos.unsqueeze(-2))

    sdf_head = _ellipsoid_sdf(head_local, head_center, head_radii, eps=eps)
    sdf_neck = _ellipsoid_sdf(neck_local, neck_center, neck_radii, eps=eps)
    return torch.minimum(sdf_head, sdf_neck)


def body_penetration_and_contact_loss(
    root_xyz: torch.Tensor | None = None,
    rot: torch.Tensor | None = None,
    contact_word: torch.Tensor | None = None,
    frame_mask: torch.Tensor | None = None,
    *,
    positions: torch.Tensor | None = None,
    world_rotations: torch.Tensor | None = None,
    penetration_weight: float = 1.0,
    contact_weight: float = 1.0,
    quad_barrier_scale: float = 20.0,
    palm_touch_radius: float = 0.025,
    sample_weight: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """Differentiable torso/head penetration barrier + known-contact surface reward.

    Evaluates 22 upper-limb query points per frame (both elbows, 3 forearm samples per arm
    including midpoint, both wrists, both palm centers, and all 10 fingertips):
      - ``L_pen``: Strongly penalizes any point penetrating inside the torso elliptic
        cylinder OR head/neck ellipsoid (``SDF < 0``). Exactly zero outside or on the surface.
      - ``L_contact``: Rewards surface touch (``|SDF| ~= 0`` for face/torso, or
        ``|dist - palm_touch_radius| ~= 0`` for palms) ONLY on channels where BOTH the
        16-bit ``contact_word`` high-byte ``known`` bit AND low-byte ``contact`` bit are 1!
        Unknown channels (``known = 0``) and observed non-contact channels (``contact = 0``)
        incur zero contact attraction. Known separation adds a clearance hinge
        with a 15 mm margin at the own palm and 20 mm elsewhere.

    Provide either ``(root_xyz, rot)`` OR precomputed ``(positions, world_rotations)``.
    """
    if positions is None or world_rotations is None:
        if root_xyz is None or rot is None:
            raise ValueError("Provide either (root_xyz, rot) or precomputed (positions, world_rotations)")
        R_local = _ensure_rot_matrices(rot)
        positions, world_rotations = forward_kinematics_from_matrices(
            root_xyz, R_local, return_world_rotations=True
        )

    assert positions is not None and world_rotations is not None
    ee = compute_hand_end_effectors(positions, world_rotations)

    l_elbow = positions[..., LEFT_LOWER_ARM_IDX, :]
    r_elbow = positions[..., RIGHT_LOWER_ARM_IDX, :]
    l_wrist = positions[..., LEFT_HAND_IDX, :]
    r_wrist = positions[..., RIGHT_HAND_IDX, :]
    l_palm = ee["left_palm"]
    r_palm = ee["right_palm"]
    l_tips = ee["left_fingertips"]  # [..., 5, 3]
    r_tips = ee["right_fingertips"]  # [..., 5, 3]

    # Sample forearm at 1/4, 1/2 (midpoint), and 3/4 to catch arms slicing across the chest
    l_fa_25 = 0.75 * l_elbow + 0.25 * l_wrist
    l_fa_50 = ee["left_forearm_mid"]
    l_fa_75 = 0.25 * l_elbow + 0.75 * l_wrist
    r_fa_25 = 0.75 * r_elbow + 0.25 * r_wrist
    r_fa_50 = ee["right_forearm_mid"]
    r_fa_75 = 0.25 * r_elbow + 0.75 * r_wrist

    limb_pts = torch.stack(
        (
            l_elbow, l_fa_25, l_fa_50, l_fa_75, l_wrist, l_palm,
            r_elbow, r_fa_25, r_fa_50, r_fa_75, r_wrist, r_palm,
        ),
        dim=-2,
    )  # [..., 12, 3]
    all_pts = torch.cat((limb_pts, l_tips, r_tips), dim=-2)  # [..., 22, 3]

    chest_pos = positions[..., CHEST_IDX, :]
    chest_rot = world_rotations[..., CHEST_IDX, :, :]
    head_pos = positions[..., HEAD_IDX, :]
    head_rot = world_rotations[..., HEAD_IDX, :, :]
    neck_pos = positions[..., NECK_IDX, :]
    neck_rot = world_rotations[..., NECK_IDX, :, :]

    sdf_torso_all = torso_elliptic_cylinder_sdf(all_pts, chest_pos, chest_rot)  # [..., 22]
    sdf_head_all = head_neck_ellipsoid_sdf(all_pts, head_pos, head_rot, neck_pos, neck_rot)  # [..., 22]

    pen_torso = F.relu(-sdf_torso_all)
    pen_head = F.relu(-sdf_head_all)

    # Sum over penetrating query points per frame so single-limb clipping isn't diluted
    torso_cost_frame = (pen_torso + quad_barrier_scale * pen_torso.pow(2)).sum(dim=-1)
    head_cost_frame = (pen_head + quad_barrier_scale * pen_head.pow(2)).sum(dim=-1)

    batch_shape = positions.shape[:-2]
    fmask = (
        torch.ones(*batch_shape, device=positions.device, dtype=positions.dtype)
        if frame_mask is None
        else frame_mask.to(device=positions.device, dtype=positions.dtype)
    )

    torso_pen_loss = _masked_mean(torso_cost_frame, fmask, sample_weight=sample_weight)
    head_pen_loss = _masked_mean(head_cost_frame, fmask, sample_weight=sample_weight)
    pen_loss = torso_pen_loss + head_pen_loss
    valid_pen = torch.maximum(pen_torso, pen_head) * (fmask.unsqueeze(-1) > 0).to(pen_torso.dtype)
    max_pen = valid_pen.max()

    # Intentional labeled contact supervision (L_contact)
    # Channel order: [L_face, L_torso, L_opp_palm, L_own_palm, R_face, R_torso, R_opp_palm, R_own_palm]
    if contact_word is None:
        contact_loss = separation_loss = positions.new_zeros(())
    else:
        contact_bits, known_bits = unpack_contact_word(contact_word)
        active = (contact_bits & known_bits).to(device=positions.device, dtype=positions.dtype)
        active = active * fmask.unsqueeze(-1)

        # Slices for left fingertips (12..17) and right fingertips (17..22)
        sdf_head_l_tips = sdf_head_all[..., 12:17]
        sdf_head_r_tips = sdf_head_all[..., 17:22]
        sdf_torso_l_tips = sdf_torso_all[..., 12:17]
        sdf_torso_r_tips = sdf_torso_all[..., 17:22]

        # Fingertip-to-palm surface distances (using safe sqrt for smooth gradients)
        l_to_r_palm = torch.sqrt(
            ((l_tips - r_palm.unsqueeze(-2)) ** 2).sum(dim=-1) + 1e-10
        )
        l_to_l_palm = torch.sqrt(
            ((l_tips - l_palm.unsqueeze(-2)) ** 2).sum(dim=-1) + 1e-10
        )
        r_to_l_palm = torch.sqrt(
            ((r_tips - l_palm.unsqueeze(-2)) ** 2).sum(dim=-1) + 1e-10
        )
        r_to_r_palm = torch.sqrt(
            ((r_tips - r_palm.unsqueeze(-2)) ** 2).sum(dim=-1) + 1e-10
        )

        distances = torch.stack((
            sdf_head_l_tips, sdf_torso_l_tips, l_to_r_palm - palm_touch_radius, l_to_l_palm - palm_touch_radius,
            sdf_head_r_tips, sdf_torso_r_tips, r_to_l_palm - palm_touch_radius, r_to_r_palm - palm_touch_radius,
        ), dim=-2)
        chan_dist = distances.abs().amin(-1)
        contact_err = chan_dist + 10.0 * chan_dist.pow(2)
        contact_loss = _masked_mean(contact_err, active, sample_weight=sample_weight)
        margins = distances.new_tensor([0.020, 0.020, 0.020, 0.015] * 2)
        # Signed clearance: penetrating fingertips (d < 0) incur >margin shortfall & push OUTWARD!
        signed_min = distances.amin(-1)
        shortfall = F.relu(margins - signed_min)
        separated = (known_bits & ~contact_bits).to(fmask) * fmask.unsqueeze(-1)
        separation_loss = _masked_mean(
            shortfall + 10.0 * shortfall.square(), separated, sample_weight=sample_weight
        )

    total = penetration_weight * pen_loss + contact_weight * (contact_loss + separation_loss)
    return {
        "total": total,
        "penetration": pen_loss,
        "contact": contact_loss,
        "separation": separation_loss,
        "torso_penetration": torso_pen_loss,
        "head_penetration": head_pen_loss,
        "max_penetration_m": max_pen,
    }


def _extract_yxz_euler(R: torch.Tensor, eps: float = 1e-7) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Extract intrinsic YXZ Euler angles ``(pitch_x, yaw_y, roll_z)`` in radians from ``SO(3)``.

    For ``R = R_y(yaw) @ R_x(pitch) @ R_z(roll)`` in right-handed signer space
    (+X signer-left, +Y up, +Z forward):
      - ``pitch`` = nodding forward/backward about +X
      - ``yaw``   = turning left/right about +Y
      - ``roll``  = tilting ear-to-shoulder about +Z
    """
    cos_pitch_mag = torch.sqrt(R[..., 1, 0].pow(2) + R[..., 1, 1].pow(2) + eps * eps)
    pitch = _safe_atan2(-R[..., 1, 2], cos_pitch_mag, eps=eps)
    yaw = _safe_atan2(R[..., 0, 2], R[..., 2, 2], eps=eps)
    roll = _safe_atan2(R[..., 1, 0], R[..., 1, 1], eps=eps)
    return pitch, yaw, roll


def _hinge_penalty(excess: torch.Tensor) -> torch.Tensor:
    """Smooth strictly positive penalty on angular excess (radians)."""
    return excess.pow(2) + 0.5 * excess


def physiological_rom_loss(
    rot: torch.Tensor,
    bone_mask: torch.Tensor | None = None,
    frame_mask: torch.Tensor | None = None,
    head_pitch_limit_deg: float = 28.0,
    head_yaw_limit_deg: float = 45.0,
    head_roll_limit_deg: float = 20.0,
    head_weight: float = 1.0,
    finger_weight: float = 1.0,
    *,
    hand_angles_bounded: bool = False,
    sample_weight: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """Anatomical range-of-motion (ROM) constraint loss for head/neck and fingers.

    Penalizes:
      1. Head/neck pitch > +/-28 deg, yaw > +/-45 deg, roll > +/-20 deg (checked on ``neck``,
         ``head``, AND combined ``R_neck @ R_head`` so split owl-neck twists cannot hide!).
      2. Anatomically impossible finger hyperextension (bending backward toward the dorsum
         ``+Y`` past -10 deg for PIP/DIP or -20 deg for MCP), extreme over-flexion (> 110 deg),
         lateral finger dislocation, and axial finger twisting.

    Args:
        rot: Local bone rotations ``[..., 55, 6]`` or ``[..., 55, 3, 3]``.
        bone_mask: Optional observed bone mask ``[..., 55]`` or u64 bitmask ``[...]``.
        frame_mask: Optional valid frame mask ``[...]``.

    Returns:
        Dict with keys ``total``, ``head_neck_rom``, and ``finger_hyperextension``.
    """
    R = _ensure_rot_matrices(rot)
    if R.dtype in (torch.float16, torch.bfloat16):
        R = R.float()
    batch_shape = R.shape[:-3]
    device, dtype = R.device, R.dtype

    bmask = _normalize_bone_mask(bone_mask, batch_shape, NUM_BONES, device, dtype)
    if frame_mask is not None:
        bmask = bmask * frame_mask.to(device=device, dtype=dtype).unsqueeze(-1)

    # --- 1. Head & Neck ROM (+/-28 deg pitch, +/-45 deg yaw, +/-20 deg roll) ---
    pitch_lim = math.radians(head_pitch_limit_deg)
    yaw_lim = math.radians(head_yaw_limit_deg)
    roll_lim = math.radians(head_roll_limit_deg)

    R_neck = R[..., NECK_IDX, :, :]
    R_head = R[..., HEAD_IDX, :, :]
    R_combined = torch.matmul(R_neck, R_head)

    def _head_excess(mat: torch.Tensor) -> torch.Tensor:
        p, y, r = _extract_yxz_euler(mat)
        ex_p = F.relu(p.abs() - pitch_lim)
        ex_y = F.relu(y.abs() - yaw_lim)
        ex_r = F.relu(r.abs() - roll_lim)
        return _hinge_penalty(ex_p) + _hinge_penalty(ex_y) + _hinge_penalty(ex_r)

    neck_mask = bmask[..., NECK_IDX]
    head_mask = bmask[..., HEAD_IDX]
    combined_mask = neck_mask * head_mask

    head_neck_rom = (
        _masked_mean(_head_excess(R_neck), neck_mask, sample_weight=sample_weight)
        + _masked_mean(_head_excess(R_head), head_mask, sample_weight=sample_weight)
        + _masked_mean(_head_excess(R_combined), combined_mask, sample_weight=sample_weight)
    )

    if hand_angles_bounded:
        # The anatomical head sets ROM in its own intrinsic joint coordinates.
        # Re-interpreting these thumb hinges in a free-rotation opposition plane
        # would penalize poses already inside the specified decoder bounds.
        return {"total": head_weight * head_neck_rom, "head_neck_rom": head_neck_rom,
                "finger_hyperextension": head_neck_rom.new_zeros(())}

    # --- 2. Finger hyperextension, over-flexion, lateral dislocation & axial twist ---
    dirs = rest_directions_tensor(device=device, dtype=dtype)  # [55, 3]

    def _finger_group_penalty(
        indices: tuple[int, ...],
        min_flex_deg: float,
        max_flex_deg: float,
        max_splay_deg: float,
        max_twist_deg: float,
        across_palm: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        idx_list = list(indices)
        R_grp = R[..., idx_list, :, :]  # [..., K, 3, 3]
        d_rest = dirs[idx_list]  # [K, 3]
        # Rotated finger bone direction in local parent frame
        d_rot = torch.einsum("...kij,kj->...ki", R_grp, d_rest)

        tangent = dirs.new_tensor((0, 0, -1) if across_palm else (0, -1, 0))
        f = F.normalize(tangent - (tangent * d_rest).sum(-1, keepdim=True) * d_rest, dim=-1)
        side = torch.linalg.cross(d_rest, f)
        a = (d_rot * d_rest).sum(-1)
        b = (d_rot * f).sum(-1)
        c = (d_rot * side).sum(-1)
        flex = _safe_atan2(b, a)
        splay = _safe_atan2(c, torch.sqrt(a.square() + b.square() + 1e-12))

        # Swing-twist decomposition. On the transverse plane the trace and
        # antisymmetric part are (1 + a) times cos(twist) and sin(twist).
        # At an antiparallel swing the axial angle is indeterminate.
        rf = (R_grp @ f[..., None]).squeeze(-1)
        rs = (R_grp @ side[..., None]).squeeze(-1)
        twist = _safe_atan2((rf * side - rs * f).sum(-1),
                            (rf * f + rs * side).sum(-1)).abs()

        min_flex = math.radians(min_flex_deg)
        max_flex = math.radians(max_flex_deg)
        max_splay = math.radians(max_splay_deg)
        max_twist = math.radians(max_twist_deg)

        ex_hyper = F.relu(min_flex - flex)
        ex_overflex = F.relu(flex - max_flex)
        ex_splay = F.relu(splay.abs() - max_splay)
        ex_twist = F.relu(twist - max_twist)

        # Extra weight (2x) on backward hyperextension so fingers never snap backward
        pen = (
            2.0 * _hinge_penalty(ex_hyper)
            + _hinge_penalty(ex_overflex)
            + _hinge_penalty(ex_splay)
            + _hinge_penalty(ex_twist)
        )
        return pen, bmask[..., idx_list]

    mcp_pen, mcp_m = _finger_group_penalty(
        LEFT_FINGER_MCP_INDICES + RIGHT_FINGER_MCP_INDICES,
        min_flex_deg=-20.0,
        max_flex_deg=95.0,
        max_splay_deg=25.0,
        max_twist_deg=20.0,
    )
    hinge_pen, hinge_m = _finger_group_penalty(
        LEFT_FINGER_HINGE_INDICES + RIGHT_FINGER_HINGE_INDICES,
        min_flex_deg=-10.0,
        max_flex_deg=110.0,
        max_splay_deg=12.0,
        max_twist_deg=15.0,
    )
    thumb_cmc_pen, thumb_cmc_m = _finger_group_penalty(
        (LEFT_THUMB_INDICES[0], RIGHT_THUMB_INDICES[0]),
        min_flex_deg=-35.0,
        max_flex_deg=85.0,
        max_splay_deg=55.0,
        max_twist_deg=75.0,
    )
    thumb_dist_pen, thumb_dist_m = _finger_group_penalty(
        LEFT_THUMB_INDICES[1:] + RIGHT_THUMB_INDICES[1:],
        min_flex_deg=-20.0,
        max_flex_deg=95.0,
        max_splay_deg=20.0,
        max_twist_deg=20.0,
        across_palm=True,
    )

    all_finger_pen = torch.cat((mcp_pen, hinge_pen, thumb_cmc_pen, thumb_dist_pen), dim=-1)
    all_finger_mask = torch.cat((mcp_m, hinge_m, thumb_cmc_m, thumb_dist_m), dim=-1)
    finger_rom = _masked_mean(all_finger_pen, all_finger_mask, sample_weight=sample_weight)

    total = head_weight * head_neck_rom + finger_weight * finger_rom
    return {
        "total": total,
        "head_neck_rom": head_neck_rom,
        "finger_hyperextension": finger_rom,
    }


@dataclass
class MotionLossWeights:
    """Weights combining all OpenDeaf v3.1 geometry, physics, and face losses."""

    geodesic: float = 1.0
    fk: float = 2.0
    penetration: float = 2.5
    contact: float = 1.5
    rom: float = 1.0
    face: float = 1.0


class OpenSignMotionLoss(nn.Module):
    """Unified physics & geometry supervision module for Stage 1 VAE and Stage 2 CFM."""

    def __init__(self, weights: MotionLossWeights | None = None) -> None:
        super().__init__()
        self.weights = weights or MotionLossWeights()

    def forward(
        self,
        pred_root: torch.Tensor,
        pred_rot: torch.Tensor,
        target_root: torch.Tensor,
        target_rot: torch.Tensor,
        pred_face: torch.Tensor | None = None,
        target_face: torch.Tensor | None = None,
        contact_word: torch.Tensor | None = None,
        bone_mask: torch.Tensor | None = None,
        face_mask: torch.Tensor | None = None,
        frame_mask: torch.Tensor | None = None,
        has_3d: torch.Tensor | None = None,
        *,
        hand_angles_bounded: bool = False,
        sample_weight: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        R_pred = _ensure_rot_matrices(pred_rot)
        R_tgt = _ensure_rot_matrices(target_rot)

        pred_fk = forward_kinematics_from_matrices(pred_root, R_pred, return_world_rotations=True)
        target_fk = forward_kinematics_from_matrices(target_root, R_tgt, return_world_rotations=True)
        geo = rotation_geodesic_loss(
            R_pred, R_tgt, bone_mask=bone_mask, frame_mask=frame_mask, sample_weight=sample_weight
        )
        fk = fk_position_and_velocity_loss(
            pred_root,
            R_pred,
            target_root,
            R_tgt,
            bone_mask=bone_mask,
            frame_mask=frame_mask,
            has_3d=has_3d,
            pred_fk=pred_fk,
            target_fk=target_fk,
            sample_weight=sample_weight,
        )
        pen_contact = body_penetration_and_contact_loss(
            positions=pred_fk[0],
            world_rotations=pred_fk[1],
            contact_word=contact_word,
            frame_mask=frame_mask,
            sample_weight=sample_weight,
        )
        rom = physiological_rom_loss(
            R_pred,
            bone_mask=bone_mask,
            frame_mask=frame_mask,
            hand_angles_bounded=hand_angles_bounded,
            sample_weight=sample_weight,
        )

        if pred_face is not None and target_face is not None:
            face_err = F.smooth_l1_loss(pred_face.float(), target_face.float(), beta=0.05, reduction="none")
            fm = _normalize_face_mask(face_mask, pred_face, frame_mask)
            face_loss = _masked_mean(face_err, fm, sample_weight=sample_weight)
        else:
            face_loss = pred_root.new_zeros(())

        w = self.weights
        total = (
            w.geodesic * geo
            + w.fk * fk["total"]
            + w.penetration * pen_contact["penetration"]
            + w.contact * (pen_contact["contact"] + pen_contact["separation"])
            + w.rom * rom["total"]
            + w.face * face_loss
        )
        return {
            "total": total,
            "geodesic": geo,
            "fk_total": fk["total"],
            "body_mpjpe_mm": fk["body_mpjpe_mm"],
            "hand_mpjpe_mm": fk["hand_mpjpe_mm"],
            "penetration": pen_contact["penetration"],
            "max_penetration_m": pen_contact["max_penetration_m"],
            "contact": pen_contact["contact"],
            "separation": pen_contact["separation"],
            "pinch": fk["pinch"],
            "pinch_mae_mm": fk["pinch_mae_mm"],
            "rom_total": rom["total"],
            "head_neck_rom": rom["head_neck_rom"],
            "finger_hyperextension": rom["finger_hyperextension"],
            "face": face_loss,
        }
