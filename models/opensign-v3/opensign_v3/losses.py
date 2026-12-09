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
    BONE_LENGTHS_M,
    CANONICAL_FPS,
    CHEST_IDX,
    HEAD_IDX,
    HIPS_IDX,
    LEFT_DISTAL_INDICES,
    LEFT_FINGER_HINGE_INDICES,
    LEFT_FINGER_MCP_INDICES,
    LEFT_HAND_BONE_INDICES,
    LEFT_HAND_IDX,
    LEFT_LOWER_ARM_IDX,
    LEFT_SHOULDER_IDX,
    LEFT_THUMB_INDICES,
    LEFT_UPPER_ARM_IDX,
    NECK_IDX,
    NUM_BONES,
    NUM_FACE_CHANNELS,
    REST_DIRECTIONS,
    RIGHT_DISTAL_INDICES,
    RIGHT_FINGER_HINGE_INDICES,
    RIGHT_FINGER_MCP_INDICES,
    RIGHT_HAND_BONE_INDICES,
    RIGHT_HAND_IDX,
    RIGHT_LOWER_ARM_IDX,
    RIGHT_SHOULDER_IDX,
    RIGHT_THUMB_INDICES,
    RIGHT_UPPER_ARM_IDX,
    _autocast_disabled,
    _work_float_dtype,
    compute_all_fingertips,
    compute_hand_end_effectors,
    forward_kinematics_from_matrices,
    rest_directions_tensor,
    rot6d_to_matrix,
    so3_log,
    unpack_bone_mask,
    unpack_contact_word,
    unpack_face_mask,
    vee,
)

# Jaw bone index (T_24 in opensign.vrm55.v1)
_JAW_IDX: int = 24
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
    """Safe masked mean in FP32 island returning 0.0 (with valid zero grad) when mask is empty."""
    with _autocast_disabled(values):
        v = values.to(_work_float_dtype(values))
        mask_f = mask.to(dtype=v.dtype, device=v.device)
        denom = mask_f.sum()
        if sample_weight is not None:
            sw = sample_weight.to(dtype=v.dtype, device=v.device).view(
                -1, *([1] * (v.ndim - 1))
            )
            return (v * mask_f * sw).sum() / denom.clamp(min=eps)
        return (v * mask_f).sum() / denom.clamp(min=eps)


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
    """Compute masked SO(3) geodesic rotation error in radians (FP32 island)."""
    with _autocast_disabled(pred_rot):
        work_dtype = _work_float_dtype(pred_rot, target_rot)
        R_pred = _ensure_rot_matrices(pred_rot.to(work_dtype))
        R_tgt = _ensure_rot_matrices(target_rot.to(work_dtype))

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

        return _masked_mean(angle, weight, sample_weight=sample_weight)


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
    """Differentiable 55-bone FK position, velocity, and jerk smoothness loss (FP32 island)."""
    with _autocast_disabled(pred_root):
        work_dtype = _work_float_dtype(pred_root, target_root)
        pred_root_f = pred_root.to(work_dtype)
        target_root_f = target_root.to(work_dtype)
        if pred_fk is None:
            pred_fk = forward_kinematics_from_matrices(pred_root_f, _ensure_rot_matrices(pred_rot.to(work_dtype)), True)
        else:
            pred_fk = (pred_fk[0].to(work_dtype), pred_fk[1].to(work_dtype))
        if target_fk is None:
            target_fk = forward_kinematics_from_matrices(target_root_f, _ensure_rot_matrices(target_rot.to(work_dtype)), True)
        else:
            target_fk = (target_fk[0].to(work_dtype), target_fk[1].to(work_dtype))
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
        root_err = F.smooth_l1_loss(pred_root_f, target_root_f, beta=huber_beta, reduction="none")
        root_loss = _masked_mean(root_err, fmask.unsqueeze(-1) * axis_mask.squeeze(-2), sample_weight=sample_weight)

        body_err = F.smooth_l1_loss(pred_body, tgt_body, beta=huber_beta, reduction="none")
        body_loss = _masked_mean(body_err, body_mask, sample_weight=sample_weight)

        hand_err = F.smooth_l1_loss(pred_hands, tgt_hands, beta=huber_beta, reduction="none")
        hand_loss = _masked_mean(hand_err, hand_mask * tip_weights, sample_weight=sample_weight)

        # Head-relative wrist placement loss so mouth/face/roof sign locations are explicitly supervised
        wrist_idx = (LEFT_HAND_IDX, RIGHT_HAND_IDX)
        pred_hw = pred_pos[..., wrist_idx, :] - pred_pos[..., HEAD_IDX : HEAD_IDX + 1, :]
        tgt_hw = target_pos[..., wrist_idx, :] - target_pos[..., HEAD_IDX : HEAD_IDX + 1, :]
        hw_obs = bmask[..., wrist_idx] * bmask[..., HEAD_IDX : HEAD_IDX + 1]
        head_rel_wrist_loss = _masked_mean(
            F.smooth_l1_loss(pred_hw, tgt_hw, beta=huber_beta, reduction="none"),
            hw_obs.unsqueeze(-1) * axis_mask,
            sample_weight=sample_weight,
        )
        head_rel_wrist_mm = _masked_mean(
            torch.linalg.vector_norm((pred_hw - tgt_hw) * axis_mask, dim=-1) * 1000.0,
            hw_obs,
        )

        # Calibrated millimeter MPJPE diagnostics (common units across body and hands)
        body_l2 = torch.sqrt((((pred_body - tgt_body) * axis_mask) ** 2).sum(dim=-1) + 1e-12)
        hand_l2 = torch.linalg.vector_norm((pred_hands - tgt_hands) * axis_mask, dim=-1)
        body_mpjpe_mm = _masked_mean(body_l2 * 1000.0, bmask[..., body_idx])
        hand_mpjpe_mm = _masked_mean(hand_l2 * 1000.0, hand_observed)

        # Temporal velocity (first difference) and jerk smoothness (third difference)
        zero = pred_pos.new_zeros(())
        if pred_pos.ndim >= 4 and pred_pos.shape[-3] >= 2:
            t_dim = -3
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
            + hand_weight * (hand_loss + pinch_loss + 0.5 * head_rel_wrist_loss)
            + velocity_weight * vel_loss
            + jerk_weight * jerk_loss
        )
        return {
            "total": total,
            "root_pos": root_loss,
            "body_pos": body_loss,
            "hand_pos": hand_loss,
            "head_rel_wrist_pos": head_rel_wrist_loss,
            "pinch": pinch_loss,
            "pinch_mae_mm": 1000 * _masked_mean((pred_pinches - tgt_pinches).abs(), pinch_mask),
            "velocity": vel_loss,
            "jerk": jerk_loss,
            "body_mpjpe_mm": body_mpjpe_mm,
            "hand_mpjpe_mm": hand_mpjpe_mm,
            "head_rel_wrist_mm": head_rel_wrist_mm,
        }


def rounded_plate_palm_sdf(
    local_points: torch.Tensor,
    half_extents: tuple[float, float] = (0.034, 0.026),
    radius: float = 0.014,
) -> torch.Tensor:
    """Clash 5: Exact rounded-plate palm SDF in palm-local coordinates (FP32 island).

    Evaluates:
        ``phi_palm(q) = sqrt(ReLU(|x| - hx)^2 + y^2 + ReLU(|z| - hz)^2) - radius``
    with NO additive epsilon under ``sqrt`` at the center, yielding exact ``-14.000 mm``
    center depth and smooth exact finite gradients everywhere.
    """
    with _autocast_disabled(local_points):
        work_dtype = _work_float_dtype(local_points)
        q = local_points.to(work_dtype)
        hx, hz = float(half_extents[0]), float(half_extents[1])
        dx = F.relu(q[..., 0].abs() - hx)
        y = q[..., 1]
        dz = F.relu(q[..., 2].abs() - hz)
        r_sq = dx * dx + y * y + dz * dz
        is_zero = r_sq <= 1e-24
        safe_r_sq = torch.where(is_zero, torch.ones_like(r_sq), r_sq)
        dist = torch.where(is_zero, torch.zeros_like(r_sq), torch.sqrt(safe_r_sq))
        return dist - float(radius)


def exact_ellipsoid_sdf(
    local_points: torch.Tensor,
    center: tuple[float, float, float] = (0.0, 0.0, 0.0),
    radii: tuple[float, float, float] = (0.044, 0.028, 0.034),
    *,
    num_iters: int = 18,
) -> torch.Tensor:
    """Clash 5: Safeguarded monotone Newton exact Euclidean 3D ellipsoid SDF (FP32 island).

    Computes exact closest surface point ``x*`` and outward unit normal ``n*`` under
    ``torch.no_grad()`` using Eberly's safeguarded Newton-bisection solver (handling interior
    symmetry-plane evolute degeneracies cleanly), then evaluates ``n*^T (p - sg[x*])``.
    By the Envelope Theorem, this yields exact Euclidean signed distance AND exact unit
    outward gradient ``||grad phi|| == 1`` everywhere — including right on the surface and
    under FP16/BF16 callers without NaNs.
    """
    with _autocast_disabled(local_points):
        device = local_points.device
        work_dtype = _work_float_dtype(local_points)
        p = local_points.to(work_dtype) - torch.tensor(center, device=device, dtype=work_dtype)
        radii_t = torch.tensor(radii, device=device, dtype=work_dtype)

        order = torch.argsort(radii_t, descending=True)
        inv_order = torch.argsort(order)
        e = radii_t[order]
        scale = e[0]
        r = e / scale  # 1.0 >= r1 >= r2 > 0
        r_sq = r * r
        tol = 1e-13 if work_dtype == torch.float64 else 1e-6

        with torch.no_grad():
            ps = p[..., order] / scale
            sgn = torch.where(ps < 0.0, -torch.ones_like(ps), torch.ones_like(ps))
            y = ps.abs()
            y0, y1, y2 = y[..., 0], y[..., 1], y[..., 2]

            f_val = (y / r).square().sum(dim=-1) - 1.0
            ry = r * y
            ry_sq = ry * ry

            outside = f_val >= 0.0
            z_zero_int = (~outside) & (y2 <= 1e-12)

            # Shift variable s = t + r2^2 > 0 to eliminate catastrophic cancellation near t = -r2^2!
            dr_sq = (r_sq - r_sq[2]).clamp(min=0.0)  # [r0^2-r2^2, r1^2-r2^2, 0] >= 0
            s_lo_ext = torch.full_like(f_val, float(r_sq[2].item()))
            s_hi_ext = torch.linalg.vector_norm(ry, dim=-1).clamp(min=float(r_sq[2].item()))
            s_lo_int = r[2] * y2
            s_hi_int = torch.full_like(f_val, float(r_sq[2].item()))

            s_lo = torch.where(outside, s_lo_ext, s_lo_int)
            s_hi = torch.where(outside, s_hi_ext, s_hi_int)
            s_lo = torch.where(z_zero_int, torch.ones_like(s_lo), s_lo)
            s_hi = torch.where(z_zero_int, torch.full_like(s_hi, 2.0), s_hi)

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
            x_3d = (r_sq * y) / (s.unsqueeze(-1) + dr_sq).clamp(min=1e-30)

            if z_zero_int.any():
                d02 = float((r_sq[0] - r_sq[2]).item())
                d12 = float((r_sq[1] - r_sq[2]).item())
                q0 = (r[0] * y0 / d02) if d02 > 1e-12 else torch.zeros_like(y0)
                q1 = (r[1] * y1 / d12) if d12 > 1e-12 else torch.zeros_like(y1)
                eq02 = (d02 <= 1e-12) & (y0 > 1e-12)
                eq12 = (d12 <= 1e-12) & (y1 > 1e-12)
                in_evolute = (~eq02) & (~eq12) & ((q0 * q0 + q1 * q1) < 1.0)

                x0_ev = (r_sq[0] * y0 / d02) if d02 > 1e-12 else torch.zeros_like(y0)
                x1_ev = (r_sq[1] * y1 / d12) if d12 > 1e-12 else torch.zeros_like(y1)
                rem = (1.0 - (x0_ev / r[0]).square() - (x1_ev / r[1]).square()).clamp(min=0.0)
                x2_ev = r[2] * torch.sqrt(rem)
                x_ev = torch.stack((x0_ev, x1_ev, x2_ev), dim=-1)

                d01 = float((r_sq[0] - r_sq[1]).item())
                y1_zero = y1 <= 1e-12
                in_ev_2d = y1_zero & (d01 > 1e-12) & ((r[0] * y0 / max(d01, 1e-12)) < 1.0)
                x0_ev2 = (r_sq[0] * y0 / d01) if d01 > 1e-12 else torch.zeros_like(y0)
                x1_ev2 = r[1] * torch.sqrt((1.0 - (x0_ev2 / r[0]).square()).clamp(min=0.0))
                x_ev2 = torch.stack((x0_ev2, x1_ev2, torch.zeros_like(y0)), dim=-1)

                r2d_sq = r_sq[:2]
                dr2d_sq = (r2d_sq - r2d_sq[1]).clamp(min=0.0)
                ry2d = ry[..., :2]
                ry2d_sq = ry_sq[..., :2]
                s2_lo = r[1] * y1
                s2_hi = torch.full_like(y1, float(r2d_sq[1].item()))
                s2_lo = torch.where(y1_zero, torch.ones_like(s2_lo), s2_lo)
                s2_hi = torch.where(y1_zero, torch.full_like(s2_hi, 2.0), s2_hi)
                s2 = s2_lo.clone()
                for _ in range(num_iters):
                    den2 = (s2.unsqueeze(-1) + dr2d_sq).clamp(min=1e-30)
                    g2 = (ry2d / den2).square().sum(dim=-1) - 1.0
                    dg2 = -2.0 * (ry2d_sq / (den2 * den2 * den2)).sum(dim=-1)
                    done2 = g2.abs() <= tol
                    s2_lo = torch.where(g2 > 0.0, s2, s2_lo)
                    s2_hi = torch.where(g2 <= 0.0, s2, s2_hi)
                    s2_new = s2 - g2 / dg2.clamp(max=-1e-30)
                    in_b2 = (s2_new >= s2_lo) & (s2_new <= s2_hi)
                    s2 = torch.where(done2, s2, torch.where(in_b2, s2_new, 0.5 * (s2_lo + s2_hi)))
                x2d_xy = (r2d_sq * y[..., :2]) / (s2.unsqueeze(-1) + dr2d_sq).clamp(min=1e-30)
                x_2d_gen = torch.cat((x2d_xy, torch.zeros_like(y0).unsqueeze(-1)), dim=-1)
                x_axis0 = torch.stack(
                    (torch.full_like(y0, float(r[0].item())), torch.zeros_like(y0), torch.zeros_like(y0)),
                    dim=-1,
                )
                x_2d = torch.where(
                    in_ev_2d.unsqueeze(-1), x_ev2, torch.where(y1_zero.unsqueeze(-1), x_axis0, x_2d_gen)
                )
                x_z0 = torch.where(in_evolute.unsqueeze(-1), x_ev, x_2d)
                x_oct = torch.where(z_zero_int.unsqueeze(-1), x_z0, x_3d)
            else:
                x_oct = x_3d

            x_signed_s = sgn * x_oct * scale
            n_s = (sgn * x_oct) / r_sq
            n_s = n_s / torch.linalg.vector_norm(n_s, dim=-1, keepdim=True).clamp(min=1e-30)
            x_star = x_signed_s[..., inv_order]
            n_star = n_s[..., inv_order]

        return (n_star * (p - x_star)).sum(dim=-1)


def _exact_ellipse_2d_sdf(
    x: torch.Tensor,
    z: torch.Tensor,
    rx: float,
    rz: float,
    num_iters: int = 16,
) -> torch.Tensor:
    """Exact 2D ellipse Euclidean SDF via shifted safeguarded Newton + Envelope Theorem."""
    work_dtype = x.dtype
    device = x.device
    radii_t = torch.tensor((rx, rz), device=device, dtype=work_dtype)
    order = torch.argsort(radii_t, descending=True)
    inv_order = torch.argsort(order)
    e = radii_t[order]
    scale = e[0]
    r = e / scale  # 1.0 >= r1 > 0
    r_sq = r * r
    dr_sq = (r_sq - r_sq[1]).clamp(min=0.0)
    tol = 1e-13 if work_dtype == torch.float64 else 1e-6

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

        s_lo_ext = torch.full_like(f_val, float(r_sq[1].item()))
        s_hi_ext = torch.linalg.vector_norm(ry, dim=-1).clamp(min=float(r_sq[1].item()))
        s_lo_int = r[1] * y1
        s_hi_int = torch.full_like(f_val, float(r_sq[1].item()))
        s_lo = torch.where(outside, s_lo_ext, s_lo_int)
        s_hi = torch.where(outside, s_hi_ext, s_hi_int)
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
            x_deg = torch.where(in_ev.unsqueeze(-1), x_ev, x_ax0)
            x_oct = torch.where(y1_zero_int.unsqueeze(-1), x_deg, x_gen)
        else:
            x_oct = x_gen

        x_signed = sgn * x_oct * scale
        n_s = (sgn * x_oct) / r_sq
        n_s = n_s / torch.linalg.vector_norm(n_s, dim=-1, keepdim=True).clamp(min=1e-30)
        x_star = x_signed[..., inv_order]
        n_star = n_s[..., inv_order]

    return (n_star * (p - x_star)).sum(dim=-1)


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
    """Differentiable exact signed distance to the signer's torso/chest capped elliptic cylinder.

    P0-04 / Clash 5 FP32 island: computes exact 2D safeguarded-Newton radial ellipse SDF
    and vertical cap distance in FP32 (preserving FP64 if all inputs are FP64) so FP16/BF16
    callers never produce NaN (exact ``-0.1300 m`` at torso center).
    """
    del eps
    with _autocast_disabled(points):
        work_dtype = _work_float_dtype(points, chest_pos, chest_rot)
        pts_f = points.to(work_dtype)
        cpos_f = chest_pos.to(work_dtype)
        crot_f = chest_rot.to(work_dtype)

        rel = pts_f - cpos_f.unsqueeze(-2)
        local = torch.einsum("...ji,...nj->...ni", crot_f, rel)

        x = local[..., 0]
        y = local[..., 1]
        z = local[..., 2] - float(z_offset)

        d_rad = _exact_ellipse_2d_sdf(x, z, rx=rx, rz=rz)
        d_y = y.abs() - float(hy)

        out_r = F.relu(d_rad)
        out_y = F.relu(d_y)
        out_sq = out_r * out_r + out_y * out_y
        is_zero = out_sq <= 1e-24
        outside = torch.where(is_zero, torch.zeros_like(out_sq), torch.sqrt(torch.where(is_zero, torch.ones_like(out_sq), out_sq)))
        inside = torch.minimum(torch.maximum(d_rad, d_y), torch.zeros_like(d_rad))
        return outside + inside


def _ellipsoid_sdf(
    local_points: torch.Tensor,
    center: tuple[float, float, float],
    radii: tuple[float, float, float],
    eps: float = 1e-6,
) -> torch.Tensor:
    """Exact differentiable 3D ellipsoid Euclidean SDF in local bone coordinates (FP32 island)."""
    del eps
    return exact_ellipsoid_sdf(local_points, center=center, radii=radii)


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
    """Differentiable exact union SDF of the signer's head and neck ellipsoids in meters (FP32 island)."""
    del eps
    with _autocast_disabled(points):
        work_dtype = _work_float_dtype(points, head_pos, head_rot, neck_pos, neck_rot)
        pts_f = points.to(work_dtype)
        head_local = torch.einsum("...ji,...nj->...ni", head_rot.to(work_dtype), pts_f - head_pos.to(work_dtype).unsqueeze(-2))
        neck_local = torch.einsum("...ji,...nj->...ni", neck_rot.to(work_dtype), pts_f - neck_pos.to(work_dtype).unsqueeze(-2))

        sdf_head = exact_ellipsoid_sdf(head_local, head_center, head_radii)
        sdf_neck = exact_ellipsoid_sdf(neck_local, neck_center, neck_radii)
        return torch.minimum(sdf_head, sdf_neck)


def jaw_ellipsoid_sdf(
    points: torch.Tensor,
    jaw_pos: torch.Tensor,
    jaw_rot: torch.Tensor,
    jaw_center: tuple[float, float, float] = (0.0, -0.036, 0.048),
    jaw_radii: tuple[float, float, float] = (0.044, 0.028, 0.034),
) -> torch.Tensor:
    """Clash 5: Exact Euclidean ellipsoid SDF for mandible/jaw attached to bone ``T_24``."""
    with _autocast_disabled(points):
        work_dtype = _work_float_dtype(points, jaw_pos, jaw_rot)
        jaw_local = torch.einsum(
            "...ji,...nj->...ni",
            jaw_rot.to(work_dtype),
            points.to(work_dtype) - jaw_pos.to(work_dtype).unsqueeze(-2),
        )
        return exact_ellipsoid_sdf(jaw_local, jaw_center, jaw_radii)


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
    """Differentiable torso/head penetration barrier + known-contact surface reward (FP32 island)."""
    ref = positions if positions is not None else root_xyz
    if ref is None:
        raise ValueError("Provide either (root_xyz, rot) or precomputed (positions, world_rotations)")

    with _autocast_disabled(ref):
        if positions is None or world_rotations is None:
            if root_xyz is None or rot is None:
                raise ValueError("Provide either (root_xyz, rot) or precomputed (positions, world_rotations)")
            work_dtype = _work_float_dtype(root_xyz, rot)
            R_local = _ensure_rot_matrices(rot.to(work_dtype))
            positions, world_rotations = forward_kinematics_from_matrices(
                root_xyz.to(work_dtype), R_local, return_world_rotations=True
            )
        else:
            work_dtype = _work_float_dtype(positions, world_rotations)
            positions = positions.to(work_dtype)
            world_rotations = world_rotations.to(work_dtype)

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

            sdf_head_l_tips = sdf_head_all[..., 12:17]
            sdf_head_r_tips = sdf_head_all[..., 17:22]
            sdf_torso_l_tips = sdf_torso_all[..., 12:17]
            sdf_torso_r_tips = sdf_torso_all[..., 17:22]

            l_to_r_palm = torch.sqrt(((l_tips - r_palm.unsqueeze(-2)) ** 2).sum(dim=-1) + 1e-10)
            l_to_l_palm = torch.sqrt(((l_tips - l_palm.unsqueeze(-2)) ** 2).sum(dim=-1) + 1e-10)
            r_to_l_palm = torch.sqrt(((r_tips - l_palm.unsqueeze(-2)) ** 2).sum(dim=-1) + 1e-10)
            r_to_r_palm = torch.sqrt(((r_tips - r_palm.unsqueeze(-2)) ** 2).sum(dim=-1) + 1e-10)

            distances = torch.stack((
                sdf_head_l_tips, sdf_torso_l_tips, l_to_r_palm - palm_touch_radius, l_to_l_palm - palm_touch_radius,
                sdf_head_r_tips, sdf_torso_r_tips, r_to_l_palm - palm_touch_radius, r_to_r_palm - palm_touch_radius,
            ), dim=-2)
            chan_dist = distances.abs().amin(-1)
            contact_err = chan_dist + 10.0 * chan_dist.pow(2)
            contact_loss = _masked_mean(contact_err, active, sample_weight=sample_weight)
            margins = distances.new_tensor([0.020, 0.020, 0.020, 0.015] * 2)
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


# ---------------------------------------------------------------------------
# Clash 5: Complete 38-Primitive, 595-Pair Exact Convex Collision Barriers
# ---------------------------------------------------------------------------

_CORE_PRIMITIVE_NAMES: tuple[str, ...] = ("torso", "neck", "head", "jaw")
_LEFT_HAND_PRIM_NAMES: tuple[str, ...] = ("left_palm",) + tuple(f"bone_{i}" for i in range(25, 40))
_RIGHT_HAND_PRIM_NAMES: tuple[str, ...] = ("right_palm",) + tuple(f"bone_{i}" for i in range(40, 55))
COLLISION_PRIMITIVES_38: tuple[str, ...] = (
    _CORE_PRIMITIVE_NAMES
    + ("left_forearm",)
    + _LEFT_HAND_PRIM_NAMES
    + ("right_forearm",)
    + _RIGHT_HAND_PRIM_NAMES
)


def _build_collision_pairs_595() -> tuple[tuple[str, str, int | None], ...]:
    """Enumerate all 595 non-adjacent upper-body & bilateral-hand collision pairs.

    Exact breakdown (``136 + 289 + 170 = 595``):
      - 136 pairs: 4 core bodies (torso, neck, head, jaw) x 34 limb/hand primitives
      - 289 pairs: 17 left (forearm + palm + 15 phalanges) x 17 right (forearm + palm + 15 phalanges)
      - 170 pairs: 2 hands x (5 own-palm vs distal phalanges + 80 cross-finger non-(prox,prox))

    Third element maps pairs that belong to one of the 8 wire ``contact_word`` channels
    (``0:L_face, 1:L_torso, 2:L_opp_palm, 3:L_own_palm, 4:R_face, 5:R_torso, 6:R_opp_palm, 7:R_own_palm``)
    so intended contacts receive ``delta_k = 3 mm`` tolerance ONLY when active.
    """
    pairs: list[tuple[str, str, int | None]] = []
    left_all = ("left_forearm",) + _LEFT_HAND_PRIM_NAMES   # 17
    right_all = ("right_forearm",) + _RIGHT_HAND_PRIM_NAMES  # 17

    # 1. Core (4) x All 34 limb/hand = 136 pairs
    for core in _CORE_PRIMITIVE_NAMES:
        for prim in left_all:
            ch = 1 if core == "torso" else (0 if core in ("head", "jaw") else None)
            pairs.append((core, prim, ch))
        for prim in right_all:
            ch = 5 if core == "torso" else (4 if core in ("head", "jaw") else None)
            pairs.append((core, prim, ch))

    # 2. Cross-side: 17 left x 17 right = 289 pairs
    for lp in left_all:
        for rp in right_all:
            ch: int | None = None
            if rp == "right_palm" and lp != "left_forearm":
                ch = 2  # L_opp_palm
            elif lp == "left_palm" and rp != "right_forearm":
                ch = 6  # R_opp_palm
            pairs.append((lp, rp, ch))

    # 3. Same-hand: 2 x (5 own-palm-distal + 80 cross-finger non-(prox,prox)) = 170 pairs
    for palm_name, base_bone, own_ch in (("left_palm", 25, 3), ("right_palm", 40, 7)):
        distals = tuple(base_bone + 3 * f + 2 for f in range(5))
        for db in distals:
            pairs.append((palm_name, f"bone_{db}", own_ch))
        for f1 in range(5):
            for f2 in range(f1 + 1, 5):
                for s1 in range(3):
                    for s2 in range(3):
                        if s1 == 0 and s2 == 0:
                            continue  # Skip adjacent-knuckle proximal-proximal
                        pairs.append((f"bone_{base_bone + 3 * f1 + s1}", f"bone_{base_bone + 3 * f2 + s2}", None))

    assert len(pairs) == 595, f"Expected exactly 595 collision pairs, got {len(pairs)}"
    return tuple(pairs)


COLLISION_PAIRS_595: tuple[tuple[str, str, int | None], ...] = _build_collision_pairs_595()


def _phalanx_radius(bone_idx: int) -> float:
    rel = bone_idx - 25 if bone_idx < 40 else bone_idx - 40
    finger = rel // 3
    seg = rel % 3
    if finger == 0:  # Thumb
        return (0.0095, 0.0085, 0.0075)[seg]
    return (0.0080, 0.0075, 0.0065)[seg]


def _segment_segment_distance_batched(
    p0: torch.Tensor, p1: torch.Tensor, q0: torch.Tensor, q1: torch.Tensor
) -> torch.Tensor:
    """Exact closest Euclidean distance between batches of 3D line segments (Danskin envelope)."""
    with torch.no_grad():
        d1 = p1 - p0
        d2 = q1 - q0
        r = p0 - q0
        a = (d1 * d1).sum(dim=-1).clamp(min=1e-12)
        e = (d2 * d2).sum(dim=-1).clamp(min=1e-12)
        f = (d2 * r).sum(dim=-1)
        b = (d1 * d2).sum(dim=-1)
        c = (d1 * r).sum(dim=-1)
        denom = a * e - b * b

        s = torch.where(denom > 1e-12, ((b * f - c * e) / denom.clamp(min=1e-12)).clamp(0.0, 1.0), torch.zeros_like(a))
        t = (b * s + f) / e
        t_neg = t < 0.0
        t_gt1 = t > 1.0
        t_clamped = t.clamp(0.0, 1.0)
        s = torch.where(t_neg, (-c / a).clamp(0.0, 1.0), torch.where(t_gt1, ((b - c) / a).clamp(0.0, 1.0), s))
        t = t_clamped

    cp = p0 + s.unsqueeze(-1) * (p1 - p0)
    cq = q0 + t.unsqueeze(-1) * (q1 - q0)
    diff = cp - cq
    dist_sq = (diff * diff).sum(dim=-1)
    is_zero = dist_sq <= 1e-24
    return torch.where(is_zero, torch.zeros_like(dist_sq), torch.sqrt(torch.where(is_zero, torch.ones_like(dist_sq), dist_sq)))


def _segment_vs_convex_sdf(
    p0: torch.Tensor,
    p1: torch.Tensor,
    radius: torch.Tensor,
    sdf_fn,
    num_iters: int = 14,
) -> torch.Tensor:
    """Per-primitive Danskin golden-section search along segment ``[p0, p1]`` (``<= 0.5 mm``)."""
    inv_phi = 0.6180339887498949
    inv_phi2 = 0.3819660112501051
    with torch.no_grad():
        a = torch.zeros(p0.shape[:-1], device=p0.device, dtype=p0.dtype)
        b = torch.ones_like(a)
        c = a + inv_phi2 * (b - a)
        d = a + inv_phi * (b - a)
        dp = p1 - p0
        fc = sdf_fn(p0 + c.unsqueeze(-1) * dp)
        fd = sdf_fn(p0 + d.unsqueeze(-1) * dp)
        for _ in range(num_iters):
            go_left = fc <= fd
            b = torch.where(go_left, d, b)
            d_new = torch.where(go_left, c, a + inv_phi * (b - a))
            a = torch.where(go_left, a, c)
            c_new = torch.where(go_left, a + inv_phi2 * (b - a), d)
            # Re-evaluate only the newly placed point
            fc_next = torch.where(go_left, sdf_fn(p0 + c_new.unsqueeze(-1) * dp), fd)
            fd_next = torch.where(go_left, fc, sdf_fn(p0 + d_new.unsqueeze(-1) * dp))
            c, d, fc, fd = c_new, d_new, fc_next, fd_next
        s_star = 0.5 * (a + b)

    q_star = p0 + s_star.unsqueeze(-1) * (p1 - p0)
    return sdf_fn(q_star) - radius


def _rect_vs_convex_sdf(
    palm_center: torch.Tensor,
    palm_rot: torch.Tensor,
    sdf_fn,
    half_extents: tuple[float, float] = (0.034, 0.026),
    palm_radius: float = 0.014,
    num_iters: int = 12,
) -> torch.Tensor:
    """Convex 2D medial rectangle optimization + Envelope Theorem against a convex body SDF."""
    hx, hz = half_extents
    with torch.no_grad():
        # Start from the best of 5 canonical points (center + 4 corners)
        u_grid = palm_center.new_tensor((0.0, -hx, hx, -hx, hx))
        v_grid = palm_center.new_tensor((0.0, -hz, -hz, hz, hz))
        local5 = torch.stack((u_grid, torch.zeros_like(u_grid), v_grid), dim=-1)  # [5, 3]
        world5 = palm_center.unsqueeze(-2) + torch.einsum("...ij,nj->...ni", palm_rot, local5)
        vals5 = sdf_fn(world5)  # [..., 5]
        best_i = vals5.argmin(dim=-1)
        u = u_grid[best_i].clone()
        v = v_grid[best_i].clone()
        step_u = torch.full_like(u, 0.5 * hx)
        step_v = torch.full_like(v, 0.5 * hz)
        ex = palm_rot[..., :, 0]
        ez = palm_rot[..., :, 2]

        def _eval_uv(uu: torch.Tensor, vv: torch.Tensor) -> torch.Tensor:
            q = palm_center + uu.unsqueeze(-1) * ex + vv.unsqueeze(-1) * ez
            return sdf_fn(q.unsqueeze(-2)).squeeze(-1)

        cur = _eval_uv(u, v)
        for _ in range(num_iters):
            up = (u + step_u).clamp(-hx, hx)
            um = (u - step_u).clamp(-hx, hx)
            vp = (v + step_v).clamp(-hz, hz)
            vm = (v - step_v).clamp(-hz, hz)
            c_up, c_um = _eval_uv(up, v), _eval_uv(um, v)
            use_up = (c_up < cur) & (c_up <= c_um)
            use_um = (c_um < cur) & (~use_up)
            u = torch.where(use_up, up, torch.where(use_um, um, u))
            cur = torch.where(use_up, c_up, torch.where(use_um, c_um, cur))

            c_vp, c_vm = _eval_uv(u, vp), _eval_uv(u, vm)
            use_vp = (c_vp < cur) & (c_vp <= c_vm)
            use_vm = (c_vm < cur) & (~use_vp)
            v = torch.where(use_vp, vp, torch.where(use_vm, vm, v))
            cur = torch.where(use_vp, c_vp, torch.where(use_vm, c_vm, cur))

            step_u = step_u * 0.55
            step_v = step_v * 0.55

    q_star = palm_center + u.unsqueeze(-1) * palm_rot[..., :, 0] + v.unsqueeze(-1) * palm_rot[..., :, 2]
    return sdf_fn(q_star.unsqueeze(-2)).squeeze(-1) - palm_radius


def _rect_vs_rect_sdf(
    c1: torch.Tensor,
    R1: torch.Tensor,
    c2: torch.Tensor,
    R2: torch.Tensor,
    half_extents: tuple[float, float] = (0.034, 0.026),
    radius: float = 0.014,
    num_iters: int = 16,
) -> torch.Tensor:
    """Alternating projection between two convex palm medial rectangles + Envelope Theorem."""
    hx, hz = half_extents
    with torch.no_grad():
        u1 = torch.zeros(c1.shape[:-1], device=c1.device, dtype=c1.dtype)
        v1 = torch.zeros_like(u1)
        u2 = torch.zeros_like(u1)
        v2 = torch.zeros_like(u1)
        for _ in range(num_iters):
            q1 = c1 + u1.unsqueeze(-1) * R1[..., :, 0] + v1.unsqueeze(-1) * R1[..., :, 2]
            loc2 = torch.einsum("...ji,...j->...i", R2, q1 - c2)
            u2 = loc2[..., 0].clamp(-hx, hx)
            v2 = loc2[..., 2].clamp(-hz, hz)
            q2 = c2 + u2.unsqueeze(-1) * R2[..., :, 0] + v2.unsqueeze(-1) * R2[..., :, 2]
            loc1 = torch.einsum("...ji,...j->...i", R1, q2 - c1)
            u1 = loc1[..., 0].clamp(-hx, hx)
            v1 = loc1[..., 2].clamp(-hz, hz)

    p1 = c1 + u1.unsqueeze(-1) * R1[..., :, 0] + v1.unsqueeze(-1) * R1[..., :, 2]
    p2 = c2 + u2.unsqueeze(-1) * R2[..., :, 0] + v2.unsqueeze(-1) * R2[..., :, 2]
    diff = p1 - p2
    d_sq = (diff * diff).sum(dim=-1)
    is_zero = d_sq <= 1e-24
    dist = torch.where(is_zero, torch.zeros_like(d_sq), torch.sqrt(torch.where(is_zero, torch.ones_like(d_sq), d_sq)))
    return dist - 2.0 * radius


def _evaluate_595_pair_sdfs(
    positions: torch.Tensor,
    world_rotations: torch.Tensor,
) -> torch.Tensor:
    """Evaluate exact signed clearances ``[..., 595]`` for all 595 enumerated pairs."""
    device, dtype = positions.device, positions.dtype
    batch_shape = positions.shape[:-2]

    # Precompute all 32 capsule segments (2 forearms + 30 phalanges)
    cap_names: tuple[str, ...] = (
        "left_forearm",
        "right_forearm",
        *(f"bone_{i}" for i in range(25, 40)),
        *(f"bone_{i}" for i in range(40, 55)),
    )
    cap_to_idx = {name: i for i, name in enumerate(cap_names)}
    p0_list: list[torch.Tensor] = [
        positions[..., LEFT_LOWER_ARM_IDX, :],
        positions[..., RIGHT_LOWER_ARM_IDX, :],
    ]
    p1_list: list[torch.Tensor] = [
        positions[..., LEFT_HAND_IDX, :],
        positions[..., RIGHT_HAND_IDX, :],
    ]
    rad_list: list[float] = [0.036, 0.036]
    for b_idx in (*range(25, 40), *range(40, 55)):
        start = positions[..., b_idx, :]
        d_vec = torch.tensor(
            [x * BONE_LENGTHS_M[b_idx] for x in REST_DIRECTIONS[b_idx]],
            device=device,
            dtype=dtype,
        )
        end = start + torch.matmul(world_rotations[..., b_idx, :, :], d_vec)
        p0_list.append(start)
        p1_list.append(end)
        rad_list.append(_phalanx_radius(b_idx))

    cap_p0 = torch.stack(p0_list, dim=-2)  # [..., 32, 3]
    cap_p1 = torch.stack(p1_list, dim=-2)  # [..., 32, 3]
    cap_r = torch.tensor(rad_list, device=device, dtype=dtype)  # [32]

    # Palm centers & frames (attached to leftHand / rightHand)
    l_palm_rot = world_rotations[..., LEFT_HAND_IDX, :, :]
    r_palm_rot = world_rotations[..., RIGHT_HAND_IDX, :, :]
    l_palm_pos = positions[..., LEFT_HAND_IDX, :] + torch.matmul(
        l_palm_rot, torch.tensor([0.045, -0.012, 0.0], device=device, dtype=dtype)
    )
    r_palm_pos = positions[..., RIGHT_HAND_IDX, :] + torch.matmul(
        r_palm_rot, torch.tensor([-0.045, -0.012, 0.0], device=device, dtype=dtype)
    )

    # Core body transforms
    chest_pos, chest_rot = positions[..., CHEST_IDX, :], world_rotations[..., CHEST_IDX, :, :]
    neck_pos, neck_rot = positions[..., NECK_IDX, :], world_rotations[..., NECK_IDX, :, :]
    head_pos, head_rot = positions[..., HEAD_IDX, :], world_rotations[..., HEAD_IDX, :, :]
    jaw_pos, jaw_rot = positions[..., _JAW_IDX, :], world_rotations[..., _JAW_IDX, :, :]

    def _torso_fn(pts: torch.Tensor) -> torch.Tensor:
        return torso_elliptic_cylinder_sdf(pts, chest_pos, chest_rot)

    def _neck_fn(pts: torch.Tensor) -> torch.Tensor:
        loc = torch.einsum("...ji,...nj->...ni", neck_rot, pts - neck_pos.unsqueeze(-2))
        return exact_ellipsoid_sdf(loc, (0.0, 0.045, 0.0), (0.058, 0.055, 0.058))

    def _head_fn(pts: torch.Tensor) -> torch.Tensor:
        loc = torch.einsum("...ji,...nj->...ni", head_rot, pts - head_pos.unsqueeze(-2))
        return exact_ellipsoid_sdf(loc, (0.0, 0.085, 0.010), (0.082, 0.105, 0.095))

    def _jaw_fn(pts: torch.Tensor) -> torch.Tensor:
        return jaw_ellipsoid_sdf(pts, jaw_pos, jaw_rot)

    def _l_palm_fn(pts: torch.Tensor) -> torch.Tensor:
        loc = torch.einsum("...ji,...nj->...ni", l_palm_rot, pts - l_palm_pos.unsqueeze(-2))
        return rounded_plate_palm_sdf(loc)

    def _r_palm_fn(pts: torch.Tensor) -> torch.Tensor:
        loc = torch.einsum("...ji,...nj->...ni", r_palm_rot, pts - r_palm_pos.unsqueeze(-2))
        return rounded_plate_palm_sdf(loc)

    core_fns = {"torso": _torso_fn, "neck": _neck_fn, "head": _head_fn, "jaw": _jaw_fn}
    palm_fns = {"left_palm": _l_palm_fn, "right_palm": _r_palm_fn}

    # Partition all 595 pairs by primitive type for fully batched evaluation
    cap_cap_slots: list[int] = []
    cap_cap_a: list[int] = []
    cap_cap_b: list[int] = []
    core_cap_groups: dict[str, tuple[list[int], list[int]]] = {k: ([], []) for k in core_fns}
    palm_cap_groups: dict[str, tuple[list[int], list[int]]] = {k: ([], []) for k in palm_fns}
    core_palm_pairs: list[tuple[int, str, str]] = []
    palm_palm_slot: int | None = None

    for pair_idx, (a, b, _) in enumerate(COLLISION_PAIRS_595):
        if a in core_fns:
            if b in cap_to_idx:
                core_cap_groups[a][0].append(pair_idx)
                core_cap_groups[a][1].append(cap_to_idx[b])
            else:
                core_palm_pairs.append((pair_idx, a, b))
        elif a in palm_fns and b in palm_fns:
            palm_palm_slot = pair_idx
        elif a in palm_fns and b in cap_to_idx:
            palm_cap_groups[a][0].append(pair_idx)
            palm_cap_groups[a][1].append(cap_to_idx[b])
        elif b in palm_fns and a in cap_to_idx:
            palm_cap_groups[b][0].append(pair_idx)
            palm_cap_groups[b][1].append(cap_to_idx[a])
        else:
            cap_cap_slots.append(pair_idx)
            cap_cap_a.append(cap_to_idx[a])
            cap_cap_b.append(cap_to_idx[b])

    pair_sdfs_list: list[torch.Tensor | None] = [None] * len(COLLISION_PAIRS_595)

    # 1. Batched capsule-capsule pairs (416 pairs in one call!)
    if cap_cap_slots:
        ia = torch.tensor(cap_cap_a, device=device, dtype=torch.long)
        ib = torch.tensor(cap_cap_b, device=device, dtype=torch.long)
        d_cc = _segment_segment_distance_batched(
            cap_p0[..., ia, :], cap_p1[..., ia, :], cap_p0[..., ib, :], cap_p1[..., ib, :]
        ) - (cap_r[ia] + cap_r[ib])
        for k, slot in enumerate(cap_cap_slots):
            pair_sdfs_list[slot] = d_cc[..., k]

    # 2. Batched core-vs-capsule pairs (4 x 32 = 128 pairs, 4 batched golden-section calls!)
    for core_name, (slots, c_ids) in core_cap_groups.items():
        if not slots:
            continue
        ci = torch.tensor(c_ids, device=device, dtype=torch.long)
        d_sc = _segment_vs_convex_sdf(cap_p0[..., ci, :], cap_p1[..., ci, :], cap_r[ci], core_fns[core_name])
        for k, slot in enumerate(slots):
            pair_sdfs_list[slot] = d_sc[..., k]

    # 3. Batched palm-vs-capsule pairs (2 x 21 = 42 pairs, 2 batched golden-section calls!)
    for palm_name, (slots, c_ids) in palm_cap_groups.items():
        if not slots:
            continue
        ci = torch.tensor(c_ids, device=device, dtype=torch.long)
        d_pc = _segment_vs_convex_sdf(cap_p0[..., ci, :], cap_p1[..., ci, :], cap_r[ci], palm_fns[palm_name])
        for k, slot in enumerate(slots):
            pair_sdfs_list[slot] = d_pc[..., k]

    # 4. Core-vs-palm pairs (8 pairs)
    for slot, core_name, palm_name in core_palm_pairs:
        p_pos, p_rot = (l_palm_pos, l_palm_rot) if palm_name == "left_palm" else (r_palm_pos, r_palm_rot)
        pair_sdfs_list[slot] = _rect_vs_convex_sdf(p_pos, p_rot, core_fns[core_name])

    # 5. Palm-vs-palm pair (1 pair)
    if palm_palm_slot is not None:
        pair_sdfs_list[palm_palm_slot] = _rect_vs_rect_sdf(l_palm_pos, l_palm_rot, r_palm_pos, r_palm_rot)

    assert all(x is not None for x in pair_sdfs_list)
    return torch.stack([x for x in pair_sdfs_list if x is not None], dim=-1).reshape(*batch_shape, 595)


def exact_595_pair_collision_loss(
    root_xyz: torch.Tensor | None = None,
    rot: torch.Tensor | None = None,
    *,
    positions: torch.Tensor | None = None,
    world_rotations: torch.Tensor | None = None,
    contact_word: torch.Tensor | None = None,
    intended_contact_mask: torch.Tensor | None = None,
    contact_tolerance_m: float = 0.003,
    quad_barrier_scale: float = 20.0,
    swept: bool = False,
    frame_mask: torch.Tensor | None = None,
    sample_weight: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """Clash 5: Complete 595-pair exact convex collision barrier ``rho([-phi_k - delta_k]_+)``.

    Uses per-pair hinge barrier ``rho(u) = u + 20 u^2`` with tolerance ``delta_k = 3 mm``
    STRICTLY on intended active contact pairs (zero elsewhere), replacing unnormalized softmin
    so exact surface touches incur exact ``0.0`` loss and T-pose incurs ``0 / 595`` false positives.
    """
    ref = positions if positions is not None else root_xyz
    if ref is None:
        raise ValueError("Provide either (root_xyz, rot) or precomputed (positions, world_rotations)")

    with _autocast_disabled(ref):
        if positions is None or world_rotations is None:
            if root_xyz is None or rot is None:
                raise ValueError("Provide either (root_xyz, rot) or precomputed (positions, world_rotations)")
            work_dtype = _work_float_dtype(root_xyz, rot)
            R_local = _ensure_rot_matrices(rot.to(work_dtype))
            positions, world_rotations = forward_kinematics_from_matrices(
                root_xyz.to(work_dtype), R_local, return_world_rotations=True
            )
        else:
            work_dtype = _work_float_dtype(positions, world_rotations)
            positions = positions.to(work_dtype)
            world_rotations = world_rotations.to(work_dtype)

        assert positions is not None and world_rotations is not None
        pair_sdfs = _evaluate_595_pair_sdfs(positions, world_rotations)  # [..., 595]

        # Build per-pair tolerance delta_k (3 mm ONLY on intended contacts!)
        delta = torch.zeros_like(pair_sdfs)
        if intended_contact_mask is not None:
            delta = intended_contact_mask.to(device=pair_sdfs.device, dtype=pair_sdfs.dtype) * float(contact_tolerance_m)
        elif contact_word is not None:
            c_bits, k_bits = unpack_contact_word(contact_word)
            active_ch = (c_bits & k_bits).to(device=pair_sdfs.device, dtype=pair_sdfs.dtype)  # [..., 8]
            ch_map = torch.tensor(
                [-1 if ch is None else ch for _, _, ch in COLLISION_PAIRS_595],
                device=pair_sdfs.device,
                dtype=torch.long,
            )
            has_ch = ch_map >= 0
            gathered = active_ch[..., ch_map.clamp(min=0)]
            delta = torch.where(has_ch, gathered * float(contact_tolerance_m), torch.zeros_like(gathered))

        pen = F.relu(-pair_sdfs - delta)
        barrier = pen + float(quad_barrier_scale) * pen.square()
        frame_cost = barrier.sum(dim=-1)

        if swept and positions.ndim >= 4 and positions.shape[-3] >= 2:
            # Evaluate between-frame midpoint geometry to catch fast-stroke tunneling
            mid_pos = 0.5 * (positions[..., :-1, :, :] + positions[..., 1:, :, :])
            r_prev = world_rotations[..., :-1, :, :, :]
            r_next = world_rotations[..., 1:, :, :, :]
            # Midpoint orientation via rot6d linear blend + exact orthogonal projection
            mid_rot = rot6d_to_matrix(0.5 * (torch.cat((r_prev[..., :, 0], r_prev[..., :, 1]), dim=-1)
                                             + torch.cat((r_next[..., :, 0], r_next[..., :, 1]), dim=-1)))
            mid_sdfs = _evaluate_595_pair_sdfs(mid_pos, mid_rot)
            mid_delta = 0.5 * (delta[..., :-1, :] + delta[..., 1:, :])
            mid_pen = F.relu(-mid_sdfs - mid_delta)
            mid_cost = (mid_pen + float(quad_barrier_scale) * mid_pen.square()).sum(dim=-1)
            pad_zero = torch.zeros_like(frame_cost[..., :1])
            frame_cost = frame_cost + torch.cat((mid_cost, pad_zero), dim=-1)

        batch_shape = positions.shape[:-2]
        fmask = (
            torch.ones(*batch_shape, device=positions.device, dtype=positions.dtype)
            if frame_mask is None
            else frame_mask.to(device=positions.device, dtype=positions.dtype)
        )
        total = _masked_mean(frame_cost, fmask, sample_weight=sample_weight)
        valid_mask = (fmask > 0).unsqueeze(-1)
        valid_pen = torch.where(valid_mask, pen, torch.zeros_like(pen))
        num_penetrating = (valid_pen > 0.0).sum()
        max_pen = valid_pen.max()

        return {
            "total": total,
            "pair_sdfs": pair_sdfs,
            "pair_penetrations": pen,
            "num_penetrating": num_penetrating,
            "max_penetration_m": max_pen,
            "num_pairs": torch.tensor(595, device=positions.device, dtype=torch.int64),
        }


# ---------------------------------------------------------------------------
# P0-01: Nearest-Feasible-Orientation Chordal ROM Loss (SO(3) + S^2 Finger)
# ---------------------------------------------------------------------------


def _rot_x(a: torch.Tensor) -> torch.Tensor:
    c, s = a.cos(), a.sin()
    z, o = torch.zeros_like(a), torch.ones_like(a)
    return torch.stack((torch.stack((o, z, z), -1), torch.stack((z, c, -s), -1), torch.stack((z, s, c), -1)), -2)


def _rot_y(a: torch.Tensor) -> torch.Tensor:
    c, s = a.cos(), a.sin()
    z, o = torch.zeros_like(a), torch.ones_like(a)
    return torch.stack((torch.stack((c, z, s), -1), torch.stack((z, o, z), -1), torch.stack((-s, z, c), -1)), -2)


def _rot_z(a: torch.Tensor) -> torch.Tensor:
    c, s = a.cos(), a.sin()
    z, o = torch.zeros_like(a), torch.ones_like(a)
    return torch.stack((torch.stack((c, -s, z), -1), torch.stack((s, c, z), -1), torch.stack((z, z, o), -1)), -2)


def _min_swing_from_ez(u: torch.Tensor) -> torch.Tensor:
    """Zero-twist minimal-geodesic rotation mapping ``e_z`` to unit ``u`` (``1 + u_z > 0``)."""
    ux, uy, uz = u[..., 0], u[..., 1], u[..., 2]
    c = 1.0 / (1.0 + uz).clamp(min=1e-6)
    r00 = 1.0 - c * ux * ux
    r01 = -c * ux * uy
    r02 = ux
    r10 = -c * ux * uy
    r11 = 1.0 - c * uy * uy
    r12 = uy
    r20 = -ux
    r21 = -uy
    r22 = uz
    return torch.stack(
        (
            torch.stack((r00, r01, r02), dim=-1),
            torch.stack((r10, r11, r12), dim=-1),
            torch.stack((r20, r21, r22), dim=-1),
        ),
        dim=-2,
    )


@torch.no_grad()
def _project_head_so3(
    R: torch.Tensor,
    pitch_lim: float,
    yaw_lim: float,
    roll_lim: float,
    iters: int = 6,
) -> torch.Tensor:
    """Project ``R in SO(3)`` onto feasible YXZ Euler box maximizing ``tr(R^T Q)``."""
    cp = torch.sqrt((R[..., 1, 0].square() + R[..., 1, 1].square()).clamp(min=0.0))
    p0 = torch.atan2(-R[..., 1, 2], cp)
    gimbal = cp < 1e-5
    y0 = torch.where(gimbal, torch.atan2(-R[..., 2, 0], R[..., 0, 0]), torch.atan2(R[..., 0, 2], R[..., 2, 2]))
    r0 = torch.where(gimbal, torch.zeros_like(p0), torch.atan2(R[..., 1, 0], R[..., 1, 1]))
    feasible = (~gimbal) & (p0.abs() <= pitch_lim + 1e-6) & (y0.abs() <= yaw_lim + 1e-6) & (r0.abs() <= roll_lim + 1e-6)

    p = p0.clamp(-pitch_lim, pitch_lim)
    y = y0.clamp(-yaw_lim, yaw_lim)
    r = r0.clamp(-roll_lim, roll_lim)
    Rt = R.transpose(-1, -2)
    for _ in range(iters):
        M = _rot_z(r) @ Rt @ _rot_y(y)
        p = torch.atan2(M[..., 2, 1] - M[..., 1, 2], M[..., 1, 1] + M[..., 2, 2]).clamp(-pitch_lim, pitch_lim)
        M = _rot_x(p) @ _rot_z(r) @ Rt
        y = torch.atan2(M[..., 0, 2] - M[..., 2, 0], M[..., 0, 0] + M[..., 2, 2]).clamp(-yaw_lim, yaw_lim)
        M = Rt @ _rot_y(y) @ _rot_x(p)
        r = torch.atan2(M[..., 1, 0] - M[..., 0, 1], M[..., 0, 0] + M[..., 1, 1]).clamp(-roll_lim, roll_lim)

    Q = _rot_y(y) @ _rot_x(p) @ _rot_z(r)
    return torch.where(feasible[..., None, None], R, Q)


@torch.no_grad()
def _project_finger_so3(
    R_grp: torch.Tensor,
    basis: torch.Tensor,
    min_flex: float,
    max_flex: float,
    max_splay: float,
    max_twist: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Project finger rotations onto feasible ``S^2`` sector x bounded axial twist ``Q*``.

    Returns ``(Q_star, is_hyperextended)`` where ``Q_star == R_grp`` whenever strictly feasible.
    """
    Bt = basis.transpose(-1, -2)
    A = Bt @ R_grp @ basis
    u = A[..., :, 2]  # (b=flex, c=splay, a=rest)
    b, c, a = u[..., 0], u[..., 1], u[..., 2]
    r_ab = torch.sqrt((a * a + b * b).clamp(min=0.0))
    flex_raw = torch.atan2(b, a)
    splay_raw = torch.atan2(c, r_ab)
    twist_raw = torch.atan2(A[..., 1, 0] - A[..., 0, 1], A[..., 0, 0] + A[..., 1, 1])

    feasible = (
        (r_ab > 1e-6)
        & (flex_raw >= min_flex - 1e-6)
        & (flex_raw <= max_flex + 1e-6)
        & (splay_raw.abs() <= max_splay + 1e-6)
        & (twist_raw.abs() <= max_twist + 1e-6)
    )
    is_hyper = (r_ab > 1e-6) & (flex_raw < min_flex)

    in_flex = (flex_raw >= min_flex) & (flex_raw <= max_flex)
    dot_min = b * math.sin(min_flex) + a * math.cos(min_flex)
    dot_max = b * math.sin(max_flex) + a * math.cos(max_flex)
    flex_bnd = torch.where(dot_min >= dot_max, torch.full_like(flex_raw, min_flex), torch.full_like(flex_raw, max_flex))
    flex_star = torch.where(in_flex, flex_raw, flex_bnd)
    flex_star = torch.where(r_ab < 1e-7, torch.zeros_like(flex_star).clamp(min_flex, max_flex), flex_star)

    p_dot = b * flex_star.sin() + a * flex_star.cos()
    sp_opt = torch.atan2(c, p_dot)
    in_sp = sp_opt.abs() <= max_splay
    dot_sp_lo = p_dot * math.cos(-max_splay) + c * math.sin(-max_splay)
    dot_sp_hi = p_dot * math.cos(max_splay) + c * math.sin(max_splay)
    sp_bnd = torch.where(dot_sp_hi >= dot_sp_lo, torch.full_like(sp_opt, max_splay), torch.full_like(sp_opt, -max_splay))
    splay_star = torch.where(in_sp, sp_opt, sp_bnd)

    u_star = torch.stack(
        (splay_star.cos() * flex_star.sin(), splay_star.sin(), splay_star.cos() * flex_star.cos()),
        dim=-1,
    )
    S_star = _min_swing_from_ez(u_star)
    M = S_star.transpose(-1, -2) @ A
    tau_star = torch.atan2(M[..., 1, 0] - M[..., 0, 1], M[..., 0, 0] + M[..., 1, 1]).clamp(-max_twist, max_twist)
    A_star = S_star @ _rot_z(tau_star)
    Q = basis @ A_star @ Bt
    Q_out = torch.where(feasible[..., None, None], R_grp, Q)
    return Q_out, is_hyper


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
    """P0-01 Nearest-feasible-orientation chordal ROM loss ``0.5 * ||R - sg[Q*]||_F^2``.

    Eliminates ``_safe_atan2`` gradient spikes and pole sign flips:
      - Positive restoring gradient everywhere outside ROM (including ``88 deg`` head pitch
        and ``88 deg`` finger splay).
      - Exact ``0.0`` inside legal ROM (e.g. ``27 deg pitch + 19 deg roll``).
      - Globally bounded matrix gradient ``max |dL/dR| < 20`` across all ``SO(3)``.
    """
    with _autocast_disabled(rot):
        work_dtype = _work_float_dtype(rot)
        R = _ensure_rot_matrices(rot.to(work_dtype))
        batch_shape = R.shape[:-3]
        device, dtype = R.device, R.dtype

        bmask = _normalize_bone_mask(bone_mask, batch_shape, NUM_BONES, device, dtype)
        if frame_mask is not None:
            bmask = bmask * frame_mask.to(device=device, dtype=dtype).unsqueeze(-1)

        # --- 1. Head & Neck nearest-feasible chordal ROM ---
        pitch_lim = math.radians(head_pitch_limit_deg)
        yaw_lim = math.radians(head_yaw_limit_deg)
        roll_lim = math.radians(head_roll_limit_deg)

        R_neck = R[..., NECK_IDX, :, :]
        R_head = R[..., HEAD_IDX, :, :]
        R_combined = torch.matmul(R_neck, R_head)

        def _head_chordal(mat: torch.Tensor) -> torch.Tensor:
            Q_star = _project_head_so3(mat, pitch_lim, yaw_lim, roll_lim)
            return 0.5 * (mat - Q_star).square().sum(dim=(-1, -2))

        neck_mask = bmask[..., NECK_IDX]
        head_mask = bmask[..., HEAD_IDX]
        combined_mask = neck_mask * head_mask

        head_neck_rom = (
            _masked_mean(_head_chordal(R_neck), neck_mask, sample_weight=sample_weight)
            + _masked_mean(_head_chordal(R_head), head_mask, sample_weight=sample_weight)
            + _masked_mean(_head_chordal(R_combined), combined_mask, sample_weight=sample_weight)
        )

        if hand_angles_bounded:
            return {
                "total": head_weight * head_neck_rom,
                "head_neck_rom": head_neck_rom,
                "finger_hyperextension": head_neck_rom.new_zeros(()),
            }

        # --- 2. Finger S^2 convex-sector + twist nearest-feasible chordal ROM ---
        dirs = rest_directions_tensor(device=device, dtype=dtype)  # [55, 3]

        def _finger_group_chordal(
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
            tangent = dirs.new_tensor((0.0, 0.0, -1.0) if across_palm else (0.0, -1.0, 0.0))
            f = F.normalize(tangent - (tangent * d_rest).sum(-1, keepdim=True) * d_rest, dim=-1)
            side = torch.linalg.cross(d_rest, f, dim=-1)
            basis = torch.stack((f, side, d_rest), dim=-1)  # [K, 3, 3], right-handed det=+1

            Q_star, is_hyper = _project_finger_so3(
                R_grp,
                basis,
                math.radians(min_flex_deg),
                math.radians(max_flex_deg),
                math.radians(max_splay_deg),
                math.radians(max_twist_deg),
            )
            chordal = 0.5 * (R_grp - Q_star).square().sum(dim=(-1, -2))
            # 2x weight on backward hyperextension so fingers never snap backward
            weight = torch.where(is_hyper, torch.full_like(chordal, 2.0), torch.ones_like(chordal))
            return chordal * weight, bmask[..., idx_list]

        mcp_pen, mcp_m = _finger_group_chordal(
            LEFT_FINGER_MCP_INDICES + RIGHT_FINGER_MCP_INDICES,
            min_flex_deg=-20.0,
            max_flex_deg=95.0,
            max_splay_deg=25.0,
            max_twist_deg=20.0,
        )
        hinge_pen, hinge_m = _finger_group_chordal(
            LEFT_FINGER_HINGE_INDICES + RIGHT_FINGER_HINGE_INDICES,
            min_flex_deg=-10.0,
            max_flex_deg=110.0,
            max_splay_deg=12.0,
            max_twist_deg=15.0,
        )
        thumb_cmc_pen, thumb_cmc_m = _finger_group_chordal(
            (LEFT_THUMB_INDICES[0], RIGHT_THUMB_INDICES[0]),
            min_flex_deg=-35.0,
            max_flex_deg=85.0,
            max_splay_deg=55.0,
            max_twist_deg=75.0,
        )
        thumb_dist_pen, thumb_dist_m = _finger_group_chordal(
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


# ---------------------------------------------------------------------------
# Clash 5: Left-Invariant Lie Velocity / Jerk & Scapulohumeral Rhythm Prior
# ---------------------------------------------------------------------------


def lie_velocity_and_jerk_loss(
    pred_rot: torch.Tensor,
    target_rot: torch.Tensor | None = None,
    *,
    dt: float = 1.0 / float(CANONICAL_FPS),
    bone_mask: torch.Tensor | None = None,
    frame_mask: torch.Tensor | None = None,
    velocity_weight: float = 1.0,
    jerk_weight: float = 1.0,
    jerk_reg_weight: float = 0.05,
    huber_beta: float = 0.5,
    sample_weight: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """Clash 5: Left-invariant ``SO(3)`` Lie velocity and jerk loss (FP32 island).

    Computes:
      - ``omega_t = Log(R_{t-1}^T R_t)^v / dt`` (``t = 1..T-1``, rad/s)
      - ``j_t = (omega_t - 2 * omega_{t-1} + omega_{t-2}) / dt^2`` (``t = 3..T-1``, rad/s^3)
    """
    if dt <= 0.0:
        raise ValueError(f"Expected positive dt, got {dt}")
    with _autocast_disabled(pred_rot):
        work_dtype = _work_float_dtype(pred_rot) if target_rot is None else _work_float_dtype(pred_rot, target_rot)
        R_pred = _ensure_rot_matrices(pred_rot.to(work_dtype))
        zero = R_pred.new_zeros(())
        if R_pred.ndim < 4 or R_pred.shape[-4] < 2:
            return {"total": zero, "lie_velocity": zero, "lie_jerk": zero, "omega_pred": R_pred.new_zeros((*R_pred.shape[:-4], 0, R_pred.shape[-3], 3))}

        t_dim = -4
        T = R_pred.shape[t_dim]
        num_bones = R_pred.shape[-3]
        batch_shape = R_pred.shape[:-3]
        device, dtype = R_pred.device, R_pred.dtype

        bmask = _normalize_bone_mask(bone_mask, batch_shape, num_bones, device, dtype)
        if frame_mask is not None:
            bmask = bmask * frame_mask.to(device=device, dtype=dtype).unsqueeze(-1)

        def _omega(R_seq: torch.Tensor) -> torch.Tensor:
            R_prev = R_seq.narrow(t_dim, 0, T - 1)
            R_next = R_seq.narrow(t_dim, 1, T - 1)
            return so3_log(torch.matmul(R_prev.transpose(-1, -2), R_next)) / float(dt)

        omega_pred = _omega(R_pred)  # [..., T-1, B, 3]
        vel_m = (bmask.narrow(-2, 0, T - 1) * bmask.narrow(-2, 1, T - 1)).unsqueeze(-1).expand_as(omega_pred)

        if target_rot is not None:
            R_tgt = _ensure_rot_matrices(target_rot.to(work_dtype))
            omega_tgt = _omega(R_tgt)
            vel_loss = _masked_mean(
                F.smooth_l1_loss(omega_pred, omega_tgt, beta=huber_beta, reduction="none"),
                vel_m,
                sample_weight=sample_weight,
            )
        else:
            omega_tgt = None
            vel_loss = _masked_mean(
                F.smooth_l1_loss(omega_pred, torch.zeros_like(omega_pred), beta=huber_beta, reduction="none"),
                vel_m,
                sample_weight=sample_weight,
            )

        if T >= 4:
            inv_dt2 = 1.0 / (float(dt) * float(dt))
            # j_t = (omega_t - 2*omega_{t-1} + omega_{t-2}) / dt^2
            j_pred = (
                omega_pred.narrow(-3, 2, T - 3)
                - 2.0 * omega_pred.narrow(-3, 1, T - 3)
                + omega_pred.narrow(-3, 0, T - 3)
            ) * inv_dt2
            j_m = (
                bmask.narrow(-2, 0, T - 3)
                * bmask.narrow(-2, 1, T - 3)
                * bmask.narrow(-2, 2, T - 3)
                * bmask.narrow(-2, 3, T - 3)
            ).unsqueeze(-1).expand_as(j_pred)
            # Scale beta proportionally for rad/s^3 magnitude
            j_beta = huber_beta * inv_dt2
            if omega_tgt is not None:
                j_tgt = (
                    omega_tgt.narrow(-3, 2, T - 3)
                    - 2.0 * omega_tgt.narrow(-3, 1, T - 3)
                    + omega_tgt.narrow(-3, 0, T - 3)
                ) * inv_dt2
                j_match = _masked_mean(
                    F.smooth_l1_loss(j_pred, j_tgt, beta=j_beta, reduction="none"),
                    j_m,
                    sample_weight=sample_weight,
                )
                j_reg = _masked_mean(
                    F.smooth_l1_loss(j_pred, torch.zeros_like(j_pred), beta=j_beta, reduction="none"),
                    j_m,
                    sample_weight=sample_weight,
                )
                jerk_loss = j_match + jerk_reg_weight * j_reg
            else:
                jerk_loss = _masked_mean(
                    F.smooth_l1_loss(j_pred, torch.zeros_like(j_pred), beta=j_beta, reduction="none"),
                    j_m,
                    sample_weight=sample_weight,
                )
        else:
            jerk_loss = zero

        total = velocity_weight * vel_loss + jerk_weight * jerk_loss
        return {
            "total": total,
            "lie_velocity": vel_loss,
            "lie_jerk": jerk_loss,
            "omega_pred": omega_pred,
        }


def scapulohumeral_rhythm_loss(
    rot: torch.Tensor,
    *,
    bone_mask: torch.Tensor | None = None,
    frame_mask: torch.Tensor | None = None,
    shrug_gate: torch.Tensor | None = None,
    ratio: float = 0.25,
    offset_deg: float = 30.0,
    cap_deg: float = 22.0,
    deadzone_deg: float = 10.0,
    sample_weight: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """Clash 5: Scapulohumeral rhythm prior coupling clavicle elevation to arm elevation.

    Target clavicle elevation:
        ``theta_sh_target = min(cap_deg, ratio * ReLU(theta_elev + offset_deg))``
    with a ``deadzone_deg`` (10 deg) tolerance and optional ``shrug_gate`` (0.0 suppresses the
    prior during deliberate NMM shoulder shrugs; 1.0 enforces normal rhythm).
    """
    with _autocast_disabled(rot):
        work_dtype = _work_float_dtype(rot)
        R = _ensure_rot_matrices(rot.to(work_dtype))
        batch_shape = R.shape[:-3]
        device, dtype = R.device, R.dtype

        bmask = _normalize_bone_mask(bone_mask, batch_shape, NUM_BONES, device, dtype)
        if frame_mask is not None:
            bmask = bmask * frame_mask.to(device=device, dtype=dtype).unsqueeze(-1)

        offset_rad = math.radians(offset_deg)
        cap_rad = math.radians(cap_deg)
        deadzone_rad = math.radians(deadzone_deg)

        side_losses: list[torch.Tensor] = []
        side_masks: list[torch.Tensor] = []
        for s_idx, (sh_i, ua_i, sign_x) in enumerate(
            ((LEFT_SHOULDER_IDX, LEFT_UPPER_ARM_IDX, 1.0), (RIGHT_SHOULDER_IDX, RIGHT_UPPER_ARM_IDX, -1.0))
        ):
            axis = torch.tensor((sign_x, 0.0, 0.0), device=device, dtype=dtype)
            R_sh = R[..., sh_i, :, :]
            R_ua = R[..., ua_i, :, :]
            d_sh = torch.matmul(R_sh, axis)
            d_arm = torch.matmul(torch.matmul(R_sh, R_ua), axis)

            theta_sh = torch.atan2(d_sh[..., 1], torch.sqrt((d_sh[..., 0].square() + d_sh[..., 2].square()).clamp(min=1e-12)))
            theta_elev = torch.atan2(
                d_arm[..., 1], torch.sqrt((d_arm[..., 0].square() + d_arm[..., 2].square()).clamp(min=1e-12))
            )
            target_sh = (float(ratio) * F.relu(theta_elev + offset_rad)).clamp(max=cap_rad)
            excess = F.relu((theta_sh - target_sh).abs() - deadzone_rad)
            side_losses.append(excess.square())

            m = bmask[..., sh_i] * bmask[..., ua_i]
            if shrug_gate is not None:
                sg = shrug_gate.to(device=device, dtype=dtype)
                if sg.ndim == len(batch_shape) + 1 and sg.shape[-1] == 2:
                    sg = sg[..., s_idx]
                m = m * sg.clamp(0.0, 1.0)
            side_masks.append(m)

        pen = torch.stack(side_losses, dim=-1)
        mask = torch.stack(side_masks, dim=-1)
        total = _masked_mean(pen, mask, sample_weight=sample_weight)
        return {"total": total, "per_side": pen}


# ---------------------------------------------------------------------------
# Clash 7: Calibrated Broadcast Tongue Visibility BCE
# ---------------------------------------------------------------------------


def calibrated_tongue_visibility_bce(
    logits: torch.Tensor,
    targets: torch.Tensor,
    *,
    alpha: float = 0.05,
    beta: float = 0.13,
    mask: torch.Tensor | None = None,
    sample_weight: torch.Tensor | None = None,
    eps: float = 1e-7,
) -> torch.Tensor:
    """Clash 7: Noise-calibrated tongue visibility BCE loss (FP32 island).

    Models observed broadcast tongue visibility under false-positive rate ``alpha`` and
    occlusion/false-negative rate ``beta`` (``alpha >= 0, beta >= 0, alpha + beta < 1``):
        ``P(Y = 1 | x) = alpha + (1 - alpha - beta) * sigmoid(logits)``
        ``P(Y = 0 | x) = beta  + (1 - alpha - beta) * sigmoid(-logits)``

    Recovers exact unbiased true probability ``p*`` at the population optimum instead of
    the biased observed rate ``alpha + (1 - alpha - beta) * p*``.
    """
    if alpha < 0.0 or beta < 0.0 or (alpha + beta) >= 1.0:
        raise ValueError(f"Expected alpha >= 0, beta >= 0, alpha + beta < 1; got alpha={alpha}, beta={beta}")
    with _autocast_disabled(logits):
        work_dtype = _work_float_dtype(logits, targets)
        z = logits.to(work_dtype)
        y = targets.to(device=z.device, dtype=work_dtype).clamp(0.0, 1.0)

        if alpha == 0.0 and beta == 0.0:
            elem = F.binary_cross_entropy_with_logits(z, y, reduction="none")
        else:
            scale = 1.0 - float(alpha) - float(beta)
            p_pos = (float(alpha) + scale * torch.sigmoid(z)).clamp(min=eps, max=1.0)
            p_neg = (float(beta) + scale * torch.sigmoid(-z)).clamp(min=eps, max=1.0)
            elem = -(y * torch.log(p_pos) + (1.0 - y) * torch.log(p_neg))

        if mask is None and sample_weight is None:
            return elem.mean()
        w_mask = torch.ones_like(elem) if mask is None else mask.to(device=z.device, dtype=work_dtype)
        return _masked_mean(elem, w_mask, sample_weight=sample_weight)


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
        with _autocast_disabled(pred_root):
            work_dtype = _work_float_dtype(pred_root, target_root)
            pred_root_f = pred_root.to(work_dtype)
            target_root_f = target_root.to(work_dtype)
            R_pred = _ensure_rot_matrices(pred_rot.to(work_dtype))
            R_tgt = _ensure_rot_matrices(target_rot.to(work_dtype))

            pred_fk = forward_kinematics_from_matrices(pred_root_f, R_pred, return_world_rotations=True)
            target_fk = forward_kinematics_from_matrices(target_root_f, R_tgt, return_world_rotations=True)
            geo = rotation_geodesic_loss(
                R_pred, R_tgt, bone_mask=bone_mask, frame_mask=frame_mask, sample_weight=sample_weight
            )
            fk = fk_position_and_velocity_loss(
                pred_root_f,
                R_pred,
                target_root_f,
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
                face_loss = pred_root_f.new_zeros(())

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
