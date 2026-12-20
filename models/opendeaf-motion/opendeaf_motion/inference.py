"""Live caption-to-OD3M inference for exported Stage 1 and Stage 2 checkpoints."""
from __future__ import annotations

import json
import math
import os
import threading
from dataclasses import fields, is_dataclass, replace
from pathlib import Path
import re
from collections.abc import Iterator, Mapping, Sequence
from typing import TYPE_CHECKING, Any
from uuid import UUID, uuid4

import torch
from opendeaf_pose.motion_v3 import MotionFrame, RIG_ID

from ._pipeline import CFG_SCALES, load_cfm, load_vae, motion_frames, resolve_checkpoint_dir
from .cache_embeddings import DTYPES, CaptionEncoder, resolve_device
from .cfm import HistoryKVCache, STATUS_TAGS, encode_status_discourse_vector
from .dataset import conditioning_prompt
from .learned_plan_handoff import IssuedLearnedSchedules, LearnedPlanRejected, ground_learned_plan
from .rig import CausalLieOneEuroFilter, dual_portal_tongue_gate, matrix_to_rot6d, rot6d_to_matrix, so3_exp, so3_log

if TYPE_CHECKING:
    from .lexicon_bank import AnchorSpan

_CJK_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")
_LATIN_WORD_RE = re.compile(r"[A-Za-z0-9]+(?:'[A-Za-z]+)?")
_MAJOR_DELIMS = set("。！？!?；;\n")
_MINOR_DELIMS = set("，,、")
_CJK_CONNECTOR_RE = re.compile(
    r"(?=(?:如果|之後|跟住|然後|但係|不過|所以|因為|或者|而且|同埋|另外))"
)


def _count_text_units(text: str) -> tuple[int, int]:
    """Return ``(cjk_chars, latin_words)`` for readable clause splitting and pacing."""
    return len(_CJK_RE.findall(text)), len(_LATIN_WORD_RE.findall(text))


def _clause_load(text: str, *, max_cjk_chars: int = 16, max_latin_words: int = 10) -> float:
    cjk, latin = _count_text_units(text)
    return (cjk / float(max(1, max_cjk_chars))) + (latin / float(max(1, max_latin_words)))


def _split_by_delims(text: str, delims: set[str]) -> list[str]:
    parts: list[str] = []
    buf: list[str] = []
    for ch in text:
        buf.append(ch)
        if ch in delims:
            piece = "".join(buf).strip()
            if piece:
                parts.append(piece)
            buf = []
    tail = "".join(buf).strip()
    if tail:
        parts.append(tail)
    return parts


def split_signing_clauses(
    text: str,
    *,
    max_cjk_chars: int = 16,
    max_latin_words: int = 10,
) -> list[str]:
    """Split long input text along natural clause boundaries to avoid token truncation and compression."""
    cleaned = " ".join(text.strip().split())
    if not cleaned:
        return []
    if _clause_load(cleaned, max_cjk_chars=max_cjk_chars, max_latin_words=max_latin_words) <= 1.0:
        return [cleaned]

    def pack(units: list[str], joiner: str) -> list[str]:
        out: list[str] = []
        cur = ""
        for u in units:
            if _clause_load(u, max_cjk_chars=max_cjk_chars, max_latin_words=max_latin_words) > 1.0:
                if cur:
                    out.append(cur)
                    cur = ""
                out.extend(split_long(u))
                continue
            cand = u if not cur else f"{cur}{joiner}{u}"
            if _clause_load(cand, max_cjk_chars=max_cjk_chars, max_latin_words=max_latin_words) <= 1.0:
                cur = cand
            else:
                if cur:
                    out.append(cur)
                cur = u
        if cur:
            out.append(cur)
        return out

    def split_long(piece: str) -> list[str]:
        if _clause_load(piece, max_cjk_chars=max_cjk_chars, max_latin_words=max_latin_words) <= 1.0:
            return [piece]
        minor = _split_by_delims(piece, _MINOR_DELIMS)
        if len(minor) > 1:
            return pack(minor, "")
        words = piece.split()
        if len(words) > 1:
            return pack(words, " ")
        # Spoken Cantonese/Mandarin ASR often omits punctuation: prefer splitting at discourse connectors first.
        conn_parts = [p.strip() for p in _CJK_CONNECTOR_RE.split(piece) if p.strip()]
        if len(conn_parts) > 1:
            return pack(conn_parts, "")
        # Unbroken CJK string: split into evenly balanced chunks <= max_cjk_chars (avoid 2-char tail stubs).
        load = _clause_load(piece, max_cjk_chars=max_cjk_chars, max_latin_words=max_latin_words)
        n_chunks = max(2, int(math.ceil(load)))
        step = int(math.ceil(len(piece) / float(n_chunks)))
        return [piece[i : i + step] for i in range(0, len(piece), step) if piece[i : i + step]]

    major = _split_by_delims(cleaned, _MAJOR_DELIMS)
    return pack(major, " ")


def estimate_readable_clause_frames(
    text: str,
    *,
    min_frames: int = 56,
    max_frames: int = 240,
) -> int:
    """Estimate natural readable 30 Hz duration for one clause (~1.9s short phrase to ~6-8s clause)."""
    cjk, latin = _count_text_units(text)
    units = 0.58 * cjk + 0.85 * latin
    if units <= 0.0:
        units = max(1.0, len(text.strip()) / 3.0)
    est = int(round(22.0 + 15.5 * units))
    return max(min_frames, min(max_frames, est))


def _default_smoother() -> CausalLieOneEuroFilter:
    if os.getenv("OPENDEAF_V3_CALM_BODY_SMOOTH", "").strip().lower() in {"1", "true", "yes"}:
        return CausalLieOneEuroFilter.calm_signing()
    return CausalLieOneEuroFilter()


def retime_and_smooth_clause(
    root_xyz: torch.Tensor,
    rot6d: torch.Tensor,
    face_weights: torch.Tensor,
    *,
    target_frames: int,
    smooth_sigma: float = 1.1,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Offline geodesic tempo resampling with optional forward-only One-Euro filtering."""
    root = root_xyz.float()
    mats = rot6d_to_matrix(rot6d.float())
    face = face_weights.float()
    t_in = int(root.shape[0])

    if target_frames < 1:
        raise ValueError(f"target_frames must be positive, got {target_frames}")
    if target_frames == 1 and t_in >= 1:
        return root[:1], matrix_to_rot6d(mats[:1]), face[:1]
    if target_frames != t_in and t_in >= 2 and target_frames >= 2:
        pos = torch.linspace(0.0, float(t_in - 1), target_frames, device=root.device, dtype=torch.float32)
        i0 = pos.floor().long().clamp(0, t_in - 1)
        i1 = (i0 + 1).clamp(0, t_in - 1)
        alpha = pos - i0.float()

        r0, r1 = mats[i0], mats[i1]
        omega = so3_log(r0.transpose(-1, -2) @ r1)
        mats = r0 @ so3_exp(alpha[:, None, None] * omega)
        root = root[i0] * (1.0 - alpha[:, None]) + root[i1] * alpha[:, None]
        face = (face[i0] * (1.0 - alpha[:, None]) + face[i1] * alpha[:, None]).clamp(0.0, 1.0)
    elif target_frames != t_in and t_in == 1 and target_frames > 1:
        mats = mats.expand(target_frames, -1, -1, -1).clone()
        root = root.expand(target_frames, -1).clone()
        face = face.expand(target_frames, -1).clone()

    if smooth_sigma > 0:
        mats, root, face = _default_smoother().filter_sequence(mats, root, face)

    return root, matrix_to_rot6d(mats), face


def bridge_clauses_so3(
    segments: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    *,
    bridge_frames: int = 8,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Concatenate multi-clause 3D motions with smooth cosine-eased SO(3) geodesic transitions."""
    if not segments:
        raise ValueError("Expected at least one motion segment")
    if len(segments) == 1:
        return segments[0]

    roots: list[torch.Tensor] = []
    rots: list[torch.Tensor] = []
    faces: list[torch.Tensor] = []
    for idx, (root, rot6d, face) in enumerate(segments):
        roots.append(root)
        rots.append(rot6d)
        faces.append(face)
        if idx + 1 < len(segments) and bridge_frames > 0:
            next_root, next_rot6d, next_face = segments[idx + 1]
            s = torch.arange(1, bridge_frames + 1, device=root.device, dtype=torch.float32) / float(bridge_frames + 1)
            alpha = 0.5 * (1.0 - torch.cos(math.pi * s))

            r_a = rot6d_to_matrix(rot6d[-1:].float())
            r_b = rot6d_to_matrix(next_rot6d[:1].float())
            omega = so3_log(r_a.transpose(-1, -2) @ r_b)
            r_mid = r_a @ so3_exp(alpha[:, None, None] * omega)

            root_mid = root[-1:] * (1.0 - alpha[:, None]) + next_root[:1] * alpha[:, None]
            face_mid = (face[-1:] * (1.0 - alpha[:, None]) + next_face[:1] * alpha[:, None]).clamp(0.0, 1.0)
            roots.append(root_mid)
            rots.append(matrix_to_rot6d(r_mid))
            faces.append(face_mid)

    return torch.cat(roots, dim=0), torch.cat(rots, dim=0), torch.cat(faces, dim=0)


def so3_right_jacobian_inv(x: torch.Tensor) -> torch.Tensor:
    """Exact closed-form inverse right Jacobian J_r(x)^{-1} on SO(3).

    Maps body-frame angular velocity omega = (R^T R_dot)^v to exponential-chart derivative
    x_dot = J_r(x)^{-1} omega so cubic Hermite splines satisfy exact C^1 velocity matching
    on SO(3)^J even for large joint rotations. Uses smooth Taylor expansion near theta -> 0.
    """
    xf = x.float()
    theta = torch.linalg.vector_norm(xf, dim=-1, keepdim=True)  # [..., 1]
    theta2 = theta * theta
    # Skew-symmetric [x]_x of shape [..., 3, 3]
    zero = torch.zeros_like(xf[..., 0])
    wx, wy, wz = xf[..., 0], xf[..., 1], xf[..., 2]
    K = torch.stack(
        (
            torch.stack((zero, -wz, wy), dim=-1),
            torch.stack((wz, zero, -wx), dim=-1),
            torch.stack((-wy, wx, zero), dim=-1),
        ),
        dim=-2,
    )
    eye = torch.eye(3, device=xf.device, dtype=torch.float32).expand_as(K)
    small = theta < 1e-3
    safe_th = torch.where(small, torch.ones_like(theta), theta)
    safe_th2 = safe_th * safe_th
    exact_c = (1.0 / safe_th2) - (1.0 + torch.cos(safe_th)) / (2.0 * safe_th * torch.sin(safe_th))
    taylor_c = (1.0 / 12.0) + theta2 / 720.0
    c = torch.where(small, taylor_c, exact_c).unsqueeze(-1)  # [..., 1, 1]
    return eye + 0.5 * K + c * (K @ K)


def apply_kinematic_velocity_barrier(
    rot6d: torch.Tensor,
    prev_last_rot6d: torch.Tensor | None = None,
    *,
    max_arm_step_rad: float = 0.72,
    arm_bone_indices: tuple[int, ...] = (6, 7, 8, 9, 10, 11, 12, 13),
) -> torch.Tensor:
    """SafeFlowMatcher / Kinematic Velocity Barrier on SO(3) arm joints.

    Guarantees that no single 30 Hz frame step on upper-body arm bones (shoulders, upper arms,
    forearms, wrists: bones 6..13) exceeds ``max_arm_step_rad`` (~21.6 rad/s biomechanical cap),
    eliminating teleport/snap artifacts while leaving all 30 finger bones untouched (0.0 drift).
    """
    if rot6d.shape[0] == 0 or max_arm_step_rad <= 0.0:
        return rot6d
    mats = rot6d_to_matrix(rot6d.float())  # [T, J, 3, 3]
    J = mats.shape[1]
    arm_idx = [i for i in arm_bone_indices if i < J]
    if not arm_idx:
        return rot6d
    prev_m = (
        rot6d_to_matrix(prev_last_rot6d[-1:].float())[0]
        if prev_last_rot6d is not None and prev_last_rot6d.shape[0] > 0
        else None
    )
    out_mats = mats.clone()
    changed = False
    for t in range(out_mats.shape[0]):
        ref = prev_m if t == 0 else out_mats[t - 1]
        if ref is None:
            continue
        r_ref = ref[arm_idx]  # [8, 3, 3]
        r_cur = out_mats[t, arm_idx]  # [8, 3, 3]
        omega = so3_log(r_ref.transpose(-1, -2) @ r_cur)  # [8, 3]
        mag = torch.linalg.vector_norm(omega, dim=-1, keepdim=True)  # [8, 1]
        if float(mag.max().item()) > max_arm_step_rad:
            scale = (max_arm_step_rad / mag.clamp(min=1e-6)).clamp(max=1.0)
            out_mats[t, arm_idx] = r_ref @ so3_exp(omega * scale)
            changed = True
    if not changed:
        return rot6d
    return matrix_to_rot6d(out_mats).to(dtype=rot6d.dtype)


def stitch_seam_c1(
    prev_tail_root: torch.Tensor,
    prev_tail_rot6d: torch.Tensor,
    prev_tail_face: torch.Tensor,
    next_root: torch.Tensor,
    next_rot6d: torch.Tensor,
    next_face: torch.Tensor,
    *,
    seam_frames: int = 4,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Enforce exact C^1 pose & angular-velocity continuity across a chunk/clause seam.

    Uses cubic Hermite interpolation in SO(3) tangent space around the last emitted pose
    ``R_0`` with exact inverse right Jacobian ``x_dot_1 = J_r(x_1)^{-1} omega_1`` (C^1
    boundary velocity continuity) and Euclidean Hermite interpolation for root
    & ARKit-52 face channels.
    """
    t_next = int(next_root.shape[0])
    k = min(max(1, seam_frames), t_next)
    if prev_tail_root.shape[0] < 1 or k < 2:
        return next_root, next_rot6d, next_face

    r0_root = prev_tail_root[-1].float()
    v0_root = (prev_tail_root[-1] - prev_tail_root[-2]).float() if prev_tail_root.shape[0] >= 2 else torch.zeros_like(r0_root)
    r1_root = next_root[k - 1].float()
    v1_root = (next_root[k] - next_root[k - 1]).float() if k < t_next else (next_root[k - 1] - next_root[k - 2]).float()

    f0 = prev_tail_face[-1].float()
    vf0 = (prev_tail_face[-1] - prev_tail_face[-2]).float() if prev_tail_face.shape[0] >= 2 else torch.zeros_like(f0)
    f1 = next_face[k - 1].float()
    vf1 = (next_face[k] - next_face[k - 1]).float() if k < t_next else (next_face[k - 1] - next_face[k - 2]).float()

    R0 = rot6d_to_matrix(prev_tail_rot6d[-1:].float())[0]  # [J, 3, 3]
    if prev_tail_rot6d.shape[0] >= 2:
        R_prev2 = rot6d_to_matrix(prev_tail_rot6d[-2:-1].float())[0]
        w0 = so3_log(R_prev2.transpose(-1, -2) @ R0)  # [J, 3]
    else:
        w0 = torch.zeros((R0.shape[0], 3), device=R0.device, dtype=torch.float32)

    R_next = rot6d_to_matrix(next_rot6d[: min(t_next, k + 1)].float())  # [<=k+1, J, 3, 3]
    R1 = R_next[k - 1]
    x1 = so3_log(R0.transpose(-1, -2) @ R1)  # [J, 3]
    if k < t_next:
        w1_body = so3_log(R1.transpose(-1, -2) @ R_next[k])
    else:
        w1_body = so3_log(R_next[k - 2].transpose(-1, -2) @ R1)
    # Exact Lie-algebra boundary derivative: x_dot_1 = J_r(x_1)^{-1} omega_1
    xdot1 = torch.matmul(so3_right_jacobian_inv(x1), w1_body.unsqueeze(-1)).squeeze(-1)

    # Cubic Hermite basis evaluated at u = 1/k, 2/k, ..., k/k
    u = torch.arange(1, k + 1, device=next_root.device, dtype=torch.float32) / float(k)
    u2 = u * u
    u3 = u2 * u
    h00 = 2.0 * u3 - 3.0 * u2 + 1.0
    h10 = u3 - 2.0 * u2 + u
    h01 = -2.0 * u3 + 3.0 * u2
    h11 = u3 - u2
    T = float(k)

    root_h = (
        h00[:, None] * r0_root[None, :]
        + h10[:, None] * (T * v0_root[None, :])
        + h01[:, None] * r1_root[None, :]
        + h11[:, None] * (T * v1_root[None, :])
    )
    face_h = (
        h00[:, None] * f0[None, :]
        + h10[:, None] * (T * vf0[None, :])
        + h01[:, None] * f1[None, :]
        + h11[:, None] * (T * vf1[None, :])
    ).clamp(0.0, 1.0)
    x_h = (
        h10[:, None, None] * (T * w0[None, :, :])
        + h01[:, None, None] * x1[None, :, :]
        + h11[:, None, None] * (T * xdot1[None, :, :])
    )
    R_h = R0[None, :, :, :] @ so3_exp(x_h)

    out_root = next_root.clone()
    out_rot6d = next_rot6d.clone()
    out_face = next_face.clone()
    out_root[:k] = root_h.to(dtype=next_root.dtype)
    out_rot6d[:k] = matrix_to_rot6d(R_h).to(dtype=next_rot6d.dtype)
    out_face[:k] = face_h.to(dtype=next_face.dtype)
    return out_root, out_rot6d, out_face


def apply_hksl_nmm_overlay(
    face: torch.Tensor,
    rot6d: torch.Tensor,
    nmm_cues: Sequence[str],
    *,
    local_start: int,
    clause_length: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply authentic, contact-safe HKSL Non-Manual Markers (Sze 2022; Tang 2006/2015).

    Operates strictly on ARKit-52 brow slots (0..4) and subtle head-pitch (bone 5) — NEVER
    modifies arm, wrist, or finger rotations so hand-to-face geometry stays unperturbed.
      - ``hksl_polar_brow_raise`` / ``hksl_wh_brow_raise_gaze``: smooth brow raise (2, 3, 4)
      - ``hksl_conditional_brow_forward``: brow raise (2, 3, 4) + subtle forward head lean
      - ``hksl_neg_backward_tilt``: mild brow tension (0, 1) + subtle backward head tilt
        (authentic HKSL negation cue; does NOT hardcode ASL headshake!)
    """
    if not nmm_cues or face.shape[0] == 0 or clause_length <= 0:
        return face, rot6d

    cues = set(nmm_cues)
    relevant = cues & {
        "hksl_polar_brow_raise",
        "hksl_wh_brow_raise_gaze",
        "hksl_conditional_brow_forward",
        "hksl_neg_backward_tilt",
        "hksl_topic_brow_raise",
    }
    if not relevant:
        return face, rot6d

    n = int(face.shape[0])
    idx = torch.arange(local_start, local_start + n, device=face.device, dtype=torch.float32)
    phase = (idx / float(max(1, clause_length - 1))).clamp(0.0, 1.0)
    # Smooth C^1 raised-cosine bell peaking across the middle of the clause (0 at boundaries)
    env = torch.sin(math.pi * phase).clamp(0.0, 1.0)

    out_face = face.clone()
    out_rot = rot6d.clone()
    head_pitch = torch.zeros((n,), device=face.device, dtype=torch.float32)

    if "hksl_topic_brow_raise" in relevant:
        # Topic-comment fronting cue concentrates smoothly over first 40% of the clause
        topic_env = torch.sin(math.pi * (phase / 0.40).clamp(0.0, 1.0)).clamp(0.0, 1.0)
        for slot in (2, 3, 4):
            out_face[:, slot] = (out_face[:, slot].float() + 0.24 * topic_env).clamp(0.0, 1.0).to(out_face.dtype)

    if "hksl_polar_brow_raise" in relevant or "hksl_wh_brow_raise_gaze" in relevant:
        boost = 0.36 * env
        for slot in (2, 3, 4):  # browInnerUp, browOuterUpLeft, browOuterUpRight
            out_face[:, slot] = (out_face[:, slot].float() + boost).clamp(0.0, 1.0).to(out_face.dtype)
    if "hksl_conditional_brow_forward" in relevant:
        boost = 0.32 * env
        for slot in (2, 3, 4):
            out_face[:, slot] = (out_face[:, slot].float() + boost).clamp(0.0, 1.0).to(out_face.dtype)
        head_pitch = head_pitch + 0.065 * env  # subtle forward thrust over protasis
    if "hksl_neg_backward_tilt" in relevant:
        # Concentrate negation cue on clause-final half where HKSL lexical negation lands
        neg_env = torch.sin(math.pi * ((phase - 0.35) / 0.65).clamp(0.0, 1.0)).clamp(0.0, 1.0)
        for slot in (0, 1):  # browDownLeft, browDownRight
            out_face[:, slot] = (out_face[:, slot].float() + 0.18 * neg_env).clamp(0.0, 1.0).to(out_face.dtype)
        head_pitch = head_pitch - 0.055 * neg_env  # subtle backward head tilt (Sze 2022)

    if float(head_pitch.abs().max().item()) > 1e-5 and out_rot.shape[1] > 5:
        head_m = rot6d_to_matrix(out_rot[:, 5].float())  # [n, 3, 3]
        axis_angle = torch.zeros((n, 3), device=face.device, dtype=torch.float32)
        axis_angle[:, 0] = head_pitch
        delta_m = so3_exp(axis_angle)
        out_rot[:, 5] = matrix_to_rot6d(head_m @ delta_m).to(out_rot.dtype)

    return out_face, out_rot


def apply_hksl_discourse_spatial_overlay(
    rot6d: torch.Tensor,
    spatial: Any | None,
    *,
    local_start: int,
    clause_length: int,
    anchor_spans: Sequence[AnchorSpan] = (),
) -> torch.Tensor:
    """Apply role-shift yaw and a torso cue over a uniquely anchored directional verb.

    One verb anchor supplies timing, not hand dominance, a stroke path, or the
    sign's citation direction. Keep the decoded arm, wrist and finger rotations.
    Timing is window-local and independent of the size of a streaming chunk.
    """
    if spatial is None or rot6d.shape[0] == 0 or clause_length <= 0 or rot6d.shape[1] <= 5:
        return rot6d
    from .discourse_grammar import LOCUS_YAW_RAD

    role_yaw = LOCUS_YAW_RAD.get(getattr(spatial, "role_shift_locus", "NONE"), 0.0)
    actor = getattr(spatial, "actor_locus", "NONE")
    recipient = getattr(spatial, "recipient_locus", "NONE")
    verb = getattr(spatial, "directional_verb", "")
    matches = [
        span for span in anchor_spans
        if span.clip_id and verb and verb in (span.surface, span.matched_key)
    ]
    span = matches[0] if len(matches) == 1 else None
    n = rot6d.shape[0]
    timed_direction = (
        span is not None
        and actor in LOCUS_YAW_RAD and recipient in LOCUS_YAW_RAD
        and actor != "NONE" and recipient != "NONE" and actor != recipient
        and 0 <= span.start_frame < span.end_frame <= clause_length
        and span.end_frame - span.start_frame >= 4
        and local_start < span.end_frame and span.start_frame < local_start + n
    )
    if not role_yaw and not timed_direction:
        return rot6d

    idx = torch.arange(local_start, local_start + n, device=rot6d.device, dtype=torch.float32)
    phase = (idx / max(1, clause_length - 1)).clamp(0.0, 1.0)
    yaw = role_yaw * (4.0 * phase * (1.0 - phase)).square()
    pitch = torch.zeros_like(yaw)
    if timed_direction:
        p = ((idx - span.start_frame) / (span.end_frame - span.start_frame - 1)).clamp(0.0, 1.0)
        # Value and slope vanish at both boundaries, including in adjacent signs.
        envelope = (4.0 * p * (1.0 - p)).square()
        if {actor, recipient} == {"SIGNER", "ADDRESSEE"}:
            # Both participants lie on the centreline. Positive local X pitch
            # tips the upright torso toward the addressee (+Z in the rest rig).
            toward = 1.0 if recipient == "ADDRESSEE" else -1.0
            pitch = toward * 0.20 * (2.0 * p - 1.0) * envelope
        else:
            source_yaw = LOCUS_YAW_RAD[actor]
            target_yaw = LOCUS_YAW_RAD[recipient]
            yaw = yaw + 0.55 * (source_yaw + p * (target_yaw - source_yaw)) * envelope

    axis = torch.stack((pitch, yaw, torch.zeros_like(yaw)), dim=-1)
    active = (pitch.ne(0) | yaw.ne(0)).unsqueeze(-1)
    out_rot = rot6d.clone()
    for bone_idx, weight in ((2, 0.35), (3, 0.35), (5, 0.30)):
        original = rot6d[:, bone_idx]
        rotated = rot6d_to_matrix(original.float()) @ so3_exp(axis * weight)
        out_rot[:, bone_idx] = torch.where(active, matrix_to_rot6d(rotated).to(original.dtype), original)
    return out_rot


def canonical_controls(tags):
    if isinstance(tags, str) or not all(isinstance(tag, str) and tag.strip() for tag in tags):
        raise ValueError("Expected a sequence of nonempty control tags")
    return tuple(dict.fromkeys("[HEADSHAKE_NEG]" if tag.strip() == "[NEG_HEADSHAKE]" else tag.strip()
                               for tag in tags))


def condition_with_controls(tokens, requested, control_vectors):
    vectors = [control_vectors[tag].to(tokens) for tag in canonical_controls(requested) if tag in control_vectors]
    return torch.cat((tokens, torch.stack(vectors))) if vectors else tokens


def _gate_tongue(face, rig_capability):
    # ARKit wire slots: jawOpen, mouthClose, mouthFunnel, mouthPucker, tongueOut.
    gated = face.clone()
    gated[..., 51] = dual_portal_tongue_gate(face[..., 24], face[..., 26], face[..., 31], face[..., 37],
                                              face[..., 51], rig_capability=rig_capability)
    return gated


def _clause_field(clause, key, default=None):
    return clause.get(key, default) if isinstance(clause, Mapping) else getattr(clause, key, default)


def _check_learned_context(plan, *, nmm_tags=(), caption_register=None):
    if nmm_tags or caption_register is not None:
        raise LearnedPlanRejected("The isolated HKSL motion binding cannot carry caller conditioning overrides")
    if not plan:
        return
    if len(plan) != 1:
        raise LearnedPlanRejected("The isolated HKSL motion binding requires a single source clause")
    context = plan[0]
    if isinstance(context, str):
        return
    if isinstance(context, Mapping):
        keys = set(context)
    elif is_dataclass(context):
        keys = {f.name for f in fields(context)}
    else:
        keys = set(vars(context)) if hasattr(context, "__dict__") else {""}
    metadata = {"text", "clause_index", "char_start", "char_end", "duration_frames", "sign_language",
                "source_span_id", "is_high_stakes"}
    defaults = {"polarity": "affirmative", "sentence_type": "declarative", "negation_realization": "none"}
    controls = {"nmm_tags", "controls_requested"}
    if (keys - metadata - defaults.keys() - controls
            or any(_clause_field(context, key, value) != value for key, value in defaults.items())
            or any(_clause_field(context, key) for key in controls)):
        raise LearnedPlanRejected("The isolated HKSL motion binding cannot carry caller clause overrides")


def _stream_clauses(text, plan):
    if plan:
        for i, clause in enumerate(plan):
            yield clause, i + 1 == len(plan)
        return
    # A punctuation boundary always seals its prefix, regardless of the length
    # of the next clause. Never repack two clauses to fill a text budget.
    text = text.strip()
    for match in re.finditer(r"(?:[^。！？!?；;，,、.…\n]|(?<=\d)\.(?=\d))+[。！？!?；;，,、.…\n]*|[。！？!?；;，,、.…\n]+", text):
        block = match.group()
        start = load = 0
        # Fixed budgets (16 CJK characters / 10 Latin words). A later suffix
        # cannot rebalance an earlier unpunctuated stretch of text.
        for token in re.finditer(f"{_CJK_RE.pattern}|{_LATIN_WORD_RE.pattern}", block):
            cost = 5 if _CJK_RE.fullmatch(token.group()) else 8
            if load + cost > 80:
                yield block[start:token.start()].strip(), False
                start, load = token.start(), 0
            load += cost
        if block[start:].strip():
            yield block[start:].strip(), match.end() == len(text)



_FALLBACK_YUE_CHARS = frozenset("冇喺唔嘅咗嚟嘢佢啲咁咩搵睇俾畀諗攰啱拎慳嘈嬲")
_FALLBACK_YUE_PHRASES = (
    "邊度", "點解", "而家", "依家", "屋企", "飲茶", "食飯", "睇醫生",
    "唔該", "唔好", "唔係", "唔得", "唔使", "唔知", "唔明", "唔舒服",
    "返工", "放工", "返學", "搭巴士", "搭的士", "搭地鐵", "搭港鐵",
    "落雨", "茶餐廳", "鍾意", "幾多錢", "點樣", "幫手", "肚餓", "早晨", "早唞",
)


_YUE_LEXICAL_CHARS = frozenset("食飲瞓睇搵畀喺返嚟唞嘢咗唔咁嘅佢哋邊度點解")


def infer_caption_field(
    text: str,
    sign_language: str,
    *,
    caption_register: str | None = None,
) -> str:
    """Resolve the Phase 2 conditioning caption field (e.g. ``text_yue`` / ``text_zh_hant`` / ``text_en``)."""
    if caption_register is not None:
        reg = caption_register.strip().lower()
        if not reg:
            raise ValueError("caption_register must be nonempty when provided")
        return reg if reg.startswith("text_") else f"text_{reg}"

    lang = sign_language.strip().lower()
    if lang == "asl":
        return "text_en"
    if lang == "csl":
        return "text_zh_hans"
    if lang == "tsl":
        # Strict TSL isolation: never tag Taiwan Sign Language with Cantonese register.
        return "text_zh_hant"
    if lang == "hksl":
        if not _CJK_RE.search(text):
            return "text_en"
        default_reg = os.getenv("OPENDEAF_V3_DEFAULT_HKSL_REGISTER", "").strip().lower()
        if default_reg in {"yue", "zh_hant", "text_yue", "text_zh_hant"}:
            return default_reg if default_reg.startswith("text_") else f"text_{default_reg}"
        if any(ch in _YUE_LEXICAL_CHARS for ch in text):
            return "text_yue"
        try:
            from opendeaf_data.cjk_text import detect_script_mix

            info = detect_script_mix(text)
            return "text_yue" if info.get("has_yue_markers") else "text_zh_hant"
        except Exception:
            if any(ch in _FALLBACK_YUE_CHARS for ch in text) or any(p in text for p in _FALLBACK_YUE_PHRASES):
                return "text_yue"
            return "text_zh_hant"
    return "text_zh_hant" if _CJK_RE.search(text) else "text_en"


_AUTO_SCHEDULE = object()


class OpenDeafMotionEngine:
    def __init__(self, vae, cfm, encoder, device, dtype, *, supported_controls=(), calibration_version=RIG_ID,
                 include_language_prefix: bool = False, lexicon_bank=None, planner_adapter=None,
                 planner_base_model=None, planner_bindings=None):
        self.vae, self.cfm, self.encoder = vae, cfm, encoder
        self.device, self.dtype = device, dtype
        self.supported_controls = canonical_controls(supported_controls)
        self.calibration_version = calibration_version
        self.include_language_prefix = bool(include_language_prefix)
        self.lexicon_bank = lexicon_bank
        self.planner_adapter = planner_adapter
        self._planner_base_model = planner_base_model
        self._planner_bindings = planner_bindings
        self._learned_planner = None
        self._planner_lock = threading.Lock()
        self._issued_learned_schedules = IssuedLearnedSchedules()
        if self.lexicon_bank is not None and hasattr(self.lexicon_bank, "attach_semantic_encoder"):
            self.lexicon_bank.attach_semantic_encoder(encoder)
        if (
            self.lexicon_bank is not None
            and not self.planner_adapter
            and hasattr(self.lexicon_bank, "attach_grammar_compiler")
            and os.getenv("OPENDEAF_V3_LLM_GRAMMAR", "").strip().lower() in {"1", "true", "yes"}
        ):
            from .discourse_grammar import QwenHKSLGrammarCompiler
            self.lexicon_bank.attach_grammar_compiler(QwenHKSLGrammarCompiler(encoder))
        self.control_vectors = {}
        if self.supported_controls:
            vectors = encoder.encode(self.supported_controls)
            self.control_vectors = {tag: pooled for tag, (_, pooled) in zip(self.supported_controls, vectors, strict=True)}
        if cfm.config.mode == "euclidean_fk":
            c = vae.config
            cfm.config.latent_part_dims = (c.body_latent_dim, c.lh_latent_dim, c.rh_latent_dim, c.effective_face_latent_dim)
            if c.latent_layout == "6group":
                cfm.config.latent_6group_dims = tuple(s.stop - s.start for s in c.latent_slices.values())

    @classmethod
    def from_checkpoints(cls, vae_dir: str | Path, cfm_dir: str | Path, *,
                         text_encoder_model: str | None = None, text_encoder_backend: str = "auto",
                         device: str = "auto", dtype: str = "bfloat16",
                         lexicon_bank_path: str | Path | None = None,
                         planner_adapter: str | Path | None = None, planner_base_model: str | None = None,
                         planner_bindings: str | Path | None = None) -> OpenDeafMotionEngine:
        device = resolve_device(device)
        if dtype not in DTYPES:
            raise ValueError(f"Unsupported dtype {dtype}")
        head, vae = load_cfm(cfm_dir, device, vae=load_vae(vae_dir, device), dtype=dtype)
        config = head.config
        directory = resolve_checkpoint_dir(cfm_dir)
        data = json.loads((directory / "cfm_config.json").read_text())
        if "latent_layout" in data and config.mode == "euclidean_fk" and config.latent_layout != vae.config.latent_layout:
            raise ValueError("CFM latent_layout differs from its VAE")
        meta_path = directory / "text_encoder.json"
        meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
        backend = meta.get("backend", "hf") if text_encoder_backend == "auto" else text_encoder_backend
        name = text_encoder_model or meta.get("model_name", "Qwen/Qwen3-4B")
        backbone_type = (
            os.getenv("OPENDEAF_V3_BACKBONE_TYPE", "").strip()
            or meta.get("backbone_type", "auto")
        )
        env_lora = os.getenv("OPENDEAF_V3_LORA_ADAPTER", "").strip()
        lora_adapter_dir = env_lora if env_lora else meta.get("lora_adapter_dir")
        if lora_adapter_dir and not Path(lora_adapter_dir).exists() and not env_lora:
            lora_adapter_dir = None
        merge_lora_env = os.getenv("OPENDEAF_V3_MERGE_LORA", "").strip().lower()
        merge_lora = (
            merge_lora_env in {"1", "true", "yes"}
            if merge_lora_env
            else bool(lora_adapter_dir)
        )
        strip_visual_env = os.getenv("OPENDEAF_V3_STRIP_VISUAL", "").strip().lower()
        strip_visual = strip_visual_env not in {"0", "false", "no"}
        encoder = CaptionEncoder(
            name, backend, device=device, dtype=meta.get("encoder_dtype", dtype),
            cond_dim=config.cond_dim, max_text_len=meta.get("max_text_len", 64),
            backbone_type=backbone_type,
            lora_adapter_dir=lora_adapter_dir,
            merge_lora=merge_lora,
            strip_visual=strip_visual,
        )
        if encoder.cond_dim != config.cond_dim:
            raise ValueError("Text encoder width differs from checkpoint conditioning width")
        vae_metadata = json.loads((resolve_checkpoint_dir(vae_dir) / "vae_config.json").read_text())
        bank = None
        bank_src = lexicon_bank_path or os.getenv("OPENDEAF_V3_LEXICON_BANK", "").strip()
        if bank_src:
            bank_file = Path(bank_src)
            if bank_file.is_file():
                from .lexicon_bank import HKSLLexiconBank
                bank = HKSLLexiconBank.load(bank_file)
        return cls(vae, head, encoder, device, head.precision, supported_controls=data.get("supported_controls", ()),
                   calibration_version=data.get("calibration_version", vae_metadata.get("calibration_version", RIG_ID)),
                   include_language_prefix=bool(meta.get("include_language_prefix", False)),
                   lexicon_bank=bank,
                   planner_adapter=planner_adapter or os.getenv("OPENDEAF_V3_PLANNER_ADAPTER", "").strip() or None,
                   planner_base_model=planner_base_model or os.getenv("OPENDEAF_V3_PLANNER_BASE_MODEL", "").strip() or None,
                   planner_bindings=planner_bindings or os.getenv("OPENDEAF_V3_PLANNER_BINDINGS", "").strip() or None)

    @classmethod
    def from_unified(
        cls,
        unified_dir: str | Path,
        *,
        device: str = "auto",
        dtype: str = "bfloat16",
        lexicon_bank_path: str | Path | None = None,
    ) -> "OpenDeafMotionEngine":
        """Load an All-in-One OpenDeaf unified package directly into OpenDeafMotionEngine."""
        from .unified_model import OpenDeafModel

        unified = OpenDeafModel.from_pretrained(
            unified_dir,
            device=device,
            dtype=dtype,
            lexicon_bank_path=lexicon_bank_path,
        )
        return unified.engine

    def info(self) -> dict[str, Any]:
        return {"ready": True, "device": str(self.device), "dtype": self.dtype,
                "vae_params": sum(p.numel() for p in self.vae.parameters()),
                "cfm_params": sum(p.numel() for p in self.cfm.parameters()),
                "hand_decoder_mode": self.vae.config.hand_decoder_mode, "cfm_mode": self.cfm.config.mode,
                "latent_layout": self.vae.config.latent_layout, "supported_controls": list(self.supported_controls),
                "calibration_version": self.calibration_version, "supports_incremental_streaming": True,
                "include_language_prefix": self.include_language_prefix,
                "lexicon_bank_keys": len(self.lexicon_bank) if self.lexicon_bank is not None else 0,
                "learned_planner_configured": bool(self.planner_adapter),
                "semantic_index_ready": bool(
                    self.lexicon_bank is not None and getattr(self.lexicon_bank, "semantic_retriever", None) is not None
                ),
                "llm_grammar_ready": bool(
                    self.lexicon_bank is not None
                    and getattr(self.lexicon_bank, "grammar_compiler", None) is not None
                    and getattr(self.lexicon_bank.grammar_compiler, "ready", False)
                ),
                "text_encoder": self.encoder.model_name if self.encoder.backend == "hf" else "hashed_test"}

    def controls_applied(self, requested: Sequence[str]) -> tuple[str, ...]:
        return tuple(tag for tag in canonical_controls(requested) if tag in self.supported_controls)

    def _conditioning(self, text, language, tags, *, caption_register: str | None = None):
        caption_field = (
            infer_caption_field(text, language, caption_register=caption_register)
            if self.include_language_prefix
            else None
        )
        prompt = conditioning_prompt(
            {"sign_language": language},
            text,
            include_language_prefix=self.include_language_prefix,
            caption_field=caption_field,
        )
        tokens, _ = self.encoder.encode([prompt])[0]
        return condition_with_controls(tokens, tags, self.control_vectors).to(self.device, torch.float32)[None]

    @staticmethod
    def _schedule_contexts(schedule, plan):
        """Map compiler spans to the caller's clause options, even when it split more coarsely."""
        positions = []
        cursor = 0
        for context in plan or ():
            phrase = context if isinstance(context, str) else _clause_field(context, "text")
            if not isinstance(phrase, str) or not phrase:
                return None
            start = _clause_field(context, "char_start")
            end = _clause_field(context, "char_end")
            if start is None:
                start = end - len(phrase) if type(end) is int else schedule.source_text.find(phrase, cursor)
            if type(start) is not int or start < cursor:
                return None
            if end is None:
                end = start + len(phrase)
            if (type(end) is not int or end > len(schedule.source_text)
                    or schedule.source_text[start:end] != phrase):
                return None
            positions.append((start, end, context))
            cursor = end
        # Every compiler ledger below must lie wholly within one exact source slice.
        # This allows punctuation/whitespace gaps without allowing missing lexical content.
        result = {}
        i = 0
        for clause in schedule.compiled.clauses:
            ledger = clause.ledger
            if positions:
                while i < len(positions) and ledger.char_start >= positions[i][1]:
                    i += 1
                if i == len(positions) or not positions[i][0] <= ledger.char_start < ledger.char_end <= positions[i][1]:
                    return None
                result[ledger.clause_index] = (i, positions[i][2])
            else:
                result[ledger.clause_index] = (ledger.clause_index, ledger.text)
        mapped = {index for index, _ in result.values()}
        if any(i not in mapped and _clause_field(context, "duration_frames") is not None
               for i, (_, _, context) in enumerate(positions)):
            return None
        return result

    @staticmethod
    def _fit_schedule_timing(schedule, contexts, duration_frames, *, retime=True):
        """Apply explicit per-context and total frame budgets before publishing the scheduled windows."""
        from .lexicon_bank import retime_anchor_windows

        # A bridge context may own several compiler clauses and windows.
        fixed = {}
        flexible = []
        for i, window in enumerate(schedule.windows):
            index, context = contexts[window.clause_index]
            frames = _clause_field(context, "duration_frames")
            if frames is None:
                flexible.append(i)
            else:
                if type(frames) is not int or frames < 1:
                    raise ValueError("Clause duration_frames must be a positive integer")
                fixed.setdefault(index, (frames, []))[1].append(i)
        budgets = list(fixed.values())
        if duration_frames is not None:
            if type(duration_frames) is not int or duration_frames < 1:
                raise ValueError("duration_frames must be a positive integer")
            remaining = duration_frames - sum(frames for frames, _ in budgets)
            if flexible:
                budgets.append((remaining, flexible))
            elif remaining:
                return None

        windows = list(schedule.windows)
        changed = False
        for budget, indices in budgets:
            group = [windows[i] for i in indices]
            if budget == sum(w.total_frames for w in group):
                continue
            if not retime:
                return None
            resized = retime_anchor_windows(group, budget)
            if resized is None:
                return None
            for i, window in zip(indices, resized, strict=True):
                windows[i] = window
            changed = True
        if not changed:
            return schedule
        return replace(schedule, windows=tuple(windows), total_frames=sum(w.total_frames for w in windows))

    def prepare_anchor_schedule(self, text, *, sign_language="hksl", plan=None, duration_frames=None, use_lexicon=True):
        """Compile once and publish the exact anchor timeline the renderer can consume."""
        if sign_language.strip().lower() != "hksl":
            if self.planner_adapter and any((_clause_field(c, "sign_language") or sign_language).strip().lower() == "hksl"
                                            for c in plan or ()):
                raise LearnedPlanRejected("HKSL clauses require an HKSL utterance and an accepted learned schedule")
            return None
        if self.planner_adapter:
            _check_learned_context(plan)
            if not use_lexicon:
                raise LearnedPlanRejected("The learned HKSL path requires the motion bank")
        elif not use_lexicon:
            return None
        if (self.lexicon_bank is None or self.cfm.config.mode != "euclidean_fk"
                or any((_clause_field(c, "sign_language") or sign_language).strip().lower() != "hksl"
                       for c in plan or ())):
            if self.planner_adapter:
                raise LearnedPlanRejected("The learned HKSL planner requires an HKSL bank and Euclidean motion checkpoint")
            return None
        options = {}
        if self.planner_adapter:
            with self._planner_lock:
                if self._learned_planner is None:
                    try:
                        from .learned_planner import LearnedPlanner
                        self._learned_planner = LearnedPlanner.load(
                            self.planner_adapter, base_model=self._planner_base_model, device=self.device,
                            bindings=self._planner_bindings)
                    except Exception as exc:
                        # Loader backends report different exceptions for missing or corrupt
                        # weights, a mismatched base, and invalid catalog/binding formats.
                        raise LearnedPlanRejected("The learned HKSL planner or motion binding pack could not be loaded") from exc
                codes = self._learned_planner.plan(text, language="hksl")
                options["compiled"] = ground_learned_plan(text, codes, self._learned_planner.catalog, self.lexicon_bank)
        schedule = self.lexicon_bank.plan_utterance_anchors(text, sign_language=sign_language, device=self.device, **options)
        if schedule is not None:
            contexts = self._schedule_contexts(schedule, plan)
            schedule = self._fit_schedule_timing(schedule, contexts, duration_frames) if contexts is not None else None
        if self.planner_adapter:
            if schedule is None:
                raise LearnedPlanRejected("The learned HKSL plan does not fit the requested clause spans or frame budget")
            return self._issued_learned_schedules.issue(schedule)
        return schedule

    @torch.inference_mode()
    def stream_chunks(
        self, text: str, *, sign_language: str = "hksl", nmm_tags: Sequence[str] = (),
        plan: Sequence[Any] | None = None, first_chunk_frames: int = 3, steady_chunk_frames: int = 6,
        num_steps: int = 10, duration_frames: int | None = None, solver: str = "midpoint",
        cfg_scales: Sequence[float] = CFG_SCALES, seed: int | None = None,
        window_frames: int | None = None, rig_capability: str = "articulated_55",
        caption_register: str | None = None, anchor_schedule=_AUTO_SCHEDULE, use_lexicon: bool = True,
    ) -> Iterator[tuple[MotionFrame, ...]]:
        """Commit one chunk per next(). Cache, decoder history, RNG and filter belong to this utterance."""
        if not text.strip() or not sign_language.strip():
            raise ValueError("Provide nonempty text and sign_language")
        if window_frames is None:
            window_frames = getattr(self.cfm.config, "window_frames", None) or 120
        if any(type(n) is not int or n < 1 for n in (first_chunk_frames, steady_chunk_frames, window_frames, num_steps)):
            raise ValueError("Chunk sizes, window_frames and num_steps must be positive integers")
        if duration_frames is not None and (type(duration_frames) is not int or duration_frames < 1):
            raise ValueError("duration_frames must be a positive integer")
        widths = (4, 6) if self.vae.config.latent_layout == "6group" and self.cfm.config.mode == "euclidean_fk" else (4,)
        if len(cfg_scales) not in widths or not all(math.isfinite(w) for w in cfg_scales):
            raise ValueError("Invalid per-part CFG scales for this checkpoint")
        generator = torch.Generator(device=self.device)
        if seed is None:
            generator.seed()
        else:
            generator.manual_seed(seed)
        cache = HistoryKVCache(window_frames=window_frames)
        smoother = _default_smoother()
        calm_clamp_root = os.getenv("OPENDEAF_V3_CALM_BODY_SMOOTH", "").strip().lower() in {"1", "true", "yes"}
        raw_proj_alpha = os.getenv("OPENDEAF_V3_PROJFLOW_ALPHA", "").strip()
        try:
            projflow_alpha = max(0.0, min(1.0, float(raw_proj_alpha))) if raw_proj_alpha else 0.0
        except ValueError:
            projflow_alpha = 0.0
        use_vel_barrier = os.getenv("OPENDEAF_V3_VELOCITY_BARRIER", "").strip().lower() in {"1", "true", "yes"}
        root_anchor: torch.Tensor | None = None
        latent_history = id_history = None
        prev_tail: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None
        offset = chunk_id = 0

        # Lazily expand clauses into zero-truncation multi-window HKSL anchor plans
        use_bank = use_lexicon and self.lexicon_bank is not None and self.cfm.config.mode == "euclidean_fk"
        learned_hksl = self.planner_adapter and sign_language.strip().lower() == "hksl"
        if learned_hksl:
            _check_learned_context(plan, nmm_tags=nmm_tags, caption_register=caption_register)
            if not use_bank:
                raise LearnedPlanRejected("The learned HKSL path requires the motion bank")
        elif self.planner_adapter and any((_clause_field(c, "sign_language") or sign_language).strip().lower() == "hksl"
                                          for c in plan or ()):
            raise LearnedPlanRejected("HKSL clauses require an HKSL utterance and an accepted learned schedule")
        if anchor_schedule is _AUTO_SCHEDULE:
            anchor_schedule = self.prepare_anchor_schedule(text, sign_language=sign_language, plan=plan,
                                                          duration_frames=duration_frames, use_lexicon=use_lexicon)
        if learned_hksl:
            anchor_schedule = self._issued_learned_schedules.accepted(text, anchor_schedule)
        contexts = None
        if anchor_schedule is not None:
            if (not use_bank or sign_language.strip().lower() != "hksl" or anchor_schedule.source_text != text
                    or any((_clause_field(c, "sign_language") or sign_language).strip().lower() != "hksl"
                           for c in plan or ())):
                raise ValueError("Accepted HKSL schedule conflicts with the requested text or language")
            contexts = self._schedule_contexts(anchor_schedule, plan)
            if contexts is None:
                raise ValueError("Caller clause spans do not cover the accepted HKSL schedule")
            if self._fit_schedule_timing(anchor_schedule, contexts, duration_frames, retime=False) is None:
                raise ValueError("Accepted HKSL schedule conflicts with the requested timing")
        clause_lengths = {}
        if anchor_schedule is not None:
            for win in anchor_schedule.windows:
                clause_lengths[win.clause_index] = clause_lengths.get(win.clause_index, 0) + win.total_frames
        window_start_in_clause = 0
        previous_clause = None
        pending_frames = []
        commit_size = first_chunk_frames

        def _iter_scheduled_items():
            if anchor_schedule is not None:
                for i, win in enumerate(anchor_schedule.windows):
                    yield contexts[win.clause_index], win, i + 1 == len(anchor_schedule.windows)
                return
            for i, (clause, is_last_raw) in enumerate(_stream_clauses(text, plan)):
                yield (i, clause), None, is_last_raw

        previous_context = None
        for (context_index, clause), anchor_plan, last in _iter_scheduled_items():
            if anchor_schedule is not None and anchor_plan.clause_index != previous_clause:
                window_start_in_clause = 0
                previous_clause = anchor_plan.clause_index
            if context_index != previous_context and _clause_field(clause, "discontinuity", False):
                cache.reset()
                smoother.reset()
                root_anchor = None
                latent_history = id_history = None
                prev_tail = None
            previous_context = context_index
            phrase = clause if isinstance(clause, str) else _clause_field(clause, "text")
            if not isinstance(phrase, str) or not phrase.strip():
                raise ValueError("Each clause needs nonempty text")
            controls = _clause_field(clause, "controls_requested", _clause_field(clause, "nmm_tags", ()))
            clause_lang = _clause_field(clause, "sign_language") or sign_language
            # Align Qwen3-4B conditioning text with the clause's compiled HKSL anchor sequence
            cond_phrase = (
                anchor_plan.conditioning_text
                if (anchor_plan is not None and getattr(anchor_plan, "conditioning_text", ""))
                else phrase
            )
            clause_nmm_cues = tuple(getattr(anchor_plan, "nmm_cues", ())) if anchor_plan is not None else ()
            clause_spatial = getattr(anchor_plan, "spatial", None) if anchor_plan is not None else None
            effective_tags = () if learned_hksl else (*nmm_tags, *controls)
            clause_ds: torch.Tensor | None = None
            if (
                not learned_hksl
                and getattr(self.cfm.config, "discourse_dim", 0) >= 46
                and any(t.startswith("[STATUS_") for t in self.supported_controls)
            ):
                status_tag = next((t for t in effective_tags if t.startswith("[STATUS_")), None)
                status_name: str | None = None
                if status_tag is not None:
                    cand = status_tag[len("[STATUS_") : -1]
                    if cand in STATUS_TAGS:
                        status_name = cand
                elif anchor_plan is not None:
                    cue_kinds = {getattr(c, "kind", "") for c in clause_nmm_cues}
                    if "NEG_BACKWARD_TILT" in cue_kinds:
                        status_name = (
                            "NOT_YET"
                            if any(m in phrase for m in ("仲未", "還未", "仍未", "尚未", "暫未"))
                            else "NEGATED"
                        )
                    elif "POLAR_BROW_RAISE" in cue_kinds or "WH_BROW_RAISE_GAZE" in cue_kinds:
                        status_name = "UNSPECIFIED"
                nmm_flag_tags = [
                    t for t in effective_tags
                    if t in (
                        "[HKSL_POLAR_BROW_RAISE]",
                        "[HKSL_WH_BROW_RAISE_GAZE]",
                        "[HKSL_CONDITIONAL_BROW_FORWARD]",
                        "[HKSL_NEG_BACKWARD_TILT]",
                        "[HKSL_TOPIC_BROW_RAISE]",
                    )
                ]
                if status_name is not None or nmm_flag_tags:
                    if status_name is not None and f"[STATUS_{status_name}]" not in effective_tags:
                        effective_tags = (*effective_tags, f"[STATUS_{status_name}]")
                    probs = [1.0 if s == status_name else 0.0 for s in STATUS_TAGS] if status_name is not None else None
                    clause_ds = encode_status_discourse_vector(
                        status_name,
                        status_probs=probs,
                        nmm_flags=nmm_flag_tags or None,
                        discourse_dim=int(self.cfm.config.discourse_dim),
                        device=self.device,
                    ).unsqueeze(0)
            cond = self._conditioning(
                cond_phrase,
                "hksl" if learned_hksl else clause_lang,
                effective_tags,
                caption_register=None if learned_hksl else _clause_field(clause, "caption_register", caption_register),
            )
            clause_start = offset
            if anchor_plan is not None:
                horizon = end = offset + anchor_plan.total_frames
            elif last and duration_frames is not None:
                horizon = end = duration_frames
            else:
                length = _clause_field(clause, "duration_frames")
                if length is None:
                    length = math.ceil(self.cfm.predict_duration(cond, discourse_state=clause_ds).mean_frames.item())
                if type(length) is not int or length <= 0:
                    raise ValueError("Clause duration_frames must be a positive integer")
                horizon = end = offset + length
                if not last:
                    # Switch conditioning only between complete streaming commits.
                    tail = max(0, end - first_chunk_frames)
                    end = first_chunk_frames + math.ceil(tail / steady_chunk_frames) * steady_chunk_frames
                if duration_frames is not None:
                    end = min(end, duration_frames)
            clause_total_len = max(1, end - clause_start)
            is_first_chunk_of_clause = True
            while offset < end:
                n = min(first_chunk_frames if offset == 0 else steady_chunk_frames, end - offset)
                a_lat = a_mask = None
                if anchor_plan is not None:
                    loc0 = offset - clause_start
                    loc1 = loc0 + n
                    a_lat = anchor_plan.anchor_latents[:, loc0:loc1]
                    a_mask = anchor_plan.anchor_mask[:, loc0:loc1]
                sample_kw = dict(
                    kv_cache=cache, frame_offset=offset,
                    discourse_state=clause_ds,
                    anchor_latents=a_lat, anchor_mask=a_mask,
                    num_steps=num_steps, solver=solver,
                    cfg_scales=tuple(cfg_scales), window_frames=window_frames, generator=generator,
                )
                if projflow_alpha > 0.0:
                    sample_kw["anchor_proj_alpha"] = projflow_alpha
                out, cache = self.cfm.sample_chunk_cached(
                    cond, n, duration_frames or max(horizon, offset + n), **sample_kw)
                if out.latents is not None:
                    # Decode the active chunk against committed latents under explicit chunk IDs.
                    z = out.latents
                    ids = torch.full((n,), chunk_id, device=z.device, dtype=torch.long)
                    if latent_history is not None:
                        z = torch.cat((latent_history, z), dim=1)
                        ids = torch.cat((id_history, ids))
                    decoded = self.vae.decode(z, chunk_ids=ids)
                    root, rot, face = decoded.root_xyz[0, -n:], decoded.rot6d[0, -n:], decoded.face_weights[0, -n:]
                    start = max(0, len(ids) - window_frames + 1)
                    latent_history, id_history = z[:, start:], ids[start:]
                else:
                    root, rot, face = out.root_xyz[0], out.rot6d[0], out.face_weights[0]
                if clause_nmm_cues:
                    face, rot = apply_hksl_nmm_overlay(
                        face, rot, clause_nmm_cues,
                        local_start=window_start_in_clause + offset - clause_start,
                        clause_length=clause_lengths.get(previous_clause, clause_total_len),
                    )
                if clause_spatial is not None:
                    rot = apply_hksl_discourse_spatial_overlay(
                        rot, clause_spatial,
                        local_start=offset - clause_start,
                        clause_length=clause_total_len,
                        anchor_spans=getattr(anchor_plan, "spans", ()),
                    )
                if is_first_chunk_of_clause and prev_tail is not None and n >= 2:
                    root, rot, face = stitch_seam_c1(
                        prev_tail[0], prev_tail[1], prev_tail[2],
                        root, rot, face,
                        seam_frames=min(4, n),
                    )
                is_first_chunk_of_clause = False
                rot, root, face = smoother.filter_sequence(rot, root, face)
                if use_vel_barrier:
                    # Certify final emitted trajectory AFTER smoothing so no downstream filter
                    # can invalidate the SafeFlowMatcher angular velocity bound.
                    rot = apply_kinematic_velocity_barrier(
                        rot, prev_tail[1] if prev_tail is not None else None
                    )
                if calm_clamp_root and root.numel() > 0:
                    if root_anchor is None:
                        root_anchor = root[0].detach().clone()
                    limits = torch.tensor((0.06, 0.025, 0.05), device=root.device, dtype=root.dtype)
                    root = root_anchor + (root - root_anchor).clamp(-limits, limits)
                if n == 1 and prev_tail is not None:
                    # The seam derivative uses the last two emitted frames, even across a short commit.
                    prev_tail = tuple(torch.cat((prev[-1:], cur.detach())) for prev, cur in zip(prev_tail, (root, rot, face)))
                else:
                    prev_tail = (root[-2:].detach().clone(), rot[-2:].detach().clone(), face[-2:].detach().clone())
                frames = motion_frames(root, rot, _gate_tongue(face, rig_capability))
                offset += n
                chunk_id += 1
                pending_frames.extend(frames)
                while len(pending_frames) >= commit_size:
                    yield tuple(pending_frames[:commit_size])
                    del pending_frames[:commit_size]
                    commit_size = steady_chunk_frames
            if anchor_schedule is not None:
                window_start_in_clause += anchor_plan.total_frames
            if offset == duration_frames:
                break
        if pending_frames:
            yield tuple(pending_frames)

    @torch.inference_mode()
    def synthesize(self, text: str, *, sign_language: str = "hksl", duration_frames: int | None = None,
                   num_steps: int = 8, solver: str = "euler", cfg_scales: tuple[float, float, float, float] = CFG_SCALES,
                   seed: int | None = None, clause_chunking: bool | None = None,
                   smooth_sigma: float = 1.1, pacing_factor: float = 1.25, nmm_tags: Sequence[str] = (),
                   plan: Sequence[Any] | None = None, rig_capability: str = "articulated_55",
                   caption_register: str | None = None, anchor_schedule=_AUTO_SCHEDULE) -> list[MotionFrame]:
        if (plan or (self.planner_adapter and sign_language.strip().lower() == "hksl")
                or (anchor_schedule is not _AUTO_SCHEDULE and anchor_schedule is not None)):
            return [f for chunk in self.stream_chunks(text, sign_language=sign_language, plan=plan, nmm_tags=nmm_tags,
                                                      duration_frames=duration_frames, num_steps=num_steps, solver=solver,
                                                      cfg_scales=cfg_scales, seed=seed, rig_capability=rig_capability,
                                                      caption_register=caption_register, anchor_schedule=anchor_schedule)
                    for f in chunk]
        if not text.strip() or not sign_language.strip():
            raise ValueError("Provide nonempty text and sign_language")
        if duration_frames is not None and (type(duration_frames) is not int or duration_frames < 1):
            raise ValueError("duration_frames must be a positive integer")
        if len(cfg_scales) != 4 or not all(math.isfinite(w) for w in cfg_scales):
            raise ValueError("Expected four finite per-part CFG scales")

        max_model_frames = int(getattr(self.cfm.duration_predictor, "max_frames", 600))
        # Respect explicit duration_frames cleanly rather than silently discarding it inside chunking.
        if duration_frames is not None:
            use_chunking = False
        else:
            auto_chunk = max_model_frames >= 60
            use_chunking = auto_chunk if clause_chunking is None else bool(clause_chunking)

        if not use_chunking:
            cond = self._conditioning(text, sign_language, nmm_tags, caption_register=caption_register)
            g = None if seed is None else torch.Generator(device=self.device).manual_seed(seed)
            result = self.cfm.sample(cond, vae=self.vae, duration_frames=duration_frames, num_steps=num_steps,
                                     solver=solver, cfg_scales=cfg_scales, generator=g)
            root, rot6d, face = result.root_xyz[0], result.rot6d[0], result.face_weights[0]
            if smooth_sigma > 0.0:
                root, rot6d, face = retime_and_smooth_clause(
                    root, rot6d, face, target_frames=len(root), smooth_sigma=smooth_sigma
                )
            return motion_frames(root, rot6d, _gate_tongue(face, rig_capability))

        clauses = split_signing_clauses(text)
        if not clauses:
            clauses = [text.strip()]

        segments: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
        clause_cap = min(240, max_model_frames)
        for idx, clause in enumerate(clauses):
            cond = self._conditioning(clause, sign_language, nmm_tags, caption_register=caption_register)
            pred_frames = float(self.cfm.predict_duration(cond).mean_frames[0].item())
            readable = estimate_readable_clause_frames(clause, min_frames=56, max_frames=clause_cap)

            gen_floor = max(36, int(round(readable / 1.55)))
            gen_cap = min(clause_cap, max(int(round(pred_frames)), int(round(readable / 1.15))))
            gen_frames = max(gen_floor, min(gen_cap, int(round(pred_frames))))

            clause_seed = None if seed is None else seed + idx
            g = None if clause_seed is None else torch.Generator(device=self.device).manual_seed(clause_seed)
            result = self.cfm.sample(cond, vae=self.vae, duration_frames=gen_frames, num_steps=num_steps,
                                     solver=solver, cfg_scales=cfg_scales, generator=g)
            target_clause = min(
                int(round(gen_frames * 1.65)),
                max(readable, int(round(gen_frames * pacing_factor))),
            )
            seg = retime_and_smooth_clause(
                result.root_xyz[0],
                result.rot6d[0],
                result.face_weights[0],
                target_frames=target_clause,
                smooth_sigma=0.,
            )
            segments.append(seg)

        root_all, rot6d_all, face_all = bridge_clauses_so3(segments, bridge_frames=8)
        if smooth_sigma > 0:
            rot6d_all, root_all, face_all = CausalLieOneEuroFilter().filter_sequence(rot6d_all, root_all, face_all)
        return motion_frames(root_all, rot6d_all, _gate_tongue(face_all, rig_capability))

    def pack_stream(self, text: str, *, chunk_size: int = 6, stream_id: UUID | None = None,
                      t0_us: int = 0, **synthesis_options) -> tuple[dict[str, Any], list[bytes]]:
        """Return a JSON-serializable start control followed by contiguous binary chunks."""
        from opendeaf_pose import motion_v3 as wire

        if type(chunk_size) is not int or not 1 <= chunk_size <= 65535:
            raise ValueError("chunk_size must fit the OD3M uint16 frame count")
        stream_id = uuid4() if stream_id is None else stream_id
        start = wire.StartMessage(type="start", schema_id=wire.SCHEMA_ID, stream_id=str(stream_id),
                                  metadata_revision=0, rig_id=wire.RIG_ID, rig_hash=wire.RIG_HASH,
                                  fps=wire.FPS, t0_us=t0_us)
        frames = self.synthesize(text, **synthesis_options)
        chunks = [wire.pack_chunk(wire.MotionChunk(stream_id, i, start.metadata_revision, i + chunk_size >= len(frames),
                                                  tuple(frames[i:i + chunk_size])))
                  for i in range(0, len(frames), chunk_size)]
        return start.model_dump(mode="json"), chunks
