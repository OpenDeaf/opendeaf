"""Canonical torso/palm normalization, contact geometry, augmentation, and DWPose-128 adapter."""

from __future__ import annotations

from typing import Optional

import numpy as np

from .schema import (
    ARKIT_BLENDSHAPE_NAMES,
    BODY_SLICE,
    CANONICAL_FPS,
    FACE_SLICE,
    FINGERTIP_INDICES,
    HAND_DIM,
    HAND_KEY_VELOCITY_INDICES,
    LEFT_HAND_SLICE,
    NUM_ARKIT_BLENDSHAPES,
    NUM_BODY_JOINTS,
    NUM_FACE_RATIOS,
    NUM_HAND_JOINTS,
    RIGHT_HAND_SLICE,
    TOTAL_FRAME_DIM,
    CanonicalPoseClip,
    ClipProvenance,
)

EPS = 1e-6


def _build_arkit_mirror_indices() -> np.ndarray:
    """Derive exact Left <-> Right ARKit blendshape mirror permutation from ARKIT_BLENDSHAPE_NAMES."""
    name_to_idx = {name: i for i, name in enumerate(ARKIT_BLENDSHAPE_NAMES)}
    perm = np.arange(len(ARKIT_BLENDSHAPE_NAMES), dtype=np.intp)
    for i, name in enumerate(ARKIT_BLENDSHAPE_NAMES):
        if name.endswith("Left"):
            partner = name[:-4] + "Right"
            if partner in name_to_idx:
                perm[i] = name_to_idx[partner]
        elif name.endswith("Right"):
            partner = name[:-5] + "Left"
            if partner in name_to_idx:
                perm[i] = name_to_idx[partner]
    return perm


_ARKIT_MIRROR_INDICES = _build_arkit_mirror_indices()


def _normalize_vec(v: np.ndarray, fallback: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    if n < EPS:
        return fallback.copy()
    return v / n


def compute_hand_contact_distances(palm_joints: np.ndarray) -> np.ndarray:
    """Compute 15 pairwise distances: 10 fingertip-fingertip + 5 fingertip-palm-center."""
    dists = []
    for i in range(len(FINGERTIP_INDICES)):
        for j in range(i + 1, len(FINGERTIP_INDICES)):
            a = palm_joints[FINGERTIP_INDICES[i]]
            b = palm_joints[FINGERTIP_INDICES[j]]
            dists.append(float(np.linalg.norm(a - b)))
    palm_center = (palm_joints[0] + palm_joints[5] + palm_joints[17]) / 3.0
    for idx in FINGERTIP_INDICES:
        dists.append(float(np.linalg.norm(palm_joints[idx] - palm_center)))
    return np.asarray(dists, dtype=np.float32)


def _compute_torso_basis(body: np.ndarray, has_3d: bool) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Returns (origin[3], R_torso[3,3], shoulder_width, torso_height)."""
    l_sh = body[6]
    r_sh = body[7]
    mid_hip = body[12]
    origin = 0.5 * (l_sh + r_sh)

    sh_vec = (r_sh - l_sh).copy()
    up_vec = (origin - mid_hip).copy()
    if not has_3d:
        sh_vec[2] = 0.0
        up_vec[2] = 0.0

    shoulder_width = float(np.linalg.norm(sh_vec))
    torso_height = float(np.linalg.norm(up_vec))

    if not has_3d:
        ex = _normalize_vec(sh_vec, np.array([1.0, 0.0, 0.0], dtype=np.float32))
        ey = np.array([-ex[1], ex[0], 0.0], dtype=np.float32)
        if float(np.dot(ey, up_vec)) < 0:
            ey = -ey
        ez = _normalize_vec(np.cross(ex, ey), np.array([0.0, 0.0, 1.0], dtype=np.float32))
        return origin, np.stack([ex, ey, ez], axis=0), shoulder_width, torso_height

    ex = _normalize_vec(sh_vec, np.array([1.0, 0.0, 0.0], dtype=np.float32))
    ez = _normalize_vec(np.cross(ex, up_vec), np.array([0.0, 0.0, 1.0], dtype=np.float32))
    ey = _normalize_vec(np.cross(ez, ex), np.array([0.0, 1.0, 0.0], dtype=np.float32))
    ez = _normalize_vec(np.cross(ex, ey), np.array([0.0, 0.0, 1.0], dtype=np.float32))
    return origin, np.stack([ex, ey, ez], axis=0), shoulder_width, torso_height


def _normalize_hand_in_torso(
    hand_torso: np.ndarray, palm_scale: float, has_3d: bool, mirror_left: bool
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    safe_scale = max(palm_scale, EPS)
    pts = hand_torso.copy()
    if not has_3d:
        pts[:, 2] = 0.0
    if mirror_left:
        pts[:, 0] = -pts[:, 0]

    wrist = pts[0]
    rel = (pts - wrist) / safe_scale

    ey = _normalize_vec(rel[9], np.array([0.0, 1.0, 0.0], dtype=np.float32))
    side_hint = rel[5] - rel[17]
    ez = (
        _normalize_vec(np.cross(side_hint, ey), np.array([0.0, 0.0, 1.0], dtype=np.float32))
        if has_3d
        else np.array([0.0, 0.0, 1.0], dtype=np.float32)
    )
    ex = _normalize_vec(np.cross(ey, ez), np.array([1.0, 0.0, 0.0], dtype=np.float32))
    ez = _normalize_vec(np.cross(ex, ey), np.array([0.0, 0.0, 1.0], dtype=np.float32))

    basis = np.stack([ex, ey, ez], axis=0)  # [3, 3]
    palm_joints = rel @ basis.T
    if not has_3d:
        palm_joints[:, 2] = 0.0
    contacts = compute_hand_contact_distances(palm_joints)
    rot6d = np.concatenate([ex, ey], axis=0).astype(np.float32)
    return rot6d, palm_joints.astype(np.float32), contacts


def _estimate_head_rot6d(
    body_canonical: np.ndarray,
    has_3d: bool,
    body_conf: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Estimate head 6D orientation in torso canonical space from eyes and ears.

    Uses the horizontal anatomical ear-to-eye axis (matching TS `estimateHeadRot6dFromBody`).
    """
    l_eye = body_canonical[2]
    r_eye = body_canonical[3]
    l_ear = body_canonical[4]
    r_ear = body_canonical[5]
    ex = _normalize_vec(r_eye - l_eye, np.array([1.0, 0.0, 0.0], dtype=np.float32))
    fallback_forward = np.array([0.0, 0.0, 1.0], dtype=np.float32)

    forward_hint = fallback_forward
    if has_3d:
        l_ear_ok = body_conf is None or float(body_conf[4]) >= 0.05
        r_ear_ok = body_conf is None or float(body_conf[5]) >= 0.05
        if l_ear_ok or r_ear_ok:
            eye_mid = 0.5 * (l_eye + r_eye)
            if l_ear_ok and r_ear_ok:
                ear_mid = 0.5 * (l_ear + r_ear)
            elif l_ear_ok:
                ear_mid = l_ear
            else:
                ear_mid = r_ear
            candidate = eye_mid - ear_mid
            cross_cand = np.cross(candidate, ex)
            if float(np.linalg.norm(cross_cand)) >= EPS and float(cross_cand[1]) >= 0.0:
                forward_hint = candidate

    ey = _normalize_vec(np.cross(forward_hint, ex), np.array([0.0, 1.0, 0.0], dtype=np.float32))
    return np.concatenate([ex, ey], axis=0).astype(np.float32)


def normalize_holistic_sequence(
    body_xyz: np.ndarray,
    body_conf: np.ndarray,
    *,
    clip_id: str,
    sign_language: str,
    provenance: ClipProvenance,
    left_hand_xyz: Optional[np.ndarray] = None,
    left_hand_conf: Optional[np.ndarray] = None,
    right_hand_xyz: Optional[np.ndarray] = None,
    right_hand_conf: Optional[np.ndarray] = None,
    arkit_blendshapes: Optional[np.ndarray] = None,
    face_ratios: Optional[np.ndarray] = None,
    face_ratios_mask: Optional[np.ndarray] = None,
    head_rot6d: Optional[np.ndarray] = None,
    has_3d: bool = True,
    spoken_language: Optional[str] = None,
    written_script: Optional[str] = None,
    fps: int = CANONICAL_FPS,
) -> CanonicalPoseClip:
    """Normalize raw holistic arrays into a CanonicalPoseClip [T, 356]."""
    body_xyz = np.asarray(body_xyz, dtype=np.float32)
    body_conf = np.asarray(body_conf, dtype=np.float32)
    t_len = int(body_xyz.shape[0])
    if body_xyz.shape != (t_len, NUM_BODY_JOINTS, 3):
        raise ValueError(f"Expected body_xyz shape [T, {NUM_BODY_JOINTS}, 3], got {body_xyz.shape}")
    if face_ratios_mask is not None:
        face_ratios_mask = np.asarray(face_ratios_mask, dtype=bool)
        if face_ratios_mask.shape != (t_len,):
            raise ValueError(f"Expected face_ratios_mask shape ({t_len},), got {face_ratios_mask.shape}")

    bases = []
    origins = []
    sh_widths = []
    torso_heights = []
    for t in range(t_len):
        origin, r_mat, sh_w, torso_h = _compute_torso_basis(body_xyz[t], has_3d)
        bases.append((origin, r_mat))
        origins.append(origin)
        if sh_w > EPS:
            sh_widths.append(sh_w)
        if torso_h > EPS:
            torso_heights.append(torso_h)

    med_sh = float(np.median(sh_widths)) if sh_widths else 0.35
    med_torso = float(np.median(torso_heights)) if torso_heights else 0.5
    clip_scale = max(0.65 * med_torso if med_sh < 0.35 * med_torso else med_sh, EPS)
    clip_origin = np.median(np.stack(origins, axis=0), axis=0).astype(np.float32) if origins else np.zeros(3, dtype=np.float32)

    def _median_palm_scale(h_xyz: Optional[np.ndarray], h_conf: Optional[np.ndarray]) -> float:
        if h_xyz is None:
            return 0.22
        spans = []
        for t in range(t_len):
            if h_conf is not None and float(np.mean(h_conf[t])) < 0.05:
                continue
            span = float(np.linalg.norm(h_xyz[t, 9] - h_xyz[t, 0])) / clip_scale
            if span > EPS:
                spans.append(span)
        return float(np.median(spans)) if spans else 0.22

    left_palm_scale = _median_palm_scale(left_hand_xyz, left_hand_conf)
    right_palm_scale = _median_palm_scale(right_hand_xyz, right_hand_conf)

    features = np.zeros((t_len, TOTAL_FRAME_DIM), dtype=np.float32)
    confidence = np.zeros((t_len, 4), dtype=np.float32)
    has_3d_arr = np.full((t_len,), has_3d, dtype=bool)
    has_lh_arr = np.zeros((t_len,), dtype=bool)
    has_rh_arr = np.zeros((t_len,), dtype=bool)
    has_arkit_arr = np.zeros((t_len,), dtype=bool)
    has_ratios_arr = np.zeros((t_len,), dtype=bool)

    prev_body: Optional[np.ndarray] = None
    prev_lh_key: Optional[np.ndarray] = None
    prev_rh_key: Optional[np.ndarray] = None
    prev_head_rot: Optional[np.ndarray] = None

    for t in range(t_len):
        origin, r_mat = bases[t]
        b_can = ((body_xyz[t] - origin) / clip_scale) @ r_mat.T
        if not has_3d:
            b_can[:, 2] = 0.0
        b_vel = np.zeros_like(b_can) if prev_body is None else (b_can - prev_body)
        features[t, BODY_SLICE] = np.concatenate([b_can.reshape(-1), b_vel.reshape(-1)])

        def _pack_hand(
            h_xyz: Optional[np.ndarray],
            h_conf: Optional[np.ndarray],
            palm_scale: float,
            mirror_left: bool,
            prev_key: Optional[np.ndarray],
        ) -> tuple[np.ndarray, Optional[np.ndarray], bool, float]:
            if h_xyz is None:
                return np.zeros(HAND_DIM, dtype=np.float32), None, False, 0.0
            conf_val = float(np.clip(np.mean(h_conf[t]), 0.0, 1.0)) if h_conf is not None else 1.0
            if conf_val < 0.05:
                return np.zeros(HAND_DIM, dtype=np.float32), None, False, 0.0
            h_torso = ((h_xyz[t] - origin) / clip_scale) @ r_mat.T
            if not has_3d:
                h_torso[:, 2] = 0.0
            rot6d, palm_j, contacts = _normalize_hand_in_torso(h_torso, palm_scale, has_3d, mirror_left)
            key_pos = np.stack(
                [h_torso[0] if idx == 0 else palm_j[idx] for idx in HAND_KEY_VELOCITY_INDICES],
                axis=0,
            )
            key_vel = np.zeros_like(key_pos) if prev_key is None else (key_pos - prev_key)
            vec = np.concatenate([rot6d, palm_j[1:].reshape(-1), contacts, key_vel.reshape(-1)])
            return vec.astype(np.float32), key_pos, True, conf_val

        lh_vec, prev_lh_key, has_lh, lh_c = _pack_hand(
            left_hand_xyz, left_hand_conf, left_palm_scale, True, prev_lh_key
        )
        rh_vec, prev_rh_key, has_rh, rh_c = _pack_hand(
            right_hand_xyz, right_hand_conf, right_palm_scale, False, prev_rh_key
        )
        features[t, LEFT_HAND_SLICE] = lh_vec
        features[t, RIGHT_HAND_SLICE] = rh_vec
        has_lh_arr[t] = has_lh
        has_rh_arr[t] = has_rh

        h_rot = (
            np.asarray(head_rot6d[t], dtype=np.float32)
            if head_rot6d is not None
            else _estimate_head_rot6d(b_can, has_3d, body_conf[t])
        )
        h_rot_vel = np.zeros(6, dtype=np.float32) if prev_head_rot is None else (h_rot - prev_head_rot)
        arkit = (
            np.clip(np.asarray(arkit_blendshapes[t], dtype=np.float32), 0.0, 1.0)
            if arkit_blendshapes is not None
            else np.zeros(NUM_ARKIT_BLENDSHAPES, dtype=np.float32)
        )
        has_arkit_arr[t] = arkit_blendshapes is not None
        ratio_supported = face_ratios is not None and (
            face_ratios_mask is None or bool(face_ratios_mask[t])
        )
        ratios = (
            np.asarray(face_ratios[t], dtype=np.float32)
            if ratio_supported
            else np.zeros(NUM_FACE_RATIOS, dtype=np.float32)
        )
        has_ratios_arr[t] = ratio_supported
        features[t, FACE_SLICE] = np.concatenate([h_rot, h_rot_vel, arkit, ratios])

        b_c = float(np.clip(np.mean(body_conf[t]), 0.0, 1.0))
        f_c = max(b_c, 0.8) if (has_arkit_arr[t] or has_ratios_arr[t]) else b_c
        confidence[t] = [b_c, lh_c, rh_c, f_c]

        prev_body = b_can
        prev_head_rot = h_rot

    return CanonicalPoseClip(
        clip_id=clip_id,
        sign_language=sign_language,
        spoken_language=spoken_language,
        written_script=written_script,
        features=features,
        confidence=confidence,
        has_3d=has_3d_arr,
        has_left_hand=has_lh_arr,
        has_right_hand=has_rh_arr,
        has_arkit_face=has_arkit_arr,
        has_face_ratios=has_ratios_arr,
        provenance=provenance,
        fps=fps,
        clip_origin=clip_origin,
        clip_scale=clip_scale,
        left_palm_scale=left_palm_scale,
        right_palm_scale=right_palm_scale,
    )


def compute_face_ratios_from_68(
    face68_xy: np.ndarray,
    face68_conf: Optional[np.ndarray] = None,
    *,
    min_confidence: float = 0.05,
    return_mask: bool = False,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Compute 10 normalized geometric facial NMM ratios from 68-keypoint 2D DWPose/OpenPose face.

    Requires measured contributing landmarks (`conf >= min_confidence` and finite coords)
    and a non-degenerate inter-ocular denominator (`inter_ocular > EPS`). Unsupported
    channels or frames are emitted as `0.0` (never fabricating `lip_pucker=5.0` from zero
    confidence) and flagged `False` in the returned frame-support mask.
    """
    arr = np.asarray(face68_xy, dtype=np.float32)
    if arr.ndim != 3 or arr.shape[1] != 68 or arr.shape[2] < 2:
        raise ValueError(f"Expected face68_xy shape [T, 68, 2|3], got {arr.shape}")
    t_len = int(arr.shape[0])
    xy = arr[:, :, :2]

    if face68_conf is not None:
        conf = np.asarray(face68_conf, dtype=np.float32)
        if conf.shape != (t_len, 68):
            raise ValueError(f"Expected face68_conf shape ({t_len}, 68), got {conf.shape}")
    elif arr.shape[2] >= 3:
        conf = arr[:, :, 2]
    else:
        conf = np.ones((t_len, 68), dtype=np.float32)

    ratios = np.zeros((t_len, NUM_FACE_RATIOS), dtype=np.float32)
    supported = np.zeros((t_len,), dtype=bool)

    for t in range(t_len):
        pts = xy[t]
        c = conf[t]

        def _group_measured(indices: tuple[int, ...] | range) -> bool:
            idx = list(indices)
            return bool(
                np.all(np.isfinite(pts[idx]))
                and np.all(np.isfinite(c[idx]))
                and np.all(c[idx] >= min_confidence)
            )

        eye_l_ok = _group_measured(range(36, 42))
        eye_r_ok = _group_measured(range(42, 48))
        if not (eye_l_ok and eye_r_ok):
            continue

        eye_l = np.mean(pts[36:42], axis=0)
        eye_r = np.mean(pts[42:48], axis=0)
        inter_ocular = float(np.linalg.norm(eye_r - eye_l))
        if not np.isfinite(inter_ocular) or inter_ocular <= EPS:
            continue

        brow_l_ok = _group_measured(range(17, 22))
        brow_r_ok = _group_measured(range(22, 27))
        furrow_ok = _group_measured((21, 22))
        mouth_corners_ok = _group_measured((48, 54))
        mouth_vertical_ok = _group_measured((62, 66))

        left_brow_h = float(np.linalg.norm(np.mean(pts[17:22], axis=0) - eye_l)) / inter_ocular if brow_l_ok else 0.0
        right_brow_h = float(np.linalg.norm(np.mean(pts[22:27], axis=0) - eye_r)) / inter_ocular if brow_r_ok else 0.0
        brow_furrow = float(np.linalg.norm(pts[22] - pts[21])) / inter_ocular if furrow_ok else 0.0

        left_eye_open = float(np.linalg.norm(pts[37] - pts[41]) + np.linalg.norm(pts[38] - pts[40])) / (2.0 * inter_ocular)
        right_eye_open = float(np.linalg.norm(pts[43] - pts[47]) + np.linalg.norm(pts[44] - pts[46])) / (2.0 * inter_ocular)

        mouth_w = float(np.linalg.norm(pts[54] - pts[48])) / inter_ocular if mouth_corners_ok else 0.0
        mouth_open = float(np.linalg.norm(pts[66] - pts[62])) / inter_ocular if mouth_vertical_ok else 0.0
        mouth_aspect = (
            mouth_open / mouth_w
            if (mouth_corners_ok and mouth_vertical_ok and mouth_w > EPS)
            else 0.0
        )
        lip_pucker = 1.0 / max(mouth_w + 0.2, EPS) if mouth_corners_ok else 0.0
        lip_corner_asym = float(pts[54, 1] - pts[48, 1]) / inter_ocular if mouth_corners_ok else 0.0

        ratios[t] = [
            left_brow_h,
            right_brow_h,
            brow_furrow,
            left_eye_open,
            right_eye_open,
            mouth_w,
            mouth_open,
            mouth_aspect,
            lip_pucker,
            lip_corner_asym,
        ]
        supported[t] = True

    # Clamp extreme 2D eye-distance division artifacts while preserving physical facial motion.
    clipped = np.clip(np.nan_to_num(ratios, nan=0.0, posinf=5.0, neginf=-5.0), -5.0, 5.0).astype(np.float32)
    clipped[~supported] = 0.0
    if return_mask:
        return clipped, supported
    return clipped


def coco133_to_dwpose128(
    keypoints_xy: np.ndarray,
    scores: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Convert COCO-WholeBody 133 keypoints (`[T, 133, 2|3]` or `[T, N, 133, 2|3]`) to DWPose-128 `[T, 128, 3]`."""
    kpts = np.asarray(keypoints_xy, dtype=np.float32)
    if kpts.ndim == 4:
        kpts = kpts[:, 0]
    if kpts.ndim != 3 or kpts.shape[1] != 133 or kpts.shape[2] < 2:
        raise ValueError(f"Expected COCO-133 shape [T, 133, 2|3], got {kpts.shape}")

    t_len = kpts.shape[0]
    xy = np.nan_to_num(kpts[:, :, :2], nan=0.0, posinf=0.0, neginf=0.0)

    if scores is not None:
        sc_arr = np.asarray(scores, dtype=np.float32)
        if sc_arr.ndim == 3:
            sc_arr = sc_arr[:, 0]
        if sc_arr.shape != (t_len, 133):
            raise ValueError(f"Expected COCO-133 scores shape {(t_len, 133)}, got {sc_arr.shape}")
        conf = np.clip(np.nan_to_num(sc_arr, nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0)
    elif kpts.shape[2] >= 3:
        conf = np.clip(np.nan_to_num(kpts[:, :, 2], nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0)
    else:
        conf = np.ones((t_len, 133), dtype=np.float32)

    out = np.zeros((t_len, 128, 3), dtype=np.float32)
    # OpenPose-18 mapping from COCO-17 body joints
    coco_to_op18 = (0, None, 6, 8, 10, 5, 7, 9, 12, 14, 16, 11, 13, 15, 2, 1, 4, 3)
    for op_idx, coco_idx in enumerate(coco_to_op18):
        if coco_idx is None:
            # Neck = midpoint of COCO left_shoulder (5) & right_shoulder (6)
            out[:, op_idx, :2] = 0.5 * (xy[:, 5] + xy[:, 6])
            out[:, op_idx, 2] = np.minimum(conf[:, 5], conf[:, 6])
        else:
            out[:, op_idx, :2] = xy[:, coco_idx]
            out[:, op_idx, 2] = conf[:, coco_idx]

    # Face (68 landmarks): COCO 23..90 -> DWPose 18..85
    out[:, 18:86, :2] = xy[:, 23:91]
    out[:, 18:86, 2] = conf[:, 23:91]
    # Left Hand (21): COCO 91..111 -> DWPose 86..106
    out[:, 86:107, :2] = xy[:, 91:112]
    out[:, 86:107, 2] = conf[:, 91:112]
    # Right Hand (21): COCO 112..132 -> DWPose 107..127
    out[:, 107:128, :2] = xy[:, 112:133]
    out[:, 107:128, 2] = conf[:, 112:133]
    return out


def dwpose128_to_canonical(
    keypoints_xyc: np.ndarray,
    *,
    clip_id: str,
    sign_language: str,
    provenance: ClipProvenance,
    spoken_language: Optional[str] = None,
    written_script: Optional[str] = None,
) -> CanonicalPoseClip:
    """Convert SignVerse-2M / DWPose 128-keypoint 2D arrays [T, 128, 3] (x, y, conf) into CanonicalPoseClip.

    DWPose-128 layout:
      - [0..18):   18 OpenPose body keypoints
      - [18..86):  68 facial landmarks
      - [86..107): 21 left-hand landmarks
      - [107..128): 21 right-hand landmarks
    """
    arr = np.asarray(keypoints_xyc, dtype=np.float32)
    if arr.ndim != 3 or arr.shape[1] != 128 or arr.shape[2] < 2:
        raise ValueError(f"Expected DWPose-128 shape [T, 128, 3], got {arr.shape}")

    t_len = arr.shape[0]
    xy = arr[:, :, :2].copy()
    # Flip image-space y so +y points upward like 3D canonical space
    xy[:, :, 1] = -xy[:, :, 1]
    conf = arr[:, :, 2] if arr.shape[2] >= 3 else np.ones((t_len, 128), dtype=np.float32)

    # OpenPose-18 indices:
    # 0:nose, 1:neck, 2:r_sh, 3:r_elb, 4:r_wri, 5:l_sh, 6:l_elb, 7:l_wri,
    # 8:r_hip, 11:l_hip, 14:r_eye, 15:l_eye, 16:r_ear, 17:l_ear
    mid_hip_xy = 0.5 * (xy[:, 8] + xy[:, 11])
    mid_hip_c = 0.5 * (conf[:, 8] + conf[:, 11])

    body_map = [0, 1, 15, 14, 17, 16, 5, 2, 6, 3, 7, 4]
    body_xyz = np.zeros((t_len, NUM_BODY_JOINTS, 3), dtype=np.float32)
    body_conf = np.zeros((t_len, NUM_BODY_JOINTS), dtype=np.float32)
    for out_idx, op_idx in enumerate(body_map):
        body_xyz[:, out_idx, :2] = xy[:, op_idx]
        body_conf[:, out_idx] = conf[:, op_idx]
    body_xyz[:, 12, :2] = mid_hip_xy
    body_conf[:, 12] = mid_hip_c

    lh_xyz = np.zeros((t_len, NUM_HAND_JOINTS, 3), dtype=np.float32)
    lh_xyz[:, :, :2] = xy[:, 86:107]
    lh_conf = conf[:, 86:107]

    rh_xyz = np.zeros((t_len, NUM_HAND_JOINTS, 3), dtype=np.float32)
    rh_xyz[:, :, :2] = xy[:, 107:128]
    rh_conf = conf[:, 107:128]

    face_ratios, face_ratios_mask = compute_face_ratios_from_68(
        xy[:, 18:86], conf[:, 18:86], return_mask=True
    )

    return normalize_holistic_sequence(
        body_xyz,
        body_conf,
        clip_id=clip_id,
        sign_language=sign_language,
        provenance=provenance,
        left_hand_xyz=lh_xyz,
        left_hand_conf=lh_conf,
        right_hand_xyz=rh_xyz,
        right_hand_conf=rh_conf,
        face_ratios=face_ratios,
        face_ratios_mask=face_ratios_mask,
        has_3d=False,
        spoken_language=spoken_language,
        written_script=written_script,
    )


def mirror_canonical_sequence(features: np.ndarray) -> np.ndarray:
    """Sagittal mirror augmentation on canonical [T, 356] features (body, L/R hands, and face/NMM)."""
    out = np.array(features, dtype=np.float32, copy=True)
    # Flip x coords of body positions & velocities + swap L/R symmetric body joints
    body = out[:, BODY_SLICE].reshape(-1, 2, NUM_BODY_JOINTS, 3)
    body[:, :, :, 0] *= -1.0
    for l_idx, r_idx in ((2, 3), (4, 5), (6, 7), (8, 9), (10, 11)):
        tmp = body[:, :, l_idx, :].copy()
        body[:, :, l_idx, :] = body[:, :, r_idx, :]
        body[:, :, r_idx, :] = tmp
    out[:, BODY_SLICE] = body.reshape(-1, 78)

    # Swap left and right hand canonical streams.
    # Indices [0..81) and [84..102) are already mirror-shared, while [81..84) holds
    # unmirrored torso-space wrist velocity (dx, dy, dz) whose X component must be reflected.
    lh = out[:, LEFT_HAND_SLICE].copy()
    rh = out[:, RIGHT_HAND_SLICE].copy()
    lh[:, 81] *= -1.0
    rh[:, 81] *= -1.0
    out[:, LEFT_HAND_SLICE] = rh
    out[:, RIGHT_HAND_SLICE] = lh

    # Mirror Face / NMM stream [282..356):
    #   [0..6)   headRot6d [ex, ey]  -> R' = M R M where M = diag(-1, 1, 1) => negate ex.y, ex.z, ey.x
    #   [6..12)  headRotVel          -> linear in headRot6d => same sign mask
    #   [12..64) 52 ARKit blendshapes -> swap paired Left <-> Right channels
    #   [64..74) 10 face ratios       -> swap L/R brow height (0<->1), L/R eye open (3<->4), negate lip_corner_asym (9)
    face = out[:, FACE_SLICE].copy()
    face[:, [1, 2, 3, 7, 8, 9]] *= -1.0
    arkit_end = 12 + NUM_ARKIT_BLENDSHAPES
    face[:, 12:arkit_end] = face[:, 12:arkit_end][:, _ARKIT_MIRROR_INDICES]
    ratios = face[:, arkit_end:]
    ratios[:, [0, 1]] = ratios[:, [1, 0]]
    ratios[:, [3, 4]] = ratios[:, [4, 3]]
    ratios[:, 9] *= -1.0
    out[:, FACE_SLICE] = face
    return out


def unpack_streams(features: np.ndarray) -> dict[str, np.ndarray]:
    """Split [..., 356] array into named canonical stream views."""
    return {
        "body": features[..., BODY_SLICE],
        "left_hand": features[..., LEFT_HAND_SLICE],
        "right_hand": features[..., RIGHT_HAND_SLICE],
        "face": features[..., FACE_SLICE],
    }
