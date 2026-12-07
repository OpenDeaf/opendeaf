"""Unit tests verifying opendeaf_pose Python contract parity."""

import numpy as np

from opendeaf_pose import (
    ARKIT_BLENDSHAPE_NAMES,
    BODY_DIM,
    CANONICAL_FPS,
    FACE_DIM,
    HAND_DIM,
    TOTAL_FRAME_DIM,
    ClipProvenance,
    dwpose128_to_canonical,
    mirror_canonical_sequence,
    normalize_holistic_sequence,
    one_euro_smooth_array,
    resample_sequence,
    unpack_streams,
)


def _synthetic_3d_sequence(t_len: int = 12, offset: tuple[float, float, float] = (0.0, 0.0, 0.0), scale: float = 1.0):
    base_body = np.array(
        [
            [0.0, 0.30, 0.05],
            [0.0, 0.12, 0.0],
            [-0.06, 0.34, 0.04],
            [0.06, 0.34, 0.04],
            [-0.12, 0.32, -0.02],
            [0.12, 0.32, -0.02],
            [-0.20, 0.0, 0.0],
            [0.20, 0.0, 0.0],
            [-0.28, -0.22, 0.05],
            [0.28, -0.22, 0.05],
            [-0.18, -0.10, 0.18],
            [0.18, -0.10, 0.18],
            [0.0, -0.45, 0.0],
        ],
        dtype=np.float32,
    )
    body = np.repeat(base_body[None, :, :], t_len, axis=0)
    for t in range(t_len):
        body[t, 10, 1] += 0.01 * t
        body[t, 11, 1] += 0.01 * t
    body = body * scale + np.asarray(offset, dtype=np.float32)
    body_conf = np.full((t_len, 13), 0.95, dtype=np.float32)

    def _hand(wrist_idx: int, sign: float):
        rel = np.zeros((21, 3), dtype=np.float32)
        rel[4] = [0.8 * sign, 0.85, 0.15]
        rel[5] = [0.25 * sign, 0.85, 0.0]
        rel[8] = [0.25 * sign, 1.55, 0.0]
        rel[9] = [0.0, 0.95, 0.0]
        rel[12] = [0.0, 1.75, 0.0]
        rel[17] = [-0.42 * sign, 0.80, 0.0]
        rel[20] = [-0.42 * sign, 1.38, 0.0]
        rel *= 0.08 * scale
        return body[:, wrist_idx : wrist_idx + 1, :] + rel[None, :, :]

    lh = _hand(10, -1.0)
    rh = _hand(11, 1.0)
    h_conf = np.full((t_len, 21), 0.92, dtype=np.float32)
    arkit = np.full((t_len, 52), 0.1, dtype=np.float32)
    return body, body_conf, lh, h_conf, rh, h_conf, arkit


def test_canonical_dimensions_and_scale_translation_invariance():
    assert TOTAL_FRAME_DIM == 356
    assert BODY_DIM + HAND_DIM * 2 + FACE_DIM == 356

    prov = ClipProvenance(source="synthetic", license="private-local")
    a = _synthetic_3d_sequence(12, (0.0, 0.0, 0.0), 1.0)
    b = _synthetic_3d_sequence(12, (2.5, -1.3, 0.4), 2.2)

    clip_a = normalize_holistic_sequence(
        a[0], a[1], clip_id="a", sign_language="hksl", spoken_language="yue", written_script="zh-Hant-HK",
        provenance=prov, left_hand_xyz=a[2], left_hand_conf=a[3], right_hand_xyz=a[4], right_hand_conf=a[5],
        arkit_blendshapes=a[6], has_3d=True,
    )
    clip_b = normalize_holistic_sequence(
        b[0], b[1], clip_id="b", sign_language="hksl", spoken_language="yue", written_script="zh-Hant-HK",
        provenance=prov, left_hand_xyz=b[2], left_hand_conf=b[3], right_hand_xyz=b[4], right_hand_conf=b[5],
        arkit_blendshapes=b[6], has_3d=True,
    )
    clip_a.validate_shapes()
    assert np.allclose(clip_a.features, clip_b.features, atol=1e-4)

    # Mirror augmentation swaps L/R cleanly and preserves shape
    mirrored = mirror_canonical_sequence(clip_a.features)
    assert mirrored.shape == clip_a.features.shape
    streams_orig = unpack_streams(clip_a.features)
    streams_mir = unpack_streams(mirrored)
    assert np.allclose(streams_orig["left_hand"], streams_mir["right_hand"])


def test_dwpose128_converter_and_filters():
    t_len = 16
    kpts = np.zeros((t_len, 128, 3), dtype=np.float32)
    kpts[:, :, 2] = 0.9
    kpts[:, 5, :2] = [100.0, 200.0]  # l_shoulder
    kpts[:, 2, :2] = [200.0, 200.0]  # r_shoulder
    kpts[:, 8, :2] = [180.0, 350.0]  # r_hip
    kpts[:, 11, :2] = [120.0, 350.0]  # l_hip
    kpts[:, 18 + 36 : 18 + 42, :2] = [135.0, 130.0]
    kpts[:, 18 + 42 : 18 + 48, :2] = [165.0, 130.0]
    kpts[:, 86 + 9, :2] = [90.0, 170.0]
    kpts[:, 86 + 0, :2] = [90.0, 195.0]
    kpts[:, 107 + 9, :2] = [210.0, 170.0]
    kpts[:, 107 + 0, :2] = [210.0, 195.0]

    prov = ClipProvenance(source="signverse-2m", license="cc-by-nc-4.0", allow_public_training=True)
    clip = dwpose128_to_canonical(kpts, clip_id="sv-1", sign_language="hksl", provenance=prov)
    clip.validate_shapes()
    assert not bool(clip.has_3d.any())
    assert bool(clip.has_face_ratios.all())

    noisy = np.zeros((30, 3), dtype=np.float32)
    noisy[::2, 0] = 0.02
    noisy[1::2, 0] = -0.02
    smoothed = one_euro_smooth_array(noisy, fps=60.0)
    assert float(np.std(smoothed[4:, 0])) < float(np.std(noisy[4:, 0]))

    res = resample_sequence(smoothed, src_fps=60.0, dst_fps=CANONICAL_FPS)
    assert 11 <= res.shape[0] <= 14


def _head_pitch_yaw_deg(rot6d: np.ndarray) -> tuple[float, float]:
    ex = rot6d[:3]
    ey = rot6d[3:6]
    ez = np.cross(ex, ey)
    pitch = float(np.degrees(np.arctan2(-ez[1], ez[2])))
    yaw = float(np.degrees(np.arctan2(ez[0], ez[2])))
    return pitch, yaw


def test_head_rot6d_level_orientation_and_nod_shake_sensitivity():
    prov = ClipProvenance(source="synthetic", license="private-local")
    seq = _synthetic_3d_sequence(4)
    clip_default = normalize_holistic_sequence(
        seq[0], seq[1], clip_id="head-default", sign_language="hksl", provenance=prov, has_3d=True
    )
    rot_default = unpack_streams(clip_default.features)["face"][0, :6]
    default_pitch, default_yaw = _head_pitch_yaw_deg(rot_default)
    assert np.isclose(rot_default[0], 1.0, atol=1e-5)
    assert float(rot_default[4]) > 0.94
    assert abs(default_pitch) < 20.0
    assert abs(default_yaw) < 1e-3

    # Level anatomical straight-ahead head: |pitch| < 12 deg
    level_body = seq[0][0].copy()
    level_body[2] = [-0.06, 0.34, 0.05]  # left_eye
    level_body[3] = [0.06, 0.34, 0.05]   # right_eye
    level_body[4] = [-0.11, 0.33, -0.04]  # left_ear
    level_body[5] = [0.11, 0.33, -0.04]   # right_ear

    def _rotate_head(body_frame: np.ndarray, pitch_deg: float, yaw_deg: float) -> np.ndarray:
        out = body_frame.copy()
        pivot = out[1]
        p = np.radians(pitch_deg)
        y = np.radians(yaw_deg)
        rx = np.array([[1, 0, 0], [0, np.cos(p), -np.sin(p)], [0, np.sin(p), np.cos(p)]], dtype=np.float32)
        ry = np.array([[np.cos(y), 0, np.sin(y)], [0, 1, 0], [-np.sin(y), 0, np.cos(y)]], dtype=np.float32)
        rot = ry @ rx
        for idx in (0, 2, 3, 4, 5):
            out[idx] = pivot + rot @ (out[idx] - pivot)
        return out

    nod_body = _rotate_head(level_body, 30.0, 0.0)
    shake_body = _rotate_head(level_body, 0.0, 30.0)
    missing_ear_body = level_body.copy()
    missing_ear_body[[4, 5]] = 0.0

    body_seq = np.stack([level_body, nod_body, shake_body, missing_ear_body], axis=0)
    conf_seq = np.full((4, 13), 0.95, dtype=np.float32)
    conf_seq[3, [4, 5]] = 0.0

    clip = normalize_holistic_sequence(
        body_seq, conf_seq, clip_id="head-motion", sign_language="hksl", provenance=prov, has_3d=True
    )
    face = unpack_streams(clip.features)["face"]

    level_pitch, level_yaw = _head_pitch_yaw_deg(face[0, :6])
    assert abs(level_pitch) < 12.0
    assert abs(level_yaw) < 1e-3
    assert float(face[0, 4]) > 0.98

    nod_pitch, _ = _head_pitch_yaw_deg(face[1, :6])
    assert np.isclose(nod_pitch - level_pitch, 30.0, atol=0.2)

    _, shake_yaw = _head_pitch_yaw_deg(face[2, :6])
    assert np.isclose(shake_yaw, 30.0, atol=0.2)
    assert np.isclose(face[2, 2], -np.sin(np.radians(30.0)), atol=1e-3)

    # Missing ears fall back cleanly to identity head orientation
    assert np.allclose(face[3, :6], [1.0, 0.0, 0.0, 0.0, 1.0, 0.0], atol=1e-5)


def test_mirror_canonical_sequence_face_slice_and_involution():
    prov = ClipProvenance(source="synthetic", license="private-local")
    body, body_conf, lh, lh_conf, rh, rh_conf, _ = _synthetic_3d_sequence(6)

    # Build asymmetric head motion (pitch + yaw + roll), asymmetric ARKit, and asymmetric face ratios
    head_rot = np.zeros((6, 6), dtype=np.float32)
    for t in range(6):
        pitch = np.radians(15.0 + 3.0 * t)
        yaw = np.radians(25.0 + 2.0 * t)
        roll = np.radians(10.0 - 1.5 * t)
        rx = np.array([[1, 0, 0], [0, np.cos(pitch), -np.sin(pitch)], [0, np.sin(pitch), np.cos(pitch)]], dtype=np.float32)
        ry = np.array([[np.cos(yaw), 0, np.sin(yaw)], [0, 1, 0], [-np.sin(yaw), 0, np.cos(yaw)]], dtype=np.float32)
        rz = np.array([[np.cos(roll), -np.sin(roll), 0], [np.sin(roll), np.cos(roll), 0], [0, 0, 1]], dtype=np.float32)
        r = ry @ rx @ rz
        head_rot[t, :3] = r[:, 0]
        head_rot[t, 3:6] = r[:, 1]

    arkit = np.zeros((6, 52), dtype=np.float32)
    idx = {name: i for i, name in enumerate(ARKIT_BLENDSHAPE_NAMES)}
    arkit[:, idx["browDownLeft"]] = 0.8
    arkit[:, idx["browDownRight"]] = 0.1
    arkit[:, idx["eyeBlinkLeft"]] = 0.9
    arkit[:, idx["eyeBlinkRight"]] = 0.2
    arkit[:, idx["jawLeft"]] = 0.7
    arkit[:, idx["jawRight"]] = 0.05
    arkit[:, idx["mouthLeft"]] = 0.65
    arkit[:, idx["mouthRight"]] = 0.15
    arkit[:, idx["eyeLookInLeft"]] = 0.55
    arkit[:, idx["eyeLookInRight"]] = 0.12
    arkit[:, idx["eyeLookOutLeft"]] = 0.45
    arkit[:, idx["eyeLookOutRight"]] = 0.08
    arkit[:, idx["jawOpen"]] = 0.6
    arkit[:, idx["browInnerUp"]] = 0.4

    ratios = np.tile(
        np.array([0.85, 0.35, 0.5, 0.9, 0.25, 0.6, 0.3, 0.5, 1.2, 0.42], dtype=np.float32),
        (6, 1),
    )

    clip = normalize_holistic_sequence(
        body, body_conf, clip_id="mir-face", sign_language="hksl", provenance=prov,
        left_hand_xyz=lh, left_hand_conf=lh_conf, right_hand_xyz=rh, right_hand_conf=rh_conf,
        arkit_blendshapes=arkit, face_ratios=ratios, head_rot6d=head_rot, has_3d=True,
    )

    mirrored = mirror_canonical_sequence(clip.features)
    twice = mirror_canonical_sequence(mirrored)

    # Exact involution across all 356 channels
    assert np.allclose(twice, clip.features, atol=1e-6)

    orig_face = unpack_streams(clip.features)["face"]
    mir_face = unpack_streams(mirrored)["face"]

    # Head rotation: det(R') == +1, yaw & roll flip, pitch preserved, velocity mirrors consistently
    for t in range(6):
        ex_m, ey_m = mir_face[t, :3], mir_face[t, 3:6]
        ez_m = np.cross(ex_m, ey_m)
        r_m = np.column_stack([ex_m, ey_m, ez_m])
        assert np.isclose(float(np.linalg.det(r_m)), 1.0, atol=1e-5)

        ex_o, ey_o = orig_face[t, :3], orig_face[t, 3:6]
        r_o = np.column_stack([ex_o, ey_o, np.cross(ex_o, ey_o)])
        m_mat = np.diag([-1.0, 1.0, 1.0]).astype(np.float32)
        assert np.allclose(r_m, m_mat @ r_o @ m_mat, atol=1e-5)

        if t > 0:
            assert np.allclose(mir_face[t, 6:12], mir_face[t, :6] - mir_face[t - 1, :6], atol=1e-5)

    # Verify yaw sign flips while pitch stays constant on pure yaw/pitch checks
    orig_pitch, orig_yaw = _head_pitch_yaw_deg(orig_face[0, :6])
    mir_pitch, mir_yaw = _head_pitch_yaw_deg(mir_face[0, :6])
    assert np.isclose(mir_pitch, orig_pitch, atol=1e-3)
    assert np.isclose(mir_yaw, -orig_yaw, atol=1e-3)

    # ARKit L<->R swaps & symmetric preservation
    mir_arkit = mir_face[:, 12:64]
    for left_name, right_name in (
        ("browDownLeft", "browDownRight"),
        ("eyeBlinkLeft", "eyeBlinkRight"),
        ("jawLeft", "jawRight"),
        ("mouthLeft", "mouthRight"),
        ("eyeLookInLeft", "eyeLookInRight"),
        ("eyeLookOutLeft", "eyeLookOutRight"),
    ):
        assert np.allclose(mir_arkit[:, idx[left_name]], arkit[:, idx[right_name]])
        assert np.allclose(mir_arkit[:, idx[right_name]], arkit[:, idx[left_name]])
    assert np.allclose(mir_arkit[:, idx["jawOpen"]], arkit[:, idx["jawOpen"]])
    assert np.allclose(mir_arkit[:, idx["browInnerUp"]], arkit[:, idx["browInnerUp"]])

    # Geometric face ratios: swap 0<->1 (brow), 3<->4 (eye), negate 9 (lip_corner_asym)
    mir_ratios = mir_face[:, 64:74]
    assert np.allclose(mir_ratios[:, 0], ratios[:, 1])
    assert np.allclose(mir_ratios[:, 1], ratios[:, 0])
    assert np.allclose(mir_ratios[:, 3], ratios[:, 4])
    assert np.allclose(mir_ratios[:, 4], ratios[:, 3])
    assert np.allclose(mir_ratios[:, 9], -ratios[:, 9])
    assert np.allclose(mir_ratios[:, [2, 5, 6, 7, 8]], ratios[:, [2, 5, 6, 7, 8]])


def test_coco133_to_dwpose128_and_face_ratio_clamping() -> None:
    from opendeaf_pose import coco133_to_dwpose128, dwpose128_to_canonical

    rng = np.random.default_rng(123)
    coco = rng.normal(0.0, 0.25, size=(6, 1, 133, 2)).astype(np.float32)
    coco[:, 0, 5] = [-0.2, 0.0]  # left shoulder
    coco[:, 0, 6] = [0.2, 0.0]   # right shoulder
    coco[:, 0, 11] = [-0.15, 0.5]
    coco[:, 0, 12] = [0.15, 0.5]
    # Collapse all face eye landmarks on top of each other to trigger division by ~EPS!
    coco[:, 0, 23:91] = [0.0, -0.3]
    scores = np.full((6, 1, 133), 0.9, dtype=np.float32)

    dw = coco133_to_dwpose128(coco, scores)
    assert dw.shape == (6, 128, 3)
    # Neck = midpoint of shoulders (5 & 6)
    assert np.allclose(dw[:, 1, :2], 0.0, atol=1e-6)

    clip = dwpose128_to_canonical(
        dw,
        clip_id="csl-test",
        sign_language="csl",
        provenance=ClipProvenance(source="csl-news", license="research-only"),
    )
    assert np.all(np.isfinite(clip.features))
    face_ratios = unpack_streams(clip.features)["face"][:, 64:74]
    assert np.all(face_ratios >= -5.0) and np.all(face_ratios <= 5.0)
    assert not bool(clip.has_face_ratios.any())
    assert np.all(face_ratios == 0.0)


def test_fixed_grid_half_tick_and_measured_support() -> None:
    ramp4 = np.arange(4, dtype=np.float32)[:, None]
    res = resample_sequence(ramp4, src_fps=60.0, dst_fps=CANONICAL_FPS, return_support=True)
    assert np.allclose(res.values[:, 0], [0.0, 2.5], atol=1e-6)
    assert res.measured_mask.tolist() == [True, False]
    assert res.interpolated_mask.tolist() == [False, True]
    assert res.supported_mask.tolist() == [True, True]
    assert res.transform_version == "fixed_grid_v2"

    # Exact endpoint match at 5/60 s == 2/24 s marks both endpoints measured and middle interpolated.
    ramp6 = np.arange(6, dtype=np.float32)[:, None]
    res6 = resample_sequence(ramp6, src_fps=60.0, dst_fps=CANONICAL_FPS, return_support=True)
    assert np.allclose(res6.values[:, 0], [0.0, 2.5, 5.0], atol=1e-6)
    assert res6.measured_mask.tolist() == [True, False, True]
    assert res6.interpolated_mask.tolist() == [False, True, False]

    # Half-tick duration (3 * 24 / 48 == 1.5) stays within [0, duration] with zero extrapolation.
    res_half = resample_sequence(ramp4, src_fps=48.0, dst_fps=CANONICAL_FPS, return_support=True)
    assert np.allclose(res_half.values[:, 0], [0.0, 2.0], atol=1e-6)
    assert res_half.measured_mask.tolist() == [True, True]

    # Unobserved source endpoints prevent fabricating interior interpolated values.
    obs = np.array([True, True, False, True], dtype=bool)
    res_obs = resample_sequence(ramp4, src_fps=60.0, dst_fps=CANONICAL_FPS, observed_mask=obs, return_support=True)
    assert res_obs.supported_mask.tolist() == [True, False]
    assert res_obs.values[1, 0] == 0.0

    # Legacy rollback transform remains available for reading historical clips.
    legacy = resample_sequence(ramp4, src_fps=60.0, dst_fps=CANONICAL_FPS, transform_version="legacy_linspace_v1")
    assert np.allclose(legacy[:, 0], [0.0, 3.0], atol=1e-6)


def test_missing_face_and_raw_mirror_wrist_velocity() -> None:
    import pytest
    from opendeaf_pose.normalize import compute_face_ratios_from_68

    # 1. Zero-confidence 68 face landmarks must emit has_face_ratios=False and lip_pucker=0.0 (never 5.0).
    t_len = 6
    kpts = np.zeros((t_len, 128, 3), dtype=np.float32)
    kpts[:, :, 2] = 0.9
    kpts[:, 5, :2] = [100.0, 200.0]
    kpts[:, 2, :2] = [200.0, 200.0]
    kpts[:, 8, :2] = [180.0, 350.0]
    kpts[:, 11, :2] = [120.0, 350.0]
    # Put non-zero coordinates on face but zero out ALL 68 facial confidences.
    kpts[:, 18:86, :2] = 999.0
    kpts[:, 18:86, 2] = 0.0
    prov = ClipProvenance(source="dwpose-wilor", license="private-local")
    clip_missing_face = dwpose128_to_canonical(kpts, clip_id="no-face", sign_language="hksl", provenance=prov)
    clip_missing_face.validate_shapes()
    assert not bool(clip_missing_face.has_face_ratios.any())
    face_ratios = unpack_streams(clip_missing_face.features)["face"][:, 64:74]
    assert np.all(face_ratios == 0.0)
    assert float(face_ratios[0, 8]) == 0.0  # lip_pucker must be 0.0, not 5.0

    # Direct API: measured eyes + unmeasured mouth corners -> lip_pucker=0.0.
    f_xy = np.zeros((2, 68, 2), dtype=np.float32)
    f_xy[:, 36:42] = [10.0, 10.0]
    f_xy[:, 42:48] = [40.0, 10.0]
    f_conf = np.ones((2, 68), dtype=np.float32)
    f_conf[:, [48, 54]] = 0.0
    ratios_direct, mask_direct = compute_face_ratios_from_68(f_xy, f_conf, return_mask=True)
    assert bool(mask_direct.all())
    assert np.all(ratios_direct[:, 8] == 0.0)  # lip_pucker zero without measured mouth corners

    # 2. Mirror canonical sequence must match normalizing sagittally-mirrored raw landmarks,
    #    including torso-space wrist velocity X (index 81 inside each 102-D hand vector).
    body, body_conf, lh, lh_conf, rh, rh_conf, arkit = _synthetic_3d_sequence(8)
    for t in range(8):
        # Asymmetric lateral X wrist velocity so X reflection is strictly exercised.
        dx_l = 0.03 * t
        dx_r = -0.02 * t
        body[t, 10, 0] += dx_l
        lh[t, :, 0] += dx_l
        body[t, 11, 0] += dx_r
        rh[t, :, 0] += dx_r

    orig_clip = normalize_holistic_sequence(
        body, body_conf, clip_id="orig", sign_language="hksl", provenance=prov,
        left_hand_xyz=lh, left_hand_conf=lh_conf, right_hand_xyz=rh, right_hand_conf=rh_conf,
        arkit_blendshapes=arkit, has_3d=True,
    )
    mir_from_canonical = mirror_canonical_sequence(orig_clip.features)

    # Mirror raw 3D landmarks across sagittal plane (x -> -x) and swap L/R joints + hands.
    raw_body_m = body.copy()
    raw_body_m[:, :, 0] *= -1.0
    for l_idx, r_idx in ((2, 3), (4, 5), (6, 7), (8, 9), (10, 11)):
        tmp = raw_body_m[:, l_idx, :].copy()
        raw_body_m[:, l_idx, :] = raw_body_m[:, r_idx, :]
        raw_body_m[:, r_idx, :] = tmp
    raw_lh_m = rh.copy()
    raw_lh_m[:, :, 0] *= -1.0
    raw_rh_m = lh.copy()
    raw_rh_m[:, :, 0] *= -1.0
    raw_clip_m = normalize_holistic_sequence(
        raw_body_m, body_conf, clip_id="raw-mir", sign_language="hksl", provenance=prov,
        left_hand_xyz=raw_lh_m, left_hand_conf=rh_conf, right_hand_xyz=raw_rh_m, right_hand_conf=lh_conf,
        arkit_blendshapes=arkit, has_3d=True,
    )
    assert np.allclose(mir_from_canonical, raw_clip_m.features, atol=1e-5)
    assert np.allclose(mirror_canonical_sequence(mir_from_canonical), orig_clip.features, atol=1e-6)
    orig_lh_vx = unpack_streams(orig_clip.features)["left_hand"][1:, 81]
    mir_rh_vx = unpack_streams(mir_from_canonical)["right_hand"][1:, 81]
    assert np.all(np.abs(orig_lh_vx) > 0.01)
    assert np.allclose(mir_rh_vx, -orig_lh_vx, atol=1e-6)
    _ = pytest


def test_all_frame_masks_and_legacy_unknown_support() -> None:
    import pytest
    from dataclasses import replace
    from opendeaf_pose.schema import decode_legacy_provenance

    # Legacy provenance lacking measurement_support decodes conservatively as "unknown".
    legacy_prov = decode_legacy_provenance({"source": "legacy-capture"})
    assert legacy_prov.measurement_support == "unknown"
    direct_prov = ClipProvenance.model_validate({"source": "legacy-capture"})
    assert direct_prov.measurement_support == "unknown"

    body, body_conf, lh, lh_conf, rh, rh_conf, arkit = _synthetic_3d_sequence(5)
    clip = normalize_holistic_sequence(
        body, body_conf, clip_id="mask-check", sign_language="hksl", provenance=legacy_prov,
        left_hand_xyz=lh, left_hand_conf=lh_conf, right_hand_xyz=rh, right_hand_conf=rh_conf,
        arkit_blendshapes=arkit, has_3d=True,
    )
    assert clip.measurement_support == "unknown"
    clip.validate_shapes()

    # Every frame mask must match length T and dtype bool.
    for mask_name in ("has_3d", "has_left_hand", "has_right_hand", "has_arkit_face", "has_face_ratios"):
        with pytest.raises(ValueError):
            replace(clip, **{mask_name: np.ones((4,), dtype=bool)}).validate_shapes()
        with pytest.raises(ValueError):
            replace(clip, **{mask_name: np.ones((5,), dtype=np.int32)}).validate_shapes()

    # Non-finite features and out-of-range / non-finite confidences fail validation.
    bad_feat = clip.features.copy()
    bad_feat[0, 0] = np.nan
    with pytest.raises(ValueError):
        replace(clip, features=bad_feat).validate_shapes()

    for bad_conf_val in (-0.01, 1.01, np.nan, np.inf):
        bad_conf = clip.confidence.copy()
        bad_conf[0, 0] = bad_conf_val
        with pytest.raises(ValueError):
            replace(clip, confidence=bad_conf).validate_shapes()

    # Optional frame_measured_mask validated when provided.
    replace(clip, frame_measured_mask=np.ones((5,), dtype=bool)).validate_shapes()
    with pytest.raises(ValueError):
        replace(clip, frame_measured_mask=np.ones((3,), dtype=bool)).validate_shapes()
