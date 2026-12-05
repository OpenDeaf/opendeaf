"""Unit tests verifying opendeaf_pose Python contract parity."""

import numpy as np

from opendeaf_pose import (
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
