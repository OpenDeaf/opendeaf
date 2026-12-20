"""Comprehensive Phase 1C core-math regression gate suite.

Verifies frozen v5.0 kinematic, SO(3), and CFG mathematical invariants:
  - P0-01: Nearest-feasible-orientation chordal ROM loss (head/neck SO(3) + finger S^2)
  - P0-02: Hardened FP32 ``rot6d_to_matrix`` with collinear/zero deterministic fallback
  - P0-03: Unclamped training ``f1_hat``, bounded margin-only hinge ``pair_loss``, C2 endpoint displacement
  - P0-04: FP32 autocast-disabled islands (BF16 frame_idx, FP16 KL & SDF, FK jerk)
  - P1-03: FP32 Shepperd ``so3_log`` / ``so3_exp`` without ``-pi + 5e-7`` sign-flip discontinuity
  - P1-04: Exact 18/20 CFG schedule window & exclusion of CFG-dropped / invalid captions from duration loss
  - Clash 1: Explicit chunk mask (``C0=3 -> C=6``, ``W=120``), invariant ``HistoryKVCache``,
    ``CausalLieOneEuroFilter``, 50/35/15 Flow Forcing, and CFG-distilled anchored shortcut loss
  - Clash 3: 6-group mask-aware zero-leakage VAE/whitening & CFM target noise replacement
  - Clash 4: ``AnatomicalHand22Decoder`` zero-twist thumb MCP swing chart & ROM-bounded gauge-fix
  - Clash 5: Exact rounded-plate palm SDF, safeguarded Newton ellipsoid SDF (incl. jaw T_24),
    complete 595-pair hinge barriers, endpoint physics weight, Lie velocity/jerk, scapulohumeral prior
  - Clash 6: Minimum-swing Listing's Law eye gaze (``q_z == 0``, 0.35 m floor, cone, 400 deg/s saccade)
  - Clash 7: Smooth C^inf dual-portal tongue gate & calibrated tongue visibility BCE
  - Clash 8: True mean vs median duration naming & exact discrete-ceil censored log-normal NLL
  - Backward compatibility: legacy v2.1 4-group / ``anatomical_21`` checkpoint loading
"""

from __future__ import annotations

import math

import pytest
import torch

from opendeaf_motion import (
    AnatomicalHand21Decoder,
    AnatomicalHand22Decoder,
    BONE_INDEX,
    CENSOR_COMPLETE,
    CENSOR_INTERIOR_UNINFORMATIVE,
    CENSOR_LOWER_GE,
    CENSOR_RIGHT_GT,
    CFMConfig,
    COLLISION_PAIRS_595,
    COLLISION_PRIMITIVES_38,
    CausalLieOneEuroFilter,
    ChunkFlowMatchingHead,
    DurationPrediction,
    DurationPredictor,
    HistoryKVCache,
    MotionVAE,
    MotionVAEConfig,
    NUM_BONES,
    NUM_FACE_CHANNELS,
    REST_DIRECTIONS,
    build_chunk_causal_mask,
    build_explicit_chunk_ids,
    c2_endpoint_displacement,
    c2_predicted_endpoint_displacement,
    calibrated_tongue_visibility_bce,
    compute_all_fingertips,
    compute_anchored_shortcut_loss,
    compute_c1_channel_mask,
    compute_listing_eye_matrices,
    compute_listing_eye_quaternions,
    compute_masked_latent_stats,
    compute_minimal_pair_separation_loss,
    discrete_lognormal_hazard,
    discrete_lognormal_log_pmf,
    dual_portal_tongue_gate,
    duration_nll,
    endpoint_physics_weight,
    exact_595_pair_collision_loss,
    exact_ellipsoid_sdf,
    fk_positions,
    fk_transforms,
    forward_kinematics,
    forward_kinematics_from_matrices,
    gauge_fix_thumb_cmc_mcp,
    identity_rot6d,
    jaw_ellipsoid_sdf,
    lie_velocity_and_jerk_loss,
    matrix_to_rot6d,
    pack_frame_6groups,
    physiological_rom_loss,
    random_so3,
    rot6d_to_matrix,
    rounded_plate_palm_sdf,
    sample_flow_forcing_schedule,
    scapulohumeral_rhythm_loss,
    smooth_cinf_step,
    so3_exp,
    so3_log,
    torso_elliptic_cylinder_sdf,
    unpack_frame_6groups,
)


def _axis_angle(axis: tuple[float, float, float], deg: float, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    v = torch.tensor(axis, dtype=dtype)
    v = v / v.norm()
    return so3_exp(v * math.radians(deg))


# ---------------------------------------------------------------------------
# P0-02: Hardened rot6d_to_matrix
# ---------------------------------------------------------------------------


def test_p0_02_rot6d_to_matrix_collinear_zero_and_random() -> None:
    # Exact R4 failure witness: [1, 0, 0, 1, 1.001e-6, 0]
    witness = torch.tensor(
        [
            [1.0, 0.0, 0.0, 1.0, 1.001e-6, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [1.0, 2.0, 3.0, 2.0, 4.0, 6.0],
            [1.0, 0.0, 0.0, -3.0, 0.0, 0.0],
            [1e-9, 0.0, 0.0, 0.0, 1e-9, 0.0],
        ],
        dtype=torch.float32,
        requires_grad=True,
    )
    R = rot6d_to_matrix(witness)
    eye = torch.eye(3).expand_as(R)
    det_err = (torch.linalg.det(R) - 1.0).abs()
    orth_err = (R.transpose(-1, -2) @ R - eye).abs().amax(dim=(-1, -2))

    # Exact 0.0 error on the [1, 0, 0, 1, 1.001e-6, 0] and zero witnesses
    assert det_err[0].item() == 0.0
    assert orth_err[0].item() == 0.0
    assert det_err[1].item() == 0.0
    assert orth_err[1].item() == 0.0
    assert det_err.max().item() < 1e-6
    assert orth_err.max().item() < 1e-6

    R.pow(2).sum().backward()
    assert witness.grad is not None and torch.isfinite(witness.grad).all()
    assert witness.grad.abs().max().item() < 10.0

    # 1,000 random 6D inputs
    torch.manual_seed(123)
    rand6 = torch.randn(1000, 6, requires_grad=True)
    R_rand = rot6d_to_matrix(rand6)
    det_r = (torch.linalg.det(R_rand) - 1.0).abs().max().item()
    orth_r = (R_rand.transpose(-1, -2) @ R_rand - torch.eye(3)).abs().max().item()
    assert det_r < 1e-5 and orth_r < 1e-5
    R_rand.sum().backward()
    assert rand6.grad is not None and torch.isfinite(rand6.grad).all()


# ---------------------------------------------------------------------------
# P1-03: FP32 Island so3_log / so3_exp (zero -pi + 5e-7 sign flip)
# ---------------------------------------------------------------------------


def test_p1_03_so3_log_exp_zero_sign_flip_near_minus_pi_and_zero() -> None:
    torch.manual_seed(7)
    axes = [
        torch.tensor([1.0, 0.0, 0.0], dtype=torch.float64),
        torch.tensor([0.0, 1.0, 0.0], dtype=torch.float64),
        torch.tensor([0.0, 0.0, 1.0], dtype=torch.float64),
        torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64),
        torch.tensor([-0.3, 0.8, -0.5], dtype=torch.float64),
    ] + [torch.randn(3, dtype=torch.float64) for _ in range(50)]

    max_err_pi = 0.0
    max_err_zero = 0.0
    for ax in axes:
        u = ax / ax.norm()
        for delta in (1e-3, 1e-4, 1e-5, 1e-6, 5e-7, 2e-7):
            for sign in (-1.0, 1.0):
                w64 = sign * (math.pi - delta) * u
                R32 = so3_exp(w64).float()
                w32 = so3_log(R32)
                max_err_pi = max(max_err_pi, (w32.double() - w64).abs().max().item())
        for delta in (0.0, 1e-7, 1e-5, 1e-3):
            w64 = delta * u
            R32 = so3_exp(w64).float()
            w32 = so3_log(R32)
            max_err_zero = max(max_err_zero, (w32.double() - w64).abs().max().item())

    assert max_err_pi < 1e-5, f"Near-pi max_err={max_err_pi}"
    assert max_err_zero < 1e-5, f"Near-zero max_err={max_err_zero}"

    # Finite gradients at 0, near 0, -pi + 5e-7, +pi - 5e-7, exact pi
    w = torch.tensor(
        [
            [0.0, 0.0, 0.0],
            [1e-6, -2e-6, 1e-6],
            [-math.pi + 5e-7, 0.0, 0.0],
            [math.pi - 5e-7, 0.0, 0.0],
            [math.pi, 0.0, 0.0],
        ],
        dtype=torch.float32,
        requires_grad=True,
    )
    loss = so3_log(so3_exp(w)).square().sum()
    loss.backward()
    assert w.grad is not None and torch.isfinite(w.grad).all()
    assert w.grad.abs().max().item() < 10.0


# ---------------------------------------------------------------------------
# P0-04: FP32 Islands (BF16 frame_idx, FP16 KL, FP16 SDF, BF16 FK)
# ---------------------------------------------------------------------------


def test_p0_04_fp32_islands_bf16_frame_idx_fp16_kl_sdf_and_fk() -> None:
    # 1. Zero BF16 frame_idx ties on T=600
    torch.manual_seed(0)
    cfm = ChunkFlowMatchingHead(CFMConfig.small(mode="euclidean_fk")).to(torch.bfloat16).eval()
    B, T = 1, 600
    x_bf16 = torch.zeros(B, T, 112, dtype=torch.bfloat16)
    t_bf16 = torch.tensor([0.5], dtype=torch.bfloat16)
    dur_bf16 = torch.tensor([600.0], dtype=torch.bfloat16)
    disc_bf16 = torch.zeros(B, cfm.config.d_model, dtype=torch.bfloat16)
    _, phase_emb = cfm._compute_conditioning_embeddings(x_bf16, t_bf16, dur_bf16, disc_bf16)
    # Every adjacent frame embedding must be distinct (0/599 ties vs 193/599 in raw BF16 arange!)
    diffs = (phase_emb[0, 1:].float() - phase_emb[0, :-1].float()).abs().amax(dim=-1)
    num_ties = int((diffs == 0.0).sum().item())
    assert num_ties == 0, f"Found {num_ties}/599 BF16 frame_idx ties!"

    # 2. FP16 KL divergence must be exact 0.5000 (not 0.0 or NaN)
    mu_fp16 = torch.ones(2, 600, 112, dtype=torch.float16)
    lv_fp16 = torch.zeros(2, 600, 112, dtype=torch.float16)
    kl = MotionVAE.kl_divergence(mu_fp16, lv_fp16)
    assert kl.dtype == torch.float32
    assert kl.item() == pytest.approx(0.5, abs=1e-4)

    # 3. FP16 torso SDF at center must be -0.1300 (never NaN)
    pt_center = torch.tensor([[[0.0, 0.24, -0.015]]], dtype=torch.float16)
    chest_pos = torch.tensor([0.0, 0.24, 0.0], dtype=torch.float16)
    chest_rot = torch.eye(3, dtype=torch.float16)
    torso_val = torso_elliptic_cylinder_sdf(pt_center, chest_pos, chest_rot)
    assert torch.isfinite(torso_val).all()
    assert torso_val.item() == pytest.approx(-0.1300, abs=1e-3)

    # 4. FK FP32 island under CPU BF16 autocast preserves FP32 positions & jerk accuracy
    root32 = torch.linspace(0.0, 0.1, 16).view(1, 16, 1).expand(1, 16, 3).clone()
    rot32 = identity_rot6d(1, 16)
    pos_ref = fk_positions(root32, rot32)
    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
        pos_amp, wrot_amp = fk_transforms(root32, rot32)
    assert pos_amp.dtype == torch.float32 and wrot_amp.dtype == torch.float32
    torch.testing.assert_close(pos_amp, pos_ref, atol=1e-6, rtol=0)


# ---------------------------------------------------------------------------
# P0-01: Nearest-Feasible-Orientation Chordal ROM Loss
# ---------------------------------------------------------------------------


def test_p0_01_nearest_feasible_chordal_rom_positive_grad_and_bounds() -> None:
    # 1. Head pitch at 88 deg -> strictly positive restoring gradient dL/dp > 0 (NO sign flip!)
    pitch = torch.tensor(math.radians(88.0), requires_grad=True)
    R_head = _axis_angle((0, 1, 0), 20.0) @ so3_exp(torch.stack((pitch, torch.zeros_like(pitch), torch.zeros_like(pitch)))) @ _axis_angle((0, 0, 1), 10.0)
    R_all = torch.eye(3).view(1, 1, 1, 3, 3).repeat(1, 1, NUM_BONES, 1, 1)
    R_all = R_all.clone()
    R_all[0, 0, BONE_INDEX["head"]] = R_head
    loss_h = physiological_rom_loss(R_all)["head_neck_rom"]
    loss_h.backward()
    assert pitch.grad is not None and pitch.grad.item() > 0.5, f"Expected dL/dp > 0, got {pitch.grad}"

    # 2. Finger MCP & Hinge splay at 88 deg -> strictly positive restoring gradient dL/dsp > 0!
    for joint_name in ("leftIndexProximal", "leftIndexIntermediate"):
        sp = torch.tensor(math.radians(88.0), requires_grad=True)
        # On left fingers (d=+X, f=-Y, s=d x f = -Z): splay toward -Z is rotation around +Y by +sp
        R_f = so3_exp(torch.stack((torch.zeros_like(sp), sp, torch.zeros_like(sp))))
        Rf_all = torch.eye(3).view(1, 1, 1, 3, 3).repeat(1, 1, NUM_BONES, 1, 1)
        Rf_all = Rf_all.clone()
        Rf_all[0, 0, BONE_INDEX[joint_name]] = R_f
        loss_f = physiological_rom_loss(Rf_all)["finger_hyperextension"]
        loss_f.backward()
        assert sp.grad is not None and sp.grad.item() > 0.01, f"{joint_name} dL/dsp={sp.grad}"

    # 3. Legal 27 deg pitch + 19 deg roll -> exact 0.0000
    R_legal = torch.eye(3).view(1, 1, 1, 3, 3).repeat(1, 1, NUM_BONES, 1, 1)
    R_legal[0, 0, BONE_INDEX["head"]] = _axis_angle((1, 0, 0), 27.0) @ _axis_angle((0, 0, 1), 19.0)
    assert physiological_rom_loss(R_legal)["head_neck_rom"].item() == 0.0

    # 4. 2,000 random SO(3) rotations -> globally bounded max |gR| < 20
    torch.manual_seed(42)
    R_rand = random_so3(2000, NUM_BONES).requires_grad_(True)
    # Sum per-sample losses (unaveraged by 2000) to measure per-matrix gradient norm directly!
    R_head_batch = R_rand[:, BONE_INDEX["head"]]
    R_neck_batch = R_rand[:, BONE_INDEX["neck"]]
    # Evaluate single-sample ROM via batch=1 loop? Vectorized: scale mean by 2000!
    out_r = physiological_rom_loss(R_rand)
    (out_r["total"] * 2000.0).backward()
    assert R_rand.grad is not None and torch.isfinite(R_rand.grad).all()
    max_gR = R_rand.grad.abs().max().item()
    assert max_gR < 20.0, f"max |gR| = {max_gR} >= 20"


# ---------------------------------------------------------------------------
# Clash 4: AnatomicalHand22Decoder & ROM-Bounded Gauge-Fix
# ---------------------------------------------------------------------------


def test_clash4_anatomical_hand22_zero_twist_grid_mirror_and_gauge_fix() -> None:
    torch.manual_seed(55)
    dec_l = AnatomicalHand22Decoder("left")
    dec_r = AnatomicalHand22Decoder("right")
    mirror = torch.diag(torch.tensor([-1.0, 1.0, 1.0]))

    # Neutral logits -> exact identity rotations and zero angles
    z = torch.zeros(2, 3, 22)
    wire_l, ang_l = dec_l(z)
    assert wire_l.shape == (2, 3, 90) and ang_l.shape == (2, 3, 22)
    assert torch.equal(wire_l.unflatten(-1, (15, 6)), identity_rot6d(2, 3, num_bones=15))
    assert ang_l.count_nonzero() == 0

    # Bounds & exact bilateral X-mirror symmetry & finite gradients
    logits = torch.randn(3, 4, 22, requires_grad=True)
    wl, al = dec_l(logits)
    wr, ar = dec_r(logits)
    assert ((dec_l.lo <= al) & (al <= dec_l.hi)).all()
    torch.testing.assert_close(al, ar)
    Rl = rot6d_to_matrix(wl.unflatten(-1, (15, 6)))
    Rr = rot6d_to_matrix(wr.unflatten(-1, (15, 6)))
    torch.testing.assert_close(Rr, mirror @ Rl @ mirror, atol=1e-5, rtol=0)
    (wl.square().sum() + al.sum()).backward()
    assert logits.grad is not None and torch.isfinite(logits.grad).all() and logits.grad.abs().amin() > 0

    # Zero-twist transverse swing verification across 5,151 thumb MCP (f, a) grid points!
    f_grid = torch.deg2rad(torch.linspace(-20.0, 75.0, 101, dtype=torch.float64))
    a_grid = torch.deg2rad(torch.linspace(-25.0, 25.0, 51, dtype=torch.float64))
    ff, aa = torch.meshgrid(f_grid, a_grid, indexing="ij")
    angles_grid = torch.zeros(ff.numel(), 22, dtype=torch.float64)
    angles_grid[:, 3] = ff.reshape(-1)
    angles_grid[:, 4] = aa.reshape(-1)
    mats = dec_l.angles_to_matrices(angles_grid)  # [5151, 15, 3, 3]
    R_mcp = mats[:, 1]  # Thumb MCP
    B_mcp = dec_l.basis_eff[1].double()
    A_mcp = B_mcp.T @ R_mcp @ B_mcp
    twist_deg = torch.rad2deg(torch.atan2(A_mcp[:, 1, 0] - A_mcp[:, 0, 1], A_mcp[:, 0, 0] + A_mcp[:, 1, 1])).abs()
    assert twist_deg.max().item() < 1e-5, f"Nonzero thumb MCP axial twist: {twist_deg.max().item()} deg"

    # ROM-bounded collinear gauge-fix: opposing dipole (+45.2, -40.8) & clamped outlier (+55, +35)
    u_l = torch.tensor(REST_DIRECTIONS[BONE_INDEX["leftThumbMetacarpal"]], dtype=torch.float64)
    R_sw_cmc = _axis_angle((0.6, 0.0, -0.8), 25.0, dtype=torch.float64)
    R_sw_mcp = _axis_angle((0.0, 1.0, 0.0), 30.0, dtype=torch.float64)

    # Case 1: unclamped dipole (+45.2 deg CMC, -40.8 deg MCP -> +4.4 deg CMC, 0.0 deg MCP!)
    R_cmc_1 = R_sw_cmc @ so3_exp(math.radians(45.2) * u_l)
    R_mcp_1 = so3_exp(math.radians(-40.8) * u_l) @ R_sw_mcp
    R_cmc_1n, R_mcp_1n, info1 = gauge_fix_thumb_cmc_mcp(R_cmc_1, R_mcp_1, "left", return_info=True)
    assert abs(math.degrees(info1["tau_residual"].item())) < 1e-6
    torch.testing.assert_close(R_cmc_1n @ R_mcp_1n, R_cmc_1 @ R_mcp_1, atol=1e-12, rtol=0)

    # Verify exact FK pivot & tip preservation
    R_full_orig = torch.eye(3, dtype=torch.float64).view(1, 1, 1, 3, 3).repeat(1, 1, NUM_BONES, 1, 1)
    R_full_orig[0, 0, 25] = R_cmc_1
    R_full_orig[0, 0, 26] = R_mcp_1
    R_full_fixed = R_full_orig.clone()
    R_full_fixed[0, 0, 25] = R_cmc_1n
    R_full_fixed[0, 0, 26] = R_mcp_1n
    root64 = torch.zeros(1, 1, 3, dtype=torch.float64)
    p0, w0 = forward_kinematics_from_matrices(root64, R_full_orig, True)
    p1, w1 = forward_kinematics_from_matrices(root64, R_full_fixed, True)
    assert (p0[0, 0, 26] - p1[0, 0, 26]).norm().item() < 1e-15  # MCP pivot drift
    t0, _ = compute_all_fingertips(p0, w0)
    t1, _ = compute_all_fingertips(p1, w1)
    assert (t0 - t1).norm().item() * 1000.0 < 1e-12  # Thumb tip drift in mm

    # Case 2: clamped same-sign outlier (+55 deg CMC, +35 deg MCP -> CMC capped at +75 deg, +15 deg residual!)
    R_cmc_2 = R_sw_cmc @ so3_exp(math.radians(55.0) * u_l)
    R_mcp_2 = so3_exp(math.radians(35.0) * u_l) @ R_sw_mcp
    R_cmc_2n, R_mcp_2n, info2 = gauge_fix_thumb_cmc_mcp(R_cmc_2, R_mcp_2, "left", return_info=True)
    assert math.degrees(info2["tau_push"].item()) == pytest.approx(20.0, abs=1e-5)
    assert math.degrees(info2["tau_residual"].item()) == pytest.approx(15.0, abs=1e-5)
    torch.testing.assert_close(R_cmc_2n @ R_mcp_2n, R_cmc_2 @ R_mcp_2, atol=1e-12, rtol=0)


# ---------------------------------------------------------------------------
# Clash 1: Explicit Chunk Mask, Invariant HistoryKVCache, Lie One-Euro, Flow Forcing, Shortcut
# ---------------------------------------------------------------------------


def test_clash1_explicit_chunk_mask_and_invariant_kv_cache_with_eviction() -> None:
    torch.manual_seed(11)
    # 1. Explicit C0=3 -> C=6 chunk mask has 0/4 future leak on chunk 0 in BOTH VAE and CFM!
    cids = build_explicit_chunk_ids(15, chunk_size=6, device=torch.device("cpu"), first_chunk_frames=3)
    assert cids.tolist() == [0, 0, 0, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2]

    vae = MotionVAE(
        MotionVAEConfig(
            d_model=32, d_ff=64, n_heads=2, num_enc_layers=1, num_dec_layers=1,
            chunk_size=6, first_chunk_frames=3, window_frames=120,
        )
    ).eval()
    root_a = torch.randn(1, 15, 3)
    rot_a = identity_rot6d(1, 15)
    face_a = torch.rand(1, 15, NUM_FACE_CHANNELS)
    root_b = root_a.clone()
    root_b[:, 3:, :] += 50.0  # Mutate chunk 1+ (frames 3..14)
    out_a = vae(root_a, rot_a, face_a, sample_posterior=False)
    out_b = vae(root_b, rot_a, face_a, sample_posterior=False)
    assert (out_a.encoded.mu[:, :3] - out_b.encoded.mu[:, :3]).abs().max().item() == 0.0
    assert (out_a.decoded.root_xyz[:, :3] - out_b.decoded.root_xyz[:, :3]).abs().max().item() == 0.0

    # 2. CFM invariant HistoryKVCache (t_hist=1.0, W=120 eviction) matches uncached replay < 1e-5!
    cfm = ChunkFlowMatchingHead(
        CFMConfig(
            mode="euclidean_fk", cond_dim=16, discourse_dim=8, d_model=32, d_ff=64,
            n_heads=2, num_layers=2, chunk_size=6, first_chunk_frames=3, window_frames=120,
        )
    ).eval()
    B, L = 1, 4
    W = 120
    cond = torch.randn(B, L, 16)
    cond_mask = torch.ones(B, L, dtype=torch.bool)
    # Stream past W=120 eviction: C0=3 + 21 chunks of 6 = 129 committed frames, then active chunk of 6 (total 135)
    chunk_sizes = [3] + [6] * 21
    T_hist = sum(chunk_sizes)  # 129 > 120!
    T_act = 6
    T_tot = T_hist + T_act  # 135
    dur = torch.tensor([float(T_tot)])

    x_hist = torch.randn(B, T_hist, 112)
    x_act = torch.randn(B, T_act, 112)
    t_act_val = 0.42

    # Build invariant KV cache chunk-by-chunk
    cache = HistoryKVCache(window_frames=W)
    cursor = 0
    for sz in chunk_sizes:
        cfm.encode_history_chunk(
            x_hist[:, cursor : cursor + sz], cond, dur, kv_cache=cache, cond_mask=cond_mask
        )
        cursor += sz
    assert cache.num_cached_frames == W - 1  # Evicted down to W - 1 = 119!
    assert cache.next_frame_offset == T_hist

    v_cached = cfm.forward_chunk_cached(
        x_act, torch.tensor([t_act_val]), cond, dur, kv_cache=cache, cond_mask=cond_mask
    )

    # Compare against uncached full-prefix forward with t_hist=1.0 on history and t_act on active chunk
    t_full = torch.cat((torch.ones(B, T_hist), torch.full((B, T_act), t_act_val)), dim=1)
    v_uncached = cfm(
        torch.cat((x_hist, x_act), dim=1),
        t_full,
        cond,
        dur,
        cond_mask=cond_mask,
        first_chunk_frames=3,
        window_frames=W,
    )[:, T_hist:]
    max_diff = (v_cached - v_uncached).abs().max().item()
    assert max_diff < 1e-5, f"Cached vs uncached replay diff {max_diff} >= 1e-5"

    # 3. sample_chunk_cached streaming C0=3 -> C=6 works cleanly with CFG
    stream_cache = HistoryKVCache(window_frames=W)
    c0_out, stream_cache = cfm.sample_chunk_cached(
        cond, chunk_frames=3, duration_frames=15, kv_cache=stream_cache, num_steps=4,
        generator=torch.Generator().manual_seed(1),
    )
    c1_out, stream_cache = cfm.sample_chunk_cached(
        cond, chunk_frames=6, duration_frames=15, kv_cache=stream_cache, num_steps=4,
        generator=torch.Generator().manual_seed(2),
    )
    assert c0_out.latents is not None and c0_out.latents.shape == (1, 3, 112)
    assert c1_out.latents is not None and c1_out.latents.shape == (1, 6, 112)
    assert stream_cache.num_cached_frames == 9


def test_clash1_causal_lie_one_euro_zero_lookahead_ortho_and_reset() -> None:
    torch.manual_seed(21)
    T = 40
    rot_a = so3_exp(0.2 * torch.randn(T, NUM_BONES, 3))
    root_a = torch.randn(T, 3) * 0.05
    face_a = torch.rand(T, NUM_FACE_CHANNELS)

    # Mutate frames >= 2 aggressively -> filtered frames 0..1 must have EXACT 0.0 diff!
    rot_b = rot_a.clone()
    root_b = root_a.clone()
    face_b = face_a.clone()
    rot_b[2:] = random_so3(T - 2, NUM_BONES)
    root_b[2:] += 5.0
    face_b[2:] = 1.0 - face_b[2:]

    fa = CausalLieOneEuroFilter(f_min=5.0, beta_oe=11.0, f_d=3.0)
    fb = CausalLieOneEuroFilter(f_min=5.0, beta_oe=11.0, f_d=3.0)
    ra_f, pa_f, ca_f = fa.filter_sequence(rot_a, root_a, face_a)
    rb_f, pb_f, cb_f = fb.filter_sequence(rot_b, root_b, face_b)
    assert (ra_f[:2] - rb_f[:2]).abs().max().item() == 0.0
    assert (pa_f[:2] - pb_f[:2]).abs().max().item() == 0.0
    assert (ca_f[:2] - cb_f[:2]).abs().max().item() == 0.0

    # Chunk-by-chunk streaming equals single-pass filtering bit-for-bit
    fc = CausalLieOneEuroFilter(f_min=5.0, beta_oe=11.0, f_d=3.0)
    chunks = []
    for s, e in ((0, 3), (3, 9), (9, 15), (15, T)):
        rc, _, _ = fc.filter_sequence(rot_a[s:e], root_a[s:e], face_a[s:e])
        chunks.append(rc)
    assert torch.equal(torch.cat(chunks, dim=0), ra_f)

    # SO(3) orthogonality < 1e-5
    eye = torch.eye(3).expand_as(ra_f)
    assert (ra_f.transpose(-1, -2) @ ra_f - eye).abs().max().item() < 1e-5
    assert (torch.linalg.det(ra_f) - 1.0).abs().max().item() < 1e-5

    # Reset on generation change restores exact raw first frame
    r_new, p_new, c_new = fa.step(rot_b[10], root_b[10], face_b[10], generation=99)
    torch.testing.assert_close(r_new, rot_b[10], atol=1e-6, rtol=0)
    torch.testing.assert_close(p_new, root_b[10], atol=1e-6, rtol=0)
    torch.testing.assert_close(c_new, face_b[10], atol=1e-6, rtol=0)


def test_clash1_flow_forcing_50_35_15_and_anchored_shortcut() -> None:
    cids = build_explicit_chunk_ids(21, chunk_size=6, device=torch.device("cpu"), first_chunk_frames=3)
    sched = sample_flow_forcing_schedule(cids, batch_size=2000, generator=torch.Generator().manual_seed(7))
    p0 = (sched.branch_id == 0).float().mean().item()
    p1 = (sched.branch_id == 1).float().mean().item()
    p2 = (sched.branch_id == 2).float().mean().item()
    p3 = (sched.branch_id == 3).float().mean().item()
    assert 0.45 < p0 < 0.55
    assert 0.30 < (p1 + p2) < 0.40
    assert 0.12 < p1 < 0.23 and 0.12 < p2 < 0.23
    assert 0.10 < p3 < 0.20
    # Committed history frames strictly have t_hist = 1.0 and loss_mask = False
    assert (sched.t_frames[sched.history_mask] == 1.0).all()
    assert (~sched.loss_mask[sched.history_mask]).all()

    # CFG-distilled anchored shortcut loss: exact zero on constant velocity & strict t + h <= 1.0
    const_v = torch.randn(4, 6, 16)
    scale = torch.tensor(1.0, requires_grad=True)
    res_zero = compute_anchored_shortcut_loss(
        student_fn=lambda x, t, h: scale * const_v,
        teacher_cfg_fn=lambda x, t: const_v,
        x_t=torch.randn(4, 6, 16),
        t=torch.tensor([0.0, 0.5, 0.9, 0.99]),
        generator=torch.Generator().manual_seed(3),
    )
    assert res_zero["total"].item() == pytest.approx(0.0, abs=1e-7)
    assert (res_zero["t_anchor"] + 1.0 / 16.0 <= 1.0 + 1e-6).all()
    assert (res_zero["t_bootstrap"] + res_zero["h_bootstrap"] <= 1.0 + 1e-6).all()


def test_clash1_anchored_shortcut_matched_endpoints_and_zero_leakage() -> None:
    # 1. Previously failing regression case: z0=0, z1=4, t=0.8, h=1.0 (and anchor-clamped t=0.99).
    # Non-constant state/time-dependent field exact on x(tau) = (1 - tau) * z0 + tau * z1 = 4 * tau.
    z0 = torch.zeros(1, 3, 2)
    z1 = torch.full((1, 3, 2), 4.0)
    t_08 = torch.tensor([0.8])

    def on_path_field(x: torch.Tensor, t_in: torch.Tensor) -> torch.Tensor:
        return 4.0 + (x - 4.0 * t_in.view(-1, 1, 1))

    # Prove legacy single-x_t interpolation fails on z0=0, z1=4, t=0.8, h=1.0:
    # x_t = 3.2 is fed with t_boot = 0.0 -> v1 = 7.2, x_mid = 6.8, v2 = 8.8, target = 8.0, err^2 = 0.64.
    stale_xt = (1.0 - t_08.view(1, 1, 1)) * z0 + t_08.view(1, 1, 1) * z1
    legacy_bad = compute_anchored_shortcut_loss(
        student_fn=lambda x, ti, hi: on_path_field(x, ti),
        teacher_cfg_fn=on_path_field,
        x_t=stale_xt,
        t=t_08,
        anchor_step=1.0 / 16.0,
        bootstrap_steps=(1.0,),
        generator=torch.Generator().manual_seed(0),
    )
    assert legacy_bad["bootstrap_loss"].item() == pytest.approx(0.64, abs=1e-5)

    # Fixed endpoint path constructs matched x_anc at t_anc=0.8 (3.2) and x_boot at t_boot=0.0 (0.0).
    seen_calls: list[tuple[str, float, float, float | None]] = []

    def rec_teacher(x: torch.Tensor, ti: torch.Tensor) -> torch.Tensor:
        seen_calls.append(("teacher", float(x.mean().item()), float(ti[0].item()), None))
        return on_path_field(x, ti)

    def rec_student(x: torch.Tensor, ti: torch.Tensor, hi: torch.Tensor) -> torch.Tensor:
        seen_calls.append(("student", float(x.mean().item()), float(ti[0].item()), float(hi[0].item())))
        return on_path_field(x, ti)

    fixed_08 = compute_anchored_shortcut_loss(
        student_fn=rec_student,
        teacher_cfg_fn=rec_teacher,
        t=t_08,
        z0=z0,
        z1=z1,
        anchor_step=1.0 / 16.0,
        bootstrap_steps=(1.0,),
        generator=torch.Generator().manual_seed(0),
    )
    assert fixed_08["anchor_loss"].item() == pytest.approx(0.0, abs=1e-7)
    assert fixed_08["bootstrap_loss"].item() == pytest.approx(0.0, abs=1e-7)
    assert fixed_08["t_anchor"].item() == pytest.approx(0.8, abs=1e-6)
    assert fixed_08["t_bootstrap"].item() == pytest.approx(0.0, abs=1e-7)
    assert len(seen_calls) == 5
    # Teacher & anchor student at (x=3.2, t=0.8); bootstrap v1 & student at (x=0.0, t=0.0); v2 at (x=2.0, t=0.5)
    assert seen_calls[0][1] == pytest.approx(3.2, abs=1e-5) and seen_calls[0][2] == pytest.approx(0.8, abs=1e-6)
    assert seen_calls[1][1] == pytest.approx(3.2, abs=1e-5) and seen_calls[1][2] == pytest.approx(0.8, abs=1e-6)
    assert seen_calls[2][1] == pytest.approx(0.0, abs=1e-6) and seen_calls[2][2] == pytest.approx(0.0, abs=1e-6)
    assert seen_calls[3][1] == pytest.approx(2.0, abs=1e-5) and seen_calls[3][2] == pytest.approx(0.5, abs=1e-6)
    assert seen_calls[4][1] == pytest.approx(0.0, abs=1e-6) and seen_calls[4][2] == pytest.approx(0.0, abs=1e-6)

    # Anchor-clamping case: t=0.99 -> t_anc=0.9375 (x_anc=3.75, NOT 3.96) and h=0.5 -> t_boot=0.495 (x_boot=1.98).
    t_99 = torch.tensor([0.99])
    seen_99: list[tuple[str, float, float]] = []
    res_99 = compute_anchored_shortcut_loss(
        student_fn=lambda x, ti, hi: (seen_99.append(("s", float(x.mean()), float(ti[0]))), on_path_field(x, ti))[1],
        teacher_cfg_fn=lambda x, ti: (seen_99.append(("t", float(x.mean()), float(ti[0]))), on_path_field(x, ti))[1],
        t=t_99,
        z0=z0,
        z1=z1,
        anchor_step=1.0 / 16.0,
        bootstrap_steps=(0.5,),
        generator=torch.Generator().manual_seed(0),
    )
    assert res_99["anchor_loss"].item() == pytest.approx(0.0, abs=1e-6)
    assert res_99["bootstrap_loss"].item() == pytest.approx(0.0, abs=1e-6)
    assert seen_99[0][0] == "t" and seen_99[0][1] == pytest.approx(3.75, abs=1e-5) and seen_99[0][2] == pytest.approx(0.9375, abs=1e-6)
    assert seen_99[1][0] == "s" and seen_99[1][1] == pytest.approx(3.75, abs=1e-5) and seen_99[1][2] == pytest.approx(0.9375, abs=1e-6)
    assert seen_99[2][1] == pytest.approx(1.98, abs=1e-5) and seen_99[2][2] == pytest.approx(0.495, abs=1e-5)
    assert seen_99[3][1] == pytest.approx(2.98, abs=1e-5) and seen_99[3][2] == pytest.approx(0.745, abs=1e-5)

    # 2. Curved non-constant ODE dx/dt = alpha * x + gamma * t (state-, time-, and step-dependent).
    alpha, gamma = 0.6, 1.3
    torch.manual_seed(17)
    z0_ode = torch.randn(8, 4, 6)
    z1_ode = torch.randn(8, 4, 6)
    t_ode = torch.linspace(0.05, 0.98, 8)

    def ode_teacher(x: torch.Tensor, ti: torch.Tensor) -> torch.Tensor:
        return alpha * x + gamma * ti.view(-1, 1, 1)

    def ode_exact_shortcut(x: torch.Tensor, ti: torch.Tensor, hi: torch.Tensor) -> torch.Tensor:
        hv = hi.view(-1, 1, 1)
        tv = ti.view(-1, 1, 1)
        eah = torch.exp(alpha * hv)
        return ((eah - 1.0) / hv) * x + gamma * (
            ((eah - 1.0) / (alpha * hv)) * tv + (eah - 1.0 - alpha * hv) / (alpha * alpha * hv)
        )

    res_ode = compute_anchored_shortcut_loss(
        student_fn=ode_exact_shortcut,
        teacher_cfg_fn=ode_teacher,
        t=t_ode,
        z0=z0_ode,
        z1=z1_ode,
        anchor_step=1.0 / 16.0,
        bootstrap_steps=(1.0 / 8.0, 1.0 / 4.0, 1.0 / 2.0, 1.0),
        generator=torch.Generator().manual_seed(5),
    )
    assert res_ode["bootstrap_loss"].item() < 1e-10
    # Verify exact nonzero anchor loss matches analytic residual at matched (x_anc, t_anc)
    t_anc_exp = t_ode.clamp(0.0, 1.0 - 1.0 / 16.0)
    x_anc_exp = (1.0 - t_anc_exp.view(-1, 1, 1)) * z0_ode + t_anc_exp.view(-1, 1, 1) * z1_ode
    h_anc_exp = torch.full_like(t_anc_exp, 1.0 / 16.0)
    expected_anc = (ode_exact_shortcut(x_anc_exp, t_anc_exp, h_anc_exp) - ode_teacher(x_anc_exp, t_anc_exp)).square().mean()
    assert expected_anc.item() > 1e-3
    assert res_ode["anchor_loss"].item() == pytest.approx(expected_anc.item(), rel=1e-5, abs=1e-6)

    # 3. Large masked-channel perturbation + pure-noise z0 preservation (including through x_mid) + gradients.
    z0_m = torch.randn(2, 4, 6)
    z0_m[:, :, 3:] = -2.75  # Nonzero initial noise on unobserved channels
    z1_base = torch.randn(2, 4, 6, requires_grad=True)
    z1_pert = z1_base.detach().clone()
    z1_pert[:, :, 3:] += 1.0e5  # Large perturbation on unobserved channels
    z1_pert[0, 2:, :] -= 1.0e5  # Large perturbation on padded frames
    mask = torch.ones(2, 4, 6)
    mask[:, :, 3:] = 0.0
    mask[0, 2:, :] = 0.0

    w_mix = torch.randn(6, 6, requires_grad=True)
    w_ema = w_mix.detach().clone() + 0.1
    t_m = torch.tensor([0.8, 0.99])

    def _run_masked(z1_in: torch.Tensor, capture_states: list[torch.Tensor] | None = None) -> dict[str, torch.Tensor]:
        def _student_mix(x: torch.Tensor, ti: torch.Tensor, hi: torch.Tensor) -> torch.Tensor:
            if capture_states is not None:
                capture_states.append(x.detach().clone())
            return x @ w_mix + ti.view(-1, 1, 1) + 0.5 * hi.view(-1, 1, 1)

        def _ema_mix(x: torch.Tensor, ti: torch.Tensor, hi: torch.Tensor) -> torch.Tensor:
            if capture_states is not None:
                capture_states.append(x.detach().clone())
            out = x @ w_ema + ti.view(-1, 1, 1) + 0.5 * hi.view(-1, 1, 1)
            # Inject large velocity on unobserved channels to test x_mid pure-noise preservation
            out = out.clone()
            out[:, :, 3:] = 500.0
            return out

        def _teacher_mix(x: torch.Tensor, ti: torch.Tensor) -> torch.Tensor:
            if capture_states is not None:
                capture_states.append(x.detach().clone())
            return x @ w_ema - 0.25 * ti.view(-1, 1, 1)

        return compute_anchored_shortcut_loss(
            student_fn=_student_mix,
            teacher_cfg_fn=_teacher_mix,
            t=t_m,
            z0=z0_m,
            z1=z1_in,
            target_student_fn=_ema_mix,
            anchor_step=1.0 / 16.0,
            bootstrap_steps=(1.0,),
            mask=mask,
            generator=torch.Generator().manual_seed(9),
        )

    states_a: list[torch.Tensor] = []
    states_b: list[torch.Tensor] = []
    out_a = _run_masked(z1_base, states_a)
    out_b = _run_masked(z1_pert, states_b)

    # Every call (teacher, anchor student, EMA v1, EMA v2 at x_mid, bootstrap student) keeps exact z0 on mask==0
    unobs = mask == 0.0
    assert len(states_a) == 5
    for sa, sb in zip(states_a, states_b, strict=True):
        assert torch.equal(sa, sb)
        assert torch.equal(sa[unobs], z0_m[unobs])

    assert (out_a["anchor_loss"] - out_b["anchor_loss"]).abs().item() == 0.0
    assert (out_a["bootstrap_loss"] - out_b["bootstrap_loss"]).abs().item() == 0.0
    assert (out_a["total"] - out_b["total"]).abs().item() == 0.0

    # Zero gradient into masked z1 entries; finite nonzero gradient into student weight w_mix
    gz1, gw = torch.autograd.grad(out_a["total"], (z1_base, w_mix))
    assert torch.isfinite(gz1).all() and torch.isfinite(gw).all()
    assert gz1[unobs].abs().max().item() == 0.0
    assert gw.abs().max().item() > 0.0

    # Even NaN in masked z1 entries and empty all-zero mask remain completely finite with finite zero grads
    z1_nan = z1_base.detach().clone()
    z1_nan[unobs] = float("nan")
    out_nan = _run_masked(z1_nan)
    assert torch.isfinite(out_nan["total"])
    (gw_nan,) = torch.autograd.grad(out_nan["total"], (w_mix,))
    assert torch.isfinite(gw_nan).all()
    torch.testing.assert_close(gw_nan, gw, atol=0.0, rtol=0.0)

    empty_mask = torch.zeros_like(mask)
    w_empty = torch.randn(6, 6, requires_grad=True)
    out_empty = compute_anchored_shortcut_loss(
        student_fn=lambda x, ti, hi: x @ w_empty,
        teacher_cfg_fn=lambda x, ti: torch.zeros_like(x),
        t=t_m,
        z0=z0_m,
        z1=z1_base.detach(),
        mask=empty_mask,
        generator=torch.Generator().manual_seed(1),
    )
    assert out_empty["total"].item() == 0.0
    out_empty["total"].backward()
    assert w_empty.grad is not None and torch.isfinite(w_empty.grad).all()
    assert w_empty.grad.abs().max().item() == 0.0

    # Argument validation guards
    with pytest.raises(ValueError, match="both be provided"):
        compute_anchored_shortcut_loss(lambda x, ti, hi: x, lambda x, ti: x, t=t_m, z0=z0_m)
    with pytest.raises(ValueError, match="not both"):
        compute_anchored_shortcut_loss(lambda x, ti, hi: x, lambda x, ti: x, x_t=z0_m, t=t_m, z0=z0_m, z1=z0_m)
    with pytest.raises(ValueError, match="non-negative"):
        compute_anchored_shortcut_loss(
            lambda x, ti, hi: x, lambda x, ti: x, t=t_m, z0=z0_m, z1=z0_m, mask=-torch.ones_like(mask)
        )


# ---------------------------------------------------------------------------
# Clash 3: 6-Group Zero-Leakage Mask-Aware VAE, Whitening & CFM
# ---------------------------------------------------------------------------


def test_clash3_6group_zero_leakage_vae_whitening_and_cfm() -> None:
    torch.manual_seed(33)
    B, T = 2, 12
    root = torch.randn(B, T, 3)
    rot = identity_rot6d(B, T)
    face = torch.rand(B, T, NUM_FACE_CHANNELS)

    # Exact 6-group pack/unpack roundtrip
    packed = pack_frame_6groups(root, rot, face)
    assert [t.shape[-1] for t in packed] == [135, 90, 90, 49, 20, 1]
    r2, rot2, f2 = unpack_frame_6groups(*packed)
    torch.testing.assert_close(r2, root)
    torch.testing.assert_close(rot2, rot)
    torch.testing.assert_close(f2, face)

    # 6-group mask-aware VAE with 22-DOF hands
    vae_cfg = MotionVAEConfig(
        d_model=32, d_ff=64, n_heads=2, num_enc_layers=1, num_dec_layers=1,
        latent_layout="6group", hand_decoder_mode="anatomical_22", first_chunk_frames=3,
    )
    assert vae_cfg.latent_dim == 112
    vae = MotionVAE(vae_cfg).eval()

    bm = torch.ones(B, T, NUM_BONES, dtype=torch.bool)
    fm = torch.ones(B, T, NUM_FACE_CHANNELS, dtype=torch.bool)
    # Hide entire left hand + gaze + tongue on batch 0, and leave ONLY 1 brow bit observed on upper_face[0]
    bm[0, :, 25:40] = False
    bm[0, :, 22:24] = False
    fm[0, :, 10:18] = False
    fm[0, :, 51] = False
    fm[0, :, 1:10] = False  # partial upper_face (bit 0 browDownLeft observed!)

    r_in = root.clone().requires_grad_(True)
    rot_in = rot.clone().requires_grad_(True)
    f_in = face.clone().requires_grad_(True)

    r_mut = root.clone()
    rot_mut = rot.clone()
    f_mut = face.clone()
    rot_mut[0, :, 25:40] = 1000.0
    rot_mut[0, :, 22:24] = -1000.0
    f_mut[0, :, 10:18] = 1000.0
    f_mut[0, :, 51] = -1000.0
    f_mut[0, :, 1:10] = 1000.0

    enc1 = vae.encode(r_in, rot_in, f_in, sample_posterior=False, bone_mask=bm, face_mask=fm)
    enc2 = vae.encode(r_mut, rot_mut, f_mut, sample_posterior=False, bone_mask=bm, face_mask=fm)
    assert enc1.latent_support is not None and enc1.group_support is not None
    # Partial upper_face[0] must NOT have complete direct latent support!
    assert not enc1.group_support["upper_face"][0].any()
    assert enc1.group_support["upper_face"][1].all()
    assert (enc1.mu[enc1.latent_support] - enc2.mu[enc1.latent_support]).abs().max().item() == 0.0

    st1 = compute_masked_latent_stats(enc1.mu, enc1.latent_support)
    st2 = compute_masked_latent_stats(enc2.mu, enc1.latent_support)
    assert (st1["latent_mean"] - st2["latent_mean"]).abs().max().item() == 0.0
    assert (st1["latent_std"] - st2["latent_std"]).abs().max().item() == 0.0

    l1 = vae.compute_loss(r_in, rot_in, f_in, sample_posterior=False, bone_mask=bm, face_mask=fm)
    l2 = vae.compute_loss(r_mut, rot_mut, f_mut, sample_posterior=False, bone_mask=bm, face_mask=fm)
    assert (l1["total"] - l2["total"]).abs().item() == 0.0
    g_r, g_rot, g_f = torch.autograd.grad(l1["total"], (r_in, rot_in, f_in))
    assert g_rot[0, :, 25:40].abs().max().item() == 0.0
    assert g_rot[0, :, 22:24].abs().max().item() == 0.0
    assert g_f[0, :, 10:18].abs().max().item() == 0.0
    assert g_f[0, :, 51].abs().max().item() == 0.0
    assert g_f[0, :, 1:10].abs().max().item() == 0.0
    # Observed brow bit 0 STILL receives nonzero corrective measurement gradient!
    assert g_f[0, :, 0].abs().max().item() > 0.0

    # CFM body mask fix: ONLY setting bone 22, 23, or 24 valid MUST activate 0 body latent dims!
    for eye_or_jaw in (22, 23, 24):
        bm_only = torch.zeros(1, 4, NUM_BONES, dtype=torch.bool)
        bm_only[..., eye_or_jaw] = True
        for layout in ("4group", "6group"):
            cm = compute_c1_channel_mask(bm_only, None, (1, 4), torch.device("cpu"), torch.float32, latent_layout=layout)
            assert cm is not None
            assert cm[..., :32].sum().item() == 0.0, f"Bone {eye_or_jaw} leaked into body latents ({layout})!"

    # CFM C1 & C2 independent noise replacement: perturbing masked targets by 1000 gives EXACT 0.0 diff!
    cond = torch.randn(B, 3, 128)
    cfm_c1 = ChunkFlowMatchingHead(CFMConfig.small(mode="euclidean_fk")).eval()
    z_a = torch.randn(B, T, 112, requires_grad=True)
    z_b = z_a.detach().clone()
    z_b[0, :, 32:64] += 1000.0  # Left hand latents hidden in bm[0, :, 25:40] = False!
    torch.manual_seed(99)
    out_c1_a = cfm_c1.compute_loss(
        cond, target_latents=z_a, bone_mask=bm, face_mask=fm, t=torch.tensor([0.6, 0.6]),
        fk_loss_weight=0.0, return_teacher=True,
    )
    torch.manual_seed(99)
    out_c1_b = cfm_c1.compute_loss(
        cond, target_latents=z_b, bone_mask=bm, face_mask=fm, t=torch.tensor([0.6, 0.6]),
        fk_loss_weight=0.0, return_teacher=True,
    )
    assert (out_c1_a["state_t"] - out_c1_b["state_t"]).abs().max().item() == 0.0
    assert (out_c1_a["fm_loss"] - out_c1_b["fm_loss"]).abs().item() == 0.0
    gz, = torch.autograd.grad(out_c1_a["fm_loss"], z_a)
    assert gz[0, :, 32:64].abs().max().item() == 0.0

    # C2 hidden target perturbation by 1000 -> EXACT 0.0 diff in state_t and fm_loss!
    cfm_c2 = ChunkFlowMatchingHead(CFMConfig.small(mode="so3_tangent")).eval()
    torch.manual_seed(100)
    out_c2_a = cfm_c2.compute_loss(
        cond, target_root_xyz=root, target_rot=rot, target_face_weights=face,
        bone_mask=bm, face_mask=fm, t=torch.tensor([0.6, 0.6]), return_teacher=True,
    )
    torch.manual_seed(100)
    out_c2_b = cfm_c2.compute_loss(
        cond, target_root_xyz=root, target_rot=rot_mut, target_face_weights=f_mut,
        bone_mask=bm, face_mask=fm, t=torch.tensor([0.6, 0.6]), return_teacher=True,
    )
    assert (out_c2_a["state_t"] - out_c2_b["state_t"]).abs().max().item() == 0.0
    assert (out_c2_a["total"] - out_c2_b["total"]).abs().item() == 0.0


# ---------------------------------------------------------------------------
# Clash 5: Exact Convex Primitives, 595-Pair Barriers, Endpoint Weight, Lie Jerk, Scapulo
# ---------------------------------------------------------------------------


def test_clash5_exact_primitives_595_pairs_endpoint_weight_lie_jerk_and_scapulo() -> None:
    # 1. Exact rounded-plate palm SDF: -14.000 mm at center, smooth finite FD grad
    center = torch.zeros(1, 3, dtype=torch.float64, requires_grad=True)
    d_c = rounded_plate_palm_sdf(center)
    assert d_c.item() * 1000.0 == pytest.approx(-14.0, abs=1e-9)
    d_c.backward()
    assert center.grad is not None and torch.isfinite(center.grad).all()

    q = torch.tensor([[0.040, 0.005, 0.030]], dtype=torch.float64, requires_grad=True)
    dq = rounded_plate_palm_sdf(q)
    g_auto = torch.autograd.grad(dq, q)[0][0]
    g_fd = torch.tensor(
        [
            (rounded_plate_palm_sdf(q.detach() + torch.eye(3, dtype=torch.float64)[k] * 1e-6)
             - rounded_plate_palm_sdf(q.detach() - torch.eye(3, dtype=torch.float64)[k] * 1e-6)).item() / 2e-6
            for k in range(3)
        ],
        dtype=torch.float64,
    )
    assert (g_auto - g_fd).abs().max().item() < 1e-7

    # 2. Safeguarded Newton exact ellipsoid SDF (jaw T_24: (0,-36,48) mm, radii (44,28,34) mm)
    jaw_radii = (0.044, 0.028, 0.034)
    jaw_pts = torch.tensor(
        [[0.0, 0.0, 0.0], [0.044, 0.0, 0.0], [0.01, 0.005, 0.008], [0.10, 0.05, -0.02]],
        dtype=torch.float64,
        requires_grad=True,
    )
    sdf_jaw = exact_ellipsoid_sdf(jaw_pts, (0.0, 0.0, 0.0), jaw_radii)
    assert sdf_jaw[0].item() * 1000.0 == pytest.approx(-28.0, abs=1e-9)
    assert abs(sdf_jaw[1].item()) < 1e-12
    for idx in (1, 2, 3):
        ga = torch.autograd.grad(sdf_jaw[idx], jaw_pts, retain_graph=True)[0][idx]
        assert ga.norm().item() == pytest.approx(1.0, abs=1e-9)
        gf = torch.tensor(
            [
                (exact_ellipsoid_sdf(jaw_pts.detach() + torch.eye(3, dtype=torch.float64)[k] * 1e-6, (0., 0., 0.), jaw_radii)[idx]
                 - exact_ellipsoid_sdf(jaw_pts.detach() - torch.eye(3, dtype=torch.float64)[k] * 1e-6, (0., 0., 0.), jaw_radii)[idx]).item() / 2e-6
                for k in range(3)
            ],
            dtype=torch.float64,
        )
        assert (ga - gf).abs().max().item() < 1e-7
    # FP16 jaw SDF never produces NaN
    jaw_fp16 = jaw_ellipsoid_sdf(
        torch.zeros(1, 1, 2, 3, dtype=torch.float16),
        torch.zeros(1, 1, 3, dtype=torch.float16),
        torch.eye(3, dtype=torch.float16).view(1, 1, 3, 3),
    )
    assert torch.isfinite(jaw_fp16).all()

    # 3. Complete 595-pair collision table: 0/595 T-pose false positives & 0.0 on 5 exact touches
    assert len(COLLISION_PRIMITIVES_38) == 38
    assert len(COLLISION_PAIRS_595) == 595
    root = torch.zeros(1, 1, 3)
    rot = identity_rot6d(1, 1)
    tpose = exact_595_pair_collision_loss(root, rot)
    assert int(tpose["num_penetrating"].item()) == 0
    assert tpose["total"].item() == 0.0
    assert tpose["pair_sdfs"].shape == (1, 1, 595)

    # 5 exact touches (phi_k == 0.0) with hinge barrier rho([-phi_k - delta_k]_+) -> EXACT 0.000000!
    phi_5touch = torch.full((595,), 0.05)
    phi_5touch[:5] = 0.0
    pen_5touch = torch.relu(-phi_5touch)
    assert (pen_5touch + 20.0 * pen_5touch.square()).sum().item() == 0.0

    # Intended contact tolerance delta_k = 3 mm allows 2 mm contact while penalizing unintended penetration
    pos_t, wrot_t = forward_kinematics(root, rot, True)
    pos_touch = pos_t.clone()
    # Move left index distal (bone 30, radius 6.5 mm) to penetrate front chest surface (z=+0.115) by 2 mm
    # Front chest surface is at (0, 0.24, +0.115); place bone 30 segment inside by 2 mm (z = 0.115 + 0.0065 - 0.002)
    pos_touch[0, 0, 30] = torch.tensor([0.0, 0.24, 0.115 + 0.0065 - 0.002])
    loss_unintended = exact_595_pair_collision_loss(positions=pos_touch, world_rotations=wrot_t)
    assert loss_unintended["total"].item() > 0.0
    # Activate L_torso contact (bit 1 + known bit 9 = 0x0202) -> delta_k = 3 mm covers 2 mm touch!
    cw_l_torso = torch.tensor([[0x0202]], dtype=torch.int64)
    loss_intended = exact_595_pair_collision_loss(positions=pos_touch, world_rotations=wrot_t, contact_word=cw_l_torso)
    assert loss_intended["total"].item() == pytest.approx(0.0, abs=1e-6)

    # 4. Endpoint-covering physics weight w_phys(t) = t^2 / max(1 - t, 0.05)
    t_95 = torch.tensor([0.95])
    eff_w95 = (endpoint_physics_weight(t_95) * (1.0 - t_95)).item()
    assert eff_w95 == pytest.approx(0.9025, abs=1e-6)
    ts = torch.linspace(0.0, 1.0, 10001)
    w_all = endpoint_physics_weight(ts)
    w_eff_new = w_all * (1.0 - ts)
    w_eff_old = ts.square() * (1.0 - ts)
    old_tail = (w_eff_old[ts >= 0.90].sum() / w_eff_old.sum()).item()
    new_tail = (w_eff_new[ts >= 0.90].sum() / w_eff_new.sum()).item()
    assert old_tail == pytest.approx(0.0523, abs=1e-3)
    assert new_tail > 4.0 * old_tail

    # 5. Left-invariant Lie velocity & jerk: Q @ R gives identical omega & jerk!
    torch.manual_seed(6)
    R_seq = so3_exp(0.15 * torch.randn(1, 8, NUM_BONES, 3))
    Q = random_so3(1, 1, NUM_BONES)
    lv1 = lie_velocity_and_jerk_loss(R_seq)
    lv2 = lie_velocity_and_jerk_loss(Q @ R_seq)
    torch.testing.assert_close(lv1["omega_pred"], lv2["omega_pred"], atol=1e-5, rtol=0)
    torch.testing.assert_close(lv1["lie_jerk"], lv2["lie_jerk"], atol=1e-5, rtol=0)

    # 6. Scapulohumeral rhythm prior: 0 at T-pose, >0 on overhead arm with flat clavicle, 0 when shrug-gated!
    R_id = torch.eye(3).view(1, 1, 1, 3, 3).repeat(1, 1, NUM_BONES, 1, 1)
    assert scapulohumeral_rhythm_loss(R_id)["total"].item() == 0.0
    R_overhead = R_id.clone()
    R_overhead[0, 0, BONE_INDEX["leftUpperArm"]] = _axis_angle((0, 0, 1), 80.0)  # +80 deg elevation, clavicle flat
    assert scapulohumeral_rhythm_loss(R_overhead)["total"].item() > 0.01
    assert scapulohumeral_rhythm_loss(R_overhead, shrug_gate=torch.zeros(1, 1))["total"].item() == 0.0


# ---------------------------------------------------------------------------
# Clash 6: Minimum-Swing Listing's Law Gaze
# ---------------------------------------------------------------------------


def test_clash6_listing_law_gaze_zero_torsion_vergence_and_saccade() -> None:
    # 1. 9,801 oblique gaze directions -> exact max |q_z| == 0.0!
    yaws = torch.linspace(-0.8, 0.8, 99, dtype=torch.float64)
    pitches = torch.linspace(-0.6, 0.6, 99, dtype=torch.float64)
    yy, pp = torch.meshgrid(yaws, pitches, indexing="ij")
    dirs = torch.stack((pp.cos() * yy.sin(), pp.sin(), pp.cos() * yy.cos()), dim=-1).reshape(-1, 3)
    N = dirs.shape[0]
    e_l = torch.tensor([[0.032, 0.0, 0.0]], dtype=torch.float64).expand(N, 3)
    e_r = torch.tensor([[-0.032, 0.0, 0.0]], dtype=torch.float64).expand(N, 3)
    head_rot = torch.eye(3, dtype=torch.float64).expand(N, 3, 3)
    q_l, q_r = compute_listing_eye_quaternions(dirs * 1.5, head_rot, e_l, e_r)
    assert q_l[:, 2].abs().max().item() == 0.0
    assert q_r[:, 2].abs().max().item() == 0.0

    # 2. Stationary world target under head yaw: zero ray drift pre-saturation, exact 5 deg clamp at 35 deg
    target = torch.tensor([0.0, 0.0, 2.0], dtype=torch.float64)
    for head_yaw, expected_err_deg in ((20.0, 0.0), (35.0, 5.0)):
        R_h = _axis_angle((0, 1, 0), head_yaw, dtype=torch.float64)
        el_w = R_h @ torch.tensor([0.032, 0.0, 0.0], dtype=torch.float64)
        er_w = R_h @ torch.tensor([-0.032, 0.0, 0.0], dtype=torch.float64)
        R_l, _ = compute_listing_eye_matrices(target, R_h, el_w, er_w)
        world_ray = R_h @ R_l[:, 2]
        true_ray = (target - el_w) / (target - el_w).norm()
        ang_err = math.degrees(math.acos(max(-1.0, min(1.0, (world_ray * true_ray).sum().item()))))
        if expected_err_deg == 0.0:
            assert ang_err < 1e-10
        else:
            # At 35 deg head yaw, eye yaw clamps to 30 deg -> ~5 deg residual (plus small parallax)
            assert abs(ang_err - 5.0) < 1.5

    # 3. Cyclopean 0.35 m near-field floor: 0.35 m AND 0.08 m both yield 10.45 deg vergence!
    el0 = torch.tensor([0.032, 0.0, 0.0], dtype=torch.float64)
    er0 = torch.tensor([-0.032, 0.0, 0.0], dtype=torch.float64)
    for dist_m in (0.35, 0.08):
        Rl, Rr = compute_listing_eye_matrices(torch.tensor([0.0, 0.0, dist_m], dtype=torch.float64), torch.eye(3, dtype=torch.float64), el0, er0)
        vergence_deg = math.degrees(math.acos(max(-1.0, min(1.0, (Rl[:, 2] * Rr[:, 2]).sum().item()))))
        assert vergence_deg == pytest.approx(10.45, abs=0.05)

    # 4. 400 deg/s saccade limiter at 30 Hz (max 13.333 deg/frame) preserving q_z == 0
    q_prev_l = torch.tensor([0.0, 0.0, 0.0, 1.0], dtype=torch.float64)
    q_step_l, _ = compute_listing_eye_quaternions(
        torch.tensor([1.0, 0.0, 1.0], dtype=torch.float64),
        torch.eye(3, dtype=torch.float64),
        el0,
        er0,
        prev_left_quat=q_prev_l,
        prev_right_quat=q_prev_l,
        dt=1.0 / 30.0,
        max_saccade_deg_per_s=400.0,
    )
    assert q_step_l[2].item() == 0.0
    R_step_l, _ = compute_listing_eye_matrices(
        torch.tensor([1.0, 0.0, 1.0], dtype=torch.float64),
        torch.eye(3, dtype=torch.float64),
        el0,
        er0,
        prev_left_quat=q_prev_l,
        prev_right_quat=q_prev_l,
        dt=1.0 / 30.0,
        max_saccade_deg_per_s=400.0,
    )
    step_deg = math.degrees(math.acos(max(-1.0, min(1.0, R_step_l[2, 2].item()))))
    assert step_deg == pytest.approx(400.0 / 30.0, abs=1e-4)


# ---------------------------------------------------------------------------
# Clash 7: Dual-Portal Scalar Tongue Gate & Calibrated Visibility BCE
# ---------------------------------------------------------------------------


def test_clash7_dual_portal_tongue_gate_and_calibrated_bce() -> None:
    # Sealed teeth, sealed lips, pursed lips -> exact [0.0, 0.0, 0.0]
    jaw = torch.tensor([0.0, 1.0, 0.5, 0.6], dtype=torch.float32)
    close = torch.tensor([0.0, 1.0, 0.0, 0.8], dtype=torch.float32)
    funnel = torch.tensor([0.0, 0.0, 0.0, 0.0], dtype=torch.float32)
    pucker = torch.tensor([0.0, 0.0, 1.0, 0.0], dtype=torch.float32)
    tongue_raw = torch.ones(4, dtype=torch.float32)

    gated = dual_portal_tongue_gate(jaw, close, funnel, pucker, tongue_raw)
    assert gated[:3].tolist() == [0.0, 0.0, 0.0]
    # jawOpen=0.6, mouthClose=0.8 open-aperture allowed 1.0 without altering jaw!
    assert gated[3].item() == pytest.approx(1.0, abs=1e-6)
    assert jaw[3].item() == pytest.approx(0.6, abs=1e-7)

    # Welded teeth rig always returns 0.0
    welded = dual_portal_tongue_gate(0.8, 0.0, 0.0, 0.0, 1.0, rig_capability="legacy_54_welded_teeth")
    assert welded.item() == 0.0

    # Smooth C^inf step exact endpoints & finite gradients
    t_pts = torch.tensor([0.0, 0.25, 0.5, 0.75, 1.0], requires_grad=True)
    s_pts = smooth_cinf_step(t_pts)
    assert s_pts[0].item() == 0.0 and s_pts[2].item() == pytest.approx(0.5) and s_pts[4].item() == 1.0
    s_pts.sum().backward()
    assert t_pts.grad is not None and torch.isfinite(t_pts.grad).all()

    # Calibrated BCE optimum recovers true p=0.60 (vs naive 0.542)
    p_true, alpha, beta = 0.60, 0.05, 0.13
    q_obs = alpha + (1.0 - alpha - beta) * p_true
    z = torch.tensor(0.0, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([z], lr=1.0, max_iter=50, tolerance_grad=1e-12, tolerance_change=1e-14)

    def _closure():
        opt.zero_grad()
        loss = calibrated_tongue_visibility_bce(z, torch.tensor(q_obs, dtype=torch.float64), alpha=alpha, beta=beta)
        loss.backward()
        return loss

    opt.step(_closure)
    assert torch.sigmoid(z).item() == pytest.approx(0.60, abs=1e-7)


# ---------------------------------------------------------------------------
# P0-03 & P1-04: Unclamped Training f1_hat, Margin-Only Hinge, C2 Displacement, 18/20 CFG & Duration Exclusion
# ---------------------------------------------------------------------------


def test_p0_03_and_p1_04_cfm_fixes(monkeypatch) -> None:
    # 1. Bounded margin-only hinge pair_loss: |grad| = 0.044721 at cos=0.999, 0.0000 at cos=0.97 aligned
    cos999 = 0.999
    u_a = torch.tensor([[1.0, 0.0]], dtype=torch.float64)
    u_b = torch.tensor([[cos999, math.sqrt(1.0 - cos999 * cos999)]], dtype=torch.float64)
    za = torch.zeros_like(u_a, requires_grad=True)
    zb = torch.zeros_like(u_b, requires_grad=True)
    loss_999 = compute_minimal_pair_separation_loss(za, zb, u_a, u_b, margin=0.25)
    loss_999.backward()
    assert za.grad is not None
    assert za.grad.norm().item() == pytest.approx(0.04472136, abs=1e-6)

    cos97 = 0.97
    u_a97 = torch.tensor([[1.0, 0.0]], dtype=torch.float64)
    u_b97 = torch.tensor([[cos97, math.sqrt(1.0 - cos97 * cos97)]], dtype=torch.float64)
    assert compute_minimal_pair_separation_loss(u_a97, u_b97, u_a97, u_b97, margin=0.25).item() == 0.0

    # 2. C2 all-channel endpoint displacement error < 1e-5 at t = 0.99
    torch.manual_seed(19)
    B, T = 2, 4
    r0, r1 = torch.randn(B, T, 3), torch.randn(B, T, 3)
    R0, R1 = random_so3(B, T, NUM_BONES), random_so3(B, T, NUM_BONES)
    f0, f1 = torch.randn(B, T, NUM_FACE_CHANNELS), torch.rand(B, T, NUM_FACE_CHANNELS)
    t_99 = torch.full((B,), 0.99)
    omega = so3_log(R0.transpose(-1, -2) @ R1)
    R_t = R0 @ so3_exp(t_99.view(B, 1, 1, 1) * omega)
    r_t = (1.0 - 0.99) * r0 + 0.99 * r1
    f_t = (1.0 - 0.99) * f0 + 0.99 * f1
    v_oracle = torch.cat((r1 - r0, omega.flatten(-2), f1 - f0), dim=-1)
    disp_exact = c2_endpoint_displacement(r_t, R_t, f_t, r1, R1, f1)
    disp_pred = c2_predicted_endpoint_displacement(v_oracle, t_99)
    assert (disp_pred - disp_exact).abs().max().item() < 1e-5

    # 3. Unclamped training f1_hat preserves 100% face gradients even when f1_hat > 1.5!
    cfm_c2 = ChunkFlowMatchingHead(CFMConfig.small(mode="so3_tangent")).train()
    with torch.no_grad():
        cfm_c2.out_proj.bias[-NUM_FACE_CHANNELS:].fill_(10.0)  # Force f1_hat >> 1.0
    out_c2 = cfm_c2.compute_loss(
        torch.randn(1, 3, 128),
        target_root_xyz=torch.zeros(1, 4, 3),
        target_rot=identity_rot6d(1, 4),
        target_face_weights=torch.full((1, 4, NUM_FACE_CHANNELS), 0.5),
        t=torch.tensor([0.5]),
    )
    out_c2["phys_face"].backward()
    assert cfm_c2.out_proj.bias.grad is not None
    assert (cfm_c2.out_proj.bias.grad[-NUM_FACE_CHANNELS:].abs() > 0).all()

    # 4. P1-04 exact 18/20 CFG window on 20-step ODE schedule (fixes 19 * 0.05 = 0.9500000000000001)
    cfm_cfg = ChunkFlowMatchingHead(CFMConfig.small(mode="euclidean_fk")).eval()
    guided_steps = 0
    orig_fwd = cfm_cfg.forward

    def _counting_fwd(state, time, tokens, duration, **kw):
        nonlocal guided_steps
        if state.shape[0] == 2:  # Doubled batch == CFG active
            guided_steps += 1
        return orig_fwd(state, time, tokens, duration, **kw)

    monkeypatch.setattr(cfm_cfg, "forward", _counting_fwd)
    cfm_cfg.sample(torch.randn(1, 3, 128), duration_frames=4, num_steps=20, solver="euler")
    assert guided_steps == 18, f"Expected exact 18/20 CFG steps, got {guided_steps}/20"

    # 5. P1-04 DurationPredictor excludes CFG-dropped & caption_valid=False rows!
    cfm_drop = ChunkFlowMatchingHead(
        CFMConfig(mode="euclidean_fk", cond_dim=16, discourse_dim=8, d_model=32, d_ff=64, n_heads=2, num_layers=1, caption_dropout_prob=1.0)
    ).train()
    losses_all_drop = cfm_drop.compute_loss(
        torch.randn(4, 3, 16),
        target_latents=torch.randn(4, 6, 112),
        target_duration_frames=torch.tensor([30.0, 40.0, 50.0, 60.0]),
        fk_loss_weight=0.0,
    )
    assert losses_all_drop["duration_loss"].item() == 0.0

    cfm_inv = ChunkFlowMatchingHead(
        CFMConfig(mode="euclidean_fk", cond_dim=16, discourse_dim=8, d_model=32, d_ff=64, n_heads=2, num_layers=1, caption_dropout_prob=0.0)
    ).train()
    losses_inv = cfm_inv.compute_loss(
        torch.randn(2, 3, 16),
        target_latents=torch.randn(2, 6, 112),
        target_duration_frames=torch.tensor([30.0, 40.0]),
        caption_valid=torch.tensor([False, False]),
        fk_loss_weight=0.0,
    )
    assert losses_inv["duration_loss"].item() == 0.0


# ---------------------------------------------------------------------------
# Clash 8: Discrete-Ceil Censored Duration Predictor & NLL
# ---------------------------------------------------------------------------


def test_clash8_discrete_ceil_censored_duration_predictor_and_nll() -> None:
    # 1. DurationPrediction mean_frames vs median_frames at sigma = 0.5 (+13.315%)
    dp = DurationPredictor(d_model=16, min_frames=15, max_frames=600).eval()
    with torch.no_grad():
        dp.mlp[-1].weight.zero_()
        dp.mlp[-1].bias[0].fill_(math.log(90.0))
        dp.mlp[-1].bias[1].fill_(math.log(0.5))
    pred = dp(torch.randn(2, 4, 16), torch.randn(2, 16))
    assert pred.median_frames is not None
    assert pred.median_frames[0].item() == pytest.approx(90.0, abs=1e-4)
    assert pred.mean_frames[0].item() == pytest.approx(90.0 * math.exp(0.5 * 0.25), abs=1e-3)

    # 2. Exact PMF mass sum == 1.0 and hazard reconstruction < 1e-14
    mu = torch.tensor(math.log(60.0), dtype=torch.float64)
    ls = torch.tensor(math.log(0.45), dtype=torch.float64)
    ds = torch.arange(1, 5000, dtype=torch.float64)
    pmf = discrete_lognormal_log_pmf(mu, ls, ds).exp()
    assert pmf.sum().item() == pytest.approx(1.0, abs=1e-6)
    h = discrete_lognormal_hazard(mu, ls, ds)
    surv = torch.cumprod(1.0 - h, dim=0)
    pmf_rec = h * torch.cat((torch.ones(1, dtype=torch.float64), surv[:-1]))
    assert (pmf_rec - pmf).abs().max().item() < 1e-14

    # 3. Upper-tail stability at z = +8 (finite NLL & accurate FD grad)
    sigma_v = 0.5
    d_val = torch.tensor(100.0, dtype=torch.float64)
    mu_8 = torch.tensor(math.log(100.0) - 8.0 * sigma_v, dtype=torch.float64, requires_grad=True)
    ls_8 = torch.tensor(math.log(sigma_v), dtype=torch.float64, requires_grad=True)
    nll_8 = duration_nll(mu_8, ls_8, d_val, censor_type="complete")
    assert torch.isfinite(nll_8)
    g_mu, g_ls = torch.autograd.grad(nll_8, (mu_8, ls_8))
    eps = 1e-6
    fd_mu = (duration_nll(mu_8.detach() + eps, ls_8.detach(), d_val) - duration_nll(mu_8.detach() - eps, ls_8.detach(), d_val)) / (2 * eps)
    assert abs(g_mu.item() - fd_mu.item()) < 1e-6

    # 4. Censored + interior-uninformative MLE recovers true median without bias!
    torch.manual_seed(77)
    true_mu = math.log(150.0)
    true_sigma = 0.4
    N = 4000
    raw_d = torch.ceil(torch.exp(true_mu + true_sigma * torch.randn(N, dtype=torch.float64)))
    # Simulate 96-frame window cap (right_censored_gt / lower_bound_ge) + 25% interior crops!
    window_cap = 96.0
    obs_d = raw_d.clone()
    censor = torch.full((N,), CENSOR_COMPLETE, dtype=torch.long)
    over = raw_d > window_cap
    # Split over-cap into confirmed continuation (>96) and lower-bound (>=96)
    idx_over = over.nonzero(as_tuple=False).flatten()
    half = len(idx_over) // 2
    obs_d[idx_over] = window_cap
    censor[idx_over[:half]] = CENSOR_RIGHT_GT
    censor[idx_over[half:]] = CENSOR_LOWER_GE
    # Mark 25% as interior uninformative with short cropped length 30
    interior_idx = torch.arange(0, N, 4)
    obs_d[interior_idx] = 30.0
    censor[interior_idx] = CENSOR_INTERIOR_UNINFORMATIVE

    # Verify interior_uninformative contributes exact 0.0 gradient
    mu_test = torch.tensor([4.0], dtype=torch.float64, requires_grad=True)
    ls_test = torch.tensor([-0.5], dtype=torch.float64, requires_grad=True)
    l_int = duration_nll(mu_test, ls_test, torch.tensor([30.0], dtype=torch.float64), censor_type="interior_uninformative")
    assert l_int.item() == 0.0
    g_m, g_s = torch.autograd.grad(l_int, (mu_test, ls_test))
    assert g_m.item() == 0.0 and g_s.item() == 0.0

    # Optimize censored NLL via L-BFGS -> recovers true median ~150 frames accurately!
    mu_p = torch.tensor(math.log(80.0), dtype=torch.float64, requires_grad=True)
    ls_p = torch.tensor(math.log(0.5), dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([mu_p, ls_p], lr=1.0, max_iter=60, tolerance_grad=1e-10)

    def _fit_closure():
        opt.zero_grad()
        loss = duration_nll(mu_p.expand(N), ls_p.expand(N), obs_d, censor_type=censor)
        loss.backward()
        return loss

    opt.step(_fit_closure)
    est_median = math.exp(mu_p.item())
    assert abs(est_median - 150.0) < 4.0, f"Censored MLE median={est_median:.2f} vs true 150.0"


# ---------------------------------------------------------------------------
# Backward Compatibility: Legacy v2.1 Checkpoints
# ---------------------------------------------------------------------------


def test_legacy_v21_checkpoint_backward_compatibility() -> None:
    legacy_vae_dict = {
        "body_dim": 135, "lh_dim": 90, "rh_dim": 90, "face_dim": 70,
        "body_latent_dim": 32, "lh_latent_dim": 32, "rh_latent_dim": 32, "face_latent_dim": 16,
        "d_model": 128, "d_ff": 512, "n_heads": 4, "num_enc_layers": 4, "num_dec_layers": 4,
        "chunk_size": 6, "dropout": 0.0, "rope_theta": 10000.0,
        "kl_logvar_min": -10.0, "kl_logvar_max": 4.0, "hand_decoder_mode": "anatomical_21",
    }
    vae_cfg = MotionVAEConfig.from_dict(legacy_vae_dict)
    assert vae_cfg.latent_layout == "4group"
    assert not vae_cfg.is_mask_aware
    vae = MotionVAE(vae_cfg)
    assert sum(p.numel() for p in vae.parameters()) == 6_472_151
    # Strict state_dict roundtrip
    vae2 = MotionVAE(MotionVAEConfig.from_dict(legacy_vae_dict))
    vae2.load_state_dict(vae.state_dict(), strict=True)

    legacy_cfm_dict = {
        "mode": "euclidean_fk", "latent_dim": 112, "cond_dim": 128, "discourse_dim": 32,
        "d_model": 128, "d_ff": 256, "n_heads": 4, "num_layers": 2, "chunk_size": 6,
        "dropout": 0.0, "rope_theta": 10000.0, "min_duration_frames": 15, "max_duration_frames": 600,
    }
    cfm_cfg = CFMConfig.from_dict(legacy_cfm_dict)
    cfm = ChunkFlowMatchingHead(cfm_cfg)
    cfm2 = ChunkFlowMatchingHead(CFMConfig.from_dict(legacy_cfm_dict))
    cfm2.load_state_dict(cfm.state_dict(), strict=True)
