"""Offline regression tests for OpenDeaf anchored shortcut CFM distillation."""

from __future__ import annotations

import copy
import math

import pytest
import torch

import distill_shortcut_cfm as distill
from opendeaf_motion import (
    CFMConfig,
    ChunkFlowMatchingHead,
    MotionVAE,
    MotionVAEConfig,
    NUM_BONES,
    NUM_FACE_CHANNELS,
    build_explicit_chunk_ids,
    compute_c1_channel_mask,
    identity_rot6d,
)
from opendeaf_motion._pipeline import CFG_SCALES, UnscalingVAEDecoderWrapper, optimizer_schedule
from opendeaf_motion.train_vae import encode_batch


def _make_teacher_student_ema(*, latent_dim: int = 112, cond_dim: int = 16):
    torch.manual_seed(101)
    teacher_cfg = CFMConfig(
        mode="euclidean_fk",
        latent_dim=latent_dim,
        cond_dim=cond_dim,
        discourse_dim=8,
        d_model=32,
        d_ff=64,
        n_heads=2,
        num_layers=2,
        chunk_size=6,
        first_chunk_frames=3,
        dropout=0.0,
    )
    teacher = ChunkFlowMatchingHead(teacher_cfg).eval()
    teacher.requires_grad_(False)

    student_cfg = copy.deepcopy(teacher_cfg)
    student_cfg.use_shortcut_step_embed = True
    student_cfg.shortcut_distilled_cfg = True
    student_cfg.shortcut_default_steps = 4
    student = ChunkFlowMatchingHead(student_cfg).train()
    missing, unexpected = student.load_state_dict(teacher.state_dict(), strict=False)
    assert len(missing) == 4 and len(unexpected) == 0

    ema_student = copy.deepcopy(student).eval()
    ema_student.requires_grad_(False)
    return teacher, student, ema_student


def _make_synthetic_batch(B: int = 2, T: int = 12, cond_dim: int = 16, latent_dim: int = 112):
    gen = torch.Generator().manual_seed(7)
    cond = torch.randn(B, 5, cond_dim, generator=gen)
    cmask = torch.ones(B, 5, dtype=torch.bool)
    pad = torch.ones(B, T, dtype=torch.bool)
    pad[0, 9:] = False
    dur = pad.sum(dim=1).float().clamp(min=1.0)
    chunk_ids = build_explicit_chunk_ids(T, 6, torch.device("cpu"), first_chunk_frames=3)

    # Hide left hand (bones 25..39) on batch 0 and entire face on batch 1
    bm = torch.ones(B, T, NUM_BONES, dtype=torch.bool)
    fm = torch.ones(B, T, NUM_FACE_CHANNELS, dtype=torch.bool)
    bm[0, :, 25:40] = False
    fm[1, :, :] = False
    c_mask = compute_c1_channel_mask(
        bm, fm, (B, T), torch.device("cpu"), torch.float32, latent_dim=latent_dim
    )
    assert c_mask is not None
    valid_mask = pad.float().unsqueeze(-1) * c_mask
    a_mask = torch.zeros(B, T, 1, dtype=torch.float32)
    a_mask[:, 1:8, 0] = 1.0
    a_mask = a_mask * pad.float().unsqueeze(-1)
    return cond, cmask, pad, dur, chunk_ids, valid_mask, a_mask


def test_distill_step_supplies_matched_endpoints_and_preserves_unobserved_noise(monkeypatch) -> None:
    teacher, student, ema_student = _make_teacher_student_ema()
    B, T, D = 1, 9, 112
    cond = torch.randn(B, 4, 16)
    cmask = torch.ones(B, 4, dtype=torch.bool)
    pad = torch.ones(B, T, dtype=torch.bool)
    dur = torch.tensor([float(T)])
    chunk_ids = build_explicit_chunk_ids(T, 6, torch.device("cpu"), first_chunk_frames=3)
    cfg_scales_vec = teacher._guidance_scales(torch.empty((1, 1, 1)), CFG_SCALES, None)

    valid_mask = torch.ones(B, T, D)
    valid_mask[:, :, 32:64] = 0.0  # Left hand unobserved
    a_mask = torch.ones(B, T, 1)

    z0 = torch.zeros(B, T, D)
    z0[:, :, 32:64] = -1.75  # Distinct nonzero initial noise on unobserved channels
    z1 = torch.full((B, T, D), 4.0)
    z1[:, :, 32:64] = 9999.0  # Huge value on unobserved channels
    t_rand = torch.tensor([0.8])

    records: list[tuple[str, torch.Tensor, float, float | None, torch.Tensor | None, torch.Tensor | None]] = []

    def _wrap(name: str, mod: ChunkFlowMatchingHead):
        orig = mod.forward

        def _spy(x_t, t, *args, **kwargs):
            records.append(
                (
                    name,
                    x_t.detach().clone(),
                    float(t[0].item()),
                    None if kwargs.get("step_size") is None else float(kwargs["step_size"][0].item()),
                    None if kwargs.get("anchor_latents") is None else kwargs["anchor_latents"].detach().clone(),
                    None if kwargs.get("anchor_mask") is None else kwargs["anchor_mask"].detach().clone(),
                )
            )
            return orig(x_t, t, *args, **kwargs)

        monkeypatch.setattr(mod, "forward", _spy)

    _wrap("teacher", teacher)
    _wrap("student", student)
    _wrap("ema", ema_student)

    losses = distill.compute_distillation_step_losses(
        student=student,
        ema_student=ema_student,
        teacher=teacher,
        z0=z0,
        z1=z1,
        t_rand=t_rand,
        cond=cond,
        cmask=cmask,
        pad=pad,
        dur=dur,
        chunk_ids=chunk_ids,
        cfg_scales_vec=cfg_scales_vec,
        valid_mask=valid_mask,
        anchor_mask=a_mask,
        anchor_step=1.0 / 16.0,
        bootstrap_steps=(1.0,),
        generator=torch.Generator().manual_seed(0),
    )
    assert torch.isfinite(losses["total"])
    assert losses["t_anchor"].item() == pytest.approx(0.8, abs=1e-6)
    assert losses["t_bootstrap"].item() == pytest.approx(0.0, abs=1e-7)
    assert losses["h_bootstrap"].item() == pytest.approx(1.0, abs=1e-7)

    # Call sequence: teacher(cond), teacher(uncond), student(anc), ema(v1), ema(v2 @ x_mid), student(boot)
    assert [r[0] for r in records] == ["teacher", "teacher", "student", "ema", "ema", "student"]

    obs = valid_mask > 0.5
    unobs = ~obs
    # Anchor calls: t=0.8 -> observed state == 3.2, unobserved state == z0 (-1.75)
    for idx in (0, 1, 2):
        _, xt, t_val, _, a_lat, a_msk = records[idx]
        assert t_val == pytest.approx(0.8, abs=1e-6)
        torch.testing.assert_close(xt[obs], torch.full_like(xt[obs], 3.2), atol=1e-5, rtol=0)
        assert torch.equal(xt[unobs], z0[unobs])
        assert a_lat is not None and a_msk is not None
        assert a_msk[unobs].abs().max().item() == 0.0
        assert a_lat[unobs].abs().max().item() == 0.0

    # Bootstrap v1 (ema @ t=0.0, h=0.5) & live student (t=0.0, h=1.0): pure z0 everywhere!
    for idx, exp_h in ((3, 0.5), (5, 1.0)):
        _, xt, t_val, h_val, _, _ = records[idx]
        assert t_val == pytest.approx(0.0, abs=1e-7)
        assert h_val == pytest.approx(exp_h, abs=1e-7)
        assert torch.equal(xt, z0)

    # Bootstrap v2 (ema @ t=0.5, h=0.5): x_mid preserves pure z0 on unobserved dims!
    _, x_mid, t_mid, h_mid, _, _ = records[4]
    assert t_mid == pytest.approx(0.5, abs=1e-6)
    assert h_mid == pytest.approx(0.5, abs=1e-6)
    assert torch.equal(x_mid[unobs], z0[unobs])


def test_distill_step_zero_leakage_under_large_masked_channel_and_anchor_perturbation() -> None:
    teacher, student, ema_student = _make_teacher_student_ema()
    cond, cmask, pad, dur, chunk_ids, valid_mask, a_mask = _make_synthetic_batch()
    cfg_scales_vec = teacher._guidance_scales(torch.empty((1, 1, 1)), CFG_SCALES, None)

    gen = torch.Generator().manual_seed(19)
    z0 = torch.randn(2, 12, 112, generator=gen)
    z1_a = torch.randn(2, 12, 112, generator=gen)
    t_rand = torch.tensor([0.8, 0.99])

    # Perturb unobserved channels (left hand on b=0, face on b=1) & padded frames (b=0, t>=9) by +/-1e4
    unobs = valid_mask == 0.0
    assert unobs.any() and (valid_mask > 0.0).any()
    z1_b = z1_a.clone()
    z1_b[unobs] += 1.0e4
    z1_nan = z1_a.clone()
    z1_nan[unobs] = float("nan")

    def _eval_and_grads(z1_in: torch.Tensor):
        student.zero_grad(set_to_none=True)
        losses = distill.compute_distillation_step_losses(
            student=student,
            ema_student=ema_student,
            teacher=teacher,
            z0=z0,
            z1=z1_in,
            t_rand=t_rand,
            cond=cond,
            cmask=cmask,
            pad=pad,
            dur=dur,
            chunk_ids=chunk_ids,
            cfg_scales_vec=cfg_scales_vec,
            valid_mask=valid_mask,
            anchor_mask=a_mask,
            bootstrap_steps=(1.0 / 8.0, 1.0 / 4.0, 1.0 / 2.0, 1.0),
            generator=torch.Generator().manual_seed(42),
        )
        losses["total"].backward()
        grads = {n: p.grad.detach().clone() for n, p in student.named_parameters() if p.grad is not None}
        return losses, grads

    losses_a, grads_a = _eval_and_grads(z1_a)
    losses_b, grads_b = _eval_and_grads(z1_b)
    losses_nan, grads_nan = _eval_and_grads(z1_nan)

    for key in ("total", "anchor_loss", "bootstrap_loss"):
        assert torch.isfinite(losses_a[key])
        assert (losses_a[key] - losses_b[key]).abs().item() == 0.0
        assert (losses_a[key] - losses_nan[key]).abs().item() == 0.0

    assert grads_a.keys() == grads_b.keys() == grads_nan.keys()
    assert len(grads_a) > 0
    for name in grads_a:
        assert torch.isfinite(grads_a[name]).all()
        assert torch.equal(grads_a[name], grads_b[name]), f"Gradient leak in {name}"
        assert torch.equal(grads_a[name], grads_nan[name]), f"NaN leak in {name}"

    # Teacher & EMA student remain completely untouched by backward
    assert all(p.grad is None for p in teacher.parameters())
    assert all(p.grad is None for p in ema_student.parameters())


def test_distill_ema_routing_training_stability_gradients_and_nonfinite_guard() -> None:
    teacher, student, ema_student = _make_teacher_student_ema()
    cond, cmask, pad, dur, chunk_ids, valid_mask, a_mask = _make_synthetic_batch()
    cfg_scales_vec = teacher._guidance_scales(torch.empty((1, 1, 1)), CFG_SCALES, None)

    # 1. Explicit EMA routing works identically even inside torch.no_grad()
    with torch.no_grad():
        for p in ema_student.parameters():
            p.add_(0.05)
    z0 = torch.randn(2, 12, 112)
    z1 = torch.randn(2, 12, 112)
    t_rand = torch.tensor([0.35, 0.85])
    with torch.no_grad():
        loss_diff_ema = distill.compute_distillation_step_losses(
            student=student,
            ema_student=ema_student,
            teacher=teacher,
            z0=z0,
            z1=z1,
            t_rand=t_rand,
            cond=cond,
            cmask=cmask,
            pad=pad,
            dur=dur,
            chunk_ids=chunk_ids,
            cfg_scales_vec=cfg_scales_vec,
            valid_mask=valid_mask,
            anchor_mask=a_mask,
            bootstrap_steps=(0.5,),
            generator=torch.Generator().manual_seed(3),
        )
        loss_same_ema = distill.compute_distillation_step_losses(
            student=student,
            ema_student=student,
            teacher=teacher,
            z0=z0,
            z1=z1,
            t_rand=t_rand,
            cond=cond,
            cmask=cmask,
            pad=pad,
            dur=dur,
            chunk_ids=chunk_ids,
            cfg_scales_vec=cfg_scales_vec,
            valid_mask=valid_mask,
            anchor_mask=a_mask,
            bootstrap_steps=(0.5,),
            generator=torch.Generator().manual_seed(3),
        )
    assert abs(loss_diff_ema["bootstrap_loss"].item() - loss_same_ema["bootstrap_loss"].item()) > 1e-4

    # Reset ema_student to exact step-0 copy of student and run 4 guarded optimization steps
    ema_student.load_state_dict(student.state_dict())
    teacher_before = {k: v.detach().clone() for k, v in teacher.state_dict().items()}
    optimizer, scheduler = optimizer_schedule(student.parameters(), lr=5e-3, weight_decay=1e-2, steps=10, warmup_steps=2)
    ema_decay = 0.9

    step_mlp_layer0_nonzero = False
    step_mlp_layer2_nonzero = False
    for step in range(4):
        ema_prev = {k: v.detach().clone() for k, v in ema_student.state_dict().items()}
        losses = distill.compute_distillation_step_losses(
            student=student,
            ema_student=ema_student,
            teacher=teacher,
            z0=torch.randn(2, 12, 112, generator=torch.Generator().manual_seed(10 + step)),
            z1=z1,
            t_rand=torch.tensor([0.2 + 0.15 * step, 0.8]),
            cond=cond,
            cmask=cmask,
            pad=pad,
            dur=dur,
            chunk_ids=chunk_ids,
            cfg_scales_vec=cfg_scales_vec,
            valid_mask=valid_mask,
            anchor_mask=a_mask,
            bootstrap_steps=(1.0 / 8.0, 1.0 / 4.0, 1.0 / 2.0, 1.0),
            generator=torch.Generator().manual_seed(20 + step),
        )
        grad_norm, skip_reason = distill.apply_guarded_distill_step(
            losses["total"],
            student,
            ema_student,
            optimizer,
            scheduler,
            ema_decay=ema_decay,
            grad_clip_norm=1.0,
        )
        assert skip_reason is None and grad_norm is not None and math.isfinite(grad_norm) and grad_norm > 0.0
        assert student.step_size_mlp is not None
        if student.step_size_mlp[2].weight.grad is not None and student.step_size_mlp[2].weight.grad.abs().max() > 0:
            step_mlp_layer2_nonzero = True
        if student.step_size_mlp[0].weight.grad is not None and student.step_size_mlp[0].weight.grad.abs().max() > 0:
            step_mlp_layer0_nonzero = True

        # Exact EMA update verification
        for name, p_ema in ema_student.named_parameters():
            expected = ema_decay * ema_prev[name] + (1.0 - ema_decay) * dict(student.named_parameters())[name].detach()
            torch.testing.assert_close(p_ema.detach(), expected, atol=1e-6, rtol=1e-6)

    assert step_mlp_layer2_nonzero and step_mlp_layer0_nonzero
    for k, v in teacher.state_dict().items():
        assert torch.equal(v, teacher_before[k])

    # 2. Non-finite loss and non-finite gradient guards protect student, EMA, and scheduler
    student_snap = {k: v.detach().clone() for k, v in student.state_dict().items()}
    ema_snap = {k: v.detach().clone() for k, v in ema_student.state_dict().items()}
    lr_snap = scheduler.get_last_lr()[0]

    nan_loss = torch.tensor(float("nan"), requires_grad=True)
    gn, reason = distill.apply_guarded_distill_step(
        nan_loss, student, ema_student, optimizer, scheduler, ema_decay=ema_decay
    )
    assert gn is None and reason == "nonfinite_loss"
    assert scheduler.get_last_lr()[0] == lr_snap
    for k in student_snap:
        assert torch.equal(student.state_dict()[k], student_snap[k])
        assert torch.equal(ema_student.state_dict()[k], ema_snap[k])

    # Non-finite gradient on finite loss must also be skipped without corrupting student or EMA
    handle = student.out_proj.weight.register_hook(lambda g: torch.full_like(g, float("inf")))
    try:
        finite_loss = distill.compute_distillation_step_losses(
            student=student,
            ema_student=ema_student,
            teacher=teacher,
            z0=z0,
            z1=z1,
            t_rand=t_rand,
            cond=cond,
            cmask=cmask,
            pad=pad,
            dur=dur,
            chunk_ids=chunk_ids,
            cfg_scales_vec=cfg_scales_vec,
            valid_mask=valid_mask,
            anchor_mask=a_mask,
            bootstrap_steps=(1.0,),
            generator=torch.Generator().manual_seed(99),
        )["total"]
        assert torch.isfinite(finite_loss)
        gn2, reason2 = distill.apply_guarded_distill_step(
            finite_loss, student, ema_student, optimizer, scheduler, ema_decay=ema_decay
        )
    finally:
        handle.remove()

    assert gn2 is None and reason2 == "nonfinite_gradient"
    assert scheduler.get_last_lr()[0] == lr_snap
    for k in student_snap:
        assert torch.equal(student.state_dict()[k], student_snap[k])
        assert torch.equal(ema_student.state_dict()[k], ema_snap[k])


def test_distill_normalization_and_inference_contract_unchanged() -> None:
    teacher, student, ema_student = _make_teacher_student_ema()
    vae_cfg = MotionVAEConfig(
        d_model=32,
        d_ff=64,
        n_heads=2,
        num_enc_layers=1,
        num_dec_layers=1,
        chunk_size=6,
        first_chunk_frames=3,
    )
    raw_vae = MotionVAE(vae_cfg).eval()
    mean = torch.linspace(-0.5, 0.5, vae_cfg.latent_dim)
    std = torch.full((vae_cfg.latent_dim,), 2.0)
    wrapped_vae = UnscalingVAEDecoderWrapper(raw_vae, mean, std).eval()

    B, T = 2, 12
    chunk_ids = build_explicit_chunk_ids(T, 6, torch.device("cpu"), first_chunk_frames=3)
    batch = {
        "root_xyz": torch.randn(B, T, 3) * 0.05,
        "rot6d": identity_rot6d(B, T),
        "face_weights": torch.rand(B, T, NUM_FACE_CHANNELS),
        "bone_mask": torch.full((B, T), (1 << NUM_BONES) - 1, dtype=torch.int64),
        "face_mask": torch.full((B, T), (1 << NUM_FACE_CHANNELS) - 1, dtype=torch.int64),
        "has_3d": torch.ones(B, dtype=torch.bool),
        "padding_mask": torch.ones(B, T, dtype=torch.bool),
    }
    enc = encode_batch(wrapped_vae, batch, chunk_ids=chunk_ids)
    z1 = wrapped_vae.normalize(enc.mu).float()
    torch.testing.assert_close(z1, (enc.mu.float() - mean) / std, atol=1e-6, rtol=0)

    c_mask = compute_c1_channel_mask(
        batch["bone_mask"], batch["face_mask"], (B, T), torch.device("cpu"), torch.float32, vae=wrapped_vae
    )
    assert c_mask is not None
    valid_mask = batch["padding_mask"].float().unsqueeze(-1) * c_mask
    a_mask = distill._sample_anchor_mask(batch["padding_mask"], anchor_prob=1.0, generator=torch.Generator().manual_seed(0))
    cfg_scales_vec = teacher._guidance_scales(torch.empty((1, 1, 1)), CFG_SCALES, wrapped_vae)

    losses = distill.compute_distillation_step_losses(
        student=student,
        ema_student=ema_student,
        teacher=teacher,
        z0=torch.randn_like(z1),
        z1=z1,
        t_rand=torch.tensor([0.4, 0.9]),
        cond=torch.randn(B, 4, 16),
        cmask=torch.ones(B, 4, dtype=torch.bool),
        pad=batch["padding_mask"],
        dur=torch.full((B,), float(T)),
        chunk_ids=chunk_ids,
        cfg_scales_vec=cfg_scales_vec,
        valid_mask=valid_mask,
        anchor_mask=a_mask,
        generator=torch.Generator().manual_seed(4),
    )
    assert torch.isfinite(losses["total"])

    # Inference sampling contract for shortcut student remains intact
    ema_student.eval()
    sample = ema_student.sample(
        torch.randn(1, 4, 16), duration_frames=9, num_steps=10, solver="midpoint", generator=torch.Generator().manual_seed(1)
    )
    assert sample.latents is not None and sample.latents.shape == (1, 9, 112)
    assert torch.isfinite(sample.latents).all()
