#!/usr/bin/env python3
"""OpenDeaf Wave 3: CFG-Distilled Anchored Shortcut Flow Matching Distiller.

Implements Council 2 §6 Experiment #3 (Frans et al., ICLR 2025 Shortcut Models +
OpenSign V3 `compute_anchored_shortcut_loss` with `h=1.0` supervision):
  - Initializes Shortcut Student (`use_shortcut_step_embed=True`, `shortcut_distilled_cfg=True`,
    `shortcut_default_steps=4`) directly from our frozen Phase 3 Teacher checkpoint with
    zero-init `step_size_mlp[2]` => 0.000000 drift at step 0!
  - Anchor loss (`h = 1/16`): distills exact CFG-guided teacher velocity `v_cfg(z_t, t)`
    using serving CFG scales `(1.6, 3.2, 3.2, 2.2)`, baking CFG into a single forward pass!
  - Bootstrap self-consistency loss (`h in {1/8, 1/4, 1/2, 1.0}`): matches `student(z_t, t, h)`
    to two EMA half-steps `0.5 * (v_1 + v_2)` strictly enforcing `t + h <= 1.0`.
  - Preserves 55% Open-Book anchor-conditioning & Flow-Forcing chunk causality!
  - Saves EMA student checkpoint (`best`, `latest`) and runs head-to-head A/B speed + 3D
    fidelity benchmark (Teacher 40-eval vs Shortcut 4-eval / 2-eval / 1-eval)!
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from torch.utils.data import DataLoader

from opensign_v3._pipeline import (
    CFG_SCALES,
    load_cfm,
    load_vae,
    on_device,
    optimizer_schedule,
    resolve_checkpoint_dir,
    save_checkpoint,
)
from opensign_v3.cfm import (
    CFMConfig,
    ChunkFlowMatchingHead,
    compute_anchored_shortcut_loss,
    compute_c1_channel_mask,
)
from opensign_v3.dataset import OD3MShardDataset, collate_od3m_batch
from opensign_v3.inference import OpenSignV3Engine
from opensign_v3.rig import (
    HEAD_IDX,
    LEFT_HAND_IDX,
    RIGHT_HAND_IDX,
    compute_all_fingertips,
    forward_kinematics,
    rot6d_to_matrix,
    so3_log,
    unpack_bone_mask,
    unpack_face_mask,
)
from opensign_v3.train_vae import encode_batch
from opensign_v3.vae import build_explicit_chunk_ids


@torch.no_grad()
def _update_ema(ema: ChunkFlowMatchingHead, model: ChunkFlowMatchingHead, decay: float) -> None:
    for p_ema, p in zip(ema.parameters(), model.parameters()):
        p_ema.data.mul_(decay).add_(p.data, alpha=1.0 - decay)


def _sample_anchor_mask(
    padding_mask: torch.Tensor,
    *,
    anchor_prob: float,
    generator: torch.Generator,
) -> torch.Tensor:
    B, T = padding_mask.shape
    device = padding_mask.device
    m = torch.zeros((B, T, 1), device=device, dtype=torch.float32)
    u = torch.rand((B,), device=device, generator=generator)
    for b in range(B):
        valid_len = int(padding_mask[b].sum().item())
        if valid_len < 8 or float(u[b].item()) >= anchor_prob:
            continue
        # Anchor 50-90% span (mimics open-book lexicon anchor spans)
        span_frac = 0.5 + 0.4 * float(torch.rand((1,), device=device, generator=generator).item())
        span_len = max(6, min(valid_len, int(round(valid_len * span_frac))))
        max_start = max(0, valid_len - span_len)
        s0 = int(torch.randint(0, max_start + 1, (1,), device=device, generator=generator).item())
        m[b, s0 : s0 + span_len, 0] = 1.0
    return m * padding_mask.float().unsqueeze(-1)


def _discover_shards(roots: list[str]) -> list[str]:
    paths: list[str] = []
    for r in roots:
        p = Path(r)
        if p.is_file() and p.suffix in {".tar", ".zst"}:
            paths.append(str(p))
        elif p.is_dir():
            paths.extend(str(x) for x in sorted(p.glob("*.tar")))
    return paths


@torch.no_grad()
def benchmark_teacher_vs_student(
    *,
    vae_dir: str,
    teacher_dir: str,
    student_dir: str,
    bank_path: str,
    device: str = "cuda",
) -> dict[str, Any]:
    """Head-to-head real-GPU A/B benchmark: 40-eval Teacher vs 4-eval / 2-eval / 1-eval Student."""
    prompts = [
        ("num_56", "56"),
        ("eat_rice", "食飯"),
        ("user_long_28", "長句子嘅手語我哋會一直改進只要有足夠嘅數據就可以不斷進步"),
        ("dinner_3clause", "佢話今晚唔返嚟食飯叫我哋唔使等佢留返啲湯俾佢飲就得"),
    ]
    os.environ["OPENDEAF_V3_PROJFLOW_ALPHA"] = "0.35"
    os.environ["OPENDEAF_V3_VELOCITY_BARRIER"] = "1"
    os.environ["OPENDEAF_V3_CALM_BODY_SMOOTH"] = "1"

    teacher_eng = OpenSignV3Engine.from_checkpoints(
        vae_dir, teacher_dir, device=device, dtype="bfloat16", lexicon_bank_path=bank_path
    )
    # Reuse the already-loaded Qwen3-4B encoder + VAE + lexicon bank so benchmark uses 0 extra VRAM!
    student_head, _ = load_cfm(student_dir, teacher_eng.device, vae=teacher_eng.vae, dtype="bfloat16")
    student_eng = OpenSignV3Engine(
        teacher_eng.vae,
        student_head,
        teacher_eng.encoder,
        teacher_eng.device,
        student_head.precision,
        supported_controls=teacher_eng.supported_controls,
        calibration_version=teacher_eng.calibration_version,
        include_language_prefix=teacher_eng.include_language_prefix,
        lexicon_bank=teacher_eng.lexicon_bank,
    )

    def _run_suite(eng: OpenSignV3Engine, num_steps: int, solver: str, cfg_scales: tuple[float, ...]) -> dict[str, Any]:
        # Warmup once
        _ = list(eng.stream_chunks("56", sign_language="hksl", num_steps=num_steps, solver=solver, cfg_scales=cfg_scales, seed=42))
        torch.cuda.synchronize()
        rows = {}
        for pid, text in prompts:
            t0 = time.monotonic()
            first_ms = None
            frames = []
            for ch in eng.stream_chunks(text, sign_language="hksl", num_steps=num_steps, solver=solver, cfg_scales=cfg_scales, seed=42):
                if first_ms is None:
                    torch.cuda.synchronize()
                    first_ms = (time.monotonic() - t0) * 1000.0
                frames.extend(ch)
            torch.cuda.synchronize()
            dt = time.monotonic() - t0
            dur_s = len(frames) / 30.0
            root = torch.tensor([f.root for f in frames], dtype=torch.float32)
            rot6d = torch.tensor([f.rotations for f in frames], dtype=torch.float32)
            pos, world = forward_kinematics(root, rot6d, True)
            tips = compute_all_fingertips(pos, world)
            hrw = pos[:, (LEFT_HAND_IDX, RIGHT_HAND_IDX)] - pos[:, HEAD_IDX, None]
            hrf = torch.cat((tips[0], tips[1]), dim=1) - pos[:, HEAD_IDX, None]
            mats = rot6d_to_matrix(rot6d)[:, 6:14]
            arm_max = float(so3_log(mats[:-1].transpose(-1, -2) @ mats[1:]).norm(dim=-1).max().item()) if len(frames) > 1 else 0.0
            rows[pid] = {
                "frames": len(frames),
                "duration_s": round(dur_s, 2),
                "ttft_ms": round(first_ms or 0.0, 1),
                "wall_s": round(dt, 3),
                "rtf": round(dt / max(dur_s, 1e-6), 3),
                "arm_step_max_rad": round(arm_max, 4),
                "_hrw": hrw,
                "_hrf": hrf,
            }
        return rows

    t_rows = _run_suite(teacher_eng, 10, "midpoint", CFG_SCALES)
    results: dict[str, Any] = {
        "teacher_10step_midpoint_cfg": {
            pid: {k: v for k, v in r.items() if not k.startswith("_")} for pid, r in t_rows.items()
        }
    }
    for n_steps in (4, 2, 1):
        s_rows = _run_suite(student_eng, n_steps, "euler", (1.0, 1.0, 1.0, 1.0))
        summary = {}
        speedups = []
        hrw_diffs = []
        hrf_diffs = []
        for pid, sr in s_rows.items():
            tr = t_rows[pid]
            min_t = min(tr["_hrw"].shape[0], sr["_hrw"].shape[0])
            hrw_mm = float((sr["_hrw"][:min_t] - tr["_hrw"][:min_t]).norm(dim=-1).mean().item() * 1000.0)
            hrf_mm = float((sr["_hrf"][:min_t] - tr["_hrf"][:min_t]).norm(dim=-1).mean().item() * 1000.0)
            sp = tr["wall_s"] / max(sr["wall_s"], 1e-6)
            speedups.append(sp)
            hrw_diffs.append(hrw_mm)
            hrf_diffs.append(hrf_mm)
            summary[pid] = {
                **{k: v for k, v in sr.items() if not k.startswith("_")},
                "speedup_vs_teacher_x": round(sp, 2),
                "ttft_speedup_x": round(tr["ttft_ms"] / max(sr["ttft_ms"], 1e-6), 2),
                "head_rel_wrist_vs_teacher_mm": round(hrw_mm, 2),
                "head_rel_fingertip_vs_teacher_mm": round(hrf_mm, 2),
            }
        results[f"shortcut_{n_steps}step_euler"] = {
            "mean_speedup_x": round(sum(speedups) / len(speedups), 2),
            "mean_head_rel_wrist_vs_teacher_mm": round(sum(hrw_diffs) / len(hrw_diffs), 2),
            "mean_head_rel_fingertip_vs_teacher_mm": round(sum(hrf_diffs) / len(hrf_diffs), 2),
            "probes": summary,
        }
    return results


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--vae-dir", required=True)
    ap.add_argument("--teacher-dir", required=True)
    ap.add_argument("--embedding-cache", required=True)
    ap.add_argument("--shard-roots", nargs="+", required=True)
    ap.add_argument("--bank-path", required=True)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--steps", type=int, default=1200)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--warmup-steps", type=int, default=100)
    ap.add_argument("--ema-decay", type=float, default=0.992)
    ap.add_argument("--anchor-prob", type=float, default=0.55)
    ap.add_argument("--max-frames", type=int, default=192)
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load frozen VAE & frozen Phase 3 Teacher
    print("[Shortcut] Loading frozen MotionVAE and Phase 3 Teacher...", flush=True)
    raw_vae = load_vae(args.vae_dir, device)
    teacher_wrapped, vae = load_cfm(args.teacher_dir, device, vae=raw_vae, dtype="bfloat16")
    teacher = teacher_wrapped.eval()
    teacher.requires_grad_(False)

    teacher_ckpt_dir = resolve_checkpoint_dir(args.teacher_dir)
    encoder_meta = json.loads((teacher_ckpt_dir / "text_encoder.json").read_text())
    stats_path = teacher_ckpt_dir / "latent_stats.safetensors"
    stats = load_file(str(stats_path)) if stats_path.is_file() else None

    # 2. Initialize Shortcut Student from Teacher (zero-init step_size_mlp[2] => exact 0-drift init!)
    student_cfg = copy.deepcopy(teacher.config)
    student_cfg.use_shortcut_step_embed = True
    student_cfg.shortcut_distilled_cfg = True
    student_cfg.shortcut_default_steps = 4
    student = ChunkFlowMatchingHead(student_cfg).to(device=device, dtype=torch.float32)
    missing, unexpected = student.load_state_dict(teacher.state_dict(), strict=False)
    print(f"[Shortcut] Student initialized from teacher: missing={len(missing)} (step_size_mlp), unexpected={len(unexpected)}", flush=True)
    ema_student = copy.deepcopy(student).eval()
    ema_student.requires_grad_(False)

    # 3. Dataset & DataLoader (exact Phase 3 shards + Qwen3-4B dual cache)
    shard_paths = _discover_shards(args.shard_roots)
    print(f"[Shortcut] Found {len(shard_paths)} shards across {len(args.shard_roots)} roots", flush=True)
    ds = OD3MShardDataset(
        shard_paths,
        split="train",
        max_frames=args.max_frames,
        embedding_cache_path=args.embedding_cache,
        require_valid_caption=True,
        include_language_prefix=bool(encoder_meta.get("include_language_prefix", True)),
        caption_sampling="random_dual",
    )
    print(f"[Shortcut] Dataset size={len(ds)} clips", flush=True)
    loader = DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=2,
        pin_memory=True,
        collate_fn=collate_od3m_batch,
    )

    optimizer, scheduler = optimizer_schedule(
        student.parameters(), args.lr, 1e-2, args.steps, args.warmup_steps
    )
    gen = torch.Generator(device=device)
    gen.manual_seed(args.seed)

    # Exact serving CFG scales (1.6, 3.2, 3.2, 2.2) expanded to 112D latent dims
    cfg_scales_vec = teacher._guidance_scales(
        torch.empty((1, 1, 1), device=device, dtype=torch.float32),
        CFG_SCALES,
        vae,
    ).to(device=device, dtype=torch.float32)

    # 4. Anchored Shortcut Distillation Loop (h=1/16 CFG teacher + h in {1/8, 1/4, 1/2, 1.0} EMA bootstrap)
    t_start = time.monotonic()
    data_iter = iter(loader)
    skipped_nonfinite = 0
    best_loss = float("inf")
    metrics_log = out_dir / "distill_metrics.jsonl"

    student.train()
    for step in range(1, args.steps + 1):
        try:
            batch = next(data_iter)
        except StopIteration:
            data_iter = iter(loader)
            batch = next(data_iter)

        b = on_device(batch, device)
        pad = b["padding_mask"]
        bmask = b["bone_mask"]
        fmask = b["face_mask"]
        cond = b["cond_tokens"]
        cmask = b["cond_mask"]
        dur = pad.sum(dim=1).float().clamp(min=1.0)
        B, T = pad.shape

        with torch.no_grad():
            chunk_ids = build_explicit_chunk_ids(
                T,
                student_cfg.chunk_size,
                device,
                first_chunk_frames=student_cfg.first_chunk_frames or 3,
            )
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                z1 = vae.normalize(encode_batch(vae, b, chunk_ids=chunk_ids).mu).float()

            c_mask = compute_c1_channel_mask(
                unpack_bone_mask(bmask),
                unpack_face_mask(fmask),
                (B, T),
                device,
                torch.float32,
                vae=vae,
                latent_dim=student_cfg.latent_dim,
            )
            valid_mask = pad.float().unsqueeze(-1)
            if c_mask is not None:
                valid_mask = valid_mask * c_mask

            a_mask = _sample_anchor_mask(pad, anchor_prob=args.anchor_prob, generator=gen)
            z0 = torch.randn(z1.shape, device=device, dtype=torch.float32, generator=gen)
            t_rand = torch.rand((B,), device=device, dtype=torch.float32, generator=gen).clamp(0.0, 0.999)
            t_view = t_rand.view(B, 1, 1)
            x_t = (1.0 - t_view) * z0 + t_view * z1
            zero_cmask = torch.zeros_like(cmask)

        def _teacher_cfg(xt_in: torch.Tensor, t_in: torch.Tensor) -> torch.Tensor:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                v_c = teacher(
                    xt_in.to(torch.bfloat16), t_in, cond.to(torch.bfloat16), dur,
                    anchor_latents=z1.to(torch.bfloat16), anchor_mask=a_mask.to(torch.bfloat16),
                    cond_mask=cmask, padding_mask=pad, chunk_ids=chunk_ids,
                ).float()
                v_u = teacher(
                    xt_in.to(torch.bfloat16), t_in, cond.to(torch.bfloat16), dur,
                    anchor_latents=z1.to(torch.bfloat16), anchor_mask=a_mask.to(torch.bfloat16),
                    cond_mask=zero_cmask, padding_mask=pad, chunk_ids=chunk_ids,
                ).float()
            in_cfg = ((t_in >= 0.08) & (t_in <= 0.95)).float().view(B, 1, 1)
            return v_c * (1.0 - in_cfg) + (v_u + cfg_scales_vec * (v_c - v_u)) * in_cfg

        def _student_fn(xt_in: torch.Tensor, t_in: torch.Tensor, h_in: torch.Tensor) -> torch.Tensor:
            # Use EMA student inside detached bootstrap targets (no_grad context), live student for grad!
            net = student if torch.is_grad_enabled() else ema_student
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                return net(
                    xt_in.to(torch.bfloat16), t_in, cond.to(torch.bfloat16), dur,
                    anchor_latents=z1.to(torch.bfloat16), anchor_mask=a_mask.to(torch.bfloat16),
                    cond_mask=cmask, padding_mask=pad, chunk_ids=chunk_ids,
                    step_size=h_in,
                )

        # Anchor loss (h=1/16 CFG teacher) + Self-consistency bootstrap across {1/8, 1/4, 1/2, 1.0}
        losses = compute_anchored_shortcut_loss(
            _student_fn,
            _teacher_cfg,
            x_t,
            t_rand,
            anchor_step=1.0 / 16.0,
            bootstrap_steps=(1.0 / 8.0, 1.0 / 4.0, 1.0 / 2.0, 1.0),
            anchor_weight=1.0,
            bootstrap_weight=0.5,
            mask=valid_mask,
            generator=gen,
        )
        loss = losses["total"]
        if not torch.isfinite(loss):
            skipped_nonfinite += 1
            optimizer.zero_grad(set_to_none=True)
            continue

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        _update_ema(ema_student, student, args.ema_decay)

        loss_val = float(loss.item())
        anc_val = float(losses["anchor_loss"].item())
        boot_val = float(losses["bootstrap_loss"].item())

        if step == 1 or step % args.log_every == 0 or step == args.steps:
            elapsed = time.monotonic() - t_start
            sps = step / max(elapsed, 1e-6)
            rec = {
                "step": step,
                "total_loss": round(loss_val, 5),
                "anchor_loss": round(anc_val, 5),
                "bootstrap_loss": round(boot_val, 5),
                "lr": round(float(scheduler.get_last_lr()[0]), 7),
                "steps_per_sec": round(sps, 2),
                "elapsed_s": round(elapsed, 1),
                "skipped_nonfinite": skipped_nonfinite,
            }
            with metrics_log.open("a", encoding="utf-8") as mf:
                mf.write(json.dumps(rec) + "\n")
            print(
                f"[Shortcut step {step:4d}/{args.steps}] total={loss_val:.4f} anc={anc_val:.4f} "
                f"boot={boot_val:.4f} sps={sps:.2f} skip={skipped_nonfinite}",
                flush=True,
            )
            if loss_val < best_loss:
                best_loss = loss_val
                save_checkpoint(out_dir / "best", ema_student, "cfm", rec, stats=stats, encoder=encoder_meta)

    save_checkpoint(
        out_dir / "latest",
        ema_student,
        "cfm",
        {"step": args.steps, "best_loss": best_loss, "skipped_nonfinite": skipped_nonfinite},
        stats=stats,
        encoder=encoder_meta,
    )

    # Free training memory before A/B benchmark
    del student, ema_student, teacher, teacher_wrapped, optimizer, scheduler, loader, ds
    torch.cuda.empty_cache()

    print("[Shortcut] Running head-to-head Teacher (40-eval) vs Shortcut Student (4/2/1-eval) benchmark...", flush=True)
    bench = benchmark_teacher_vs_student(
        vae_dir=args.vae_dir,
        teacher_dir=args.teacher_dir,
        student_dir=str(out_dir / "latest"),
        bank_path=args.bank_path,
        device="cuda",
    )
    bench_path = out_dir / "shortcut_ab_benchmark.json"
    bench_path.write_text(json.dumps(bench, ensure_ascii=False, indent=2))
    print(json.dumps(bench, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
