#!/usr/bin/env python3
"""OpenDeaf Wave 3: CFG-Distilled Anchored Shortcut Flow Matching Distiller.

Implements anchored Shortcut Flow Matching distillation (Frans et al., ICLR 2025 Shortcut Models +
OpenDeaf Motion `compute_anchored_shortcut_loss` with `h=1.0` supervision):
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
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from torch.utils.data import DataLoader

from opendeaf_motion._pipeline import (
    CFG_SCALES,
    autocast,
    load_cfm,
    load_vae,
    on_device,
    optimizer_schedule,
    resolve_checkpoint_dir,
    save_checkpoint,
)
from opendeaf_motion.cache_embeddings import CaptionEncoder, resolve_device
from opendeaf_motion.cfm import (
    CFMConfig,
    ChunkFlowMatchingHead,
    compute_anchored_shortcut_loss,
    compute_c1_channel_mask,
)
from opendeaf_motion.dataset import OD3MShardDataset, collate_od3m_batch
from opendeaf_motion.inference import OpenDeafMotionEngine, canonical_controls
from opendeaf_motion.rig import (
    HEAD_IDX,
    LEFT_HAND_IDX,
    RIG_ID,
    RIGHT_HAND_IDX,
    compute_all_fingertips,
    forward_kinematics,
    rot6d_to_matrix,
    so3_log,
)
from opendeaf_motion.train_cfm import ConditionalDataset, TrainingCFMConfig
from opendeaf_motion.train_vae import encode_batch
from opendeaf_motion.vae import build_explicit_chunk_ids


def freeze_student_duration_predictor(student: ChunkFlowMatchingHead) -> list[torch.nn.Parameter]:
    """Freeze ``student.duration_predictor`` during Shortcut distillation to prevent AdamW weight-decay drift."""
    student.duration_predictor.requires_grad_(False)
    return [p for p in student.parameters() if p.requires_grad]


@torch.no_grad()
def _update_ema(ema: ChunkFlowMatchingHead, model: ChunkFlowMatchingHead, decay: float) -> None:
    if not (0.0 <= decay <= 1.0):
        raise ValueError(f"EMA decay must lie in [0, 1], got {decay}")
    for p_ema, p in zip(ema.parameters(), model.parameters(), strict=True):
        if not p.requires_grad:
            p_ema.data.copy_(p.data)
        else:
            p_ema.data.mul_(decay).add_(p.data, alpha=1.0 - decay)


def _sample_anchor_mask(
    padding_mask: torch.Tensor,
    *,
    anchor_prob: float,
    generator: torch.Generator,
) -> torch.Tensor:
    B, T = padding_mask.shape
    device = padding_mask.device
    pad_bool = padding_mask.to(device=device, dtype=torch.bool)
    m = torch.zeros((B, T, 1), device=device, dtype=torch.float32)
    u = torch.rand((B,), device=device, generator=generator)
    for b in range(B):
        valid_len = int(pad_bool[b].sum().item())
        if valid_len < 8 or float(u[b].item()) >= anchor_prob:
            continue
        # Anchor 50-90% span (mimics open-book lexicon anchor spans)
        span_frac = 0.5 + 0.4 * float(torch.rand((1,), device=device, generator=generator).item())
        span_len = max(6, min(valid_len, int(round(valid_len * span_frac))))
        max_start = max(0, valid_len - span_len)
        s0 = int(torch.randint(0, max_start + 1, (1,), device=device, generator=generator).item())
        m[b, s0 : s0 + span_len, 0] = 1.0
    return m * pad_bool.float().unsqueeze(-1)


def _sanitize_anchor_inputs(
    z1: torch.Tensor,
    anchor_mask: torch.Tensor | None,
    valid_mask: torch.Tensor | None,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Intersect anchor_mask with valid_mask and zero unobserved anchor_latents to prevent leakage."""
    if anchor_mask is None:
        return None, None
    a_mask = anchor_mask.to(device=z1.device, dtype=torch.float32)
    while a_mask.ndim < z1.ndim:
        a_mask = a_mask.unsqueeze(-1)
    if valid_mask is not None:
        vm = valid_mask.to(device=z1.device, dtype=torch.float32)
        while vm.ndim < z1.ndim:
            vm = vm.unsqueeze(-1)
        a_mask = a_mask * vm
    anchor_latents = torch.where(a_mask > 0.0, z1.float(), torch.zeros_like(z1, dtype=torch.float32))
    return anchor_latents, a_mask


def compute_distillation_step_losses(
    *,
    student: ChunkFlowMatchingHead,
    ema_student: ChunkFlowMatchingHead,
    teacher: ChunkFlowMatchingHead,
    z0: torch.Tensor,
    z1: torch.Tensor,
    t_rand: torch.Tensor,
    cond: torch.Tensor,
    cmask: torch.Tensor,
    pad: torch.Tensor,
    dur: torch.Tensor,
    chunk_ids: torch.Tensor,
    cfg_scales_vec: torch.Tensor,
    valid_mask: torch.Tensor | None,
    anchor_mask: torch.Tensor | None,
    discourse_state: torch.Tensor | None = None,
    supported_controls: Sequence[str] | None = None,
    anchor_step: float = 1.0 / 16.0,
    bootstrap_steps: tuple[float, ...] = (1.0 / 8.0, 1.0 / 4.0, 1.0 / 2.0, 1.0),
    anchor_weight: float = 1.0,
    bootstrap_weight: float = 0.5,
    generator: torch.Generator | None = None,
) -> dict[str, torch.Tensor]:
    """Compute anchored shortcut distillation losses from endpoints ``(z0, z1)``."""
    _ = supported_controls  # Controls are encoded onto cond tokens via ConditionalDataset.
    device = z1.device
    B = z1.shape[0]
    zero_cmask = torch.zeros_like(cmask)
    anchor_latents, a_mask = _sanitize_anchor_inputs(z1, anchor_mask, valid_mask)
    cfg_scales_f = cfg_scales_vec.to(device=device, dtype=torch.float32)

    def _teacher_cfg(xt_in: torch.Tensor, t_in: torch.Tensor) -> torch.Tensor:
        with autocast(device, "bfloat16"):
            v_c = teacher(
                xt_in, t_in, cond, dur,
                discourse_state=discourse_state,
                anchor_latents=anchor_latents, anchor_mask=a_mask,
                cond_mask=cmask, padding_mask=pad, chunk_ids=chunk_ids,
            ).float()
            v_u = teacher(
                xt_in, t_in, cond, dur,
                discourse_state=discourse_state,
                anchor_latents=anchor_latents, anchor_mask=a_mask,
                cond_mask=zero_cmask, padding_mask=pad, chunk_ids=chunk_ids,
            ).float()
        in_cfg = ((t_in >= 0.08 - 1e-6) & (t_in <= 0.95 + 1e-6)).float().view(B, 1, 1)
        return v_c * (1.0 - in_cfg) + (v_u + cfg_scales_f * (v_c - v_u)) * in_cfg

    def _student_fn(xt_in: torch.Tensor, t_in: torch.Tensor, h_in: torch.Tensor) -> torch.Tensor:
        with autocast(device, "bfloat16"):
            return student(
                xt_in, t_in, cond, dur,
                discourse_state=discourse_state,
                anchor_latents=anchor_latents, anchor_mask=a_mask,
                cond_mask=cmask, padding_mask=pad, chunk_ids=chunk_ids,
                step_size=h_in,
            ).float()

    def _ema_student_fn(xt_in: torch.Tensor, t_in: torch.Tensor, h_in: torch.Tensor) -> torch.Tensor:
        with autocast(device, "bfloat16"):
            return ema_student(
                xt_in, t_in, cond, dur,
                discourse_state=discourse_state,
                anchor_latents=anchor_latents, anchor_mask=a_mask,
                cond_mask=cmask, padding_mask=pad, chunk_ids=chunk_ids,
                step_size=h_in,
            ).float()

    return compute_anchored_shortcut_loss(
        _student_fn,
        _teacher_cfg,
        t=t_rand,
        z0=z0,
        z1=z1,
        target_student_fn=_ema_student_fn,
        anchor_step=anchor_step,
        bootstrap_steps=bootstrap_steps,
        anchor_weight=anchor_weight,
        bootstrap_weight=bootstrap_weight,
        mask=valid_mask,
        generator=generator,
    )


def apply_guarded_distill_step(
    loss: torch.Tensor,
    student: ChunkFlowMatchingHead,
    ema_student: ChunkFlowMatchingHead,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    *,
    ema_decay: float,
    grad_clip_norm: float = 1.0,
) -> tuple[float | None, str | None]:
    """Run backward, clip, optimizer/scheduler step, and EMA update only when loss & grads are finite."""
    if not torch.isfinite(loss):
        optimizer.zero_grad(set_to_none=True)
        return None, "nonfinite_loss"
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    trainable = [p for p in student.parameters() if p.requires_grad]
    grad_norm = torch.nn.utils.clip_grad_norm_(trainable if trainable else student.parameters(), grad_clip_norm)
    if not torch.isfinite(grad_norm):
        optimizer.zero_grad(set_to_none=True)
        return None, "nonfinite_gradient"
    optimizer.step()
    scheduler.step()
    _update_ema(ema_student, student, ema_decay)
    return float(grad_norm.item()), None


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
    backbone_type: str = "auto",
    lora_adapter_dir: str | Path | None = None,
    supported_controls: Sequence[str] | None = None,
    discourse_state: torch.Tensor | None = None,
    merge_lora: bool = False,
    strip_visual: bool = True,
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

    dev = resolve_device(device)
    t_ckpt = resolve_checkpoint_dir(teacher_dir)
    t_cfg_data = json.loads((t_ckpt / "cfm_config.json").read_text(encoding="utf-8"))
    te_path = t_ckpt / "text_encoder.json"
    te_meta = json.loads(te_path.read_text(encoding="utf-8")) if te_path.is_file() else {}
    eff_backbone = backbone_type if backbone_type != "auto" else te_meta.get("backbone_type", "auto")
    eff_lora = str(lora_adapter_dir) if lora_adapter_dir is not None else te_meta.get("lora_adapter_dir")
    eff_controls = canonical_controls(
        t_cfg_data.get("supported_controls", ()) if supported_controls is None else supported_controls
    )

    raw_vae = load_vae(vae_dir, dev)
    teacher_head, teacher_vae = load_cfm(teacher_dir, dev, vae=raw_vae, dtype="bfloat16")
    encoder = CaptionEncoder(
        te_meta.get("model_name", "Qwen/Qwen3-4B"),
        te_meta.get("backend", "hf"),
        device=dev,
        dtype=te_meta.get("encoder_dtype", "bfloat16"),
        cond_dim=teacher_head.config.cond_dim,
        max_text_len=te_meta.get("max_text_len", 64),
        backbone_type=eff_backbone,
        lora_adapter_dir=eff_lora,
        merge_lora=merge_lora,
        strip_visual=strip_visual,
    )
    bank = None
    if bank_path and Path(bank_path).is_file():
        from opendeaf_motion.lexicon_bank import HKSLLexiconBank

        bank = HKSLLexiconBank.load(bank_path)

    vae_meta = json.loads((resolve_checkpoint_dir(vae_dir) / "vae_config.json").read_text(encoding="utf-8"))
    cal_ver = t_cfg_data.get("calibration_version", vae_meta.get("calibration_version", RIG_ID))
    teacher_eng = OpenDeafMotionEngine(
        teacher_vae,
        teacher_head,
        encoder,
        dev,
        teacher_head.precision,
        supported_controls=eff_controls,
        calibration_version=cal_ver,
        include_language_prefix=bool(te_meta.get("include_language_prefix", False)),
        lexicon_bank=bank,
    )
    # Reuse the already-loaded encoder + VAE + lexicon bank so benchmark uses 0 extra VRAM!
    student_head, _ = load_cfm(student_dir, teacher_eng.device, vae=raw_vae, dtype="bfloat16")
    student_eng = OpenDeafMotionEngine(
        teacher_eng.vae,
        student_head,
        teacher_eng.encoder,
        teacher_eng.device,
        student_head.precision,
        supported_controls=eff_controls,
        calibration_version=teacher_eng.calibration_version,
        include_language_prefix=teacher_eng.include_language_prefix,
        lexicon_bank=teacher_eng.lexicon_bank,
    )

    def _sync() -> None:
        if dev.type == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize()

    def _with_default_discourse(head: ChunkFlowMatchingHead, fn):
        if discourse_state is None:
            return fn()
        ds_dev = discourse_state.to(device=dev, dtype=torch.float32)
        if ds_dev.ndim == 1:
            ds_dev = ds_dev.unsqueeze(0)
        orig_sample = head.sample_chunk_cached
        orig_dur = head.predict_duration

        def _wrapped_sample(*a, **kw):
            if kw.get("discourse_state") is None:
                kw["discourse_state"] = ds_dev
            return orig_sample(*a, **kw)

        def _wrapped_dur(*a, **kw):
            if kw.get("discourse_state") is None:
                kw["discourse_state"] = ds_dev
            return orig_dur(*a, **kw)

        head.sample_chunk_cached = _wrapped_sample  # type: ignore[method-assign]
        head.predict_duration = _wrapped_dur  # type: ignore[method-assign]
        try:
            return fn()
        finally:
            head.sample_chunk_cached = orig_sample  # type: ignore[method-assign]
            head.predict_duration = orig_dur  # type: ignore[method-assign]

    def _run_suite(eng: OpenDeafMotionEngine, num_steps: int, solver: str, cfg_scales: tuple[float, ...]) -> dict[str, Any]:
        def _exec():
            # Warmup once
            _ = list(eng.stream_chunks("56", sign_language="hksl", num_steps=num_steps, solver=solver, cfg_scales=cfg_scales, seed=42))
            _sync()
            rows = {}
            for pid, text in prompts:
                t0 = time.monotonic()
                first_ms = None
                frames = []
                for ch in eng.stream_chunks(text, sign_language="hksl", num_steps=num_steps, solver=solver, cfg_scales=cfg_scales, seed=42):
                    if first_ms is None:
                        _sync()
                        first_ms = (time.monotonic() - t0) * 1000.0
                    frames.extend(ch)
                _sync()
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

        return _with_default_discourse(eng.cfm, _exec)

    t_rows = _run_suite(teacher_eng, 10, "midpoint", CFG_SCALES)
    results: dict[str, Any] = {
        "backbone_type": encoder.backbone_type,
        "lora_adapter_dir": encoder.lora_adapter_dir,
        "supported_controls": list(eff_controls),
        "discourse_state_enabled": discourse_state is not None,
        "teacher_10step_midpoint_cfg": {
            pid: {k: v for k, v in r.items() if not k.startswith("_")} for pid, r in t_rows.items()
        },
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
    ap.add_argument("--status-cache-path", type=Path, default=None)
    ap.add_argument("--discourse-dropout-prob", type=float, default=0.20)
    ap.add_argument("--backbone-type", choices=("auto", "qwen3", "qwen3_5_vl"), default="auto")
    ap.add_argument("--lora-adapter-dir", type=Path, default=None)
    ap.add_argument("--merge-lora", action=argparse.BooleanOptionalAction, default=False)
    ap.add_argument("--strip-visual", action=argparse.BooleanOptionalAction, default=True)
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
    teacher_cfg_data = json.loads((teacher_ckpt_dir / "cfm_config.json").read_text(encoding="utf-8"))
    supported_controls = canonical_controls(teacher_cfg_data.get("supported_controls", ()))
    encoder_meta = json.loads((teacher_ckpt_dir / "text_encoder.json").read_text(encoding="utf-8"))
    eff_backbone_type = args.backbone_type if args.backbone_type != "auto" else encoder_meta.get("backbone_type", "auto")
    eff_lora_adapter_dir = str(args.lora_adapter_dir) if args.lora_adapter_dir is not None else encoder_meta.get("lora_adapter_dir")
    encoder_meta["backbone_type"] = eff_backbone_type
    encoder_meta["lora_adapter_dir"] = eff_lora_adapter_dir
    stats_path = teacher_ckpt_dir / "latent_stats.safetensors"
    stats = load_file(str(stats_path)) if stats_path.is_file() else None

    # 2. Initialize Shortcut Student from Teacher (zero-init step_size_mlp[2] => exact 0-drift init!)
    student_cfg_dict = {
        **teacher_cfg_data,
        "use_shortcut_step_embed": True,
        "shortcut_distilled_cfg": True,
        "shortcut_default_steps": 4,
        "supported_controls": supported_controls,
    }
    student_cfg = TrainingCFMConfig.from_dict(student_cfg_dict)
    student = ChunkFlowMatchingHead(student_cfg).to(device=device, dtype=torch.float32)
    missing, unexpected = student.load_state_dict(teacher.state_dict(), strict=False)
    print(f"[Shortcut] Student initialized from teacher: missing={len(missing)} (step_size_mlp), unexpected={len(unexpected)}", flush=True)
    # Strictly freeze student.duration_predictor so AdamW weight decay cannot drift duration predictions!
    trainable_params = freeze_student_duration_predictor(student)
    ema_student = copy.deepcopy(student).eval()
    ema_student.requires_grad_(False)

    # 3. Dataset & DataLoader (exact Phase 3 shards + dual cache + optional status cache & controls)
    shard_paths = _discover_shards(args.shard_roots)
    print(f"[Shortcut] Found {len(shard_paths)} shards across {len(args.shard_roots)} roots", flush=True)
    ds = ConditionalDataset(
        shard_paths,
        split="train",
        max_frames=args.max_frames,
        embedding_cache_path=args.embedding_cache,
        status_cache_path=args.status_cache_path,
        require_valid_caption=True,
        include_language_prefix=bool(encoder_meta.get("include_language_prefix", True)),
        caption_sampling="random_dual",
    )
    if supported_controls:
        tag_encoder = CaptionEncoder(
            encoder_meta["model_name"],
            encoder_meta.get("backend", "hf"),
            device=device,
            max_text_len=encoder_meta.get("max_text_len", 64),
            cond_dim=encoder_meta.get("cond_dim", student_cfg.cond_dim),
            dtype=encoder_meta.get("encoder_dtype", "bfloat16"),
            backbone_type=eff_backbone_type,
            lora_adapter_dir=eff_lora_adapter_dir,
            merge_lora=args.merge_lora,
            strip_visual=args.strip_visual,
        )
        ds.control_vectors = {
            tag: pooled for tag, (_, pooled) in zip(supported_controls, tag_encoder.encode(supported_controls), strict=True)
        }
        if encoder_meta.get("backend", "hf") == "hf":
            encoder_meta["backbone_type"] = tag_encoder.backbone_type
            encoder_meta["num_hidden_layers"] = tag_encoder.num_hidden_layers
            if tag_encoder.lora_sha256 is not None:
                encoder_meta["lora_sha256"] = tag_encoder.lora_sha256
        del tag_encoder
    print(f"[Shortcut] Dataset size={len(ds)} clips (controls={len(supported_controls)}, status_cache={args.status_cache_path is not None})", flush=True)
    loader = DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=2,
        pin_memory=device.type == "cuda",
        collate_fn=collate_od3m_batch,
    )

    optimizer, scheduler = optimizer_schedule(
        trainable_params, args.lr, 1e-2, args.steps, args.warmup_steps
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
        disc = b.get("discourse_state")
        if disc is not None and args.discourse_dropout_prob > 0.0:
            keep_d = torch.rand((disc.shape[0], 1), device=device, generator=gen) >= float(args.discourse_dropout_prob)
            disc = torch.where(keep_d, disc, torch.zeros_like(disc))
        dur = pad.sum(dim=1).float().clamp(min=1.0)
        B, T = pad.shape

        with torch.no_grad():
            chunk_ids = build_explicit_chunk_ids(
                T,
                student_cfg.chunk_size,
                device,
                first_chunk_frames=student_cfg.first_chunk_frames or 3,
            )
            with autocast(device, "bfloat16"):
                enc_mu = encode_batch(vae, b, chunk_ids=chunk_ids).mu
            z1 = (vae.normalize(enc_mu) if hasattr(vae, "normalize") else enc_mu).float()

            c_mask = compute_c1_channel_mask(
                bmask,
                fmask,
                (B, T),
                device,
                torch.float32,
                vae=vae,
                latent_dim=student_cfg.latent_dim,
                latent_layout=student_cfg.latent_layout,
                latent_6group_dims=student_cfg.latent_6group_dims,
            )
            valid_mask = pad.float().unsqueeze(-1)
            if c_mask is not None:
                valid_mask = valid_mask * c_mask

            a_mask = _sample_anchor_mask(pad, anchor_prob=args.anchor_prob, generator=gen)
            z0 = torch.randn(z1.shape, device=device, dtype=torch.float32, generator=gen)
            t_rand = torch.rand((B,), device=device, dtype=torch.float32, generator=gen).clamp(0.0, 0.999)

        # Anchor loss (h=1/16 CFG teacher) + Self-consistency bootstrap across {1/8, 1/4, 1/2, 1.0}
        losses = compute_distillation_step_losses(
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
            discourse_state=disc,
            supported_controls=supported_controls,
            anchor_step=1.0 / 16.0,
            bootstrap_steps=(1.0 / 8.0, 1.0 / 4.0, 1.0 / 2.0, 1.0),
            anchor_weight=1.0,
            bootstrap_weight=0.5,
            generator=gen,
        )
        loss = losses["total"]
        _, skip_reason = apply_guarded_distill_step(
            loss,
            student,
            ema_student,
            optimizer,
            scheduler,
            ema_decay=args.ema_decay,
            grad_clip_norm=1.0,
        )
        if skip_reason is not None:
            skipped_nonfinite += 1
            continue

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
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()

    print("[Shortcut] Running head-to-head Teacher (40-eval) vs Shortcut Student (4/2/1-eval) benchmark...", flush=True)
    bench = benchmark_teacher_vs_student(
        vae_dir=args.vae_dir,
        teacher_dir=args.teacher_dir,
        student_dir=str(out_dir / "latest"),
        bank_path=args.bank_path,
        device=str(device),
        backbone_type=eff_backbone_type,
        lora_adapter_dir=eff_lora_adapter_dir,
        supported_controls=supported_controls,
        merge_lora=args.merge_lora,
        strip_visual=args.strip_visual,
    )
    bench_path = out_dir / "shortcut_ab_benchmark.json"
    bench_path.write_text(json.dumps(bench, ensure_ascii=False, indent=2))
    print(json.dumps(bench, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
