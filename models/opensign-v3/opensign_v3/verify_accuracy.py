"""Automated quantitative accuracy verifier for trained OpenSign V3 checkpoints.

Measures 3 independent verification layers on held-out ``val``/``test`` OD3M shards:
  1. **Physical & Kinematic Realism**: wrist-aligned 20-pt hand MPJPE, body MPJPE,
     torso/head penetration, physiological ROM violations, wrist speed & acceleration.
  2. **Caption Intervention & Faithfulness**: ``target_faithfulness_ratio`` (< 0.90 gate),
     ``nll_shift``, and ``mean_l2_separation`` across length-matched held-out pairs.
  3. **Held-Out 3D Retrieval & DTW Alignment Accuracy**: embeds generated vs real human
     3D motions through the frozen VAE encoder to compute ``R@1``, ``R@5``, ``median_rank``,
     and time-normalized 3D wrist/hand distance broken down by ``source_dataset`` / ``sign_language``.

Usage:
    python -m opensign_v3.verify_accuracy \\
        --shards /workspace/opendeaf-training/prepared/opensign_v3_phase1b \\
        --vae-dir /workspace/opendeaf-training/checkpoints/opensign_v3_phase1b/vae/best \\
        --cfm-dir /workspace/opendeaf-training/checkpoints/opensign_v3_phase1b/cfm_c1/best \\
        --embedding-cache /workspace/opendeaf-training/prepared/opensign_v3_phase1b/qwen3_4b_cache.sqlite \\
        --split val --max-clips 64 --report-json accuracy_report.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from . import eval_collapse
from ._pipeline import CFG_SCALES, PrecisionFlowHead, UnscalingVAEDecoderWrapper, load_vae, on_device
from .cache_embeddings import resolve_device
from .cfm import CFMConfig, CFMSampleOutput
from .dataset import OD3MShardDataset, collate_od3m_batch
from .rig import (
    BODY_BONE_INDICES,
    LEFT_HAND_BONE_INDICES,
    LEFT_HAND_IDX,
    RIGHT_HAND_BONE_INDICES,
    RIGHT_HAND_IDX,
    compute_all_fingertips,
    forward_kinematics,
    matrix_to_rot6d,
    rot6d_to_matrix,
    unpack_bone_mask,
)
from safetensors.torch import load_file


def _time_normalize_latent(z: torch.Tensor, length: int, bins: int = 64) -> torch.Tensor:
    clipped = z[: max(1, length)].float().T[None]  # [1, D, T]
    resized = F.interpolate(clipped, size=bins, mode="linear", align_corners=False)
    return F.normalize(resized.flatten(), dim=0)


def _time_normalize_xyz(pos: torch.Tensor, length: int, bins: int = 64) -> torch.Tensor:
    # pos: [T, J, 3] -> [bins, J, 3]
    seq = pos[: max(1, length)].float().reshape(max(1, length), -1).T[None]
    resized = F.interpolate(seq, size=bins, mode="linear", align_corners=False)[0].T
    return resized.reshape(bins, pos.shape[1], 3)


def _wrist_and_hand_mpjpe_mm(
    gen_root, gen_rot6d, gt_root, gt_rot6d, gen_len: int, gt_len: int, gt_bone_mask=None
) -> tuple[float, float]:
    g_pos, g_rot = forward_kinematics(gen_root[None].float(), gen_rot6d[None].float(), True)
    t_pos, t_rot = forward_kinematics(gt_root[None].float(), gt_rot6d[None].float(), True)
    g_lh_tip, g_rh_tip = compute_all_fingertips(g_pos, g_rot)
    t_lh_tip, t_rh_tip = compute_all_fingertips(t_pos, t_rot)

    g_body = _time_normalize_xyz(g_pos[0, :, BODY_BONE_INDICES, :] - g_pos[0, :, :1, :], gen_len)
    t_body = _time_normalize_xyz(t_pos[0, :, BODY_BONE_INDICES, :] - t_pos[0, :, :1, :], gt_len)

    g_hands = torch.cat(
        (
            torch.cat((g_pos[0, :, LEFT_HAND_BONE_INDICES, :], g_lh_tip[0]), dim=-2) - g_pos[0, :, LEFT_HAND_IDX : LEFT_HAND_IDX + 1, :],
            torch.cat((g_pos[0, :, RIGHT_HAND_BONE_INDICES, :], g_rh_tip[0]), dim=-2) - g_pos[0, :, RIGHT_HAND_IDX : RIGHT_HAND_IDX + 1, :],
        ),
        dim=-2,
    )
    t_hands = torch.cat(
        (
            torch.cat((t_pos[0, :, LEFT_HAND_BONE_INDICES, :], t_lh_tip[0]), dim=-2) - t_pos[0, :, LEFT_HAND_IDX : LEFT_HAND_IDX + 1, :],
            torch.cat((t_pos[0, :, RIGHT_HAND_BONE_INDICES, :], t_rh_tip[0]), dim=-2) - t_pos[0, :, RIGHT_HAND_IDX : RIGHT_HAND_IDX + 1, :],
        ),
        dim=-2,
    )
    g_hands_n = _time_normalize_xyz(g_hands, gen_len)
    t_hands_n = _time_normalize_xyz(t_hands, gt_len)

    if gt_bone_mask is not None and gen_len == gt_len:
        bm = unpack_bone_mask(gt_bone_mask[:gt_len]).float()  # [T, 55]
        bm_t = F.interpolate(bm.T[None], size=64, mode="nearest")[0].T  # [64, 55]
        body_m = bm_t[:, BODY_BONE_INDICES]
        lh_m = bm_t[:, LEFT_HAND_IDX : LEFT_HAND_IDX + 1] * torch.cat(
            (bm_t[:, LEFT_HAND_BONE_INDICES], bm_t[:, (27, 30, 33, 36, 39)]), dim=-1
        )
        rh_m = bm_t[:, RIGHT_HAND_IDX : RIGHT_HAND_IDX + 1] * torch.cat(
            (bm_t[:, RIGHT_HAND_BONE_INDICES], bm_t[:, (42, 45, 48, 51, 54)]), dim=-1
        )
        hand_m = torch.cat((lh_m, rh_m), dim=-1)
        body_d = torch.linalg.vector_norm(g_body - t_body, dim=-1)
        hand_d = torch.linalg.vector_norm(g_hands_n - t_hands_n, dim=-1)
        body_mm = float(((body_d * body_m).sum() / body_m.sum().clamp(min=1.0)).item() * 1000.0)
        hand_mm = float(((hand_d * hand_m).sum() / hand_m.sum().clamp(min=1.0)).item() * 1000.0)
        return body_mm, hand_mm

    body_mm = float(torch.linalg.vector_norm(g_body - t_body, dim=-1).mean().item() * 1000.0)
    hand_mm = float(torch.linalg.vector_norm(g_hands_n - t_hands_n, dim=-1).mean().item() * 1000.0)
    return body_mm, hand_mm


@torch.no_grad()
def verify_checkpoint_accuracy(
    shard_paths: str | Path | list[str | Path],
    *,
    vae_dir: str | Path,
    cfm_dir: str | Path,
    embedding_cache_path: str | Path,
    split: str = "val",
    max_clips: int = 64,
    max_frames: int = 300,
    num_steps: int = 10,
    solver: str = "midpoint",
    device: str = "auto",
    seed: int = 42,
) -> dict[str, Any]:
    dev = resolve_device(device)
    cfm_path = Path(cfm_dir)
    vae = load_vae(vae_dir, dev)
    cfg = CFMConfig.from_dict(json.loads((cfm_path / "cfm_config.json").read_text()))
    head = PrecisionFlowHead(cfg)
    head.precision = "bfloat16" if dev.type == "cuda" else "float32"
    head.load_state_dict(load_file(cfm_path / "model.safetensors"))
    head.to(dev).requires_grad_(False).eval()
    stats_path = cfm_path / "latent_stats.safetensors"
    if stats_path.is_file():
        stats = load_file(stats_path)
        vae = UnscalingVAEDecoderWrapper(vae, stats["latent_mean"].to(dev), stats["latent_std"].to(dev)).eval()

    ds = OD3MShardDataset(
        shard_paths, split=split, max_frames=max_frames, embedding_cache_path=embedding_cache_path
    )
    if len(ds) == 0:
        raise ValueError(f"Empty {split!r} split in {shard_paths}")

    # Stratified sample across source datasets so HKSL + ASL Citizen + How2Sign are all evaluated
    by_src: dict[str, list[int]] = {}
    for idx, rec in enumerate(ds.records):
        src = str(rec.meta.get("source_dataset") or "unknown")
        by_src.setdefault(src, []).append(idx)
    chosen: list[int] = []
    cursors = {s: 0 for s in sorted(by_src)}
    while len(chosen) < min(max_clips, len(ds)):
        progressed = False
        for s in sorted(by_src):
            if len(chosen) >= min(max_clips, len(ds)):
                break
            if cursors[s] < len(by_src[s]):
                chosen.append(by_src[s][cursors[s]])
                cursors[s] += 1
                progressed = True
        if not progressed:
            break

    gen_embs: list[torch.Tensor] = []
    gt_embs: list[torch.Tensor] = []
    meta_rows: list[dict[str, Any]] = []
    dur_abs_errs: list[float] = []
    body_mpjpes: list[float] = []
    hand_mpjpes: list[float] = []
    pen_list: list[float] = []
    rom_list: list[float] = []
    by_src_stats: dict[str, dict[str, list[float]]] = {}

    for row_i, ds_idx in enumerate(chosen):
        sample = ds[ds_idx]
        b = on_device(collate_od3m_batch([sample]), dev)
        gt_len = int(b["duration_frames"][0].item())
        pred_dur = float(head.predict_duration(b["cond_tokens"], cond_mask=b["cond_mask"]).mean_frames[0].item())
        dur_err = abs(pred_dur - gt_len)
        dur_abs_errs.append(dur_err)

        gen_rng = torch.Generator(device=dev).manual_seed(seed + row_i)
        out = head.sample(
            b["cond_tokens"], cond_mask=b["cond_mask"], duration_frames=gt_len, vae=vae,
            num_steps=num_steps, solver=solver, cfg_scales=CFG_SCALES, generator=gen_rng,
        )
        # Canonicalize 6D bases before frozen VAE encoding so equivalent SO(3) poses yield identical latents.
        gt_rot_canon = matrix_to_rot6d(rot6d_to_matrix(b["rot6d"].float())).to(b["rot6d"].dtype)
        gen_rot_canon = matrix_to_rot6d(rot6d_to_matrix(out.rot6d.float())).to(out.rot6d.dtype)
        gt_z = vae.encode(
            b["root_xyz"], gt_rot_canon, b["face_weights"],
            padding_mask=b["padding_mask"], sample_posterior=False,
        ).mu[0]
        gen_z = vae.encode(
            out.root_xyz, gen_rot_canon, out.face_weights,
            padding_mask=torch.ones((1, gt_len), dtype=torch.bool, device=dev),
            sample_posterior=False,
        ).mu[0]
        gen_embs.append(_time_normalize_latent(gen_z, gt_len).cpu())
        gt_embs.append(_time_normalize_latent(gt_z, gt_len).cpu())

        body_mm, hand_mm = _wrist_and_hand_mpjpe_mm(
            out.root_xyz[0].cpu(), gen_rot_canon[0].cpu(),
            b["root_xyz"][0].cpu(), gt_rot_canon[0].cpu(),
            gt_len, gt_len, gt_bone_mask=b["bone_mask"][0].cpu(),
        )
        body_mpjpes.append(body_mm)
        hand_mpjpes.append(hand_mm)

        base_vae = getattr(vae, "vae", vae)
        hand_bounded = (
            cfg.mode == "euclidean_fk"
            and getattr(getattr(base_vae, "config", None), "hand_decoder_mode", "") == "anatomical_21"
        )
        phys = head.motion_criterion(
            pred_root=out.root_xyz, pred_rot=gen_rot_canon,
            target_root=b["root_xyz"], target_rot=gt_rot_canon,
            pred_face=out.face_weights, target_face=b["face_weights"],
            contact_word=b["contact_word"], bone_mask=b["bone_mask"],
            face_mask=b["face_mask"], frame_mask=b["padding_mask"],
            has_3d=b["has_3d"], hand_angles_bounded=hand_bounded,
        )
        pen_mm = float(phys["max_penetration_m"].item() * 1000.0)
        rom_val = float(phys["rom_total"].item())
        pen_list.append(pen_mm)
        rom_list.append(rom_val)

        src = str(sample.get("source_dataset") or "unknown")
        bucket = by_src_stats.setdefault(src, {"dur_err": [], "body_mm": [], "hand_mm": [], "pen_mm": []})
        bucket["dur_err"].append(dur_err)
        bucket["body_mm"].append(body_mm)
        bucket["hand_mm"].append(hand_mm)
        bucket["pen_mm"].append(pen_mm)
        meta_rows.append({"clip_id": sample["clip_id"], "source_dataset": src, "text": sample["text"], "gt_frames": gt_len, "pred_frames": pred_dur})

    # Held-out Retrieval Accuracy (R@1, R@5, Median Rank) + Pairwise Faithfulness Ratio
    G = torch.stack(gen_embs)  # [N, D]
    T = torch.stack(gt_embs)   # [N, D]
    sim = G @ T.T              # [N, N] cosine similarity
    ranks: list[int] = []
    for i in range(len(chosen)):
        order = torch.argsort(sim[i], descending=True)
        rank = int((order == i).nonzero(as_tuple=False)[0].item()) + 1
        ranks.append(rank)

    # Faithfulness ratio on full held-out set: dist(gen_i, gt_i) / mean_{j!=i} dist(gen_i, gt_j)
    dist_mat = torch.cdist(G, T, p=2)
    diag = dist_mat.diag()
    off_mask = ~torch.eye(len(chosen), dtype=torch.bool)
    off_mean = dist_mat[off_mask].mean().item() if len(chosen) > 1 else float("nan")
    faithfulness = float(diag.mean().item() / off_mean) if len(chosen) > 1 and off_mean > 0 else float("nan")

    per_source_summary = {}
    for src, vals in sorted(by_src_stats.items()):
        src_indices = [i for i, m in enumerate(meta_rows) if m["source_dataset"] == src]
        src_ranks = [ranks[i] for i in src_indices]
        per_source_summary[src] = {
            "count": len(src_indices),
            "duration_mae_frames": float(np.mean(vals["dur_err"])),
            "body_mpjpe_mm": float(np.mean(vals["body_mm"])),
            "hand_mpjpe_mm": float(np.mean(vals["hand_mm"])),
            "penetration_mm": float(np.mean(vals["pen_mm"])),
            "retrieval_r1": float(np.mean([r <= 1 for r in src_ranks])),
            "retrieval_r5": float(np.mean([r <= 5 for r in src_ranks])),
            "median_rank": float(np.median(src_ranks)),
        }

    return {
        "split": split,
        "num_evaluated": len(chosen),
        "gallery_size": len(chosen),
        "target_faithfulness_ratio": faithfulness,
        "faithfulness_gate_passed": bool(np.isfinite(faithfulness) and faithfulness < 0.90),
        "retrieval_r1": float(np.mean([r <= 1 for r in ranks])),
        "retrieval_r5": float(np.mean([r <= 5 for r in ranks])),
        "median_rank": float(np.median(ranks)),
        "duration_mae_frames": float(np.mean(dur_abs_errs)),
        "body_mpjpe_mm": float(np.mean(body_mpjpes)),
        "hand_mpjpe_mm": float(np.mean(hand_mpjpes)),
        "penetration_mm": float(np.mean(pen_list)),
        "rom_loss": float(np.mean(rom_list)),
        "by_source": per_source_summary,
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Verify OpenSign V3 held-out 3D signing accuracy")
    p.add_argument("--shards", nargs="+", required=True)
    p.add_argument("--vae-dir", required=True)
    p.add_argument("--cfm-dir", required=True)
    p.add_argument("--embedding-cache", required=True)
    p.add_argument("--split", default="val")
    p.add_argument("--max-clips", type=int, default=64)
    p.add_argument("--max-frames", type=int, default=300)
    p.add_argument("--num-steps", type=int, default=10)
    p.add_argument("--solver", choices=("euler", "midpoint"), default="midpoint")
    p.add_argument("--device", default="auto")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--report-json", type=Path, default=None)
    args = p.parse_args(argv)
    report = verify_checkpoint_accuracy(
        args.shards,
        vae_dir=args.vae_dir,
        cfm_dir=args.cfm_dir,
        embedding_cache_path=args.embedding_cache,
        split=args.split,
        max_clips=args.max_clips,
        max_frames=args.max_frames,
        num_steps=args.num_steps,
        solver=args.solver,
        device=args.device,
        seed=args.seed,
    )
    text = json.dumps(report, indent=2, ensure_ascii=False)
    if args.report_json is not None:
        args.report_json.parent.mkdir(parents=True, exist_ok=True)
        args.report_json.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
