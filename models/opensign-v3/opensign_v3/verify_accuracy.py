"""Automated quantitative accuracy verifier for trained OpenSign V3 checkpoints.

Scores generated motion on the original held-out observation grid at both predicted
and oracle durations. FK errors require an observed ancestor chain. Monocular
clips use orthographic XY normalized by observed shoulder span. Face error is
absolute ARKit weight error. Retrieval uses observed 3D motion only.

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
import re
from collections import defaultdict, deque
from dataclasses import dataclass
from itertools import islice
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from . import rig
from ._pipeline import CFG_SCALES, load_cfm, load_vae, on_device
from .cache_embeddings import resolve_device
from .dataset import OD3MShardDataset, collate_od3m_batch
from .inference import retime_and_smooth_clause
from .losses import body_penetration_and_contact_loss, physiological_rom_loss


def _time_normalize_latent(z: torch.Tensor, length: int, bins: int = 64) -> torch.Tensor:
    clipped = z[: max(1, length)].float().T[None]  # [1, D, T]
    resized = F.interpolate(clipped, size=bins, mode="linear", align_corners=False)
    return F.normalize(resized.flatten(), dim=0)


@dataclass
class ErrorMetric:
    unit: str
    error_sum: float = 0.
    observed_frames: int = 0
    observed_joints: int = 0  # joint-frame (or ARKit channel-frame) observations

    def add(self, errors, mask):
        self.error_sum += errors[mask].double().sum().item()
        self.observed_frames += mask.any(-1).sum().item()
        self.observed_joints += mask.sum().item()

    def merge(self, other):
        self.error_sum += other.error_sum
        self.observed_frames += other.observed_frames
        self.observed_joints += other.observed_joints

    def report(self):
        return dict(status="available" if self.observed_joints else "unavailable", unit=self.unit,
                    value=self.error_sum / self.observed_joints if self.observed_joints else None,
                    observed_frames=self.observed_frames, observed_joints=self.observed_joints)


_GROUPS = ("body", "left_hand", "right_hand", "hands", "fingertips", "head_rel_wrists", "head_rel_fingertips")


def _new_scores():
    return {"metrics_3d": {g: ErrorMetric("mm") for g in _GROUPS},
            "metrics_2d": {g: ErrorMetric("shoulder_spans") for g in _GROUPS},
            "face": ErrorMetric("absolute_blendshape_weight")}


def _merge_scores(total, clip):
    total["face"].merge(clip["face"])
    for space in ("metrics_3d", "metrics_2d"):
        for group in _GROUPS:
            total[space][group].merge(clip[space][group])


def _report(scores):
    return {k: v.report() if isinstance(v, ErrorMetric) else {g: m.report() for g, m in v.items()}
            for k, v in scores.items()}


def ancestor_support(packed, valid):
    bones = rig.unpack_bone_mask(packed).bool() & valid[..., None]
    for i, parent in enumerate(rig.PARENT_INDICES):
        if parent >= 0:
            bones[..., i] &= bones[..., parent]
    return bones


def _geometry(root, rot):
    pos, world = rig.forward_kinematics(root, rot, True)
    tips = rig.compute_all_fingertips(pos, world)
    parts = {"body": pos[:, rig.BODY_BONE_INDICES] - pos[:, :1]}
    wrist_tips = []
    for side, wrist, fingers, tip in zip(("left_hand", "right_hand"), (rig.LEFT_HAND_IDX, rig.RIGHT_HAND_IDX),
                                         (rig.LEFT_HAND_BONE_INDICES, rig.RIGHT_HAND_BONE_INDICES), tips, strict=True):
        parts[side] = torch.cat((pos[:, fingers], tip), dim=1) - pos[:, wrist, None]
        wrist_tips.append(tip - pos[:, wrist, None])
    parts["hands"] = torch.cat((parts["left_hand"], parts["right_hand"]), dim=1)
    parts["fingertips"] = torch.cat(wrist_tips, dim=1)
    parts["head_rel_wrists"] = pos[:, (rig.LEFT_HAND_IDX, rig.RIGHT_HAND_IDX)] - pos[:, rig.HEAD_IDX, None]
    parts["head_rel_fingertips"] = torch.cat((tips[0], tips[1]), dim=1) - pos[:, rig.HEAD_IDX, None]
    return parts, pos


def _score_motion(scores, generated, target, bones, faces, has_3d):
    gen, _ = _geometry(*generated[:2])
    gt, gt_pos = _geometry(*target[:2])
    masks = {"body": bones[:, rig.BODY_BONE_INDICES]}
    tip_masks = []
    for side, fingers, distal in (("left_hand", rig.LEFT_HAND_BONE_INDICES, rig.LEFT_DISTAL_INDICES),
                                  ("right_hand", rig.RIGHT_HAND_BONE_INDICES, rig.RIGHT_DISTAL_INDICES)):
        masks[side] = bones[:, fingers + distal]
        tip_masks.append(bones[:, distal])
    masks["hands"] = torch.cat((masks["left_hand"], masks["right_hand"]), dim=1)
    masks["fingertips"] = torch.cat(tip_masks, dim=1)
    masks["head_rel_wrists"] = bones[:, (rig.LEFT_HAND_IDX, rig.RIGHT_HAND_IDX)] & bones[:, rig.HEAD_IDX, None]
    masks["head_rel_fingertips"] = masks["fingertips"] & bones[:, rig.HEAD_IDX, None]
    # The upper-arm pivots are the outer shoulder landmarks of this rig.
    left, right = rig.BONE_INDEX["leftUpperArm"], rig.BONE_INDEX["rightUpperArm"]
    span = (gt_pos[:, left, :2] - gt_pos[:, right, :2]).norm(dim=-1)
    calibrated = bones[:, left] & bones[:, right] & (span > 1e-6)
    for group, observed in masks.items():
        delta = gen[group] - gt[group]
        if has_3d:
            scores["metrics_3d"][group].add(1000 * delta.norm(dim=-1), observed)
        else:
            error = delta[..., :2].norm(dim=-1) / span[:, None].clamp_min(1e-6)
            scores["metrics_2d"][group].add(error, observed & calibrated[:, None])
    scores["face"].add((generated[2] - target[2]).abs(), faces)


def _wrist_and_hand_mpjpe_mm(gen_root, gen_rot6d, gt_root, gt_rot6d, gen_len, gt_len, gt_bone_mask=None):
    """Legacy 3D scalar interface. Unsupported body/hand groups return None."""
    words = (torch.full((gt_len,), (1 << rig.NUM_BONES) - 1, dtype=torch.long, device=gt_root.device)
             if gt_bone_mask is None else gt_bone_mask[:gt_len])
    valid = torch.ones_like(words, dtype=torch.bool)
    gen_face, gt_face = gen_root.new_zeros((gen_len, 52)), gt_root.new_zeros((gt_len, 52))
    gen = retime_and_smooth_clause(gen_root[:gen_len], gen_rot6d[:gen_len], gen_face, target_frames=gt_len, smooth_sigma=0.)
    scores = _new_scores()
    _score_motion(scores, gen, (gt_root[:gt_len], gt_rot6d[:gt_len], gt_face), ancestor_support(words, valid),
                  torch.zeros_like(gt_face, dtype=torch.bool), True)
    return tuple(scores["metrics_3d"][g].report()["value"] for g in ("body", "hands"))


def _embedding(vae, motion, bones, faces, valid):
    root, rot, face = motion
    rot = rig.matrix_to_rot6d(rig.rot6d_to_matrix(rot))
    rot = torch.where(bones[..., None], rot, rot.new_tensor((1, 0, 0, 0, 1, 0)))
    z = vae.encode(torch.where(bones[:, :1], root, 0.)[None], rot[None], torch.where(faces, face, 0.)[None],
                   padding_mask=valid[None], bone_mask=bones[None], face_mask=faces[None], sample_posterior=False)
    return _time_normalize_latent(z.mu[0, valid], int(valid.sum())).cpu()


def _retrieval(generated, targets):
    if not targets:
        return [], None
    g, t = torch.stack(generated), torch.stack(targets)
    order = (g @ t.T).argsort(descending=True, dim=1)
    ranks = (order == torch.arange(len(t))[:, None]).nonzero()[:, 1] + 1
    distances = torch.cdist(g, t)
    off = distances[~torch.eye(len(t), dtype=torch.bool)]
    ratio = (distances.diag().mean() / off.mean()).item() if off.numel() and off.mean() > 0 else None
    return ranks.tolist(), ratio


def _mean(values):
    return float(np.mean(values)) if values else None


def _identity(value):
    if not isinstance(value, str):
        return None
    value = value.strip()
    norm = value.casefold()
    if norm in {"", "unknown", "none", "n/a"} or norm.startswith("unknown_") or norm.endswith(
        ("_unknown_signer", "_unknown_broadcast")
    ):
        return None
    return value


def _round_robin(groups):
    active = deque(iter(groups[key]) for key in sorted(groups))
    while active:
        group = active.popleft()
        try:
            item = next(group)
        except StopIteration:
            continue
        yield item
        active.append(group)


def _stratified_indices(records, max_clips):
    groups = defaultdict(lambda: defaultdict(list))
    for index, record in enumerate(records):
        meta = record.meta
        src = meta.get("source_dataset") or "unknown"
        broadcast = _identity(meta.get("source_broadcast_id"))
        group = ("broadcast", broadcast) if broadcast else ("signer", _identity(meta.get("signer_id")) or "")
        groups[src][group].append(index)
    return list(islice(_round_robin({s: _round_robin(g) for s, g in groups.items()}), max_clips))


def _register(sample):
    tag = sample.get("register_tag")
    if tag in ("isolated_lexicon", "isolated_deaf_signer"):
        return "isolated_lexicon"
    if tag in ("continuous_sentence", "formal_broadcast_interpreter", "conversational_studio_asl"):
        return "continuous_sentence"
    # Use original duration (OD3M is 30 Hz), never a shortened evaluation crop.
    # Whitespace does not delimit Chinese words. For unsegmented text require
    # an explicit register, one Han character, or a one-word English/gloss label.
    if sample["full_clip_frames"] <= 90:
        captions = sample.get("all_captions") or {}
        label = captions.get("text_en") or captions.get("gloss") or sample["text"]
        if re.fullmatch(r"[A-Za-z]+(?:[-'’][A-Za-z]+)*|[一-鿿]", label.strip()):
            return "isolated_lexicon"
    return "continuous_sentence"


def _rank_summary(ranks):
    return {"retrieval_r1": _mean([r <= 1 for r in ranks]), "retrieval_r5": _mean([r <= 5 for r in ranks]),
            "median_rank": float(np.median(ranks)) if ranks else None}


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
    if max_clips < 1:
        raise ValueError("max_clips must be positive")
    head, vae = load_cfm(cfm_dir, dev, vae=load_vae(vae_dir, dev))
    mode = vae.config.hand_decoder_mode
    hand_bounded = head.config.mode == "euclidean_fk" and mode.startswith("anatomical_")

    ds = OD3MShardDataset(
        shard_paths, split=split, max_frames=max_frames, embedding_cache_path=embedding_cache_path
    )
    if len(ds) == 0:
        raise ValueError(f"Empty {split!r} split in {shard_paths}")

    chosen = _stratified_indices(ds.records, max_clips)

    durations = ("predicted_duration", "oracle_duration")
    cell_scores = defaultdict(lambda: {d: _new_scores() for d in durations})
    cell_rows = defaultdict(list)
    broadcasts, signers, gallery_rows, gt_embs, dur_errs = [], [], [], [], []
    gen_embs = {d: [] for d in durations}
    penetration = {d: [] for d in durations}
    rom = {d: [] for d in durations}
    count_3d = 0
    for row, index in enumerate(chosen):
        sample = ds[index]
        b = on_device(collate_od3m_batch([sample]), dev)
        src = sample.get("source_dataset") or "unknown"
        cell = (src, _register(sample))
        cell_rows[cell].append(row)
        broadcasts.append(_identity(sample.get("source_broadcast_id")))
        signers.append(_identity(sample.get("signer_id")))
        has_3d = sample["has_3d"]
        count_3d += int(has_3d)
        gt_len = sample["crop_end"] - sample["crop_start"]
        target = tuple(b[k][0, :gt_len] for k in ("root_xyz", "rot6d", "face_weights"))
        valid = b["padding_mask"][0, :gt_len]
        bones = ancestor_support(b["bone_mask"][0, :gt_len], valid)
        faces = rig.unpack_face_mask(b["face_mask"][0, :gt_len]).bool() & valid[:, None]
        observed = valid & (bones.any(-1) | faces.any(-1))
        pred = head.predict_duration(b["cond_tokens"], cond_mask=b["cond_mask"]).mean_frames.item()
        dur_errs.append(abs(pred - sample["duration_frames"].item()) if sample["duration_censor_code"] == 0 else None)
        include_in_gallery = has_3d and observed.any()
        if include_in_gallery:
            gt_embs.append(_embedding(vae, target, bones, faces, observed))
            gallery_rows.append(row)
        for d in durations:
            # Reset the RNG for the paired duration ablation on this clip.
            out = head.sample(b["cond_tokens"], cond_mask=b["cond_mask"], vae=vae, num_steps=num_steps,
                              duration_frames=gt_len if d == "oracle_duration" else None, solver=solver,
                              cfg_scales=CFG_SCALES, generator=torch.Generator(device=dev).manual_seed(seed + row))
            motion = retime_and_smooth_clause(out.root_xyz[0], out.rot6d[0], out.face_weights[0],
                                              target_frames=gt_len, smooth_sigma=0.)
            clip = _new_scores()
            _score_motion(clip, motion, target, bones, faces, has_3d)
            _merge_scores(cell_scores[cell][d], clip)
            if include_in_gallery:
                gen_embs[d].append(_embedding(vae, motion, bones, faces, observed))
            # Penetration and ROM describe the generated trajectory on its native
            # time grid. Neither needs a GT pose, depth, mask or duration.
            pos, world = rig.forward_kinematics(out.root_xyz, out.rot6d, True)
            pen = body_penetration_and_contact_loss(positions=pos, world_rotations=world)
            angles = physiological_rom_loss(rig.rot6d_to_matrix(out.rot6d), hand_angles_bounded=hand_bounded)
            penetration[d].append(1000 * pen["max_penetration_m"].item())
            rom[d].append(angles["total"].item())

    retrieval = {d: _retrieval(gen_embs[d], gt_embs) for d in durations}

    gallery_position = {row: i for i, row in enumerate(gallery_rows)}

    def summary(cells, *, within_source=False, overall=False):
        indices = sorted(i for cell in cells for i in cell_rows[cell])
        positions = [gallery_position[i] for i in indices if i in gallery_position]
        coverage = dict(unique_broadcasts=len({broadcasts[i] for i in indices} - {None}),
                        unique_signers=len({signers[i] for i in indices} - {None}))
        result = {"count": len(indices), "gallery_size": len(positions), **coverage}
        for d in durations:
            ranks, ratio = retrieval[d]
            group = _new_scores()
            for cell in cells:
                _merge_scores(group, cell_scores[cell][d])
            arm = _report(group)
            arm.update(penetration_mm=_mean([penetration[d][i] for i in indices]),
                       rom_loss=_mean([rom[d][i] for i in indices]), **_rank_summary([ranks[i] for i in positions]))
            if within_source:
                local_ranks, _ = _retrieval([gen_embs[d][i] for i in positions], [gt_embs[i] for i in positions])
                local = _rank_summary(local_ranks)
                k = len(local_ranks)
                chance = min(5, k) / k if k else None
                arm.update(**coverage, within_source_gallery_size=k, within_source_r1=local["retrieval_r1"],
                           within_source_r5=local["retrieval_r5"], within_source_median_rank=local["median_rank"],
                           within_source_chance_r5=chance,
                           within_source_lift_r5=local["retrieval_r5"] / chance if k else None)
            if overall:
                arm["target_faithfulness_ratio"] = ratio
            result[d] = arm
        oracle = result["oracle_duration"]
        for key in ("penetration_mm", "rom_loss", "retrieval_r1", "retrieval_r5", "median_rank"):
            result[key] = oracle[key]
        result.update(body_mpjpe_mm=oracle["metrics_3d"]["body"]["value"],
                      hand_mpjpe_mm=oracle["metrics_3d"]["hands"]["value"],
                      head_rel_wrists_mm=oracle["metrics_3d"]["head_rel_wrists"]["value"],
                      head_rel_fingertips_mm=oracle["metrics_3d"]["head_rel_fingertips"]["value"],
                      duration_mae_frames=_mean([dur_errs[i] for i in indices if dur_errs[i] is not None]))
        return result

    def by_register(cells):
        return {reg: summary([c for c in cells if c[1] == reg]) for reg in ("isolated_lexicon", "continuous_sentence")}

    per_source = {}
    for src in sorted({c[0] for c in cell_rows}):
        cells = [c for c in cell_rows if c[0] == src]
        per_source[src] = {**summary(cells, within_source=True), "by_register": by_register(cells)}
    ratio = retrieval["oracle_duration"][1]
    return {"split": split, "num_evaluated": len(chosen), "gallery_size": len(gt_embs), "has_3d_count": count_3d,
            "2d_only_count": len(chosen) - count_3d, "hand_decoder_mode": mode, "latent_layout": vae.config.latent_layout,
            "target_faithfulness_ratio": ratio, "faithfulness_gate_passed": ratio is not None and ratio < 0.90,
            "by_source": per_source, "by_register": by_register(cell_rows), **summary(cell_rows, overall=True)}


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
