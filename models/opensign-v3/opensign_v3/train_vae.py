"""Stage 1 motion VAE training and held-out physical evaluation."""
from __future__ import annotations

import copy
import json
from collections import Counter
from dataclasses import replace
from pathlib import Path

import torch

from . import rig
from ._pipeline import (autocast, batches, export_sample, log_step, make_loader, motion_frames,
                        on_device, optimizer_schedule, save_checkpoint, trainer_parser)
from .cache_embeddings import resolve_device
from .cfm import compute_c1_channel_mask
from .dataset import OD3MShardDataset
from .losses import body_penetration_and_contact_loss, physiological_rom_loss
from .vae import MotionVAE, MotionVAEConfig, compute_masked_latent_stats


def encode_batch(vae, b, *, sample_posterior=False, chunk_ids=None):
    # Legacy encoders have no channel-mask inputs. Canonicalize unsupported
    # root axes too (the dataset already sanitizes hidden rotations and face).
    hips = (b["bone_mask"] & 1).bool() & b["padding_mask"]
    axes = torch.stack((hips, hips, hips & b["has_3d"][:, None]), dim=-1)
    rot, face = b["rot6d"], b["face_weights"]
    if not vae.config.is_mask_aware:
        rot = torch.where(rig.unpack_bone_mask(b["bone_mask"])[..., None], rot, rot.new_tensor((1, 0, 0, 0, 1, 0)))
        face = torch.where(rig.unpack_face_mask(b["face_mask"]), face, 0.)
    return vae.encode(torch.where(axes, b["root_xyz"], 0.), rot, face,
                      bone_mask=b["bone_mask"], face_mask=b["face_mask"], has_3d=b["has_3d"],
                      padding_mask=b["padding_mask"], sample_posterior=sample_posterior, chunk_ids=chunk_ids)


@torch.no_grad()
def compute_latent_stats(vae, loader, device):
    """Merge per-coordinate supported population moments without retaining clips."""
    width = vae.config.latent_dim
    count = torch.zeros(width, dtype=torch.float64, device=device)
    mean, m2 = torch.zeros_like(count), torch.zeros_like(count)
    for batch in loader:
        b = on_device(batch, device)
        enc = encode_batch(vae, b)
        support = enc.latent_support
        if support is None:
            support = compute_c1_channel_mask(b["bone_mask"], b["face_mask"], b["padding_mask"].shape,
                                              device, torch.bool, vae=vae, latent_dim=width)
            support = support & b["padding_mask"][..., None]
        part = compute_masked_latent_stats(enc.mu, support, eps=0.)
        n = part["support_counts"].double()
        total = count + n
        delta = part["latent_mean"].double() - mean
        m2 += n * part["latent_std"].double().square() + delta.square() * count * n / total.clamp_min(1)
        mean += delta * n / total.clamp_min(1)
        count = total
    std = (m2 / count.clamp_min(1)).sqrt().clamp_min(1e-6)
    return {"latent_mean": mean.float(), "latent_std": torch.where(count > 0, std, 1.).float()}


def guarded_step(loss, model, optimizer, schedule, grad_clip_norm):
    """Return (norm, skip reason). The LR clock counts successful updates."""
    if not torch.isfinite(loss):
        return None, "nonfinite_loss"
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
    if not torch.isfinite(norm):
        optimizer.zero_grad(set_to_none=True)
        return None, "nonfinite_gradient"
    optimizer.step()
    schedule.step()
    return norm.item(), None


def _mpjpe(counts, key, pred, target, observed, has_3d):
    delta = pred - target
    delta[..., 2] *= has_3d[:, None, None]
    counts[key] += (delta.norm(dim=-1)[observed].double().sum() * 1000).item()
    counts[key + "_n"] += observed.sum().item()


@torch.no_grad()
def validate_vae(model, loader, device, samples_dir):
    from opendeaf_lift3d.smplx_to_vrm55 import build_contact_word

    model.eval()
    counts = Counter()
    for i, batch in enumerate(loader):
        b = on_device(batch, device)
        observed = b["padding_mask"]
        out = model.decode(encode_batch(model, b).mu, padding_mask=observed)
        pos, world = rig.forward_kinematics(out.root_xyz, out.rot6d, True)
        tgt, tgt_world = rig.forward_kinematics(b["root_xyz"], b["rot6d"], True)
        bones = rig.unpack_bone_mask(b["bone_mask"]).bool() & observed[..., None]
        _mpjpe(counts, "body", pos[..., :22, :] - pos[..., :1, :], tgt[..., :22, :] - tgt[..., :1, :],
               bones[..., :22] & bones[..., :1], b["has_3d"])
        tips = rig.compute_all_fingertips(pos, world)
        target_tips = rig.compute_all_fingertips(tgt, tgt_world)
        for side, (wrist, fingers, distal) in enumerate((
            (rig.LEFT_HAND_IDX, rig.LEFT_HAND_BONE_INDICES, rig.LEFT_DISTAL_INDICES),
            (rig.RIGHT_HAND_IDX, rig.RIGHT_HAND_BONE_INDICES, rig.RIGHT_DISTAL_INDICES),
        )):
            pred_hand = torch.cat((pos[..., fingers, :], tips[side]), dim=-2) - pos[..., wrist, None, :]
            target_hand = torch.cat((tgt[..., fingers, :], target_tips[side]), dim=-2) - tgt[..., wrist, None, :]
            _mpjpe(counts, "hand", pred_hand, target_hand, bones[..., fingers + distal] & bones[..., wrist, None],
                   b["has_3d"])
        # Match the sharder labeler's fingertip thresholds and bone observability exactly.
        words = build_contact_word(positions=pos[observed].cpu().numpy(), world_rotations=world[observed].cpu().numpy(),
                                   bone_mask=b["bone_mask"][observed].cpu().numpy())
        predicted, _ = rig.unpack_contact_word(torch.as_tensor(words.astype("int64")))
        actual, known = rig.unpack_contact_word(b["contact_word"][observed].cpu())
        counts["tp"] += (predicted & actual & known).sum().item()
        counts["fp"] += (predicted & ~actual & known).sum().item()
        counts["fn"] += (~predicted & actual & known).sum().item()
        counts["known"] += known.sum().item()
        penetration = body_penetration_and_contact_loss(positions=pos[observed], world_rotations=world[observed])
        counts["max_pen"] = max(counts["max_pen"], penetration["max_penetration_m"].item() * 1000)
        rom = physiological_rom_loss(rig.rot6d_to_matrix(out.rot6d), bone_mask=b["bone_mask"], frame_mask=observed,
                                     hand_angles_bounded=out.left_hand_angles is not None)
        n = observed.sum().item()
        counts["rom"] += rom["total"].item() * n
        counts["frames"] += n
        if i == 0:
            n = int(b["duration_frames"][0])
            export_sample(samples_dir / "val_recon_000.od3m",
                          motion_frames(out.root_xyz[0, :n], out.rot6d[0, :n], out.face_weights[0, :n]))
            export_sample(samples_dir / "val_gt_000.od3m", motion_frames(
                b["root_xyz"][0, :n], b["rot6d"][0, :n], b["face_weights"][0, :n],
                **{k: b[k][0, :n] for k in ("contact_word", "bone_mask", "face_mask")}))
    denom = 2 * counts["tp"] + counts["fp"] + counts["fn"]
    return dict(val_body_mpjpe_mm=counts["body"] / counts["body_n"] if counts["body_n"] else None,
                val_hand_mpjpe_mm=counts["hand"] / counts["hand_n"] if counts["hand_n"] else None,
                val_contact_f1=2 * counts["tp"] / denom if denom else None,
                val_known_contact_bits=counts["known"], val_penetration_mm=counts["max_pen"],
                val_rom_loss=counts["rom"] / counts["frames"])


def train_vae(shard_paths, out_dir, *, config=None, hand_decoder_mode=None, steps=1000, batch_size=8,
              window_frames=None, first_chunk_frames=None, latent_layout=None, mask_aware_encoder=None,
              lr=3e-4, weight_decay=0.01, warmup_steps=100, grad_clip_norm=1.,
              kl_weight=1e-4, kl_warmup_steps=2000, ema_decay=0.995, eval_every=100, workers=0,
              device="auto", seed=0, release_track=None, sign_language=None):
    if eval_every < 1 or kl_warmup_steps < 0 or not 0 <= ema_decay < 1:
        raise ValueError("Invalid evaluation, KL warmup or EMA setting")
    torch.manual_seed(seed)
    device, out_dir = resolve_device(device), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    config = config or MotionVAEConfig()
    overrides = dict(hand_decoder_mode=hand_decoder_mode, latent_layout=latent_layout,
                     mask_aware_encoder=mask_aware_encoder, first_chunk_frames=first_chunk_frames,
                     window_frames=window_frames)
    config = replace(config, **{k: v for k, v in overrides.items() if v is not None})
    opts = dict(release_track=release_track, sign_language=sign_language,
                window_frames=config.window_frames if config.window_frames is not None else 96)
    train = make_loader(OD3MShardDataset(shard_paths, split="train", **opts), batch_size, shuffle=True, workers=workers)
    val = make_loader(OD3MShardDataset(shard_paths, split="val", **opts), batch_size, workers=workers)
    stats_loader = make_loader(train.dataset, batch_size, workers=workers)
    model = MotionVAE(config).to(device)
    ema = copy.deepcopy(model).requires_grad_(False).eval()
    optimizer, schedule = optimizer_schedule(model.parameters(), lr, weight_decay, steps, warmup_steps)
    it, best = batches(train), float("inf")
    skipped = 0
    for step in range(1, steps + 1):
        b = on_device(next(it), device)
        optimizer.zero_grad(set_to_none=True)
        with autocast(device):
            encoded = encode_batch(model, b, sample_posterior=True)
            dec = model.decode(encoded.z, padding_mask=b["padding_mask"])
        # FK, SDF, geodesic losses and KL reductions run in FP32 even on the BF16 path.
        losses = model.motion_criterion(
            dec.root_xyz.float(), dec.rot6d.float(), b["root_xyz"], b["rot6d"],
            dec.face_weights.float(), b["face_weights"], contact_word=b["contact_word"],
            bone_mask=b["bone_mask"], face_mask=b["face_mask"], frame_mask=b["padding_mask"],
            has_3d=b["has_3d"], hand_angles_bounded=dec.left_hand_angles is not None)
        beta = kl_weight * min(1., step / max(kl_warmup_steps, 1))
        kl = model.kl_divergence(encoded.mu.float(), encoded.logvar.float(), b["padding_mask"],
                                 latent_support=encoded.latent_support)
        loss = losses["total"] + beta * kl
        lr_now = optimizer.param_groups[0]["lr"]
        norm, reason = guarded_step(loss, model, optimizer, schedule, grad_clip_norm)
        skipped += int(reason is not None)
        metrics = dict(step=step, train_loss=loss.item() if torch.isfinite(loss) else None,
                       kl=kl.item() if torch.isfinite(kl) else None, kl_weight=beta,
                       grad_norm=norm, lr=lr_now, skip_reason=reason, skipped_nonfinite_batches=skipped)
        if reason is None:
            with torch.no_grad():
                torch._foreach_lerp_(list(ema.parameters()), list(model.parameters()), 1 - ema_decay)
        if step % eval_every == 0 or step == steps:
            metrics.update(validate_vae(ema, val, device, out_dir / "samples"))
            stats = compute_latent_stats(ema, stats_loader, device)
            save_checkpoint(out_dir / "latest", ema, "vae", metrics, stats=stats)
            # Choose by available aligned joint errors. Some corpora mask all hands.
            errors = [metrics[k] for k in ("val_hand_mpjpe_mm", "val_body_mpjpe_mm") if metrics[k] is not None]
            score = sum(errors) if errors else metrics["val_rom_loss"]
            if score < best:
                best = score
                save_checkpoint(out_dir / "best", ema, "vae", metrics, stats=stats)
        log_step(out_dir, metrics)
    return metrics


def main():
    parser = trainer_parser("vae")
    parser.add_argument("--hand-decoder-mode", choices=("anatomical_21", "anatomical_22", "rot6d_90"))
    parser.add_argument("--window-frames", type=int)
    parser.add_argument("--first-chunk-frames", type=int)
    parser.add_argument("--latent-layout", choices=("4group", "6group"))
    parser.add_argument("--mask-aware-encoder", action="store_true", default=None)
    parser.add_argument("--kl-weight", type=float, default=1e-4)
    parser.add_argument("--kl-warmup-steps", type=int, default=2000)
    parser.add_argument("--ema-decay", type=float, default=0.995)
    args = vars(parser.parse_args())
    config_path = args.pop("model_config")
    config = MotionVAEConfig.from_dict(json.loads(config_path.read_text())) if config_path else None
    print(json.dumps(train_vae(args.pop("shards"), config=config, **args)))


if __name__ == "__main__":
    main()
