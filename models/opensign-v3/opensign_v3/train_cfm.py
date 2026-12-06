"""Stage 2 caption-conditioned Euclidean latent and SO(3) tangent flow training."""
from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import torch

from . import eval_collapse
from ._pipeline import (CFG_SCALES, PrecisionFlowHead, UnscalingVAEDecoderWrapper, batches,
                        export_sample, json_metrics, load_vae, log_step, make_loader, motion_frames,
                        on_device, optimizer_schedule, save_checkpoint, trainer_parser)
from .cache_embeddings import resolve_device
from .cfm import CFMConfig, CFMSampleOutput
from .dataset import OD3MShardDataset, collate_od3m_batch, make_derangement_pair_indices
from .rig import unpack_bone_mask, unpack_face_mask


@torch.no_grad()
def _encode(vae, batch):
    return vae.encode(batch["root_xyz"], batch["rot6d"], batch["face_weights"],
                      padding_mask=batch["padding_mask"], sample_posterior=False).mu


@torch.no_grad()
def compute_latent_stats(vae, loader, device):
    """Merge per-batch central moments using every valid training frame once."""
    count = 0
    mean = torch.zeros(vae.config.latent_dim, device=device, dtype=torch.float64)
    m2 = torch.zeros_like(mean)
    for batch in loader:
        b = on_device(batch, device)
        z = _encode(vae, b)[b["padding_mask"]].double()
        variance, batch_mean = torch.var_mean(z, dim=0, correction=0)
        delta = batch_mean - mean
        new_count = count + len(z)
        m2 += variance * len(z) + delta.square() * (count * len(z) / new_count)
        mean += delta * (len(z) / new_count)
        count = new_count
    if not count:
        raise ValueError("No valid training frames for latent statistics")
    return {"latent_mean": mean.float(), "latent_std": (m2 / count).sqrt().float().clamp_min(1e-6)}


def _loss(model, vae, b, *, fk_weight=0., duration_weight=0., pair_weight=0., teacher=False):
    z = vae.normalize(_encode(vae, b)) if model.config.mode == "euclidean_fk" else None
    indices = None
    if pair_weight and len(b["text"]) > 1:
        indices = make_derangement_pair_indices(len(b["text"]), texts=b["text"])
    return model.compute_loss(
        b["cond_tokens"], cond_mask=b["cond_mask"], padding_mask=b["padding_mask"],
        target_latents=z, target_root_xyz=b["root_xyz"], target_rot=b["rot6d"],
        target_face_weights=b["face_weights"], target_duration_frames=b["duration_frames"],
        contact_word=b["contact_word"], bone_mask=b["bone_mask"], face_mask=b["face_mask"], has_3d=b["has_3d"],
        vae=vae, fk_loss_weight=fk_weight, duration_loss_weight=duration_weight, pair_weight=pair_weight,
        pair_indices=indices, pair_projection=model.pair_projection, pair_target_embeddings=b["pooled_embeddings"],
        return_teacher=teacher)


def _intervention_rows(val, max_pairs=16):
    """Collect disjoint length-matched caption pairs, independently of DataLoader boundaries."""
    waiting, pairs = {}, []
    fallback = None
    first = None
    for i, rec in enumerate(val.records):
        row = val.cache.get(rec.meta["clip_id"])
        tokens = row["cond_tokens"]
        if first is None:
            first = (i, rec.text, tokens)
        elif fallback is None and first[1] != rec.text and not torch.equal(first[2], tokens):
            fallback = [first[0], i]
        prev = waiting.get(len(tokens))
        if prev is None:
            waiting[len(tokens)] = (i, rec.text, tokens)
        elif prev[1] != rec.text and not torch.equal(prev[2], tokens):
            pairs.extend((prev[0], i))
            del waiting[len(tokens)]
            if len(pairs) >= max_pairs * 2:
                break
    return (pairs, True) if pairs else (fallback or [], False)


@torch.no_grad()
def validate_cfm(model, vae, loader, intervention, device, samples_dir, sample_steps, seed):
    model.eval()
    totals, supports = {}, {}
    duration_error, rows = 0., 0
    for i, batch in enumerate(loader):
        b = on_device(batch, device)
        losses = _loss(model, vae, b)
        duration = model.predict_duration(b["cond_tokens"], cond_mask=b["cond_mask"]).mean_frames
        duration_error += (duration - b["duration_frames"]).abs().sum().item()
        rows += len(duration)
        n = b["padding_mask"].sum().item()
        support = {"fm_loss": n}
        if model.config.mode == "so3_tangent":
            # The angular and facial terms have different observed-channel denominators.
            mask = b["padding_mask"][..., None]
            support = {"root_fm_loss": n, "so3_loss": (unpack_bone_mask(b["bone_mask"]) & mask).sum().item(),
                       "face_fm_loss": (unpack_face_mask(b["face_mask"]) & mask).sum().item()}
        for key, count in support.items():
            totals[key] = totals.get(key, 0.) + losses[key].item() * count
            supports[key] = supports.get(key, 0) + count
        if i == 0:
            result = model.sample(b["cond_tokens"][:1], cond_mask=b["cond_mask"][:1],
                                  duration_frames=int(b["duration_frames"][0]), vae=vae, num_steps=sample_steps,
                                  cfg_scales=CFG_SCALES, generator=torch.Generator(device=device).manual_seed(seed))
            export_sample(samples_dir / "val_gen_000.od3m",
                          motion_frames(result.root_xyz[0], result.rot6d[0], result.face_weights[0]))
    indices, matched = intervention
    fm = sum(total / max(1, supports[k]) for k, total in totals.items())
    metrics = dict(val_fm_loss=fm, val_duration_mae_frames=duration_error / rows,
                   intervention_clips=len(indices), intervention_length_matched=matched,
                   target_faithfulness_ratio=None, mean_l2_separation=None, nll_shift=None)
    if indices:
        b = on_device(collate_od3m_batch([loader.dataset[i] for i in indices]), device)
        obj = _loss(model, vae, b, teacher=True)
        target = CFMSampleOutput(duration_frames=b["duration_frames"], root_xyz=b["root_xyz"],
                                 rot6d=b["rot6d"], face_weights=b["face_weights"])
        foil = torch.arange(len(indices)).reshape(-1, 2).flip(1).flatten()
        metrics.update(eval_collapse.evaluate_caption_intervention(
            model, state_t=obj["state_t"], t=obj["t"], target_velocity=obj["target_velocity"],
            target_motion=target, cond_tokens=b["cond_tokens"], cond_mask=b["cond_mask"],
            padding_mask=b["padding_mask"], foil_indices=foil, require_equal_length=matched,
            vae=vae, num_steps=sample_steps, seed=seed))
    return json_metrics(metrics)


def train_cfm(shard_paths, out_dir, *, vae_dir, embedding_cache_path, config=None, mode=None, steps=1000,
              batch_size=8, max_frames=300, lr=2e-4, weight_decay=0.01, warmup_steps=100, grad_clip_norm=1.,
              fk_loss_weight=0.5, duration_loss_weight=0.25, pair_weight=0.15, eval_every=100, sample_steps=8,
              workers=0, device="auto", seed=0, release_track=None, sign_language=None,
              duration_use_length_feature=False):
    if eval_every < 1 or sample_steps < 1:
        raise ValueError("eval_every and sample_steps must be positive")
    torch.manual_seed(seed)
    device, out_dir = resolve_device(device), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    opts = dict(release_track=release_track, sign_language=sign_language, max_frames=max_frames,
                embedding_cache_path=embedding_cache_path)
    train = OD3MShardDataset(shard_paths, split="train", **opts)
    val = OD3MShardDataset(shard_paths, split="val", **opts)
    if pair_weight and min(batch_size, len(train)) < 2:
        raise ValueError("Pair loss needs at least two training clips per batch")
    loader = make_loader(train, batch_size, shuffle=True, workers=workers)
    val_loader = make_loader(val, batch_size, workers=workers)
    vae = load_vae(vae_dir, device)
    encoder = train.cache.metadata
    config = config or CFMConfig()
    config = replace(config, mode=mode or config.mode, latent_dim=vae.config.latent_dim,
                     cond_dim=encoder["cond_dim"], pair_embedding_dim=encoder["cond_dim"] if pair_weight else None,
                     duration_use_length_feature=config.duration_use_length_feature or bool(duration_use_length_feature))
    stats = compute_latent_stats(vae, make_loader(train, batch_size, workers=workers), device)
    vae = UnscalingVAEDecoderWrapper(vae, **stats).eval()
    model = PrecisionFlowHead(config).to(device)
    optimizer, schedule = optimizer_schedule(model.parameters(), lr, weight_decay, steps, warmup_steps)
    intervention = _intervention_rows(val)
    it, best = batches(loader), float("inf")
    for step in range(1, steps + 1):
        model.train()
        b = on_device(next(it), device)
        if pair_weight and len(b["text"]) == 1:
            b = on_device(next(it), device)  # Reshuffled next epoch; no singleton foil.
        optimizer.zero_grad(set_to_none=True)
        losses = _loss(model, vae, b, fk_weight=fk_loss_weight, duration_weight=duration_loss_weight,
                       pair_weight=pair_weight)
        losses["total"].backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm, error_if_nonfinite=True)
        metrics = {"step": step, "grad_norm": norm.item(), "lr": optimizer.param_groups[0]["lr"],
                   **{k: v.item() for k, v in losses.items()}}
        optimizer.step()
        schedule.step()
        if step % eval_every == 0 or step == steps:
            # Fix validation priors across checkpoints without perturbing the training noise stream.
            with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
                torch.random.default_generator.manual_seed(seed)
                if device.type == "cuda":
                    with torch.cuda.device(device):
                        torch.cuda.manual_seed(seed)
                metrics.update(validate_cfm(model, vae, val_loader, intervention, device, out_dir / "samples",
                                            sample_steps, seed))
            save_checkpoint(out_dir / "latest", model, "cfm", metrics, stats=stats, encoder=encoder)
            if metrics["val_fm_loss"] < best:
                best = metrics["val_fm_loss"]
                save_checkpoint(out_dir / "best", model, "cfm", metrics, stats=stats, encoder=encoder)
        log_step(out_dir, metrics)
    return metrics


def main():
    parser = trainer_parser("cfm")
    parser.add_argument("--vae-dir", required=True)
    parser.add_argument("--embedding-cache", "--embedding-cache-path", dest="embedding_cache_path", required=True)
    parser.add_argument("--mode", choices=("euclidean_fk", "so3_tangent"))
    parser.add_argument("--max-frames", type=int, default=300)
    parser.add_argument("--fk-loss-weight", type=float, default=0.5)
    parser.add_argument("--duration-loss-weight", type=float, default=0.25)
    parser.add_argument("--pair-weight", type=float, default=0.15)
    parser.add_argument("--sample-steps", type=int, default=8)
    parser.add_argument("--duration-use-length-feature", action="store_true")
    args = vars(parser.parse_args())
    path = args.pop("model_config")
    config = CFMConfig.from_dict(json.loads(path.read_text())) if path else None
    print(json.dumps(train_cfm(args.pop("shards"), config=config, **args)))


if __name__ == "__main__":
    main()
