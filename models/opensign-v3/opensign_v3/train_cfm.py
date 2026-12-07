"""Stage 2 caption-conditioned Euclidean latent and SO(3) tangent flow training."""
from __future__ import annotations

import json
from dataclasses import dataclass, replace
from contextlib import contextmanager
from pathlib import Path

import torch

from . import eval_collapse
from ._pipeline import (CFG_SCALES, PrecisionFlowHead, UnscalingVAEDecoderWrapper, batches,
                        export_sample, json_metrics, load_vae, log_step, make_loader, motion_frames,
                        on_device, optimizer_schedule, save_checkpoint, trainer_parser)
from .cache_embeddings import CaptionEncoder, resolve_device
from .cfm import (CFMConfig, CFMSampleOutput, HistoryKVCache, compute_c1_channel_mask,
                  sample_flow_forcing_schedule)
from .dataset import OD3MShardDataset, collate_od3m_batch, make_derangement_pair_indices
from .inference import canonical_controls, condition_with_controls
from .rig import pack_flat_frame, unpack_bone_mask, unpack_face_mask
from .train_vae import compute_latent_stats, encode_batch, guarded_step
from .vae import build_explicit_chunk_ids


@dataclass
class TrainingCFMConfig(CFMConfig):
    supported_controls: tuple[str, ...] = ()
    standardized_latents: bool = True
    flow_forcing: bool = False


class ConditionalDataset(OD3MShardDataset):
    """Add the same frozen per-tag tokens used by the serving engine to cached captions."""
    control_vectors = None

    def condition(self, row, tags):
        if self.control_vectors:
            tokens = condition_with_controls(row["cond_tokens"], tags, self.control_vectors)
            if tokens is not row["cond_tokens"]:
                row = dict(row, cond_tokens=tokens, cond_mask=torch.ones(len(tokens), dtype=torch.bool),
                           pooled_embedding=torch.nn.functional.normalize(tokens.float().mean(0), dim=0))
        return row

    def __getitem__(self, index):
        row = super().__getitem__(index)
        return self.condition(row, row["nmm_tags"])


@torch.no_grad()
def _committed_inputs(model, vae, b, z, chunk_ids, history, rollout):
    """Build t=1 prefix states, replacing rollout rows with detached model samples."""
    if z is not None:
        state = z.clone()
        supported = compute_c1_channel_mask(b["bone_mask"], b["face_mask"], history.shape, history.device,
                                            torch.bool, vae=vae, latent_dim=z.shape[-1])
    else:
        state = pack_flat_frame(b["root_xyz"], b["rot6d"], b["face_weights"])
        hips = (b["bone_mask"] & 1).bool()
        root_mask = torch.stack((hips, hips, hips & b["has_3d"][:, None]), dim=-1)
        supported = torch.cat((root_mask, unpack_bone_mask(b["bone_mask"]).repeat_interleave(6, -1),
                               unpack_face_mask(b["face_mask"])), dim=-1).bool()

    for row in rollout.nonzero().flatten().tolist():
        cache = HistoryKVCache(window_frames=model.config.window_frames)
        prefix_ids = chunk_ids[history[row]]
        for cid in prefix_ids.unique_consecutive().tolist():
            idx = (chunk_ids == cid) & history[row]
            sample, cache = model.sample_chunk_cached(
                b["cond_tokens"][row:row+1], int(idx.sum()), b["duration_frames"][row:row+1],
                cond_mask=b["cond_mask"][row:row+1] & b["caption_valid"][row],
                frame_offset=int(idx.nonzero()[0].item()), kv_cache=cache, num_steps=2)
            state[row, idx] = (sample.latents if z is not None else
                               pack_flat_frame(sample.root_xyz, sample.rot6d, sample.face_weights))[0]
    return state, supported & history[..., None]


@contextmanager
def _flow_forcing(model, vae, b, z, ids, enabled):
    valid = b["padding_mask"]
    if not enabled:
        yield None, valid
        return
    # Choose split points within each real clip, excluding right padding.
    last = torch.where(valid, torch.arange(len(ids), device=ids.device), 0).amax(1)
    schedules = [sample_flow_forcing_schedule(ids[:end + 1], 1) for end in last.tolist()]
    times = torch.ones_like(valid, dtype=torch.float32)
    supervised = valid.clone()
    for row, schedule in enumerate(schedules):
        n = schedule.t_frames.shape[1]
        times[row, :n] = schedule.t_frames[0]
        supervised[row, :n] &= schedule.loss_mask[0]
    history = valid & ~supervised
    if not history.any():
        yield times, supervised
        return
    rollout = torch.cat([s.use_rollout_history for s in schedules])
    committed, replace_mask = _committed_inputs(model, vae, b, z, ids, history, rollout)
    # compute_loss applies padding_mask to its reductions. Only attention needs
    # the larger mask and committed states, shared between true and foil passes.
    def with_history(module, args, kwargs):
        state = torch.where(replace_mask, committed, args[0])
        return (state, *args[1:]), dict(kwargs, padding_mask=valid)

    with model.register_forward_pre_hook(with_history, with_kwargs=True):
        yield times, supervised


def _loss(model, vae, b, *, fk_weight=0., duration_weight=0., pair_weight=0., teacher=False, flow_forcing=False):
    valid = b["padding_mask"]
    ids = build_explicit_chunk_ids(valid.shape[1], model.config.chunk_size, valid.device,
                                   first_chunk_frames=model.config.first_chunk_frames)
    z = vae.normalize(encode_batch(vae, b, chunk_ids=ids).mu) if model.config.mode == "euclidean_fk" else None
    indices = None
    if pair_weight and len(b["text"]) > 1:
        indices = make_derangement_pair_indices(len(b["text"]), texts=b["text"])
    with _flow_forcing(model, vae, b, z, ids, flow_forcing) as (times, supervised):
        return model.compute_loss(
            b["cond_tokens"], cond_mask=b["cond_mask"], padding_mask=supervised, t=times, chunk_ids=ids,
            duration_censor_type=b["duration_censor_code"], caption_valid=b["caption_valid"],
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
        tokens = val.condition(row, rec.meta.get("nmm_tags", []))["cond_tokens"]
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
        complete = b["caption_valid"] & (b["duration_censor_code"] == 0)
        duration_error += (duration - b["duration_frames"]).abs()[complete].sum().item()
        rows += complete.sum().item()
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
    metrics = dict(val_fm_loss=fm, val_duration_mae_frames=duration_error / rows if rows else None,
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
              duration_use_length_feature=False, first_chunk_frames=None, window_frames=None,
              latent_layout=None, flow_forcing=None, supported_controls=None):
    if eval_every < 1 or sample_steps < 1:
        raise ValueError("eval_every and sample_steps must be positive")
    torch.manual_seed(seed)
    device, out_dir = resolve_device(device), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    opts = dict(release_track=release_track, sign_language=sign_language, max_frames=max_frames,
                embedding_cache_path=embedding_cache_path, require_valid_caption=True)
    train = ConditionalDataset(shard_paths, split="train", **opts)
    val = ConditionalDataset(shard_paths, split="val", **opts)
    if pair_weight and min(batch_size, len(train)) < 2:
        raise ValueError("Pair loss needs at least two training clips per batch")
    loader = make_loader(train, batch_size, shuffle=True, workers=workers)
    val_loader = make_loader(val, batch_size, workers=workers)
    vae = load_vae(vae_dir, device)
    encoder = train.cache.metadata
    config = TrainingCFMConfig.from_dict(config.to_dict()) if config else TrainingCFMConfig()
    layout = latent_layout or (config.latent_layout if config.latent_layout == "6group" else vae.config.latent_layout)
    if layout != vae.config.latent_layout:
        raise ValueError("CFM latent_layout must match its VAE")
    dims = tuple(part.stop - part.start for part in vae.config.latent_slices.values())
    controls = canonical_controls(config.supported_controls if supported_controls is None else supported_controls)
    if controls:
        tag_encoder = CaptionEncoder(encoder["model_name"], encoder["backend"], device=device,
                                     max_text_len=encoder["max_text_len"], cond_dim=encoder["cond_dim"],
                                     dtype=encoder["encoder_dtype"])
        train.control_vectors = val.control_vectors = {tag: pooled for tag, (_, pooled) in
                                                       zip(controls, tag_encoder.encode(controls), strict=True)}
        del tag_encoder
    if first_chunk_frames is None:
        first_chunk_frames = config.first_chunk_frames or vae.config.first_chunk_frames
    if window_frames is None:
        window_frames = config.window_frames if config.window_frames is not None else vae.config.window_frames
    config = replace(config, mode=mode or config.mode, latent_dim=vae.config.latent_dim,
                     latent_layout=layout, supported_controls=controls, standardized_latents=True,
                     latent_part_dims=(*dims[:3], sum(dims[3:])),
                     latent_6group_dims=dims if layout == "6group" else config.latent_6group_dims,
                     flow_forcing=config.flow_forcing if flow_forcing is None else flow_forcing,
                     first_chunk_frames=first_chunk_frames, window_frames=window_frames,
                     cond_dim=encoder["cond_dim"], pair_embedding_dim=encoder["cond_dim"] if pair_weight else None,
                     duration_use_length_feature=config.duration_use_length_feature or bool(duration_use_length_feature))
    stats = compute_latent_stats(vae, make_loader(train, batch_size, workers=workers), device)
    vae = UnscalingVAEDecoderWrapper(vae, **stats).eval()
    model = PrecisionFlowHead(config).to(device)
    optimizer, schedule = optimizer_schedule(model.parameters(), lr, weight_decay, steps, warmup_steps)
    intervention = _intervention_rows(val)
    it, best = batches(loader), float("inf")
    skipped = 0
    for step in range(1, steps + 1):
        model.train()
        b = on_device(next(it), device)
        if pair_weight and len(b["text"]) == 1:
            b = on_device(next(it), device)  # Reshuffled next epoch; no singleton foil.
        optimizer.zero_grad(set_to_none=True)
        losses = _loss(model, vae, b, fk_weight=fk_loss_weight, duration_weight=duration_loss_weight,
                       pair_weight=pair_weight, flow_forcing=config.flow_forcing)
        lr_now = optimizer.param_groups[0]["lr"]
        norm, reason = guarded_step(losses["total"], model, optimizer, schedule, grad_clip_norm)
        skipped += int(reason is not None)
        metrics = json_metrics({"step": step, "grad_norm": norm, "lr": lr_now,
                                "skip_reason": reason, "skipped_nonfinite_batches": skipped,
                                **{k: v.item() for k, v in losses.items()}})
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
    parser.add_argument("--first-chunk-frames", type=int)
    parser.add_argument("--window-frames", type=int)
    parser.add_argument("--latent-layout", choices=("4group", "6group"))
    parser.add_argument("--flow-forcing", action="store_true", default=None)
    parser.add_argument("--supported-controls", nargs="*")
    parser.add_argument("--max-frames", type=int, default=300)
    parser.add_argument("--fk-loss-weight", type=float, default=0.5)
    parser.add_argument("--duration-loss-weight", type=float, default=0.25)
    parser.add_argument("--pair-weight", type=float, default=0.15)
    parser.add_argument("--sample-steps", type=int, default=8)
    parser.add_argument("--duration-use-length-feature", action="store_true")
    args = vars(parser.parse_args())
    path = args.pop("model_config")
    config = TrainingCFMConfig.from_dict(json.loads(path.read_text())) if path else None
    print(json.dumps(train_cfm(args.pop("shards"), config=config, **args)))


if __name__ == "__main__":
    main()
