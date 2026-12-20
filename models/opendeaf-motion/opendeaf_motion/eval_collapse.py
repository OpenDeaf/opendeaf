"""Fixed-history caption intervention for OpenDeaf Motion C1 and C2 checkpoints.

Call evaluate_caption_intervention on a held-out batch with cached caption tokens,
teacher flow states, velocities and ground-truth motion. For the published metric
supply the dataset's frozen motion encoder via embed_motion (Hong & Košecká,
arXiv:2606.01643v2, Eqs. 4–8). The default uses OpenDeaf Motion's continuous motion latents.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from collections.abc import Callable

import torch
import torch.nn.functional as F

from ._pipeline import load_cfm, load_vae
from .cfm import CFMConfig, CFMSampleOutput, ChunkFlowMatchingHead, _caption_mask
from .rig import (
    BODY_BONE_INDICES, LEFT_HAND_BONE_INDICES, RIGHT_HAND_BONE_INDICES, LEFT_HAND_IDX,
    RIGHT_HAND_IDX, compute_all_fingertips, forward_kinematics, matrix_to_rot6d, rot6d_to_matrix,
)
from .vae import MotionVAE, MotionVAEConfig


def load_evaluation_models(cfm, vae=None, device="cpu"):
    """Load exported model directories/files and historical tensor-only PyTorch checkpoints."""
    if isinstance(vae, (str, Path)):
        path = Path(vae)
        if path.is_file() and path.suffix in {".pt", ".pth"}:
            data = torch.load(path, map_location=device, weights_only=True)
            vae = MotionVAE(MotionVAEConfig.from_dict(data["config"])).to(device)
            vae.load_state_dict(data["state_dict"])
            vae.requires_grad_(False).eval()
        else:
            vae = load_vae(path, device)
    if isinstance(cfm, (str, Path)):
        path = Path(cfm)
        if path.is_file() and path.suffix in {".pt", ".pth"}:
            data = torch.load(path, map_location=device, weights_only=True)
            cfm = ChunkFlowMatchingHead(CFMConfig.from_dict(data["config"])).to(device)
            cfm.load_state_dict(data["state_dict"])
            cfm.requires_grad_(False).eval()
        else:
            return load_cfm(path, device, vae=vae)
    return cfm, vae


def _derange_groups(groups: torch.Tensor, rng: torch.Generator) -> torch.Tensor:
    """Seeded cycle on each group, preserving length with no fixed points."""
    groups = groups.cpu()
    result = torch.empty(groups.numel(), dtype=torch.long)
    for group in groups.unique():
        rows = (groups == group).nonzero().flatten()
        if rows.numel() < 2:
            raise ValueError("Each caption length needs at least two distinct examples")
        order = rows[torch.randperm(len(rows), generator=rng)]
        result[order] = order.roll(1)
    return result


def target_faithfulness_ratio(
    generated: torch.Tensor, target: torch.Tensor, shuffled_indices: torch.Tensor,
) -> torch.Tensor:
    """Mean paired embedding distance divided by mean mismatched GT distance."""
    if generated.shape != target.shape or generated.ndim != 2:
        raise ValueError("Expected matching [batch, embedding] motion features")
    indices = shuffled_indices.to(device=target.device)
    rows = torch.arange(len(target), device=target.device)
    if (indices.dtype != torch.long or not torch.equal(indices.sort().values, rows)
            or torch.any(indices == rows)):
        raise ValueError("Expected a GT permutation with no fixed points")
    def distance(a, b):
        return torch.linalg.vector_norm(a.float() - b.float(), dim=-1).mean()

    denominator = distance(generated, target[indices])
    return distance(generated, target) / denominator.masked_fill(denominator == 0, float("nan"))


def _geometry(sample: CFMSampleOutput):
    pos, rot = forward_kinematics(sample.root_xyz.float(), sample.rot6d.float(), True)
    left, right = compute_all_fingertips(pos, rot)
    body = pos[..., BODY_BONE_INDICES, :] - pos[..., :1, :]
    lh = torch.cat((pos[..., LEFT_HAND_BONE_INDICES, :], left), dim=-2) - pos[..., LEFT_HAND_IDX, None, :]
    rh = torch.cat((pos[..., RIGHT_HAND_BONE_INDICES, :], right), dim=-2) - pos[..., RIGHT_HAND_IDX, None, :]
    return body, torch.cat((lh, rh), dim=-2)


@torch.no_grad()
def evaluate_caption_intervention(
    model: ChunkFlowMatchingHead | str | Path, *, state_t: torch.Tensor, t: torch.Tensor,
    cond_tokens: torch.Tensor, target_velocity: torch.Tensor, target_motion: CFMSampleOutput,
    cond_mask: torch.Tensor | None = None, foil_indices: torch.Tensor | None = None,
    padding_mask: torch.Tensor | None = None, discourse_state: torch.Tensor | None = None,
    anchor_latents: torch.Tensor | None = None, anchor_mask: torch.Tensor | None = None,
    vae: MotionVAE | str | Path | None = None, embed_motion: Callable[[CFMSampleOutput], torch.Tensor] | None = None,
    minimal_pair_targets: dict[str, torch.Tensor] | None = None,
    observed_channels: torch.Tensor | None = None,
    require_equal_length: bool = True,
    num_steps: int = 8, seed: int = 0, velocity_std: float = 1.0, faithfulness_threshold: float = 0.90,
) -> dict[str, float | bool]:
    """Swap only the caption. Report fixed-state diagnostics and rollout faithfulness.

    Supply distinct captions in equal-token-length groups or curated foil indices.
    require_equal_length=False explicitly permits unmatched-length curated foils.
    mean_l2_separation compares true and foil motion embeddings at identical noise.
    nll_shift is foil minus true Gaussian velocity NLL per observed coordinate at
    the supplied fixed standard deviation. It is a flow-regression diagnostic.
    Faithfulness compares the true-caption rollout with paired and deranged ground
    truth in the same frozen motion space. The default 0.90 gate comes from
    the OpenDeaf Motion sprint spec and can be replaced with a per-dataset threshold.

    Curated minimal_pair_targets may select one "locus" (left/right wrist 0/1),
    "nmm" (ARKit 0..51), or "tip" (left then right, thumb to little, 0..9) per
    row. Use -1 for other rows. Each delta is the mean of clip-wise peak shifts.
    """
    if velocity_std <= 0:
        raise ValueError("velocity_std must be positive")
    device = state_t.device
    model, vae = load_evaluation_models(model, vae, device)
    batch, frames = state_t.shape[:2]
    duration = target_motion.duration_frames.to(device)
    valid = _caption_mask(cond_tokens, cond_mask)
    lengths = valid.sum(-1)
    if duration.shape != (batch,) or (duration <= 0).any() or (lengths == 0).any():
        raise ValueError("Expected a positive duration and nonempty caption for each clip")
    rng = torch.Generator().manual_seed(seed)
    foil = (_derange_groups(lengths, rng) if foil_indices is None else foil_indices).to(device)
    rows = torch.arange(batch, device=device)
    if (foil.dtype != torch.long or not torch.equal(foil.sort().values, rows)
            or (foil == rows).any() or (require_equal_length and not torch.equal(lengths, lengths[foil]))):
        raise ValueError("Foils must derange the batch and preserve caption length")
    if any(torch.equal(cond_tokens[i][valid[i]], cond_tokens[j][valid[j]]) for i, j in enumerate(foil.tolist())):
        raise ValueError("Foils must contain a different caption")
    shuffled_gt = _derange_groups(torch.zeros(batch), rng).to(device)
    observed = (torch.arange(frames, device=device) < duration[:, None]) if padding_mask is None else padding_mask.bool()
    if observed.shape != (batch, frames) or not observed.any(1).all():
        raise ValueError("Each clip needs an observed velocity frame")
    history = dict(discourse_state=discourse_state, anchor_latents=anchor_latents, anchor_mask=anchor_mask)
    empty = torch.zeros_like(valid)

    def velocity(tokens, mask):
        return model(state_t, t, tokens, duration, cond_mask=mask, padding_mask=observed, **history).float()

    # Generation can end before the padded teacher batch or after a short
    # teacher history. Crop anchors or extend them with unobserved frames.
    rollout_frames = int(duration.max().ceil().item())
    rollout_history = dict(history)
    for key in ("anchor_latents", "anchor_mask"):
        value = history[key]
        if value is not None:
            cropped = value[:, :rollout_frames]
            missing = rollout_frames - cropped.shape[1]
            rollout_history[key] = torch.cat((cropped, value.new_zeros(batch, missing, *value.shape[2:])), dim=1)

    def rollout(tokens, mask, noise_seed=seed):
        return model.sample(tokens, duration_frames=duration, cond_mask=mask, vae=vae, num_steps=num_steps,
                            generator=torch.Generator(device=device).manual_seed(noise_seed), **rollout_history)

    def encode(sample):
        if embed_motion is not None:
            return embed_motion(sample)
        if vae is not None and sample.rot6d is not None:
            # Apply the same frozen encoder to generated and reference *motion*,
            # including C1 where the sampled latent and re-encoded pose can differ.
            mask = torch.arange(sample.root_xyz.shape[1], device=device) < duration[:, None]
            rot_canon = matrix_to_rot6d(rot6d_to_matrix(sample.rot6d.float())).to(sample.rot6d.dtype)
            z = vae.encode(sample.root_xyz, rot_canon, sample.face_weights, padding_mask=mask,
                           sample_posterior=False).mu
        elif sample.latents is not None:
            z = sample.latents
        else:
            raise ValueError("Pose-space faithfulness requires a frozen motion encoder or VAE")
        # Time-normalize each unpadded trajectory before comparing representations.
        features = []
        for row, length in zip(z.float(), duration.ceil().long().tolist()):
            if length > len(row):
                raise ValueError("Duration exceeds available motion frames")
            resized = F.interpolate(row[:length].T[None], size=100, mode="linear", align_corners=False)
            features.append(resized.flatten())
        return torch.stack(features)

    roots = [model]
    if vae is not None:
        roots.append(vae)
    if isinstance(embed_motion, torch.nn.Module):
        roots.append(embed_motion)
    modes = {module: module.training for root in roots for module in root.modules()}
    try:
        for root in roots:
            root.eval()
        a, b = velocity(cond_tokens, valid), velocity(cond_tokens[foil], valid[foil])
        if a.shape != target_velocity.shape:
            raise ValueError("target_velocity must match the model's velocity shape")
        def mse_per_clip(delta):
            if observed_channels is not None:
                ch_mask = observed_channels.to(device=delta.device, dtype=delta.dtype) * observed.unsqueeze(-1).to(delta.dtype)
                denom = ch_mask.sum(dim=(1, 2)).clamp_min(1.0)
                return (delta.square() * ch_mask).sum(dim=(1, 2)) / denom
            return (delta.square().mean(-1) * observed).sum(1) / observed.sum(1)

        true_error = mse_per_clip(a - target_velocity)
        foil_error = mse_per_clip(b - target_velocity)
        true_motion = rollout(cond_tokens, valid)
        foil_motion = rollout(cond_tokens[foil], valid[foil])
        true_embedding = encode(true_motion)
        ratio = target_faithfulness_ratio(true_embedding, encode(target_motion), shuffled_gt)
        separation = (true_embedding - encode(foil_motion)).float().norm(dim=-1).mean()
        metrics = {
            "mean_l2_separation": separation.item(),
            "velocity_shift_rms": mse_per_clip(a - b).mean().sqrt().item(),
            "nll_shift": ((foil_error - true_error).mean() / (2 * velocity_std ** 2)).item(),
            "velocity_win_rate": (foil_error > true_error).float().mean().item(),
            "null_max_abs_diff": (velocity(cond_tokens, empty) - velocity(cond_tokens[foil], empty)).abs().max().item(),
            "target_faithfulness_ratio": ratio.item(),
            "passes_faithfulness_gate": ratio.item() < faithfulness_threshold,
        }
        if true_motion.rot6d is not None and target_motion.rot6d is not None:
            def distance(a, b):
                distances = torch.linalg.vector_norm(a - b, dim=-1).mean(-1)
                mask = torch.arange(distances.shape[1], device=device) < duration[:, None]
                return distances[mask].mean()

            true = _geometry(true_motion)
            swapped = _geometry(foil_motion)
            null = _geometry(rollout(cond_tokens, empty))
            resampled = _geometry(rollout(cond_tokens, valid, seed + 1))
            gt = tuple(p[:, :true[0].shape[1]] for p in _geometry(target_motion))
            body_swap, hand_swap = [distance(x, y) for x, y in zip(true, swapped)]
            if minimal_pair_targets:
                valid_frames = torch.arange(true[0].shape[1], device=device) < duration[:, None]
                hand_tips = [15, 16, 17, 18, 19, 35, 36, 37, 38, 39]
                deltas = {
                    # Full 3D Euclidean locus displacement (X, Y, Z) so vertical forehead/chin/chest
                    # and depth contrasts are faithfully measured (fixes prior X-axis-only blind spot).
                    "locus": (true[0] - swapped[0])[..., [LEFT_HAND_IDX, RIGHT_HAND_IDX], :].norm(dim=-1) * 1000,
                    "tip": (true[1] - swapped[1])[..., hand_tips, :].norm(dim=-1) * 1000,
                    "nmm": (true_motion.face_weights - foil_motion.face_weights).abs(),
                }
                metric_names = {"locus": "locus_delta_mm", "tip": "tip_delta_mm", "nmm": "nmm_delta"}
                annotated = torch.zeros_like(rows, dtype=torch.bool)
                for name, indices in minimal_pair_targets.items():
                    if name not in deltas:
                        raise ValueError(f"Unknown minimal pair target {name!r}")
                    values = deltas[name]
                    indices = indices.to(device)
                    if (indices.shape != (batch,) or indices.dtype != torch.long
                            or ((indices < -1) | (indices >= values.shape[-1])).any()):
                        raise ValueError(f"Invalid per-clip {name} channel indices")
                    selected = indices >= 0
                    if selected.any():
                        shifts = values[rows, :, indices.clamp_min(0)].masked_fill(~valid_frames, 0)
                        metrics[metric_names[name]] = shifts[selected].amax(1).mean().item()
                        annotated |= selected
                if annotated.any():
                    metrics["minimal_pair_win_rate"] = (foil_error > true_error)[annotated].float().mean().item()
            def mpjpe(x, y):
                return distance(torch.cat(x, dim=-2), torch.cat(y, dim=-2))
            def quotient(a, b):
                return (a / b.masked_fill(b == 0, float("nan"))).item()
            metrics.update(
                body_swap_mm=(body_swap * 1000).item(), hand_swap_mm=(hand_swap * 1000).item(),
                null_caption_gap=quotient(mpjpe(true, gt), mpjpe(null, gt)),
                caption_dominance_ratio=quotient(mpjpe(true, swapped), mpjpe(true, resampled)),
            )
        elif minimal_pair_targets:
            raise ValueError("Targeted minimal-pair metrics require decoded geometry")
        return metrics
    finally:
        for module, training in modes.items():
            module.training = training


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate fixed-history caption intervention on a held-out batch.")
    parser.add_argument("--cfm", required=True, help="Export directory, .safetensors file, or tensor-only .pt checkpoint")
    parser.add_argument("--vae", help="Frozen VAE directory or weights file for pose-space metrics")
    parser.add_argument("--batch", required=True, help="Tensor dictionary of evaluator inputs; target_motion is a "
                        "dictionary of CFMSampleOutput fields, including duration_frames")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    model, vae = load_evaluation_models(args.cfm, args.vae, args.device)
    batch = torch.load(args.batch, map_location=args.device, weights_only=True)
    batch["target_motion"] = CFMSampleOutput(**batch["target_motion"])
    metrics = evaluate_caption_intervention(model, **batch, vae=vae, num_steps=args.steps, seed=args.seed)
    print(json.dumps({k: v if math.isfinite(v) else None for k, v in metrics.items()}, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
