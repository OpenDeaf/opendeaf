"""Checkpoint, training and OD3M serialization shared by both stages and serving."""
from __future__ import annotations

import argparse
import json
import math
import os
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from tempfile import NamedTemporaryFile
from uuid import uuid4

import torch
from safetensors import SafetensorError
from safetensors.torch import load_file, save_file
from torch.utils.data import DataLoader

from .cache_embeddings import DTYPES
from .cfm import CFMConfig, ChunkFlowMatchingHead
from .dataset import collate_od3m_batch
from .rig import matrix_to_rot6d, rot6d_to_matrix
from .vae import MotionVAE, MotionVAEConfig

CFG_SCALES = (1.6, 3.2, 3.2, 2.2)


def autocast(device, dtype="bfloat16"):
    precision = DTYPES[dtype]
    if device.type == "cuda" and precision != torch.float32:
        return torch.amp.autocast("cuda", dtype=precision)
    return nullcontext()


class PrecisionFlowHead(ChunkFlowMatchingHead):
    """Autocast neural layers only, leaving SO(3) integration and physical losses in FP32."""
    precision = "bfloat16"

    def forward(self, x_t, *args, **kwargs):
        with autocast(x_t.device, self.precision):
            return super().forward(x_t, *args, **kwargs).float()

    def _run_chunk_with_cache(self, x_chunk, *args, **kwargs):
        with autocast(x_chunk.device, self.precision):
            vel, new_kvs, cur_pos, cur_valid = super()._run_chunk_with_cache(x_chunk, *args, **kwargs)
        return vel.float(), new_kvs, cur_pos, cur_valid

    def predict_duration(self, cond_tokens, *args, **kwargs):
        with autocast(cond_tokens.device, self.precision):
            result = super().predict_duration(cond_tokens, *args, **kwargs)
        for key, value in vars(result).items():
            setattr(result, key, value.float())
        return result


def resolve_checkpoint_dir(path):
    """Directory containing the config and statistics for a checkpoint."""
    path = Path(path)
    if path.is_dir():
        return path
    if path.suffix != ".safetensors":
        raise ValueError(f"Expected a checkpoint directory or .safetensors file: {path}")
    if not path.is_file():
        raise FileNotFoundError(path)
    return path.parent


def load_safetensors_checkpoint(path, device="cpu"):
    """Load the state dict, respecting the actual filename for direct paths."""
    path = Path(path)
    directory = resolve_checkpoint_dir(path)
    return load_file(str(directory / "model.safetensors" if path.is_dir() else path), device=str(device))


def load_vae(directory, device):
    path = directory
    directory = resolve_checkpoint_dir(path)
    config = MotionVAEConfig.from_dict(json.loads((directory / "vae_config.json").read_text()))
    model = MotionVAE(config)
    model.load_state_dict(load_safetensors_checkpoint(path))
    return model.to(device).requires_grad_(False).eval()


def _validate_latent_stats(mean, std, width):
    for name, value in (("latent_mean", mean), ("latent_std", std)):
        if (not isinstance(value, torch.Tensor) or not value.is_floating_point()
                or value.shape != (width,) or not torch.isfinite(value.float()).all()):
            raise ValueError(f"Invalid latent_stats: {name} must be a finite floating vector of width {width}")
    if not (std.float() > 0).all():
        raise ValueError("Invalid latent_stats: latent_std must be positive")


class UnscalingVAEDecoderWrapper(torch.nn.Module):
    """CFM state is standardized. Apply the inverse transform exactly once at decode."""
    def __init__(self, vae, latent_mean, latent_std):
        super().__init__()
        _validate_latent_stats(latent_mean, latent_std, vae.config.latent_dim)
        self.vae, self.config = vae, vae.config
        self.register_buffer("latent_mean", latent_mean.float())
        self.register_buffer("latent_std", latent_std.float())

    def normalize(self, z):
        return (z.float() - self.latent_mean) / self.latent_std

    def decode(self, z, **kwargs):
        return self.vae.decode(z.float() * self.latent_std + self.latent_mean, **kwargs)

    def encode(self, *args, **kwargs):
        # Intervention metrics re-encode both motions in the original frozen VAE space.
        dev = args[0].device if args and isinstance(args[0], torch.Tensor) else self.latent_mean.device
        with autocast(dev, "bfloat16"):
            return self.vae.encode(*args, **kwargs)


def load_cfm(path, device, *, vae=None, dtype="bfloat16"):
    """Return (frozen flow head, decoder or None). C1 defaults to standardized latents.

    An unstandardized C1 fixture must set standardized_latents=false in cfm_config.json.
    Statistics belong to the flow checkpoint, independent of the Stage 1 VAE checkpoint.
    """
    directory = resolve_checkpoint_dir(path)
    config_data = json.loads((directory / "cfm_config.json").read_text())
    stats_path = directory / "latent_stats.safetensors"
    standardized = config_data.pop("standardized_latents", None)
    if standardized is not None and type(standardized) is not bool:
        raise ValueError("standardized_latents must be a boolean")
    config = CFMConfig.from_dict(config_data)
    if config.mode == "euclidean_fk" and vae is not None and config.latent_dim != vae.config.latent_dim:
        raise ValueError("VAE and CFM latent dimensions differ")
    if standardized is None:
        standardized = config.mode == "euclidean_fk" or stats_path.is_file()
    if standardized:
        if not stats_path.is_file():
            raise ValueError(f"Standardized CFM checkpoint requires {stats_path}")
        try:
            stats = load_file(str(stats_path))
        except (OSError, SafetensorError) as exc:
            raise ValueError(f"Unreadable latent_stats: {stats_path}") from exc
        mean, std = stats.get("latent_mean"), stats.get("latent_std")
        _validate_latent_stats(mean, std, config.latent_dim)
        if vae is not None:
            vae = UnscalingVAEDecoderWrapper(vae, mean, std).to(device).eval()
    head = PrecisionFlowHead(config)
    head.precision = dtype if torch.device(device).type == "cuda" else "float32"
    head.load_state_dict(load_safetensors_checkpoint(path))
    return head.to(device).requires_grad_(False).eval(), vae


def make_loader(dataset, batch_size, *, shuffle=False, workers=0, pin_memory=False):
    if len(dataset) == 0:
        raise ValueError(f"Empty {dataset.split} split")
    kwargs = {"prefetch_factor": 4} if workers > 0 else {}
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=workers,
                      persistent_workers=workers > 0, pin_memory=pin_memory,
                      collate_fn=collate_od3m_batch, **kwargs)


def batches(loader):
    while True:
        yield from loader


def on_device(batch, device):
    nb = torch.device(device).type == "cuda"
    batch = {k: v.to(device, non_blocking=nb) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
    if "cond_tokens" in batch:
        # State priors, teacher geometry and reductions use FP32 regardless of cache dtype.
        batch["cond_tokens"] = batch["cond_tokens"].float()
    return batch


def optimizer_schedule(parameters, lr, weight_decay, steps, warmup_steps):
    if steps < 1 or warmup_steps < 0:
        raise ValueError("steps must be positive and warmup_steps nonnegative")
    params = list(parameters)
    use_fused = bool(params) and all(p.is_cuda for p in params)
    try:
        optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay, fused=use_fused)
    except (TypeError, RuntimeError):
        optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)

    def factor(step):
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        progress = (step - warmup_steps) / max(steps - warmup_steps, 1)
        return 0.5 * (1 + math.cos(math.pi * min(1., progress)))

    return optimizer, torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


def json_metrics(metrics):
    return {k: None if isinstance(v, float) and not math.isfinite(v) else v for k, v in metrics.items()}


def log_step(directory, metrics):
    with (directory / "train_metrics.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(json_metrics(metrics), allow_nan=False) + "\n")


def _clean_state_dict(model):
    raw = getattr(model, "_orig_mod", model)
    return {k.replace("._orig_mod.", ".").removeprefix("_orig_mod."): v for k, v in raw.state_dict().items()}


def save_checkpoint(directory, model, stage, metrics, *, stats=None, encoder=None):
    directory.mkdir(parents=True, exist_ok=True)
    raw = getattr(model, "_orig_mod", model)
    files = {f"{stage}_config.json": raw.config.to_dict(), "metrics.json": json_metrics(metrics)}
    if encoder is not None:
        files["text_encoder.json"] = encoder
    tensors = {"model.safetensors": _clean_state_dict(model)}
    if stats is not None:
        tensors["latent_stats.safetensors"] = stats
    for name, payload in {**tensors, **files}.items():
        with NamedTemporaryFile(dir=directory, delete=False) as f:
            temp = Path(f.name)
        try:
            if name in tensors:
                save_file({k: t.detach().cpu().contiguous() for k, t in payload.items()}, str(temp))
            else:
                temp.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
            os.replace(temp, directory / name)
        finally:
            temp.unlink(missing_ok=True)


def _observed_channels(word, shape, count, device, name):
    if word is None:
        return torch.ones((*shape, count), device=device, dtype=torch.bool)
    try:
        word = torch.as_tensor(word, device=device)
    except (ValueError, OverflowError, RuntimeError) as exc:
        raise ValueError(f"Invalid or reserved bits in {name}") from exc
    if word.shape != shape or word.is_floating_point() or word.is_complex() or word.dtype == torch.bool:
        raise ValueError(f"{name} must contain one integer word per frame")
    word = word.to(torch.int64)
    if (word & ~((1 << count) - 1)).any():
        raise ValueError(f"Reserved bits in {name}")
    return (word[..., None] & (1 << torch.arange(count, device=device))) != 0


def sanitize_motion_tensors(root_xyz, rot6d, face_weights, *, bone_mask=None, face_mask=None):
    """Sanitize [...,3], [...,55,6], [...,52] and return tensors plus packed masks and frame validity."""
    shape, device = root_xyz.shape[:-1], root_xyz.device
    if (root_xyz.shape != (*shape, 3) or rot6d.shape != (*shape, 55, 6)
            or face_weights.shape != (*shape, 52)):
        raise ValueError("Incompatible OD3M root, rotation or face tensor shape")
    bones = _observed_channels(bone_mask, shape, 55, device, "bone_mask")
    faces = _observed_channels(face_mask, shape, 52, device, "face_mask")
    valid_root = ((root_xyz >= -10.) & (root_xyz <= 10.)).all(-1)
    root = torch.where(valid_root[..., None], root_xyz, 0.).float()
    bones[..., 0] &= valid_root
    bones &= torch.isfinite(rot6d).all(-1)
    faces &= torch.isfinite(face_weights)
    identity = rot6d.new_tensor((1., 0., 0., 0., 1., 0.))
    rot = torch.where(bones[..., None], rot6d, identity)
    face = torch.where(faces, face_weights, 0.).clamp(0., 1.).float()
    return dict(root_xyz=root, rot6d=rot, face_weights=face, padding_mask=valid_root,
                bone_mask=(bones.long() << torch.arange(55, device=device)).sum(-1),
                face_mask=(faces.long() << torch.arange(52, device=device)).sum(-1))


def frames_to_tensors(frames):
    """Convert unpacked OD3M frames to a sanitized, unpadded dataset motion sample."""
    motion = sanitize_motion_tensors(
        torch.tensor([f.root for f in frames], dtype=torch.float32),
        torch.tensor([f.rotations for f in frames], dtype=torch.float32),
        torch.tensor([f.face for f in frames], dtype=torch.float32),
        bone_mask=[f.bone_mask for f in frames],
        face_mask=[f.face_mask for f in frames],
    )
    motion["contact_word"] = torch.tensor([f.contact_word for f in frames], dtype=torch.int64)
    return motion


def unpack_training_frames(raw):
    """Keep strict wire validation, recovering only nonfinite measurements for mask-aware training."""
    from opendeaf_pose import motion_v3 as wire

    try:
        return wire.unpack_chunk(raw).frames
    except ValueError:
        if len(raw) < wire.HEADER.size or (len(raw) - wire.HEADER.size) % wire.FRAME_SIZE:
            raise
        repaired = bytearray(raw)
        invalid_roots = {}
        for i, offset in enumerate(range(wire.HEADER.size, len(raw), wire.FRAME_SIZE)):
            root = wire.ROOT.unpack_from(raw, offset)
            if not all(map(math.isfinite, root)):
                invalid_roots[i] = root
                wire.ROOT.pack_into(repaired, offset, 0., 0., 0.)
            bones, faces = wire.MASKS.unpack_from(raw, offset + 784)
            for j in range(wire.BONE_COUNT):
                start = offset + wire.ROOT.size + wire.ROTATION.size * j
                if not all(map(math.isfinite, wire.ROTATION.unpack_from(raw, start))):
                    wire.ROTATION.pack_into(repaired, start, *wire.IDENTITY)
                    bones &= ~(1 << j)
            weights = list(wire.FACE.unpack_from(raw, offset + 672))
            for j, weight in enumerate(weights):
                if not math.isfinite(weight):
                    weights[j] = 0.
                    faces &= ~(1 << j)
            wire.FACE.pack_into(repaired, offset + 672, *weights)
            wire.MASKS.pack_into(repaired, offset + 784, bones, faces)
        frames = list(wire.unpack_chunk(repaired).frames)
        # Preserve the invalidity signal until frames_to_tensors builds padding_mask.
        for i, root in invalid_roots.items():
            frames[i] = replace(frames[i], root=root)
        return frames


def motion_frames(root, rotations, face, *, contact_word=None, bone_mask=None, face_mask=None):
    """Sanitize every frame, then project output rotation columns in FP64 for the wire."""
    from opendeaf_pose import motion_v3 as wire

    values = sanitize_motion_tensors(root, rotations, face, bone_mask=bone_mask, face_mask=face_mask)
    matrix = rot6d_to_matrix(values["rot6d"].detach().cpu().double())
    identity = torch.eye(3, dtype=matrix.dtype)
    good = ((matrix.transpose(-1, -2) @ matrix) - identity).abs().amax(dim=(-1, -2)) < 1e-6
    rotations = matrix_to_rot6d(torch.where(good[..., None, None], matrix, identity)).float()
    root, face = values["root_xyz"], values["face_weights"]
    contacts = contact_word.tolist() if contact_word is not None else [0] * len(root)
    bones = values["bone_mask"].cpu() & ((good.long() << torch.arange(55)).sum(-1))
    faces = values["face_mask"]
    return [wire.MotionFrame(tuple(r), tuple(map(tuple, rot)), tuple(f), c, b, m)
            for r, rot, f, c, b, m in zip(root.tolist(), rotations.tolist(), face.tolist(),
                                          contacts, bones.tolist(), faces.tolist(), strict=True)]


def export_sample(path, frames):
    from opendeaf_pose import motion_v3 as wire

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(wire.pack_chunk(wire.MotionChunk(uuid4(), 0, 0, True, tuple(frames))))


def trainer_parser(stage):
    parser = argparse.ArgumentParser(description=f"Train OpenDeaf Motion {stage} from OD3M shards")
    parser.add_argument("--shards", nargs="+", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--steps", "--max-steps", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=3e-4 if stage == "vae" else 2e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-steps", type=int, default=100)
    parser.add_argument("--grad-clip-norm", type=float, default=1.)
    parser.add_argument("--eval-every", type=int, default=100)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--release-track")
    parser.add_argument("--sign-language")
    parser.add_argument("--model-config", type=Path, help="JSON configuration for the model architecture")
    return parser
