"""Checkpoint, training and OD3M serialization shared by both stages and serving."""
from __future__ import annotations

import argparse
import json
import math
import os
from contextlib import nullcontext
from pathlib import Path
from tempfile import NamedTemporaryFile
from uuid import uuid4

import torch
from safetensors.torch import load_file, save_file
from torch.utils.data import DataLoader

from .cache_embeddings import DTYPES
from .cfm import ChunkFlowMatchingHead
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

    def predict_duration(self, cond_tokens, *args, **kwargs):
        with autocast(cond_tokens.device, self.precision):
            result = super().predict_duration(cond_tokens, *args, **kwargs)
        for key, value in vars(result).items():
            setattr(result, key, value.float())
        return result


def load_vae(directory, device):
    directory = Path(directory)
    config = MotionVAEConfig.from_dict(json.loads((directory / "vae_config.json").read_text()))
    model = MotionVAE(config)
    model.load_state_dict(load_file(directory / "model.safetensors"))
    return model.to(device).requires_grad_(False).eval()


class UnscalingVAEDecoderWrapper(torch.nn.Module):
    """CFM state is standardized. Apply the inverse transform exactly once at decode."""
    def __init__(self, vae, latent_mean, latent_std):
        super().__init__()
        if (latent_mean.shape != (vae.config.latent_dim,) or latent_std.shape != latent_mean.shape
                or not torch.isfinite(latent_mean).all() or not torch.isfinite(latent_std).all()
                or not (latent_std > 0).all()):
            raise ValueError("Invalid VAE latent statistics")
        self.vae, self.config = vae, vae.config
        self.register_buffer("latent_mean", latent_mean)
        self.register_buffer("latent_std", latent_std)

    def normalize(self, z):
        return (z.float() - self.latent_mean) / self.latent_std

    def decode(self, z, **kwargs):
        return self.vae.decode(z.float() * self.latent_std + self.latent_mean, **kwargs)

    def encode(self, *args, **kwargs):
        # Intervention metrics re-encode both motions in the original frozen VAE space.
        return self.vae.encode(*args, **kwargs)


def make_loader(dataset, batch_size, *, shuffle=False, workers=0):
    if len(dataset) == 0:
        raise ValueError(f"Empty {dataset.split} split")
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=workers,
                      persistent_workers=workers > 0, collate_fn=collate_od3m_batch)


def batches(loader):
    while True:
        yield from loader


def on_device(batch, device):
    batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
    if "cond_tokens" in batch:
        # State priors, teacher geometry and reductions use FP32; cache storage is 16-bit.
        batch["cond_tokens"] = batch["cond_tokens"].float()
    return batch


def optimizer_schedule(parameters, lr, weight_decay, steps, warmup_steps):
    if steps < 1 or warmup_steps < 0:
        raise ValueError("steps must be positive and warmup_steps nonnegative")
    optimizer = torch.optim.AdamW(parameters, lr=lr, weight_decay=weight_decay)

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


def save_checkpoint(directory, model, stage, metrics, *, stats=None, encoder=None):
    directory.mkdir(parents=True, exist_ok=True)
    files = {f"{stage}_config.json": model.config.to_dict(), "metrics.json": json_metrics(metrics)}
    if encoder is not None:
        files["text_encoder.json"] = encoder
    tensors = {"model.safetensors": model.state_dict()}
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


def motion_frames(root, rotations, face, *, contact_word=None, bone_mask=None, face_mask=None):
    """Project predicted columns in FP64, using identity for ill-conditioned bones."""
    from opendeaf_pose import motion_v3 as wire

    if bone_mask is None:
        raw = rotations.detach().cpu().double()
        matrix = rot6d_to_matrix(raw)
        identity = torch.eye(3, device=raw.device, dtype=raw.dtype)
        good = torch.isfinite(matrix).all(dim=-1).all(dim=-1) & (
            ((matrix.transpose(-1, -2) @ matrix) - identity).abs().amax(dim=(-1, -2)) < 1e-6)
        rotations = matrix_to_rot6d(torch.where(good[..., None, None], matrix, identity)).float()
        root = torch.nan_to_num(root.float())
        face = torch.nan_to_num(face.float()).clamp(0, 1)
    n = len(root)
    contacts = contact_word.tolist() if contact_word is not None else [0] * n
    bones = bone_mask.tolist() if bone_mask is not None else [wire.BONE_MASK] * n
    faces = face_mask.tolist() if face_mask is not None else [wire.FACE_MASK] * n
    return [wire.MotionFrame(tuple(r), tuple(map(tuple, rot)), tuple(f), c, b, m)
            for r, rot, f, c, b, m in zip(root.tolist(), rotations.tolist(), face.tolist(),
                                          contacts, bones, faces, strict=True)]


def export_sample(path, frames):
    from opendeaf_pose import motion_v3 as wire

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(wire.pack_chunk(wire.MotionChunk(uuid4(), 0, 0, True, tuple(frames))))


def trainer_parser(stage):
    parser = argparse.ArgumentParser(description=f"Train OpenSign {stage} from OD3M shards")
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
