"""Live caption-to-OD3M inference for exported Stage 1 and Stage 2 checkpoints."""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import TYPE_CHECKING, Any
from uuid import UUID, uuid4

import torch
from safetensors.torch import load_file

from ._pipeline import CFG_SCALES, PrecisionFlowHead, UnscalingVAEDecoderWrapper, load_vae, motion_frames
from .cache_embeddings import DTYPES, CaptionEncoder, resolve_device
from .cfm import CFMConfig
from .dataset import conditioning_prompt

if TYPE_CHECKING:
    from opendeaf_pose.motion_v3 import MotionFrame


class OpenSignV3Engine:
    def __init__(self, vae, cfm, encoder, device, dtype):
        self.vae, self.cfm, self.encoder = vae, cfm, encoder
        self.device, self.dtype = device, dtype

    @classmethod
    def from_checkpoints(cls, vae_dir: str | Path, cfm_dir: str | Path, *,
                         text_encoder_model: str | None = None, text_encoder_backend: str = "auto",
                         device: str = "auto", dtype: str = "bfloat16") -> OpenSignV3Engine:
        device = resolve_device(device)
        if dtype not in DTYPES:
            raise ValueError(f"Unsupported dtype {dtype}")
        cfm_dir = Path(cfm_dir)
        vae = load_vae(vae_dir, device)
        config = CFMConfig.from_dict(json.loads((cfm_dir / "cfm_config.json").read_text()))
        if config.mode == "euclidean_fk" and config.latent_dim != vae.config.latent_dim:
            raise ValueError("VAE and CFM latent dimensions differ")
        head = PrecisionFlowHead(config)
        head.precision = dtype if device.type == "cuda" else "float32"
        head.load_state_dict(load_file(cfm_dir / "model.safetensors"))
        head.to(device).requires_grad_(False).eval()
        stats_path = cfm_dir / "latent_stats.safetensors"
        if stats_path.is_file():
            stats = load_file(stats_path)
            vae = UnscalingVAEDecoderWrapper(vae, stats["latent_mean"].to(device),
                                             stats["latent_std"].to(device)).eval()
        meta_path = cfm_dir / "text_encoder.json"
        meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
        backend = meta.get("backend", "hf") if text_encoder_backend == "auto" else text_encoder_backend
        name = text_encoder_model or meta.get("model_name", "Qwen/Qwen3-4B")
        encoder = CaptionEncoder(name, backend, device=device, dtype=meta.get("encoder_dtype", dtype),
                                 cond_dim=config.cond_dim, max_text_len=meta.get("max_text_len", 64))
        if encoder.cond_dim != config.cond_dim:
            raise ValueError("Text encoder width differs from checkpoint conditioning width")
        return cls(vae, head, encoder, device, head.precision)

    def info(self) -> dict[str, Any]:
        return {"ready": True, "device": str(self.device), "dtype": self.dtype,
                "vae_params": sum(p.numel() for p in self.vae.parameters()),
                "cfm_params": sum(p.numel() for p in self.cfm.parameters()),
                "hand_decoder_mode": self.vae.config.hand_decoder_mode, "cfm_mode": self.cfm.config.mode,
                "text_encoder": self.encoder.model_name if self.encoder.backend == "hf" else "hashed_test"}

    @torch.inference_mode()
    def synthesize(self, text: str, *, sign_language: str = "hksl", duration_frames: int | None = None,
                   num_steps: int = 8, solver: str = "euler", cfg_scales: tuple[float, float, float, float] = CFG_SCALES,
                   seed: int | None = None) -> list[MotionFrame]:
        if not text.strip() or not sign_language.strip():
            raise ValueError("Provide nonempty text and sign_language")
        if duration_frames is not None and (type(duration_frames) is not int or duration_frames < 1):
            raise ValueError("duration_frames must be a positive integer")
        if len(cfg_scales) != 4 or not all(math.isfinite(w) for w in cfg_scales):
            raise ValueError("Expected four finite per-part CFG scales")
        prompt = conditioning_prompt({"sign_language": sign_language}, text)
        tokens, _ = self.encoder.encode([prompt])[0]
        cond = tokens.to(device=self.device, dtype=torch.float32)[None]
        g = None if seed is None else torch.Generator(device=self.device).manual_seed(seed)
        result = self.cfm.sample(cond, vae=self.vae, duration_frames=duration_frames, num_steps=num_steps,
                                 solver=solver, cfg_scales=cfg_scales, generator=g)
        return motion_frames(result.root_xyz[0], result.rot6d[0], result.face_weights[0])

    def stream_chunks(self, text: str, *, chunk_size: int = 6, stream_id: UUID | None = None,
                      t0_us: int = 0, **synthesis_options) -> tuple[dict[str, Any], list[bytes]]:
        """Return a JSON-serializable start control followed by contiguous binary chunks."""
        from opendeaf_pose import motion_v3 as wire

        if type(chunk_size) is not int or not 1 <= chunk_size <= 65535:
            raise ValueError("chunk_size must fit the OD3M uint16 frame count")
        stream_id = uuid4() if stream_id is None else stream_id
        start = wire.StartMessage(type="start", schema_id=wire.SCHEMA_ID, stream_id=str(stream_id),
                                  metadata_revision=0, rig_id=wire.RIG_ID, rig_hash=wire.RIG_HASH,
                                  fps=wire.FPS, t0_us=t0_us)
        frames = self.synthesize(text, **synthesis_options)
        chunks = [wire.pack_chunk(wire.MotionChunk(stream_id, i, start.metadata_revision, i + chunk_size >= len(frames),
                                                  tuple(frames[i:i + chunk_size])))
                  for i in range(0, len(frames), chunk_size)]
        return start.model_dump(mode="json"), chunks
