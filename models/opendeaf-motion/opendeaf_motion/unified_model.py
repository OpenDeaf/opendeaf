"""Unified All-in-One OpenDeaf Model Loader & End-to-End Text-to-3D Sign API.

Loads all three Thinker-Talker subsystems from a SINGLE Hugging Face–style directory
containing ONE merged ``model.safetensors`` (or sharded ``model.safetensors.index.json``):
  - ``planner.*``       : Vision-stripped semantic planner backbone (e.g. Qwen3.5-4B + r30m17 LoRA pre-folded)
  - ``motion_cfm.*``    : 3D Chunk Flow Matching DiT (e.g. OpenDeaf1-Motion-32M-Fast 4-step Shortcut)
  - ``motion_vae.*``    : 6-Group 112D -> 55-bone rot6d + ARKit-52 MotionVAE
  - ``latent_stats.*``  : Latent normalization mean/std buffers

Example:
    from opendeaf_motion.unified_model import OpenDeafModel

    model = OpenDeafModel.from_pretrained("OpenDeaf/OpenDeaf1-4B")
    clip = model.sign("我今日仲未食飯，唔使等我")
    # clip.frames -> tuple[MotionFrame, ...] (55-bone rot6d + ARKit-52 @ 30fps)
    # clip.od3m_bytes -> list[bytes] ready for iOS/Web OD3M streaming
"""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import time
from typing import Any, Sequence
from uuid import uuid4

from opendeaf_pose.motion_v3 import FPS, MotionChunk, MotionFrame, RIG_ID, pack_chunk
from safetensors import safe_open
import torch

from ._pipeline import PrecisionFlowHead, UnscalingVAEDecoderWrapper
from .cache_embeddings import DTYPES, CaptionEncoder, resolve_device
from .cfm import CFMConfig, STATUS_TAGS
from .inference import OpenDeafMotionEngine
from .vae import MotionVAE, MotionVAEConfig


UNIFIED_SCHEMA = "opendeaf.unified.v1"
PREFIX_PLANNER = "planner."
PREFIX_CFM = "motion_cfm."
PREFIX_VAE = "motion_vae."
PREFIX_STATS = "latent_stats."


@dataclass(frozen=True)
class UnifiedSignOutput:
    """Self-contained 3D sign language output from ``OpenDeafModel.sign(...)``."""

    text: str
    sign_language: str
    frames: tuple[MotionFrame, ...]
    od3m_chunks: tuple[bytes, ...]
    num_frames: int
    duration_s: float
    latency_ms: float
    controls_applied: tuple[str, ...]
    model_name: str


def _iter_unified_safetensor_files(model_dir: Path) -> list[Path]:
    single = model_dir / "model.safetensors"
    if single.is_file():
        return [single]
    index_path = model_dir / "model.safetensors.index.json"
    if index_path.is_file():
        idx = json.loads(index_path.read_text(encoding="utf-8"))
        shard_names = sorted(set(idx.get("weight_map", {}).values()))
        paths = [model_dir / name for name in shard_names]
        for p in paths:
            if not p.is_file():
                raise FileNotFoundError(f"Missing unified safetensors shard: {p}")
        return paths
    raise FileNotFoundError(
        f"Unified OpenDeaf model directory {model_dir} must contain model.safetensors or model.safetensors.index.json"
    )


def _load_prefixed_state_dicts(
    model_dir: Path,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    planner_sd: dict[str, torch.Tensor] = {}
    cfm_sd: dict[str, torch.Tensor] = {}
    vae_sd: dict[str, torch.Tensor] = {}
    stats_sd: dict[str, torch.Tensor] = {}
    for sf_path in _iter_unified_safetensor_files(model_dir):
        with safe_open(str(sf_path), framework="pt", device="cpu") as f:
            for key in f.keys():
                if key.startswith(PREFIX_PLANNER):
                    planner_sd[key[len(PREFIX_PLANNER) :]] = f.get_tensor(key)
                elif key.startswith(PREFIX_CFM):
                    cfm_sd[key[len(PREFIX_CFM) :]] = f.get_tensor(key)
                elif key.startswith(PREFIX_VAE):
                    vae_sd[key[len(PREFIX_VAE) :]] = f.get_tensor(key)
                elif key.startswith(PREFIX_STATS):
                    stats_sd[key[len(PREFIX_STATS) :]] = f.get_tensor(key)
    if not cfm_sd or not vae_sd:
        raise ValueError(
            f"Unified bundle at {model_dir} missing required prefixes "
            f"(motion_cfm={len(cfm_sd)}, motion_vae={len(vae_sd)})"
        )
    return planner_sd, cfm_sd, vae_sd, stats_sd


def _instantiate_planner_backbone(
    planner_meta: dict[str, Any],
    planner_sd: dict[str, torch.Tensor],
    model_dir: Path,
    *,
    device: torch.device,
    dtype: str,
) -> CaptionEncoder:
    backend = str(planner_meta.get("backend", "hf"))
    model_name = str(planner_meta.get("model_name", model_dir.name))
    max_text_len = int(planner_meta.get("max_text_len", 96))
    cond_dim = int(planner_meta.get("cond_dim", 2560))
    backbone_type = str(planner_meta.get("backbone_type", "qwen3_5_vl"))

    if backend == "hashed_test":
        return CaptionEncoder.from_pretrained_components(
            model=None,
            tokenizer=None,
            model_name=model_name,
            backend="hashed_test",
            max_text_len=max_text_len,
            device=device,
            dtype=dtype,
            cond_dim=cond_dim,
            backbone_type=backbone_type,
            lora_sha256=planner_meta.get("lora_sha256"),
            lora_merged=True,
            strip_visual=True,
        )

    from transformers import AutoConfig, AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
    planner_cfg_dict = dict(planner_meta.get("hf_config") or {})
    if not planner_cfg_dict:
        raise ValueError("Unified config.json missing planner.hf_config")

    compute_dtype = DTYPES[dtype] if device.type != "cpu" else torch.float32
    if backbone_type == "qwen3_5_vl" or planner_cfg_dict.get("model_type") == "qwen3_5_text":
        from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
        from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5TextModel

        text_cfg = Qwen3_5TextConfig(**planner_cfg_dict)
        # Instantiate directly with target dtype to avoid unnecessary FP32 peak RAM
        orig_dtype = torch.get_default_dtype()
        try:
            if compute_dtype in (torch.bfloat16, torch.float16):
                torch.set_default_dtype(compute_dtype)
            lm = Qwen3_5TextModel(text_cfg)
        finally:
            torch.set_default_dtype(orig_dtype)
    else:
        cfg_obj = AutoConfig.for_model(**planner_cfg_dict)
        lm = AutoModel.from_config(cfg_obj)

    missing, unexpected = lm.load_state_dict(planner_sd, strict=True)
    if missing or unexpected:
        raise RuntimeError(
            f"Unified planner state_dict mismatch: missing={missing[:5]}, unexpected={unexpected[:5]}"
        )
    lm = lm.to(device=device, dtype=compute_dtype).eval()
    return CaptionEncoder.from_pretrained_components(
        model=lm,
        tokenizer=tokenizer,
        model_name=model_name,
        backend="hf",
        max_text_len=max_text_len,
        device=device,
        dtype=dtype,
        cond_dim=cond_dim,
        backbone_type=backbone_type,
        lora_sha256=planner_meta.get("lora_sha256"),
        lora_merged=True,
        strip_visual=True,
    )


class OpenDeafModel:
    """Single-model All-in-One Thinker-Talker 3D sign language model (`OpenDeaf`)."""

    def __init__(
        self,
        *,
        model_dir: Path,
        config: dict[str, Any],
        engine: OpenDeafMotionEngine,
    ) -> None:
        self.model_dir = model_dir
        self.config = config
        self.engine = engine
        self.name = str(config.get("model_name", model_dir.name))

    @classmethod
    def from_pretrained(
        cls,
        model_dir: str | Path,
        *,
        device: str = "auto",
        dtype: str = "bfloat16",
        lexicon_bank_path: str | Path | None = None,
        use_embedded_lexicon: bool = True,
    ) -> "OpenDeafModel":
        root = Path(model_dir)
        cfg_path = root / "config.json"
        if not cfg_path.is_file():
            raise FileNotFoundError(f"Missing unified config.json in {root}")
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        if cfg.get("schema") != UNIFIED_SCHEMA:
            raise ValueError(f"Unsupported unified model schema: {cfg.get('schema')!r}")

        dev = resolve_device(device)
        if dtype not in DTYPES:
            raise ValueError(f"Unsupported dtype {dtype!r}")

        planner_sd, cfm_sd, vae_sd, stats_sd = _load_prefixed_state_dicts(root)

        # 1. MotionVAE + latent_stats
        vae_cfg = MotionVAEConfig.from_dict(dict(cfg["motion_vae"]))
        raw_vae = MotionVAE(vae_cfg)
        raw_vae.load_state_dict(vae_sd, strict=True)
        raw_vae = raw_vae.to(dev).requires_grad_(False).eval()
        if "latent_mean" in stats_sd and "latent_std" in stats_sd:
            vae: Any = UnscalingVAEDecoderWrapper(
                raw_vae, stats_sd["latent_mean"], stats_sd["latent_std"]
            ).to(dev).eval()
        else:
            vae = raw_vae

        # 2. MotionCFM (OpenDeaf1-Motion-32M-Fast)
        cfm_cfg_dict = dict(cfg["motion_cfm"])
        supported_controls = tuple(cfm_cfg_dict.pop("supported_controls", ()))
        cfm_cfg_dict.pop("standardized_latents", None)
        cfm_cfg_dict.pop("flow_forcing", None)
        calibration_version = cfm_cfg_dict.pop("calibration_version", RIG_ID)
        cfm_cfg = CFMConfig.from_dict(cfm_cfg_dict)
        head = PrecisionFlowHead(cfm_cfg)
        head.precision = dtype
        head.load_state_dict(cfm_sd, strict=True)
        head = head.to(dev).requires_grad_(False).eval()

        # 3. Planner backbone (vision-stripped, LoRA pre-merged)
        planner_meta = dict(cfg["planner"])
        encoder = _instantiate_planner_backbone(
            planner_meta, planner_sd, root, device=dev, dtype=dtype
        )

        # 4. Optional embedded or external HKSL lexicon bank
        bank = None
        bank_candidate: Path | None = None
        if lexicon_bank_path is not None:
            bank_candidate = Path(lexicon_bank_path)
        elif use_embedded_lexicon and cfg.get("lexicon_bank_file"):
            p = root / str(cfg["lexicon_bank_file"])
            if p.is_file():
                bank_candidate = p
        if bank_candidate is not None and bank_candidate.is_file():
            from .lexicon_bank import HKSLLexiconBank

            bank = HKSLLexiconBank.load(bank_candidate)

        engine = OpenDeafMotionEngine(
            vae,
            head,
            encoder,
            dev,
            head.precision,
            supported_controls=supported_controls,
            calibration_version=calibration_version,
            include_language_prefix=bool(planner_meta.get("include_language_prefix", True)),
            lexicon_bank=bank,
        )
        return cls(model_dir=root, config=cfg, engine=engine)

    def info(self) -> dict[str, Any]:
        return {
            "schema": UNIFIED_SCHEMA,
            "model_name": self.name,
            "model_dir": str(self.model_dir),
            "engine": self.engine.info(),
        }

    @torch.inference_mode()
    def sign(
        self,
        text: str,
        *,
        sign_language: str = "hksl",
        status: str | None = None,
        nmm_tags: Sequence[str] = (),
        num_steps: int | None = None,
        solver: str | None = None,
        seed: int | None = None,
        use_lexicon: bool = True,
        chunk_size: int = 6,
        first_chunk_frames: int = 3,
    ) -> UnifiedSignOutput:
        """Translate text directly into 3D 55-bone + ARKit-52 HKSL motion and OD3M chunks."""
        t0 = time.monotonic()
        tags = list(nmm_tags)
        if status is not None:
            s_up = status.strip().upper()
            if s_up not in STATUS_TAGS:
                raise ValueError(f"Unknown status {status!r}; expected one of {STATUS_TAGS}")
            tag = f"[STATUS_{s_up}]"
            if tag not in tags:
                tags.append(tag)

        cfg = self.engine.cfm.config
        eff_steps = num_steps if num_steps is not None else (cfg.shortcut_default_steps or 10)
        eff_solver = solver if solver is not None else ("euler" if cfg.shortcut_distilled_cfg else "midpoint")
        eff_cfg_scales = (1.0, 1.0, 1.0, 1.0) if cfg.shortcut_distilled_cfg else (1.6, 3.2, 3.2, 2.2)

        all_frames: list[MotionFrame] = []
        od3m_chunks: list[bytes] = []
        stream_uuid = uuid4()
        frame_idx = 0
        raw_chunks = list(
            self.engine.stream_chunks(
                text,
                sign_language=sign_language,
                nmm_tags=tuple(tags),
                first_chunk_frames=first_chunk_frames,
                steady_chunk_frames=chunk_size,
                num_steps=eff_steps,
                solver=eff_solver,
                cfg_scales=eff_cfg_scales,
                seed=seed,
                use_lexicon=use_lexicon,
            )
        )
        for ci, ch in enumerate(raw_chunks):
            is_final = ci + 1 == len(raw_chunks)
            all_frames.extend(ch)
            od3m_chunks.append(pack_chunk(MotionChunk(stream_uuid, frame_idx, 0, is_final, tuple(ch))))
            frame_idx += len(ch)

        if self.engine.device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize()
        elapsed_ms = (time.monotonic() - t0) * 1000.0
        return UnifiedSignOutput(
            text=text,
            sign_language=sign_language,
            frames=tuple(all_frames),
            od3m_chunks=tuple(od3m_chunks),
            num_frames=len(all_frames),
            duration_s=round(len(all_frames) / float(FPS), 3),
            latency_ms=round(elapsed_ms, 2),
            controls_applied=self.engine.controls_applied(tags),
            model_name=self.name,
        )
