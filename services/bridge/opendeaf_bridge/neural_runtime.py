"""Optional GPU/MPS neural runtime wrapping Stage 1 PartAwareFSQVAE + Stage 2 OpenDeaf-BiLM.

Keeps heavy ML imports (`torch`, `numpy`, `transformers`) strictly lazy so a
`bridge`-only installation starts cleanly when neural checkpoints are unconfigured.
"""

from __future__ import annotations

import json
import os
import sys
import threading
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Sequence

from .planning import evaluate_neural_slg_eligibility, normalize_nmm_tags

_REPO_ROOT = Path(__file__).resolve().parents[3]
for _p in (
    str(_REPO_ROOT / "packages" / "pose" / "python"),
    str(_REPO_ROOT / "models" / "pose-tokenizer"),
    str(_REPO_ROOT / "models" / "bidirectional"),
    str(_REPO_ROOT / "data" / "pipeline"),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

SUPPORTED_NEURAL_SIGN_LANGUAGES: tuple[str, ...] = ("hksl", "csl", "asl")
MAX_NEURAL_TEXT_TOKENS: int = 47
MAX_NEURAL_SLT_FRAMES: int = 600


class UnsupportedSignLanguageError(ValueError):
    """Raised when a neural request specifies a sign language the checkpoint cannot serve."""


class InputTooLongError(ValueError):
    """Raised when a text prompt or pose sequence exceeds safe neural context limits."""


class SafetyBlockedError(ValueError):
    """Raised when a high-stakes or prohibitive prompt reaches the neural runtime."""


class IneligiblePromptError(ValueError):
    """Raised when a non-everyday prompt is not eligible for approximate neural preview."""


def neural_config() -> dict[str, str] | None:
    """Return active neural runtime configuration if both checkpoints are configured."""
    tok_ckpt = os.getenv("OPENDEAF_NEURAL_TOKENIZER_CKPT", "").strip()
    bilm_adapter = os.getenv("OPENDEAF_NEURAL_BILM_ADAPTER", "").strip()
    if not tok_ckpt or not bilm_adapter:
        return None
    return {
        "tokenizer_ckpt": tok_ckpt,
        "bilm_adapter": bilm_adapter,
        "backbone": os.getenv("OPENDEAF_NEURAL_BACKBONE", "Qwen/Qwen3-4B").strip() or "Qwen/Qwen3-4B",
        "device": os.getenv("OPENDEAF_NEURAL_DEVICE", "auto").strip() or "auto",
        "prompt_profile": os.getenv("OPENDEAF_NEURAL_PROMPT_PROFILE", "").strip() or "strict",
        "verified_legacy_arkit": os.getenv("OPENDEAF_NEURAL_VERIFIED_LEGACY_ARKIT", "").strip(),
    }


def neural_backend() -> str:
    return "opendeaf-bilm" if neural_config() is not None else "unconfigured"


def _arkit_capability(*sources: Any) -> bool | None:
    """Read supervised facial capability, giving any explicit opt-out precedence."""
    supported = False
    for source in sources:
        get = source.get if isinstance(source, Mapping) else lambda key: getattr(source, key, None)
        flag = get("has_arkit_face")
        if flag is False or get("nmm_mode") in ("2d_only", "<|nmm:2d_only|>"):
            return False
        supported |= flag is True
    return True if supported else None


class NeuralSignRuntime:
    """Thread-safe lazy loader & inference engine for Stage 1 FSQ-VAE + Stage 2c OpenDeaf-BiLM."""

    def __init__(
        self,
        *,
        tokenizer_ckpt: str | Path,
        bilm_adapter: str | Path,
        backbone: str = "Qwen/Qwen3-4B",
        device: str = "auto",
        prompt_profile: str = "strict",
        verified_legacy_arkit: bool = False,
    ) -> None:
        self.tokenizer_ckpt = Path(tokenizer_ckpt)
        self.bilm_adapter = Path(bilm_adapter)
        self.backbone_name = backbone
        self.requested_device = device
        if prompt_profile not in ("strict", "gb10_v2_legacy"):
            raise ValueError(f"Unknown neural prompt profile: {prompt_profile!r}")
        self.prompt_profile = prompt_profile
        # Set only when supervision of this exact legacy checkpoint pair has been verified.
        self.verified_legacy_arkit = verified_legacy_arkit

        self._lock = threading.Lock()
        self._loaded = False
        self._device: Any = None
        self._pose_tok: Any = None
        self._bilm: Any = None
        self._hf_tok: Any = None
        self._use_bf16 = False
        self._has_arkit_face = False

    def _text_lang_id(self, vocab: Any, sign_language: str, written_script: str) -> int:
        if (
            self.prompt_profile == "gb10_v2_legacy"
            and sign_language == "hksl"
            and written_script.strip().lower() == "zh-hant-hk"
        ):
            return vocab.text_lang_id("yue")
        return vocab.text_lang_id(written_script)

    def _ensure_loaded(self) -> None:
        if self._loaded:
            return
        if not self.tokenizer_ckpt.is_file():
            raise FileNotFoundError(f"Neural tokenizer checkpoint not found: {self.tokenizer_ckpt}")
        if not self.bilm_adapter.is_file():
            raise FileNotFoundError(f"Neural BiLM adapter checkpoint not found: {self.bilm_adapter}")

        import torch
        from safetensors import safe_open
        from transformers import AutoTokenizer
        from opendeaf_bilm.train_bilm import build_model_from_config, select_device
        from opendeaf_tokenizer import PartAwareFSQVAE

        dev = select_device(self.requested_device)
        use_bf16 = dev.type == "cuda"
        cfg = {
            "stage": "2c",
            "model": {"backbone": self.backbone_name, "sign_latent_dim": 16, "motion_dropout_prob": 0.15},
            "dual_lora": {"r_text": 16, "r_sign": 64, "dropout": 0.0},
            "depth_head": {"d_depth": 512, "num_layers": 2, "num_heads": 8},
            "training": {"precision": "bf16" if use_bf16 else "fp32", "gradient_checkpointing": False},
        }
        hf_tok = AutoTokenizer.from_pretrained(self.backbone_name)
        pose_tok = PartAwareFSQVAE.load_checkpoint(self.tokenizer_ckpt, map_location=dev).eval()
        with safe_open(str(self.tokenizer_ckpt), framework="pt", device="cpu") as checkpoint:
            tokenizer_meta = checkpoint.metadata() or {}
        tokenizer_arkit = _arkit_capability(
            json.loads(tokenizer_meta.get("extra_json", "{}")),
            tokenizer_meta,
            pose_tok,
            getattr(pose_tok, "config", None),
        )
        for p in pose_tok.parameters():
            p.requires_grad_(False)

        bilm = build_model_from_config(
            cfg,
            tiny_offline=False,
            backbone_override=self.backbone_name,
            gradient_checkpointing=False,
        ).to(dev)
        adapter_meta = bilm.load_adapter_checkpoint(self.bilm_adapter, strict=True)
        adapter_arkit = _arkit_capability(
            adapter_meta, adapter_meta.get("config"), bilm, getattr(bilm, "config", None)
        )
        bilm.eval()

        self._device = dev
        self._use_bf16 = use_bf16
        self._hf_tok = hf_tok
        self._pose_tok = pose_tok
        self._bilm = bilm
        capabilities = (tokenizer_arkit, adapter_arkit)
        self._has_arkit_face = False not in capabilities and (
            all(flag is True for flag in capabilities) or self.verified_legacy_arkit
        )
        self._loaded = True

    def generate_slg(
        self,
        *,
        text: str,
        sign_language: str = "hksl",
        written_script: str = "zh-Hant-HK",
        nmm_tags: Sequence[str] = (),
        max_sign_steps: int = 36,
        min_sign_steps: int = 6,
        unrestricted: bool = False,
    ) -> dict[str, Any]:
        """Autoregressively synthesize 24 FPS canonical pose frames from text.

        Client `unrestricted` is accepted only for compatibility and ignored: server-side
        eligibility, safety, language, and token limits are always enforced.
        """
        _ = unrestricted  # Accepted for legacy signature compatibility; never grants bypass authority.
        normalized_tags = normalize_nmm_tags(nmm_tags)
        eligibility = evaluate_neural_slg_eligibility(
            text,
            sign_language=sign_language,
            nmm_tags=normalized_tags,
            supported_sign_languages=SUPPORTED_NEURAL_SIGN_LANGUAGES,
            max_chars=240,
            max_tokens=MAX_NEURAL_TEXT_TOKENS,
        )
        if not eligibility["eligible"]:
            if eligibility["is_high_stakes"]:
                raise SafetyBlockedError(eligibility["reason"])
            if eligibility["status"] == "unsupported_language":
                raise UnsupportedSignLanguageError(eligibility["reason"])
            if eligibility["status"] == "input_too_long":
                raise InputTooLongError(eligibility["reason"])
            raise IneligiblePromptError(eligibility["reason"])

        sign_lang = sign_language.strip().lower()
        checked_max_steps = max(4, min(120, int(max_sign_steps)))
        checked_min_steps = max(1, min(48, int(min_sign_steps), checked_max_steps))

        with self._lock:
            self._ensure_loaded()
            import numpy as np
            import torch
            from opendeaf_bilm.train_bilm import _encode_text_ids
            from opendeaf_pose import FACE_SLICE, NUM_ARKIT_BLENDSHAPES, NUM_FACE_RATIOS

            assert self._device is not None and self._bilm is not None and self._pose_tok is not None
            vocab = self._bilm.vocab
            if sign_lang not in vocab.sign_languages:
                raise UnsupportedSignLanguageError(f"Sign language {sign_lang!r} missing from model vocabulary.")
            nmm_tok = vocab.token_to_id("<|nmm:full|>" if self._has_arkit_face else "<|nmm:2d_only|>")

            prompt_text = f"{' '.join(normalized_tags)} {text}".strip() if normalized_tags else text.strip()
            text_ids = _encode_text_ids(
                prompt_text,
                hf_tokenizer=self._hf_tok,
                max_tokens=None,
                base_vocab_size=vocab.base_vocab_size,
            )
            # Refuse silently truncating trailing negation / qualification clauses.
            if len(text_ids) > MAX_NEURAL_TEXT_TOKENS + 1:
                raise InputTooLongError(
                    f"Prompt exceeds neural token limit ({len(text_ids) - 1} > {MAX_NEURAL_TEXT_TOKENS} tokens)."
                )
            prompt_ids = torch.tensor(
                [
                    [
                        self._text_lang_id(vocab, sign_lang, written_script),
                        vocab.sign_lang_id(sign_lang),
                        nmm_tok,
                        *text_ids,
                        vocab.sign_start_id,
                    ]
                ],
                dtype=torch.long,
                device=self._device,
            )

            autocast_dtype = torch.bfloat16 if self._use_bf16 else torch.float32
            with torch.no_grad(), torch.autocast(
                device_type=self._device.type if self._device.type != "mps" else "cpu",
                dtype=autocast_dtype,
                enabled=self._use_bf16,
            ):
                gen = self._bilm.generate_sign_tokens(
                    prompt_ids,
                    max_sign_steps=checked_max_steps,
                    min_sign_steps=checked_min_steps,
                    temperature=0.85,
                    top_p=0.9,
                    top_k=64,
                    greedy=False,
                )
                decoded = self._pose_tok.decode_indices(
                    gen.body_ids,
                    gen.lh_ids,
                    gen.rh_ids,
                    gen.face_ids,
                )

            poses = torch.clamp(torch.nan_to_num(decoded[0].float(), nan=0.0, posinf=5.0, neginf=-5.0), -5.0, 5.0)
            if not self._has_arkit_face:
                # A legacy decoder can emit unused blendshape channels even for 2D-only training.
                arkit_start = FACE_SLICE.stop - NUM_FACE_RATIOS - NUM_ARKIT_BLENDSHAPES
                poses[:, arkit_start : arkit_start + NUM_ARKIT_BLENDSHAPES] = 0.0
            frames = np.round(poses.cpu().numpy(), 5).tolist()
            return {
                "frames": frames,
                "fps": 24,
                "has_arkit_face": self._has_arkit_face,
                "generated_ticks": int(gen.body_ids.shape[1]),
                "unique_tokens": {
                    "body": int(gen.body_ids.unique().numel()),
                    "lh": int(gen.lh_ids.unique().numel()),
                    "rh": int(gen.rh_ids.unique().numel()),
                    "face": int(gen.face_ids.unique().numel()),
                },
                "sign_language": sign_lang,
                "written_script": written_script,
                "backbone": self.backbone_name,
                "device": str(self._device),
            }

    def translate_slt(
        self,
        *,
        features: Sequence[Sequence[float]],
        sign_language: str = "hksl",
        written_script: str = "zh-Hant-HK",
        has_arkit_face: bool = False,
        confidence_threshold: float = 0.35,
    ) -> dict[str, Any]:
        """Translate a 24 FPS `[T, 356]` canonical clip into a tentative text proposal."""
        sign_lang = sign_language.strip().lower()
        if sign_lang not in SUPPORTED_NEURAL_SIGN_LANGUAGES:
            raise UnsupportedSignLanguageError(
                f"Unsupported neural sign language {sign_language!r}; supported: {list(SUPPORTED_NEURAL_SIGN_LANGUAGES)}."
            )
        if not features or len(features) > MAX_NEURAL_SLT_FRAMES:
            raise InputTooLongError(
                f"Capture length {len(features)} exceeds {MAX_NEURAL_SLT_FRAMES} frame limit."
            )

        with self._lock:
            self._ensure_loaded()
            import numpy as np
            import torch
            from opendeaf_bilm.train_bilm import _decode_text_ids
            from opendeaf_pose import FACE_SLICE, NUM_ARKIT_BLENDSHAPES, NUM_FACE_RATIOS

            assert self._device is not None and self._bilm is not None and self._pose_tok is not None
            vocab = self._bilm.vocab
            if sign_lang not in vocab.sign_languages:
                raise UnsupportedSignLanguageError(f"Sign language {sign_lang!r} missing from model vocabulary.")

            # Intersect source face support with checkpoint ARKit capability.
            effective_has_arkit_face = bool(has_arkit_face) and bool(self._has_arkit_face)
            nmm_tok = vocab.token_to_id("<|nmm:full|>" if effective_has_arkit_face else "<|nmm:2d_only|>")

            arr = np.clip(
                np.nan_to_num(np.asarray(features, dtype=np.float32), nan=0.0, posinf=10.0, neginf=-10.0),
                -10.0,
                10.0,
            )
            if not effective_has_arkit_face:
                arkit_start = FACE_SLICE.stop - NUM_FACE_RATIOS - NUM_ARKIT_BLENDSHAPES
                arr[:, arkit_start : arkit_start + NUM_ARKIT_BLENDSHAPES] = 0.0
            x = torch.from_numpy(arr).unsqueeze(0).to(self._device)
            prompt_ids = torch.tensor(
                [
                    [
                        vocab.sign_lang_id(sign_lang),
                        self._text_lang_id(vocab, sign_lang, written_script),
                        nmm_tok,
                        vocab.sign_start_id,
                    ]
                ],
                dtype=torch.long,
                device=self._device,
            )
            eos_id = getattr(self._hf_tok, "eos_token_id", None) if self._hf_tok is not None else None
            autocast_dtype = torch.bfloat16 if self._use_bf16 else torch.float32

            with torch.no_grad(), torch.autocast(
                device_type=self._device.type if self._device.type != "mps" else "cpu",
                dtype=autocast_dtype,
                enabled=self._use_bf16,
            ):
                enc = self._pose_tok.encode(x)
                latents = enc.concat_codes()
                gen = self._bilm.generate_text_from_sign(
                    latents,
                    prompt_ids,
                    eos_token_id=int(eos_id) if eos_id is not None else None,
                    max_new_tokens=48,
                    greedy=True,
                )

            conf = float(gen.confidence[0].item())
            text = _decode_text_ids(gen.token_ids[0].tolist(), hf_tokenizer=self._hf_tok)
            status = "ok" if (text and conf >= confidence_threshold) else "unsure"
            return {
                "status": status,
                "text": text,
                "confidence": conf,
                "requires_signer_confirmation": True,
                "has_arkit_face": effective_has_arkit_face,
                "sign_language": sign_lang,
                "written_script": written_script,
                "backbone": self.backbone_name,
            }


_RUNTIME_LOCK = threading.Lock()
_RUNTIME_CACHE: tuple[tuple[str, ...], NeuralSignRuntime] | None = None


def get_neural_runtime() -> NeuralSignRuntime | None:
    """Return cached `NeuralSignRuntime` matching current environment variables, or None if unconfigured."""
    global _RUNTIME_CACHE
    cfg = neural_config()
    if cfg is None:
        return None
    key = tuple(cfg.values())
    with _RUNTIME_LOCK:
        if _RUNTIME_CACHE is not None and _RUNTIME_CACHE[0] == key:
            return _RUNTIME_CACHE[1]
        rt = NeuralSignRuntime(
            tokenizer_ckpt=cfg["tokenizer_ckpt"],
            bilm_adapter=cfg["bilm_adapter"],
            backbone=cfg["backbone"],
            device=cfg["device"],
            prompt_profile=cfg["prompt_profile"],
            verified_legacy_arkit=cfg["verified_legacy_arkit"] == "1",
        )
        _RUNTIME_CACHE = (key, rt)
        return rt
