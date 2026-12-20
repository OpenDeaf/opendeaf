"""Stage 2 Duration-Conditioned Chunk Flow Matching Head (``~30M``-class DiT / AdaLN-Zero).

Implements OpenDeaf v3.1 / v5.0 Flagship Candidate C:
  ``p(D, P | x, h) * p(M_{1:D} | D, P, x, h)``

Supports BOTH controlled geometric ablation modes under one unified DiT/AdaLN-Zero backbone:
  1. ``mode="euclidean_fk"`` (Experiment C1):
     Euclidean Optimal-Transport Conditional Flow Matching (OT-CFM) in the 112D Stage 1
     continuous 30 Hz VAE latent space + one-step clean latent decoding through differentiable
     55-bone FK, torso/head SDF penetration/contact, and physiological ROM supervision.
  2. ``mode="so3_tangent"`` (Experiment C2):
     True Riemannian ``SO(3)`` tangent-space rotation flow matching on all 55 bones:
       ``A = log(R_0^T R_1)``,  ``R_t = R_0 exp(t A)``,
       regressing body-frame angular velocity ``omega_hat`` against ``A^vee``, and integrating
       via the exact Lie-group update ``R <- R exp(dt * omega_hat)`` with safe near-pi handling.

Phase 1C v5.0 upgrades (100% backward-compatible with legacy v2.1 checkpoints):
  - **P0-03**: Unclamped training ``f1_hat``, bounded margin-only hinge ``pair_loss``, and
    all-channel C2 endpoint displacement.
  - **P0-04**: FP32 autocast-disabled island for ``frame_idx``, phase/sinusoidal embeddings,
    ODE integration, durations, and loss reductions (zero BF16 ``frame_idx`` ties).
  - **P1-04**: Exact per-item CFG conditioning window (exact 18/20 on 20-step grid) and
    exclusion of CFG-dropped / ``caption_valid=False`` rows from ``DurationPredictor`` loss.
  - **Clash 1**: Explicit chunk masks (``C0=3 -> C=6`` + ``chunk_ids`` + ``W=120`` window),
    invariant ``HistoryKVCache`` (encoded once at ``t_hist = 1.0``), ``sample_chunk_cached``,
    ``50/35/15`` Flow Forcing mixture, and CFG-distilled anchored shortcut loss.
  - **Clash 3**: 6-group zero-leakage flow matching (body mask checks bones ``0..21`` ONLY;
    independent noise replacement when ``s_j == 0``).
  - **Clash 5**: Endpoint-covering physics weight ``w_phys(t) = t^2 / max(1 - t, 0.05)``.
  - **Clash 8**: True ``mean_frames = exp(mu + 0.5*sigma^2)`` + explicit ``median_frames = exp(mu)``
    and exact discrete-ceil censored log-normal NLL (``duration_nll``) via ``log_ndtr``.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field, fields, replace
from typing import Any, Literal

import torch
import torch.nn as nn
import torch.nn.functional as F

from .losses import (
    MotionLossWeights,
    OpenDeafMotionLoss,
    _ensure_rot_matrices,
    _masked_mean,
    _normalize_bone_mask,
    _normalize_face_mask,
    rotation_geodesic_loss,
)
from .rig import (
    FRAME_FLAT_DIM,
    GAZE_ARKIT_INDICES,
    HEAD_IDX,
    NECK_IDX,
    NUM_BONES,
    NUM_FACE_CHANNELS,
    TONGUE_ARKIT_INDEX,
    UPPER_FACE_ARKIT_INDICES,
    _autocast_disabled,
    _work_float_dtype,
    matrix_to_rot6d,
    pack_flat_frame,
    random_so3,
    rot6d_to_matrix,
    so3_exp,
    so3_log,
)
from .vae import MotionVAE, _apply_rope, build_chunk_causal_mask, build_explicit_chunk_ids

CFMMode = Literal["euclidean_fk", "so3_tangent"]
SO3Prior = Literal["uniform", "gaussian"]
ODESolver = Literal["euler", "midpoint"]

SO3_TANGENT_DIM = 3 + NUM_BONES * 3 + NUM_FACE_CHANNELS  # 3 + 165 + 52 = 220

# Clash 8 discrete-ceil censoring regime codes
CENSOR_COMPLETE: int = 0
CENSOR_RIGHT_GT: int = 1
CENSOR_LOWER_GE: int = 2
CENSOR_INTERIOR_UNINFORMATIVE: int = 3

_CENSOR_NAME_TO_CODE: dict[str, int] = {
    "complete": CENSOR_COMPLETE,
    "right_censored_gt": CENSOR_RIGHT_GT,
    "lower_bound_ge": CENSOR_LOWER_GE,
    "interior_uninformative": CENSOR_INTERIOR_UNINFORMATIVE,
}

# Pillar A: Native Qwen3.5-4B + r30m17 semantic status, HKSL NMM & 128D discourse_state schema
STATUS_TAGS: tuple[str, ...] = (
    "ASSERTED",
    "NEGATED",
    "NOT_YET",
    "PROHIBITED",
    "UNSPECIFIED",
    "NOT_REQUIRED",
)
STATUS_CONTROL_TAGS: tuple[str, ...] = tuple(f"[STATUS_{tag}]" for tag in STATUS_TAGS)

HKSL_NMM_FLAG_NAMES: tuple[str, ...] = (
    "hksl_polar_brow_raise",
    "hksl_wh_brow_raise_gaze",
    "hksl_conditional_brow_forward",
    "hksl_neg_backward_tilt",
    "hksl_topic_brow_raise",
)
HKSL_NMM_CONTROL_TAGS: tuple[str, ...] = (
    "[HKSL_POLAR_BROW_RAISE]",
    "[HKSL_WH_BROW_RAISE_GAZE]",
    "[HKSL_CONDITIONAL_BROW_FORWARD]",
    "[HKSL_NEG_BACKWARD_TILT]",
    "[HKSL_TOPIC_BROW_RAISE]",
)
PILLAR_A_CONTROLS: tuple[str, ...] = STATUS_CONTROL_TAGS + HKSL_NMM_CONTROL_TAGS

DISCOURSE_LOCUS_SLOTS: tuple[str, ...] = (
    "NONE",
    "SIGNER",
    "ADDRESSEE",
    "LOC_L",
    "LOC_R",
    "LOC_FAR_L",
    "LOC_FAR_R",
)
DISCOURSE_RELATIONS: tuple[str, ...] = (
    "NONE",
    "CONTRAST",
    "CONDITION",
    "CAUSE",
    "RESULT",
    "BEFORE",
    "SEQUENCE",
    "PURPOSE",
)

_NMM_KEY_TO_IDX: dict[str, int] = {}
for _idx, (_fname, _ctag) in enumerate(zip(HKSL_NMM_FLAG_NAMES, HKSL_NMM_CONTROL_TAGS, strict=True)):
    _NMM_KEY_TO_IDX[_fname] = _idx
    _NMM_KEY_TO_IDX[_fname.upper()] = _idx
    _NMM_KEY_TO_IDX[_ctag] = _idx
    _NMM_KEY_TO_IDX[_ctag.lower()] = _idx


def _resolve_status_index(status: str | int) -> int:
    if isinstance(status, bool):
        raise ValueError(f"Invalid status {status!r}")
    if isinstance(status, int):
        if not (0 <= status < len(STATUS_TAGS)):
            raise ValueError(f"Status index out of range [0, {len(STATUS_TAGS) - 1}]: {status}")
        return status
    norm = str(status).strip().upper()
    if norm.startswith("[STATUS_") and norm.endswith("]"):
        norm = norm[len("[STATUS_") : -1]
    if norm not in STATUS_TAGS:
        raise ValueError(f"Unknown status tag {status!r}; expected one of {STATUS_TAGS}")
    return STATUS_TAGS.index(norm)


def encode_status_discourse_vector(
    status: str | int | None = None,
    *,
    status_probs: Sequence[float] | torch.Tensor | None = None,
    nmm_flags: Mapping[str, float | bool] | Sequence[str | float | bool] | None = None,
    actor_locus: str = "NONE",
    recipient_locus: str = "NONE",
    role_shift_locus: str = "NONE",
    relation: str = "NONE",
    discourse_dim: int = 128,
    dtype: torch.dtype = torch.float32,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """Pack Pillar A semantic status, HKSL NMM flags, 7-slot loci & relation into Tensor[128].

    Slot layout:
      - ``0:6``   : hard 6-way status one-hot (``STATUS_TAGS``)
      - ``6:12``  : soft 6-way status probabilities in ``[0, 1]``
      - ``12:17`` : 5 HKSL NMM flags (``HKSL_NMM_FLAG_NAMES``) in ``[0, 1]``
      - ``17:38`` : actor (``17:24``), recipient (``24:31``), role_shift (``31:38``) 7-slot loci
      - ``38:46`` : 8-way discourse relation one-hot (``DISCOURSE_RELATIONS``)
      - ``46:128``: reserved zeros
    """
    if discourse_dim < 46:
        raise ValueError(f"discourse_dim must be >= 46, got {discourse_dim}")
    vec = torch.zeros(discourse_dim, dtype=torch.float32)

    probs_t: torch.Tensor | None = None
    if status_probs is not None:
        probs_t = torch.as_tensor(status_probs, dtype=torch.float32).reshape(-1)
        if probs_t.numel() != len(STATUS_TAGS):
            raise ValueError(f"Expected {len(STATUS_TAGS)} status_probs, got {probs_t.numel()}")
        if not torch.isfinite(probs_t).all():
            raise ValueError("status_probs must be finite")
        probs_t = probs_t.clamp(0.0, 1.0)
        vec[6:12] = probs_t

    if status is not None:
        s_idx = _resolve_status_index(status)
        vec[s_idx] = 1.0
        if probs_t is None:
            vec[6 + s_idx] = 1.0
    elif probs_t is not None:
        s_idx = int(torch.argmax(probs_t).item())
        vec[s_idx] = 1.0

    if nmm_flags is not None:
        if isinstance(nmm_flags, Mapping):
            for k, v in nmm_flags.items():
                key = str(k).strip()
                if key not in _NMM_KEY_TO_IDX:
                    raise ValueError(f"Unknown NMM flag {k!r}")
                fv = float(v)
                if not math.isfinite(fv):
                    raise ValueError(f"Non-finite NMM flag value for {k!r}")
                vec[12 + _NMM_KEY_TO_IDX[key]] = max(0.0, min(1.0, fv))
        elif isinstance(nmm_flags, str):
            key = nmm_flags.strip()
            if key not in _NMM_KEY_TO_IDX:
                raise ValueError(f"Unknown NMM flag {nmm_flags!r}")
            vec[12 + _NMM_KEY_TO_IDX[key]] = 1.0
        else:
            items = list(nmm_flags)
            if items and all(isinstance(x, (bool, int, float)) for x in items):
                if len(items) != len(HKSL_NMM_FLAG_NAMES):
                    raise ValueError(
                        f"Numeric nmm_flags sequence must have length {len(HKSL_NMM_FLAG_NAMES)}, got {len(items)}"
                    )
                for idx, val in enumerate(items):
                    fv = float(val)
                    if not math.isfinite(fv):
                        raise ValueError("Non-finite NMM flag value")
                    vec[12 + idx] = max(0.0, min(1.0, fv))
            else:
                for item in items:
                    key = str(item).strip()
                    if key not in _NMM_KEY_TO_IDX:
                        raise ValueError(f"Unknown NMM flag {item!r}")
                    vec[12 + _NMM_KEY_TO_IDX[key]] = 1.0

    for base_off, slot_name, label in (
        (17, actor_locus, "actor_locus"),
        (24, recipient_locus, "recipient_locus"),
        (31, role_shift_locus, "role_shift_locus"),
    ):
        norm_slot = str(slot_name or "NONE").strip().upper()
        if norm_slot not in DISCOURSE_LOCUS_SLOTS:
            raise ValueError(f"Unknown {label} {slot_name!r}; expected one of {DISCOURSE_LOCUS_SLOTS}")
        vec[base_off + DISCOURSE_LOCUS_SLOTS.index(norm_slot)] = 1.0

    norm_rel = str(relation or "NONE").strip().upper()
    if norm_rel not in DISCOURSE_RELATIONS:
        raise ValueError(f"Unknown relation {relation!r}; expected one of {DISCOURSE_RELATIONS}")
    vec[38 + DISCOURSE_RELATIONS.index(norm_rel)] = 1.0

    return vec.to(device=device, dtype=dtype)


class DiTLoRALinear(nn.Linear):
    """Zero-dependency mergeable LoRA wrapper over ``nn.Linear`` (supports ``bias=True``)."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        *,
        rank: int = 16,
        alpha: float = 32.0,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        if rank < 1:
            raise ValueError(f"DiT LoRA rank must be positive, got {rank}")
        super().__init__(in_features, out_features, bias=bias, device=device, dtype=dtype)
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scale = self.alpha / float(self.rank)
        self.weight.requires_grad_(False)
        if self.bias is not None:
            self.bias.requires_grad_(False)
        self.lora_A = nn.Parameter(
            torch.empty((self.rank, in_features), device=self.weight.device, dtype=torch.float32)
        )
        self.lora_B = nn.Parameter(
            torch.zeros((out_features, self.rank), device=self.weight.device, dtype=torch.float32)
        )
        self.reset_lora_parameters()

    @torch.no_grad()
    def reset_lora_parameters(self) -> None:
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5.0))
        self.lora_B.zero_()

    @classmethod
    def from_linear(
        cls,
        linear: nn.Linear,
        *,
        rank: int = 16,
        alpha: float = 32.0,
    ) -> "DiTLoRALinear":
        if isinstance(linear, cls):
            if linear.rank != int(rank) or abs(linear.alpha - float(alpha)) > 1e-6:
                raise ValueError(
                    f"Existing DiTLoRALinear has rank={linear.rank}, alpha={linear.alpha} "
                    f"(requested rank={rank}, alpha={alpha})"
                )
            return linear
        if not isinstance(linear, nn.Linear):
            raise TypeError(f"Expected nn.Linear, got {type(linear).__name__}")
        wrapped = cls(
            linear.in_features,
            linear.out_features,
            bias=linear.bias is not None,
            rank=rank,
            alpha=alpha,
            device=linear.weight.device,
            dtype=linear.weight.dtype,
        )
        with torch.no_grad():
            wrapped.weight.copy_(linear.weight)
            if linear.bias is not None and wrapped.bias is not None:
                wrapped.bias.copy_(linear.bias)
        return wrapped

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        base_out = F.linear(input, self.weight, self.bias)
        delta = F.linear(F.linear(input.float(), self.lora_A.float()), self.lora_B.float())
        return base_out + (self.scale * delta).to(base_out.dtype)

    @torch.no_grad()
    def merge_and_unload(self) -> nn.Linear:
        """Fold ``scale * (lora_B @ lora_A)`` into a plain ``nn.Linear`` preserving exact weights."""
        merged = nn.Linear(
            self.in_features,
            self.out_features,
            bias=self.bias is not None,
            device=self.weight.device,
            dtype=self.weight.dtype,
        )
        delta = self.scale * (self.lora_B.float() @ self.lora_A.float())
        merged.weight.copy_((self.weight.float() + delta).to(self.weight.dtype))
        if self.bias is not None and merged.bias is not None:
            merged.bias.copy_(self.bias)
        return merged


def attach_dit_lora(model: nn.Module, rank: int = 16, alpha: float = 32.0) -> nn.Module:
    """Attach mergeable :class:`DiTLoRALinear` to ``blocks[*].{self_qkv,self_proj,fc1,fc2,adaLN_modulation.1}``."""
    raw = getattr(model, "_orig_mod", model)
    if not hasattr(raw, "blocks"):
        raise ValueError("Expected ChunkFlowMatchingHead with .blocks")
    for blk in raw.blocks:
        for attr in ("self_qkv", "self_proj", "fc1", "fc2"):
            setattr(blk, attr, DiTLoRALinear.from_linear(getattr(blk, attr), rank=rank, alpha=alpha))
        blk.adaLN_modulation[1] = DiTLoRALinear.from_linear(blk.adaLN_modulation[1], rank=rank, alpha=alpha)
    return model


def has_dit_lora(model: nn.Module) -> bool:
    """Return True if ``model`` currently contains any unmerged :class:`DiTLoRALinear` layers."""
    raw = getattr(model, "_orig_mod", model)
    return any(isinstance(m, DiTLoRALinear) for m in raw.modules())


@torch.no_grad()
def merge_dit_lora(model: nn.Module, *, inplace: bool = True) -> nn.Module:
    """Merge all :class:`DiTLoRALinear` layers back into plain ``nn.Linear`` (exact 177/181-tensor schema)."""
    target = model if inplace else copy.deepcopy(getattr(model, "_orig_mod", model))
    raw = getattr(target, "_orig_mod", target)
    for parent in raw.modules():
        for name, child in list(parent.named_children()):
            if isinstance(child, DiTLoRALinear):
                merged = child.merge_and_unload()
                if isinstance(parent, (nn.Sequential, nn.ModuleList)):
                    parent[int(name)] = merged
                else:
                    setattr(parent, name, merged)
    return target


@torch.no_grad()
def init_discourse_zero(model: nn.Module) -> nn.Module:
    """Zero ``discourse_proj[2].weight`` for exact 0-drift activation of 128D ``discourse_state``."""
    raw = getattr(model, "_orig_mod", model)
    if not hasattr(raw, "discourse_proj"):
        raise ValueError("Expected ChunkFlowMatchingHead with .discourse_proj")
    out_layer = raw.discourse_proj[2]
    out_layer.weight.zero_()
    if getattr(out_layer, "bias", None) is not None:
        out_layer.bias.zero_()
    return model


@dataclass
class CFMConfig:
    """Configuration for the ~30M-class Duration-Conditioned Chunk Flow Matching Head."""

    mode: CFMMode = "euclidean_fk"
    latent_dim: int = 112       # Used in euclidean_fk mode
    cond_dim: int = 2560        # Qwen3-4B hidden dimension (configurable)
    discourse_dim: int = 128    # Persistent discourse state h (loci, entities, role shifts)

    d_model: int = 384
    d_ff: int = 1280
    n_heads: int = 6
    num_layers: int = 8
    chunk_size: int = 6         # 6 frames @ 30 Hz = 200 ms streaming chunks; 0 = bidirectional
    dropout: float = 0.0
    rope_theta: float = 10_000.0

    min_duration_frames: int = 15
    max_duration_frames: int = 600
    duration_use_length_feature: bool = False
    anchor_dropout_prob: float = 0.25
    duration_noise_std: float = 0.08  # Imperfect duration conditioning hygiene during training

    so3_prior: SO3Prior = "uniform"
    so3_prior_std: float = 1.0
    caption_dropout_prob: float = 0.10
    latent_part_dims: tuple[int, int, int, int] | None = None

    pair_embedding_dim: int | None = None  # Training-only projection into frozen caption space

    # Phase 1C optional settings (backward-compatible defaults for legacy v2.1 checkpoints)
    first_chunk_frames: int | None = None
    window_frames: int | None = None
    latent_layout: Literal["4group", "6group"] = "4group"
    latent_6group_dims: tuple[int, int, int, int, int, int] = (32, 32, 32, 12, 3, 1)
    # Shortcut Flow Matching distillation settings (Frans et al., ICLR 2025 Shortcut Models)
    use_shortcut_step_embed: bool = False
    shortcut_distilled_cfg: bool = False
    shortcut_default_steps: int | None = None

    @property
    def state_in_dim(self) -> int:
        if self.mode == "euclidean_fk":
            return self.latent_dim
        if self.mode == "so3_tangent":
            return FRAME_FLAT_DIM  # 385: root(3) + rot6d(330) + face(52)
        raise ValueError(f"Unsupported CFM mode: {self.mode}")

    @property
    def velocity_out_dim(self) -> int:
        if self.mode == "euclidean_fk":
            return self.latent_dim
        if self.mode == "so3_tangent":
            return SO3_TANGENT_DIM  # 220: root_vel(3) + omega(165) + face_vel(52)
        raise ValueError(f"Unsupported CFM mode: {self.mode}")

    @classmethod
    def small(cls, mode: CFMMode = "euclidean_fk") -> "CFMConfig":
        """Compact ~1M-param configuration for fast CPU prototyping and unit tests."""
        return cls(
            mode=mode,
            cond_dim=128,
            discourse_dim=32,
            d_model=128,
            d_ff=256,
            n_heads=4,
            num_layers=2,
            chunk_size=6,
            dropout=0.0,
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CFMConfig":
        valid_keys = {f.name for f in fields(cls)}
        filtered = {k: v for k, v in data.items() if k in valid_keys}
        if isinstance(filtered.get("latent_part_dims"), list):
            filtered["latent_part_dims"] = tuple(filtered["latent_part_dims"])
        if isinstance(filtered.get("latent_6group_dims"), list):
            filtered["latent_6group_dims"] = tuple(filtered["latent_6group_dims"])
        return cls(**filtered)


def compute_minimal_pair_separation_loss(
    z_a: torch.Tensor, z_b: torch.Tensor, u_a: torch.Tensor, u_b: torch.Tensor,
    margin: float = 0.25,
) -> torch.Tensor:
    """P0-03 Bounded margin-only hinge for minimal-pair motion separation (FP32 island).

    Computes ``d = u_a - u_b``, ``gap = 0.5 * ||d||_2^2``, and:
        ``relu(margin * gap - z_a . d) + relu(margin * gap + z_b . d)``

    Properties:
      - Zero loss on aligned unit embeddings ``z_a = u_a, z_b = u_b`` for any cosine similarity
        (including ``cos = 0.97`` where ``gap = 0.03``).
      - Bounded gradient norm ``||dL/dz_a|| = ||d||_2`` (``0.044721`` at ``cos = 0.999``,
        shrinking smoothly to ``0`` rather than exploding by ``1 / gap``).
      - On orthogonal unit references (``||d||^2 = 2 -> gap = 1``), recovers exact ``2 * margin``
        collapse floor.
    """
    if not (z_a.shape == z_b.shape == u_a.shape == u_b.shape) or margin < 0:
        raise ValueError("Expected four identically shaped embeddings and a nonnegative margin")
    with _autocast_disabled(z_a):
        work_dtype = _work_float_dtype(z_a, z_b, u_a, u_b)
        d = u_a.to(work_dtype) - u_b.to(work_dtype)
        gap = 0.5 * (d * d).sum(dim=-1)
        a = (z_a.to(work_dtype) * d).sum(dim=-1)
        b = (z_b.to(work_dtype) * d).sum(dim=-1)
        eff_margin = float(margin) * gap
        return (F.relu(eff_margin - a) + F.relu(eff_margin + b)).mean()


def endpoint_physics_weight(t: torch.Tensor, floor: float = 0.05) -> torch.Tensor:
    """Clash 5: Endpoint-covering physics weight ``w_phys(t) = t^2 / max(1 - t, floor)``."""
    with _autocast_disabled(t):
        tf = t.to(_work_float_dtype(t))
        return tf.square() / (1.0 - tf).clamp(min=float(floor))


def c2_endpoint_displacement(
    r_t: torch.Tensor,
    R_t: torch.Tensor,
    f_t: torch.Tensor,
    r_tgt: torch.Tensor,
    R_tgt: torch.Tensor,
    f_tgt: torch.Tensor,
) -> torch.Tensor:
    """P0-03: Exact all-channel (220D) C2 endpoint displacement from state ``x_t`` to target ``x_1``."""
    with _autocast_disabled(r_t):
        work_dtype = _work_float_dtype(r_t, R_t, f_t, r_tgt, R_tgt, f_tgt)
        dr = r_tgt.to(work_dtype) - r_t.to(work_dtype)
        d_omega = so3_log(torch.matmul(R_t.to(work_dtype).transpose(-1, -2), R_tgt.to(work_dtype))).flatten(-2)
        df = f_tgt.to(work_dtype) - f_t.to(work_dtype)
        return torch.cat((dr, d_omega, df), dim=-1)


def c2_predicted_endpoint_displacement(v_hat: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    """P0-03: Predicted all-channel (220D) 1-step C2 endpoint displacement ``(1 - t) * v_hat``."""
    with _autocast_disabled(v_hat):
        work_dtype = _work_float_dtype(v_hat, t)
        tf = t.to(device=v_hat.device, dtype=work_dtype)
        if tf.ndim == 1:
            tf = tf.view(-1, 1, 1)
        elif tf.ndim == 2:
            tf = tf.unsqueeze(-1)
        return (1.0 - tf) * v_hat.to(work_dtype)


def _caption_mask(tokens: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
    if mask is None:
        return torch.ones(tokens.shape[:2], device=tokens.device, dtype=torch.bool)
    if mask.shape != tokens.shape[:2]:
        raise ValueError("Expected cond_mask of shape [B,L]")
    return mask.to(device=tokens.device, dtype=torch.bool)


def sinusoidal_embedding(values: torch.Tensor, dim: int, max_period: float = 10_000.0) -> torch.Tensor:
    """Create sinusoidal embeddings ``[..., dim]`` from scalar values ``[...]`` (FP32 island)."""
    orig_dtype = values.dtype
    with _autocast_disabled(values):
        half = dim // 2
        freqs = torch.exp(
            -math.log(max_period)
            * torch.arange(0, half, device=values.device, dtype=torch.float32)
            / max(half, 1)
        )
        args = values.float().unsqueeze(-1) * freqs
        emb = torch.cat((torch.cos(args), torch.sin(args)), dim=-1)
        if dim % 2 == 1:
            emb = torch.cat((emb, torch.zeros_like(emb[..., :1])), dim=-1)
    return emb.to(orig_dtype)


def make_tapered_stroke_mask(
    seq_len: int,
    stroke_start: int,
    stroke_end: int,
    taper_frames: int = 3,
    *,
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Construct a SignRR soft-core raised-cosine tapered stroke/hold mask ``[T, 1]``."""
    mask = torch.zeros(seq_len, device=device, dtype=dtype)
    s = max(0, min(stroke_start, seq_len))
    e = max(s, min(stroke_end, seq_len))
    mask[s:e] = 1.0

    if taper_frames > 0:
        for k in range(1, taper_frames + 1):
            idx = s - k
            if 0 <= idx < seq_len:
                progress = (taper_frames - k + 0.5) / taper_frames
                mask[idx] = 0.5 * (1.0 - math.cos(math.pi * progress))
        for k in range(taper_frames):
            idx = e + k
            if 0 <= idx < seq_len:
                progress = (taper_frames - k - 0.5) / taper_frames
                mask[idx] = 0.5 * (1.0 - math.cos(math.pi * progress))

    return mask.unsqueeze(-1)


# ---------------------------------------------------------------------------
# Clash 8: Exact Discrete-Ceil Censored Log-Normal Duration Model & Loss
# ---------------------------------------------------------------------------


def _log1mexp_neg(delta: torch.Tensor) -> torch.Tensor:
    """Numerically stable ``log(1 - exp(delta))`` for ``delta < 0``."""
    eps = 1e-15 if delta.dtype == torch.float64 else 1e-7
    d = delta.clamp(max=-eps)
    return torch.where(
        d > -math.log(2.0),
        torch.log((-torch.expm1(d)).clamp(min=1e-38)),
        torch.log1p((-torch.exp(d)).clamp(min=-1.0 + eps)),
    )


def discrete_lognormal_log_pmf(
    mu_log_d: torch.Tensor,
    log_std_log_d: torch.Tensor,
    target_frames: torch.Tensor,
) -> torch.Tensor:
    """Exact ``log P(D = d)`` for ``D = ceil(X), log X ~ N(mu, sigma^2)`` (FP32/FP64 island).

    Uses ``torch.special.log_ndtr`` with survival-tail symmetry ``Phi(-z_l) - Phi(-z_u)`` for
    ``z_l > 0``, remaining accurate and smoothly differentiable past ``z = +8``.
    """
    with _autocast_disabled(mu_log_d):
        work_dtype = _work_float_dtype(mu_log_d, log_std_log_d, target_frames)
        mu = mu_log_d.to(work_dtype)
        sigma = torch.exp(log_std_log_d.to(work_dtype))
        d = torch.ceil(target_frames.to(device=mu.device, dtype=work_dtype)).clamp(min=1.0)

        z_u = (torch.log(d) - mu) / sigma
        is_one = d <= 1.0
        d_prev = torch.where(is_one, torch.ones_like(d), d - 1.0)
        z_l = (torch.log(d_prev) - mu) / sigma

        lf_u = torch.special.log_ndtr(z_u)
        lf_l = torch.special.log_ndtr(z_l)
        log_p_left = lf_u + _log1mexp_neg(lf_l - lf_u)

        ls_l = torch.special.log_ndtr(-z_l)
        ls_u = torch.special.log_ndtr(-z_u)
        log_p_right = ls_l + _log1mexp_neg(ls_u - ls_l)

        log_p_ge2 = torch.where(z_l <= 0.0, log_p_left, log_p_right)
        return torch.where(is_one, lf_u, log_p_ge2)


def discrete_lognormal_hazard(
    mu_log_d: torch.Tensor,
    log_std_log_d: torch.Tensor,
    k_frames: torch.Tensor,
) -> torch.Tensor:
    """Exact discrete hazard ``h_k = P(D = k | D >= k) = [F(k) - F(k-1)] / [1 - F(k-1)]``."""
    with _autocast_disabled(mu_log_d):
        work_dtype = _work_float_dtype(mu_log_d, log_std_log_d, k_frames)
        mu = mu_log_d.to(work_dtype)
        sigma = torch.exp(log_std_log_d.to(work_dtype))
        k = torch.ceil(k_frames.to(device=mu.device, dtype=work_dtype)).clamp(min=1.0)
        log_pmf = discrete_lognormal_log_pmf(mu, log_std_log_d.to(work_dtype), k)
        is_one = k <= 1.0
        k_prev = torch.where(is_one, torch.ones_like(k), k - 1.0)
        log_surv_prev = torch.where(
            is_one,
            torch.zeros_like(k),
            torch.special.log_ndtr(-((torch.log(k_prev) - mu) / sigma)),
        )
        return torch.exp((log_pmf - log_surv_prev).clamp(max=0.0))


def _normalize_censor_codes(
    censor_type: torch.Tensor | Sequence[str] | str | None,
    shape: tuple[int, ...],
    device: torch.device,
) -> torch.Tensor:
    if censor_type is None:
        return torch.full(shape, CENSOR_COMPLETE, device=device, dtype=torch.long)
    if isinstance(censor_type, str):
        if censor_type not in _CENSOR_NAME_TO_CODE:
            raise ValueError(f"Unknown censor_type {censor_type!r}")
        return torch.full(shape, _CENSOR_NAME_TO_CODE[censor_type], device=device, dtype=torch.long)
    if isinstance(censor_type, torch.Tensor):
        return censor_type.to(device=device, dtype=torch.long).expand(shape)
    codes = []
    for item in censor_type:
        if isinstance(item, str):
            if item not in _CENSOR_NAME_TO_CODE:
                raise ValueError(f"Unknown censor_type {item!r}")
            codes.append(_CENSOR_NAME_TO_CODE[item])
        else:
            codes.append(int(item))
    return torch.tensor(codes, device=device, dtype=torch.long).reshape(shape)


def duration_nll(
    mu_log_d: torch.Tensor,
    log_std_log_d: torch.Tensor,
    target_frames: torch.Tensor,
    censor_type: torch.Tensor | Sequence[str] | str | None = None,
    *,
    valid_mask: torch.Tensor | None = None,
    reduction: Literal["mean", "none", "sum"] = "mean",
) -> torch.Tensor:
    """Clash 8: Exact discrete-ceil censored log-normal NLL via stable ``torch.special.log_ndtr``.

    Supports all four censoring regimes:
      - ``complete`` (0): ``-log(F(d) - F(d - 1))``
      - ``right_censored_gt`` (1): ``-log(1 - F(m))`` (confirmed continuation past ``m``)
      - ``lower_bound_ge`` (2): ``-log(1 - F(m - 1))`` (lower bound ``D >= m``)
      - ``interior_uninformative`` (3): weight ``0.0`` (interior crop without endpoint evidence)
    """
    with _autocast_disabled(mu_log_d):
        work_dtype = _work_float_dtype(mu_log_d, log_std_log_d, target_frames)
        mu = mu_log_d.to(work_dtype)
        log_std = log_std_log_d.to(work_dtype)
        sigma = torch.exp(log_std)
        m = torch.ceil(target_frames.to(device=mu.device, dtype=work_dtype)).clamp(min=1.0)
        codes = _normalize_censor_codes(censor_type, mu.shape, mu.device)

        # 0. Complete event: F(d) - F(d-1)
        log_p_complete = discrete_lognormal_log_pmf(mu, log_std, m)
        # 1. Confirmed continuation D > m: 1 - F(m) = Phi(-(log(m) - mu)/sigma)
        z_m = (torch.log(m) - mu) / sigma
        log_p_gt = torch.special.log_ndtr(-z_m)
        # 2. Lower bound D >= m: 1 - F(m - 1) (1.0 when m == 1)
        is_one = m <= 1.0
        m_prev = torch.where(is_one, torch.ones_like(m), m - 1.0)
        z_prev = (torch.log(m_prev) - mu) / sigma
        log_p_ge = torch.where(is_one, torch.zeros_like(z_prev), torch.special.log_ndtr(-z_prev))

        log_p = torch.where(
            codes == CENSOR_COMPLETE,
            log_p_complete,
            torch.where(
                codes == CENSOR_RIGHT_GT,
                log_p_gt,
                torch.where(codes == CENSOR_LOWER_GE, log_p_ge, torch.zeros_like(log_p_complete)),
            ),
        )
        nll = -log_p
        informative = (codes != CENSOR_INTERIOR_UNINFORMATIVE)
        if valid_mask is not None:
            informative = informative & valid_mask.to(device=mu.device, dtype=torch.bool)
        w = informative.to(work_dtype)
        nll_masked = torch.where(informative, nll, torch.zeros_like(nll))

        if reduction == "none":
            return nll_masked
        if reduction == "sum":
            return nll_masked.sum()
        if reduction == "mean":
            denom = w.sum()
            if denom.item() == 0.0:
                return (mu.sum() + log_std.sum()) * 0.0
            return nll_masked.sum() / denom.clamp(min=1.0)
        raise ValueError(f"Unsupported reduction {reduction!r}")


@dataclass
class DurationPrediction:
    """Predicted log-normal clip/phrase duration distribution ``p(D | x, h)`` in 30 Hz frames."""

    mean_frames: torch.Tensor      # [B] true E[X] = exp(mu + 0.5 * sigma^2) clamped to [min, max]
    mu_log_d: torch.Tensor         # [B]
    log_std_log_d: torch.Tensor    # [B]
    sampled_frames: torch.Tensor   # [B]
    median_frames: torch.Tensor | None = None  # [B] exact median exp(mu) clamped to [min, max]

    def __post_init__(self) -> None:
        if self.median_frames is None:
            self.median_frames = torch.exp(self.mu_log_d.float())


class DurationPredictor(nn.Module):
    """Explicit duration model ``p(D | x, h)`` over text/LLM hidden states and discourse state."""

    def __init__(
        self,
        d_model: int,
        min_frames: int = 15,
        max_frames: int = 600,
        use_length_feature: bool = False,
    ) -> None:
        super().__init__()
        self.min_frames = float(min_frames)
        self.max_frames = float(max_frames)
        self.use_length_feature = bool(use_length_feature)
        self.pool_query = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.pool_k = nn.Linear(d_model, d_model)
        self.pool_v = nn.Linear(d_model, d_model)
        in_dim = 2 * d_model + (2 if self.use_length_feature else 0)
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, d_model),
            nn.SiLU(),
            nn.Linear(d_model, 2),
        )
        # Initialize bias near log(90 frames) = ~3.0 seconds @ 30 Hz
        with torch.no_grad():
            self.mlp[-1].bias[0].fill_(math.log(90.0))
            self.mlp[-1].bias[1].fill_(-1.0)

    def forward(
        self,
        cond_hidden: torch.Tensor,
        discourse_hidden: torch.Tensor,
        cond_mask: torch.Tensor | None = None,
        *,
        sample: bool = False,
        generator: torch.Generator | None = None,
    ) -> DurationPrediction:
        B, L, D = cond_hidden.shape
        valid = _caption_mask(cond_hidden, cond_mask)
        has_text = valid.any(-1, keepdim=True)
        # An empty sequence and an all-masked row both receive one finite dummy key.
        hidden = F.pad(cond_hidden.masked_fill(~valid[..., None], 0), (0, 0, 1, 0))
        safe = torch.cat((~has_text, valid), dim=-1)
        q = self.pool_query.expand(B, 1, D)
        scores = (q @ self.pool_k(hidden).transpose(-1, -2)) / math.sqrt(D)
        weights = F.softmax(scores.masked_fill(~safe[:, None, :], -torch.inf), dim=-1)
        pooled = (weights @ self.pool_v(hidden)).squeeze(1).masked_fill(~has_text, 0)

        if self.use_length_feature:
            valid_len = valid.float().sum(dim=-1, keepdim=True)
            len_feats = torch.cat(
                (torch.log1p(valid_len), (valid_len / 64.0).clamp(max=4.0)), dim=-1
            ).to(pooled.dtype)
            mlp_in = torch.cat((pooled, discourse_hidden, len_feats), dim=-1)
        else:
            mlp_in = torch.cat((pooled, discourse_hidden), dim=-1)

        raw_params = self.mlp(mlp_in)
        with _autocast_disabled(raw_params):
            params = raw_params.float()
            mu_log_d = params[..., 0].clamp(math.log(self.min_frames), math.log(self.max_frames))
            log_std = params[..., 1].clamp(-3.0, 1.0)
            sigma = torch.exp(log_std)

            # Clash 8 fix: distinct exact median exp(mu) vs true log-normal mean exp(mu + 0.5*sigma^2)
            median_frames = torch.exp(mu_log_d).clamp(self.min_frames, self.max_frames)
            mean_frames = torch.exp(mu_log_d + 0.5 * sigma * sigma).clamp(self.min_frames, self.max_frames)
            if sample:
                eps = torch.randn(mu_log_d.shape, device=mu_log_d.device, dtype=mu_log_d.dtype, generator=generator)
                sampled = torch.exp(mu_log_d + sigma * eps).clamp(self.min_frames, self.max_frames)
            else:
                sampled = median_frames

        return DurationPrediction(
            mean_frames=mean_frames,
            mu_log_d=mu_log_d,
            log_std_log_d=log_std,
            sampled_frames=sampled,
            median_frames=median_frames,
        )

    @staticmethod
    def loss(
        pred: DurationPrediction,
        target_frames: torch.Tensor,
        *,
        censor_type: torch.Tensor | Sequence[str] | str | None = None,
        valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Exact discrete-ceil censored log-normal NLL on target duration in 30 Hz frames."""
        return duration_nll(
            pred.mu_log_d,
            pred.log_std_log_d,
            target_frames,
            censor_type=censor_type,
            valid_mask=valid_mask,
            reduction="mean",
        ).to(pred.mu_log_d.dtype)


def _modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    if shift.ndim == 2:
        return x * (1.0 + scale.unsqueeze(1)) + shift.unsqueeze(1)
    return x * (1.0 + scale) + shift


def _expand_gate(gate: torch.Tensor) -> torch.Tensor:
    return gate.unsqueeze(1) if gate.ndim == 2 else gate


@dataclass
class HistoryKVCache:
    """Clash 1: Invariant committed-history KV cache (encoded once at ``t_hist = 1.0``, ``W = 120``)."""

    layers: list[tuple[torch.Tensor, torch.Tensor]] = field(default_factory=list)
    positions: torch.Tensor | None = None   # [L_hist] int64 absolute frame indices
    valid_mask: torch.Tensor | None = None  # [B, L_hist] bool
    window_frames: int | None = 120
    next_frame_offset: int = 0
    uncond: "HistoryKVCache | None" = None  # Optional parallel unconditional cache for CFG

    @property
    def num_cached_frames(self) -> int:
        if not self.layers:
            return 0
        return int(self.layers[0][0].shape[2])

    def reset(self) -> None:
        self.layers.clear()
        self.positions = None
        self.valid_mask = None
        self.next_frame_offset = 0
        if self.uncond is not None:
            self.uncond.reset()

    def append_and_evict(
        self,
        new_layers: list[tuple[torch.Tensor, torch.Tensor]],
        new_positions: torch.Tensor,
        new_valid: torch.Tensor,
    ) -> None:
        """Append committed chunk ``(K, V)`` and evict frames beyond ``window_frames - 1``."""
        if not self.layers:
            self.layers = [(k.detach(), v.detach()) for k, v in new_layers]
            self.positions = new_positions.detach()
            self.valid_mask = new_valid.detach()
        else:
            assert self.positions is not None and self.valid_mask is not None
            self.layers = [
                (torch.cat((pk, nk.detach()), dim=2), torch.cat((pv, nv.detach()), dim=2))
                for (pk, pv), (nk, nv) in zip(self.layers, new_layers, strict=True)
            ]
            self.positions = torch.cat((self.positions, new_positions.detach()), dim=0)
            self.valid_mask = torch.cat((self.valid_mask, new_valid.detach()), dim=1)

        if new_positions.numel() > 0:
            self.next_frame_offset = max(self.next_frame_offset, int(new_positions[-1].item()) + 1)

        if self.window_frames is not None and self.window_frames >= 1:
            max_keep = max(0, int(self.window_frames) - 1)
            cur_len = self.num_cached_frames
            if cur_len > max_keep:
                keep_slice = slice(cur_len - max_keep, cur_len)
                self.layers = [(k[:, :, keep_slice, :], v[:, :, keep_slice, :]) for k, v in self.layers]
                assert self.positions is not None and self.valid_mask is not None
                self.positions = self.positions[keep_slice]
                self.valid_mask = self.valid_mask[:, keep_slice]


class AdaLNZeroDiTBlock(nn.Module):
    """Chunk-streaming DiT block with AdaLN-Zero modulation, RoPE self-attn, and cross-attn."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        dropout: float = 0.0,
        rope_theta: float = 10_000.0,
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads})")
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.dropout = dropout
        self.rope_theta = rope_theta

        # Self-attention
        self.norm1 = nn.LayerNorm(d_model, elementwise_affine=False, eps=1e-6)
        self.self_qkv = nn.Linear(d_model, 3 * d_model)
        self.self_proj = nn.Linear(d_model, d_model)

        # Cross-attention to text / LLM conditioning tokens
        self.norm2 = nn.LayerNorm(d_model, elementwise_affine=False, eps=1e-6)
        self.cond_norm = nn.LayerNorm(d_model, eps=1e-6)
        self.cross_q = nn.Linear(d_model, d_model)
        self.cross_kv = nn.Linear(d_model, 2 * d_model)
        self.cross_proj = nn.Linear(d_model, d_model)

        # Feed-forward
        self.norm3 = nn.LayerNorm(d_model, elementwise_affine=False, eps=1e-6)
        self.fc1 = nn.Linear(d_model, d_ff)
        self.fc2 = nn.Linear(d_ff, d_model)
        self.drop = nn.Dropout(dropout)

        # AdaLN-Zero: 9 modulation vectors (shift, scale, gate) x (self-attn, cross-attn, FFN)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(d_model, 9 * d_model),
        )
        with torch.no_grad():
            self.adaLN_modulation[1].weight.zero_()
            self.adaLN_modulation[1].bias.zero_()
            for gate_slot in (2, 5, 8):
                self.adaLN_modulation[1].bias[gate_slot * d_model : (gate_slot + 1) * d_model].fill_(1e-2)

    def forward(
        self,
        x: torch.Tensor,
        c_global: torch.Tensor,
        cond_hidden: torch.Tensor,
        self_attn_mask: torch.Tensor,
        cross_attn_mask: torch.Tensor | None = None,
        has_text: torch.Tensor | None = None,
        *,
        past_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        position_offset: int = 0,
        return_kv: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        B, T, D = x.shape
        L = cond_hidden.shape[1]
        (
            shift_sa, scale_sa, gate_sa,
            shift_ca, scale_ca, gate_ca,
            shift_ff, scale_ff, gate_ff,
        ) = self.adaLN_modulation(c_global).chunk(9, dim=-1)

        # 1. Chunk-causal RoPE self-attention (with optional invariant history KV cache)
        h = _modulate(self.norm1(x), shift_sa, scale_sa)
        qkv = self.self_qkv(h).reshape(B, T, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(dim=0)
        q = _apply_rope(q, theta=self.rope_theta, position_offset=position_offset)
        k = _apply_rope(k, theta=self.rope_theta, position_offset=position_offset)
        cur_kv = (k, v)
        if past_kv is not None:
            k_all = torch.cat((past_kv[0], k), dim=2)
            v_all = torch.cat((past_kv[1], v), dim=2)
        else:
            k_all, v_all = k, v
        sa = F.scaled_dot_product_attention(
            q,
            k_all,
            v_all,
            attn_mask=self_attn_mask,
            dropout_p=self.dropout if self.training else 0.0,
        )
        sa = sa.transpose(1, 2).reshape(B, T, D)
        x = x + _expand_gate(gate_sa) * self.drop(self.self_proj(sa))

        # 2. Cross-attention to text / LLM conditioning tokens
        hq = _modulate(self.norm2(x), shift_ca, scale_ca)
        hc = self.cond_norm(cond_hidden)
        cq = self.cross_q(hq).reshape(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        ckv = self.cross_kv(hc).reshape(B, L, 2, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        ck, cv = ckv.unbind(dim=0)
        ca = F.scaled_dot_product_attention(
            cq,
            ck,
            cv,
            attn_mask=cross_attn_mask,
            dropout_p=self.dropout if self.training else 0.0,
        )
        ca = ca.transpose(1, 2).reshape(B, T, D)
        residual = self.cross_proj(ca)
        if has_text is not None:
            residual = residual.masked_fill(~has_text[:, None, None], 0)
        x = x + _expand_gate(gate_ca) * self.drop(residual)

        # 3. Feed-forward network
        hf = _modulate(self.norm3(x), shift_ff, scale_ff)
        ff = self.fc2(self.drop(F.gelu(self.fc1(hf))))
        x = x + _expand_gate(gate_ff) * self.drop(ff)
        if return_kv:
            return x, cur_kv
        return x


@dataclass
class CFMSampleOutput:
    """Output of multi-step ODE sampling from :class:`ChunkFlowMatchingHead`."""

    duration_frames: torch.Tensor           # [B]
    latents: torch.Tensor | None = None     # [B, T, 112] in euclidean_fk mode
    root_xyz: torch.Tensor | None = None    # [B, T, 3]
    rot6d: torch.Tensor | None = None       # [B, T, 55, 6]
    rot_mats: torch.Tensor | None = None    # [B, T, 55, 3, 3] orthonormal SO(3)
    face_weights: torch.Tensor | None = None  # [B, T, 52] in [0, 1]


@dataclass
class FlowForcingSchedule:
    """Clash 1: ``50/35/15`` Flow Forcing per-frame timestep schedule & branch assignments."""

    t_frames: torch.Tensor          # [B, T] float32 in (0, 1]
    loss_mask: torch.Tensor         # [B, T] bool (True where velocity loss is supervised)
    history_mask: torch.Tensor      # [B, T] bool (True on committed t_hist=1.0 prefix frames)
    use_rollout_history: torch.Tensor  # [B] bool (True on the 50% detached-rollout half of 35% branch)
    branch_id: torch.Tensor         # [B] int64: 0=full_noise(50%), 1=prefix_clean(17.5%), 2=prefix_rollout(17.5%), 3=per_chunk(15%)


def sample_flow_forcing_schedule(
    chunk_ids: torch.Tensor,
    batch_size: int,
    *,
    probs: tuple[float, float, float] = (0.50, 0.35, 0.15),
    rollout_fraction: float = 0.50,
    t_min: float = 1e-4,
    t_max: float = 1.0 - 1e-4,
    device: torch.device | str | None = None,
    generator: torch.Generator | None = None,
) -> FlowForcingSchedule:
    """Clash 1: Sample a ``50/35/15`` Flow Forcing training mixture schedule.

    Branches:
      - ``50%`` (``branch_id = 0``): full-sequence OT-CFM with shared ``t_b ~ U(0, 1)``.
      - ``35%``: prefix streaming branch splitting at a random chunk boundary ``c >= 1``:
          * Prefix chunks ``< c`` receive ``t_hist = 1.0`` (``history_mask = True``), split
            ``50/50`` between clean GT history (``branch_id = 1``) and detached rollout history
            (``branch_id = 2``, ``use_rollout_history = True``) for contraction ``rho < 1``.
          * Suffix chunks ``>= c`` receive noisy ``t_b ~ U(0, 1)`` (``loss_mask = True``).
      - ``15%`` (``branch_id = 3``): independent noise level ``t_{b,c} ~ U(0, 1)`` per chunk.
    """
    p_full, p_prefix, p_chunk = probs
    if abs((p_full + p_prefix + p_chunk) - 1.0) > 1e-5 or min(probs) < 0.0:
        raise ValueError(f"Expected nonnegative probs summing to 1.0, got {probs}")
    dev = chunk_ids.device if device is None else torch.device(device)
    cid = chunk_ids.to(device=dev, dtype=torch.long)
    if cid.ndim == 1:
        cid = cid.unsqueeze(0).expand(batch_size, -1)
    B, T = cid.shape
    num_chunks = int(cid.max().item()) + 1 if T > 0 else 1

    u_branch = torch.rand(B, device=dev, dtype=torch.float32, generator=generator)
    u_roll = torch.rand(B, device=dev, dtype=torch.float32, generator=generator)
    t_global = torch.rand(B, device=dev, dtype=torch.float32, generator=generator).clamp(t_min, t_max)

    t_frames = t_global.unsqueeze(1).expand(B, T).clone()
    loss_mask = torch.ones((B, T), device=dev, dtype=torch.bool)
    history_mask = torch.zeros((B, T), device=dev, dtype=torch.bool)
    use_rollout = torch.zeros((B,), device=dev, dtype=torch.bool)
    branch_id = torch.zeros((B,), device=dev, dtype=torch.long)

    for b in range(B):
        ub = float(u_branch[b].item())
        if ub < p_full or num_chunks < 2:
            branch_id[b] = 0
        elif ub < p_full + p_prefix:
            # Choose random split chunk in [1, num_chunks - 1]
            c_split = int(torch.randint(1, num_chunks, (1,), device=dev, generator=generator).item())
            is_hist = cid[b] < c_split
            history_mask[b] = is_hist
            loss_mask[b] = ~is_hist
            t_frames[b] = torch.where(is_hist, torch.ones_like(t_frames[b]), t_frames[b])
            if float(u_roll[b].item()) < rollout_fraction:
                use_rollout[b] = True
                branch_id[b] = 2
            else:
                branch_id[b] = 1
        else:
            branch_id[b] = 3
            t_per_c = torch.rand(num_chunks, device=dev, dtype=torch.float32, generator=generator).clamp(t_min, t_max)
            t_frames[b] = t_per_c[cid[b]]

    return FlowForcingSchedule(
        t_frames=t_frames,
        loss_mask=loss_mask,
        history_mask=history_mask,
        use_rollout_history=use_rollout,
        branch_id=branch_id,
    )


def compute_anchored_shortcut_loss(
    student_fn: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor],
    teacher_cfg_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    x_t: torch.Tensor | None = None,
    t: torch.Tensor | None = None,
    *,
    z0: torch.Tensor | None = None,
    z1: torch.Tensor | None = None,
    target_student_fn: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor] | None = None,
    anchor_step: float = 1.0 / 16.0,
    bootstrap_steps: tuple[float, ...] = (1.0 / 8.0, 1.0 / 4.0, 1.0 / 2.0),
    anchor_weight: float = 1.0,
    bootstrap_weight: float = 1.0,
    mask: torch.Tensor | None = None,
    generator: torch.Generator | None = None,
) -> dict[str, torch.Tensor]:
    """Clash 1: CFG-distilled anchored shortcut flow matching loss.

    When endpoints ``(z0, z1)`` are supplied, constructs separate linear-path states
    ``x_anc = (1 - t_anc) * z0 + t_anc * z1`` and ``x_boot = (1 - t_boot) * z0 + t_boot * z1``
    matched to each announced timestep, while preserving pure initial noise ``z0`` in any
    unobserved dimensions (``mask <= 0``), including through ``x_mid``. Legacy single-state
    ``x_t`` remains accepted for API compatibility when ``z0`` and ``z1`` are omitted.

    - **Anchor loss** (``h = 1/16``): distills frozen CFG teacher velocity
      ``v_cfg(x_anc, t_anc)`` at ``t_anc <= 1 - h``.
    - **Self-consistency bootstrap loss** (``h in bootstrap_steps``): matches
      ``student(x_boot, t_boot, h)`` against the mean of two detached ``h/2`` velocities
      ``0.5 * (v_1 + v_2)`` (evaluated with ``target_student_fn`` when given, else
      ``student_fn``) with strict ``t_boot + h <= 1.0`` enforcement.
    """
    if t is None:
        raise ValueError("t must be provided")
    if (z0 is None) != (z1 is None):
        raise ValueError("z0 and z1 must either both be provided or both be None")
    use_endpoints = z0 is not None and z1 is not None
    if use_endpoints:
        assert z0 is not None and z1 is not None
        if x_t is not None:
            raise ValueError("Provide either (z0, z1) endpoints or legacy x_t, not both")
        if z0.shape != z1.shape:
            raise ValueError(f"z0 and z1 must have identical shapes, got {tuple(z0.shape)} vs {tuple(z1.shape)}")
        ref = z0
    else:
        if x_t is None:
            raise ValueError("Either (z0, z1) endpoints or x_t must be provided")
        ref = x_t
    if not (0.0 <= float(anchor_step) <= 1.0):
        raise ValueError(f"anchor_step must lie in [0, 1], got {anchor_step}")
    if len(bootstrap_steps) == 0 or any(not (0.0 < float(h) <= 1.0) for h in bootstrap_steps):
        raise ValueError(f"bootstrap_steps must be non-empty with values in (0, 1], got {bootstrap_steps}")

    with _autocast_disabled(ref):
        B = ref.shape[0]
        device = ref.device
        in_dtype = ref.dtype
        view_shape = (B, *([1] * (ref.ndim - 1)))
        tf = t.reshape(B).to(device=device, dtype=torch.float32)

        m_eff: torch.Tensor | None = None
        active: torch.Tensor | None = None
        if mask is not None:
            m = mask.to(device=device, dtype=torch.float32)
            if not torch.isfinite(m).all() or (m < 0.0).any():
                raise ValueError("mask must be finite and non-negative")
            while m.ndim < ref.ndim:
                m = m.unsqueeze(-1)
            m = m.expand_as(ref)
            active = m > 0.0
            m_eff = torch.where(active, m, torch.zeros_like(m))

        z0_f: torch.Tensor | None = None
        z1_obs: torch.Tensor | None = None
        if use_endpoints:
            assert z0 is not None and z1 is not None
            z0_f = z0.to(device=device, dtype=torch.float32)
            z1_f = z1.to(device=device, dtype=torch.float32)
            z1_obs = torch.where(active, z1_f, torch.zeros_like(z1_f)) if active is not None else z1_f

        def _interp_state(t_vec: torch.Tensor) -> torch.Tensor:
            if not use_endpoints:
                assert x_t is not None
                return x_t
            assert z0_f is not None and z1_obs is not None
            tv = t_vec.view(view_shape)
            blended = (1.0 - tv) * z0_f + tv * z1_obs
            state_f = torch.where(active, blended, z0_f) if active is not None else blended
            return state_f.to(in_dtype)

        # 1. Anchor term at h = anchor_step, enforcing t_anc + h <= 1.0 with matched x_anc
        h_anc = torch.full((B,), float(anchor_step), device=device, dtype=torch.float32)
        t_anc = tf.clamp(0.0, 1.0 - float(anchor_step))
        x_anc = _interp_state(t_anc)
        with torch.no_grad():
            v_teacher = teacher_cfg_fn(x_anc, t_anc).detach().float()
        v_student_anc = student_fn(x_anc, t_anc, h_anc).float()

        # 2. Bootstrap self-consistency at h in bootstrap_steps, strictly t_boot + h <= 1.0 with matched x_boot
        step_choices = torch.tensor(bootstrap_steps, device=device, dtype=torch.float32)
        pick = torch.randint(0, len(bootstrap_steps), (B,), device=device, generator=generator)
        h_boot = step_choices[pick]  # [B]
        # Rescale/clamp t into [0, 1 - h_boot] so t_boot + h_boot <= 1.0 strictly
        t_boot = (tf.clamp(0.0, 1.0) * (1.0 - h_boot)).clamp(min=0.0)
        x_boot = _interp_state(t_boot)
        h_half = 0.5 * h_boot
        boot_target_fn = student_fn if target_student_fn is None else target_student_fn
        with torch.no_grad():
            v1 = boot_target_fn(x_boot, t_boot, h_half).detach().float()
            x_mid_f = x_boot.float() + h_half.view(view_shape) * v1
            if active is not None:
                unobs_state = z0_f if use_endpoints else x_boot.float()
                assert unobs_state is not None
                x_mid_f = torch.where(active, x_mid_f, unobs_state)
            v2 = boot_target_fn(x_mid_f.to(in_dtype), t_boot + h_half, h_half).detach().float()
            v_target_boot = 0.5 * (v1 + v2)
        v_student_boot = student_fn(x_boot, t_boot, h_boot).float()

        if active is not None and m_eff is not None:
            zeros = torch.zeros_like(v_student_anc)
            v_teacher_obs = torch.where(active, v_teacher, zeros)
            v_target_boot_obs = torch.where(active, v_target_boot, zeros)
            anc_diff = torch.where(active, v_student_anc - v_teacher_obs, zeros)
            boot_diff = torch.where(active, v_student_boot - v_target_boot_obs, zeros)
            denom = m_eff.sum().clamp(min=1.0)
            anc_loss = (anc_diff.square() * m_eff).sum() / denom
            boot_loss = (boot_diff.square() * m_eff).sum() / denom
        else:
            anc_loss = (v_student_anc - v_teacher).square().mean()
            boot_loss = (v_student_boot - v_target_boot).square().mean()

        total = float(anchor_weight) * anc_loss + float(bootstrap_weight) * boot_loss
        return {
            "total": total,
            "anchor_loss": anc_loss,
            "bootstrap_loss": boot_loss,
            "t_anchor": t_anc,
            "t_bootstrap": t_boot,
            "h_bootstrap": h_boot,
        }


def compute_c1_channel_mask(
    bone_mask: torch.Tensor | None,
    face_mask: torch.Tensor | None,
    batch_shape: tuple[int, int],
    device: torch.device,
    dtype: torch.dtype,
    *,
    vae: MotionVAE | None = None,
    latent_dim: int = 112,
    latent_layout: Literal["4group", "6group"] = "4group",
    latent_6group_dims: tuple[int, int, int, int, int, int] = (32, 32, 32, 12, 3, 1),
) -> torch.Tensor | None:
    """Clash 3: Build per-channel C1 latent observability mask (strictly excluding bones 22..24 from body!).

    - In ``6group`` mode (112D = 32+32+32+12+3+1): enforces complete group support ``s_j = all(m_j)``:
        * ``body``       : ``bm[..., :22].all(-1)`` (NEVER bones 22..24!)
        * ``left_hand``  : ``bm[..., 9] & bm[..., 25:40].all(-1)``
        * ``right_hand`` : ``bm[..., 13] & bm[..., 40:55].all(-1)``
        * ``upper_face`` : ``bm[..., 24] & fm[..., UPPER_FACE_ARKIT_INDICES].all(-1)``
        * ``gaze``       : ``bm[..., 22] & bm[..., 23] & fm[..., GAZE_ARKIT_INDICES].all(-1)``
        * ``tongue``     : ``fm[..., 51]``
    - In ``4group`` mode (legacy): fixes ``body_obs`` to check ONLY ``bm[..., :22]`` (NEVER 22..24)
      and requires complete face observation for direct 16D face latent supervision so 1 observed
      brow bit does not activate all 16 face latents.
    """
    if bone_mask is None and face_mask is None:
        return None
    B, T = batch_shape
    base_vae = getattr(vae, "vae", vae) if vae is not None else None
    eff_layout = latent_layout
    if base_vae is not None and hasattr(base_vae, "config"):
        eff_layout = getattr(base_vae.config, "latent_layout", latent_layout)

    bm = _normalize_bone_mask(bone_mask, (B, T), NUM_BONES, device, torch.float32) > 0.5  # [B, T, 55]
    if face_mask is not None:
        fm = _normalize_face_mask(
            face_mask, torch.zeros((B, T, NUM_FACE_CHANNELS), device=device, dtype=torch.float32), None
        ) > 0.5
    else:
        fm = torch.ones((B, T, NUM_FACE_CHANNELS), device=device, dtype=torch.bool)

    if eff_layout == "6group":
        if base_vae is not None and hasattr(base_vae, "config"):
            c = base_vae.config
            g_dims = (
                int(c.body_latent_dim),
                int(c.lh_latent_dim),
                int(c.rh_latent_dim),
                int(c.upper_face_latent_dim),
                int(c.gaze_latent_dim),
                int(c.tongue_latent_dim),
            )
        else:
            g_dims = latent_6group_dims
        if sum(g_dims) != latent_dim:
            return None

        # Complete support s_j per group; body strictly checks bones 0..21 ONLY!
        body_obs = (bm[..., :22].all(dim=-1, keepdim=True) if bone_mask is not None else torch.ones((B, T, 1), device=device, dtype=torch.bool))
        lh_obs = (
            (bm[..., 9:10] & bm[..., 25:40].all(dim=-1, keepdim=True))
            if bone_mask is not None
            else torch.ones((B, T, 1), device=device, dtype=torch.bool)
        )
        rh_obs = (
            (bm[..., 13:14] & bm[..., 40:55].all(dim=-1, keepdim=True))
            if bone_mask is not None
            else torch.ones((B, T, 1), device=device, dtype=torch.bool)
        )
        jaw_obs = bm[..., 24:25] if bone_mask is not None else torch.ones((B, T, 1), device=device, dtype=torch.bool)
        eye_obs = (bm[..., 22:23] & bm[..., 23:24]) if bone_mask is not None else torch.ones((B, T, 1), device=device, dtype=torch.bool)
        uf_obs = jaw_obs & fm[..., list(UPPER_FACE_ARKIT_INDICES)].all(dim=-1, keepdim=True)
        gaze_obs = eye_obs & fm[..., list(GAZE_ARKIT_INDICES)].all(dim=-1, keepdim=True)
        tongue_obs = fm[..., TONGUE_ARKIT_INDEX : TONGUE_ARKIT_INDEX + 1]

        return torch.cat(
            (
                body_obs.to(dtype).expand(B, T, g_dims[0]),
                lh_obs.to(dtype).expand(B, T, g_dims[1]),
                rh_obs.to(dtype).expand(B, T, g_dims[2]),
                uf_obs.to(dtype).expand(B, T, g_dims[3]),
                gaze_obs.to(dtype).expand(B, T, g_dims[4]),
                tongue_obs.to(dtype).expand(B, T, g_dims[5]),
            ),
            dim=-1,
        )

    # Legacy 4-group layout (with fixed body_obs = bm[..., :22].any(-1) and complete face_obs)
    if base_vae is not None and hasattr(base_vae, "config"):
        b_dims = (
            int(base_vae.config.body_latent_dim),
            int(base_vae.config.lh_latent_dim),
            int(base_vae.config.rh_latent_dim),
            int(base_vae.config.effective_face_latent_dim),
        )
    elif latent_dim == 112:
        b_dims = (32, 32, 32, 16)
    else:
        return None
    if sum(b_dims) != latent_dim:
        return None

    # Clash 3 fix: body_obs ONLY checks bones 0..21 (NEVER 22, 23, 24)!
    body_obs = (bm[..., :22].any(dim=-1, keepdim=True) if bone_mask is not None else torch.ones((B, T, 1), device=device, dtype=torch.bool))
    lh_obs = (
        (bm[..., 9:10] & bm[..., 25:40].any(dim=-1, keepdim=True))
        if bone_mask is not None
        else torch.ones((B, T, 1), device=device, dtype=torch.bool)
    )
    rh_obs = (
        (bm[..., 13:14] & bm[..., 40:55].any(dim=-1, keepdim=True))
        if bone_mask is not None
        else torch.ones((B, T, 1), device=device, dtype=torch.bool)
    )
    face_bones_obs = bm[..., 22:25].all(dim=-1, keepdim=True) if bone_mask is not None else torch.ones((B, T, 1), device=device, dtype=torch.bool)
    face_obs = face_bones_obs & fm.all(dim=-1, keepdim=True)

    return torch.cat(
        (
            body_obs.to(dtype).expand(B, T, b_dims[0]),
            lh_obs.to(dtype).expand(B, T, b_dims[1]),
            rh_obs.to(dtype).expand(B, T, b_dims[2]),
            face_obs.to(dtype).expand(B, T, b_dims[3]),
        ),
        dim=-1,
    )


class ChunkFlowMatchingHead(nn.Module):
    """Stage 2 Duration-Conditioned Chunk Flow Matching Head (C1 Euclidean+FK & C2 SO(3) Tangent)."""

    def __init__(self, config: CFMConfig | None = None) -> None:
        super().__init__()
        self.config = config or CFMConfig()
        c = self.config
        D = c.d_model

        # Conditioning projections
        self.motion_criterion = OpenDeafMotionLoss()
        self.null_cond_token = nn.Parameter(torch.randn(1, 1, D) * 0.02)
        self.cond_proj = nn.Linear(c.cond_dim, D)
        self.discourse_proj = nn.Sequential(
            nn.Linear(c.discourse_dim, D),
            nn.SiLU(),
            nn.Linear(D, D, bias=False),
        )
        self.null_discourse = nn.Parameter(torch.zeros(1, D))

        # Explicit duration predictor p(D | x, h)
        self.duration_predictor = DurationPredictor(
            d_model=D,
            min_frames=c.min_duration_frames,
            max_frames=c.max_duration_frames,
            use_length_feature=c.duration_use_length_feature,
        )

        # Global conditioning encoders: timestep t + log-duration D
        self.time_mlp = nn.Sequential(
            nn.Linear(D, D),
            nn.SiLU(),
            nn.Linear(D, D),
        )
        self.duration_mlp = nn.Sequential(
            nn.Linear(D, D),
            nn.SiLU(),
            nn.Linear(D, D),
        )
        self.step_size_mlp: nn.Sequential | None = None
        if c.use_shortcut_step_embed:
            self.step_size_mlp = nn.Sequential(
                nn.Linear(D, D),
                nn.SiLU(),
                nn.Linear(D, D),
            )
            with torch.no_grad():
                # Zero-init output projection so student(x, t, h) == teacher(x, t) at step 0!
                self.step_size_mlp[2].weight.zero_()
                self.step_size_mlp[2].bias.zero_()
        self.phase_proj = nn.Linear(D, D)

        # Motion state + SignRR soft-core anchor input projection:
        # concatenates [state_t, masked_anchor, anchor_mask] -> 3 * state_in_dim
        self.in_proj = nn.Linear(3 * c.state_in_dim, D)

        # DiT / AdaLN-Zero blocks
        self.blocks = nn.ModuleList(
            [
                AdaLNZeroDiTBlock(
                    d_model=D,
                    n_heads=c.n_heads,
                    d_ff=c.d_ff,
                    dropout=c.dropout,
                    rope_theta=c.rope_theta,
                )
                for _ in range(c.num_layers)
            ]
        )

        # Final AdaLN-Zero output head
        self.final_norm = nn.LayerNorm(D, elementwise_affine=False, eps=1e-6)
        self.final_adaLN = nn.Sequential(
            nn.SiLU(),
            nn.Linear(D, 2 * D),
        )
        self.out_proj = nn.Linear(D, c.velocity_out_dim)
        self.pair_projection = (
            nn.Linear(c.velocity_out_dim, c.pair_embedding_dim, bias=False)
            if c.pair_embedding_dim is not None
            else None
        )
        with torch.no_grad():
            self.final_adaLN[1].weight.zero_()
            self.final_adaLN[1].bias.zero_()
            nn.init.normal_(self.out_proj.weight, mean=0.0, std=0.01)
            self.out_proj.bias.zero_()

    def _encode_discourse(
        self,
        batch_size: int,
        discourse_state: torch.Tensor | None,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        base = self.null_discourse.to(device=device, dtype=dtype).expand(batch_size, -1)
        if discourse_state is None:
            return base
        ds = discourse_state.to(device=device, dtype=dtype)
        active = (ds.abs().sum(dim=-1, keepdim=True) > 0).to(dtype)
        return base + active * self.discourse_proj(ds)

    def predict_duration(
        self,
        cond_tokens: torch.Tensor,
        discourse_state: torch.Tensor | None = None,
        cond_mask: torch.Tensor | None = None,
        *,
        sample: bool = False,
        generator: torch.Generator | None = None,
    ) -> DurationPrediction:
        """Predict duration distribution ``p(D | x, h)`` in 30 Hz frames."""
        valid = _caption_mask(cond_tokens, cond_mask)
        cond_hidden = self.cond_proj(cond_tokens.masked_fill(~valid[..., None], 0))
        disc_hidden = self._encode_discourse(
            cond_tokens.shape[0], discourse_state, cond_tokens.device, cond_tokens.dtype
        )
        return self.duration_predictor(
            cond_hidden, disc_hidden, cond_mask=cond_mask, sample=sample, generator=generator
        )

    def _prepare_anchor_inputs(
        self,
        state_t: torch.Tensor,
        anchor_latents: torch.Tensor | None,
        anchor_mask: torch.Tensor | None,
        apply_dropout: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, T, S = state_t.shape
        device, dtype = state_t.device, state_t.dtype
        if anchor_latents is None or anchor_mask is None:
            zeros = torch.zeros_like(state_t)
            return zeros, zeros

        mask = anchor_mask.to(device=device, dtype=dtype).clamp(0.0, 1.0)
        if mask.ndim == 2:
            mask = mask.unsqueeze(-1)
        if mask.shape[-1] == 1:
            mask = mask.expand(B, T, S)
        elif mask.shape[-1] != S:
            raise ValueError(f"anchor_mask last dim must be 1 or {S}, got {mask.shape[-1]}")

        if apply_dropout and self.training and self.config.anchor_dropout_prob > 0.0:
            keep = (torch.rand(B, 1, 1, device=device) >= self.config.anchor_dropout_prob).to(dtype)
            mask = mask * keep

        masked_anchor = anchor_latents.to(device=device, dtype=dtype) * mask
        return masked_anchor, mask

    def _compute_conditioning_embeddings(
        self,
        x_t: torch.Tensor,
        t: torch.Tensor,
        duration_frames: torch.Tensor,
        disc_hidden: torch.Tensor,
        *,
        frame_offset: int = 0,
        phase_frame_offset: int | torch.Tensor | None = None,
        step_size: torch.Tensor | float | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """P0-04 FP32 island for timestep, log-duration, optional shortcut step h, and phase embeddings."""
        B, T, _ = x_t.shape
        device, dtype = x_t.device, x_t.dtype
        with _autocast_disabled(x_t):
            dur_vec_f = duration_frames.reshape(B).to(device=device, dtype=torch.float32).clamp(min=1.0)
            d_sin = sinusoidal_embedding(torch.log(dur_vec_f) * 100.0, self.config.d_model)

            if t.ndim == 2 and t.shape == (B, T):
                t_f = t.to(device=device, dtype=torch.float32)
                t_sin = sinusoidal_embedding(t_f * 1000.0, self.config.d_model)  # [B, T, D]
                per_frame_t = True
            else:
                t_f = t.reshape(B).to(device=device, dtype=torch.float32)
                t_sin = sinusoidal_embedding(t_f * 1000.0, self.config.d_model)  # [B, D]
                per_frame_t = False

            h_sin: torch.Tensor | None = None
            if self.step_size_mlp is not None and step_size is not None:
                if isinstance(step_size, (int, float)):
                    h_f = torch.full((B,), float(step_size), device=device, dtype=torch.float32)
                else:
                    h_f = step_size.reshape(B).to(device=device, dtype=torch.float32)
                h_sin = sinusoidal_embedding(h_f * 1000.0, self.config.d_model)  # [B, D]

            # Strict FP32 frame_idx eliminates BF16 >256 integer ties (0/599 ties!)
            phase_off = frame_offset if phase_frame_offset is None else phase_frame_offset
            if isinstance(phase_off, torch.Tensor):
                off_f = phase_off.to(device=device, dtype=torch.float32).reshape(B, 1)
            else:
                off_f = float(phase_off)
            frame_idx_f = torch.arange(T, device=device, dtype=torch.float32).unsqueeze(0) + off_f
            phase_f = (frame_idx_f / (dur_vec_f.unsqueeze(1) - 1.0).clamp(min=1.0)).clamp(0.0, 1.0)
            phase_sin = sinusoidal_embedding(phase_f * 1000.0, self.config.d_model)

        t_emb = self.time_mlp(t_sin.to(dtype))
        d_emb = self.duration_mlp(d_sin.to(dtype))
        h_emb = self.step_size_mlp(h_sin.to(dtype)) if (self.step_size_mlp is not None and h_sin is not None) else None
        if per_frame_t:
            extra = d_emb + disc_hidden + (h_emb if h_emb is not None else 0)
            c_global = t_emb + extra.unsqueeze(1)  # [B, T, D]
        else:
            c_global = t_emb + d_emb + disc_hidden + (h_emb if h_emb is not None else 0)  # [B, D]
        phase_emb = self.phase_proj(phase_sin.to(dtype))
        return c_global, phase_emb

    def forward(
        self,
        x_t: torch.Tensor,
        t: torch.Tensor,
        cond_tokens: torch.Tensor,
        duration_frames: torch.Tensor,
        *,
        discourse_state: torch.Tensor | None = None,
        anchor_latents: torch.Tensor | None = None,
        anchor_mask: torch.Tensor | None = None,
        cond_mask: torch.Tensor | None = None,
        padding_mask: torch.Tensor | None = None,
        apply_anchor_dropout: bool = False,
        chunk_ids: torch.Tensor | None = None,
        first_chunk_frames: int | None = None,
        window_frames: int | None = None,
        frame_offset: int = 0,
        step_size: torch.Tensor | float | None = None,
    ) -> torch.Tensor:
        """Predict flow velocity ``v_hat`` (Euclidean latent or SO(3) tangent space)."""
        B, T, S = x_t.shape
        if S != self.config.state_in_dim:
            raise ValueError(
                f"Expected state_in_dim={self.config.state_in_dim} for mode={self.config.mode!r}, got {S}"
            )
        device, dtype = x_t.device, x_t.dtype

        valid = _caption_mask(cond_tokens, cond_mask)
        cond_hidden = self.cond_proj(cond_tokens.masked_fill(~valid[..., None], 0))
        disc_hidden = self._encode_discourse(B, discourse_state, device, dtype)

        c_global, phase_emb = self._compute_conditioning_embeddings(
            x_t, t, duration_frames, disc_hidden, frame_offset=frame_offset, step_size=step_size
        )

        masked_anchor, mask_feat = self._prepare_anchor_inputs(
            x_t, anchor_latents, anchor_mask, apply_dropout=apply_anchor_dropout
        )
        h = self.in_proj(torch.cat((x_t, masked_anchor, mask_feat), dim=-1)) + phase_emb

        eff_first = self.config.first_chunk_frames if first_chunk_frames is None else first_chunk_frames
        eff_win = self.config.window_frames if window_frames is None else window_frames
        self_attn_mask = build_chunk_causal_mask(
            T,
            self.config.chunk_size,
            device,
            padding_mask,
            first_chunk_frames=eff_first,
            chunk_ids=chunk_ids,
            window_frames=eff_win,
        )
        null = self.null_cond_token.to(cond_hidden).expand(B, -1, -1)
        cond_hidden = torch.cat((null, cond_hidden), dim=1)
        cross_attn_mask = F.pad(valid, (1, 0), value=True)[:, None, None, :]
        has_text = valid.any(-1)
        for blk in self.blocks:
            h = blk(h, c_global, cond_hidden, self_attn_mask, cross_attn_mask, has_text, position_offset=frame_offset)

        shift_f, scale_f = self.final_adaLN(c_global).chunk(2, dim=-1)
        h = _modulate(self.final_norm(h), shift_f, scale_f)
        return self.out_proj(h)

    def _run_chunk_with_cache(
        self,
        x_chunk: torch.Tensor,
        t: torch.Tensor,
        cond_tokens: torch.Tensor,
        duration_frames: torch.Tensor,
        *,
        kv_cache: HistoryKVCache | None = None,
        frame_offset: int | None = None,
        phase_frame_offset: int | torch.Tensor | None = None,
        chunk_ids: torch.Tensor | None = None,
        window_frames: int | None = None,
        discourse_state: torch.Tensor | None = None,
        anchor_latents: torch.Tensor | None = None,
        anchor_mask: torch.Tensor | None = None,
        cond_mask: torch.Tensor | None = None,
        padding_mask: torch.Tensor | None = None,
        step_size: torch.Tensor | float | None = None,
        return_kv: bool = False,
    ) -> tuple[torch.Tensor, list[tuple[torch.Tensor, torch.Tensor]], torch.Tensor, torch.Tensor]:
        B, T_cur, S = x_chunk.shape
        if S != self.config.state_in_dim:
            raise ValueError(f"Expected state_in_dim={self.config.state_in_dim}, got {S}")
        device, dtype = x_chunk.device, x_chunk.dtype
        offset = (kv_cache.next_frame_offset if kv_cache is not None else 0) if frame_offset is None else int(frame_offset)
        eff_win = (
            kv_cache.window_frames
            if (window_frames is None and kv_cache is not None)
            else (self.config.window_frames if window_frames is None else window_frames)
        )

        valid = _caption_mask(cond_tokens, cond_mask)
        cond_hidden = self.cond_proj(cond_tokens.masked_fill(~valid[..., None], 0))
        disc_hidden = self._encode_discourse(B, discourse_state, device, dtype)
        c_global, phase_emb = self._compute_conditioning_embeddings(
            x_chunk,
            t,
            duration_frames,
            disc_hidden,
            frame_offset=offset,
            phase_frame_offset=phase_frame_offset,
            step_size=step_size,
        )

        masked_anchor, mask_feat = self._prepare_anchor_inputs(x_chunk, anchor_latents, anchor_mask, apply_dropout=False)
        h = self.in_proj(torch.cat((x_chunk, masked_anchor, mask_feat), dim=-1)) + phase_emb

        cur_pos = torch.arange(offset, offset + T_cur, device=device, dtype=torch.long)
        cur_valid = (
            torch.ones((B, T_cur), device=device, dtype=torch.bool)
            if padding_mask is None
            else padding_mask.to(device=device, dtype=torch.bool)
        )
        # Active chunk mask (intra-chunk bidirectional if chunk_ids is None)
        if chunk_ids is None:
            cur_cid = torch.zeros((T_cur,), device=device, dtype=torch.long)
        else:
            cur_cid = chunk_ids.to(device=device, dtype=torch.long)
        cur_base = (cur_cid.unsqueeze(0) <= cur_cid.unsqueeze(1)).unsqueeze(0).unsqueeze(0)  # [1, 1, T_cur, T_cur]
        if eff_win is not None:
            cur_win = (cur_pos.unsqueeze(1) - cur_pos.unsqueeze(0)) < int(eff_win)
            cur_base = cur_base & cur_win.unsqueeze(0).unsqueeze(0)
        cur_mask = cur_base & cur_valid.unsqueeze(1).unsqueeze(2)
        eye = torch.eye(T_cur, device=device, dtype=torch.bool).unsqueeze(0).unsqueeze(0)
        cur_mask = cur_mask | eye

        has_past = kv_cache is not None and kv_cache.num_cached_frames > 0
        if has_past:
            assert kv_cache is not None and kv_cache.positions is not None and kv_cache.valid_mask is not None
            hist_pos = kv_cache.positions.to(device=device)
            hist_valid = kv_cache.valid_mask.to(device=device)
            # Every committed history frame has chunk(j) < chunk(i), gated by pos(i) - pos(j) < W & valid(j)
            hist_allow = torch.ones((1, 1, T_cur, hist_pos.shape[0]), device=device, dtype=torch.bool)
            if eff_win is not None:
                hist_allow = ((cur_pos.unsqueeze(1) - hist_pos.unsqueeze(0)) < int(eff_win)).unsqueeze(0).unsqueeze(0)
            hist_mask = hist_allow & hist_valid.unsqueeze(1).unsqueeze(2)
            self_attn_mask = torch.cat((hist_mask, cur_mask), dim=-1)  # [B, 1, T_cur, L_hist + T_cur]
        else:
            self_attn_mask = cur_mask

        null = self.null_cond_token.to(cond_hidden).expand(B, -1, -1)
        cond_hidden = torch.cat((null, cond_hidden), dim=1)
        cross_attn_mask = F.pad(valid, (1, 0), value=True)[:, None, None, :]
        has_text = valid.any(-1)

        new_kvs: list[tuple[torch.Tensor, torch.Tensor]] = []
        for idx, blk in enumerate(self.blocks):
            past_kv = kv_cache.layers[idx] if has_past and kv_cache is not None else None
            if return_kv:
                h, kv = blk(
                    h, c_global, cond_hidden, self_attn_mask, cross_attn_mask, has_text,
                    past_kv=past_kv, position_offset=offset, return_kv=True,
                )
                new_kvs.append(kv)
            else:
                h = blk(
                    h, c_global, cond_hidden, self_attn_mask, cross_attn_mask, has_text,
                    past_kv=past_kv, position_offset=offset, return_kv=False,
                )

        shift_f, scale_f = self.final_adaLN(c_global).chunk(2, dim=-1)
        h = _modulate(self.final_norm(h), shift_f, scale_f)
        return self.out_proj(h), new_kvs, cur_pos, cur_valid

    @torch.no_grad()
    def encode_history_chunk(
        self,
        x_committed: torch.Tensor,
        cond_tokens: torch.Tensor,
        duration_frames: torch.Tensor,
        *,
        kv_cache: HistoryKVCache | None = None,
        frame_offset: int | None = None,
        phase_frame_offset: int | torch.Tensor | None = None,
        chunk_ids: torch.Tensor | None = None,
        window_frames: int | None = 120,
        discourse_state: torch.Tensor | None = None,
        anchor_latents: torch.Tensor | None = None,
        anchor_mask: torch.Tensor | None = None,
        cond_mask: torch.Tensor | None = None,
        padding_mask: torch.Tensor | None = None,
    ) -> HistoryKVCache:
        """Clash 1: Encode a committed chunk ONCE at ``t_hist = 1.0`` and append to ``HistoryKVCache``."""
        B, T_cur, _ = x_committed.shape
        eff_win = window_frames if kv_cache is None else kv_cache.window_frames
        cache = HistoryKVCache(window_frames=eff_win) if kv_cache is None else kv_cache
        t_hist = torch.ones((B, T_cur), device=x_committed.device, dtype=torch.float32)
        _, new_kvs, cur_pos, cur_valid = self._run_chunk_with_cache(
            x_committed,
            t_hist,
            cond_tokens,
            duration_frames,
            kv_cache=cache,
            frame_offset=frame_offset,
            phase_frame_offset=phase_frame_offset,
            chunk_ids=chunk_ids,
            window_frames=cache.window_frames,
            discourse_state=discourse_state,
            anchor_latents=anchor_latents,
            anchor_mask=anchor_mask,
            cond_mask=cond_mask,
            padding_mask=padding_mask,
            return_kv=True,
        )
        cache.append_and_evict(new_kvs, cur_pos, cur_valid)
        return cache

    def forward_chunk_cached(
        self,
        x_chunk_t: torch.Tensor,
        t: torch.Tensor,
        cond_tokens: torch.Tensor,
        duration_frames: torch.Tensor,
        *,
        kv_cache: HistoryKVCache | None = None,
        frame_offset: int | None = None,
        phase_frame_offset: int | torch.Tensor | None = None,
        window_frames: int | None = 120,
        discourse_state: torch.Tensor | None = None,
        anchor_latents: torch.Tensor | None = None,
        anchor_mask: torch.Tensor | None = None,
        cond_mask: torch.Tensor | None = None,
        padding_mask: torch.Tensor | None = None,
        step_size: torch.Tensor | float | None = None,
    ) -> torch.Tensor:
        """Clash 1: Predict velocity for the active chunk attending to invariant ``HistoryKVCache``."""
        vel, _, _, _ = self._run_chunk_with_cache(
            x_chunk_t,
            t,
            cond_tokens,
            duration_frames,
            kv_cache=kv_cache,
            frame_offset=frame_offset,
            phase_frame_offset=phase_frame_offset,
            window_frames=window_frames,
            discourse_state=discourse_state,
            anchor_latents=anchor_latents,
            anchor_mask=anchor_mask,
            cond_mask=cond_mask,
            padding_mask=padding_mask,
            step_size=step_size,
            return_kv=False,
        )
        return vel

    def _sampling_schedule(
        self, steps: int, solver: ODESolver, cfg_scales: tuple[float, ...]
    ) -> tuple[int, ODESolver, float | None, bool]:
        """Apply the checkpoint's integration and guidance policy to either sampler."""
        cfg = self.config
        if cfg.use_shortcut_step_embed and cfg.shortcut_distilled_cfg:
            # Preserve explicit low-step requests and map the legacy defaults to the
            # student's trained Euler grid. The teacher's CFG is already distilled.
            if steps >= 8 and cfg.shortcut_default_steps is not None:
                steps = cfg.shortcut_default_steps
                if type(steps) is not int or steps < 1:
                    raise ValueError("shortcut_default_steps must be a positive integer")
            solver = "euler"
        step_size = 1.0 / steps if cfg.use_shortcut_step_embed else None
        external_cfg = not cfg.shortcut_distilled_cfg and any(w != 1.0 for w in cfg_scales)
        return steps, solver, step_size, external_cfg

    @torch.no_grad()
    def sample_chunk_cached(
        self,
        cond_tokens: torch.Tensor,
        chunk_frames: int,
        duration_frames: int | torch.Tensor,
        *,
        kv_cache: HistoryKVCache | None = None,
        frame_offset: int | None = None,
        phase_frame_offset: int | torch.Tensor | None = None,
        padding_mask: torch.Tensor | None = None,
        num_steps: int = 8,
        solver: ODESolver = "euler",
        discourse_state: torch.Tensor | None = None,
        anchor_latents: torch.Tensor | None = None,
        anchor_mask: torch.Tensor | None = None,
        anchor_proj_alpha: float = 0.0,
        cond_mask: torch.Tensor | None = None,
        vae: MotionVAE | None = None,
        cfg_scales: tuple[float, ...] = (1.6, 3.2, 3.2, 2.2),
        window_frames: int | None = 120,
        commit_to_cache: bool = True,
        generator: torch.Generator | None = None,
    ) -> tuple[CFMSampleOutput, HistoryKVCache]:
        """Clash 1: Stream-generate one chunk (e.g. ``C0 = 3`` then ``C = 6``) with invariant KV cache.

        Recomputes active-chunk ``(Q, K, V)`` at every ODE step while reading committed history
        from ``kv_cache`` (encoded once at ``t_hist = 1.0`` with ``W = 120`` eviction).
        Fuses conditional and unconditional CFG passes into a single ``2*B`` forward pass when
        ``cache`` and ``cache.uncond`` are aligned.
        """
        if num_steps < 1 or chunk_frames < 1:
            raise ValueError("num_steps and chunk_frames must be >= 1")
        if solver not in ("euler", "midpoint"):
            raise ValueError(f"Unsupported ODE solver: {solver!r}")

        B = cond_tokens.shape[0]
        device, dtype = cond_tokens.device, cond_tokens.dtype
        eff_win = window_frames if kv_cache is None else kv_cache.window_frames
        cache = HistoryKVCache(window_frames=eff_win) if kv_cache is None else kv_cache
        offset = cache.next_frame_offset if frame_offset is None else int(frame_offset)

        with _autocast_disabled(cond_tokens):
            ode_dtype = torch.float32 if dtype in (torch.float16, torch.bfloat16) else dtype
            if isinstance(duration_frames, int):
                dur_vec = torch.full((B,), float(duration_frames), device=device, dtype=ode_dtype)
            else:
                dur_vec = duration_frames.reshape(B).to(device=device, dtype=ode_dtype).clamp(min=1.0)

            if padding_mask is not None:
                chunk_pad = padding_mask.to(device=device, dtype=torch.bool)
            else:
                phase_off = offset if phase_frame_offset is None else phase_frame_offset
                if isinstance(phase_off, torch.Tensor):
                    cur_idx = torch.arange(chunk_frames, device=device).unsqueeze(0) + phase_off.to(device=device, dtype=torch.long).reshape(B, 1)
                else:
                    cur_idx = torch.arange(int(phase_off), int(phase_off) + chunk_frames, device=device).unsqueeze(0)
                chunk_pad = cur_idx < torch.ceil(dur_vec).long().unsqueeze(1)
            eff_steps, eff_solver, step_h, use_cfg_any = self._sampling_schedule(num_steps, solver, cfg_scales)
            dt = 1.0 / float(eff_steps)
            scales = self._guidance_scales(cond_tokens, cfg_scales, vae).to(ode_dtype)
            valid = _caption_mask(cond_tokens, cond_mask)
            zero_valid = torch.zeros_like(valid)
            if use_cfg_any and cache.uncond is None:
                cache.uncond = HistoryKVCache(window_frames=cache.window_frames)

            shared = dict(
                discourse_state=discourse_state,
                anchor_latents=anchor_latents,
                anchor_mask=anchor_mask,
                padding_mask=chunk_pad,
                frame_offset=offset,
                phase_frame_offset=phase_frame_offset,
                window_frames=cache.window_frames,
            )

            can_fuse_cfg = (
                use_cfg_any
                and cache.uncond is not None
                and cache.num_cached_frames == cache.uncond.num_cached_frames
                and (
                    cache.num_cached_frames == 0
                    or (
                        cache.positions is not None
                        and cache.uncond.positions is not None
                        and cache.valid_mask is not None
                        and cache.uncond.valid_mask is not None
                        and torch.equal(cache.positions, cache.uncond.positions)
                    )
                )
            )
            fused_cache: HistoryKVCache | None = None
            if can_fuse_cfg:
                assert cache.uncond is not None
                fused_cache = HistoryKVCache(
                    layers=[
                        (torch.cat((kc, ku), dim=0), torch.cat((vc, vu), dim=0))
                        for (kc, vc), (ku, vu) in zip(cache.layers, cache.uncond.layers, strict=True)
                    ],
                    positions=cache.positions,
                    valid_mask=(
                        torch.cat((cache.valid_mask, cache.uncond.valid_mask), dim=0)
                        if cache.valid_mask is not None and cache.uncond.valid_mask is not None
                        else None
                    ),
                    window_frames=cache.window_frames,
                    next_frame_offset=cache.next_frame_offset,
                )
                cond_2 = torch.cat((cond_tokens, cond_tokens), dim=0)
                dur_2 = torch.cat((dur_vec, dur_vec), dim=0)
                mask_2 = torch.cat((valid, zero_valid), dim=0)

                def _dup2(x):
                    return torch.cat((x, x), dim=0) if isinstance(x, torch.Tensor) else x

                shared_2 = dict(
                    discourse_state=_dup2(discourse_state),
                    anchor_latents=_dup2(anchor_latents),
                    anchor_mask=_dup2(anchor_mask),
                    padding_mask=torch.cat((chunk_pad, chunk_pad), dim=0),
                    frame_offset=offset,
                    phase_frame_offset=_dup2(phase_frame_offset),
                    window_frames=cache.window_frames,
                )

            def _velocity(state: torch.Tensor, t_val: float) -> torch.Tensor:
                t_vec = torch.full((B,), t_val, device=device, dtype=torch.float32)
                st_in = state.to(dtype)
                if not (0.08 - 1e-9 <= t_val <= 0.95 + 1e-9) or not use_cfg_any:
                    return self.forward_chunk_cached(
                        st_in, t_vec, cond_tokens, dur_vec, kv_cache=cache, cond_mask=valid,
                        step_size=step_h, **shared
                    ).to(ode_dtype)
                if can_fuse_cfg and fused_cache is not None:
                    v_both = self.forward_chunk_cached(
                        torch.cat((st_in, st_in), dim=0),
                        torch.cat((t_vec, t_vec), dim=0),
                        cond_2,
                        dur_2,
                        kv_cache=fused_cache,
                        cond_mask=mask_2,
                        step_size=step_h,
                        **shared_2,
                    ).to(ode_dtype)
                    v_cond, v_uncond = v_both[:B], v_both[B:]
                    return v_uncond + scales * (v_cond - v_uncond)
                v_cond = self.forward_chunk_cached(
                    st_in, t_vec, cond_tokens, dur_vec, kv_cache=cache, cond_mask=valid,
                    step_size=step_h, **shared
                ).to(ode_dtype)
                v_uncond = self.forward_chunk_cached(
                    st_in, t_vec, cond_tokens, dur_vec, kv_cache=cache.uncond, cond_mask=zero_valid,
                    step_size=step_h, **shared
                ).to(ode_dtype)
                return v_uncond + scales * (v_cond - v_uncond)

            def _commit_chunk(x_committed: torch.Tensor) -> None:
                if can_fuse_cfg and fused_cache is not None and cache.uncond is not None:
                    t_hist_2 = torch.ones((2 * B, chunk_frames), device=device, dtype=torch.float32)
                    _, new_kvs, cur_pos, cur_valid = self._run_chunk_with_cache(
                        torch.cat((x_committed, x_committed), dim=0),
                        t_hist_2,
                        cond_2,
                        dur_2,
                        kv_cache=fused_cache,
                        cond_mask=mask_2,
                        return_kv=True,
                        **shared_2,
                    )
                    cache.append_and_evict([(k[:B], v[:B]) for k, v in new_kvs], cur_pos, cur_valid[:B])
                    cache.uncond.append_and_evict([(k[B:], v[B:]) for k, v in new_kvs], cur_pos, cur_valid[B:])
                else:
                    self.encode_history_chunk(
                        x_committed, cond_tokens, dur_vec, kv_cache=cache, cond_mask=valid, **shared
                    )
                    if use_cfg_any and cache.uncond is not None:
                        self.encode_history_chunk(
                            x_committed, cond_tokens, dur_vec, kv_cache=cache.uncond, cond_mask=zero_valid, **shared
                        )

            if self.config.mode == "euclidean_fk":
                z0 = torch.randn(B, chunk_frames, self.config.latent_dim, device=device, dtype=ode_dtype, generator=generator)
                z = z0
                proj_alpha = float(max(0.0, min(1.0, anchor_proj_alpha)))
                use_projflow = (
                    proj_alpha > 0.0
                    and anchor_latents is not None
                    and anchor_mask is not None
                )
                if use_projflow:
                    a_lat_f = anchor_latents.to(device=device, dtype=ode_dtype)
                    a_msk_f = anchor_mask.to(device=device, dtype=ode_dtype).clamp(0.0, 1.0)
                    if a_msk_f.ndim == 2:
                        a_msk_f = a_msk_f.unsqueeze(-1)
                    proj_w = (proj_alpha * a_msk_f).clamp(0.0, 1.0)
                for step in range(eff_steps):
                    t_val = step / float(eff_steps)
                    v0 = _velocity(z, t_val)
                    if eff_solver == "euler":
                        z = z + dt * v0
                    else:
                        z_mid = z + (0.5 * dt) * v0
                        v_mid = _velocity(z_mid, (step + 0.5) / float(eff_steps))
                        z = z + dt * v_mid
                    if use_projflow:
                        # ProjFlow (CVPR 2026): project anchored subspace onto exact linear flow path
                        # z_tau^anc = (1 - tau) z_0 + tau z_anchor; at alpha=1.0, m=1.0 => z(1) == z_anchor exactly!
                        t_next = (step + 1) / float(eff_steps)
                        z_anc_path = (1.0 - t_next) * z0 + t_next * a_lat_f
                        z = (1.0 - proj_w) * z + proj_w * z_anc_path

                if commit_to_cache:
                    _commit_chunk(z.to(dtype))

                if vae is not None:
                    dec = vae.decode(z.to(dtype), padding_mask=chunk_pad)
                    rot_mats = rot6d_to_matrix(dec.rot6d.float())
                    return (
                        CFMSampleOutput(
                            duration_frames=dur_vec,
                            latents=z.to(dtype),
                            root_xyz=dec.root_xyz,
                            rot6d=dec.rot6d,
                            rot_mats=rot_mats,
                            face_weights=dec.face_weights,
                        ),
                        cache,
                    )
                return CFMSampleOutput(duration_frames=dur_vec, latents=z.to(dtype)), cache

            # C2 SO(3) tangent chunk integration
            r = torch.randn(B, chunk_frames, 3, device=device, dtype=ode_dtype, generator=generator)
            R = self._sample_so3_prior(B, chunk_frames, device=device, dtype=ode_dtype, generator=generator)
            f = torch.randn(B, chunk_frames, NUM_FACE_CHANNELS, device=device, dtype=ode_dtype, generator=generator)
            for step in range(num_steps):
                t_val = step / float(num_steps)
                x_t = pack_flat_frame(r, matrix_to_rot6d(R), f)
                v0 = _velocity(x_t, t_val)
                vr0, om0, vf0 = self._split_tangent_velocity(v0)
                if solver == "euler":
                    r = r + dt * vr0
                    R = torch.matmul(R, so3_exp(dt * om0))
                    f = f + dt * vf0
                else:
                    r_mid = r + (0.5 * dt) * vr0
                    R_mid = torch.matmul(R, so3_exp((0.5 * dt) * om0))
                    f_mid = f + (0.5 * dt) * vf0
                    v_mid = _velocity(pack_flat_frame(r_mid, matrix_to_rot6d(R_mid), f_mid), (step + 0.5) / float(num_steps))
                    vr_m, om_m, vf_m = self._split_tangent_velocity(v_mid)
                    r = r + dt * vr_m
                    R = torch.matmul(R, so3_exp(dt * om_m))
                    f = f + dt * vf_m

            f_out = f.clamp(0.0, 1.0)
            rot6d = matrix_to_rot6d(R)
            if commit_to_cache:
                committed = pack_flat_frame(r, rot6d, f_out).to(dtype)
                _commit_chunk(committed)
            return (
                CFMSampleOutput(
                    duration_frames=dur_vec,
                    latents=None,
                    root_xyz=r,
                    rot6d=rot6d,
                    rot_mats=R,
                    face_weights=f_out,
                ),
                cache,
            )

    def _sample_so3_prior(
        self,
        batch_size: int,
        seq_len: int,
        device: torch.device,
        dtype: torch.dtype,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        if self.config.so3_prior == "uniform":
            return random_so3(batch_size, seq_len, NUM_BONES, device=device, dtype=dtype, generator=generator)
        omega0 = (
            torch.randn(batch_size, seq_len, NUM_BONES, 3, device=device, dtype=dtype, generator=generator)
            * self.config.so3_prior_std
        )
        return so3_exp(omega0)

    @staticmethod
    def _split_tangent_velocity(v_tangent: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, T, _ = v_tangent.shape
        v_root = v_tangent[..., :3]
        omega = v_tangent[..., 3 : 3 + NUM_BONES * 3].reshape(B, T, NUM_BONES, 3)
        v_face = v_tangent[..., 3 + NUM_BONES * 3 :]
        return v_root, omega, v_face

    def _noisy_training_duration(self, target_dur: torch.Tensor) -> torch.Tensor:
        """Perturb duration conditioning during training to remove oracle-length evaluation bias."""
        if not self.training or self.config.duration_noise_std <= 0.0:
            return target_dur
        with _autocast_disabled(target_dur):
            td = target_dur.float()
            noise = torch.randn_like(td) * self.config.duration_noise_std
            return (td * torch.exp(noise)).clamp(
                self.config.min_duration_frames, self.config.max_duration_frames
            ).to(target_dur.dtype)

    def _face_latent_start(self, vae: MotionVAE | None, latent_dim: int) -> int:
        base_vae = getattr(vae, "vae", vae) if vae is not None else None
        if base_vae is not None and hasattr(base_vae, "config"):
            c = base_vae.config
            start = int(c.body_latent_dim) + int(c.lh_latent_dim) + int(c.rh_latent_dim)
            if 0 <= start <= latent_dim:
                return start
        if self.config.latent_part_dims is not None and len(self.config.latent_part_dims) == 4:
            start = int(sum(self.config.latent_part_dims[:3]))
            if 0 <= start <= latent_dim:
                return start
        if self.config.latent_layout == "6group" and sum(self.config.latent_6group_dims) == latent_dim:
            return int(sum(self.config.latent_6group_dims[:3]))
        if latent_dim == 112:
            return 96
        return latent_dim

    def _guidance_scales(
        self, reference: torch.Tensor, scales: tuple[float, ...], vae: MotionVAE | None
    ) -> torch.Tensor:
        if len(scales) == 4:
            body, left, right, face = scales
            if self.config.mode == "so3_tangent":
                parts = ((body, 69), (face, 9), (left, 45), (right, 45), (face, 52))
            else:
                dims = self.config.latent_part_dims
                base_vae = getattr(vae, "vae", vae) if vae is not None else None
                if base_vae is not None and hasattr(base_vae, "config"):
                    c = base_vae.config
                    dims = (c.body_latent_dim, c.lh_latent_dim, c.rh_latent_dim, c.effective_face_latent_dim)
                if dims is None:
                    if self.config.latent_dim != 112:
                        return reference.new_ones(self.config.latent_dim)
                    dims = (32, 32, 32, 16)
                if len(dims) != 4 or min(dims) <= 0 or sum(dims) != self.config.latent_dim:
                    raise ValueError("latent_part_dims must partition latent_dim into four branches")
                parts = zip(scales, dims)
            return torch.cat([reference.new_full((width,), scale) for scale, width in parts])
        if len(scales) == 6 and self.config.mode == "euclidean_fk":
            dims6 = self.config.latent_6group_dims
            base_vae = getattr(vae, "vae", vae) if vae is not None else None
            if base_vae is not None and hasattr(base_vae, "config") and getattr(base_vae.config, "latent_layout", "4group") == "6group":
                c = base_vae.config
                dims6 = (c.body_latent_dim, c.lh_latent_dim, c.rh_latent_dim, c.upper_face_latent_dim, c.gaze_latent_dim, c.tongue_latent_dim)
            if sum(dims6) != self.config.latent_dim:
                raise ValueError("6-group cfg_scales require latent_6group_dims summing to latent_dim")
            return torch.cat([reference.new_full((width,), scale) for scale, width in zip(scales, dims6)])
        raise ValueError(f"Expected 4 (or 6 for 6group C1) cfg_scales, got {len(scales)}")

    def compute_loss(
        self,
        cond_tokens: torch.Tensor,
        *,
        # Experiment C1 (euclidean_fk) target
        target_latents: torch.Tensor | None = None,
        # Experiment C2 (so3_tangent) target & C1 FK/physics supervision targets
        target_root_xyz: torch.Tensor | None = None,
        target_rot: torch.Tensor | None = None,
        target_face_weights: torch.Tensor | None = None,
        # Optional Stage 1 VAE decoder for C1 FK/penetration/contact supervision
        vae: MotionVAE | None = None,
        # Conditioning, duration, discourse, SignRR anchors & masks
        target_duration_frames: torch.Tensor | None = None,
        duration_censor_type: torch.Tensor | Sequence[str] | str | None = None,
        caption_valid: torch.Tensor | None = None,
        discourse_state: torch.Tensor | None = None,
        anchor_latents: torch.Tensor | None = None,
        anchor_mask: torch.Tensor | None = None,
        cond_mask: torch.Tensor | None = None,
        padding_mask: torch.Tensor | None = None,
        contact_word: torch.Tensor | None = None,
        bone_mask: torch.Tensor | None = None,
        face_mask: torch.Tensor | None = None,
        has_3d: torch.Tensor | None = None,
        t: torch.Tensor | None = None,
        chunk_ids: torch.Tensor | None = None,
        fk_loss_weight: float = 0.5,
        duration_loss_weight: float = 0.25,
        motion_loss_weights: MotionLossWeights | None = None,
        pair_indices: torch.Tensor | None = None,
        pair_weight: float = 0.15,
        pair_margin: float = 0.25,
        pair_projection: nn.Module | None = None,
        pair_representation: Literal["velocity", "latent"] = "velocity",
        pair_target_embeddings: torch.Tensor | None = None,
        return_teacher: bool = False,
        committed_state: torch.Tensor | None = None,
        committed_replace_mask: torch.Tensor | None = None,
        attention_padding_mask: torch.Tensor | None = None,
        face_head_loss_scale: float = 1.0,
    ) -> dict[str, torch.Tensor]:
        """Compute C1 or C2 flow matching, censored duration, and optional paired-caption supervision."""
        B = cond_tokens.shape[0]
        device, dtype = cond_tokens.device, cond_tokens.dtype

        if self.config.mode == "euclidean_fk":
            if target_latents is None:
                raise ValueError("target_latents is required in mode='euclidean_fk'")
            T = target_latents.shape[1]
        else:
            if target_root_xyz is None or target_rot is None or target_face_weights is None:
                raise ValueError(
                    "target_root_xyz, target_rot, and target_face_weights are required in mode='so3_tangent'"
                )
            T = target_root_xyz.shape[1]

        with _autocast_disabled(cond_tokens):
            if padding_mask is None:
                fmask = torch.ones(B, T, device=device, dtype=torch.float32)
            else:
                fmask = padding_mask.to(device=device, dtype=torch.float32)

            if target_duration_frames is None:
                target_dur_f = fmask.sum(dim=-1).clamp(min=1.0)
            else:
                target_dur_f = target_duration_frames.to(device=device, dtype=torch.float32)

        true_mask = _caption_mask(cond_tokens, cond_mask)
        has_valid_caption = true_mask.any(dim=-1)
        if caption_valid is not None:
            has_valid_caption = has_valid_caption & caption_valid.to(device=device, dtype=torch.bool).reshape(B)
        # Ensure rows with caption_valid=False never attend to unmasked tokens
        true_mask = true_mask & has_valid_caption.unsqueeze(-1)

        keep_text = torch.ones((B, 1), device=device, dtype=torch.bool)
        if self.training and self.config.caption_dropout_prob > 0:
            keep_text = torch.rand(B, 1, device=device) >= self.config.caption_dropout_prob
        eff_cond_mask = true_mask & keep_text

        # P1-04 & Clash 8: Exclude CFG-dropped & caption_valid=False rows from DurationPredictor loss!
        dur_valid = has_valid_caption & keep_text.squeeze(-1)
        dur_pred = self.predict_duration(cond_tokens, discourse_state=discourse_state, cond_mask=eff_cond_mask)
        dur_loss = DurationPredictor.loss(
            dur_pred, target_dur_f, censor_type=duration_censor_type, valid_mask=dur_valid
        )
        cond_dur = self._noisy_training_duration(target_dur_f).to(dtype)

        # Sample flow time t in (0, 1) in FP32
        with _autocast_disabled(cond_tokens):
            if t is None:
                t_f = torch.rand(B, device=device, dtype=torch.float32).clamp(1e-4, 1.0 - 1e-4)
            elif t.ndim == 2 and t.shape == (B, T):
                t_f = t.to(device=device, dtype=torch.float32)
            else:
                t_f = t.reshape(B).to(device=device, dtype=torch.float32)
        t_in = t_f.to(dtype)

        losses: dict[str, torch.Tensor] = {"duration_loss": dur_loss}
        fh_scale = float(face_head_loss_scale)
        if fh_scale <= 0.0:
            raise ValueError(f"face_head_loss_scale must be positive, got {face_head_loss_scale}")
        if fh_scale == 1.0:
            criterion = self.motion_criterion if motion_loss_weights is None else OpenDeafMotionLoss(motion_loss_weights)
        else:
            base_w = self.motion_criterion.weights if motion_loss_weights is None else motion_loss_weights
            criterion = OpenDeafMotionLoss(replace(base_w, face=base_w.face * fh_scale))

        def predict(state, tokens, mask, disc=discourse_state):
            if committed_state is not None and committed_replace_mask is not None:
                state = torch.where(committed_replace_mask, committed_state.to(state.dtype), state)
            attn_pad = padding_mask if attention_padding_mask is None else attention_padding_mask
            return self(
                state,
                t_in,
                tokens,
                cond_dur,
                discourse_state=disc,
                anchor_latents=anchor_latents,
                anchor_mask=anchor_mask,
                cond_mask=mask,
                padding_mask=attn_pad,
                apply_anchor_dropout=True,
                chunk_ids=chunk_ids,
            )

        def predict_true(state):
            if pair_indices is None:
                return predict(state, cond_tokens, eff_cond_mask, discourse_state)
            device_type = device.type if device.type != "cpu" else "cuda"
            devices = [device] if device.type != "cpu" else []
            with torch.random.fork_rng(devices=devices, device_type=device_type):
                return predict(state, cond_tokens, eff_cond_mask, discourse_state)

        def pair_loss(state, a, velocity_targets, foil_targets, channel_mask=None, is_c2_disp: bool = False):
            indices = pair_indices
            foil_disc = None if discourse_state is None else discourse_state[indices]
            b = predict(state, cond_tokens[indices], true_mask[indices], foil_disc)
            observed = (fmask * fmask[indices]).unsqueeze(-1)
            valid_pair = eff_cond_mask.any(-1) & true_mask[indices].any(-1) & observed.any(1).squeeze(-1)
            if channel_mask is not None:
                cm_f = channel_mask.float()
                observed = observed * cm_f * cm_f[indices]

            t_scale = t_f.view(B, 1, 1) if t_f.ndim == 1 else t_f.unsqueeze(-1)
            if pair_representation == "latent":
                a_cmp = state.float() + (1.0 - t_scale) * a.float()
                b_cmp = state.float() + (1.0 - t_scale) * b.float()
                ref_a, ref_b = target_latents.float(), target_latents[indices].float()
            elif is_c2_disp:
                # P0-03: all-channel endpoint displacement (1 - t) * v compared against exact displacement from x_t
                a_cmp = (1.0 - t_scale) * a.float()
                b_cmp = (1.0 - t_scale) * b.float()
                ref_a, ref_b = velocity_targets.float(), foil_targets.float()
            else:
                a_cmp, b_cmp = a.float(), b.float()
                ref_a, ref_b = velocity_targets.float(), foil_targets.float()

            def embed(v):
                pooled = (v.float() * observed).sum(1) / observed.sum(1).clamp_min(1.0)
                if pair_projection is not None:
                    pooled = pair_projection(pooled.to(a.dtype))
                return F.normalize(pooled.float(), dim=-1)[valid_pair]

            if not valid_pair.any():
                return (a.sum() + b.sum()) * 0.0
            if pair_target_embeddings is None:
                target_a, target_b = embed(ref_a).detach(), embed(ref_b).detach()
            else:
                target = F.normalize(pair_target_embeddings.detach().float().to(device), dim=-1)
                target_a, target_b = target[valid_pair], target[indices][valid_pair]
            return compute_minimal_pair_separation_loss(embed(a_cmp), embed(b_cmp), target_a, target_b, pair_margin)

        if pair_indices is not None:
            if pair_representation != "velocity" and not (
                pair_representation == "latent" and self.config.mode == "euclidean_fk"
            ):
                raise ValueError("Use velocity for either CFM mode, or latent for C1")
            if pair_target_embeddings is not None and (
                pair_target_embeddings.ndim != 2 or pair_target_embeddings.size(0) != B
            ):
                raise ValueError("Expected pair_target_embeddings of shape [B,D]")
            pair_indices = pair_indices.to(device=device)
            if (
                pair_indices.shape != (B,)
                or pair_indices.dtype != torch.long
                or not torch.equal(pair_indices.sort().values, torch.arange(B, device=device))
                or (pair_indices == torch.arange(B, device=device)).any()
            ):
                raise ValueError("pair_indices must be a derangement of the batch")

        if self.config.mode == "euclidean_fk":
            assert target_latents is not None
            with _autocast_disabled(cond_tokens):
                z1 = target_latents.to(device=device, dtype=torch.float32)
                z0 = torch.randn_like(z1)
                t_b = t_f.view(B, 1, 1) if t_f.ndim == 1 else t_f.unsqueeze(-1)

                # Clash 3: compute C1 latent channel mask BEFORE forming z_t so masked targets get
                # independent noise z_{t,j} = eps_{m,j} (ZERO leakage from masked target_latents!).
                c1_channel_mask = compute_c1_channel_mask(
                    bone_mask,
                    face_mask,
                    (B, T),
                    device,
                    torch.float32,
                    vae=vae,
                    latent_dim=z1.shape[-1],
                    latent_layout=self.config.latent_layout,
                    latent_6group_dims=self.config.latent_6group_dims,
                )
                if c1_channel_mask is not None:
                    fm_mask = c1_channel_mask * fmask.unsqueeze(-1)
                    active_c1 = fm_mask > 0.5
                    # Independent noise eps_m when s_j == 0 (never reads masked z1!)
                    z_t_f = torch.where(active_c1, (1.0 - t_b) * z0 + t_b * z1, z0)
                    u_t_f = torch.where(active_c1, z1 - z0, torch.zeros_like(z1))
                else:
                    fm_mask = None
                    active_c1 = fmask.unsqueeze(-1) > 0.5
                    z_t_f = torch.where(active_c1, (1.0 - t_b) * z0 + t_b * z1, z0)
                    u_t_f = torch.where(active_c1, z1 - z0, torch.zeros_like(z1))

            v_hat = predict_true(z_t_f.to(dtype))

            with _autocast_disabled(cond_tokens):
                v_hat_f = v_hat.float()
                if fh_scale != 1.0:
                    face_start = self._face_latent_start(vae, z1.shape[-1])
                    ch_w = torch.ones((1, 1, z1.shape[-1]), device=device, dtype=torch.float32)
                    if face_start < z1.shape[-1]:
                        ch_w[..., face_start:] = fh_scale
                else:
                    ch_w = None
                if fm_mask is not None:
                    sq = torch.where(fm_mask > 0.5, (v_hat_f - u_t_f).square(), torch.zeros_like(v_hat_f))
                    if ch_w is not None:
                        w_eff = fm_mask * ch_w
                        fm_loss = (sq * ch_w).sum() / w_eff.sum().clamp(min=1.0)
                    else:
                        fm_loss = sq.sum() / fm_mask.sum().clamp(min=1.0)
                else:
                    if ch_w is not None:
                        w_eff = fmask.unsqueeze(-1) * ch_w
                        fm_loss = ((v_hat_f - u_t_f).square() * w_eff).sum() / w_eff.sum().clamp(min=1.0)
                    else:
                        fm_elem = (v_hat_f - u_t_f).square().mean(dim=-1)
                        fm_loss = (fm_elem * fmask).sum() / fmask.sum().clamp(min=1.0)

            if return_teacher:
                losses.update(state_t=z_t_f.to(dtype), t=t_in, target_velocity=u_t_f.to(dtype))
            losses["fm_loss"] = fm_loss
            total = fm_loss + duration_loss_weight * dur_loss.float()

            if pair_indices is not None:
                foil_u = torch.where(active_c1 & active_c1[pair_indices], z1[pair_indices] - z0, torch.zeros_like(z1))
                losses["pair_loss"] = pair_loss(z_t_f.to(dtype), v_hat, u_t_f, foil_u, c1_channel_mask)
                total = total + pair_weight * losses["pair_loss"]

            # Clash 5: endpoint-covering physics weight w_phys(t) = t^2 / max(1 - t, 0.05)
            if vae is not None and target_root_xyz is not None and target_rot is not None and fk_loss_weight > 0.0:
                with _autocast_disabled(cond_tokens):
                    z1_hat = z_t_f + (1.0 - t_b) * v_hat_f
                    t_sample_w = endpoint_physics_weight(t_f.mean(dim=-1) if t_f.ndim == 2 else t_f).detach()
                decoded = vae.decode(z1_hat.to(dtype), padding_mask=padding_mask)
                phys = criterion(
                    pred_root=decoded.root_xyz,
                    pred_rot=decoded.rot6d,
                    target_root=target_root_xyz,
                    target_rot=target_rot,
                    pred_face=decoded.face_weights,
                    target_face=target_face_weights,
                    contact_word=contact_word,
                    bone_mask=bone_mask,
                    face_mask=face_mask,
                    frame_mask=padding_mask,
                    has_3d=has_3d,
                    hand_angles_bounded=decoded.left_hand_angles is not None,
                    sample_weight=t_sample_w,
                )
                total = total + fk_loss_weight * phys["total"]
                if fh_scale > 1.0:
                    head_neck_w = torch.zeros((NUM_BONES,), device=device, dtype=torch.float32)
                    head_neck_w[NECK_IDX] = 1.0
                    head_neck_w[HEAD_IDX] = 1.0
                    head_geo = rotation_geodesic_loss(
                        decoded.rot6d,
                        target_rot,
                        bone_mask=bone_mask,
                        frame_mask=padding_mask,
                        bone_weights=head_neck_w,
                        sample_weight=t_sample_w,
                    )
                    total = total + fk_loss_weight * (fh_scale - 1.0) * head_geo
                    losses["phys_head_neck_geodesic"] = head_geo
                for k, v in phys.items():
                    losses[f"phys_{k}"] = v

            losses["total"] = total
            return losses

        # --- Experiment C2: True SO(3) Tangent-Space Rotation Flow Matching (FP32 geometry island) ---
        assert target_root_xyz is not None and target_rot is not None and target_face_weights is not None
        with _autocast_disabled(cond_tokens):
            r1 = target_root_xyz.to(device=device, dtype=torch.float32)
            R1 = _ensure_rot_matrices(target_rot.to(device=device, dtype=torch.float32))
            f1 = target_face_weights.to(device=device, dtype=torch.float32)

            bmask = _normalize_bone_mask(bone_mask, (B, T), NUM_BONES, device, torch.float32) * fmask.unsqueeze(-1)
            b_active = bmask > 0.5
            root_axis_mask = torch.ones((B, T, 3), device=device, dtype=torch.float32)
            if has_3d is not None:
                h3 = has_3d.to(device=device, dtype=torch.float32)
                while h3.ndim < 2:
                    h3 = h3.unsqueeze(-1)
                h3_e = h3.expand(B, T)
                root_axis_mask = torch.stack((torch.ones_like(h3_e), torch.ones_like(h3_e), h3_e), dim=-1)
            root_mask = root_axis_mask * fmask.unsqueeze(-1)
            r_active = root_mask > 0.5
            fm_face = _normalize_face_mask(face_mask, f1, fmask)
            f_active = fm_face > 0.5

            # Sanitize hidden targets BEFORE geodesic interpolation so hidden ±1000 never leaks into x_t!
            eye3 = torch.eye(3, device=device, dtype=torch.float32).expand_as(R1)
            R1_clean = torch.where(b_active[..., None, None], R1, eye3)
            r1_clean = torch.where(r_active, r1, torch.zeros_like(r1))
            f1_clean = torch.where(f_active, f1, torch.zeros_like(f1))

            r0 = torch.randn_like(r1)
            R0 = self._sample_so3_prior(B, T, device=device, dtype=torch.float32)
            f0 = torch.randn_like(f1)

            R_rel = torch.matmul(R0.transpose(-1, -2), R1_clean)
            omega_target_raw = so3_log(R_rel)
            omega_target = torch.where(b_active.unsqueeze(-1), omega_target_raw, torch.zeros_like(omega_target_raw))

            t_b = t_f.view(B, 1, 1) if t_f.ndim == 1 else t_f.unsqueeze(-1)
            t_rot = t_b.unsqueeze(-1)
            R_t = torch.where(b_active[..., None, None], torch.matmul(R0, so3_exp(t_rot * omega_target)), R0)
            r_t = torch.where(r_active, (1.0 - t_b) * r0 + t_b * r1_clean, r0)
            f_t = torch.where(f_active, (1.0 - t_b) * f0 + t_b * f1_clean, f0)
            u_r = torch.where(r_active, r1_clean - r0, torch.zeros_like(r0))
            u_f = torch.where(f_active, f1_clean - f0, torch.zeros_like(f0))

            x_t_f = pack_flat_frame(r_t, matrix_to_rot6d(R_t), f_t)

        x_t = x_t_f.to(dtype)
        if return_teacher:
            losses.update(
                state_t=x_t,
                t=t_in,
                target_velocity=torch.cat((u_r, omega_target.flatten(-2), u_f), -1).to(dtype),
            )
        v_hat = predict_true(x_t)

        with _autocast_disabled(cond_tokens):
            v_r_hat, omega_hat, v_f_hat = self._split_tangent_velocity(v_hat.float())

            so3_err = torch.where(b_active, (omega_hat - omega_target).square().mean(dim=-1), torch.zeros_like(bmask))
            so3_loss = so3_err.sum() / bmask.sum().clamp(min=1.0)

            root_sq = torch.where(r_active, (v_r_hat - u_r).square(), torch.zeros_like(v_r_hat))
            root_fm_loss = root_sq.sum() / root_mask.sum().clamp(min=1.0)

            face_sq = torch.where(f_active, (v_f_hat - u_f).square(), torch.zeros_like(v_f_hat))
            face_fm_loss = _masked_mean(face_sq, fm_face)

            fm_loss = so3_loss + root_fm_loss + fh_scale * face_fm_loss
            losses["fm_loss"] = fm_loss
            losses["so3_loss"] = so3_loss
            losses["root_fm_loss"] = root_fm_loss
            losses["face_fm_loss"] = face_fm_loss
            total = fm_loss + duration_loss_weight * dur_loss.float()

        if pair_indices is not None:
            # P0-03: Exact all-channel endpoint displacement from (r_t, R_t, f_t) to true vs foil endpoints!
            ref_disp = c2_endpoint_displacement(r_t, R_t, f_t, r1_clean, R1_clean, f1_clean)
            foil_disp = c2_endpoint_displacement(
                r_t, R_t, f_t, r1_clean[pair_indices], R1_clean[pair_indices], f1_clean[pair_indices]
            )
            channels = torch.cat((root_axis_mask, bmask.repeat_interleave(3, -1), fm_face), -1)
            losses["pair_loss"] = pair_loss(x_t, v_hat, ref_disp, foil_disp, channels, is_c2_disp=True)
            total = total + pair_weight * losses["pair_loss"]

        # One-step clean SO(3) manifold endpoint for differentiable FK + physics supervision
        # P0-03: DO NOT .clamp(0, 1) f1_hat during training (preserves 100% face gradients!)
        # Clash 5: Endpoint-covering physics weight w_phys(t) = t^2 / max(1 - t, 0.05)
        if fk_loss_weight > 0.0:
            with _autocast_disabled(cond_tokens):
                r1_hat = r_t + (1.0 - t_b) * v_r_hat
                R1_hat = torch.matmul(R_t, so3_exp((1.0 - t_rot) * omega_hat))
                f1_hat = f_t + (1.0 - t_b) * v_f_hat  # Unclamped during training!
                sample_t_weight = endpoint_physics_weight(t_f.mean(dim=-1) if t_f.ndim == 2 else t_f).detach()
            phys = criterion(
                pred_root=r1_hat,
                pred_rot=R1_hat,
                target_root=r1_clean,
                target_rot=R1_clean,
                pred_face=f1_hat,
                target_face=f1_clean,
                contact_word=contact_word,
                bone_mask=bone_mask,
                face_mask=face_mask,
                frame_mask=padding_mask,
                has_3d=has_3d,
                sample_weight=sample_t_weight,
            )
            total = total + fk_loss_weight * phys["total"]
            if fh_scale > 1.0:
                head_neck_w = torch.zeros((NUM_BONES,), device=device, dtype=torch.float32)
                head_neck_w[NECK_IDX] = 1.0
                head_neck_w[HEAD_IDX] = 1.0
                head_geo = rotation_geodesic_loss(
                    R1_hat,
                    R1_clean,
                    bone_mask=bone_mask,
                    frame_mask=padding_mask,
                    bone_weights=head_neck_w,
                    sample_weight=sample_t_weight,
                )
                total = total + fk_loss_weight * (fh_scale - 1.0) * head_geo
                losses["phys_head_neck_geodesic"] = head_geo
            for k, v in phys.items():
                losses[f"phys_{k}"] = v

        losses["total"] = total
        return losses

    @torch.no_grad()
    def sample(
        self,
        cond_tokens: torch.Tensor,
        *,
        duration_frames: int | torch.Tensor | None = None,
        num_steps: int = 8,
        solver: ODESolver = "euler",
        discourse_state: torch.Tensor | None = None,
        anchor_latents: torch.Tensor | None = None,
        anchor_mask: torch.Tensor | None = None,
        cond_mask: torch.Tensor | None = None,
        vae: MotionVAE | None = None,
        sample_duration: bool = False,
        cfg_scales: tuple[float, ...] = (1.6, 3.2, 3.2, 2.2),
        chunk_ids: torch.Tensor | None = None,
        first_chunk_frames: int | None = None,
        window_frames: int | None = None,
        generator: torch.Generator | None = None,
    ) -> CFMSampleOutput:
        """Integrate from t=0 to t=1 with the same checkpoint policy as streaming."""
        if num_steps < 1:
            raise ValueError(f"num_steps must be >= 1, got {num_steps}")
        if solver not in ("euler", "midpoint"):
            raise ValueError(f"Unsupported ODE solver: {solver!r}")

        B = cond_tokens.shape[0]
        device, dtype = cond_tokens.device, cond_tokens.dtype
        ode_dtype = torch.float32 if dtype in (torch.float16, torch.bfloat16) else dtype

        with _autocast_disabled(cond_tokens):
            if duration_frames is None:
                dur_pred = self.predict_duration(
                    cond_tokens,
                    discourse_state=discourse_state,
                    cond_mask=cond_mask,
                    sample=sample_duration,
                    generator=generator,
                )
                dur_vec = (dur_pred.sampled_frames if sample_duration else dur_pred.mean_frames).to(ode_dtype)
                T = max(1, int(torch.ceil(dur_vec.max()).item()))
            elif isinstance(duration_frames, int):
                T = duration_frames
                dur_vec = torch.full((B,), float(T), device=device, dtype=ode_dtype)
            else:
                dur_vec = duration_frames.reshape(B).to(device=device, dtype=ode_dtype).clamp(min=1.0)
                T = max(1, int(torch.ceil(dur_vec.max()).item()))

            frame_idx = torch.arange(T, device=device).unsqueeze(0)
            padding_mask = frame_idx < torch.ceil(dur_vec).long().unsqueeze(1)
            num_steps, solver, step_h, use_cfg_any = self._sampling_schedule(num_steps, solver, cfg_scales)
            dt = 1.0 / float(num_steps)

            scales = self._guidance_scales(cond_tokens, cfg_scales, vae).to(ode_dtype)
            valid = _caption_mask(cond_tokens, cond_mask)
            shared = dict(
                discourse_state=discourse_state,
                anchor_latents=anchor_latents,
                anchor_mask=anchor_mask,
                padding_mask=padding_mask,
            )
            extra_kw: dict[str, Any] = {}
            if step_h is not None:
                extra_kw["step_size"] = step_h
            if chunk_ids is not None:
                extra_kw["chunk_ids"] = chunk_ids
            if first_chunk_frames is not None:
                extra_kw["first_chunk_frames"] = first_chunk_frames
            if window_frames is not None:
                extra_kw["window_frames"] = window_frames

            doubled = {k: torch.cat((v, v)) if v is not None else None for k, v in shared.items()}
            doubled_extra = dict(extra_kw)
            if chunk_ids is not None and chunk_ids.ndim == 2:
                doubled_extra["chunk_ids"] = torch.cat((chunk_ids, chunk_ids), dim=0)

            dur_model = dur_vec.to(dtype)

            def velocity(state, time, time_value):
                # P1-04 exact CFG window: 1e-9 guard fixes IEEE 754 19*(1/20)=0.9500000000000001 (18/20 exact!)
                if not (0.08 - 1e-9 <= time_value <= 0.95 + 1e-9) or not use_cfg_any:
                    return self(state, time, cond_tokens, dur_model, cond_mask=valid, **shared, **extra_kw).to(ode_dtype)
                both = self(
                    torch.cat((state, state)),
                    torch.cat((time, time)),
                    torch.cat((cond_tokens, cond_tokens)),
                    torch.cat((dur_model, dur_model)),
                    cond_mask=torch.cat((valid, torch.zeros_like(valid))),
                    **doubled,
                    **doubled_extra,
                ).to(ode_dtype)
                conditional, null = both.chunk(2)
                return null + scales * (conditional - null)

            if self.config.mode == "euclidean_fk":
                z = torch.randn(
                    B, T, self.config.latent_dim, device=device, dtype=ode_dtype, generator=generator
                )
                for step in range(num_steps):
                    t_val = step / float(num_steps)
                    t_vec = torch.full((B,), t_val, device=device, dtype=dtype)
                    v0 = velocity(z.to(dtype), t_vec, t_val)
                    if solver == "euler":
                        z = z + dt * v0
                    else:
                        z_mid = z + (0.5 * dt) * v0
                        t_mid_val = (step + 0.5) / float(num_steps)
                        t_mid = torch.full((B,), t_mid_val, device=device, dtype=dtype)
                        v_mid = velocity(z_mid.to(dtype), t_mid, t_mid_val)
                        z = z + dt * v_mid

                z_out = z.to(dtype)
                if vae is not None:
                    dec = vae.decode(z_out, padding_mask=padding_mask)
                    rot_mats = rot6d_to_matrix(dec.rot6d.float())
                    return CFMSampleOutput(
                        duration_frames=dur_vec,
                        latents=z_out,
                        root_xyz=dec.root_xyz,
                        rot6d=dec.rot6d,
                        rot_mats=rot_mats,
                        face_weights=dec.face_weights,
                    )
                return CFMSampleOutput(duration_frames=dur_vec, latents=z_out)

            # --- Experiment C2: Lie-Group Integration R <- R @ exp(dt * omega_hat) in FP32 ---
            r = torch.randn(B, T, 3, device=device, dtype=ode_dtype, generator=generator)
            R = self._sample_so3_prior(B, T, device=device, dtype=ode_dtype, generator=generator)
            f = torch.randn(B, T, NUM_FACE_CHANNELS, device=device, dtype=ode_dtype, generator=generator)

            for step in range(num_steps):
                t_val = step / float(num_steps)
                t_vec = torch.full((B,), t_val, device=device, dtype=dtype)
                x_t = pack_flat_frame(r, matrix_to_rot6d(R), f).to(dtype)
                v0 = velocity(x_t, t_vec, t_val)
                vr0, om0, vf0 = self._split_tangent_velocity(v0)

                if solver == "euler":
                    r = r + dt * vr0
                    R = torch.matmul(R, so3_exp(dt * om0))
                    f = f + dt * vf0
                else:
                    r_mid = r + (0.5 * dt) * vr0
                    R_mid = torch.matmul(R, so3_exp((0.5 * dt) * om0))
                    f_mid = f + (0.5 * dt) * vf0
                    t_mid_val = (step + 0.5) / float(num_steps)
                    t_mid = torch.full((B,), t_mid_val, device=device, dtype=dtype)
                    x_mid = pack_flat_frame(r_mid, matrix_to_rot6d(R_mid), f_mid).to(dtype)
                    v_mid = velocity(x_mid, t_mid, t_mid_val)
                    vr_m, om_m, vf_m = self._split_tangent_velocity(v_mid)
                    r = r + dt * vr_m
                    R = torch.matmul(R, so3_exp(dt * om_m))
                    f = f + dt * vf_m

            f = f.clamp(0.0, 1.0)
            rot6d = matrix_to_rot6d(R)
            return CFMSampleOutput(
                duration_frames=dur_vec,
                latents=None,
                root_xyz=r,
                rot6d=rot6d,
                rot_mats=R,
                face_weights=f,
            )

    def count_parameters(self) -> dict[str, int]:
        """Return exact trainable parameter counts for the flow head and its subcomponents."""
        blocks = sum(p.numel() for p in self.blocks.parameters())
        duration = sum(p.numel() for p in self.duration_predictor.parameters())
        total = sum(p.numel() for p in self.parameters())
        return {
            "blocks": blocks,
            "duration_predictor": duration,
            "projections_and_heads": total - blocks - duration,
            "total": total,
        }
