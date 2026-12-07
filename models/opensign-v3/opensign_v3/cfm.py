"""Stage 2 Duration-Conditioned Chunk Flow Matching Head (``~30M``-class DiT / AdaLN-Zero).

Implements OpenDeaf v3.1 Section 4.2 Flagship Candidate C:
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
       via the exact Lie-group update ``R <- R exp(dt * omega_hat)`` with safe near-pi handling!

Also includes:
  - Explicit log-normal duration predictor ``p(D | x, h)`` conditioned on text/LLM tokens ``x``
    and persistent discourse state ``h`` (entity loci ``[LOC_L]/[LOC_R]``, role shifts).
  - SignRR soft-core stroke/hold tapered-mask conditioning (``anchor_mask``, ``anchor_latents``)
    with training-time anchor dropout for graceful handling of retrieval misses.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, Literal

import torch
import torch.nn as nn
import torch.nn.functional as F

from .losses import (MotionLossWeights, OpenSignMotionLoss, _ensure_rot_matrices,
                     _masked_mean, _normalize_bone_mask, _normalize_face_mask)
from .rig import (
    FRAME_FLAT_DIM,
    NUM_BONES,
    NUM_FACE_CHANNELS,
    matrix_to_rot6d,
    pack_flat_frame,
    random_so3,
    rot6d_to_matrix,
    so3_exp,
    so3_log,
)
from .vae import MotionVAE, _apply_rope, build_chunk_causal_mask

CFMMode = Literal["euclidean_fk", "so3_tangent"]
SO3Prior = Literal["uniform", "gaussian"]
ODESolver = Literal["euler", "midpoint"]

SO3_TANGENT_DIM = 3 + NUM_BONES * 3 + NUM_FACE_CHANNELS  # 3 + 165 + 52 = 220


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
        return cls(**data)


def compute_minimal_pair_separation_loss(
    z_a: torch.Tensor, z_b: torch.Tensor, u_a: torch.Tensor, u_b: torch.Tensor,
    margin: float = 0.25,
) -> torch.Tensor:
    """Symmetric margin for two motion predictions and their paired reference embeddings.

    Inputs share shape [batch, ..., embedding]. Callers can supply frozen semantic
    embeddings or use pooled, unit-normalized velocities in the training path.
    """
    if not (z_a.shape == z_b.shape == u_a.shape == u_b.shape) or margin < 0:
        raise ValueError("Expected four identically shaped embeddings and a nonnegative margin")
    difference = u_a.float() - u_b.float()
    a = (z_a.float() * difference).sum(-1)
    b = (z_b.float() * difference).sum(-1)
    return (F.relu(margin - a) + F.relu(margin + b)).mean()


def _caption_mask(tokens: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
    if mask is None:
        return torch.ones(tokens.shape[:2], device=tokens.device, dtype=torch.bool)
    if mask.shape != tokens.shape[:2]:
        raise ValueError("Expected cond_mask of shape [B,L]")
    return mask.to(device=tokens.device, dtype=torch.bool)


def sinusoidal_embedding(values: torch.Tensor, dim: int, max_period: float = 10_000.0) -> torch.Tensor:
    """Create sinusoidal embeddings ``[..., dim]`` from scalar values ``[...]``."""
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
    return emb.to(values.dtype)


def make_tapered_stroke_mask(
    seq_len: int,
    stroke_start: int,
    stroke_end: int,
    taper_frames: int = 3,
    *,
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Construct a SignRR soft-core raised-cosine tapered stroke/hold mask ``[T, 1]``.

    Values are ``1.0`` inside the distinctive stroke/hold ``[stroke_start, stroke_end)``,
    smoothly taper from ``0 -> 1`` over ``taper_frames`` approach frames and ``1 -> 0`` over
    ``taper_frames`` release frames, and ``0.0`` elsewhere (leaving approach, release, and
    non-stroke frames unconstrained).
    """
    mask = torch.zeros(seq_len, device=device, dtype=dtype)
    s = max(0, min(stroke_start, seq_len))
    e = max(s, min(stroke_end, seq_len))
    mask[s:e] = 1.0

    if taper_frames > 0:
        # Approach ramp: [s - taper_frames, s)
        for k in range(1, taper_frames + 1):
            idx = s - k
            if 0 <= idx < seq_len:
                progress = (taper_frames - k + 0.5) / taper_frames
                mask[idx] = 0.5 * (1.0 - math.cos(math.pi * progress))
        # Release ramp: [e, e + taper_frames)
        for k in range(taper_frames):
            idx = e + k
            if 0 <= idx < seq_len:
                progress = (taper_frames - k - 0.5) / taper_frames
                mask[idx] = 0.5 * (1.0 - math.cos(math.pi * progress))

    return mask.unsqueeze(-1)


@dataclass
class DurationPrediction:
    """Predicted log-normal clip/phrase duration distribution ``p(D | x, h)`` in 30 Hz frames."""

    mean_frames: torch.Tensor      # [B]
    mu_log_d: torch.Tensor         # [B]
    log_std_log_d: torch.Tensor    # [B]
    sampled_frames: torch.Tensor   # [B]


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

        params = self.mlp(mlp_in).float()
        mu_log_d = params[..., 0].clamp(math.log(self.min_frames), math.log(self.max_frames))
        log_std = params[..., 1].clamp(-3.0, 1.0)

        mean_frames = torch.exp(mu_log_d).clamp(self.min_frames, self.max_frames)
        if sample:
            eps = torch.randn(mu_log_d.shape, device=mu_log_d.device, dtype=mu_log_d.dtype, generator=generator)
            sampled = torch.exp(mu_log_d + torch.exp(log_std) * eps).clamp(self.min_frames, self.max_frames)
        else:
            sampled = mean_frames

        return DurationPrediction(
            mean_frames=mean_frames,
            mu_log_d=mu_log_d,
            log_std_log_d=log_std,
            sampled_frames=sampled,
        )

    @staticmethod
    def loss(pred: DurationPrediction, target_frames: torch.Tensor) -> torch.Tensor:
        """Log-normal NLL + Smooth-L1 loss on target duration in 30 Hz frames."""
        log_target = torch.log(target_frames.float().clamp(min=1.0))
        mu = pred.mu_log_d.float()
        log_std = pred.log_std_log_d.float()
        var = torch.exp(2.0 * log_std)
        nll = 0.5 * (((log_target - mu) ** 2) / var + 2.0 * log_std)
        l1 = F.smooth_l1_loss(mu, log_target, beta=0.1)
        return (nll.mean() + l1).to(pred.mu_log_d.dtype)


def _modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return x * (1.0 + scale.unsqueeze(1)) + shift.unsqueeze(1)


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
        # Near-zero gate initialization preserves identity skip path while ensuring non-zero
        # gradients flow through every DiT block from step 0.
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
    ) -> torch.Tensor:
        B, T, D = x.shape
        L = cond_hidden.shape[1]
        (
            shift_sa, scale_sa, gate_sa,
            shift_ca, scale_ca, gate_ca,
            shift_ff, scale_ff, gate_ff,
        ) = self.adaLN_modulation(c_global).chunk(9, dim=-1)

        # 1. Chunk-causal RoPE self-attention
        h = _modulate(self.norm1(x), shift_sa, scale_sa)
        qkv = self.self_qkv(h).reshape(B, T, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(dim=0)
        q = _apply_rope(q, theta=self.rope_theta)
        k = _apply_rope(k, theta=self.rope_theta)
        sa = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=self_attn_mask,
            dropout_p=self.dropout if self.training else 0.0,
        )
        sa = sa.transpose(1, 2).reshape(B, T, D)
        x = x + gate_sa.unsqueeze(1) * self.drop(self.self_proj(sa))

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
        x = x + gate_ca.unsqueeze(1) * self.drop(residual)

        # 3. Feed-forward network
        hf = _modulate(self.norm3(x), shift_ff, scale_ff)
        ff = self.fc2(self.drop(F.gelu(self.fc1(hf))))
        x = x + gate_ff.unsqueeze(1) * self.drop(ff)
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


class ChunkFlowMatchingHead(nn.Module):
    """Stage 2 Duration-Conditioned Chunk Flow Matching Head (C1 Euclidean+FK & C2 SO(3) Tangent)."""

    def __init__(self, config: CFMConfig | None = None) -> None:
        super().__init__()
        self.config = config or CFMConfig()
        c = self.config
        D = c.d_model

        # Conditioning projections
        self.motion_criterion = OpenSignMotionLoss()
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
        self.pair_projection = (nn.Linear(c.velocity_out_dim, c.pair_embedding_dim, bias=False)
                                if c.pair_embedding_dim is not None else None)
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
        return base + self.discourse_proj(discourse_state.to(device=device, dtype=dtype))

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

        t_vec = t.reshape(B).to(device=device, dtype=dtype)
        dur_vec = duration_frames.reshape(B).to(device=device, dtype=dtype).clamp(min=1.0)

        t_emb = self.time_mlp(sinusoidal_embedding(t_vec * 1000.0, self.config.d_model))
        d_emb = self.duration_mlp(sinusoidal_embedding(torch.log(dur_vec) * 100.0, self.config.d_model))
        c_global = t_emb + d_emb + disc_hidden

        # Relative temporal phase tau in [0, 1] inside the predicted sign duration D
        frame_idx = torch.arange(T, device=device, dtype=dtype).unsqueeze(0)  # [1, T]
        phase = (frame_idx / (dur_vec.unsqueeze(1) - 1.0).clamp(min=1.0)).clamp(0.0, 1.0)
        phase_emb = self.phase_proj(sinusoidal_embedding(phase * 1000.0, self.config.d_model))

        masked_anchor, mask_feat = self._prepare_anchor_inputs(
            x_t, anchor_latents, anchor_mask, apply_dropout=apply_anchor_dropout
        )
        h = self.in_proj(torch.cat((x_t, masked_anchor, mask_feat), dim=-1)) + phase_emb

        self_attn_mask = build_chunk_causal_mask(T, self.config.chunk_size, device, padding_mask)
        null = self.null_cond_token.to(cond_hidden).expand(B, -1, -1)
        cond_hidden = torch.cat((null, cond_hidden), dim=1)
        cross_attn_mask = F.pad(valid, (1, 0), value=True)[:, None, None, :]
        has_text = valid.any(-1)
        for blk in self.blocks:
            h = blk(h, c_global, cond_hidden, self_attn_mask, cross_attn_mask, has_text)

        shift_f, scale_f = self.final_adaLN(c_global).chunk(2, dim=-1)
        h = _modulate(self.final_norm(h), shift_f, scale_f)
        return self.out_proj(h)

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
        noise = torch.randn_like(target_dur) * self.config.duration_noise_std
        return (target_dur * torch.exp(noise)).clamp(
            self.config.min_duration_frames, self.config.max_duration_frames
        )

    def _guidance_scales(
        self, reference: torch.Tensor, scales: tuple[float, float, float, float], vae: MotionVAE | None
    ) -> torch.Tensor:
        body, left, right, face = scales
        if self.config.mode == "so3_tangent":
            # Tangent order: root, body bones 0..21, eyes/jaw 22..24,
            # left fingers 25..39, right fingers 40..54, ARKit channels.
            parts = ((body, 69), (face, 9), (left, 45), (right, 45), (face, 52))
        else:
            dims = self.config.latent_part_dims
            if vae is not None:
                c = vae.config
                dims = (c.body_latent_dim, c.lh_latent_dim, c.rh_latent_dim, c.face_latent_dim)
            if dims is None:
                if self.config.latent_dim != 112:
                    # Old, unpartitioned latent configurations have no anatomical mapping.
                    return reference.new_ones(self.config.latent_dim)
                dims = (32, 32, 32, 16)
            if len(dims) != 4 or min(dims) <= 0 or sum(dims) != self.config.latent_dim:
                raise ValueError("latent_part_dims must partition latent_dim into four branches")
            parts = zip(scales, dims)
        return torch.cat([reference.new_full((width,), scale) for scale, width in parts])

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
    ) -> dict[str, torch.Tensor]:
        """Compute C1 or C2 flow matching and optional paired-caption supervision.

        pair_indices maps each batch row to a foil. Both captions see identical
        noise, flow time, history and dropout. The default compares pooled velocities;
        C1 can also compare one-step clean latent estimates. pair_projection can
        map either representation into cached, frozen pair_target_embeddings [B,D].
        """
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

        if padding_mask is None:
            fmask = torch.ones(B, T, device=device, dtype=dtype)
        else:
            fmask = padding_mask.to(device=device, dtype=dtype)

        if target_duration_frames is None:
            target_duration_frames = fmask.sum(dim=-1).clamp(min=1.0)
        else:
            target_duration_frames = target_duration_frames.to(device=device, dtype=dtype)

        true_mask = _caption_mask(cond_tokens, cond_mask)
        cond_mask = true_mask
        if self.training and self.config.caption_dropout_prob > 0:
            keep_text = torch.rand(B, 1, device=device) >= self.config.caption_dropout_prob
            cond_mask = true_mask & keep_text

        # Explicit duration prediction loss p(D | x, h)
        dur_pred = self.predict_duration(cond_tokens, discourse_state=discourse_state, cond_mask=cond_mask)
        dur_loss = DurationPredictor.loss(dur_pred, target_duration_frames)
        cond_dur = self._noisy_training_duration(target_duration_frames)

        # Sample flow time t in (0, 1)
        if t is None:
            t = torch.rand(B, device=device, dtype=dtype).clamp(1e-4, 1.0 - 1e-4)
        else:
            t = t.reshape(B).to(device=device, dtype=dtype)

        losses: dict[str, torch.Tensor] = {"duration_loss": dur_loss}
        criterion = self.motion_criterion if motion_loss_weights is None else OpenSignMotionLoss(motion_loss_weights)

        def predict(state, tokens, mask):
            return self(state, t, tokens, cond_dur, discourse_state=discourse_state,
                        anchor_latents=anchor_latents, anchor_mask=anchor_mask,
                        cond_mask=mask, padding_mask=padding_mask, apply_anchor_dropout=True)

        def predict_true(state):
            if pair_indices is None:
                return predict(state, cond_tokens, cond_mask)
            # Replay the same attention and anchor dropout for the foil forward.
            # fork_rng restores CPU state as well as the active accelerator state.
            device_type = device.type if device.type != "cpu" else "cuda"
            devices = [device] if device.type != "cpu" else []
            with torch.random.fork_rng(devices=devices, device_type=device_type):
                return predict(state, cond_tokens, cond_mask)

        def pair_loss(state, a, velocity_targets, foil_targets, channel_mask=None):
            indices = pair_indices
            b = predict(state, cond_tokens[indices], true_mask[indices])
            observed = (fmask * fmask[indices]).unsqueeze(-1)
            valid_pair = cond_mask.any(-1) & true_mask[indices].any(-1) & observed.any(1).squeeze(-1)
            if channel_mask is not None:
                observed = observed * channel_mask * channel_mask[indices]
            if pair_representation == "latent":
                # Both estimates start from the same teacher state. The positive
                # and foil references are the respective *clean* motion endpoints.
                a = state + (1 - t[:, None, None]) * a
                b = state + (1 - t[:, None, None]) * b
                velocity_targets, foil_targets = target_latents, target_latents[indices]

            def embed(v):
                pooled = (v.float() * observed).sum(1) / observed.sum(1).clamp_min(1)
                if pair_projection is not None:
                    pooled = pair_projection(pooled.to(v.dtype))
                return F.normalize(pooled.float(), dim=-1)[valid_pair]

            if not valid_pair.any():
                return (a.sum() + b.sum()) * 0
            if pair_target_embeddings is None:
                target_a, target_b = embed(velocity_targets).detach(), embed(foil_targets).detach()
            else:
                target = F.normalize(pair_target_embeddings.detach().float().to(device), dim=-1)
                target_a, target_b = target[valid_pair], target[indices][valid_pair]
            return compute_minimal_pair_separation_loss(embed(a), embed(b), target_a, target_b, pair_margin)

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
            if (pair_indices.shape != (B,) or pair_indices.dtype != torch.long or
                not torch.equal(pair_indices.sort().values, torch.arange(B, device=device)) or
                (pair_indices == torch.arange(B, device=device)).any()):
                raise ValueError("pair_indices must be a derangement of the batch")

        if self.config.mode == "euclidean_fk":
            assert target_latents is not None
            z1 = target_latents.to(device=device, dtype=dtype)
            z0 = torch.randn_like(z1)
            t_b = t.view(B, 1, 1)
            z_t = (1.0 - t_b) * z0 + t_b * z1
            u_t = z1 - z0

            v_hat = predict_true(z_t)

            # Mask unobserved VAE latent branches so missing hands/face never supervise neutral fills
            c1_channel_mask: torch.Tensor | None = None
            if bone_mask is not None or face_mask is not None:
                base_vae = getattr(vae, "vae", vae) if vae is not None else None
                if base_vae is not None and hasattr(base_vae, "config"):
                    b_dims = (
                        int(base_vae.config.body_latent_dim),
                        int(base_vae.config.lh_latent_dim),
                        int(base_vae.config.rh_latent_dim),
                        int(base_vae.config.face_latent_dim),
                    )
                elif z1.shape[-1] == 112:
                    b_dims = (32, 32, 32, 16)
                else:
                    b_dims = None
                if b_dims is not None and sum(b_dims) == z1.shape[-1]:
                    bm = _normalize_bone_mask(bone_mask, (B, T), NUM_BONES, device, dtype)
                    body_obs = (bm[..., :25].amax(dim=-1, keepdim=True) > 0.5).to(dtype)
                    lh_obs = (
                        ((bm[..., 9:10] > 0.5) & (bm[..., 25:40].amax(dim=-1, keepdim=True) > 0.5))
                        if bone_mask is not None
                        else torch.ones((B, T, 1), device=device, dtype=dtype)
                    ).to(dtype)
                    rh_obs = (
                        ((bm[..., 13:14] > 0.5) & (bm[..., 40:55].amax(dim=-1, keepdim=True) > 0.5))
                        if bone_mask is not None
                        else torch.ones((B, T, 1), device=device, dtype=dtype)
                    ).to(dtype)
                    if face_mask is not None:
                        fm_b = _normalize_face_mask(
                            face_mask, torch.zeros((B, T, NUM_FACE_CHANNELS), device=device, dtype=dtype), None
                        )
                        face_obs = (fm_b.amax(dim=-1, keepdim=True) > 0.5).to(dtype)
                    else:
                        face_obs = torch.ones((B, T, 1), device=device, dtype=dtype)
                    c1_channel_mask = torch.cat(
                        (
                            body_obs.expand(B, T, b_dims[0]),
                            lh_obs.expand(B, T, b_dims[1]),
                            rh_obs.expand(B, T, b_dims[2]),
                            face_obs.expand(B, T, b_dims[3]),
                        ),
                        dim=-1,
                    )

            if c1_channel_mask is not None:
                fm_mask = c1_channel_mask * fmask.unsqueeze(-1)
                fm_loss = ((v_hat - u_t).pow(2) * fm_mask).sum() / fm_mask.sum().clamp(min=1.0)
            else:
                fm_elem = (v_hat - u_t).pow(2).mean(dim=-1)  # [B, T]
                fm_loss = (fm_elem * fmask).sum() / fmask.sum().clamp(min=1.0)
            if return_teacher:
                losses.update(state_t=z_t, t=t, target_velocity=u_t)
            losses["fm_loss"] = fm_loss
            total = fm_loss + duration_loss_weight * dur_loss

            if pair_indices is not None:
                losses["pair_loss"] = pair_loss(z_t, v_hat, u_t, z1[pair_indices] - z0, c1_channel_mask)
                total = total + pair_weight * losses["pair_loss"]

            # Differentiable FK + penetration/contact + physiological ROM via one-step clean latent.
            # Per-sample t^2 weighting compensates the one-step (1 - t) chain-rule factor so
            # pure-noise states (t ~ 0) do not dominate FK/physics gradients over clean states.
            if vae is not None and target_root_xyz is not None and target_rot is not None and fk_loss_weight > 0.0:
                z1_hat = z_t + (1.0 - t_b) * v_hat
                decoded = vae.decode(z1_hat, padding_mask=padding_mask)
                sample_t_weight = t.pow(2).detach()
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
                    sample_weight=sample_t_weight,
                )
                total = total + fk_loss_weight * phys["total"]
                for k, v in phys.items():
                    losses[f"phys_{k}"] = v

            losses["total"] = total
            return losses

        # --- Experiment C2: True SO(3) Tangent-Space Rotation Flow Matching ---
        assert target_root_xyz is not None and target_rot is not None and target_face_weights is not None
        r1 = target_root_xyz.to(device=device, dtype=dtype)
        R1 = _ensure_rot_matrices(target_rot).to(device=device, dtype=dtype)
        f1 = target_face_weights.to(device=device, dtype=dtype)

        r0 = torch.randn_like(r1)
        R0 = self._sample_so3_prior(B, T, device=device, dtype=dtype)
        f0 = torch.randn_like(f1)

        # Geodesic interpolation on SO(3): A = log(R_0^T R_1), R_t = R_0 exp(t A)
        R_rel = torch.matmul(R0.transpose(-1, -2), R1)
        omega_target = so3_log(R_rel)  # [B, T, 55, 3], safe near 0 and near pi!
        t_rot = t.view(B, 1, 1, 1)
        R_t = torch.matmul(R0, so3_exp(t_rot * omega_target))

        t_b = t.view(B, 1, 1)
        r_t = (1.0 - t_b) * r0 + t_b * r1
        f_t = (1.0 - t_b) * f0 + t_b * f1
        u_r = r1 - r0
        u_f = f1 - f0

        x_t = pack_flat_frame(r_t, matrix_to_rot6d(R_t), f_t)
        if return_teacher:
            losses.update(state_t=x_t, t=t, target_velocity=torch.cat((u_r, omega_target.flatten(-2), u_f), -1))
        v_hat = predict_true(x_t)
        v_r_hat, omega_hat, v_f_hat = self._split_tangent_velocity(v_hat)

        bmask = _normalize_bone_mask(bone_mask, (B, T), NUM_BONES, device, dtype) * fmask.unsqueeze(-1)
        so3_err = (omega_hat - omega_target).pow(2).mean(dim=-1)  # [B, T, 55]
        so3_loss = (so3_err * bmask).sum() / bmask.sum().clamp(min=1.0)

        root_axis_mask = torch.ones((B, T, 3), device=device, dtype=dtype)
        if has_3d is not None:
            h3 = has_3d.to(device=device, dtype=dtype)
            while h3.ndim < 2:
                h3 = h3.unsqueeze(-1)
            root_axis_mask = torch.stack((torch.ones_like(h3.expand(B, T)), torch.ones_like(h3.expand(B, T)), h3.expand(B, T)), dim=-1)
        root_mask = root_axis_mask * fmask.unsqueeze(-1)
        root_fm_loss = ((v_r_hat - u_r).pow(2) * root_mask).sum() / root_mask.sum().clamp(min=1.0)
        fm_face = _normalize_face_mask(face_mask, v_f_hat, fmask)
        face_fm_loss = _masked_mean((v_f_hat.float() - u_f.float()).square(), fm_face)

        fm_loss = so3_loss + root_fm_loss + face_fm_loss
        losses["fm_loss"] = fm_loss
        losses["so3_loss"] = so3_loss
        losses["root_fm_loss"] = root_fm_loss
        losses["face_fm_loss"] = face_fm_loss
        total = fm_loss + duration_loss_weight * dur_loss

        if pair_indices is not None:
            foil_omega = so3_log(R0.transpose(-1, -2) @ R1[pair_indices])
            reference = torch.cat((u_r, omega_target.flatten(-2), u_f), dim=-1)
            foil = torch.cat((r1[pair_indices] - r0, foil_omega.flatten(-2), f1[pair_indices] - f0), dim=-1)
            channels = torch.cat((root_axis_mask, bmask.repeat_interleave(3, -1), fm_face), -1)
            losses["pair_loss"] = pair_loss(x_t, v_hat, reference, foil, channels)
            total = total + pair_weight * losses["pair_loss"]

        # One-step clean SO(3) manifold endpoint for differentiable FK + physics supervision
        if fk_loss_weight > 0.0:
            r1_hat = r_t + (1.0 - t_b) * v_r_hat
            R1_hat = torch.matmul(R_t, so3_exp((1.0 - t_rot) * omega_hat))
            f1_hat = (f_t + (1.0 - t_b) * v_f_hat).clamp(0.0, 1.0)
            sample_t_weight = t.pow(2).detach()
            phys = criterion(
                pred_root=r1_hat,
                pred_rot=R1_hat,
                target_root=r1,
                target_rot=R1,
                pred_face=f1_hat,
                target_face=f1,
                contact_word=contact_word,
                bone_mask=bone_mask,
                face_mask=face_mask,
                frame_mask=padding_mask,
                has_3d=has_3d,
                sample_weight=sample_t_weight,
            )
            total = total + fk_loss_weight * phys["total"]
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
        cfg_scales: tuple[float, float, float, float] = (1.6, 3.2, 3.2, 2.2),
        generator: torch.Generator | None = None,
    ) -> CFMSampleOutput:
        """Integrate the learned ODE from ``t = 0`` to ``t = 1`` in ``num_steps`` (e.g. 4 or 8).

        - In ``euclidean_fk`` mode: integrates continuous 112D latents via Euler/Midpoint ODE
          and optionally decodes through ``vae`` into orthonormal ``SO(3)`` rotations.
        - In ``so3_tangent`` mode: integrates exact Lie-group updates
          ``R <- R @ exp(dt * omega_hat)`` (or Lie-Midpoint RK2), keeping every bone strictly
          on ``SO(3)`` at every step with zero drift!
        """
        if num_steps < 1:
            raise ValueError(f"num_steps must be >= 1, got {num_steps}")
        if solver not in ("euler", "midpoint"):
            raise ValueError(f"Unsupported ODE solver: {solver!r}")

        B = cond_tokens.shape[0]
        device, dtype = cond_tokens.device, cond_tokens.dtype

        if duration_frames is None:
            dur_pred = self.predict_duration(
                cond_tokens,
                discourse_state=discourse_state,
                cond_mask=cond_mask,
                sample=sample_duration,
                generator=generator,
            )
            dur_vec = dur_pred.sampled_frames if sample_duration else dur_pred.mean_frames
            T = max(1, int(torch.ceil(dur_vec.max()).item()))
        elif isinstance(duration_frames, int):
            T = duration_frames
            dur_vec = torch.full((B,), float(T), device=device, dtype=dtype)
        else:
            dur_vec = duration_frames.reshape(B).to(device=device, dtype=dtype).clamp(min=1.0)
            T = max(1, int(torch.ceil(dur_vec.max()).item()))

        frame_idx = torch.arange(T, device=device).unsqueeze(0)
        padding_mask = frame_idx < torch.ceil(dur_vec).long().unsqueeze(1)
        dt = 1.0 / float(num_steps)

        scales = self._guidance_scales(cond_tokens, cfg_scales, vae)
        valid = _caption_mask(cond_tokens, cond_mask)
        shared = dict(discourse_state=discourse_state, anchor_latents=anchor_latents,
                      anchor_mask=anchor_mask, padding_mask=padding_mask)
        doubled = {k: torch.cat((v, v)) if v is not None else None for k, v in shared.items()}

        def velocity(state, time, time_value):
            if not 0.08 <= time_value <= 0.95 or all(w == 1 for w in cfg_scales):
                return self(state, time, cond_tokens, dur_vec, cond_mask=valid, **shared)
            both = self(torch.cat((state, state)), torch.cat((time, time)),
                        torch.cat((cond_tokens, cond_tokens)), torch.cat((dur_vec, dur_vec)),
                        cond_mask=torch.cat((valid, torch.zeros_like(valid))), **doubled)
            conditional, null = both.chunk(2)
            return null + scales * (conditional - null)

        if self.config.mode == "euclidean_fk":
            z = torch.randn(
                B, T, self.config.latent_dim, device=device, dtype=dtype, generator=generator
            )
            for step in range(num_steps):
                t_val = step * dt
                t_vec = torch.full((B,), t_val, device=device, dtype=dtype)
                v0 = velocity(z, t_vec, t_val)
                if solver == "euler":
                    z = z + dt * v0
                else:
                    z_mid = z + (0.5 * dt) * v0
                    t_mid = torch.full((B,), t_val + 0.5 * dt, device=device, dtype=dtype)
                    v_mid = velocity(z_mid, t_mid, t_val + 0.5 * dt)
                    z = z + dt * v_mid

            if vae is not None:
                dec = vae.decode(z, padding_mask=padding_mask)
                rot_mats = rot6d_to_matrix(dec.rot6d)
                return CFMSampleOutput(
                    duration_frames=dur_vec,
                    latents=z,
                    root_xyz=dec.root_xyz,
                    rot6d=dec.rot6d,
                    rot_mats=rot_mats,
                    face_weights=dec.face_weights,
                )
            return CFMSampleOutput(duration_frames=dur_vec, latents=z)

        # --- Experiment C2: Lie-Group Integration R <- R @ exp(dt * omega_hat) ---
        # Integrate SO(3) state in float32 (even under BF16 models) so multi-step Lie products
        # never accumulate low-precision orthonormality drift.
        ode_dtype = torch.float32 if dtype in (torch.float16, torch.bfloat16) else dtype
        r = torch.randn(B, T, 3, device=device, dtype=ode_dtype, generator=generator)
        R = self._sample_so3_prior(B, T, device=device, dtype=ode_dtype, generator=generator)
        f = torch.randn(B, T, NUM_FACE_CHANNELS, device=device, dtype=ode_dtype, generator=generator)

        for step in range(num_steps):
            t_val = step * dt
            t_vec = torch.full((B,), t_val, device=device, dtype=dtype)
            x_t = pack_flat_frame(r, matrix_to_rot6d(R), f).to(dtype)
            v0 = velocity(x_t, t_vec, t_val).to(ode_dtype)
            vr0, om0, vf0 = self._split_tangent_velocity(v0)

            if solver == "euler":
                r = r + dt * vr0
                R = torch.matmul(R, so3_exp(dt * om0))
                f = f + dt * vf0
            else:
                r_mid = r + (0.5 * dt) * vr0
                R_mid = torch.matmul(R, so3_exp((0.5 * dt) * om0))
                f_mid = f + (0.5 * dt) * vf0
                t_mid = torch.full((B,), t_val + 0.5 * dt, device=device, dtype=dtype)
                x_mid = pack_flat_frame(r_mid, matrix_to_rot6d(R_mid), f_mid).to(dtype)
                v_mid = velocity(x_mid, t_mid, t_val + 0.5 * dt).to(ode_dtype)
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
