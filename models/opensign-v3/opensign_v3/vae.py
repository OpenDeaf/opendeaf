"""Stage 1 Continuous 30 Hz 4-Branch Part-Factorized Motion VAE (``~6.49M`` params).

Architecture (``OPENDEAF-100X-SOTA-BLUEPRINT.md`` Section 4.2 & 6.2):
  - **Zero vector quantization** — pure continuous Gaussian VAE with reparameterization.
  - **Single-owner 4-branch factorization** at canonical 30 Hz (no temporal downsampling):
      * ``body``       : 135D -> 32D latent  (root_xyz 3D + 22 body bones * 6D)
      * ``left_hand``  :  90D -> 32D latent  (15 left finger bones * 6D)
      * ``right_hand`` :  90D -> 32D latent  (15 right finger bones * 6D)
      * ``face``       :  70D -> 16D latent  (leftEye, rightEye, jaw 18D + 52 ARKit weights)
      * Combined latent: ``112D`` continuous latent per 30 Hz frame.
  - **Per-branch Transformer backbone**: width ``128``, FFN ``512``, ``4`` heads, ``4`` encoder
    + ``4`` decoder block-causal / chunk-streaming blocks with RoPE positional embeddings.
  - **Exact default parameter count**: ``6,489,953`` (~``6.49M``) parameters.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Literal

import torch
import torch.nn as nn
import torch.nn.functional as F

from .losses import MotionLossWeights, OpenSignMotionLoss
from .rig import (
    AnatomicalHand21Decoder,
    BODY_BONE_INDICES,
    BODY_BRANCH_DIM,
    FACE_BONE_INDICES,
    FACE_BRANCH_DIM,
    IDENTITY_ROT6D,
    LEFT_HAND_BONE_INDICES,
    LEFT_HAND_BRANCH_DIM,
    NUM_FACE_CHANNELS,
    RIGHT_HAND_BONE_INDICES,
    RIGHT_HAND_BRANCH_DIM,
    pack_frame_branches,
    unpack_frame_branches,
)


@dataclass
class MotionVAEConfig:
    """Configuration for Stage 1 Continuous 30 Hz 4-Branch Motion VAE."""

    body_dim: int = BODY_BRANCH_DIM            # 135
    lh_dim: int = LEFT_HAND_BRANCH_DIM         #  90
    rh_dim: int = RIGHT_HAND_BRANCH_DIM        #  90
    face_dim: int = FACE_BRANCH_DIM            #  70

    body_latent_dim: int = 32
    lh_latent_dim: int = 32
    rh_latent_dim: int = 32
    face_latent_dim: int = 16

    d_model: int = 128
    d_ff: int = 512
    n_heads: int = 4
    num_enc_layers: int = 4
    num_dec_layers: int = 4
    chunk_size: int = 6  # 6 frames @ 30 Hz = 200 ms streaming chunks; 1 = strict causal; 0 = bidirectional
    dropout: float = 0.0
    rope_theta: float = 10_000.0
    kl_logvar_min: float = -10.0
    kl_logvar_max: float = 4.0
    hand_decoder_mode: Literal["anatomical_21", "rot6d_90"] = "anatomical_21"

    @property
    def latent_dim(self) -> int:
        return self.body_latent_dim + self.lh_latent_dim + self.rh_latent_dim + self.face_latent_dim

    @property
    def frame_dim(self) -> int:
        return self.body_dim + self.lh_dim + self.rh_dim + self.face_dim

    @property
    def latent_slices(self) -> dict[str, slice]:
        b = self.body_latent_dim
        lh = b + self.lh_latent_dim
        rh = lh + self.rh_latent_dim
        f = rh + self.face_latent_dim
        return {
            "body": slice(0, b),
            "left_hand": slice(b, lh),
            "right_hand": slice(lh, rh),
            "face": slice(rh, f),
        }

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "MotionVAEConfig":
        return cls(**data)


def build_chunk_causal_mask(
    seq_len: int,
    chunk_size: int,
    device: torch.device,
    padding_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Build boolean attention mask ``[B or 1, 1, T, T]`` where ``True`` = allowed to attend.

    - ``chunk_size > 0``: block-causal chunk mask (bidirectional inside each chunk of
      ``chunk_size`` frames, strictly causal across chunks).
    - ``chunk_size <= 0``: full bidirectional attention.
    - Diagonal is always True so padded queries never encounter an all-masked softmax row.
    """
    idx = torch.arange(seq_len, device=device)
    if chunk_size > 0:
        chunk_id = torch.div(idx, chunk_size, rounding_mode="floor")
        base = chunk_id.unsqueeze(0) <= chunk_id.unsqueeze(1)  # [T, T], base[q, k] = c(k) <= c(q)
    else:
        base = torch.ones((seq_len, seq_len), device=device, dtype=torch.bool)

    if padding_mask is None:
        return base.unsqueeze(0).unsqueeze(0)  # [1, 1, T, T]

    valid_k = padding_mask.bool().unsqueeze(1).unsqueeze(2)  # [B, 1, 1, T]
    mask = base.unsqueeze(0).unsqueeze(0) & valid_k  # [B, 1, T, T]
    eye = torch.eye(seq_len, device=device, dtype=torch.bool).unsqueeze(0).unsqueeze(0)
    return mask | eye


def _apply_rope(x: torch.Tensor, theta: float = 10_000.0) -> torch.Tensor:
    """Apply 1D Rotary Positional Embedding to ``[B, H, T, D]`` (requires even ``D``)."""
    _, _, seq_len, head_dim = x.shape
    half = head_dim // 2
    orig_dtype = x.dtype

    pos = torch.arange(seq_len, device=x.device, dtype=torch.float32)
    inv_freq = 1.0 / (theta ** (torch.arange(0, half, device=x.device, dtype=torch.float32) / half))
    angles = torch.outer(pos, inv_freq)  # [T, half]
    cos = angles.cos().unsqueeze(0).unsqueeze(0)  # [1, 1, T, half]
    sin = angles.sin().unsqueeze(0).unsqueeze(0)

    xf = x.float()
    x1 = xf[..., :half]
    x2 = xf[..., half : 2 * half]
    out1 = x1 * cos - x2 * sin
    out2 = x1 * sin + x2 * cos
    if 2 * half < head_dim:
        out = torch.cat((out1, out2, xf[..., 2 * half :]), dim=-1)
    else:
        out = torch.cat((out1, out2), dim=-1)
    return out.to(orig_dtype)


class ChunkTransformerBlock(nn.Module):
    """Pre-LN causal/chunk-streaming Transformer block with RoPE and 2-layer GELU FFN."""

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

        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)

        self.norm2 = nn.LayerNorm(d_model)
        self.fc1 = nn.Linear(d_model, d_ff)
        self.fc2 = nn.Linear(d_ff, d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).reshape(B, T, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(dim=0)  # each [B, H, T, head_dim]
        q = _apply_rope(q, theta=self.rope_theta)
        k = _apply_rope(k, theta=self.rope_theta)

        attn_out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_mask,
            dropout_p=self.dropout if self.training else 0.0,
        )
        attn_out = attn_out.transpose(1, 2).reshape(B, T, D)
        x = x + self.drop(self.proj(attn_out))

        ff = self.fc2(self.drop(F.gelu(self.fc1(self.norm2(x)))))
        x = x + self.drop(ff)
        return x


class ContinuousBranchVAE(nn.Module):
    """Single anatomical branch continuous Transformer VAE (no quantization)."""

    def __init__(
        self,
        in_dim: int,
        latent_dim: int,
        d_model: int,
        d_ff: int,
        n_heads: int,
        num_enc_layers: int,
        num_dec_layers: int,
        dropout: float = 0.0,
        rope_theta: float = 10_000.0,
        kl_logvar_min: float = -10.0,
        kl_logvar_max: float = 4.0,
        rot6d_slice: tuple[int, int] | None = None,
        sigmoid_tail_dim: int = 0,
        hand_decoder: AnatomicalHand21Decoder | None = None,
    ) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.latent_dim = latent_dim
        self.kl_logvar_min = kl_logvar_min
        self.kl_logvar_max = kl_logvar_max
        self.sigmoid_tail_dim = sigmoid_tail_dim

        self.in_proj = nn.Linear(in_dim, d_model)
        self.enc_blocks = nn.ModuleList(
            [
                ChunkTransformerBlock(d_model, n_heads, d_ff, dropout=dropout, rope_theta=rope_theta)
                for _ in range(num_enc_layers)
            ]
        )
        self.enc_norm = nn.LayerNorm(d_model)
        self.to_moments = nn.Linear(d_model, 2 * latent_dim)

        self.from_latent = nn.Linear(latent_dim, d_model)
        self.dec_blocks = nn.ModuleList(
            [
                ChunkTransformerBlock(d_model, n_heads, d_ff, dropout=dropout, rope_theta=rope_theta)
                for _ in range(num_dec_layers)
            ]
        )
        self.dec_norm = nn.LayerNorm(d_model)
        self.hand_decoder = hand_decoder
        self.out_proj = nn.Linear(d_model, 21 if hand_decoder is not None else in_dim)

        self._init_output_bias(rot6d_slice=None if hand_decoder is not None else rot6d_slice, sigmoid_tail_dim=sigmoid_tail_dim)

    def _init_output_bias(
        self,
        rot6d_slice: tuple[int, int] | None,
        sigmoid_tail_dim: int,
    ) -> None:
        """Initialize rotation output biases to canonical identity so step-0 FK is valid."""
        with torch.no_grad():
            nn.init.normal_(self.out_proj.weight, mean=0.0, std=0.01)
            self.out_proj.bias.zero_()
            if rot6d_slice is not None:
                start, end = rot6d_slice
                n_bones = (end - start) // 6
                ident = torch.tensor(IDENTITY_ROT6D, dtype=self.out_proj.bias.dtype).repeat(n_bones)
                self.out_proj.bias[start:end].copy_(ident)
            if sigmoid_tail_dim > 0:
                self.out_proj.bias[-sigmoid_tail_dim:].fill_(-2.0)

    def encode(
        self,
        x: torch.Tensor,
        attn_mask: torch.Tensor,
        sample_posterior: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.in_proj(x)
        for blk in self.enc_blocks:
            h = blk(h, attn_mask)
        h = self.enc_norm(h)
        mu, logvar = self.to_moments(h).chunk(2, dim=-1)
        logvar = logvar.clamp(self.kl_logvar_min, self.kl_logvar_max)
        if sample_posterior:
            std = torch.exp(0.5 * logvar)
            z = mu + std * torch.randn_like(std)
        else:
            z = mu
        return z, mu, logvar

    def decode(self, z: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
        return self.decode_with_angles(z, attn_mask)[0]

    def decode_with_angles(
        self, z: torch.Tensor, attn_mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        h = self.from_latent(z)
        for blk in self.dec_blocks:
            h = blk(h, attn_mask)
        out = self.out_proj(self.dec_norm(h))
        if self.hand_decoder is not None:
            return self.hand_decoder(out)
        if self.sigmoid_tail_dim > 0:
            head = out[..., : -self.sigmoid_tail_dim]
            tail = torch.sigmoid(out[..., -self.sigmoid_tail_dim :])
            out = torch.cat((head, tail), dim=-1)
        return out, None


@dataclass
class VAEEncodeOutput:
    """Continuous 30 Hz 112D latent distribution from :class:`MotionVAE`."""

    z: torch.Tensor       # [B, T, 112]
    mu: torch.Tensor      # [B, T, 112]
    logvar: torch.Tensor  # [B, T, 112]


@dataclass
class VAEDecodeOutput:
    """Reconstructed canonical ``opensign.vrm55.v1`` motion frame tensors."""

    root_xyz: torch.Tensor      # [B, T, 3]
    rot6d: torch.Tensor         # [B, T, 55, 6]
    face_weights: torch.Tensor  # [B, T, 52] in [0, 1]
    body: torch.Tensor          # [B, T, 135]
    left_hand: torch.Tensor     # [B, T, 90]
    right_hand: torch.Tensor    # [B, T, 90]
    face: torch.Tensor          # [B, T, 70]
    left_hand_angles: torch.Tensor | None = None
    right_hand_angles: torch.Tensor | None = None


@dataclass
class VAEForwardOutput:
    """Combined encode + decode + KL output of :class:`MotionVAE`."""

    decoded: VAEDecodeOutput
    encoded: VAEEncodeOutput
    kl_loss: torch.Tensor


class MotionVAE(nn.Module):
    """Stage 1 Continuous 30 Hz 4-Branch Part-Factorized Motion VAE (~6.47M anatomical or ~6.49M free-rotation parameters)."""

    def __init__(self, config: MotionVAEConfig | None = None) -> None:
        super().__init__()
        self.config = config or MotionVAEConfig()
        c = self.config
        if c.hand_decoder_mode not in ("anatomical_21", "rot6d_90"):
            raise ValueError(f"Unknown hand_decoder_mode {c.hand_decoder_mode!r}")
        anatomical = c.hand_decoder_mode == "anatomical_21"
        self.motion_criterion = OpenSignMotionLoss()

        self.body_branch = ContinuousBranchVAE(
            in_dim=c.body_dim,
            latent_dim=c.body_latent_dim,
            d_model=c.d_model,
            d_ff=c.d_ff,
            n_heads=c.n_heads,
            num_enc_layers=c.num_enc_layers,
            num_dec_layers=c.num_dec_layers,
            dropout=c.dropout,
            rope_theta=c.rope_theta,
            kl_logvar_min=c.kl_logvar_min,
            kl_logvar_max=c.kl_logvar_max,
            rot6d_slice=(3, 3 + len(BODY_BONE_INDICES) * 6),
        )
        self.left_hand_branch = ContinuousBranchVAE(
            in_dim=c.lh_dim,
            latent_dim=c.lh_latent_dim,
            d_model=c.d_model,
            d_ff=c.d_ff,
            n_heads=c.n_heads,
            num_enc_layers=c.num_enc_layers,
            num_dec_layers=c.num_dec_layers,
            dropout=c.dropout,
            rope_theta=c.rope_theta,
            kl_logvar_min=c.kl_logvar_min,
            kl_logvar_max=c.kl_logvar_max,
            rot6d_slice=(0, len(LEFT_HAND_BONE_INDICES) * 6),
            hand_decoder=AnatomicalHand21Decoder("left") if anatomical else None,
        )
        self.right_hand_branch = ContinuousBranchVAE(
            in_dim=c.rh_dim,
            latent_dim=c.rh_latent_dim,
            d_model=c.d_model,
            d_ff=c.d_ff,
            n_heads=c.n_heads,
            num_enc_layers=c.num_enc_layers,
            num_dec_layers=c.num_dec_layers,
            dropout=c.dropout,
            rope_theta=c.rope_theta,
            kl_logvar_min=c.kl_logvar_min,
            kl_logvar_max=c.kl_logvar_max,
            rot6d_slice=(0, len(RIGHT_HAND_BONE_INDICES) * 6),
            hand_decoder=AnatomicalHand21Decoder("right") if anatomical else None,
        )
        self.face_branch = ContinuousBranchVAE(
            in_dim=c.face_dim,
            latent_dim=c.face_latent_dim,
            d_model=c.d_model,
            d_ff=c.d_ff,
            n_heads=c.n_heads,
            num_enc_layers=c.num_enc_layers,
            num_dec_layers=c.num_dec_layers,
            dropout=c.dropout,
            rope_theta=c.rope_theta,
            kl_logvar_min=c.kl_logvar_min,
            kl_logvar_max=c.kl_logvar_max,
            rot6d_slice=(0, len(FACE_BONE_INDICES) * 6),
            sigmoid_tail_dim=NUM_FACE_CHANNELS,
        )

    def encode(
        self,
        root_xyz: torch.Tensor,
        rot6d: torch.Tensor,
        face_weights: torch.Tensor,
        *,
        sample_posterior: bool = True,
        padding_mask: torch.Tensor | None = None,
    ) -> VAEEncodeOutput:
        """Encode canonical 30 Hz motion tensors to ``[B, T, 112]`` continuous latents."""
        body, lh, rh, face = pack_frame_branches(root_xyz, rot6d, face_weights)
        return self.encode_branches(
            body, lh, rh, face, sample_posterior=sample_posterior, padding_mask=padding_mask
        )

    def encode_branches(
        self,
        body: torch.Tensor,
        left_hand: torch.Tensor,
        right_hand: torch.Tensor,
        face: torch.Tensor,
        *,
        sample_posterior: bool = True,
        padding_mask: torch.Tensor | None = None,
    ) -> VAEEncodeOutput:
        """Encode pre-partitioned 4-branch inputs ``(135, 90, 90, 70)`` -> ``[B, T, 112]``."""
        seq_len = body.shape[1]
        attn_mask = build_chunk_causal_mask(seq_len, self.config.chunk_size, body.device, padding_mask)

        zb, mub, lvb = self.body_branch.encode(body, attn_mask, sample_posterior=sample_posterior)
        zl, mul, lvl = self.left_hand_branch.encode(left_hand, attn_mask, sample_posterior=sample_posterior)
        zr, mur, lvr = self.right_hand_branch.encode(right_hand, attn_mask, sample_posterior=sample_posterior)
        zf, muf, lvf = self.face_branch.encode(face, attn_mask, sample_posterior=sample_posterior)

        return VAEEncodeOutput(
            z=torch.cat((zb, zl, zr, zf), dim=-1),
            mu=torch.cat((mub, mul, mur, muf), dim=-1),
            logvar=torch.cat((lvb, lvl, lvr, lvf), dim=-1),
        )

    def decode(
        self,
        z: torch.Tensor,
        *,
        padding_mask: torch.Tensor | None = None,
    ) -> VAEDecodeOutput:
        """Decode ``[B, T, 112]`` continuous latents to canonical 55-bone motion + 52 ARKit weights."""
        if z.shape[-1] != self.config.latent_dim:
            raise ValueError(f"Expected latent dim {self.config.latent_dim}, got {z.shape[-1]}")
        seq_len = z.shape[1]
        attn_mask = build_chunk_causal_mask(seq_len, self.config.chunk_size, z.device, padding_mask)
        slices = self.config.latent_slices

        body = self.body_branch.decode(z[..., slices["body"]], attn_mask)
        lh, left_angles = self.left_hand_branch.decode_with_angles(z[..., slices["left_hand"]], attn_mask)
        rh, right_angles = self.right_hand_branch.decode_with_angles(z[..., slices["right_hand"]], attn_mask)
        face = self.face_branch.decode(z[..., slices["face"]], attn_mask)

        root_xyz, rot6d, face_weights = unpack_frame_branches(body, lh, rh, face)
        return VAEDecodeOutput(
            root_xyz=root_xyz,
            rot6d=rot6d,
            face_weights=face_weights,
            body=body,
            left_hand=lh,
            right_hand=rh,
            face=face,
            left_hand_angles=left_angles, right_hand_angles=right_angles,
        )

    @staticmethod
    def kl_divergence(
        mu: torch.Tensor,
        logvar: torch.Tensor,
        padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Mean per-dimension Gaussian KL divergence ``D_KL(q(z|x) || N(0, I))``."""
        kl_elem = 0.5 * (mu.pow(2) + logvar.exp() - 1.0 - logvar)
        if padding_mask is None:
            return kl_elem.mean()
        mask = padding_mask.to(dtype=kl_elem.dtype, device=kl_elem.device).unsqueeze(-1)
        denom = (mask.sum() * kl_elem.shape[-1]).clamp(min=1.0)
        return (kl_elem * mask).sum() / denom

    def forward(
        self,
        root_xyz: torch.Tensor,
        rot6d: torch.Tensor,
        face_weights: torch.Tensor,
        *,
        sample_posterior: bool = True,
        padding_mask: torch.Tensor | None = None,
    ) -> VAEForwardOutput:
        encoded = self.encode(
            root_xyz,
            rot6d,
            face_weights,
            sample_posterior=sample_posterior,
            padding_mask=padding_mask,
        )
        decoded = self.decode(encoded.z, padding_mask=padding_mask)
        kl = self.kl_divergence(encoded.mu, encoded.logvar, padding_mask=padding_mask)
        return VAEForwardOutput(decoded=decoded, encoded=encoded, kl_loss=kl)

    def compute_loss(
        self,
        root_xyz: torch.Tensor,
        rot6d: torch.Tensor,
        face_weights: torch.Tensor,
        *,
        contact_word: torch.Tensor | None = None,
        bone_mask: torch.Tensor | None = None,
        face_mask: torch.Tensor | None = None,
        padding_mask: torch.Tensor | None = None,
        has_3d: torch.Tensor | None = None,
        kl_weight: float = 1e-4,
        loss_weights: MotionLossWeights | None = None,
        sample_posterior: bool = True,
    ) -> dict[str, torch.Tensor]:
        """Full Stage 1 VAE training objective (FK + Geodesic + SDF Pen/Contact + ROM + Face + KL)."""
        out = self.forward(
            root_xyz,
            rot6d,
            face_weights,
            sample_posterior=sample_posterior,
            padding_mask=padding_mask,
        )
        criterion = self.motion_criterion if loss_weights is None else OpenSignMotionLoss(loss_weights)
        losses = criterion(
            pred_root=out.decoded.root_xyz,
            pred_rot=out.decoded.rot6d,
            target_root=root_xyz,
            target_rot=rot6d,
            pred_face=out.decoded.face_weights,
            target_face=face_weights,
            contact_word=contact_word,
            bone_mask=bone_mask,
            face_mask=face_mask,
            frame_mask=padding_mask,
            has_3d=has_3d,
            hand_angles_bounded=out.decoded.left_hand_angles is not None,
        )
        losses["kl"] = out.kl_loss
        losses["total"] = losses["total"] + kl_weight * out.kl_loss
        return losses

    def count_parameters(self) -> dict[str, int]:
        """Return exact trainable parameter counts (total and per anatomical branch)."""
        counts = {
            "body": sum(p.numel() for p in self.body_branch.parameters()),
            "left_hand": sum(p.numel() for p in self.left_hand_branch.parameters()),
            "right_hand": sum(p.numel() for p in self.right_hand_branch.parameters()),
            "face": sum(p.numel() for p in self.face_branch.parameters()),
        }
        counts["total"] = sum(counts.values())
        return counts
