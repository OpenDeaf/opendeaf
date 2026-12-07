"""Stage 1 Continuous 30 Hz Part-Factorized Motion VAE (4-group legacy & 6-group v5.0).

Architecture (``OPENDEAF-100X-SOTA-BLUEPRINT.md`` & ``V5-ARCHITECTURE-AND-BIOMECHANICS-DEEP-ITERATION.md``):
  - **Zero vector quantization** — pure continuous Gaussian VAE with reparameterization.
  - **Legacy 4-group layout** (``latent_layout="4group"``, default for v2.1 checkpoint parity):
      * ``body``       : 135D -> 32D latent  (root_xyz 3D + 22 body bones * 6D)
      * ``left_hand``  :  90D -> 32D latent  (15 left finger bones * 6D)
      * ``right_hand`` :  90D -> 32D latent  (15 right finger bones * 6D)
      * ``face``       :  70D -> 16D latent  (leftEye, rightEye, jaw 18D + 52 ARKit weights)
  - **Phase 1C 6-group mask-aware layout** (``latent_layout="6group"``, 112D C1 total):
      * ``body``       : 135D -> 32D latent  (root_xyz 3D + bones 0..21 ONLY, never 22..24)
      * ``left_hand``  :  90D -> 32D latent  (bones 25..39)
      * ``right_hand`` :  90D -> 32D latent  (bones 40..54)
      * ``upper_face`` :  49D -> 12D latent  (jaw bone 24 + 43 non-eyeLook/non-tongue ARKit)
      * ``gaze``       :  20D ->  3D latent  (eyes 22..23 + 8 eyeLook* ARKit 10..17)
      * ``tongue``     :   1D ->  1D latent  (slot 51 tongueOut)
  - **Clash 1 explicit chunking**: supports ``C0 = 3 -> C = 6`` (``first_chunk_frames``),
    arbitrary ``chunk_ids``, and finite causal window ``W = 120`` (``window_frames``).
  - **Clash 4 hand decoders**: supports ``anatomical_22`` (zero-twist transverse swing),
    ``anatomical_21`` (legacy v2.1 compat), and ``rot6d_90``.
  - **P0-04 FP32 islands**: KL divergence, reparameterization, latent stats, and FK decoding
    execute with AMP autocast disabled in FP32.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from typing import Any, Literal

import torch
import torch.nn as nn
import torch.nn.functional as F

from .losses import MotionLossWeights, OpenSignMotionLoss, _normalize_bone_mask, _normalize_face_mask
from .rig import (
    AnatomicalHand21Decoder,
    AnatomicalHand22Decoder,
    BODY_BONE_INDICES,
    BODY_BRANCH_DIM,
    FACE_BONE_INDICES,
    FACE_BRANCH_DIM,
    GAZE_ARKIT_INDICES,
    GAZE_BONE_INDICES,
    GAZE_BRANCH_DIM,
    IDENTITY_ROT6D,
    LEFT_HAND_BONE_INDICES,
    LEFT_HAND_BRANCH_DIM,
    NUM_BONES,
    NUM_FACE_CHANNELS,
    RIGHT_HAND_BONE_INDICES,
    RIGHT_HAND_BRANCH_DIM,
    TONGUE_ARKIT_INDEX,
    TONGUE_BRANCH_DIM,
    UPPER_FACE_ARKIT_INDICES,
    UPPER_FACE_BONE_INDICES,
    UPPER_FACE_BRANCH_DIM,
    _autocast_disabled,
    identity_rot6d,
    pack_frame_6groups,
    pack_frame_branches,
    unpack_frame_6groups,
    unpack_frame_branches,
)

LatentLayout = Literal["4group", "6group"]
HandDecoderMode = Literal["anatomical_21", "anatomical_22", "rot6d_90"]


@dataclass
class MotionVAEConfig:
    """Configuration for Stage 1 Continuous 30 Hz Part-Factorized Motion VAE."""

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
    hand_decoder_mode: HandDecoderMode = "anatomical_21"

    # Phase 1C optional settings (defaults preserve legacy v2.1 state_dict & param counts)
    latent_layout: LatentLayout = "4group"
    upper_face_latent_dim: int = 12
    gaze_latent_dim: int = 3
    tongue_latent_dim: int = 1
    mask_aware_encoder: bool = False
    first_chunk_frames: int | None = None
    window_frames: int | None = None

    @property
    def effective_face_latent_dim(self) -> int:
        if self.latent_layout == "6group":
            return self.upper_face_latent_dim + self.gaze_latent_dim + self.tongue_latent_dim
        return self.face_latent_dim

    @property
    def latent_dim(self) -> int:
        return self.body_latent_dim + self.lh_latent_dim + self.rh_latent_dim + self.effective_face_latent_dim

    @property
    def frame_dim(self) -> int:
        return self.body_dim + self.lh_dim + self.rh_dim + self.face_dim

    @property
    def is_mask_aware(self) -> bool:
        return bool(self.mask_aware_encoder or self.latent_layout == "6group")

    @property
    def latent_slices(self) -> dict[str, slice]:
        b = self.body_latent_dim
        lh = b + self.lh_latent_dim
        rh = lh + self.rh_latent_dim
        if self.latent_layout == "6group":
            uf = rh + self.upper_face_latent_dim
            gz = uf + self.gaze_latent_dim
            tg = gz + self.tongue_latent_dim
            return {
                "body": slice(0, b),
                "left_hand": slice(b, lh),
                "right_hand": slice(lh, rh),
                "upper_face": slice(rh, uf),
                "gaze": slice(uf, gz),
                "tongue": slice(gz, tg),
            }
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
        valid_keys = {f.name for f in fields(cls)}
        filtered = {k: v for k, v in data.items() if k in valid_keys}
        return cls(**filtered)


def build_explicit_chunk_ids(
    seq_len: int,
    chunk_size: int,
    device: torch.device,
    *,
    first_chunk_frames: int | None = None,
) -> torch.Tensor:
    """Build explicit per-frame chunk IDs supporting ``C0 -> C`` (e.g. ``C0=3, C=6``).

    - When ``chunk_size <= 0``: all frames share chunk ``0`` (bidirectional).
    - When ``first_chunk_frames`` is None or equals ``chunk_size``: ``frame_idx // chunk_size``.
    - When ``first_chunk_frames`` is set (e.g. ``3`` with ``chunk_size=6``):
      frames ``0..C0-1`` get chunk ``0``, and frames ``i >= C0`` get ``1 + (i - C0) // chunk_size``.
    """
    idx = torch.arange(seq_len, device=device, dtype=torch.long)
    if chunk_size <= 0:
        return torch.zeros_like(idx)
    if first_chunk_frames is None or first_chunk_frames == chunk_size:
        return torch.div(idx, chunk_size, rounding_mode="floor")
    if first_chunk_frames < 1:
        raise ValueError(f"first_chunk_frames must be >= 1, got {first_chunk_frames}")
    after = torch.div((idx - first_chunk_frames).clamp(min=0), chunk_size, rounding_mode="floor") + 1
    return torch.where(idx < first_chunk_frames, torch.zeros_like(idx), after)


def build_chunk_causal_mask(
    seq_len: int,
    chunk_size: int,
    device: torch.device,
    padding_mask: torch.Tensor | None = None,
    *,
    first_chunk_frames: int | None = None,
    chunk_ids: torch.Tensor | None = None,
    window_frames: int | None = None,
    key_valid_mask: torch.Tensor | None = None,
    force_diagonal: bool = True,
) -> torch.Tensor:
    """Build boolean attention mask ``[B or 1, 1, T, T]`` where ``True`` = allowed to attend.

    Clash 1 frozen contract:
        ``M_{i,j} = I[chunk(j) <= chunk(i)] & I[pos(i) - pos(j) < W] & frame_valid(j)``

    Args:
        seq_len: Sequence length ``T``.
        chunk_size: Steady-state chunk size ``C`` (``<= 0`` for bidirectional when ``chunk_ids`` is None).
        device: Target device.
        padding_mask: Optional ``[B, T]`` valid frame mask.
        first_chunk_frames: Optional initial chunk size ``C0`` (e.g. ``3`` for ``C0=3 -> C=6``).
        chunk_ids: Optional explicit chunk assignment ``[T]`` or ``[B, T]``.
        window_frames: Optional finite causal history window ``W`` (e.g. ``120``).
        key_valid_mask: Optional additional ``[B, T]`` key observability mask (e.g. per-branch).
        force_diagonal: If True (legacy default), sets diagonal True when ``padding_mask`` is used
            so standard SDPA never sees an all-False row. Set False when paired with safe zero key.
    """
    pos = torch.arange(seq_len, device=device, dtype=torch.long)
    if chunk_ids is not None:
        cid = chunk_ids.to(device=device, dtype=torch.long)
        if cid.ndim == 1:
            if cid.shape[0] != seq_len:
                raise ValueError(f"chunk_ids length {cid.shape[0]} != seq_len {seq_len}")
            base = (cid.unsqueeze(0) <= cid.unsqueeze(1)).unsqueeze(0).unsqueeze(0)  # [1, 1, T, T]
        elif cid.ndim == 2:
            if cid.shape[1] != seq_len:
                raise ValueError(f"chunk_ids seq_len {cid.shape[1]} != {seq_len}")
            base = (cid.unsqueeze(1) <= cid.unsqueeze(2)).unsqueeze(1)  # [B, 1, T, T]
        else:
            raise ValueError(f"Expected 1D or 2D chunk_ids, got shape {tuple(cid.shape)}")
    elif chunk_size > 0:
        cid = build_explicit_chunk_ids(seq_len, chunk_size, device, first_chunk_frames=first_chunk_frames)
        base = (cid.unsqueeze(0) <= cid.unsqueeze(1)).unsqueeze(0).unsqueeze(0)  # [1, 1, T, T]
    else:
        base = torch.ones((1, 1, seq_len, seq_len), device=device, dtype=torch.bool)

    if window_frames is not None:
        if window_frames < 1:
            raise ValueError(f"window_frames must be >= 1, got {window_frames}")
        # pos(i) - pos(j) < W (note: intra-chunk j > i gives negative diff < W, preserving intra-chunk bidir)
        in_window = (pos.unsqueeze(1) - pos.unsqueeze(0)) < int(window_frames)  # [T, T]
        base = base & in_window.unsqueeze(0).unsqueeze(0)

    valid_k: torch.Tensor | None = None
    if padding_mask is not None:
        valid_k = padding_mask.to(device=device, dtype=torch.bool)
    if key_valid_mask is not None:
        kv = key_valid_mask.to(device=device, dtype=torch.bool)
        valid_k = kv if valid_k is None else (valid_k & kv)

    if valid_k is None:
        return base

    mask = base & valid_k.unsqueeze(1).unsqueeze(2)  # [B, 1, T, T]
    if force_diagonal:
        eye = torch.eye(seq_len, device=device, dtype=torch.bool).unsqueeze(0).unsqueeze(0)
        return mask | eye
    return mask


def _apply_rope(x: torch.Tensor, theta: float = 10_000.0, position_offset: int = 0) -> torch.Tensor:
    """Apply 1D Rotary Positional Embedding to ``[B, H, T, D]`` in FP32 island."""
    _, _, seq_len, head_dim = x.shape
    half = head_dim // 2
    orig_dtype = x.dtype

    with _autocast_disabled(x):
        pos = torch.arange(seq_len, device=x.device, dtype=torch.float32) + float(position_offset)
        inv_freq = 1.0 / (theta ** (torch.arange(0, half, device=x.device, dtype=torch.float32) / max(half, 1)))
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

    def forward(
        self,
        x: torch.Tensor,
        attn_mask: torch.Tensor,
        *,
        safe_zero_key: bool = False,
        position_offset: int = 0,
    ) -> torch.Tensor:
        B, T, D = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).reshape(B, T, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(dim=0)  # each [B, H, T, head_dim]
        q = _apply_rope(q, theta=self.rope_theta, position_offset=position_offset)
        k = _apply_rope(k, theta=self.rope_theta, position_offset=position_offset)

        if safe_zero_key:
            # Clash 3: safe zero attention key when all real keys are masked for a query row
            has_key = attn_mask.any(dim=-1, keepdim=True)  # [B or 1, 1, T, 1]
            if has_key.shape[0] == 1 and B > 1:
                has_key = has_key.expand(B, 1, T, 1)
                attn_mask = attn_mask.expand(B, 1, T, T)
            k_ext = torch.cat((torch.zeros_like(k[:, :, :1, :]), k), dim=2)
            v_ext = torch.cat((torch.zeros_like(v[:, :, :1, :]), v), dim=2)
            mask_ext = torch.cat((~has_key, attn_mask), dim=-1)
            attn_out = F.scaled_dot_product_attention(
                q,
                k_ext,
                v_ext,
                attn_mask=mask_ext,
                dropout_p=self.dropout if self.training else 0.0,
            )
            attn_out = attn_out.transpose(1, 2).reshape(B, T, D)
            # Zero out projected residual (including bias) on queries with no valid keys
            attn_proj = self.proj(attn_out).masked_fill(~has_key.squeeze(1), 0.0)
        else:
            attn_out = F.scaled_dot_product_attention(
                q,
                k,
                v,
                attn_mask=attn_mask,
                dropout_p=self.dropout if self.training else 0.0,
            )
            attn_out = attn_out.transpose(1, 2).reshape(B, T, D)
            attn_proj = self.proj(attn_out)

        x = x + self.drop(attn_proj)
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
        hand_decoder: AnatomicalHand21Decoder | AnatomicalHand22Decoder | None = None,
        mask_aware: bool = False,
    ) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.latent_dim = latent_dim
        self.kl_logvar_min = kl_logvar_min
        self.kl_logvar_max = kl_logvar_max
        self.sigmoid_tail_dim = sigmoid_tail_dim
        self.mask_aware = bool(mask_aware)

        self.in_proj = nn.Linear(in_dim, d_model)
        if self.mask_aware:
            # Clash 3: explicit mask embedding E_j(m_j) added after hard input sanitization
            self.mask_proj: nn.Linear | None = nn.Linear(in_dim, d_model, bias=False)
        else:
            self.mask_proj = None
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
        out_dim = hand_decoder.num_dof if hand_decoder is not None else in_dim
        self.out_proj = nn.Linear(d_model, out_dim)

        self._init_output_bias(
            rot6d_slice=None if hand_decoder is not None else rot6d_slice,
            sigmoid_tail_dim=sigmoid_tail_dim,
        )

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
        *,
        input_mask: torch.Tensor | None = None,
        safe_zero_key: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if input_mask is not None:
            m_bool = input_mask.to(device=x.device, dtype=torch.bool)
            # Clash 3: hard-sanitize hidden inputs BEFORE any linear layer, norm, or attention!
            x_clean = torch.where(m_bool, x, torch.zeros_like(x))
            h = self.in_proj(x_clean)
            if self.mask_proj is not None:
                h = h + self.mask_proj(m_bool.to(dtype=x.dtype))
        elif self.mask_proj is not None:
            ones_m = torch.ones_like(x)
            h = self.in_proj(x) + self.mask_proj(ones_m)
        else:
            h = self.in_proj(x)

        for blk in self.enc_blocks:
            h = blk(h, attn_mask, safe_zero_key=safe_zero_key)
        h = self.enc_norm(h)
        moments = self.to_moments(h)
        orig_dtype = moments.dtype
        with _autocast_disabled(moments):
            mu_f, logvar_f = moments.float().chunk(2, dim=-1)
            logvar_f = logvar_f.clamp(self.kl_logvar_min, self.kl_logvar_max)
            if sample_posterior:
                std_f = torch.exp(0.5 * logvar_f)
                z_f = mu_f + std_f * torch.randn_like(std_f)
            else:
                z_f = mu_f
        return z_f.to(orig_dtype), mu_f.to(orig_dtype), logvar_f.to(orig_dtype)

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


def build_6group_observability_masks(
    batch_shape: tuple[int, int],
    device: torch.device,
    *,
    bone_mask: torch.Tensor | None = None,
    face_mask: torch.Tensor | None = None,
    padding_mask: torch.Tensor | None = None,
    has_3d: torch.Tensor | None = None,
    latent_dims: tuple[int, int, int, int, int, int] = (32, 32, 32, 12, 3, 1),
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], torch.Tensor]:
    """Clash 3: Build per-channel input masks, complete group support ``s_j``, and latent support.

    Complete group observability ``s_j = frame_valid & all(m_j)``:
      - ``body``       : root_xyz (with Z gated by ``has_3d``) + bones ``0..21`` ONLY (NEVER ``22..24``!)
      - ``left_hand``  : bones ``25..39``
      - ``right_hand`` : bones ``40..54``
      - ``upper_face`` : jaw bone ``24`` + 43 non-eyeLook/non-tongue ARKit channels
      - ``gaze``       : eyes ``22..23`` + 8 ``eyeLook*`` ARKit channels (``10..17``)
      - ``tongue``     : ARKit slot ``51`` (``tongueOut``)

    Returns:
        ``(channel_masks, group_support, latent_support)`` where:
          - ``channel_masks[g]`` is bool ``[B, T, D_g]``
          - ``group_support[g]`` is bool ``[B, T]``
          - ``latent_support`` is bool ``[B, T, sum(latent_dims)]``
    """
    B, T = batch_shape
    fvalid = (
        torch.ones((B, T), device=device, dtype=torch.bool)
        if padding_mask is None
        else padding_mask.to(device=device, dtype=torch.bool)
    )
    bm = _normalize_bone_mask(bone_mask, (B, T), NUM_BONES, device, torch.float32) > 0.5  # [B, T, 55]
    fm = _normalize_face_mask(
        face_mask, torch.zeros((B, T, NUM_FACE_CHANNELS), device=device, dtype=torch.float32), None
    ) > 0.5  # [B, T, 52]

    if has_3d is None:
        h3 = torch.ones((B, T), device=device, dtype=torch.bool)
    else:
        h3 = has_3d.to(device=device, dtype=torch.bool)
        while h3.ndim < 2:
            h3 = h3.unsqueeze(-1)
        h3 = h3.expand(B, T)

    # 1. Body (135D): root(3) + bones 0..21 (132D). Bones 22..24 are STRICTLY excluded!
    hips_obs = bm[..., 0]
    root_m = torch.stack((hips_obs, hips_obs, hips_obs & h3), dim=-1)  # [B, T, 3]
    body_bone_m = bm[..., list(BODY_BONE_INDICES)].repeat_interleave(6, dim=-1)  # [B, T, 132]
    m_body = torch.cat((root_m, body_bone_m), dim=-1) & fvalid.unsqueeze(-1)

    # 2. Left hand (90D): bones 25..39
    m_lh = bm[..., list(LEFT_HAND_BONE_INDICES)].repeat_interleave(6, dim=-1) & fvalid.unsqueeze(-1)

    # 3. Right hand (90D): bones 40..54
    m_rh = bm[..., list(RIGHT_HAND_BONE_INDICES)].repeat_interleave(6, dim=-1) & fvalid.unsqueeze(-1)

    # 4. Upper face (49D): jaw bone 24 (6D) + 43 non-eyeLook/non-tongue ARKit
    jaw_m = bm[..., list(UPPER_FACE_BONE_INDICES)].repeat_interleave(6, dim=-1)  # [B, T, 6]
    uf_arkit_m = fm[..., list(UPPER_FACE_ARKIT_INDICES)]  # [B, T, 43]
    m_uf = torch.cat((jaw_m, uf_arkit_m), dim=-1) & fvalid.unsqueeze(-1)

    # 5. Gaze (20D): eyes 22..23 (12D) + 8 eyeLook* ARKit (10..17)
    eye_m = bm[..., list(GAZE_BONE_INDICES)].repeat_interleave(6, dim=-1)  # [B, T, 12]
    gaze_arkit_m = fm[..., list(GAZE_ARKIT_INDICES)]  # [B, T, 8]
    m_gaze = torch.cat((eye_m, gaze_arkit_m), dim=-1) & fvalid.unsqueeze(-1)

    # 6. Tongue (1D): slot 51
    m_tongue = fm[..., TONGUE_ARKIT_INDEX : TONGUE_ARKIT_INDEX + 1] & fvalid.unsqueeze(-1)

    channel_masks = {
        "body": m_body,
        "left_hand": m_lh,
        "right_hand": m_rh,
        "upper_face": m_uf,
        "gaze": m_gaze,
        "tongue": m_tongue,
    }
    group_support = {
        name: (fvalid & m.all(dim=-1))
        for name, m in channel_masks.items()
    }
    names = ("body", "left_hand", "right_hand", "upper_face", "gaze", "tongue")
    latent_support = torch.cat(
        [group_support[name].unsqueeze(-1).expand(B, T, width) for name, width in zip(names, latent_dims)],
        dim=-1,
    )
    return channel_masks, group_support, latent_support


def compute_masked_latent_stats(
    z: torch.Tensor,
    latent_support: torch.Tensor,
    *,
    eps: float = 1e-6,
) -> dict[str, torch.Tensor]:
    """Clash 3 / P0-04: Compute per-dimension whitening mean/std strictly over ``latent_support``.

    Executes in FP64 inside an autocast-disabled island so hidden entries (where
    ``latent_support == False``) contribute exact ``0.0`` to mean and standard deviation.
    """
    with _autocast_disabled(z):
        zf = z.to(torch.float64)
        sup = latent_support.to(device=z.device, dtype=torch.bool)
        if sup.shape != zf.shape:
            raise ValueError(f"Expected latent_support shape {tuple(zf.shape)}, got {tuple(sup.shape)}")
        flat_z = zf.reshape(-1, zf.shape[-1])
        flat_m = sup.reshape(-1, sup.shape[-1])
        m_f = flat_m.to(torch.float64)
        clean_z = torch.where(flat_m, flat_z, torch.zeros_like(flat_z))
        counts = m_f.sum(dim=0)  # [D]
        safe_counts = counts.clamp(min=1.0)
        mean = clean_z.sum(dim=0) / safe_counts
        diff = torch.where(flat_m, flat_z - mean.unsqueeze(0), torch.zeros_like(flat_z))
        var = diff.square().sum(dim=0) / safe_counts
        std = torch.where(counts > 0.0, var.sqrt().clamp(min=eps), torch.ones_like(mean))
        mean = torch.where(counts > 0.0, mean, torch.zeros_like(mean))
        return {
            "latent_mean": mean.float(),
            "latent_std": std.float(),
            "support_counts": counts.to(torch.int64),
        }


@dataclass
class VAEEncodeOutput:
    """Continuous 30 Hz 112D latent distribution from :class:`MotionVAE`."""

    z: torch.Tensor       # [B, T, 112]
    mu: torch.Tensor      # [B, T, 112]
    logvar: torch.Tensor  # [B, T, 112]
    group_support: dict[str, torch.Tensor] | None = None
    latent_support: torch.Tensor | None = None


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
    """Stage 1 Continuous 30 Hz Part-Factorized Motion VAE (legacy 4-group & Phase 1C 6-group)."""

    def __init__(self, config: MotionVAEConfig | None = None) -> None:
        super().__init__()
        self.config = config or MotionVAEConfig()
        c = self.config
        if c.hand_decoder_mode not in ("anatomical_21", "anatomical_22", "rot6d_90"):
            raise ValueError(f"Unknown hand_decoder_mode {c.hand_decoder_mode!r}")
        if c.latent_layout not in ("4group", "6group"):
            raise ValueError(f"Unknown latent_layout {c.latent_layout!r}")
        self.motion_criterion = OpenSignMotionLoss()

        def _make_hand_decoder(side: Literal["left", "right"]):
            if c.hand_decoder_mode == "anatomical_21":
                return AnatomicalHand21Decoder(side)
            if c.hand_decoder_mode == "anatomical_22":
                return AnatomicalHand22Decoder(side)
            return None

        mask_aware = c.is_mask_aware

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
            mask_aware=mask_aware,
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
            hand_decoder=_make_hand_decoder("left"),
            mask_aware=mask_aware,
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
            hand_decoder=_make_hand_decoder("right"),
            mask_aware=mask_aware,
        )

        if c.latent_layout == "6group":
            self.upper_face_branch = ContinuousBranchVAE(
                in_dim=UPPER_FACE_BRANCH_DIM,
                latent_dim=c.upper_face_latent_dim,
                d_model=c.d_model,
                d_ff=c.d_ff,
                n_heads=c.n_heads,
                num_enc_layers=c.num_enc_layers,
                num_dec_layers=c.num_dec_layers,
                dropout=c.dropout,
                rope_theta=c.rope_theta,
                kl_logvar_min=c.kl_logvar_min,
                kl_logvar_max=c.kl_logvar_max,
                rot6d_slice=(0, len(UPPER_FACE_BONE_INDICES) * 6),
                sigmoid_tail_dim=len(UPPER_FACE_ARKIT_INDICES),
                mask_aware=mask_aware,
            )
            self.gaze_branch = ContinuousBranchVAE(
                in_dim=GAZE_BRANCH_DIM,
                latent_dim=c.gaze_latent_dim,
                d_model=c.d_model,
                d_ff=c.d_ff,
                n_heads=c.n_heads,
                num_enc_layers=c.num_enc_layers,
                num_dec_layers=c.num_dec_layers,
                dropout=c.dropout,
                rope_theta=c.rope_theta,
                kl_logvar_min=c.kl_logvar_min,
                kl_logvar_max=c.kl_logvar_max,
                rot6d_slice=(0, len(GAZE_BONE_INDICES) * 6),
                sigmoid_tail_dim=len(GAZE_ARKIT_INDICES),
                mask_aware=mask_aware,
            )
            self.tongue_branch = ContinuousBranchVAE(
                in_dim=TONGUE_BRANCH_DIM,
                latent_dim=c.tongue_latent_dim,
                d_model=c.d_model,
                d_ff=c.d_ff,
                n_heads=c.n_heads,
                num_enc_layers=c.num_enc_layers,
                num_dec_layers=c.num_dec_layers,
                dropout=c.dropout,
                rope_theta=c.rope_theta,
                kl_logvar_min=c.kl_logvar_min,
                kl_logvar_max=c.kl_logvar_max,
                rot6d_slice=None,
                sigmoid_tail_dim=1,
                mask_aware=mask_aware,
            )
        else:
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
                mask_aware=mask_aware,
            )

    def _build_mask(
        self,
        seq_len: int,
        device: torch.device,
        padding_mask: torch.Tensor | None = None,
        *,
        chunk_ids: torch.Tensor | None = None,
        key_valid_mask: torch.Tensor | None = None,
        force_diagonal: bool = True,
    ) -> torch.Tensor:
        return build_chunk_causal_mask(
            seq_len,
            self.config.chunk_size,
            device,
            padding_mask,
            first_chunk_frames=self.config.first_chunk_frames,
            chunk_ids=chunk_ids,
            window_frames=self.config.window_frames,
            key_valid_mask=key_valid_mask,
            force_diagonal=force_diagonal,
        )

    def encode(
        self,
        root_xyz: torch.Tensor,
        rot6d: torch.Tensor,
        face_weights: torch.Tensor,
        *,
        sample_posterior: bool = True,
        padding_mask: torch.Tensor | None = None,
        bone_mask: torch.Tensor | None = None,
        face_mask: torch.Tensor | None = None,
        has_3d: torch.Tensor | None = None,
        chunk_ids: torch.Tensor | None = None,
    ) -> VAEEncodeOutput:
        """Encode canonical 30 Hz motion tensors to ``[B, T, 112]`` continuous latents."""
        B, T = root_xyz.shape[:2]
        c = self.config
        if c.latent_layout == "6group":
            body, lh, rh, uf, gaze, tongue = pack_frame_6groups(root_xyz, rot6d, face_weights)
            chan_masks, grp_sup, lat_sup = build_6group_observability_masks(
                (B, T),
                root_xyz.device,
                bone_mask=bone_mask,
                face_mask=face_mask,
                padding_mask=padding_mask,
                has_3d=has_3d,
                latent_dims=(
                    c.body_latent_dim,
                    c.lh_latent_dim,
                    c.rh_latent_dim,
                    c.upper_face_latent_dim,
                    c.gaze_latent_dim,
                    c.tongue_latent_dim,
                ),
            )
            branches = (
                ("body", self.body_branch, body),
                ("left_hand", self.left_hand_branch, lh),
                ("right_hand", self.right_hand_branch, rh),
                ("upper_face", self.upper_face_branch, uf),
                ("gaze", self.gaze_branch, gaze),
                ("tongue", self.tongue_branch, tongue),
            )
            zs, mus, lvs = [], [], []
            for name, mod, x_in in branches:
                m_j = chan_masks[name]
                key_valid = m_j.any(dim=-1)
                attn_mask = self._build_mask(
                    T,
                    root_xyz.device,
                    padding_mask,
                    chunk_ids=chunk_ids,
                    key_valid_mask=key_valid,
                    force_diagonal=False,
                )
                z_j, mu_j, lv_j = mod.encode(
                    x_in,
                    attn_mask,
                    sample_posterior=sample_posterior,
                    input_mask=m_j,
                    safe_zero_key=True,
                )
                zs.append(z_j)
                mus.append(mu_j)
                lvs.append(lv_j)
            return VAEEncodeOutput(
                z=torch.cat(zs, dim=-1),
                mu=torch.cat(mus, dim=-1),
                logvar=torch.cat(lvs, dim=-1),
                group_support=grp_sup,
                latent_support=lat_sup,
            )

        body, lh, rh, face = pack_frame_branches(root_xyz, rot6d, face_weights)
        if c.is_mask_aware and (bone_mask is not None or face_mask is not None or has_3d is not None):
            chan6, grp6, _ = build_6group_observability_masks(
                (B, T),
                root_xyz.device,
                bone_mask=bone_mask,
                face_mask=face_mask,
                padding_mask=padding_mask,
                has_3d=has_3d,
            )
            bm = _normalize_bone_mask(bone_mask, (B, T), NUM_BONES, root_xyz.device, torch.float32) > 0.5
            fm = _normalize_face_mask(
                face_mask, torch.zeros((B, T, NUM_FACE_CHANNELS), device=root_xyz.device, dtype=torch.float32), None
            ) > 0.5
            fvalid = (
                torch.ones((B, T), device=root_xyz.device, dtype=torch.bool)
                if padding_mask is None
                else padding_mask.to(device=root_xyz.device, dtype=torch.bool)
            )
            m_face = torch.cat((bm[..., list(FACE_BONE_INDICES)].repeat_interleave(6, dim=-1), fm), dim=-1) & fvalid.unsqueeze(-1)
            m4 = {"body": chan6["body"], "left_hand": chan6["left_hand"], "right_hand": chan6["right_hand"], "face": m_face}
            grp4 = {k: (fvalid & v.all(dim=-1)) for k, v in m4.items()}
            lat_sup4 = torch.cat(
                (
                    grp4["body"].unsqueeze(-1).expand(B, T, c.body_latent_dim),
                    grp4["left_hand"].unsqueeze(-1).expand(B, T, c.lh_latent_dim),
                    grp4["right_hand"].unsqueeze(-1).expand(B, T, c.rh_latent_dim),
                    grp4["face"].unsqueeze(-1).expand(B, T, c.face_latent_dim),
                ),
                dim=-1,
            )
            zs, mus, lvs = [], [], []
            for name, mod, x_in in (
                ("body", self.body_branch, body),
                ("left_hand", self.left_hand_branch, lh),
                ("right_hand", self.right_hand_branch, rh),
                ("face", self.face_branch, face),
            ):
                m_j = m4[name]
                attn_mask = self._build_mask(
                    T, root_xyz.device, padding_mask, chunk_ids=chunk_ids, key_valid_mask=m_j.any(dim=-1), force_diagonal=False
                )
                z_j, mu_j, lv_j = mod.encode(x_in, attn_mask, sample_posterior=sample_posterior, input_mask=m_j, safe_zero_key=True)
                zs.append(z_j)
                mus.append(mu_j)
                lvs.append(lv_j)
            return VAEEncodeOutput(
                z=torch.cat(zs, dim=-1),
                mu=torch.cat(mus, dim=-1),
                logvar=torch.cat(lvs, dim=-1),
                group_support=grp4,
                latent_support=lat_sup4,
            )

        return self.encode_branches(
            body, lh, rh, face, sample_posterior=sample_posterior, padding_mask=padding_mask, chunk_ids=chunk_ids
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
        chunk_ids: torch.Tensor | None = None,
    ) -> VAEEncodeOutput:
        """Encode pre-partitioned 4-branch inputs ``(135, 90, 90, 70)`` -> ``[B, T, 112]``."""
        if self.config.latent_layout == "6group":
            root_xyz, rot6d, face_weights = unpack_frame_branches(body, left_hand, right_hand, face)
            return self.encode(
                root_xyz, rot6d, face_weights, sample_posterior=sample_posterior, padding_mask=padding_mask, chunk_ids=chunk_ids
            )
        seq_len = body.shape[1]
        attn_mask = self._build_mask(seq_len, body.device, padding_mask, chunk_ids=chunk_ids)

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
        chunk_ids: torch.Tensor | None = None,
    ) -> VAEDecodeOutput:
        """Decode ``[B, T, 112]`` continuous latents to canonical 55-bone motion + 52 ARKit weights."""
        if z.shape[-1] != self.config.latent_dim:
            raise ValueError(f"Expected latent dim {self.config.latent_dim}, got {z.shape[-1]}")
        seq_len = z.shape[1]
        attn_mask = self._build_mask(seq_len, z.device, padding_mask, chunk_ids=chunk_ids)
        slices = self.config.latent_slices

        body = self.body_branch.decode(z[..., slices["body"]], attn_mask)
        lh, left_angles = self.left_hand_branch.decode_with_angles(z[..., slices["left_hand"]], attn_mask)
        rh, right_angles = self.right_hand_branch.decode_with_angles(z[..., slices["right_hand"]], attn_mask)

        if self.config.latent_layout == "6group":
            uf = self.upper_face_branch.decode(z[..., slices["upper_face"]], attn_mask)
            gaze = self.gaze_branch.decode(z[..., slices["gaze"]], attn_mask)
            tongue = self.tongue_branch.decode(z[..., slices["tongue"]], attn_mask)
            root_xyz, rot6d, face_weights = unpack_frame_6groups(body, lh, rh, uf, gaze, tongue)
            # Reconstruct combined 70D face branch view for VAEDecodeOutput parity
            face_rot = rot6d[..., list(FACE_BONE_INDICES), :].reshape(*z.shape[:-1], -1)
            face = torch.cat((face_rot, face_weights), dim=-1)
        else:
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
            left_hand_angles=left_angles,
            right_hand_angles=right_angles,
        )

    @staticmethod
    def kl_divergence(
        mu: torch.Tensor,
        logvar: torch.Tensor,
        padding_mask: torch.Tensor | None = None,
        *,
        latent_support: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Mean per-dimension Gaussian KL divergence ``D_KL(q(z|x) || N(0, I))`` (FP32 island)."""
        with _autocast_disabled(mu):
            mu_f = mu.float()
            lv_f = logvar.float()
            kl_elem = 0.5 * (mu_f.pow(2) + lv_f.exp() - 1.0 - lv_f)
            if latent_support is not None:
                mask = latent_support.to(dtype=torch.float32, device=kl_elem.device)
                if padding_mask is not None:
                    mask = mask * padding_mask.to(dtype=torch.float32, device=kl_elem.device).unsqueeze(-1)
                denom = mask.sum()
                if denom.item() == 0.0:
                    return (mu_f.sum() + lv_f.sum()) * 0.0
                return (kl_elem * mask).sum() / denom.clamp(min=1.0)
            if padding_mask is None:
                return kl_elem.mean()
            mask = padding_mask.to(dtype=torch.float32, device=kl_elem.device).unsqueeze(-1)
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
        bone_mask: torch.Tensor | None = None,
        face_mask: torch.Tensor | None = None,
        has_3d: torch.Tensor | None = None,
        chunk_ids: torch.Tensor | None = None,
    ) -> VAEForwardOutput:
        encoded = self.encode(
            root_xyz,
            rot6d,
            face_weights,
            sample_posterior=sample_posterior,
            padding_mask=padding_mask,
            bone_mask=bone_mask,
            face_mask=face_mask,
            has_3d=has_3d,
            chunk_ids=chunk_ids,
        )
        decoded = self.decode(encoded.z, padding_mask=padding_mask, chunk_ids=chunk_ids)
        kl = self.kl_divergence(
            encoded.mu,
            encoded.logvar,
            padding_mask=padding_mask,
            latent_support=encoded.latent_support,
        )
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
        chunk_ids: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Full Stage 1 VAE training objective (FK + Geodesic + SDF Pen/Contact + ROM + Face + KL)."""
        out = self.forward(
            root_xyz,
            rot6d,
            face_weights,
            sample_posterior=sample_posterior,
            padding_mask=padding_mask,
            bone_mask=bone_mask,
            face_mask=face_mask,
            has_3d=has_3d,
            chunk_ids=chunk_ids,
        )

        # Clash 3: sanitize hidden target channels before FK/measurement supervision so hidden ±1000
        # values can never leak into losses or gradients through parent-child FK chains!
        tgt_root, tgt_rot, tgt_face = root_xyz, rot6d, face_weights
        if self.config.is_mask_aware and (
            bone_mask is not None or face_mask is not None or padding_mask is not None or has_3d is not None
        ):
            B, T = root_xyz.shape[:2]
            fvalid = (
                torch.ones((B, T), device=root_xyz.device, dtype=torch.bool)
                if padding_mask is None
                else padding_mask.to(device=root_xyz.device, dtype=torch.bool)
            )
            bm = (_normalize_bone_mask(bone_mask, (B, T), NUM_BONES, root_xyz.device, torch.float32) > 0.5) & fvalid.unsqueeze(-1)
            fm = _normalize_face_mask(face_mask, face_weights, padding_mask) > 0.5
            h3 = torch.ones((B, T), device=root_xyz.device, dtype=torch.bool)
            if has_3d is not None:
                h3 = has_3d.to(device=root_xyz.device, dtype=torch.bool)
                while h3.ndim < 2:
                    h3 = h3.unsqueeze(-1)
                h3 = h3.expand(B, T)
            root_m = torch.stack((bm[..., 0], bm[..., 0], bm[..., 0] & h3), dim=-1)
            tgt_root = torch.where(root_m, root_xyz, torch.zeros_like(root_xyz))
            ident = identity_rot6d(B, T, device=rot6d.device, dtype=rot6d.dtype)
            tgt_rot = torch.where(bm.unsqueeze(-1), rot6d, ident)
            tgt_face = torch.where(fm, face_weights, torch.zeros_like(face_weights))

        criterion = self.motion_criterion if loss_weights is None else OpenSignMotionLoss(loss_weights)
        losses = criterion(
            pred_root=out.decoded.root_xyz,
            pred_rot=out.decoded.rot6d,
            target_root=tgt_root,
            target_rot=tgt_rot,
            pred_face=out.decoded.face_weights,
            target_face=tgt_face,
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
        }
        if self.config.latent_layout == "6group":
            counts["upper_face"] = sum(p.numel() for p in self.upper_face_branch.parameters())
            counts["gaze"] = sum(p.numel() for p in self.gaze_branch.parameters())
            counts["tongue"] = sum(p.numel() for p in self.tongue_branch.parameters())
        else:
            counts["face"] = sum(p.numel() for p in self.face_branch.parameters())
        counts["total"] = sum(counts.values())
        return counts
