"""Live caption-to-OD3M inference for exported Stage 1 and Stage 2 checkpoints."""
from __future__ import annotations

import json
import math
from pathlib import Path
import re
from typing import TYPE_CHECKING, Any
from uuid import UUID, uuid4

import torch
from safetensors.torch import load_file

from ._pipeline import CFG_SCALES, PrecisionFlowHead, UnscalingVAEDecoderWrapper, load_vae, motion_frames
from .cache_embeddings import DTYPES, CaptionEncoder, resolve_device
from .cfm import CFMConfig
from .dataset import conditioning_prompt
from .rig import matrix_to_rot6d, rot6d_to_matrix, so3_exp, so3_log

if TYPE_CHECKING:
    from opendeaf_pose.motion_v3 import MotionFrame

_CJK_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")
_LATIN_WORD_RE = re.compile(r"[A-Za-z0-9]+(?:'[A-Za-z]+)?")
_MAJOR_DELIMS = set("。！？!?；;\n")
_MINOR_DELIMS = set("，,、")
_CJK_CONNECTOR_RE = re.compile(
    r"(?=(?:如果|之後|跟住|然後|但係|不過|所以|因為|或者|而且|同埋|另外))"
)


def _count_text_units(text: str) -> tuple[int, int]:
    """Return ``(cjk_chars, latin_words)`` for readable clause splitting and pacing."""
    return len(_CJK_RE.findall(text)), len(_LATIN_WORD_RE.findall(text))


def _clause_load(text: str, *, max_cjk_chars: int = 16, max_latin_words: int = 10) -> float:
    cjk, latin = _count_text_units(text)
    return (cjk / float(max(1, max_cjk_chars))) + (latin / float(max(1, max_latin_words)))


def _split_by_delims(text: str, delims: set[str]) -> list[str]:
    parts: list[str] = []
    buf: list[str] = []
    for ch in text:
        buf.append(ch)
        if ch in delims:
            piece = "".join(buf).strip()
            if piece:
                parts.append(piece)
            buf = []
    tail = "".join(buf).strip()
    if tail:
        parts.append(tail)
    return parts


def split_signing_clauses(
    text: str,
    *,
    max_cjk_chars: int = 16,
    max_latin_words: int = 10,
) -> list[str]:
    """Split long input text along natural clause boundaries to avoid token truncation and compression."""
    cleaned = " ".join(text.strip().split())
    if not cleaned:
        return []
    if _clause_load(cleaned, max_cjk_chars=max_cjk_chars, max_latin_words=max_latin_words) <= 1.0:
        return [cleaned]

    def pack(units: list[str], joiner: str) -> list[str]:
        out: list[str] = []
        cur = ""
        for u in units:
            if _clause_load(u, max_cjk_chars=max_cjk_chars, max_latin_words=max_latin_words) > 1.0:
                if cur:
                    out.append(cur)
                    cur = ""
                out.extend(split_long(u))
                continue
            cand = u if not cur else f"{cur}{joiner}{u}"
            if _clause_load(cand, max_cjk_chars=max_cjk_chars, max_latin_words=max_latin_words) <= 1.0:
                cur = cand
            else:
                if cur:
                    out.append(cur)
                cur = u
        if cur:
            out.append(cur)
        return out

    def split_long(piece: str) -> list[str]:
        if _clause_load(piece, max_cjk_chars=max_cjk_chars, max_latin_words=max_latin_words) <= 1.0:
            return [piece]
        minor = _split_by_delims(piece, _MINOR_DELIMS)
        if len(minor) > 1:
            return pack(minor, "")
        words = piece.split()
        if len(words) > 1:
            return pack(words, " ")
        # Spoken Cantonese/Mandarin ASR often omits punctuation: prefer splitting at discourse connectors first.
        conn_parts = [p.strip() for p in _CJK_CONNECTOR_RE.split(piece) if p.strip()]
        if len(conn_parts) > 1:
            return pack(conn_parts, "")
        # Unbroken CJK string: split into evenly balanced chunks <= max_cjk_chars (avoid 2-char tail stubs).
        load = _clause_load(piece, max_cjk_chars=max_cjk_chars, max_latin_words=max_latin_words)
        n_chunks = max(2, int(math.ceil(load)))
        step = int(math.ceil(len(piece) / float(n_chunks)))
        return [piece[i : i + step] for i in range(0, len(piece), step) if piece[i : i + step]]

    major = _split_by_delims(cleaned, _MAJOR_DELIMS)
    return pack(major, " ")


def estimate_readable_clause_frames(
    text: str,
    *,
    min_frames: int = 56,
    max_frames: int = 240,
) -> int:
    """Estimate natural readable 30 Hz duration for one clause (~1.9s short phrase to ~6-8s clause)."""
    cjk, latin = _count_text_units(text)
    units = 0.58 * cjk + 0.85 * latin
    if units <= 0.0:
        units = max(1.0, len(text.strip()) / 3.0)
    est = int(round(22.0 + 15.5 * units))
    return max(min_frames, min(max_frames, est))


def retime_and_smooth_clause(
    root_xyz: torch.Tensor,
    rot6d: torch.Tensor,
    face_weights: torch.Tensor,
    *,
    target_frames: int,
    smooth_sigma: float = 1.1,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Geodesic SO(3) tempo resampling and zero-phase tangent-space Gaussian smoothing."""
    root = root_xyz.float()
    mats = rot6d_to_matrix(rot6d.float())
    face = face_weights.float()
    t_in = int(root.shape[0])

    if target_frames < 1:
        raise ValueError(f"target_frames must be positive, got {target_frames}")
    if target_frames == 1 and t_in >= 1:
        return root[:1], matrix_to_rot6d(mats[:1]), face[:1]
    if target_frames != t_in and t_in >= 2 and target_frames >= 2:
        pos = torch.linspace(0.0, float(t_in - 1), target_frames, device=root.device, dtype=torch.float32)
        i0 = pos.floor().long().clamp(0, t_in - 1)
        i1 = (i0 + 1).clamp(0, t_in - 1)
        alpha = pos - i0.float()

        r0, r1 = mats[i0], mats[i1]
        omega = so3_log(r0.transpose(-1, -2) @ r1)
        mats = r0 @ so3_exp(alpha[:, None, None] * omega)
        root = root[i0] * (1.0 - alpha[:, None]) + root[i1] * alpha[:, None]
        face = (face[i0] * (1.0 - alpha[:, None]) + face[i1] * alpha[:, None]).clamp(0.0, 1.0)
    elif target_frames != t_in and t_in == 1 and target_frames > 1:
        mats = mats.expand(target_frames, -1, -1, -1).clone()
        root = root.expand(target_frames, -1).clone()
        face = face.expand(target_frames, -1).clone()

    t_out = int(root.shape[0])
    if smooth_sigma > 0.0 and t_out >= 5:
        radius = 2
        offsets = list(range(-radius, radius + 1))
        raw_w = [math.exp(-0.5 * (k / smooth_sigma) ** 2) for k in offsets]
        norm_w = [w / sum(raw_w) for w in raw_w]
        idx_base = torch.arange(t_out, device=root.device)

        omega_acc = torch.zeros((t_out, mats.shape[1], 3), device=root.device, dtype=torch.float32)
        root_acc = torch.zeros_like(root)
        face_acc = torch.zeros_like(face)
        mats_t = mats.transpose(-1, -2)
        for k, w in zip(offsets, norm_w):
            nb = (idx_base + k).clamp(0, t_out - 1)
            if k != 0:
                omega_acc = omega_acc + w * so3_log(mats_t @ mats[nb])
            root_acc = root_acc + w * root[nb]
            face_acc = face_acc + w * face[nb]
        mats = mats @ so3_exp(omega_acc)
        root = root_acc
        face = face_acc.clamp(0.0, 1.0)

    return root, matrix_to_rot6d(mats), face


def bridge_clauses_so3(
    segments: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    *,
    bridge_frames: int = 8,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Concatenate multi-clause 3D motions with smooth cosine-eased SO(3) geodesic transitions."""
    if not segments:
        raise ValueError("Expected at least one motion segment")
    if len(segments) == 1:
        return segments[0]

    roots: list[torch.Tensor] = []
    rots: list[torch.Tensor] = []
    faces: list[torch.Tensor] = []
    for idx, (root, rot6d, face) in enumerate(segments):
        roots.append(root)
        rots.append(rot6d)
        faces.append(face)
        if idx + 1 < len(segments) and bridge_frames > 0:
            next_root, next_rot6d, next_face = segments[idx + 1]
            s = torch.arange(1, bridge_frames + 1, device=root.device, dtype=torch.float32) / float(bridge_frames + 1)
            alpha = 0.5 * (1.0 - torch.cos(math.pi * s))

            r_a = rot6d_to_matrix(rot6d[-1:].float())
            r_b = rot6d_to_matrix(next_rot6d[:1].float())
            omega = so3_log(r_a.transpose(-1, -2) @ r_b)
            r_mid = r_a @ so3_exp(alpha[:, None, None] * omega)

            root_mid = root[-1:] * (1.0 - alpha[:, None]) + next_root[:1] * alpha[:, None]
            face_mid = (face[-1:] * (1.0 - alpha[:, None]) + next_face[:1] * alpha[:, None]).clamp(0.0, 1.0)
            roots.append(root_mid)
            rots.append(matrix_to_rot6d(r_mid))
            faces.append(face_mid)

    return torch.cat(roots, dim=0), torch.cat(rots, dim=0), torch.cat(faces, dim=0)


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
                   seed: int | None = None, clause_chunking: bool | None = None,
                   smooth_sigma: float = 1.1, pacing_factor: float = 1.25) -> list[MotionFrame]:
        if not text.strip() or not sign_language.strip():
            raise ValueError("Provide nonempty text and sign_language")
        if duration_frames is not None and (type(duration_frames) is not int or duration_frames < 1):
            raise ValueError("duration_frames must be a positive integer")
        if len(cfg_scales) != 4 or not all(math.isfinite(w) for w in cfg_scales):
            raise ValueError("Expected four finite per-part CFG scales")

        max_model_frames = int(getattr(self.cfm.duration_predictor, "max_frames", 600))
        # Respect explicit duration_frames cleanly rather than silently discarding it inside chunking.
        if duration_frames is not None:
            use_chunking = False
        else:
            auto_chunk = max_model_frames >= 60
            use_chunking = auto_chunk if clause_chunking is None else bool(clause_chunking)

        if not use_chunking:
            prompt = conditioning_prompt({"sign_language": sign_language}, text)
            tokens, _ = self.encoder.encode([prompt])[0]
            cond = tokens.to(device=self.device, dtype=torch.float32)[None]
            g = None if seed is None else torch.Generator(device=self.device).manual_seed(seed)
            result = self.cfm.sample(cond, vae=self.vae, duration_frames=duration_frames, num_steps=num_steps,
                                     solver=solver, cfg_scales=cfg_scales, generator=g)
            root, rot6d, face = result.root_xyz[0], result.rot6d[0], result.face_weights[0]
            if smooth_sigma > 0.0 and len(root) >= 16:
                root, rot6d, face = retime_and_smooth_clause(
                    root, rot6d, face, target_frames=len(root), smooth_sigma=smooth_sigma
                )
            return motion_frames(root, rot6d, face)

        clauses = split_signing_clauses(text)
        if not clauses:
            clauses = [text.strip()]

        segments: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
        clause_cap = min(240, max_model_frames)
        for idx, clause in enumerate(clauses):
            prompt = conditioning_prompt({"sign_language": sign_language}, clause)
            tokens, _ = self.encoder.encode([prompt])[0]
            cond = tokens.to(device=self.device, dtype=torch.float32)[None]
            pred_frames = float(self.cfm.predict_duration(cond).mean_frames[0].item())
            readable = estimate_readable_clause_frames(clause, min_frames=56, max_frames=clause_cap)

            gen_floor = max(36, int(round(readable / 1.55)))
            gen_cap = min(clause_cap, max(int(round(pred_frames)), int(round(readable / 1.15))))
            gen_frames = max(gen_floor, min(gen_cap, int(round(pred_frames))))

            clause_seed = None if seed is None else seed + idx
            g = None if clause_seed is None else torch.Generator(device=self.device).manual_seed(clause_seed)
            result = self.cfm.sample(cond, vae=self.vae, duration_frames=gen_frames, num_steps=num_steps,
                                     solver=solver, cfg_scales=cfg_scales, generator=g)
            target_clause = min(
                int(round(gen_frames * 1.65)),
                max(readable, int(round(gen_frames * pacing_factor))),
            )
            seg = retime_and_smooth_clause(
                result.root_xyz[0],
                result.rot6d[0],
                result.face_weights[0],
                target_frames=target_clause,
                smooth_sigma=smooth_sigma,
            )
            segments.append(seg)

        root_all, rot6d_all, face_all = bridge_clauses_so3(segments, bridge_frames=8)
        return motion_frames(root_all, rot6d_all, face_all)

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
