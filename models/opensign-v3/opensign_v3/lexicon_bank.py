"""Open-Book HKSL Lexicon Bank & Anchor Planner for OpenSign V3 (SignRR / BRAID-style RAG).

Compresses clean, right-hand unified, position-preserving OD3M lexicon shards (e.g. 3,665
HKU-HKSLLEX + 569 rescued CUHK-SLCO = 4,234 HKSL words) into standardized 112D MotionVAE
latent prototypes (~50 MB total) and builds frame-aligned ``(anchor_latents, anchor_mask)``
tensors for ``PrecisionFlowHead`` during both training and real-time streaming inference.

Key properties:
  1. Longest-match Cantonese / Traditional Chinese segmentation (prefers ``食飯`` over ``食+飯``,
     ``屋企`` over ``屋+企``, ``無名指`` over ``無+名+指``, with curated HK Cantonese aliases).
  2. Smooth 3-frame feather ramps at word onset/offset + ``gap_frames`` unmasked co-articulation
     windows (``anchor_mask = 0``) between words so CFM synthesizes natural human transitions.
  3. Graceful closed-book fallback (``anchor_mask = 0``) for any unknown/OOD sub-spans.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import re
import tarfile
from typing import Any, Mapping, Sequence

import torch
from safetensors.torch import load_file

from opendeaf_pose.motion_v3 import unpack_chunk

from ._pipeline import UnscalingVAEDecoderWrapper, load_vae, resolve_checkpoint_dir

_PUNCT_SPACE_RE = re.compile(r"[\s,，。！？!?；;、：:「」『』（）()\[\]\"'~～…—\-]+")

# Everyday Hong Kong Cantonese / Traditional Chinese lexical synonyms mapped onto canonical
# dictionary keys when the exact surface form is absent from the bank.
HKSL_CANONICAL_ALIASES: dict[str, tuple[str, ...]] = {
    "吃飯": ("食飯", "吃", "飯"),
    "食咗飯": ("食飯",),
    "吃": ("食",),
    "喝": ("飲",),
    "喝水": ("飲水", "飲", "水"),
    "回家": ("返屋企", "屋企"),
    "家裡": ("屋企", "家"),
    "屋企人": ("家人", "屋企"),
    "吃藥": ("食藥",),
    "看醫生": ("睇醫生", "醫生"),
    "多謝晒": ("多謝",),
    "唔該晒": ("唔該",),
    "對不起": ("對唔住",),
    "不好意思": ("唔好意思",),
    "早安": ("早晨",),
    "晚安": ("早唞",),
    "明天": ("聽日",),
    "今天": ("今日",),
    "昨天": ("尋日",),
    "現在": ("而家",),
    "上班": ("返工",),
    "下班": ("放工",),
    "上學": ("返學",),
    "下雨": ("落雨",),
    "冷": ("凍",),
    "生病": ("病",),
    "不舒服": ("唔舒服",),
}

# High-frequency Cantonese aspect/sentence-final particles that carry no separate manual sign
# when embedded between known signs (skipped cleanly so adjacent signs chain smoothly).
_SKIP_PARTICLES: frozenset[str] = frozenset("嘅咗緊呀啊啦囉喎呢嘛㗎咯喂")


@dataclass(frozen=True)
class AnchorSpan:
    """One retrieved lexicon word placed along the utterance timeline."""

    surface: str
    matched_key: str
    clip_id: str
    source_dataset: str
    start_frame: int
    end_frame: int  # exclusive


@dataclass(frozen=True)
class AnchorPlan:
    """Frame-aligned standardized anchor latents & mask ready for ``PrecisionFlowHead``."""

    anchor_latents: torch.Tensor  # [1, T, D] float32 standardized latent space
    anchor_mask: torch.Tensor     # [1, T, 1] float32 in [0, 1]
    total_frames: int
    spans: tuple[AnchorSpan, ...]
    matched_chars: int
    total_chars: int

    @property
    def coverage(self) -> float:
        return float(self.matched_chars) / float(max(1, self.total_chars))


def _normalize_key(text: str) -> str:
    return _PUNCT_SPACE_RE.sub("", text.strip())


def _feather_mask(length: int, ramp: int = 3, peak: float = 1.0) -> torch.Tensor:
    """Build a [length] mask with smooth onset/offset feather ramps to prevent boundary pops."""
    mask = torch.full((length,), float(peak), dtype=torch.float32)
    r = min(max(0, ramp), length // 3)
    if r > 0:
        edge = torch.linspace(0.25, float(peak), r + 1, dtype=torch.float32)[1:]
        mask[:r] = edge
        mask[-r:] = torch.flip(edge, dims=(0,))
    return mask


class HKSLLexiconBank:
    """In-memory open-book 112D MotionVAE prototype bank for HKSL vocabulary & phrase chaining."""

    def __init__(
        self,
        entries: Mapping[str, list[dict[str, Any]]],
        latents_by_clip: Mapping[str, torch.Tensor],
        *,
        latent_dim: int,
        metadata: Mapping[str, Any] | None = None,
    ) -> None:
        self.entries: dict[str, list[dict[str, Any]]] = {
            _normalize_key(k): list(v) for k, v in entries.items() if _normalize_key(k) and v
        }
        self.latents_by_clip: dict[str, torch.Tensor] = {
            str(cid): z.detach().cpu() for cid, z in latents_by_clip.items()
        }
        self.latent_dim = int(latent_dim)
        self.metadata = dict(metadata or {})
        self._max_key_len = max((len(k) for k in self.entries), default=0)

    def __len__(self) -> int:
        return len(self.entries)

    @property
    def num_clips(self) -> int:
        return len(self.latents_by_clip)

    def save(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema_version": 1,
            "latent_dim": self.latent_dim,
            "metadata": self.metadata,
            "entries": self.entries,
            "latents_by_clip": {
                cid: z.to(torch.float16).contiguous() for cid, z in self.latents_by_clip.items()
            },
        }
        torch.save(payload, out)
        return out

    @classmethod
    def load(cls, path: str | Path) -> "HKSLLexiconBank":
        payload = torch.load(Path(path), map_location="cpu", weights_only=False)
        return cls(
            entries=payload["entries"],
            latents_by_clip=payload["latents_by_clip"],
            latent_dim=int(payload["latent_dim"]),
            metadata=payload.get("metadata") or {},
        )

    def _lookup_key(self, token: str) -> tuple[str, dict[str, Any]] | None:
        norm = _normalize_key(token)
        if not norm:
            return None
        if norm in self.entries:
            return norm, self.entries[norm][0]
        for alias in HKSL_CANONICAL_ALIASES.get(norm, ()):
            a_norm = _normalize_key(alias)
            if a_norm in self.entries:
                return a_norm, self.entries[a_norm][0]
        return None

    def segment_text(self, text: str) -> list[tuple[str, str | None, dict[str, Any] | None]]:
        """Greedy longest-match HK Cantonese segmentation against the lexicon bank.

        Returns a list of ``(surface, matched_key_or_None, best_entry_or_None)``.
        Unknown contiguous runs are grouped into one ``(run, None, None)`` entry so CFM
        can generate them cleanly in closed-book mode.
        """
        cleaned = _normalize_key(text)
        if not cleaned or self._max_key_len == 0:
            return [(cleaned, None, None)] if cleaned else []

        # Also consider alias keys in longest-match window
        max_len = max(self._max_key_len, max((len(k) for k in HKSL_CANONICAL_ALIASES), default=0))
        out: list[tuple[str, str | None, dict[str, Any] | None]] = []
        unk_buf: list[str] = []
        i = 0
        n = len(cleaned)

        def flush_unk() -> None:
            if unk_buf:
                out.append(("".join(unk_buf), None, None))
                unk_buf.clear()

        while i < n:
            matched = None
            hi = min(n, i + max_len)
            for end in range(hi, i, -1):
                cand = cleaned[i:end]
                hit = self._lookup_key(cand)
                if hit is not None:
                    matched = (cand, hit[0], hit[1])
                    break
            if matched is not None:
                flush_unk()
                out.append(matched)
                i += len(matched[0])
            else:
                ch = cleaned[i]
                if ch not in _SKIP_PARTICLES:
                    unk_buf.append(ch)
                i += 1
        flush_unk()
        return out

    def plan_anchors_for_text(
        self,
        text: str,
        *,
        sign_language: str = "hksl",
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
        gap_frames: int = 8,
        unk_frames_per_char: int = 16,
        min_unk_frames: int = 24,
        max_unk_frames: int = 72,
        max_total_frames: int = 360,
        feather_frames: int = 3,
        anchor_strength: float = 1.0,
    ) -> AnchorPlan | None:
        """Build frame-aligned ``(anchor_latents, anchor_mask)`` for any HKSL word or phrase.

        Returns ``None`` when ``sign_language != 'hksl'`` or zero lexicon matches are found,
        signaling seamless closed-book fallback.
        """
        if sign_language.strip().lower() != "hksl":
            return None
        tokens = self.segment_text(text)
        if not tokens or not any(mkey is not None for _, mkey, _ in tokens):
            return None

        total_chars = sum(len(surf) for surf, _, _ in tokens)
        matched_chars = sum(len(surf) for surf, mkey, _ in tokens if mkey is not None)

        lat_parts: list[torch.Tensor] = []
        mask_parts: list[torch.Tensor] = []
        spans: list[AnchorSpan] = []
        cursor = 0

        for idx, (surface, mkey, entry) in enumerate(tokens):
            if idx > 0 and gap_frames > 0:
                if cursor + gap_frames >= max_total_frames:
                    break
                lat_parts.append(torch.zeros((gap_frames, self.latent_dim), dtype=torch.float32))
                mask_parts.append(torch.zeros((gap_frames, 1), dtype=torch.float32))
                cursor += gap_frames

            if mkey is not None and entry is not None:
                cid = str(entry["clip_id"])
                z = self.latents_by_clip[cid].to(torch.float32)  # [T, D]
                t_len = int(z.shape[0])
                remaining = max_total_frames - cursor
                if remaining < 8:
                    break
                if t_len > remaining:
                    z = z[:remaining]
                    t_len = remaining
                m = _feather_mask(t_len, ramp=feather_frames, peak=anchor_strength).unsqueeze(-1)
                lat_parts.append(z)
                mask_parts.append(m)
                spans.append(
                    AnchorSpan(
                        surface=surface,
                        matched_key=mkey,
                        clip_id=cid,
                        source_dataset=str(entry.get("source_dataset") or ""),
                        start_frame=cursor,
                        end_frame=cursor + t_len,
                    )
                )
                cursor += t_len
            else:
                unk_t = min(max_unk_frames, max(min_unk_frames, len(surface) * unk_frames_per_char))
                remaining = max_total_frames - cursor
                if remaining < 8:
                    break
                unk_t = min(unk_t, remaining)
                lat_parts.append(torch.zeros((unk_t, self.latent_dim), dtype=torch.float32))
                mask_parts.append(torch.zeros((unk_t, 1), dtype=torch.float32))
                cursor += unk_t

        if not spans or cursor <= 0:
            return None

        anchors = torch.cat(lat_parts, dim=0).unsqueeze(0).to(device=device, dtype=dtype)
        masks = torch.cat(mask_parts, dim=0).unsqueeze(0).to(device=device, dtype=dtype)
        return AnchorPlan(
            anchor_latents=anchors,
            anchor_mask=masks,
            total_frames=cursor,
            spans=tuple(spans),
            matched_chars=matched_chars,
            total_chars=total_chars,
        )


def _source_priority(source_dataset: str) -> int:
    """Prefer CUHK-SLCO everyday studio signs first, then HKU-HKSLLEX, then others."""
    s = source_dataset.lower()
    if "family" in s or "dad" in s:
        return 0
    if "slco" in s:
        return 1
    if "hku" in s:
        return 2
    return 3


@torch.inference_mode()
def build_hksl_lexicon_bank(
    shard_dirs: Sequence[str | Path],
    *,
    vae_dir: str | Path,
    cfm_dir: str | Path,
    output_path: str | Path,
    splits: Sequence[str] = ("train", "val", "test"),
    device: str = "cuda",
) -> dict[str, Any]:
    """Encode clean isolated HKSL OD3M shards into a standardized 112D ``HKSLLexiconBank``."""
    import zstandard

    dev = torch.device(device if (device != "cuda" or torch.cuda.is_available()) else "cpu")
    raw_vae = load_vae(vae_dir, dev)
    cfm_root = resolve_checkpoint_dir(cfm_dir)
    stats_path = cfm_root / "latent_stats.safetensors"
    if not stats_path.is_file():
        raise FileNotFoundError(f"Missing latent_stats.safetensors in CFM directory: {cfm_root}")
    stats = load_file(str(stats_path))
    vae = UnscalingVAEDecoderWrapper(
        raw_vae, stats["latent_mean"], stats["latent_std"]
    ).to(dev).eval()
    latent_dim = int(vae.config.latent_dim)

    allowed_splits = set(splits)
    tar_paths: list[Path] = []
    for d in shard_dirs:
        p = Path(d)
        if p.is_file() and p.suffix == ".tar":
            tar_paths.append(p)
        elif p.is_dir():
            tar_paths.extend(sorted(p.rglob("*.tar")))
    if not tar_paths:
        raise FileNotFoundError(f"No .tar shards found under {shard_dirs}")

    dctx = zstandard.ZstdDecompressor()
    entries: dict[str, list[dict[str, Any]]] = {}
    latents_by_clip: dict[str, torch.Tensor] = {}
    clips_encoded = 0

    for tpath in tar_paths:
        with tarfile.open(tpath, "r") as tf:
            members = tf.getmembers()
            by_name = {m.name: m for m in members}
            for m in members:
                if not m.name.endswith(".od3m.zst"):
                    continue
                jname = m.name[: -len(".od3m.zst")] + ".json"
                if jname not in by_name:
                    continue
                meta = json.loads(tf.extractfile(by_name[jname]).read().decode("utf-8"))
                if str(meta.get("sign_language") or "").lower() != "hksl":
                    continue
                if str(meta.get("split") or "train") not in allowed_splits:
                    continue
                cid = str(meta.get("clip_id") or "")
                if not cid or cid in latents_by_clip:
                    continue

                raw = dctx.decompress(tf.extractfile(m).read())
                chunk = unpack_chunk(raw)
                t_len = len(chunk.frames)
                if t_len < 8:
                    continue

                root_t = torch.tensor([f.root for f in chunk.frames], dtype=torch.float32, device=dev).unsqueeze(0)
                rot_t = torch.tensor([f.rotations for f in chunk.frames], dtype=torch.float32, device=dev).unsqueeze(0)
                face_t = torch.tensor([f.face for f in chunk.frames], dtype=torch.float32, device=dev).unsqueeze(0)
                bm_t = torch.tensor(
                    [[(f.bone_mask >> j) & 1 for j in range(55)] for f in chunk.frames],
                    dtype=torch.bool,
                    device=dev,
                ).unsqueeze(0)
                fm_t = torch.tensor(
                    [[(f.face_mask >> j) & 1 for j in range(52)] for f in chunk.frames],
                    dtype=torch.bool,
                    device=dev,
                ).unsqueeze(0)
                pad_t = torch.ones((1, t_len), dtype=torch.bool, device=dev)

                enc = vae.encode(
                    root_t,
                    rot_t,
                    face_t,
                    bone_mask=bm_t,
                    face_mask=fm_t,
                    padding_mask=pad_t,
                )
                z_std = vae.normalize(enc.mu)[0].detach().to(device="cpu", dtype=torch.float16).contiguous()
                latents_by_clip[cid] = z_std
                clips_encoded += 1

                src = str(meta.get("source_dataset") or "")
                entry = {
                    "clip_id": cid,
                    "source_dataset": src,
                    "signer_id": str(meta.get("signer_id") or ""),
                    "split": str(meta.get("split") or "train"),
                    "num_frames": int(len(chunk.frames)),
                    "text_yue": meta.get("text_yue"),
                    "text_zh_hant": meta.get("text_zh_hant"),
                    "priority": _source_priority(src),
                }
                for field in ("text_yue", "text_zh_hant"):
                    val = meta.get(field)
                    if not isinstance(val, str) or not val.strip():
                        continue
                    key = _normalize_key(val)
                    if not key:
                        continue
                    bucket = entries.setdefault(key, [])
                    if not any(e["clip_id"] == cid for e in bucket):
                        bucket.append(entry)

    # Sort each key's takes by (source priority, clean median duration near 55f, clip_id)
    for key, bucket in entries.items():
        bucket.sort(key=lambda e: (int(e["priority"]), abs(int(e["num_frames"]) - 55), str(e["clip_id"])))

    bank = HKSLLexiconBank(
        entries=entries,
        latents_by_clip=latents_by_clip,
        latent_dim=latent_dim,
        metadata={
            "num_clips": clips_encoded,
            "num_keys": len(entries),
            "splits": list(allowed_splits),
            "sources": sorted({e["source_dataset"] for lst in entries.values() for e in lst}),
        },
    )
    saved = bank.save(output_path)
    return {
        "output_path": str(saved),
        "num_clips": clips_encoded,
        "num_keys": len(entries),
        "size_mb": round(saved.stat().st_size / (1024 * 1024), 2),
        "has_sik_faan": "食飯" in bank.entries,
        "has_sik": "食" in bank.entries,
        "has_faan": "飯" in bank.entries,
        "has_yam": "飲" in bank.entries,
        "has_uk_kei": "屋企" in bank.entries,
        "has_sik_yeuk": "食藥" in bank.entries,
    }


def main() -> int:
    import argparse

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--shards", nargs="+", required=True)
    ap.add_argument("--vae-dir", required=True)
    ap.add_argument("--cfm-dir", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--splits", nargs="+", default=["train", "val", "test"])
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    res = build_hksl_lexicon_bank(
        args.shards,
        vae_dir=args.vae_dir,
        cfm_dir=args.cfm_dir,
        output_path=args.output,
        splits=args.splits,
        device=args.device,
    )
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
