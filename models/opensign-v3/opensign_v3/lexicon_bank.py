"""Open-Book HKSL Lexicon Bank & Anchor Planner for OpenSign V3 (SignRR / BRAID-style RAG).

Compresses clean, right-hand unified, position-preserving OD3M lexicon shards (e.g. 3,665
HKU-HKSLLEX + 569 rescued CUHK-SLCO = 4,234 HKSL words) into standardized 112D MotionVAE
latent prototypes (~50 MB total) and builds frame-aligned ``(anchor_latents, anchor_mask)``
tensors for ``PrecisionFlowHead`` during both training and real-time streaming inference.

Key properties:
  1. Single-pass double-demonstration trimming during bank construction (automatically trims
     CUHK-SLCO 2x teaching demonstrations such as ``食飯`` 3.60s -> 2.07s when hands return
     to rest between two identical repetitions, with 0 false cuts on HKU-HKSLLEX).
  2. Bilingual / slash key splitting (``早晨/早安Goodmorning`` -> ``早晨``, ``早安``;
     ``返學/上學`` -> ``返學``, ``上學``; ``西瓜Watermelon`` -> ``西瓜``).
  3. Longest-match Hong Kong Cantonese segmentation + verified Cantonese-to-bank alias &
     compound expansion + authentic HKSL grammar reordering (Time-first, clause-final
     Negation & WH-question placement, filler particle stripping).
  4. Smooth 3-frame feather ramps at word onset/offset + ``gap_frames`` unmasked co-articulation
     windows (``anchor_mask = 0``) between words so CFM synthesizes natural human transitions.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import re
import tarfile
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from safetensors.torch import load_file

from opendeaf_pose.motion_v3 import unpack_chunk

from ._pipeline import UnscalingVAEDecoderWrapper, load_vae, resolve_checkpoint_dir

_PUNCT_SPACE_RE = re.compile(r"[\s,，。！？!?；;、：:「」『』（）()\[\]\"'~～…—\-]+")
_SLASH_SPLIT_RE = re.compile(r"[/／]+")
_HAS_CJK_RE = re.compile(r"[\u3400-\u9fff]")
_TRAILING_LATIN_RE = re.compile(r"[A-Za-z][A-Za-z0-9\s._\-]*$")

# Everyday Hong Kong Cantonese / Traditional Chinese lexical synonyms mapped onto verified
# canonical keys in the 4,234-clip HKU + CUHK-SLCO lexicon bank.
HKSL_CANONICAL_ALIASES: dict[str, tuple[str, ...]] = {
    # Pronouns & family
    "佢": ("他",),
    "她": ("他",),
    "阿爸": ("爸爸",),
    "老豆": ("爸爸",),
    "阿媽": ("媽媽",),
    "媽咪": ("媽媽",),
    "屋企人": ("屋企人", "家人"),
    "家裡": ("屋企", "家"),
    "家裏": ("屋企", "家"),
    "婆婆": ("婆婆", "外婆"),
    # Time & calendar
    "尋日": ("昨天",),
    "琴日": ("昨天",),
    "昨日": ("昨天",),
    "而家": ("現在",),
    "宜家": ("現在",),
    "依家": ("現在",),
    "朝早": ("早上",),
    "朝頭早": ("早上",),
    "下晝": ("下午",),
    "夜晚": ("晚上",),
    "聽日": ("聽日", "明天"),
    "明天": ("聽日", "明天"),
    "今日": ("今日", "今天"),
    "今天": ("今日", "今天"),
    # Negation & modality
    "唔": ("不",),
    "唔係": ("唔係", "不是"),
    "唔要": ("不要",),
    "唔好": ("唔好", "不好"),
    "冇": ("沒有",),
    "未": ("尚未",),
    "唔可以": ("不可以",),
    "唔得": ("不可以",),
    "唔會": ("不會",),
    "唔識": ("不知道",),
    "唔知": ("不知道",),
    "唔知道": ("不知道",),
    "唔明": ("唔明", "不明白"),
    "唔明白": ("唔明", "不明白"),
    "唔開心": ("不開心",),
    "唔鍾意": ("不鍾意", "不喜歡"),
    "唔喜歡": ("不喜歡", "不鍾意"),
    "唔好食": ("不好吃",),
    "唔怕": ("不怕",),
    # WH-questions
    "邊個": ("誰",),
    "幾時": ("何時",),
    "乜嘢": ("什麼", "甚麼"),
    "咩": ("什麼", "甚麼"),
    "邊度": ("邊度", "哪裡"),
    "邊處": ("邊度", "哪裡"),
    "點解": ("點解", "為什麼"),
    "點樣": ("點樣", "怎樣"),
    # Meals, health & daily routines
    "吃飯": ("食飯", "食", "飯"),
    "食咗飯": ("食飯",),
    "吃": ("食",),
    "喝": ("飲",),
    "好食": ("好味",),
    "口渴": ("渴",),
    "頸渴": ("渴",),
    "生果": ("水果",),
    "吃藥": ("食藥", "吃藥"),
    "唔舒服": ("唔舒服", "病"),
    "生病": ("病",),
    "瞓覺": ("睡覺",),
    "訓覺": ("睡覺",),
    "瞓": ("睡覺",),
    "沖涼": ("沖涼", "洗澡"),
    "雪櫃": ("雪櫃", "冰箱"),
    # Movement, transport & weather
    "嚟": ("來",),
    "黎": ("來",),
    "返嚟": ("來",),
    "返黎": ("來",),
    "返去": ("去",),
    "回去": ("去",),
    "返": ("去",),
    "返工": ("工作",),
    "上班": ("工作",),
    "返學": ("返學", "上學"),
    "地鐵": ("港鐵",),
    "搭車": ("乘搭",),
    "落雨": ("雨",),
    "下雨": ("雨",),
    "冷": ("凍", "冷"),
    "熱": ("炎熱",),
    "行路": ("行街",),
    # Politeness & everyday verbs
    "多謝": ("謝謝",),
    "多謝晒": ("謝謝",),
    "唔該": ("謝謝", "麻煩"),
    "唔該晒": ("謝謝", "麻煩"),
    "對不起": ("對唔住",),
    "早安": ("早晨", "早安"),
    "拜拜": ("再見",),
    "幫手": ("幫手", "幫忙", "幫助"),
    "睇": ("睇", "看"),
    "等陣": ("等",),
    "等一陣": ("等",),
    "快啲": ("快",),
    "慢啲": ("慢",),
    "鍾意": ("鍾意", "喜歡"),
}

# Multi-sign Hong Kong Cantonese compounds expanded into 2 verified bank keys ONLY when the
# surface compound itself is absent from the bank.
HKSL_MULTI_GLOSS_EXPANSIONS: dict[str, tuple[str, ...]] = {
    "今晚": ("今日", "晚上"),
    "聽晚": ("聽日", "晚上"),
    "尋晚": ("昨天", "晚上"),
    "琴晚": ("昨天", "晚上"),
    "買餸": ("買", "菜"),
    "早唞": ("晚上", "睡覺"),
    "晚安": ("晚上", "睡覺"),
    "回家": ("去", "屋企"),
    "睇醫生": ("睇", "醫生"),
    "看醫生": ("看", "醫生"),
    "睇電視": ("睇", "電視"),
    "看電視": ("看", "電視"),
    "飲水": ("飲", "水"),
    "喝水": ("飲", "水"),
    "有冇": ("有", "沒有"),
    "係咪": ("係", "唔係"),
}

# High-frequency Cantonese aspect/sentence-final particles & locative prepositions that carry
# no separate manual sign when embedded between known signs (skipped cleanly so adjacent signs
# chain smoothly without blank OOD padding).
_SKIP_PARTICLES: frozenset[str] = frozenset("嘅咗緊呀啊啦囉喎呢嘛㗎咯喂喺")

# Grammatical classes for authentic Hong Kong Sign Language (HKSL) clause ordering:
#   Time (fronted) -> Subject / Topic / Object / Verb -> Clause-Final Negation -> Clause-Final WH.
_HKSL_TIME_KEYS: frozenset[str] = frozenset({
    "今日", "今天", "聽日", "明天", "昨天", "尋日", "琴日", "昨日",
    "現在", "而家", "早上", "朝早", "上午", "中午", "下午", "下晝",
    "晚上", "夜晚", "今晚", "時間",
})
_HKSL_NEGATION_KEYS: frozenset[str] = frozenset({
    "不", "唔", "沒有", "冇", "尚未", "未", "不要", "唔要", "不可以", "不能", "不會",
})
_HKSL_WH_KEYS: frozenset[str] = frozenset({
    "邊度", "哪裡", "誰", "邊個", "何時", "幾時", "什麼", "甚麼", "乜嘢",
    "為什麼", "點解", "幾點", "幾多", "點樣", "怎樣", "哪個",
})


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


def extract_index_keys(raw_text: str) -> list[str]:
    """Split slash-combined & bilingual dictionary keys into clean searchable HKSL keys.

    Examples:
      - ``"早晨/早安Goodmorning"`` -> ``["早晨", "早安"]``
      - ``"返學/上學"`` -> ``["返學", "上學"]``
      - ``"西瓜Watermelon"`` -> ``["西瓜", "西瓜Watermelon"]``
      - ``"iPhone"`` -> ``["iPhone"]``
    """
    raw = raw_text.strip()
    if not raw:
        return []
    out: list[str] = []

    def _add(cand: str) -> None:
        norm = _normalize_key(cand)
        if norm and norm not in out:
            out.append(norm)

    parts = [p.strip() for p in _SLASH_SPLIT_RE.split(raw) if p.strip()]
    for part in parts:
        # Strip trailing ASCII English gloss when attached to CJK headword (e.g. 西瓜Watermelon)
        if _HAS_CJK_RE.search(part):
            stripped = _TRAILING_LATIN_RE.sub("", part).strip()
            if stripped and _HAS_CJK_RE.search(stripped):
                _add(stripped)
        _add(part)
    # Keep normalized whole string too only if it had no slash
    if len(parts) == 1:
        _add(raw)
    return out


def detect_double_demo_cutoff(
    frames: Sequence[Any],
    *,
    min_frames: int = 80,
    min_half_frames: int = 20,
    max_valley_ratio: float = 0.38,
    min_peak_ratio: float = 0.75,
    min_arm_similarity: float = 0.72,
) -> int | None:
    """Detect whether a dictionary clip demonstrates the same sign twice back-to-back.

    Uses the 8 arm+hand 6D rotations (VRM bones 7..14: L/R upperArm, lowerArm, hand + shoulders)
    relative to boundary rest pose. A genuine double-demonstration (common in CUHK-SLCO teaching
    clips, e.g. ``食飯`` 108f -> 62f) has two strong active peaks separated by a deep return-to-rest
    valley (``< 0.38``) AND high resampled arm-trajectory cosine similarity (``> 0.72``) between
    half 1 and half 2. Single-pass signs and multi-part compounds return ``None``.
    """
    t_len = len(frames)
    if t_len < min_frames:
        return None
    rots = np.stack(
        [np.asarray(f.rotations, dtype=np.float32)[7:15].reshape(-1) for f in frames],
        axis=0,
    )
    rest = 0.5 * (rots[:3].mean(axis=0) + rots[-3:].mean(axis=0))
    act = np.linalg.norm(rots - rest[None, :], axis=-1)
    act_s = np.convolve(act, np.ones(5, dtype=np.float32) / 5.0, mode="same")
    mx = float(act_s.max())
    if mx < 1e-4:
        return None
    act_n = act_s / mx

    lo = max(min_half_frames, int(t_len * 0.30))
    hi = min(t_len - min_half_frames, int(t_len * 0.70))
    if hi <= lo:
        return None
    v_idx = lo + int(np.argmin(act_n[lo:hi]))
    v_val = float(act_n[v_idx])
    if v_val >= max_valley_ratio:
        return None
    p1 = float(act_n[:v_idx].max())
    p2 = float(act_n[v_idx:].max())
    if p1 < min_peak_ratio or p2 < min_peak_ratio:
        return None

    def _resample(arr: np.ndarray, n: int = 24) -> np.ndarray:
        xs = np.linspace(0.0, float(len(arr) - 1), n)
        xp = np.arange(len(arr), dtype=np.float64)
        return np.stack([np.interp(xs, xp, arr[:, c]) for c in range(arr.shape[1])], axis=-1)

    s1 = _resample(rots[:v_idx])
    s2 = _resample(rots[v_idx:])
    d1 = (s1 - rest[None, :]).reshape(-1)
    d2 = (s2 - rest[None, :]).reshape(-1)
    denom = float(np.linalg.norm(d1) * np.linalg.norm(d2))
    if denom < 1e-8:
        return None
    sim = float(np.dot(d1, d2) / denom)
    return int(v_idx) if sim >= min_arm_similarity else None


def reorder_tokens_hksl(
    tokens: Sequence[tuple[str, str | None, dict[str, Any] | None]],
) -> list[tuple[str, str | None, dict[str, Any] | None]]:
    """Reorder segmented Cantonese tokens into authentic HKSL clause order.

    Follows three core HKSL syntactic rules without altering single-word or already-ordered phrases:
      1. **Time-Topic Fronting**: Temporal words (``聽日``, ``今日``, ``昨天``, ``晚上``…) move first.
      2. **Clause-Final Negation**: Standalone negation (``不/唔``, ``沒有/冇``, ``尚未/未``…)
         moves after the predicate it negates (e.g. ``我聽日唔去醫院`` -> ``聽日 我 去 醫院 不``).
      3. **Clause-Final WH-Question**: Question words (``邊度``, ``幾點``, ``誰``, ``點解``…)
         move to the end of the clause (e.g. ``你邊度食飯`` -> ``你 食飯 邊度``).
    """
    if len(tokens) < 2:
        return list(tokens)
    time_toks: list[tuple[str, str | None, dict[str, Any] | None]] = []
    core_toks: list[tuple[str, str | None, dict[str, Any] | None]] = []
    neg_toks: list[tuple[str, str | None, dict[str, Any] | None]] = []
    wh_toks: list[tuple[str, str | None, dict[str, Any] | None]] = []

    for tok in tokens:
        surf, mkey, _ = tok
        probe = mkey or surf
        if probe in _HKSL_TIME_KEYS or surf in _HKSL_TIME_KEYS:
            time_toks.append(tok)
        elif probe in _HKSL_WH_KEYS or surf in _HKSL_WH_KEYS:
            wh_toks.append(tok)
        elif probe in _HKSL_NEGATION_KEYS or surf in _HKSL_NEGATION_KEYS:
            neg_toks.append(tok)
        else:
            core_toks.append(tok)

    # Preserve original order if clause is purely negation/WH with no core content
    if not core_toks and not time_toks:
        return list(tokens)
    return time_toks + core_toks + neg_toks + wh_toks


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
        expanded: dict[str, list[dict[str, Any]]] = {}
        for raw_k, vals in entries.items():
            if not vals:
                continue
            for key in extract_index_keys(str(raw_k)):
                bucket = expanded.setdefault(key, [])
                seen_ids = {str(e.get("clip_id")) for e in bucket}
                for e in vals:
                    cid = str(e.get("clip_id"))
                    if cid not in seen_ids:
                        bucket.append(e)
                        seen_ids.add(cid)
        self.entries: dict[str, list[dict[str, Any]]] = expanded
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
            "schema_version": 2,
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

    def _lookup_multi_gloss(self, token: str) -> list[tuple[str, str, dict[str, Any]]] | None:
        norm = _normalize_key(token)
        targets = HKSL_MULTI_GLOSS_EXPANSIONS.get(norm)
        if not targets:
            return None
        resolved: list[tuple[str, str, dict[str, Any]]] = []
        for t in targets:
            hit = self._lookup_key(t)
            if hit is None:
                return None
            resolved.append((t, hit[0], hit[1]))
        return resolved

    def segment_text(
        self,
        text: str,
        *,
        reorder_hksl: bool = False,
    ) -> list[tuple[str, str | None, dict[str, Any] | None]]:
        """Greedy longest-match HK Cantonese segmentation against the lexicon bank.

        Returns a list of ``(surface, matched_key_or_None, best_entry_or_None)``.
        Unknown contiguous runs are grouped into one ``(run, None, None)`` entry so CFM
        can generate them cleanly in closed-book mode.
        """
        cleaned = _normalize_key(text)
        if not cleaned or self._max_key_len == 0:
            return [(cleaned, None, None)] if cleaned else []

        max_len = max(
            self._max_key_len,
            max((len(k) for k in HKSL_CANONICAL_ALIASES), default=0),
            max((len(k) for k in HKSL_MULTI_GLOSS_EXPANSIONS), default=0),
        )
        out: list[tuple[str, str | None, dict[str, Any] | None]] = []
        unk_buf: list[str] = []
        i = 0
        n = len(cleaned)

        def flush_unk() -> None:
            if unk_buf:
                out.append(("".join(unk_buf), None, None))
                unk_buf.clear()

        while i < n:
            matched_items: list[tuple[str, str, dict[str, Any]]] | None = None
            step_chars = 0
            hi = min(n, i + max_len)
            for end in range(hi, i, -1):
                cand = cleaned[i:end]
                hit = self._lookup_key(cand)
                if hit is not None:
                    matched_items = [(cand, hit[0], hit[1])]
                    step_chars = len(cand)
                    break
                multi = self._lookup_multi_gloss(cand)
                if multi is not None:
                    matched_items = multi
                    step_chars = len(cand)
                    break
            if matched_items is not None:
                flush_unk()
                out.extend(matched_items)
                i += step_chars
            else:
                ch = cleaned[i]
                if ch not in _SKIP_PARTICLES:
                    unk_buf.append(ch)
                i += 1
        flush_unk()
        return reorder_tokens_hksl(out) if reorder_hksl else out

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
        reorder_hksl: bool = True,
    ) -> AnchorPlan | None:
        """Build frame-aligned ``(anchor_latents, anchor_mask)`` for any HKSL word or phrase.

        Returns ``None`` when ``sign_language != 'hksl'`` or zero lexicon matches are found,
        signaling seamless closed-book fallback.
        """
        if sign_language.strip().lower() != "hksl":
            return None
        tokens = self.segment_text(text, reorder_hksl=reorder_hksl)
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
    trim_double_demos: bool = True,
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
    double_demos_trimmed = 0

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
                frames = list(chunk.frames)
                orig_len = len(frames)
                if orig_len < 8:
                    continue

                trimmed = False
                if trim_double_demos:
                    cutoff = detect_double_demo_cutoff(frames)
                    if cutoff is not None and cutoff >= 16:
                        frames = frames[:cutoff]
                        trimmed = True
                        double_demos_trimmed += 1

                t_len = len(frames)
                root_t = torch.tensor([f.root for f in frames], dtype=torch.float32, device=dev).unsqueeze(0)
                rot_t = torch.tensor([f.rotations for f in frames], dtype=torch.float32, device=dev).unsqueeze(0)
                face_t = torch.tensor([f.face for f in frames], dtype=torch.float32, device=dev).unsqueeze(0)
                bm_t = torch.tensor(
                    [[(f.bone_mask >> j) & 1 for j in range(55)] for f in frames],
                    dtype=torch.bool,
                    device=dev,
                ).unsqueeze(0)
                fm_t = torch.tensor(
                    [[(f.face_mask >> j) & 1 for j in range(52)] for f in frames],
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
                    "num_frames": int(t_len),
                    "original_frames": int(orig_len),
                    "trimmed_double_demo": bool(trimmed),
                    "text_yue": meta.get("text_yue"),
                    "text_zh_hant": meta.get("text_zh_hant"),
                    "priority": _source_priority(src),
                }
                for field in ("text_yue", "text_zh_hant"):
                    val = meta.get(field)
                    if not isinstance(val, str) or not val.strip():
                        continue
                    for key in extract_index_keys(val):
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
            "double_demos_trimmed": double_demos_trimmed,
            "trim_double_demos": bool(trim_double_demos),
            "splits": list(allowed_splits),
            "sources": sorted({e["source_dataset"] for lst in entries.values() for e in lst}),
        },
    )
    saved = bank.save(output_path)
    return {
        "output_path": str(saved),
        "num_clips": clips_encoded,
        "num_keys": len(entries),
        "double_demos_trimmed": double_demos_trimmed,
        "size_mb": round(saved.stat().st_size / (1024 * 1024), 2),
        "sik_faan_frames": bank.entries["食飯"][0]["num_frames"] if "食飯" in bank.entries else None,
        "has_sik_faan": "食飯" in bank.entries,
        "has_sik": "食" in bank.entries,
        "has_faan": "飯" in bank.entries,
        "has_yam": "飲" in bank.entries,
        "has_uk_kei": "屋企" in bank.entries,
        "has_sik_yeuk": "食藥" in bank.entries,
        "has_zou_san": "早晨" in bank.entries,
        "has_faan_hok": "返學" in bank.entries,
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
    ap.add_argument("--no-trim-double-demos", action="store_true")
    args = ap.parse_args()

    res = build_hksl_lexicon_bank(
        args.shards,
        vae_dir=args.vae_dir,
        cfm_dir=args.cfm_dir,
        output_path=args.output,
        splits=args.splits,
        device=args.device,
        trim_double_demos=not args.no_trim_double_demos,
    )
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
