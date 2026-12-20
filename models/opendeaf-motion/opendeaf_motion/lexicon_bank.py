"""Open-Book HKSL Lexicon Bank & Anchor Planner for OpenDeaf Motion (SignRR / BRAID-style RAG).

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

from dataclasses import dataclass, replace
import json
import os
from pathlib import Path
import re
import tarfile
from typing import Any, Literal, Mapping, Sequence

import numpy as np
import torch
from safetensors.torch import load_file

from opendeaf_pose.motion_v3 import unpack_chunk

from ._pipeline import UnscalingVAEDecoderWrapper, load_vae, resolve_checkpoint_dir
from .clause_compiler import CompiledUtterance, _MODAL_CLASS, compile_hksl_utterance, verify_compiled_utterance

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
    "冇": ("沒有",),
    "未": ("尚未",),
    "唔可以": ("不可以",),
    "唔使": ("唔需要", "不需要"),
    "唔駛": ("唔需要", "不需要"),
    "不用": ("不需要", "唔需要"),
    "不必": ("不需要", "唔需要"),
    "無須": ("不需要", "唔需要"),
    "無需": ("不需要", "唔需要"),
    "午飯": ("午餐",),
    "唔會": ("不會",),
    "唔識": ("不知道",),
    "唔知": ("不知道",),
    "唔知道": ("不知道",),
    "唔明": ("唔明", "不明白"),
    "唔明白": ("唔明", "不明白"),
    "唔開心": ("不開心",),
    "唔鍾意": ("不鍾意", "不喜歡"),
    "唔喜歡": ("不喜歡", "不鍾意"),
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
    "返工": ("工作",),
    "上班": ("工作",),
    "返學": ("返學", "上學"),
    "地鐵": ("港鐵",),
    "搭車": ("乘搭",),
    "落雨": ("雨",),
    "下雨": ("雨",),
    "冷": ("凍", "冷"),
    "熱": ("炎熱",),
    "行路": ("行",),
    # Numerals (ASCII -> HKSL canonical)
    "0": ("零",),
    "1": ("一",),
    "2": ("二",),
    "3": ("三",),
    "4": ("四",),
    "5": ("五",),
    "6": ("六",),
    "7": ("七",),
    "8": ("八",),
    "9": ("九",),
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
    dropped_tokens: tuple[str, ...] = ()
    conditioning_text: str = ""
    nmm_cues: tuple[str, ...] = ()
    clause_index: int = 0
    polarity: str = "affirmative"
    spatial: Any | None = None  # ClauseSpatialDirective
    unit_ranges: tuple[tuple[int, int], ...] = ()  # every signed or OOV unit, excluding transition gaps

    @property
    def coverage(self) -> float:
        return float(self.matched_chars) / float(max(1, self.total_chars))


@dataclass(frozen=True)
class UtteranceAnchorSchedule:
    """Zero-truncation multi-clause anchor schedule for arbitrary-length HKSL utterances."""

    source_text: str
    windows: tuple[AnchorPlan, ...]
    compiled: CompiledUtterance
    total_frames: int
    total_tokens: int
    rendered_anchored_tokens: int
    rendered_oov_tokens: int
    dropped_tokens: tuple[str, ...]

    @property
    def rendered_coverage(self) -> float:
        return float(self.rendered_anchored_tokens) / float(max(1, self.total_tokens))


def retime_anchor_windows(windows: list[AnchorPlan], target_frames: int) -> list[AnchorPlan] | None:
    """Retime complete lexical and OOV units to an explicit budget, with no cross-sign interpolation."""
    natural = sum(window.total_frames for window in windows)
    if natural == target_frames:
        return windows
    units = sum(len(window.unit_ranges) for window in windows)
    if target_frames < units or not units or any(not w.unit_ranges for w in windows):
        return None

    def boundary(frame: int, completed: int) -> int:
        # Reserve one frame per unit and distribute the remainder over original durations/gaps.
        if natural == units:
            return target_frames * frame // natural
        return completed + (target_frames - units) * (frame - completed) // (natural - units)

    def resize(tensor: torch.Tensor, start: int, end: int, length: int) -> torch.Tensor:
        piece = tensor[:, start:end]
        if length == end - start:
            return piece
        return torch.nn.functional.interpolate(
            piece.transpose(1, 2), size=length, mode="linear", align_corners=length > 1,
        ).transpose(1, 2)

    result = []
    offset = completed = 0
    for window in windows:
        start = boundary(offset, completed)
        stop = boundary(offset + window.total_frames, completed + len(window.unit_ranges))
        latents = window.anchor_latents.new_zeros((1, stop - start, window.anchor_latents.shape[-1]))
        mask = window.anchor_mask.new_zeros((1, stop - start, 1))
        mapped = {}
        for a, b in window.unit_ranges:
            first = boundary(offset + a, completed) - start
            completed += 1
            last = boundary(offset + b, completed) - start
            mapped[(a, b)] = (first, last)
            latents[:, first:last] = resize(window.anchor_latents, a, b, last - first)
            mask[:, first:last] = resize(window.anchor_mask, a, b, last - first)
        spans = []
        for span in window.spans:
            first, last = mapped[(span.start_frame, span.end_frame)]
            spans.append(replace(span, start_frame=first, end_frame=last))
        result.append(replace(window, anchor_latents=latents, anchor_mask=mask, spans=tuple(spans),
                              total_frames=stop - start, unit_ranges=tuple(mapped.values())))
        offset += window.total_frames
    return result


def trim_citation_latent(
    z: torch.Tensor,
    *,
    min_frames: int = 24,
    active_threshold: float = 0.28,
    guard_frames: int = 3,
    max_fluent_frames: int = 44,
) -> torch.Tensor:
    """Trim dead raise-from-lap / lower-to-lap boundary tails from a citation sign latent.

    Uses displacement from clip-boundary rest (``||z[t] - rest||_2``) rather than velocity alone
    so static lexical holds and hand-to-face contacts (which have high displacement from rest!)
    are strictly preserved while slow preparation/retraction padding is cleanly removed
    (inspired by CVPR 2022 *Signing at Scale* trimmed-concatenation fluency findings).
    """
    t_len = int(z.shape[0])
    if t_len <= min_frames:
        return z
    zf = z.to(torch.float32)
    k = min(3, t_len)
    rest = 0.5 * (zf[:k].mean(dim=0) + zf[-k:].mean(dim=0))
    act = torch.linalg.norm(zf - rest.unsqueeze(0), dim=-1)  # [T]
    # 3-frame box smooth to suppress single-frame jitter
    if t_len >= 5:
        padded = torch.nn.functional.pad(act.view(1, 1, -1), (1, 1), mode="replicate")
        act = torch.nn.functional.avg_pool1d(padded, kernel_size=3, stride=1).view(-1)
    mx = float(act.max().item())
    if mx < 1e-4:
        return z
    act_n = act / mx
    active_idx = torch.nonzero(act_n >= active_threshold, as_tuple=False).view(-1)
    if active_idx.numel() == 0:
        return z
    start = max(0, int(active_idx[0].item()) - guard_frames)
    end = min(t_len, int(active_idx[-1].item()) + 1 + guard_frames)

    # Guarantee at least min_frames by expanding symmetrically toward clip bounds
    if end - start < min_frames:
        need = min_frames - (end - start)
        grow_l = need // 2
        grow_r = need - grow_l
        start = max(0, start - grow_l)
        end = min(t_len, end + grow_r)
        if end - start < min_frames:
            if start == 0:
                end = min(t_len, min_frames)
            else:
                start = max(0, end - min_frames)

    trimmed = zf[start:end]
    # Gentle smooth temporal compression ONLY if the trimmed active core still exceeds max_fluent_frames
    if max_fluent_frames > 0 and trimmed.shape[0] > max_fluent_frames:
        pos = torch.linspace(0.0, float(trimmed.shape[0] - 1), max_fluent_frames, device=trimmed.device)
        i0 = pos.floor().long().clamp(0, trimmed.shape[0] - 1)
        i1 = (i0 + 1).clamp(0, trimmed.shape[0] - 1)
        alpha = (pos - i0.float()).unsqueeze(-1)
        trimmed = trimmed[i0] * (1.0 - alpha) + trimmed[i1] * alpha
    return trimmed.to(dtype=z.dtype)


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

    Uses the 8 arm+hand 6D rotations (VRM bones 6..13: L/R shoulder, upperArm, lowerArm, hand)
    relative to boundary rest pose. A genuine double-demonstration (common in CUHK-SLCO teaching
    clips, e.g. ``食飯`` 108f -> 62f) has two strong active peaks separated by a deep return-to-rest
    valley (``< 0.38``) AND high resampled arm-trajectory cosine similarity (``> 0.72``) between
    half 1 and half 2. Single-pass signs and multi-part compounds return ``None``.
    """
    t_len = len(frames)
    if t_len < min_frames:
        return None
    rots = np.stack(
        [np.asarray(f.rotations, dtype=np.float32)[6:14].reshape(-1) for f in frames],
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
        self.semantic_retriever: Any | None = None
        self.grammar_compiler: Any | None = None

    def attach_semantic_retriever(self, retriever: Any | None) -> None:
        self.semantic_retriever = retriever

    def attach_semantic_encoder(self, encoder: Any | None) -> None:
        if self.semantic_retriever is not None and encoder is not None:
            self.semantic_retriever.attach_encoder(encoder)

    def attach_grammar_compiler(self, compiler: Any | None) -> None:
        self.grammar_compiler = compiler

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
        if self.semantic_retriever is not None and hasattr(self.semantic_retriever, "to_state_dict"):
            payload["semantic_index"] = self.semantic_retriever.to_state_dict()
        torch.save(payload, out)
        return out

    @classmethod
    def load(cls, path: str | Path) -> "HKSLLexiconBank":
        src = Path(path)
        payload = torch.load(src, map_location="cpu", weights_only=False)
        bank = cls(
            entries=payload["entries"],
            latents_by_clip=payload["latents_by_clip"],
            latent_dim=int(payload["latent_dim"]),
            metadata=payload.get("metadata") or {},
        )
        sem_state = payload.get("semantic_index")
        if sem_state is None:
            sidecar = src.with_suffix(".semantic_index.pt")
            if sidecar.is_file():
                sem_state = torch.load(sidecar, map_location="cpu", weights_only=False)
        if sem_state is not None:
            from .semantic_retriever import QwenSemanticRetriever
            bank.semantic_retriever = QwenSemanticRetriever.from_state_dict(sem_state)
        return bank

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

        # Even the bounded legacy anchor API must respect clause-scoped operators.
        # A greedy prefix lookup can otherwise anchor 好 or 要 inside an unknown modal.
        if any(op in text for op in _MODAL_CLASS) or "唔要" in text or "唔得" in text:
            compiled = compile_hksl_utterance(text, self, reorder_hksl=reorder_hksl)
            return [
                (t.surface, t.matched_key, self.entries[t.matched_key][0] if t.matched_key is not None else None)
                for clause in compiled.clauses for t in clause.tokens
            ]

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
        rendered_matched_chars = 0

        lat_parts: list[torch.Tensor] = []
        mask_parts: list[torch.Tensor] = []
        spans: list[AnchorSpan] = []
        dropped: list[str] = []
        cursor = 0
        truncated = False

        for idx, (surface, mkey, entry) in enumerate(tokens):
            if truncated:
                dropped.append(surface)
                continue
            if idx > 0 and gap_frames > 0:
                if cursor + gap_frames >= max_total_frames:
                    truncated = True
                    dropped.append(surface)
                    continue
                lat_parts.append(torch.zeros((gap_frames, self.latent_dim), dtype=torch.float32))
                mask_parts.append(torch.zeros((gap_frames, 1), dtype=torch.float32))
                cursor += gap_frames

            if mkey is not None and entry is not None:
                cid = str(entry["clip_id"])
                z = self.latents_by_clip[cid].to(torch.float32)  # [T, D]
                t_len = int(z.shape[0])
                remaining = max_total_frames - cursor
                if remaining < 8:
                    truncated = True
                    dropped.append(surface)
                    continue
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
                rendered_matched_chars += len(surface)
                cursor += t_len
            else:
                unk_t = min(max_unk_frames, max(min_unk_frames, len(surface) * unk_frames_per_char))
                remaining = max_total_frames - cursor
                if remaining < 8:
                    truncated = True
                    dropped.append(surface)
                    continue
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
            matched_chars=rendered_matched_chars,
            total_chars=total_chars,
            dropped_tokens=tuple(dropped),
            conditioning_text=text,
        )

    def plan_utterance_anchors(
        self,
        text: str,
        *,
        sign_language: str = "hksl",
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
        gap_frames: int = 6,
        unk_frames_per_char: int = 12,
        min_unk_frames: int = 20,
        max_unk_frames: int = 48,
        window_max_frames: int = 360,
        feather_frames: int = 3,
        anchor_strength: float = 1.0,
        fluent_trim: bool = True,
        min_fluent_frames: int = 24,
        max_fluent_frames: int = 40,
        reorder_hksl: bool = True,
        two_digit_style: Literal["place_value", "digits"] | None = None,
        semantic_retriever: Any | None = None,
        compiled: CompiledUtterance | None = None,
    ) -> UtteranceAnchorSchedule | None:
        """Compile ANY-length Cantonese utterance into ZERO-TRUNCATION multi-clause anchor windows.

        Guarantees:
          - ``THM-COMP-1``: Every compiled token (anchored or OOV) is emitted in FULL across
            sequential windows with **0 sliced clips** and **0 dropped tokens**.
          - ``THM-POL-1`` & ``THM-TEMP-1``: Scoped per-clause HKSL ordering and bidirectional
            polarity verification via ``compile_hksl_utterance``.
          - ``CVPR 2022 Signing at Scale`` fluent pacing: trims dead lap-rest tails on multi-word
            clauses (``~0.85–1.33s/sign``) while keeping full citation clarity for 1-word queries.
        """
        if sign_language.strip().lower() != "hksl":
            return None
        provided_plan = compiled is not None
        if compiled is None:
            compiled = compile_hksl_utterance(
                text, self,
                semantic_retriever=self.semantic_retriever if semantic_retriever is None else semantic_retriever,
                llm_compiler=self.grammar_compiler,
                use_llm_grammar=self.grammar_compiler is not None
                    and os.getenv("OPENDEAF_V3_LLM_GRAMMAR", "").strip().lower() in {"1", "true", "yes"},
                two_digit_style=two_digit_style or "place_value",
                reorder_hksl=reorder_hksl,
            )
        else:
            if compiled.source_text != text or not compiled.verification.passed:
                raise ValueError("An accepted HKSL plan must match the full source text and pass verification")
            report = verify_compiled_utterance(text, compiled.clauses, two_digit_style=two_digit_style)
            if not report.passed:
                raise ValueError(f"Accepted HKSL plan failed source verification: {report.violations}")
            if any(not c.tokens or any(not (t.matched_key or t.gloss).strip() for t in c.tokens)
                   for c in compiled.clauses):
                raise ValueError("Each accepted HKSL clause must contain nonempty signing units")
            if compiled.total_tokens != sum(len(c.tokens) for c in compiled.clauses):
                raise ValueError("Accepted HKSL plan token count differs from the supplied units")
            if compiled.is_high_stakes != any(c.ledger.is_high_stakes for c in compiled.clauses):
                raise ValueError("Accepted HKSL plan misstates the source's high-stakes flag")
            compiled = replace(compiled, verification=report)
        if not compiled.clauses:
            return None

        windows: list[AnchorPlan] = []
        rendered_anchored = 0
        rendered_oov = 0

        for clause in compiled.clauses:
            toks = clause.tokens
            if not toks:
                continue
            spatial = clause.spatial
            verb = getattr(spatial, "directional_verb", None)
            if verb and (clause.ledger.text.count(verb) > 1
                         or sum(verb in (t.surface, t.matched_key) for t in toks) > 1):
                # One clause-level actor/recipient cannot identify the roles of multiple strokes.
                spatial = replace(spatial, directional_verb="")
            use_fluent = fluent_trim and (len(compiled.clauses) > 1 or len(toks) > 1)

            # Pre-compute full-unit latent durations so we NEVER slice a sign mid-stroke!
            unit_items: list[tuple[Any, torch.Tensor | None, int]] = []
            for tok in toks:
                if provided_plan and (tok.clip_id is not None or tok.matched_key is not None):
                    entries = self.entries.get(tok.matched_key, ())
                    if tok.clip_id not in self.latents_by_clip or not any(e["clip_id"] == tok.clip_id for e in entries):
                        raise ValueError(f"Accepted HKSL unit references an unavailable bank entry: {tok.matched_key}/{tok.clip_id}")
                if tok.matched_key is not None and tok.clip_id is not None and tok.clip_id in self.latents_by_clip:
                    z = self.latents_by_clip[tok.clip_id].to(torch.float32)
                    if use_fluent:
                        z = trim_citation_latent(
                            z,
                            min_frames=min_fluent_frames,
                            max_fluent_frames=max_fluent_frames,
                        )
                    unit_items.append((tok, z, int(z.shape[0])))
                else:
                    unk_t = min(max_unk_frames, max(min_unk_frames, len(tok.surface) * unk_frames_per_char))
                    unit_items.append((tok, None, int(unk_t)))

            # Partition unit_items into whole-unit windows <= window_max_frames (ZERO truncation!)
            idx = 0
            while idx < len(unit_items):
                lat_parts: list[torch.Tensor] = []
                mask_parts: list[torch.Tensor] = []
                spans: list[AnchorSpan] = []
                win_toks: list[Any] = []
                unit_ranges: list[tuple[int, int]] = []
                cursor = 0

                while idx < len(unit_items):
                    tok, z_opt, u_len = unit_items[idx]
                    add_gap = gap_frames if win_toks and gap_frames > 0 else 0
                    # Always admit at least 1 full unit per window even if > window_max_frames
                    if win_toks and (cursor + add_gap + u_len > window_max_frames):
                        break
                    if add_gap > 0:
                        lat_parts.append(torch.zeros((add_gap, self.latent_dim), dtype=torch.float32))
                        mask_parts.append(torch.zeros((add_gap, 1), dtype=torch.float32))
                        cursor += add_gap
                    if z_opt is not None:
                        m = _feather_mask(u_len, ramp=feather_frames, peak=anchor_strength).unsqueeze(-1)
                        lat_parts.append(z_opt)
                        mask_parts.append(m)
                        spans.append(
                            AnchorSpan(
                                surface=tok.surface,
                                matched_key=tok.matched_key,
                                clip_id=tok.clip_id,
                                source_dataset=tok.source_dataset or "",
                                start_frame=cursor,
                                end_frame=cursor + u_len,
                            )
                        )
                        rendered_anchored += 1
                    else:
                        lat_parts.append(torch.zeros((u_len, self.latent_dim), dtype=torch.float32))
                        mask_parts.append(torch.zeros((u_len, 1), dtype=torch.float32))
                        rendered_oov += 1
                    unit_ranges.append((cursor, cursor + u_len))
                    win_toks.append(tok)
                    cursor += u_len
                    idx += 1

                if cursor <= 0:
                    continue
                win_matched_chars = sum(len(t.surface) for t in win_toks if t.matched_key is not None)
                win_total_chars = sum(len(t.surface) for t in win_toks)
                win_cond = " ".join(t.matched_key or t.gloss for t in win_toks)
                anchors = torch.cat(lat_parts, dim=0).unsqueeze(0).to(device=device, dtype=dtype)
                masks = torch.cat(mask_parts, dim=0).unsqueeze(0).to(device=device, dtype=dtype)
                windows.append(
                    AnchorPlan(
                        anchor_latents=anchors,
                        anchor_mask=masks,
                        total_frames=cursor,
                        spans=tuple(spans),
                        matched_chars=win_matched_chars,
                        total_chars=win_total_chars,
                        dropped_tokens=(),
                        conditioning_text=win_cond,
                        nmm_cues=clause.nmm_cues,
                        clause_index=clause.ledger.clause_index,
                        polarity=clause.polarity,
                        spatial=spatial,
                        unit_ranges=tuple(unit_ranges),
                    )
                )

        if not windows:
            return None
        total_frames = sum(w.total_frames for w in windows)
        return UtteranceAnchorSchedule(
            source_text=text,
            windows=tuple(windows),
            compiled=compiled,
            total_frames=total_frames,
            total_tokens=compiled.total_tokens,
            rendered_anchored_tokens=rendered_anchored,
            rendered_oov_tokens=rendered_oov,
            dropped_tokens=(),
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
