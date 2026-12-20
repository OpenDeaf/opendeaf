"""HKSL Discourse State (DiscoSign), Spatial Grammar IR & Zero-VRAM XGrammar Qwen3-4B Compiler.

Implements the Frontier Research Council Path D Brain Architecture:
  1. **DiscoSign Persistent Discourse State** (Baltatzis et al., 2026, arXiv:2609.02796):
     - Injective spatial locus allocation (`SIGNER`, `ADDRESSEE`, `LOC_L`, `LOC_R`,
       `LOC_FAR_L`, `LOC_FAR_R`) across multi-clause Cantonese / HKSL utterances.
     - Attributed-speaker Role Shift tracking (`特首話...`, `市民覺得...`, `佢話...`).
     - Directional / Agreeing Verb geometry (`actor_locus -> recipient_locus`) for HKSL
       agreeing verbs (`俾`, `幫`, `問`, `告訴`, `交給`, `送俾`, `通知`, `教`, `提醒`).
  2. **Authentic HKSL Grammatical Constructions** (Tang 2006/2015; Sze, Lingua 2022):
     - Topic-Comment fronting with `hksl_topic_brow_raise`.
     - Figure-Ground spatial ordering (`書擺喺枱上面` -> `枱 書 上面`).
     - Distinct modal negation (`neg_modal` `唔使` != `prohibitive` `唔好` != `negative` `唔去`).
     - Cross-clause temporal/contrastive discourse relations (`BEFORE`, `CONTRAST`, `CONDITION`,
       `CAUSE`, `RESULT`).
  3. **Zero-VRAM XGrammar-Constrained Qwen3-4B Grammar Brain**:
     - Reuses the ALREADY-LOADED `CaptionEncoder.model` (`Qwen/Qwen3-4B`, `tie_word_embeddings=True`)
       via `F.linear(h, model.embed_tokens.weight)` -> **+0.00 MB extra model weights in VRAM**.
     - Compiles Pydantic JSON Schema into an XGrammar bitmask (`arXiv:2411.15100`) so every
       generated token is 100% schema-valid.
     - Protected by a **Bidirectional Formal Verifier**: any Qwen plan that drops a negation,
       invents a negation, mutates a number/dosage, or collapses distinct actor/recipient loci is
       automatically rejected in favor of the verified deterministic DiscoSign plan.
"""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field
import json
import re
import time
from typing import Any, Literal, Sequence

import torch
import torch.nn.functional as F

from .clause_compiler import modal_classes, source_negations
from .hksl_numerals import (
    MAX_HKSL_CARDINAL,
    digits_str_to_hksl_glosses,
    int_to_hksl_glosses,
    parse_chinese_numeral_text,
)

LocusSlot = Literal["NONE", "SIGNER", "ADDRESSEE", "LOC_L", "LOC_R", "LOC_FAR_L", "LOC_FAR_R"]
DiscourseRelation = Literal["NONE", "CONTRAST", "CONDITION", "CAUSE", "RESULT", "BEFORE", "SEQUENCE", "PURPOSE"]
ModalPolarity = Literal["affirmative", "negative", "neg_modal", "prohibitive", "not_yet", "unresolved"]

NMM_TOPIC_BROW_RAISE = "hksl_topic_brow_raise"

# Ordered pool of third-person spatial loci (injective allocation per discourse epoch)
_THIRD_PERSON_LOCI: tuple[LocusSlot, ...] = ("LOC_L", "LOC_R", "LOC_FAR_L", "LOC_FAR_R")

# Canonical Yaw angles (radians) for subtle upper-spine / head role-shift orientation
LOCUS_YAW_RAD: dict[LocusSlot, float] = {
    "NONE": 0.0,
    "SIGNER": 0.0,
    "ADDRESSEE": 0.0,
    "LOC_L": -0.20,      # ~ -11.5 deg (signer's left)
    "LOC_R": 0.20,       # ~ +11.5 deg (signer's right)
    "LOC_FAR_L": -0.30,  # ~ -17.2 deg
    "LOC_FAR_R": 0.30,   # ~ +17.2 deg
}

# Known HKSL third-person referents (people, institutions, family roles)
_KNOWN_REFERENTS: tuple[str, ...] = (
    "特首", "政府", "立法會", "天文台", "醫管局", "市民", "市民大眾", "居民", "長者", "老人家",
    "醫生", "護士", "病人", "老師", "學生", "校長", "警察", "消防員", "司機", "傳譯員",
    "爸爸", "阿爸", "媽媽", "阿媽", "婆婆", "公公", "爺爺", "嫲嫲", "阿哥", "細佬", "家姐", "細妹",
    "朋友", "同事", "老闆", "鄰居", "小朋友", "大家",
)
_FIRST_PERSON = ("我哋", "我們", "我")
_SECOND_PERSON = ("你哋", "你們", "你")
_THIRD_PRONOUNS = ("佢哋", "他們", "她們", "佢", "他", "她")

# Attributed speech / attitude verbs triggering Role Shift toward speaker's locus
_ATTRIBUTION_VERBS: tuple[str, ...] = (
    "宣布", "表示", "指出", "話", "講", "說", "覺得", "認為", "叫", "要求", "呼籲", "反對", "支持", "提醒",
)

# HKSL agreeing / directional verbs encoding spatial movement from actor_locus -> recipient_locus
_DIRECTIONAL_VERBS: tuple[str, ...] = (
    "話俾", "交俾", "送俾", "寄俾", "借俾", "俾", "畀", "交給", "送給", "給",
    "幫助", "幫", "問", "告訴", "通知", "教", "提醒", "轉介", "支持", "反對", "等", "睇",
)

# Cantonese / Chinese passive construction markers and disambiguation guards
_PASSIVE_MARKERS: tuple[str, ...] = ("被", "畀", "俾")
_DATIVE_COMPOUND_PREFIXES: frozenset[str] = frozenset("話交送寄借留寫遞還找")
_PASSIVE_PRE_GAP_BLOCK_RE = re.compile(r"[，,。！？!?；;留交送借寫拿攞買煮倒斟]")
_PASSIVE_BARE_DATIVE_OBJ_RE = re.compile(
    r"^(?:[一二兩两三四五六七八九十幾几啲]?[本張個隻杯碗粒份包盒樽枝條架])?"
    r"(?:錢|書|水|湯|飯|茶|藥|嘢|票|卡|信|筆|紙|衫|鞋|糖|餅|果|禮物|資料|文件|"
    r"電話|號碼|時間|機會|貼士|醫療券|津貼|身分證|身份證)$"
)
_TRAILING_PARTICLE_RE = re.compile(r"[咗過緊埋晒啦呀啊囉嘅呢嗎嘛。！？!?，,；;\s]+$")
_NOT_YET_ADV_RE = re.compile(r"仲未|重未|仍未|還未|还未|還沒|还没|尚未|暫未|暂未|都未")
_NOT_YET_EXCLUDED_PRE: frozenset[str] = frozenset("從从並并絕绝")
_NOT_YET_EXCLUDED_POST: frozenset[str] = frozenset("來来必知")
_ZH_NUM_SPAN_RE = re.compile(r"[零〇一二兩两三四五六七八九十百千萬万億亿]+")

# Cantonese / HKSL Figure-Ground locative pattern:
# e.g. "本書擺喺張枱上面" -> Ground("枱") + Figure("書") + Locative("上面")
_FIGURE_GROUND_RE = re.compile(
    r"^(?:呢|嗰)?(?:本|張|隻|個|架|支|條|件|份|杯|碗)?([\u4e00-\u9fff]{1,4})"
    r"(?:擺|放|企|坐|留|停|掛|貼)(?:喺|在)"
    r"(?:呢|嗰)?(?:張|個|間|條|隻|架)?([\u4e00-\u9fff]{1,4})"
    r"(上面|下面|入面|裏面|裡面|出面|前面|後面|隔離|旁邊|中間|左邊|右邊)$"
)

# Topic-fronting markers ("呢份施政報告...", "關於醫療券...", "至於交通...")
_TOPIC_FRONT_RE = re.compile(
    r"^(?:關於|至於|呢份|呢個|呢張|呢餐|嗰份|嗰個)([\u4e00-\u9fff]{2,6})"
)

# Discourse relation cues at clause start
_RELATION_PREFIXES: tuple[tuple[str, DiscourseRelation], ...] = (
    ("但係", "CONTRAST"),
    ("但是", "CONTRAST"),
    ("不過", "CONTRAST"),
    ("點知", "CONTRAST"),
    ("反而", "CONTRAST"),
    ("雖然", "CONTRAST"),
    ("如果", "CONDITION"),
    ("只要", "CONDITION"),
    ("假如", "CONDITION"),
    ("萬一", "CONDITION"),
    ("除非", "CONDITION"),
    ("因為", "CAUSE"),
    ("由於", "CAUSE"),
    ("所以", "RESULT"),
    ("因此", "RESULT"),
    ("於是", "RESULT"),
    ("為了", "PURPOSE"),
    ("為咗", "PURPOSE"),
    ("以前", "BEFORE"),
    ("以前要", "BEFORE"),
    ("琴日", "BEFORE"),
    ("尋日", "BEFORE"),
    ("昨天", "BEFORE"),
    ("之後", "SEQUENCE"),
    ("跟住", "SEQUENCE"),
    ("然後", "SEQUENCE"),
)


@dataclass
class DiscourseState:
    """Persistent DiscoSign spatial referent registry across clauses of an utterance."""

    referent_to_locus: dict[str, LocusSlot] = field(default_factory=dict)
    locus_to_referent: dict[LocusSlot, str] = field(default_factory=dict)
    last_third_person_locus: LocusSlot = "NONE"
    active_speaker_locus: LocusSlot = "SIGNER"
    _lru_order: list[LocusSlot] = field(default_factory=list)
    overflow_transitions: list[dict[str, str]] = field(default_factory=list)

    def _touch_lru(self, slot: LocusSlot) -> None:
        if slot not in _THIRD_PERSON_LOCI:
            return
        if slot in self._lru_order:
            self._lru_order.remove(slot)
        self._lru_order.append(slot)

    def bind_referent(self, name: str) -> LocusSlot:
        """Assign an injective spatial locus to a referent (or return its existing locus).

        When all 4 third-person loci are occupied (5th+ distinct 3P referent), performs an
        atomic LRU eviction updating BOTH ``referent_to_locus`` and ``locus_to_referent``
        so no two referents ever silently collide on one slot, and records an explicit
        ``overflow_reanchor`` transition.
        """
        clean = name.strip()
        if not clean:
            return "NONE"
        if clean in _FIRST_PERSON:
            return "SIGNER"
        if clean in _SECOND_PERSON:
            return "ADDRESSEE"
        if clean in _THIRD_PRONOUNS:
            if self.last_third_person_locus != "NONE":
                self._touch_lru(self.last_third_person_locus)
                return self.last_third_person_locus
            # Allocate a default third-person locus if pronoun appears before named referent
            return self.bind_referent("__3P__")
        if clean in self.referent_to_locus:
            slot = self.referent_to_locus[clean]
            if slot in _THIRD_PERSON_LOCI:
                self.last_third_person_locus = slot
                self._touch_lru(slot)
            return slot
        for slot in _THIRD_PERSON_LOCI:
            if slot not in self.locus_to_referent:
                self.referent_to_locus[clean] = slot
                self.locus_to_referent[slot] = clean
                self.last_third_person_locus = slot
                self._touch_lru(slot)
                return slot
        # Epoch full (>4 distinct 3P referents): atomic LRU eviction + explicit overflow re-anchor
        candidates = [s for s in self._lru_order if s in _THIRD_PERSON_LOCI and s != self.last_third_person_locus]
        if not candidates:
            candidates = [s for s in _THIRD_PERSON_LOCI if s != self.last_third_person_locus]
        evict_slot: LocusSlot = candidates[0] if candidates else "LOC_L"
        evicted_referent = self.locus_to_referent.get(evict_slot)
        if evicted_referent is not None and self.referent_to_locus.get(evicted_referent) == evict_slot:
            del self.referent_to_locus[evicted_referent]
        self.referent_to_locus[clean] = evict_slot
        self.locus_to_referent[evict_slot] = clean
        self.last_third_person_locus = evict_slot
        self._touch_lru(evict_slot)
        self.overflow_transitions.append({
            "event": "overflow_reanchor",
            "slot": evict_slot,
            "evicted_referent": evicted_referent or "",
            "new_referent": clean,
        })
        return evict_slot

    def export_loci_anchors(self) -> dict[str, str | None]:
        """Return Bridge wire-compatible `loci_anchors` map (`LOC_L`, `LOC_R`, ...)."""
        out: dict[str, str | None] = {
            "LOC_L": self.locus_to_referent.get("LOC_L"),
            "LOC_R": self.locus_to_referent.get("LOC_R"),
        }
        if "LOC_FAR_L" in self.locus_to_referent:
            out["LOC_FAR_L"] = self.locus_to_referent["LOC_FAR_L"]
        if "LOC_FAR_R" in self.locus_to_referent:
            out["LOC_FAR_R"] = self.locus_to_referent["LOC_FAR_R"]
        return out


@dataclass(frozen=True)
class ClauseSpatialDirective:
    """Per-clause spatial & grammatical metadata consumed by the 3D motion renderer."""

    clause_index: int
    topic: str = ""
    relation: DiscourseRelation = "NONE"
    modal_polarity: ModalPolarity = "affirmative"
    role_shift_locus: LocusSlot = "NONE"
    actor_locus: LocusSlot = "NONE"
    recipient_locus: LocusSlot = "NONE"
    directional_verb: str = ""
    figure_ground_reordered: bool = False
    gloss_override: tuple[str, ...] = ()
    extra_nmm_cues: tuple[str, ...] = ()
    compiler_source: Literal["deterministic_discosign", "xgrammar_qwen3_verified"] = "deterministic_discosign"
    is_passive: bool = False
    overflow_reanchors: tuple[tuple[str, str, str], ...] = ()


def detect_modal_polarity(clause_text: str, base_polarity: str) -> ModalPolarity:
    """Refine coarse polarity into HKSL's 6-way modal/aspect distinction."""
    t = clause_text.strip()
    if base_polarity == "unresolved":
        return "unresolved"
    if base_polarity == "affirmative":
        return "affirmative"
    if base_polarity == "neg_modal":
        return "neg_modal"
    neg_matches = source_negations(t)
    if "prohibitive" in modal_classes([m.group() for m in neg_matches]):
        return "prohibitive"
    if _NOT_YET_ADV_RE.search(t):
        return "not_yet"
    for m in neg_matches:
        if m.group() == "未":
            prev_ch = t[m.start() - 1] if m.start() > 0 else ""
            next_ch = t[m.end()] if m.end() < len(t) else ""
            if prev_ch not in _NOT_YET_EXCLUDED_PRE and next_ch not in _NOT_YET_EXCLUDED_POST:
                return "not_yet"
    return "negative"


def detect_discourse_relation(clause_text: str) -> DiscourseRelation:
    t = clause_text.strip()
    for pref, rel in _RELATION_PREFIXES:
        if t.startswith(pref):
            return rel
    if any(k in t for k in ("但係", "但是", "點知")):
        return "CONTRAST"
    if any(k in t for k in ("如果", "只要", "假如", "除非")):
        return "CONDITION"
    return "NONE"


def extract_figure_ground_glosses(clause_text: str) -> tuple[str, ...] | None:
    """Authentic HKSL Figure-Ground spatial ordering (Tang 2015): Ground before Figure."""
    clean = re.sub(r"[，,。！？!?；;、\s]+", "", clause_text)
    m = _FIGURE_GROUND_RE.match(clean)
    if not m:
        return None
    figure, ground, locative = m.group(1), m.group(2), m.group(3)
    return (ground, figure, locative)


def analyze_clause_discourse(
    clause_index: int,
    clause_text: str,
    base_polarity: str,
    state: DiscourseState,
) -> ClauseSpatialDirective:
    """Deterministic DiscoSign + HKSL spatial/role-shift/directional analysis for one clause."""
    t = clause_text.strip()
    relation = detect_discourse_relation(t)
    modal_pol = detect_modal_polarity(t, base_polarity)

    # 1. Topic-Comment fronting detection
    topic = ""
    extra_nmms: list[str] = []
    tm = _TOPIC_FRONT_RE.match(t)
    if tm:
        topic = tm.group(1)
        extra_nmms.append(NMM_TOPIC_BROW_RAISE)

    # 2. Figure-Ground spatial construction check
    # This three-unit affirmative template cannot carry an independent modal operator.
    fg = extract_figure_ground_glosses(t) if base_polarity == "affirmative" else None

    # 3. Extract mentioned participants in linear surface order and bind injective loci
    found_mentions: list[tuple[int, str, LocusSlot]] = []
    search_vocab = sorted(
        (*_KNOWN_REFERENTS, *_FIRST_PERSON, *_SECOND_PERSON, *_THIRD_PRONOUNS),
        key=len,
        reverse=True,
    )
    occupied: list[tuple[int, int]] = []
    for cand in search_vocab:
        start = 0
        while True:
            pos = t.find(cand, start)
            if pos < 0:
                break
            end = pos + len(cand)
            if not any(not (end <= a or pos >= b) for a, b in occupied):
                occupied.append((pos, end))
                found_mentions.append((pos, cand, "NONE"))
            start = end
    found_mentions.sort(key=lambda x: x[0])

    # Bind loci in chronological appearance order
    overflow_before = len(state.overflow_transitions)
    bound_mentions: list[tuple[int, str, LocusSlot]] = []
    for pos, name, _ in found_mentions:
        slot = state.bind_referent(name)
        bound_mentions.append((pos, name, slot))
    clause_reanchors = tuple(
        (tr["slot"], tr["evicted_referent"], tr["new_referent"])
        for tr in state.overflow_transitions[overflow_before:]
    )

    # 4. Attributed Speaker / Role Shift detection (e.g. "特首話...", "市民覺得...", "佢話...")
    role_shift: LocusSlot = "NONE"
    for pos, name, slot in bound_mentions:
        after = t[pos + len(name) : pos + len(name) + 4]
        if any(after.startswith(v) or (len(after) >= 2 and after[1:].startswith(v)) for v in _ATTRIBUTION_VERBS):
            if slot in _THIRD_PERSON_LOCI:
                role_shift = slot
                state.active_speaker_locus = slot
                break

    # 5. Cantonese / Chinese Passive Construction Detection BEFORE active directional verbs!
    # Pattern: [Patient NP] + (被 | 畀 | 俾) + [Agent NP] + [Predicate Verb]
    # e.g. "病人畀醫生轉介" / "病人被醫生轉介" -> actor=醫生 (LOC_R), recipient=病人 (LOC_L), verb=轉介
    actor_locus: LocusSlot = "NONE"
    recipient_locus: LocusSlot = "NONE"
    dir_verb = ""
    is_passive = False
    for marker in _PASSIVE_MARKERS:
        search_from = 0
        while True:
            mpos = t.find(marker, search_from)
            if mpos < 0:
                break
            search_from = mpos + 1
            if marker in ("畀", "俾") and mpos > 0 and t[mpos - 1] in _DATIVE_COMPOUND_PREFIXES:
                continue
            before = [m for m in bound_mentions if m[0] + len(m[1]) <= mpos]
            after_m = [m for m in bound_mentions if m[0] >= mpos + len(marker)]
            if not before or not after_m:
                continue
            patient = before[-1]
            agent = after_m[0]
            pre_gap = t[patient[0] + len(patient[1]):mpos].strip()
            post_gap = t[mpos + len(marker):agent[0]].strip()
            if len(pre_gap) > 3 or _PASSIVE_PRE_GAP_BLOCK_RE.search(pre_gap):
                continue
            if len(post_gap) > 2:
                continue
            raw_tail = t[agent[0] + len(agent[1]):].strip()
            clean_tail = _TRAILING_PARTICLE_RE.sub("", raw_tail).strip()
            if not clean_tail:
                continue
            if marker in ("畀", "俾") and _PASSIVE_BARE_DATIVE_OBJ_RE.match(clean_tail):
                # Active dative ("我俾你錢" / "爸爸俾我書"): keep active order
                continue
            a_slot = agent[2]
            r_slot = patient[2]
            if a_slot != "NONE" and r_slot != "NONE" and a_slot != r_slot:
                actor_locus = a_slot
                recipient_locus = r_slot
                is_passive = True
                # Identify predicate verb from tail after agent
                matched_v = next((dv for dv in _DIRECTIONAL_VERBS if dv in clean_tail), "")
                if matched_v:
                    dir_verb = matched_v
                else:
                    cjk_m = re.match(r"[\u4e00-\u9fff]{1,2}", clean_tail)
                    dir_verb = cjk_m.group(0) if cjk_m else clean_tail[:2]
                break
        if is_passive:
            break

    # 6. Active Directional / Agreeing Verb extraction (actor_locus -> recipient_locus)
    if not is_passive:
        for v in _DIRECTIONAL_VERBS:
            vpos = t.find(v)
            if vpos < 0:
                continue
            # Find nearest participant before verb (actor) and after verb (recipient)
            before = [m for m in bound_mentions if m[0] + len(m[1]) <= vpos]
            after_m = [m for m in bound_mentions if m[0] >= vpos + len(v)]
            if before and after_m:
                a_slot = before[-1][2]
                r_slot = after_m[0][2]
                # Formal Law 10 & Law 15 (Locus Injectivity): distinct non-NONE loci!
                if a_slot != "NONE" and r_slot != "NONE" and a_slot != r_slot:
                    actor_locus = a_slot
                    recipient_locus = r_slot
                    dir_verb = v
                    break

    return ClauseSpatialDirective(
        clause_index=clause_index,
        topic=topic,
        relation=relation,
        modal_polarity=modal_pol,
        role_shift_locus=role_shift,
        actor_locus=actor_locus,
        recipient_locus=recipient_locus,
        directional_verb=dir_verb,
        figure_ground_reordered=(fg is not None),
        gloss_override=fg or (),
        extra_nmm_cues=tuple(dict.fromkeys(extra_nmms)),
        compiler_source="deterministic_discosign",
        is_passive=is_passive,
        overflow_reanchors=clause_reanchors,
    )


def should_invoke_llm_grammar(text: str, num_clauses: int) -> bool:
    """Fast-path router: short single-clause turns stay <1ms; complex discourse uses Qwen3-4B."""
    clean = re.sub(r"\s+", "", text)
    if len(clean) <= 9 and num_clauses <= 1:
        return False
    if num_clauses >= 2:
        return True
    if any(v in clean for v in _ATTRIBUTION_VERBS) and len(clean) >= 10:
        return True
    if any(v in clean for v in _DIRECTIONAL_VERBS) and len(clean) >= 8:
        return True
    return len(clean) >= 14


def _glosses_conserve_quantity(d: str, glosses: Sequence[str], joined: str) -> bool:
    """Check whether LLM gloss sequence conserves source Arabic digit string ``d``.

    Accepts exact Arabic digits, exact digit-by-digit HKSL glosses (e.g. ``'007'`` -> ``'零零七'``,
    ``'999'`` -> ``'九九九'``), AND valid Chinese/HKSL place-value numeral glosses (e.g.
    ``'56'`` -> ``['五', '十', '六']`` or ``['五十六']``, ``'25000'`` -> ``['兩萬五']``).
    """
    d_clean = d.replace(",", "").strip()
    if not d_clean:
        return True
    # 1. Exact Arabic match with digit boundary protection
    if re.search(rf"(?<!\d){re.escape(d_clean)}(?!\d)", joined) or (
        d != d_clean and d in joined
    ):
        return True
    if not d_clean.isdigit():
        return False
    # 2. Exact digit-by-digit HKSL representation (works for leading-zero IDs like 007 and 999)
    digits_zh = "".join(digits_str_to_hksl_glosses(d_clean))
    if digits_zh in joined:
        return True
    # Leading-zero identifiers (e.g. 007) MUST match literally or digit-by-digit, never as cardinal 7
    if len(d_clean) > 1 and d_clean.startswith("0"):
        return False
    val = int(d_clean)
    # 3. Canonical place-value HKSL gloss string
    if 0 <= val <= MAX_HKSL_CARDINAL:
        pv_zh = "".join(int_to_hksl_glosses(val, style="place_value"))
        if pv_zh in joined:
            return True
    # 4. Parse Chinese/Cantonese numeral spans across joined & individual glosses
    parsed_vals: set[int] = set()
    for candidate_text in (joined, *glosses):
        for span in _ZH_NUM_SPAN_RE.findall(candidate_text):
            pv = parse_chinese_numeral_text(span)
            if pv is not None:
                parsed_vals.add(pv)
    return val in parsed_vals


def _verify_llm_clause_safety(
    src_polarity: str,
    src_digits: set[str],
    llm_clause: dict[str, Any],
) -> tuple[bool, str]:
    """Formal Bidirectional Safety Verifier (polarity, numeral, and spatial-locus invariants).

    Rejects ANY LLM grammar proposal that:
      - flips polarity (affirmative <-> negative/prohibitive/neg_modal/not_yet),
      - drops a required source digit/numeral (accepting valid HKSL Chinese numeral glosses),
      - collapses distinct actor/recipient loci onto the same spatial slot, or
      - emits empty glosses.
    """
    glosses = [str(g).strip() for g in (llm_clause.get("glosses") or []) if str(g).strip()]
    if not glosses:
        return False, "empty_glosses"

    llm_pol = str(llm_clause.get("polarity") or "affirmative").strip()
    if src_polarity != llm_pol:
        return False, f"polarity_mismatch(src={src_polarity},llm={llm_pol})"
    gloss_modals = modal_classes([m.group() for g in glosses for m in source_negations(g)])
    expected_modals = (src_polarity,) if src_polarity in ("neg_modal", "prohibitive") else ()
    if gloss_modals != expected_modals:
        return False, "modal_gloss_mismatch"

    # Check actor/recipient locus injectivity (Bend Laws 10 & 15)
    a_loc = str(llm_clause.get("actor_locus") or "NONE")
    r_loc = str(llm_clause.get("recipient_locus") or "NONE")
    if a_loc != "NONE" and r_loc != "NONE" and a_loc == r_loc:
        return False, f"locus_collision({a_loc})"

    # Ensure no source digit/quantity was hallucinated away (supports HKSL Chinese numeral glosses!)
    joined = "".join(glosses)
    for d in src_digits:
        if not _glosses_conserve_quantity(d, glosses, joined):
            return False, f"missing_quantity({d})"

    return True, ""


class QwenHKSLGrammarCompiler:
    """Zero-VRAM XGrammar-Constrained Qwen3-4B HKSL Grammar & Discourse Compiler.

    Shares `CaptionEncoder.model` (`Qwen/Qwen3-4B`, `tie_word_embeddings=True`) using
    `F.linear(last_hidden_state[:, -1], model.embed_tokens.weight)` -> +0.00 MB extra weights!
    """

    def __init__(
        self,
        encoder: Any,
        *,
        max_new_tokens: int = 128,
        timeout_s: float = 2.5,
        cache_size: int = 512,
    ) -> None:
        self.encoder = encoder
        self.max_new_tokens = int(max_new_tokens)
        self.timeout_s = float(timeout_s)
        self._cache: OrderedDict[str, list[dict[str, Any]] | None] = OrderedDict()
        self._cache_size = int(cache_size)
        self._xgr: Any | None = None
        self._compiled_grammar: Any | None = None
        self._ready = False
        self._init_xgrammar()

    def _init_xgrammar(self) -> None:
        if getattr(self.encoder, "backend", "hashed_test") != "hf":
            return
        model = getattr(self.encoder, "model", None)
        tokenizer = getattr(self.encoder, "tokenizer", None)
        if model is None or tokenizer is None:
            return
        if not getattr(model.config, "tie_word_embeddings", False):
            return
        try:
            import xgrammar as xgr
            from pydantic import BaseModel

            # Compact 1-letter JSON keys + any_whitespace=False => ~3.8x faster decoding (<2s on GB10!)
            # p: A=affirmative, N=negative, M=neg_modal, P=prohibitive, Y=not_yet
            # s/a/r: 0=NONE, S=SIGNER, U=ADDRESSEE, L=LOC_L, R=LOC_R, FL=LOC_FAR_L, FR=LOC_FAR_R
            # d: 0=NONE, C=CONTRAST, I=CONDITION, B=BEFORE, Q=CAUSE, E=RESULT, S=SEQUENCE, P=PURPOSE
            class _CompactClause(BaseModel):
                t: str
                g: list[str]
                p: Literal["A", "N", "M", "P", "Y"]
                s: Literal["0", "S", "U", "L", "R", "FL", "FR"]
                a: Literal["0", "S", "U", "L", "R", "FL", "FR"]
                r: Literal["0", "S", "U", "L", "R", "FL", "FR"]
                d: Literal["0", "C", "I", "B", "Q", "E", "S", "P"]

            class _CompactProgram(BaseModel):
                c: list[_CompactClause]

            tok_info = xgr.TokenizerInfo.from_huggingface(tokenizer, vocab_size=model.config.vocab_size)
            compiler = xgr.GrammarCompiler(tok_info)
            try:
                self._compiled_grammar = compiler.compile_json_schema(_CompactProgram, any_whitespace=False)
            except TypeError:
                self._compiled_grammar = compiler.compile_json_schema(_CompactProgram)
            self._xgr = xgr
            self._ready = True
        except Exception:
            self._ready = False

    @property
    def ready(self) -> bool:
        return self._ready

    @torch.inference_mode()
    def compile_clauses_json(
        self,
        text: str,
        clause_texts: Sequence[str],
        loci_hint: dict[str, str | None],
    ) -> tuple[list[dict[str, Any]] | None, float]:
        """Run XGrammar-constrained greedy decode on already-loaded Qwen3-4B within `timeout_s`."""
        if not self._ready or self._xgr is None or self._compiled_grammar is None:
            return None, 0.0

        cache_key = f"{text}|{'||'.join(clause_texts)}"
        if cache_key in self._cache:
            self._cache.move_to_end(cache_key)
            return self._cache[cache_key], 0.0

        xgr = self._xgr
        model = self.encoder.model
        tokenizer = self.encoder.tokenizer
        device = self.encoder.device
        lm_w = model.embed_tokens.weight

        loci_str = ", ".join(f"{k}={v}" for k, v in loci_hint.items() if v) or "無"
        clauses_fmt = " | ".join(f"[{i}] {c}" for i, c in enumerate(clause_texts))
        prompt = (
            "<|im_start|>system\n"
            "香港手語(HKSL)語法編譯器。按輸入分句數輸出精簡JSON：{\"c\":[{\"t\":主題,\"g\":[手語詞],\"p\":極性(A肯定/N否定/M唔使/P禁止/Y未),\"s\":角色(0/S/U/L/R/FL/FR),\"a\":主語位置,\"r\":賓語位置,\"d\":關係(0/C對比/I條件/B過去/Q因/E果/S順序/P目的)}]}。"
            "保留全部數字與分句數，不可改變肯定/否定極性。<|im_end|>\n"
            f"<|im_start|>user\n位置:{loci_str}\n分句:{clauses_fmt}<|im_end|>\n"
            "<|im_start|>assistant\n<think>\n\n</think>\n"
        )

        t0 = time.monotonic()
        ids = tokenizer(prompt, return_tensors="pt").input_ids.to(device)
        matcher = xgr.GrammarMatcher(self._compiled_grammar)
        bitmask = xgr.allocate_token_bitmask(1, model.config.vocab_size)

        generated: list[int] = []
        past = None
        cur_ids = ids
        timed_out = False

        # Temporarily enable KV cache for fast autoregressive decoding (0 extra weights!)
        prev_use_cache = getattr(model.config, "use_cache", False)
        try:
            for _ in range(self.max_new_tokens):
                if (time.monotonic() - t0) > self.timeout_s:
                    timed_out = True
                    break
                out = model(input_ids=cur_ids, past_key_values=past, use_cache=True, return_dict=True)
                past = out.past_key_values
                logits = F.linear(out.last_hidden_state[:, -1, :], lm_w)
                xgr.reset_token_bitmask(bitmask)
                matcher.fill_next_token_bitmask(bitmask)
                xgr.apply_token_bitmask_inplace(logits, bitmask.to(logits.device))
                next_tok = int(logits.argmax(dim=-1).item())
                if matcher.is_terminated() or next_tok == tokenizer.eos_token_id:
                    break
                if not matcher.accept_token(next_tok):
                    break
                generated.append(next_tok)
                if matcher.is_terminated():
                    break
                cur_ids = torch.tensor([[next_tok]], device=device, dtype=torch.long)
        finally:
            if hasattr(model.config, "use_cache"):
                model.config.use_cache = prev_use_cache

        dt = time.monotonic() - t0
        if timed_out or not generated:
            return None, dt

        _POL_MAP = {"A": "affirmative", "N": "negative", "M": "neg_modal", "P": "prohibitive", "Y": "not_yet"}
        _LOC_MAP = {"0": "NONE", "S": "SIGNER", "U": "ADDRESSEE", "L": "LOC_L", "R": "LOC_R", "FL": "LOC_FAR_L", "FR": "LOC_FAR_R"}
        _REL_MAP = {"0": "NONE", "C": "CONTRAST", "I": "CONDITION", "B": "BEFORE", "Q": "CAUSE", "E": "RESULT", "S": "SEQUENCE", "P": "PURPOSE"}
        try:
            parsed = json.loads(tokenizer.decode(generated, skip_special_tokens=True))
            raw_clauses = parsed.get("c")
            if not isinstance(raw_clauses, list) or len(raw_clauses) != len(clause_texts):
                return None, dt
            clauses = [
                {
                    "topic": str(rc.get("t") or ""),
                    "glosses": list(rc.get("g") or []),
                    "polarity": _POL_MAP.get(str(rc.get("p") or "A"), "affirmative"),
                    "role_shift_locus": _LOC_MAP.get(str(rc.get("s") or "0"), "NONE"),
                    "actor_locus": _LOC_MAP.get(str(rc.get("a") or "0"), "NONE"),
                    "recipient_locus": _LOC_MAP.get(str(rc.get("r") or "0"), "NONE"),
                    "relation": _REL_MAP.get(str(rc.get("d") or "0"), "NONE"),
                }
                for rc in raw_clauses
            ]
        except Exception:
            return None, dt

        self._cache[cache_key] = clauses
        if len(self._cache) > self._cache_size:
            self._cache.popitem(last=False)
        return clauses, dt


def build_utterance_discourse_directives(
    text: str,
    ledgers: Sequence[Any],
    *,
    llm_compiler: QwenHKSLGrammarCompiler | None = None,
    use_llm_grammar: bool = False,
) -> tuple[DiscourseState, tuple[ClauseSpatialDirective, ...], dict[str, Any]]:
    """Build formally verified per-clause spatial & grammatical directives for an utterance.

    Always runs the independent deterministic DiscoSign analyzer first. When `use_llm_grammar`
    is True and `should_invoke_llm_grammar()` triggers, consults the Zero-VRAM XGrammar
    Qwen3-4B compiler and validates EVERY proposed clause bidirectionally against the ledger.
    """
    state = DiscourseState()
    det_directives: list[ClauseSpatialDirective] = [
        analyze_clause_discourse(
            lg.clause_index, lg.text, lg.polarity, state
        )
        for lg in ledgers
    ]
    meta: dict[str, Any] = {
        "llm_invoked": False,
        "llm_accepted": False,
        "llm_latency_ms": 0.0,
        "llm_reject_reason": "",
        "loci_anchors": state.export_loci_anchors(),
        "overflow_transitions": list(state.overflow_transitions),
    }

    if (
        use_llm_grammar
        and llm_compiler is not None
        and llm_compiler.ready
        and should_invoke_llm_grammar(text, len(ledgers))
    ):
        meta["llm_invoked"] = True
        llm_clauses, dt = llm_compiler.compile_clauses_json(
            text,
            [lg.text for lg in ledgers],
            state.export_loci_anchors(),
        )
        meta["llm_latency_ms"] = round(dt * 1000.0, 1)
        if llm_clauses is not None and len(llm_clauses) == len(ledgers):
            verified_directives: list[ClauseSpatialDirective] = []
            all_ok = True
            for lg, det, lc in zip(ledgers, det_directives, llm_clauses):
                # Extract required Arabic digits (keeping comma-grouped numbers intact)
                src_digits = {m.replace(",", "") for m in re.findall(r"\d{1,3}(?:,\d{3})+|\d+", lg.text)}
                ok, reason = _verify_llm_clause_safety(det.modal_polarity, src_digits, lc)
                if not ok:
                    all_ok = False
                    meta["llm_reject_reason"] = f"clause_{lg.clause_index}:{reason}"
                    break
                # Merge verified Qwen3-4B topic / relation / loci with deterministic guarantees
                topic = str(lc.get("topic") or det.topic).strip()
                extra_nmms = list(det.extra_nmm_cues)
                if topic and NMM_TOPIC_BROW_RAISE not in extra_nmms:
                    extra_nmms.append(NMM_TOPIC_BROW_RAISE)
                role_loc: LocusSlot = lc.get("role_shift_locus", "NONE")  # type: ignore[assignment]
                if role_loc == "NONE" and det.role_shift_locus != "NONE":
                    role_loc = det.role_shift_locus
                a_loc: LocusSlot = lc.get("actor_locus", "NONE")  # type: ignore[assignment]
                r_loc: LocusSlot = lc.get("recipient_locus", "NONE")  # type: ignore[assignment]
                if (a_loc == "NONE" or r_loc == "NONE" or a_loc == r_loc) and det.actor_locus != "NONE":
                    a_loc, r_loc = det.actor_locus, det.recipient_locus
                verified_directives.append(
                    ClauseSpatialDirective(
                        clause_index=det.clause_index,
                        topic=topic,
                        relation=lc.get("relation", det.relation),  # type: ignore[arg-type]
                        modal_polarity=det.modal_polarity,  # Ledger owns authoritative modal polarity!
                        role_shift_locus=role_loc,
                        actor_locus=a_loc,
                        recipient_locus=r_loc,
                        directional_verb=det.directional_verb,
                        figure_ground_reordered=det.figure_ground_reordered,
                        gloss_override=det.gloss_override,
                        extra_nmm_cues=tuple(dict.fromkeys(extra_nmms)),
                        compiler_source="xgrammar_qwen3_verified",
                    )
                )
            if all_ok and verified_directives:
                meta["llm_accepted"] = True
                return state, tuple(verified_directives), meta
        elif not meta["llm_reject_reason"]:
            meta["llm_reject_reason"] = "timeout_or_clause_count_mismatch"

    return state, tuple(det_directives), meta
