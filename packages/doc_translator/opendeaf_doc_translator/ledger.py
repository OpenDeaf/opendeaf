# SPDX-License-Identifier: Apache-2.0
"""Independent SourceLedger extractor (Exact 6-Way Status6, Cap. 1 Section 10B, opendeaf.meaning.v1).

Extracts immutable source-side semantic obligations BEFORE any HKSL clause planning:
  - Exact 6-way ``Status6`` (``ASSERTED``, ``NEGATED``, ``NOT_YET``, ``PROHIBITED``,
    ``NOT_REQUIRED``, ``UNSPECIFIED``), aligned 1-to-1 with ``opendeaf.meaning.v1``.
  - False-negation guard: ``不斷進步``, ``無問題``, ``唔該晒`` -> ``ASSERTED``.
  - Double-negation resolution: ``唔係唔食藥`` -> ``ASSERTED`` (``double_negation_resolved=True``).
  - Exceptive ``除非`` / ``unless`` clause splitting without collapsing negation polarity.
  - Cantonese passive inversion fix: ``病人畀醫生轉介`` -> ``actor='醫生'``, ``recipient='病人'``.
  - Cap. 1 Section 10B bilingual ZH-EN discrepancy detection across paired blocks.
  - ``opendeaf.meaning.v1`` semantic reader bridge.
"""

from __future__ import annotations

import re
from typing import Any, Literal, Mapping, Sequence

from pydantic import BaseModel, ConfigDict, Field

from .numerals import QuantityObligationV2, extract_quantities
from .source_doc import CodePointSpan, DomainRisk, SourceBlock, SourceDocument

LEDGER_SCHEMA_VERSION = "opendeaf.source_ledger.v2"

Status6 = Literal[
    "ASSERTED",
    "NEGATED",
    "NOT_YET",
    "PROHIBITED",
    "NOT_REQUIRED",
    "UNSPECIFIED",
]

VALID_STATUS6: frozenset[str] = frozenset({
    "ASSERTED",
    "NEGATED",
    "NOT_YET",
    "PROHIBITED",
    "NOT_REQUIRED",
    "UNSPECIFIED",
})

# Non-negative Chinese/Cantonese idioms containing negation characters -> ALWAYS ASSERTED
FALSE_NEGATION_IDIOMS: tuple[str, ...] = (
    "不斷進步", "不斷", "不停", "不錯", "不少", "不妨", "不單止", "不止", "不僅", "不但", "不過",
    "唔該晒", "唔該曬", "唔該", "唔好意思", "唔緊要", "唔使客氣", "不用客氣", "不客氣",
    "無問題", "冇問題", "沒問題", "没问题", "無所謂", "無妨", "無疑", "無數", "無窮",
)

# Double negation patterns that resolve to ASSERTED (e.g., 唔係唔食藥 = "it's not that I don't take medicine")
_DOUBLE_NEG_RE = re.compile(
    r"(唔係唔|不是不|並非不|并非不|非不|無不|无不|不會不|不会不|唔會唔|唔係冇|不是沒有|不是没有|唔係未|不是未|"
    r"\bnot\s+un[a-z]+\b|\bcannot\s+not\b|\bnot\s+without\b)",
    re.IGNORECASE,
)

# A-not-A / polar / WH questions -> UNSPECIFIED (unless overridden by explicit negative statement)
_A_NOT_A_RE = re.compile(r"([\u4e00-\u9fff])(?:唔|不)\1|係咪|係唔係|有冇|有沒有|有没有|是不是")
_WH_RE = re.compile(
    r"點解|為什麼|为什么|點樣|怎樣|怎样|邊個|誰|谁|邊度|哪裡|哪里|幾時|何時|何时|幾點|幾多|多少|乜嘢|咩|什麼|甚麼|"
    r"\b(?:what|who|when|where|why|how\s+much|how\s+many)\b",
    re.IGNORECASE,
)
_POLAR_END_RE = re.compile(r"[?？]\s*$|(?:嗎|嘛|呢)\s*[?？]?\s*$")

# Exact Status6 lexical operator patterns (ordered by specificity)
_PROHIBITED_RE = re.compile(
    r"(嚴禁|严禁|禁止|切勿|切忌|不得|唔准|不准|唔可以|不可以|不可|唔好|不要|嚴格禁止|"
    r"\bmust\s+not\b|\bshall\s+not\b|\bprohibited\b|\bforbidden\b|\bdo\s+not\b|\bdon't\b|\bnot\s+permitted\b|\bnot\s+allowed\b)",
    re.IGNORECASE,
)
_NOT_REQUIRED_RE = re.compile(
    r"(唔使|唔需要|不需要|無須|无须|毋須|毋须|無需|无需|無需要|无需要|不用|不必|免卻|毋庸|"
    r"\bneed\s+not\b|\bno\s+need\b|\bnot\s+required\b|\bdo\s+not\s+need\b|\bdoes\s+not\s+need\b|\bdon't\s+need\b|\boptional\b)",
    re.IGNORECASE,
)
_NOT_YET_RE = re.compile(
    r"(仲未|還未|还未|還沒|还没|尚未|未曾|仍未|暫未|暂未|未(?=[\u4e00-\u9fff。！？!?，,\s]|$)|"
    r"\bnot\s+yet\b|\bhas\s+not\s+yet\b|\bhave\s+not\s+yet\b|\byet\s+to\b)",
    re.IGNORECASE,
)
_NEGATED_RE = re.compile(
    r"(唔係|不是|唔會|不會|不会|唔得|唔知|唔識|唔明|唔夠|唔舒服|唔開心|唔鍾意|沒有|没有|未有|冇|唔|不|無|无|非|"
    r"\bcannot\b|\bcan't\b|\bwon't\b|\bwill\s+not\b|\bdid\s+not\b|\bdidn't\b|\bdoes\s+not\b|\bdoesn't\b|"
    r"\bis\s+not\b|\bisn't\b|\bare\s+not\b|\baren't\b|\bhas\s+not\b|\bhave\s+not\b|\bnever\b|\bnot\b|\bno\b(?=\s+[a-z]))",
    re.IGNORECASE,
)

# High-stakes civic/medical/legal lexical cues
_HIGH_STAKES_RE = re.compile(
    r"毫克|mg|mcg|ml|過敏|手術|同意書|急症室|白車|救護車|流血|頭暈|心口痛|高燒|服藥|食藥|停藥|轉介|覆診|醫管局|醫院|"
    r"八號|烈風|暴風|黑雨|黑色暴雨|停課|停水|疏散|庇護中心|緊急|求助|999|1823|18222|"
    r"第\d+[A-Z]?條|Cap\.?\s*\d+|Section\s+\d+[A-Z]?|條例|法例|罰款|監禁|禁止|不得|嚴禁|切勿|prosecution|offence|penalty|allergy|dosage|emergency",
    re.IGNORECASE,
)

# Clause splitting punctuation & Cantonese/English exceptive ("除非"/"unless") / discourse linkers
_CLAUSE_PUNCT_RE = re.compile(r"[。！？!?；;，,\n]+")
_UNLESS_SPLIT_RE = re.compile(r"(?=除非|\bunless\b)", re.IGNORECASE)
_CLAUSE_LINKER_SPLIT_RE = re.compile(r"(?=(?:但係|但是|否則|否则|所以|因此|如果|只要|不過|點知))")

# Known role nouns for passive & directional verb extraction
_ROLE_NOUNS: tuple[str, ...] = (
    "行政長官", "特區政府", "醫院管理局", "天文台", "醫管局", "立法會", "特首", "政府", "警方", "警員",
    "市民大眾", "市民", "居民", "長者", "老人家", "病人", "患者", "醫生", "護士", "藥劑師",
    "老師", "學生", "校長", "警察", "消防員", "司機", "傳譯員", "職員", "申請人", "委員",
    "爸爸", "阿爸", "媽媽", "阿媽", "婆婆", "公公", "朋友", "同事", "老闆", "鄰居",
    "我哋", "我們", "你哋", "你們", "佢哋", "他們", "她們", "我", "你", "佢", "他", "她",
)
_ROLE_PATTERN = "|".join(re.escape(w) for w in sorted(_ROLE_NOUNS, key=len, reverse=True))

# Cantonese / Chinese Passive: Patient + (畀|俾|被|由) + Agent + TransitiveVerb
_PASSIVE_VERBS: tuple[str, ...] = (
    "轉介", "診斷", "治療", "檢查", "通知", "提醒", "安排", "照顧", "幫助", "幫", "救出",
    "起訴", "拘捕", "警告", "批評", "拒絕", "批准", "資助", "派發", "送院", "罵", "打",
)
_PASSIVE_RE = re.compile(
    rf"(?P<patient>{_ROLE_PATTERN})\s*(?:畀|俾|被|由)\s*(?P<agent>{_ROLE_PATTERN})\s*"
    rf"(?P<verb>{'|'.join(re.escape(v) for v in sorted(_PASSIVE_VERBS, key=len, reverse=True))})"
)

# Active directional / agreeing verbs (supports N directional arcs per clause!)
_DIRECTIONAL_VERBS: tuple[str, ...] = (
    "話俾", "交俾", "送俾", "寄俾", "借俾", "轉介", "告訴", "通知", "提醒", "幫助", "資助",
    "交給", "送給", "支持", "反對", "俾", "給", "幫", "問", "教", "等", "睇",
)
_ACTIVE_DIR_RE = re.compile(
    rf"(?P<actor>{_ROLE_PATTERN})[^，。！？；,;.!?]{{0,6}}?"
    rf"(?P<verb>{'|'.join(re.escape(v) for v in sorted(_DIRECTIONAL_VERBS, key=len, reverse=True))})"
    rf"[^，。！？；,;.!?]{{0,4}}?(?P<recipient>{_ROLE_PATTERN})"
)
_COORD_SHARED_SUBJ_DIR_RE = re.compile(
    rf"(?:又|再|並|并|亦|同時|同时|而且|並且|并且|同埋)\s*"
    rf"(?P<verb>{'|'.join(re.escape(v) for v in sorted(_DIRECTIONAL_VERBS, key=len, reverse=True))})"
    rf"[^，。！？；,;.!?]{{0,4}}?(?P<recipient>{_ROLE_PATTERN})"
)


class DirectionalEventCue(BaseModel):
    """One directional actor -> recipient verb event extracted from a source clause."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    actor_surface: str
    recipient_surface: str
    verb_surface: str
    span: CodePointSpan
    passive_inverted: bool = False


class ClauseObligation(BaseModel):
    """Immutable semantic obligation for a single source clause."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    clause_id: str
    block_id: str
    span: CodePointSpan
    text: str
    status: Status6
    negation_markers: tuple[str, ...] = ()
    double_negation_resolved: bool = False
    has_unless_clause: bool = False
    question_type: Literal["none", "polar", "wh"] = "none"
    relation_hint: str = "NONE"
    quantities: tuple[QuantityObligationV2, ...] = ()
    actor_surface: str | None = None
    recipient_surface: str | None = None
    verb_surface: str | None = None
    passive_inverted: bool = False
    directional_events: tuple[DirectionalEventCue, ...] = ()
    is_high_stakes: bool = False
    has_dispute: bool = False
    dispute_reasons: tuple[str, ...] = ()


class BilingualDiscrepancy(BaseModel):
    """Hong Kong Cap. 1 Section 10B bilingual authenticity conflict."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    zh_block_id: str
    en_block_id: str
    kind: Literal["status_mismatch", "quantity_mismatch", "currency_mismatch", "inequality_mismatch"]
    zh_summary: str
    en_summary: str
    statutory_basis: str = "Cap. 1 Section 10B"


class SourceLedger(BaseModel):
    """Canonical independent SourceLedger (`opendeaf.source_ledger.v2`)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: Literal["opendeaf.source_ledger.v2"] = LEDGER_SCHEMA_VERSION
    doc_id: str
    source_sha256: str
    domain: DomainRisk
    clauses: tuple[ClauseObligation, ...]
    quantities: tuple[QuantityObligationV2, ...] = ()
    bilingual_discrepancies: tuple[BilingualDiscrepancy, ...] = ()
    meaning_graph_issues: tuple[str, ...] = ()
    is_high_stakes: bool = False


def _mask_false_negation_idioms(text: str) -> str:
    """Replace non-negative idioms (不斷進步, 無問題, 唔該晒...) with neutral placeholders of equal length."""
    chars = list(text)
    for idiom in sorted(FALSE_NEGATION_IDIOMS, key=len, reverse=True):
        start = 0
        while True:
            idx = text.find(idiom, start)
            if idx < 0:
                break
            for k in range(idx, idx + len(idiom)):
                chars[k] = "　"
            start = idx + len(idiom)
    return "".join(chars)


def classify_clause_status6(
    clause_text: str,
) -> tuple[Status6, tuple[str, ...], bool, bool, Literal["none", "polar", "wh"]]:
    """Classify a single clause into exact 6-way ``Status6``.

    Returns ``(status, negation_markers, double_negation_resolved, has_unless, question_type)``.
    """
    t = clause_text.strip()
    if not t:
        return "UNSPECIFIED", (), False, False, "none"

    has_unless = bool(re.match(r"^(?:除非|\bunless\b)", t, re.IGNORECASE))

    # Mask false-negation idioms BEFORE searching for negation operators
    masked = _mask_false_negation_idioms(t)

    # Question detection
    question_type: Literal["none", "polar", "wh"] = "none"
    has_a_not_a = bool(_A_NOT_A_RE.search(masked))
    has_wh = bool(_WH_RE.search(masked))
    has_polar_end = bool(_POLAR_END_RE.search(t))
    if has_wh:
        question_type = "wh"
    elif has_a_not_a or has_polar_end:
        question_type = "polar"

    # Mask A-not-A question frames so "有冇" / "係咪" / "想唔想" are not misclassified as NEGATED
    masked_no_q = _A_NOT_A_RE.sub(lambda m: "　" * len(m.group(0)), masked)

    # Also mask inequality phrases ("不超過", "不少於", "no more than", "not exceeding", "not less than")
    # so numerical bounds do not masquerade as clausal negation unless another negation exists
    masked_no_ineq = re.sub(
        r"不超過|不超过|不少於|不少于|\bno\s+more\s+than\b|\bnot\s+exceeding\b|\bnot\s+less\s+than\b",
        lambda m: "　" * len(m.group(0)),
        masked_no_q,
        flags=re.IGNORECASE,
    )

    # 1. Double negation check (e.g. 唔係唔食藥 -> ASSERTED, NOT flattened to NEGATED!)
    m_dn = _DOUBLE_NEG_RE.search(masked_no_ineq)
    if m_dn:
        op = m_dn.group(1)
        return "ASSERTED", (op,), True, has_unless, question_type

    # 2. Pure "除非 ..." / "unless ..." protasis without internal prohibition/negation -> UNSPECIFIED condition
    if has_unless:
        body = re.sub(r"^(?:除非|\bunless\b)\s*", "", masked_no_ineq, flags=re.IGNORECASE)
        if not any(r.search(body) for r in (_PROHIBITED_RE, _NOT_REQUIRED_RE, _NOT_YET_RE, _NEGATED_RE)):
            return "UNSPECIFIED", (), False, True, question_type

    # 3. Exact modal/aspect separation: NOT_REQUIRED > PROHIBITED > NOT_YET > NEGATED
    # Check NOT_REQUIRED before PROHIBITED/NEGATED ("唔使", "不需要", "need not")
    m_nr = _NOT_REQUIRED_RE.search(masked_no_ineq)
    if m_nr:
        return "NOT_REQUIRED", (m_nr.group(1),), False, has_unless, question_type

    m_pr = _PROHIBITED_RE.search(masked_no_ineq)
    if m_pr:
        return "PROHIBITED", (m_pr.group(1),), False, has_unless, question_type

    m_ny = _NOT_YET_RE.search(masked_no_ineq)
    if m_ny:
        # Cantonese sentence-final "V未？" (e.g. "你食飯未？") is a polar question (UNSPECIFIED),
        # whereas "仲未。" / "仲未食" / "還未" / "尚未" / "not yet" is NOT_YET.
        if not (question_type == "polar" and re.search(r"(?<!仲)(?<!還)(?<!还)(?<!尚)未[呀啊呢啦]?[?？]\s*$", t)):
            return "NOT_YET", (m_ny.group(1),), False, has_unless, question_type

    # Pure polar / WH questions without negation stay UNSPECIFIED
    if question_type != "none" and not _NEGATED_RE.search(masked_no_ineq):
        return "UNSPECIFIED", (), False, has_unless, question_type

    m_neg = _NEGATED_RE.search(masked_no_ineq)
    if m_neg:
        return "NEGATED", (m_neg.group(1),), False, has_unless, question_type

    # Conditional protasis without assertion ("如果落雨") -> UNSPECIFIED if question/conditional?
    # Keep declarative conditional statements ASSERTED unless marked otherwise; questions -> UNSPECIFIED.
    return "ASSERTED", (), False, has_unless, question_type


def _detect_relation_hint(clause_text: str) -> str:
    t = clause_text.strip()
    if re.match(r"^(?:除非|\bunless\b)", t, re.IGNORECASE):
        return "UNLESS"
    if re.match(r"^(?:否則|否则|\botherwise\b)", t, re.IGNORECASE):
        return "CONDITION"
    if re.match(r"^(?:如果|只要|假如|假若|若果|萬一|\bif\b)", t, re.IGNORECASE):
        return "CONDITION"
    if re.match(r"^(?:但係|但是|不過|點知|然而|雖然|虽然|\bbut\b|\bhowever\b|\balthough\b)", t, re.IGNORECASE):
        return "CONTRAST"
    if re.match(r"^(?:因為|因为|由於|由于|\bbecause\b)", t, re.IGNORECASE):
        return "CAUSE"
    if re.match(r"^(?:所以|因此|於是|于是|\btherefore\b|\bso\b)", t, re.IGNORECASE):
        return "RESULT"
    if re.match(r"^(?:為了|为了|為咗|\bin\s+order\s+to\b)", t, re.IGNORECASE):
        return "PURPOSE"
    if re.match(r"^(?:以前|之前|尋日|琴日|昨天|\bbefore\b)", t, re.IGNORECASE):
        return "BEFORE"
    if re.match(r"^(?:之後|跟住|然後|然后|\bthen\b|\bafter\b)", t, re.IGNORECASE):
        return "SEQUENCE"
    return "NONE"


def _split_block_into_clause_spans(block: SourceBlock) -> list[tuple[int, int]]:
    """Split a block into non-empty clause sub-spans ``(local_lo, local_hi)`` with zero truncation."""
    text = block.text
    if not text.strip():
        return []
    if block.kind in ("heading", "caption"):
        return [(0, len(text))]

    # First split on sentence/clause punctuation (except decimal/abbreviation dots & commas inside digits!)
    cut_points: set[int] = {0, len(text)}
    for m in _CLAUSE_PUNCT_RE.finditer(text):
        # Do NOT split on commas inside numbers like HK$12,500 or 1,250,000.50!
        if m.group(0) == "," and m.start() > 0 and m.end() < len(text):
            if text[m.start() - 1].isdigit() and text[m.end()].isdigit():
                continue
        cut_points.add(m.start())
        cut_points.add(m.end())

    # Split before "除非" / "unless" even without preceding comma
    for m in _UNLESS_SPLIT_RE.finditer(text):
        if m.start() > 0:
            cut_points.add(m.start())

    # Split at major Cantonese clause linkers inside long unpunctuated utterances
    for m in _CLAUSE_LINKER_SPLIT_RE.finditer(text):
        if m.start() > 1:
            cut_points.add(m.start())

    # English sentence-ending periods (avoiding Cap. 1, s. 10B, decimals like 15.5)
    for m in re.finditer(r"(?<!\d)(?<!Cap)(?<!Sec)(?<!No)(?<!Mr)(?<!Dr)\.(?=\s+[A-Z]|\s*$)", text):
        cut_points.add(m.end())

    sorted_pts = sorted(cut_points)
    spans: list[tuple[int, int]] = []
    for a, b in zip(sorted_pts, sorted_pts[1:]):
        seg = text[a:b]
        # Skip pure punctuation separators, EXCEPT keep meaningful trailing punctuation attached?
        # Trim leading/trailing whitespace & pure punctuation runs
        stripped_l = seg.lstrip(" \t\r\n，,。！？!?；;")
        if not stripped_l:
            continue
        lo = a + (len(seg) - len(stripped_l))
        # Preserve trailing ? / ？ because it signals polar question!
        stripped_r = stripped_l.rstrip(" \t\r\n，,。！!;；")
        if not stripped_r:
            continue
        hi = lo + len(stripped_r)
        if hi > lo:
            spans.append((lo, hi))

    if not spans:
        return [(0, len(text))]
    return spans


def _extract_directional_events(
    clause_text: str,
    base_offset: int,
) -> tuple[DirectionalEventCue, ...]:
    """Extract passive (fixing Cantonese 畀/被 inversion!) and active directional verb events."""
    cues: list[DirectionalEventCue] = []
    occupied: list[tuple[int, int]] = []

    # 1. Cantonese / Chinese passive FIRST ("病人畀醫生轉介" -> actor="醫生", recipient="病人")
    for m in _PASSIVE_RE.finditer(clause_text):
        lo, hi = m.span()
        patient = m.group("patient")
        agent = m.group("agent")
        verb = m.group("verb")
        if agent != patient:
            occupied.append((lo, hi))
            cues.append(
                DirectionalEventCue(
                    actor_surface=agent,
                    recipient_surface=patient,
                    verb_surface=verb,
                    span=CodePointSpan(lo=base_offset + lo, hi=base_offset + hi),
                    passive_inverted=True,
                )
            )

    # 2. Active directional verbs (supports N verbs in one clause!)
    for m in _ACTIVE_DIR_RE.finditer(clause_text):
        lo, hi = m.span()
        if any(max(lo, s) < min(hi, e) for s, e in occupied):
            continue
        actor = m.group("actor")
        recipient = m.group("recipient")
        verb = m.group("verb")
        if actor != recipient:
            occupied.append((lo, hi))
            cues.append(
                DirectionalEventCue(
                    actor_surface=actor,
                    recipient_surface=recipient,
                    verb_surface=verb,
                    span=CodePointSpan(lo=base_offset + lo, hi=base_offset + hi),
                    passive_inverted=False,
                )
            )

    # 3. Coordinated shared-subject directional verbs (e.g. "醫生幫病人又通知護士")
    if cues:
        shared_actor = cues[0].actor_surface
        for m in _COORD_SHARED_SUBJ_DIR_RE.finditer(clause_text):
            lo, hi = m.span()
            if any(max(lo, s) < min(hi, e) for s, e in occupied):
                continue
            recipient = m.group("recipient")
            verb = m.group("verb")
            if shared_actor != recipient:
                occupied.append((lo, hi))
                cues.append(
                    DirectionalEventCue(
                        actor_surface=shared_actor,
                        recipient_surface=recipient,
                        verb_surface=verb,
                        span=CodePointSpan(lo=base_offset + lo, hi=base_offset + hi),
                        passive_inverted=False,
                    )
                )

    cues.sort(key=lambda c: c.span.lo)
    return tuple(cues)


def _check_bilingual_section_10b(
    doc: SourceDocument,
    clauses_by_block: Mapping[str, Sequence[ClauseObligation]],
) -> tuple[BilingualDiscrepancy, ...]:
    """Check Cap. 1 Section 10B bilingual equivalence across linked ZH/EN block pairs."""
    discrepancies: list[BilingualDiscrepancy] = []
    seen_pairs: set[frozenset[str]] = set()

    for blk in doc.blocks:
        if blk.bilingual_pair_block_id is None:
            continue
        pair_key = frozenset((blk.block_id, blk.bilingual_pair_block_id))
        if pair_key in seen_pairs:
            continue
        seen_pairs.add(pair_key)

        other = doc.block_by_id(blk.bilingual_pair_block_id)
        if other is None:
            continue

        # Identify ZH vs EN side
        if blk.language.startswith(("yue", "zh")):
            zh_blk, en_blk = blk, other
        else:
            zh_blk, en_blk = other, blk

        zh_clauses = clauses_by_block.get(zh_blk.block_id, ())
        en_clauses = clauses_by_block.get(en_blk.block_id, ())

        zh_statuses = [c.status for c in zh_clauses]
        en_statuses = [c.status for c in en_clauses]
        if zh_statuses and en_statuses and set(zh_statuses) != set(en_statuses):
            discrepancies.append(
                BilingualDiscrepancy(
                    zh_block_id=zh_blk.block_id,
                    en_block_id=en_blk.block_id,
                    kind="status_mismatch",
                    zh_summary=f"ZH status={zh_statuses} ({zh_blk.text[:80]})",
                    en_summary=f"EN status={en_statuses} ({en_blk.text[:80]})",
                )
            )

        zh_qs = [q for c in zh_clauses for q in c.quantities if q.value is not None]
        en_qs = [q for c in en_clauses for q in c.quantities if q.value is not None]
        if zh_qs or en_qs:
            # Compare currencies first
            zh_currs = sorted({q.unit_canonical for q in zh_qs if q.kind == "currency" and q.unit_canonical})
            en_currs = sorted({q.unit_canonical for q in en_qs if q.kind == "currency" and q.unit_canonical})
            if zh_currs != en_currs:
                discrepancies.append(
                    BilingualDiscrepancy(
                        zh_block_id=zh_blk.block_id,
                        en_block_id=en_blk.block_id,
                        kind="currency_mismatch",
                        zh_summary=f"ZH currencies={zh_currs}",
                        en_summary=f"EN currencies={en_currs}",
                    )
                )
            # Compare exact scalar/range rational values
            zh_vals = sorted((q.value, q.range_hi) for q in zh_qs)
            en_vals = sorted((q.value, q.range_hi) for q in en_qs)
            if zh_vals != en_vals:
                discrepancies.append(
                    BilingualDiscrepancy(
                        zh_block_id=zh_blk.block_id,
                        en_block_id=en_blk.block_id,
                        kind="quantity_mismatch",
                        zh_summary=f"ZH quantities={[(str(a), str(b)) for a, b in zh_vals]}",
                        en_summary=f"EN quantities={[(str(a), str(b)) for a, b in en_vals]}",
                    )
                )
            # Compare inequalities
            zh_ineqs = sorted(q.inequality for q in zh_qs)
            en_ineqs = sorted(q.inequality for q in en_qs)
            if zh_ineqs != en_ineqs:
                discrepancies.append(
                    BilingualDiscrepancy(
                        zh_block_id=zh_blk.block_id,
                        en_block_id=en_blk.block_id,
                        kind="inequality_mismatch",
                        zh_summary=f"ZH inequalities={zh_ineqs}",
                        en_summary=f"EN inequalities={en_ineqs}",
                    )
                )

    return tuple(discrepancies)


def _validate_meaning_v1(meaning_graph: Mapping[str, Any], canonical_text: str) -> None:
    if meaning_graph.get("schema") != "opendeaf.meaning.v1":
        raise ValueError(f"Expected opendeaf.meaning.v1 schema, got {meaning_graph.get('schema')!r}")
    src = meaning_graph.get("source")
    if not isinstance(src, Mapping) or src.get("text") != canonical_text:
        raise ValueError("opendeaf.meaning.v1 source.text must exactly match SourceDocument.canonical_text")
    # Try delegating to opendeaf_semantics.graph.validate if installed on pythonpath
    try:
        from opendeaf_semantics.graph import validate as validate_meaning_graph  # type: ignore[import-not-found]

        validate_meaning_graph(dict(meaning_graph))
    except ImportError:
        pass


def merge_meaning_v1_graph(
    ledger: SourceLedger,
    meaning_graph: Mapping[str, Any],
    canonical_text: str,
) -> SourceLedger:
    """Bridge an ``opendeaf.meaning.v1`` graph into a ``SourceLedger`` without dropping disputes."""
    _validate_meaning_v1(meaning_graph, canonical_text)

    mentions = {m["id"]: m["anchor"] for m in meaning_graph.get("mentions", ())}
    events = list(meaning_graph.get("events", ()))
    raw_issues = list(meaning_graph.get("issues", ()))
    issue_tags = tuple(
        f"{iss['kind']}:{','.join(iss.get('nodes', ()))}" if iss.get("nodes") else str(iss["kind"])
        for iss in raw_issues
    )

    updated_clauses: list[ClauseObligation] = []
    for clause in ledger.clauses:
        overlapping_events = [
            ev
            for ev in events
            if max(clause.span.lo, ev["predicate"]["start"]) < min(clause.span.hi, ev["predicate"]["end"])
        ]
        if not overlapping_events:
            updated_clauses.append(clause)
            continue

        new_status = clause.status
        new_actor = clause.actor_surface
        new_recipient = clause.recipient_surface
        disputes = list(clause.dispute_reasons)
        has_dispute = clause.has_dispute

        for ev in overlapping_events:
            interp = ev.get("interpretation")
            if interp is None:
                has_dispute = True
                disputes.append(f"meaning_v1_conflicting_status:{ev['id']}")
            else:
                ev_status = interp.get("status")
                if ev_status in VALID_STATUS6:
                    if ev_status != clause.status and clause.status != "ASSERTED":
                        has_dispute = True
                        disputes.append(f"ledger_vs_meaning_v1_status:{clause.status}!={ev_status}")
                    new_status = ev_status  # type: ignore[assignment]

            binding = ev.get("binding")
            if binding in ("unresolved", "disputed"):
                has_dispute = True
                disputes.append(f"meaning_v1_binding_{binding}:{ev['id']}")
            elif binding == "bound":
                a_id = ev.get("actor")
                r_id = ev.get("recipient")
                if a_id in mentions:
                    new_actor = mentions[a_id]["text"]
                if r_id in mentions:
                    new_recipient = mentions[r_id]["text"]

        updated_clauses.append(
            clause.model_copy(
                update={
                    "status": new_status,
                    "actor_surface": new_actor,
                    "recipient_surface": new_recipient,
                    "has_dispute": has_dispute,
                    "dispute_reasons": tuple(dict.fromkeys(disputes)),
                }
            )
        )

    return ledger.model_copy(
        update={
            "clauses": tuple(updated_clauses),
            "meaning_graph_issues": tuple(dict.fromkeys([*ledger.meaning_graph_issues, *issue_tags])),
        }
    )


def extract_source_ledger(
    doc: SourceDocument,
    *,
    meaning_graph: Mapping[str, Any] | None = None,
) -> SourceLedger:
    """Extract an independent, deterministic ``SourceLedger`` from ``SourceDocument``."""
    clauses: list[ClauseObligation] = []
    all_quantities: list[QuantityObligationV2] = []
    clauses_by_block: dict[str, list[ClauseObligation]] = {}
    clause_seq = 0
    doc_high_stakes = doc.domain in ("civic_gov", "medical", "legal")

    for blk in doc.blocks:
        if blk.kind == "table":
            # Table cells become structured clause obligations so ZERO table data is truncated
            for cell in blk.cells:
                if cell.is_header:
                    continue
                clause_seq += 1
                qs = extract_quantities(cell.text, base_offset=cell.span.lo)
                status, neg_ops, dn_res, has_unless, q_type = classify_clause_status6(cell.text)
                dir_events = _extract_directional_events(cell.text, base_offset=cell.span.lo)
                c_hs = doc_high_stakes or bool(_HIGH_STAKES_RE.search(cell.text))
                if c_hs:
                    doc_high_stakes = True
                ob = ClauseObligation(
                    clause_id=f"c_{clause_seq}",
                    block_id=blk.block_id,
                    span=cell.span,
                    text=cell.text,
                    status=status,
                    negation_markers=neg_ops,
                    double_negation_resolved=dn_res,
                    has_unless_clause=has_unless,
                    question_type=q_type,
                    relation_hint="TABLE_CELL",
                    quantities=qs,
                    actor_surface=dir_events[0].actor_surface if dir_events else None,
                    recipient_surface=dir_events[0].recipient_surface if dir_events else None,
                    verb_surface=dir_events[0].verb_surface if dir_events else None,
                    passive_inverted=dir_events[0].passive_inverted if dir_events else False,
                    directional_events=dir_events,
                    is_high_stakes=c_hs,
                )
                clauses.append(ob)
                clauses_by_block.setdefault(blk.block_id, []).append(ob)
                all_quantities.extend(qs)
            # If a table had ONLY header cells, still emit one clause for coverage
            if blk.block_id not in clauses_by_block and blk.cells:
                cell = blk.cells[0]
                clause_seq += 1
                ob = ClauseObligation(
                    clause_id=f"c_{clause_seq}",
                    block_id=blk.block_id,
                    span=blk.span,
                    text=blk.text,
                    status="ASSERTED",
                    relation_hint="TABLE_CELL",
                    is_high_stakes=doc_high_stakes,
                )
                clauses.append(ob)
                clauses_by_block.setdefault(blk.block_id, []).append(ob)
            continue

        sub_spans = _split_block_into_clause_spans(blk)
        for local_lo, local_hi in sub_spans:
            clause_seq += 1
            abs_lo = blk.span.lo + local_lo
            abs_hi = blk.span.lo + local_hi
            c_text = doc.canonical_text[abs_lo:abs_hi]
            qs = extract_quantities(c_text, base_offset=abs_lo)
            status, neg_ops, dn_res, has_unless, q_type = classify_clause_status6(c_text)
            rel_hint = "FOOTNOTE" if blk.kind == "footnote" else _detect_relation_hint(c_text)
            dir_events = _extract_directional_events(c_text, base_offset=abs_lo)
            c_hs = doc_high_stakes or bool(_HIGH_STAKES_RE.search(c_text))
            if c_hs:
                doc_high_stakes = True

            ob = ClauseObligation(
                clause_id=f"c_{clause_seq}",
                block_id=blk.block_id,
                span=CodePointSpan(lo=abs_lo, hi=abs_hi),
                text=c_text,
                status=status,
                negation_markers=neg_ops,
                double_negation_resolved=dn_res,
                has_unless_clause=has_unless,
                question_type=q_type,
                relation_hint=rel_hint,
                quantities=qs,
                actor_surface=dir_events[0].actor_surface if dir_events else None,
                recipient_surface=dir_events[0].recipient_surface if dir_events else None,
                verb_surface=dir_events[0].verb_surface if dir_events else None,
                passive_inverted=dir_events[0].passive_inverted if dir_events else False,
                directional_events=dir_events,
                is_high_stakes=c_hs,
            )
            clauses.append(ob)
            clauses_by_block.setdefault(blk.block_id, []).append(ob)
            all_quantities.extend(qs)

    discrepancies = _check_bilingual_section_10b(doc, clauses_by_block)

    ledger = SourceLedger(
        doc_id=doc.doc_id,
        source_sha256=doc.sha256,
        domain=doc.domain,
        clauses=tuple(clauses),
        quantities=tuple(all_quantities),
        bilingual_discrepancies=discrepancies,
        is_high_stakes=doc_high_stakes or bool(discrepancies),
    )
    if meaning_graph is not None:
        ledger = merge_meaning_v1_graph(ledger, meaning_graph, doc.canonical_text)
    return ledger


__all__ = [
    "BilingualDiscrepancy",
    "ClauseObligation",
    "DirectionalEventCue",
    "FALSE_NEGATION_IDIOMS",
    "LEDGER_SCHEMA_VERSION",
    "SourceLedger",
    "Status6",
    "VALID_STATUS6",
    "classify_clause_status6",
    "extract_source_ledger",
    "merge_meaning_v1_graph",
]
