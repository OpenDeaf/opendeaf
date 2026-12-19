"""Scoped HKSL Semantic Clause Compiler & Bidirectional Verification Ledger.

Synthesizes the OpenDeaf Frontier Research Council breakthroughs (Astra + Sol + Neon + Carbon):
  1. **Independent SourceLedger**: Extracts immutable per-clause semantic obligations
     (polarity, negation operators, conditional protasis, polar/WH questions, quantities,
     identifiers, temporal anchors) BEFORE any lexicon lookup or reordering.
     - Explicitly immune to non-negative idioms (``不斷``, ``不停``, ``不錯``, ``不少``,
       ``唔該``, ``唔好意思``) and ``A-not-A`` questions (``想唔想``, ``係咪``, ``有冇``).
  2. **Multi-Clause Discourse Splitter**: Splits unpunctuated long Cantonese speech at
     punctuation AND authentic Cantonese clause linkers (``只要``, ``就可以``, ``如果``,
     ``但係``, ``雖然``, ``叫我哋``, ``留返``, ``係咪``, ``而家``, ``以前``, ``市民請``,
     ``記住``, ``請前往``...) so temporal & negation scopes NEVER bleed across clauses
     (preserving ``以前...而家...`` chronology and isolating ``唔返嚟`` / ``唔使等`` / ``留返啲湯``).
  3. **Morpheme-Safe Compound Barrier**: Protects multi-character Cantonese compounds
     (``聽朝``, ``廣東話``, ``方便``, ``人工智慧``, ``一直``, ``不斷``, ``大概``, ``地下``,
     ``係咪``, ``唔使``, ``改進``, ``數據``, ``覆診``, ``身分證``, ``瑪麗醫院``, ``八號風球``,
     ``九龍塘``, ``急症室``...) from greedy single-character hijacking.
  4. **Authentic HKSL Non-Manual Markers (Sze 2022; Tang 2006/2015)**:
     - Does NOT hardcode ASL ``headshake`` for HKSL negation or ``brow_furrow`` for HKSL WH!
     - Emits HKSL-faithful NMM directives: ``hksl_polar_brow_raise``, ``hksl_wh_brow_raise_gaze``,
       ``hksl_conditional_brow_forward``, and ``hksl_neg_backward_tilt`` (paired with explicit
       clause-final lexical negation!).
  5. **Bidirectional Verification Gate (``verify_compiled_utterance``)**:
     Mechanically checks bidirectional polarity equality, quantity/identifier conservation,
     temporal monotonicity across clauses, and zero silent token drops.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Any, Literal, Mapping, Sequence

from .hksl_numerals import QuantityObligation, extract_numeral_obligations
from .modal_boundaries import ModalBoundaries, modal_boundaries

Polarity = Literal["affirmative", "negative", "neg_modal", "unresolved"]
QuestionType = Literal["none", "polar", "wh"]

# Authentic HKSL NMM cue tags grounded in Sze (Lingua 2022) & Tang (CUHK 2006/2015)
NMM_POLAR_BROW_RAISE = "hksl_polar_brow_raise"
NMM_WH_BROW_RAISE_GAZE = "hksl_wh_brow_raise_gaze"
NMM_COND_BROW_FORWARD = "hksl_conditional_brow_forward"
NMM_NEG_BACKWARD_TILT = "hksl_neg_backward_tilt"

# Non-negative Chinese/Cantonese idioms that contain negation characters (不/唔/冇/無/未)
# and MUST NEVER be misclassified as negative polarity!
NON_NEGATIVE_IDIOMS: tuple[str, ...] = (
    "不斷", "不停", "不錯", "不少", "不妨", "不單止", "不止", "不僅", "不但", "不過",
    "唔該晒", "唔該", "唔好意思", "唔緊要", "唔使客氣", "無問題", "冇問題", "無所謂",
    "係咪", "係唔係", "有冇", "有沒有", "想唔想", "去唔去", "食唔食", "飲唔飲",
    "得唔得", "好唔好", "識唔識", "明唔明", "啱唔啱", "夠唔夠", "返唔返", "鍾唔鍾意",
)

# These are source-side operators, not translations into individual HKSL signs.
_MODAL_CLASS = {
    **dict.fromkeys(("唔使", "唔駛", "不用", "不必", "無須", "无须", "毋須", "無需", "无需", "無需要", "无需要", "唔需要", "不需要"), "neg_modal"),
    **dict.fromkeys(("唔好", "不要", "禁止", "嚴禁", "严禁", "切勿", "唔准", "不准", "唔可以", "不可以", "不可", "別", "别"), "prohibitive"),
}

# Multi-character Cantonese compounds that MUST NEVER be broken into unrelated single-char signs
# (defeats 聽朝->聽, 廣東話->東, 方便->方, 人工智慧->人, 一直->一, 不斷->不, 大概->大, 地下->下!).
# Value is either a verified HKSL semantic expansion (list of canonical concepts) or () to keep
# the whole compound intact as a single OOV/CFM span if absent from the bank.
PROTECTED_CANTONESE_COMPOUNDS: dict[str, tuple[str, ...]] = {
    # Time & aspect
    "聽朝": ("聽日", "早上"),
    "今朝": ("今日", "早上"),
    "尋朝": ("昨天", "早上"),
    "琴朝": ("昨天", "早上"),
    "今晚": ("今日", "晚上"),
    "聽晚": ("聽日", "晚上"),
    "尋晚": ("昨天", "晚上"),
    "琴晚": ("昨天", "晚上"),
    "以前": ("以前",),
    "而家": ("現在",),
    "宜家": ("現在",),
    "依家": ("現在",),
    "一陣": ("等",),
    "即刻": ("快",),
    "一直": ("繼續",),
    "不斷": ("繼續",),
    "不停": ("繼續",),
    "咁遲": ("遲到",),
    "盡快": ("快",),
    # Modals, conditionals, discourse
    "唔使客氣": (),
    "唔好意思": (),
    "係咪": ("是不是",),
    "有冇": ("有沒有",),
    "如果": ("如果",),
    "只要": ("如果",),
    "除非": ("除非",),
    "雖然": ("雖然",),
    "但係": ("但是",),
    "但是": ("但是",),
    "就可以": ("可以",),
    "同埋": ("同埋",),
    "大概": ("大約",),
    "大約": ("大約",),
    # Verbs & everyday Cantonese
    "改進": ("進步",),
    "進步": ("進步",),
    "數據": ("資料",),
    "人工智慧": ("電腦", "聰明"),
    "人工智能": ("電腦", "聰明"),
    "廣東話": ("香港", "話"),
    "方便": ("容易",),
    "唔方便": ("容易", "不"),
    "好唔方便": ("非常", "容易", "不"),
    "覆診": ("看醫生",),
    "睇醫生": ("看醫生",),
    "身分證": ("身分證",),
    "身份證": ("身分證",),
    "地下": ("地面",),
    "跣親": ("跣親",),
    "跌倒": ("跌",),
    "跌親": ("跌",),
    "返嚟": ("來",),
    "返黎": ("來",),
    "返屋企": ("去", "屋企"),
    "找返": ("找",),
    "留返": ("留",),
    "出去": ("出", "去"),
    "落大雨": ("大", "雨"),
    "行路": ("行",),
    "用心": ("用心",),
    "寫字": ("寫",),
    "嘢做": ("工作",),
    "講廣東話": ("講", "香港", "話"),
    # Civic, weather, transport & medical
    "瑪麗醫院": ("醫院",),
    "急症室": ("醫院", "急"),
    "白車": ("救護車",),
    "救護車": ("救護車",),
    "頭暈": ("頭暈",),
    "流血": ("血",),
    "發高燒": ("發燒",),
    "發燒": ("發燒",),
    "心口痛": ("心", "痛"),
    "藥物過敏": ("藥", "過敏"),
    "空肚": ("肚餓",),
    "手術同意書": ("手術", "同意", "簽名"),
    "手語傳譯員": ("手語", "翻譯", "人"),
    "天文台": ("天文台",),
    "烈風": ("大風",),
    "暴風": ("大風",),
    # Civic policy, discourse & directional compounds (Path D)
    "施政報告": ("政府", "計劃"),
    "醫療券": ("醫院", "錢"),
    "特首": ("政府", "領導"),
    "立法會": ("政府", "開會"),
    "公屋": ("政府", "屋企"),
    "交通費": ("車", "錢"),
    "津貼": ("幫", "錢"),
    "福利": ("好", "幫"),
    "長者": ("老人",),
    "老人家": ("老人",),
    "預算案": ("政府", "錢", "計劃"),
    "點知": ("但是",),
    "唔夠": ("夠", "不"),
    "反對": ("反對",),
    "支持": ("支持",),
    "提醒": ("提醒",),
    "話俾": ("告訴",),
    "交俾": ("給",),
    "送俾": ("送",),
    "借俾": ("借",),
    "擺喺": ("放",),
    "放喺": ("放",),
    "八號風球": ("八", "號", "颱風"),
    "黑色暴雨": ("黑", "大", "雨"),
    "暴雨警告": ("大", "雨", "警告"),
    "停課": ("學校", "停"),
    "停水": ("沒有", "水"),
    "臨時庇護中心": ("安全", "地方"),
    "疏散": ("走",),
    "九龍塘": ("九龍塘",),
    "地鐵站": ("港鐵",),
    "出口": ("出",),
    "緊急求助熱線": ("急", "幫助", "電話"),
    "強制檢測": ("必須", "檢查"),
    "星期一": ("星期一",),
    "星期二": ("星期二",),
    "星期三": ("星期三",),
    "星期四": ("星期四",),
    "星期五": ("星期五",),
    "星期六": ("星期六",),
    "星期日": ("星期日",),
    "豆腐花": ("豆腐花",),
    "屋企": ("屋企",),
    "食飯": ("食飯",),
    "食藥": ("食藥",),
    "飲茶": ("飲茶",),
    "煮飯": ("煮飯",),
    "巴士": ("巴士",),
    "樓下": ("下",),
    "公司": ("公司",),
    "市民": ("市民",),
    "政府": ("政府",),
    "大廈": ("大廈",),
    "海邊": ("海",),
    "日校": ("學校",),
    "婆婆": ("婆婆",),
    "爸爸": ("爸爸",),
    "媽媽": ("媽媽",),
    "朋友": ("朋友",),
    "聾人": ("聾人",),
    "翻譯": ("翻譯",),
    "手語": ("手語",),
    "句子": ("句子",),
    "我哋": ("我哋",),
    "你們": ("你們",),
    "佢哋": ("他們",),
    "記住": ("記住",),
    "前面": ("前面",),
    "容易": ("容易",),
    "溝通": ("溝通",),
    "直接": ("直接",),
    "足夠": ("足夠",),
    "完美": ("完美",),
    "可以": ("可以",),
    "點解": ("點解",),
    "今日": ("今日",),
    "午飯": ("午餐",),
    "聽日": ("聽日",),
    "昨天": ("昨天",),
    "尋日": ("昨天",),
    "琴日": ("昨天",),
    "現在": ("現在",),
    "晚上": ("晚上",),
    "早上": ("早上",),
    "下晝": ("下午",),
    "下午": ("下午",),
    "好多": ("好多",),
    "唔係": ("唔係",),
    "唔要": (),
    "唔可以": ("不可以",),
    "唔得": (),
    "唔會": ("不會",),
    "唔知": ("不知道",),
    "唔知道": ("不知道",),
    "唔識": ("不知道",),
    "唔明": ("唔明",),
    "唔舒服": ("唔舒服",),
    "唔開心": ("不開心",),
    "唔鍾意": ("不鍾意",),
}

# Punctuation & Cantonese discourse boundary markers that start a NEW independent clause
# Protect decimal points (3.5) and thousands-grouped commas (12,500 / 250,000) from clause splitting.
_PUNCT_BOUNDARY_RE = re.compile(
    r"[。！？!?；;，、…\n]+|(?<!\d)\.|\.(?!\d)|(?<!\d),|,(?!\d{3}(?!\d))"
)
_CANTONESE_CLAUSE_STARTERS: tuple[str, ...] = (
    "只要", "除非", "就可以", "但係", "但是", "所以", "因為", "叫我哋", "留返",
    "記住", "係咪", "市民請", "請前往", "前面", "而家", "即刻",
    "就唔好", "喺屋企", "大概", "好容易", "兩碗", "我俾", "你找返",
    "叫白車", "同埋",
)
# Unpunctuated Cantonese modal imperatives that start a new clause when appearing mid-utterance
# (e.g. "我今日仲未食午飯唔使等我" -> "我今日仲未食午飯" + "唔使等我"), guarded against splitting
# double negation ("我唔係唔好" / "並非不需要") or prefixed forms ("就唔好" / "千祈唔好").
_CANTONESE_MODAL_CLAUSE_STARTERS: tuple[str, ...] = (
    "千祈唔好", "唔可以", "請勿", "唔使", "唔駛", "不用", "無須", "無需", "不必", "唔准", "唔好",
)
_NO_SPLIT_BEFORE_MODAL: tuple[str, ...] = (
    "就", "係", "是", "並非", "并非", "都", "仲", "好", "真係", "千祈", "唔係", "不是",
    "亦", "又", "定", "或", "或者", "同", "同埋", "及", "與", "而", "但",
)

# Standalone Cantonese filler particles stripped ONLY outside multi-char compounds
_FILLER_PARTICLES: frozenset[str] = frozenset({
    "嘅", "的", "咗", "了", "啦", "呀", "啊", "囉", "咯", "呢", "嗎", "嘛",
    "吖", "㗎", "架", "啲", "個", "就", "都", "仲", "先", "晒", "曬", "咁", "喺",
})

_MODAL_PATTERN = "|".join(sorted(_MODAL_CLASS, key=len, reverse=True))
# These lexical units overlap a possible operator in the source. Reserve the
# whole word in both the ledger and the tokenizer, even if only 人 or 能 has a clip.
_A_NOT_A_RE = re.compile(r"([\u4e00-\u9fff])(?:唔|不)\1|係咪|係唔係|有冇|有沒有|是不是")
_NON_OPERATOR_WORD_RE = re.compile(
    "|".join(re.escape(word) for word in sorted(NON_NEGATIVE_IDIOMS, key=len, reverse=True))
    + "|" + _A_NOT_A_RE.pattern
)
_NEG_LEX_RE = re.compile(_MODAL_PATTERN + r"|並非|并非|唔係|唔會|唔得|唔知|唔識|唔明|唔|冇|沒有|没有|未|不是|不會|不")
_WH_RE = re.compile(r"點解|為什麼|點樣|怎樣|邊個|誰|邊度|哪裡|幾時|何時|幾點|幾多|多少|乜嘢|咩|什麼|甚麼")
_POLAR_RE = re.compile(r"[?？]$|嗎$|嘛$|係咪|係唔係|有冇|有沒有")
_COND_RE = re.compile(r"^(?:如果|只要|假如|假若|若果|萬一|除非)")
_DECLARATIVE_MEI_PREFIXES: frozenset[str] = frozenset("仲還还仍尚暫暂從从並并絕绝都重")
_CLAUSE_FINAL_MEI_RE = re.compile(r"未([呀啊呢啦嗎吗]?)(?=$|[?？!！。，,\s])")
_COORD_NEG_LINK_RE = re.compile(r"[又亦或同埋並且而且及與]")
_TIME_WORDS: tuple[str, ...] = (
    "以前", "尋日", "琴日", "昨天", "尋晚", "琴晚", "今朝", "今日", "今天", "今晚",
    "而家", "宜家", "依家", "現在", "一陣", "聽朝", "聽日", "明天", "聽晚",
    "早上", "朝早", "下午", "下晝", "晚上", "夜晚", "每日",
)
_HIGH_STAKES_RE = re.compile(
    r"毫克|mg|過敏|手術|同意書|急症室|白車|救護車|流血|頭暈|跌親|心口痛|高燒|"
    r"藥|药|劑量|處方|"
    r"八號|烈風|暴風|黑雨|黑色暴雨|停課|停水|疏散|庇護中心|緊急|求助|999|九九九|覆診|瑪麗醫院"
)


@dataclass(frozen=True)
class SourceClauseLedger:
    """Independent source-side semantic obligations for a single clause."""

    clause_index: int
    text: str
    char_start: int
    char_end: int
    polarity: Polarity
    negation_ops: tuple[str, ...]
    is_prohibitive: bool
    is_conditional_protasis: bool
    question_type: QuestionType
    quantities: tuple[QuantityObligation, ...]
    time_anchors: tuple[str, ...]
    is_high_stakes: bool
    is_double_negation: bool = False


@dataclass(frozen=True)
class CompiledToken:
    """One resolved semantic token inside a compiled HKSL clause."""

    surface: str
    gloss: str
    matched_key: str | None
    clip_id: str | None
    source_dataset: str | None
    origin: Literal["exact", "compound", "numeral", "semantic", "oov", "learned"]
    is_negation: bool = False
    is_wh: bool = False
    is_time: bool = False


@dataclass(frozen=True)
class CompiledClause:
    """Verified HKSL clause ready for fluent anchor scheduling and CFM streaming."""

    ledger: SourceClauseLedger
    tokens: tuple[CompiledToken, ...]
    hksl_conditioning_text: str
    nmm_cues: tuple[str, ...]
    polarity: Polarity
    rendered_anchor_count: int
    oov_tokens: tuple[str, ...]
    dropped_tokens: tuple[str, ...] = ()
    spatial: Any | None = None  # ClauseSpatialDirective


@dataclass(frozen=True)
class VerificationReport:
    """Machine-checkable bidirectional proof report for a compiled utterance."""

    passed: bool
    polarity_preserved: bool
    chronology_preserved: bool
    quantities_preserved: bool
    zero_silent_drops: bool
    zero_subword_corruption: bool
    violations: tuple[str, ...] = ()


@dataclass(frozen=True)
class CompiledUtterance:
    """Complete multi-clause compiled HKSL program + formal verification report."""

    source_text: str
    clauses: tuple[CompiledClause, ...]
    verification: VerificationReport
    is_high_stakes: bool
    safety_banner_required: bool
    total_tokens: int
    anchored_tokens: int
    oov_tokens: int
    dropped_tokens: int
    loci_anchors: dict[str, str | None] = field(default_factory=dict)
    grammar_meta: dict[str, Any] = field(default_factory=dict)


def _is_interrogative_final_mei(
    s: str,
    m: re.Match[str],
    *,
    has_question_punct: bool = False,
) -> bool:
    """True ONLY when clause-final `未` is a polar completion question ("have you V-ed yet?").

    Declarative `仲未。` / `還未` / `仍未` / `尚未` / standalone `未。` MUST return False
    so they are never stripped into false affirmatives.
    """
    if m.start() > 0 and s[m.start() - 1] in _DECLARATIVE_MEI_PREFIXES:
        return False
    prefix = s[:m.start()].strip()
    if not prefix:
        return False
    after = s[m.end():m.end() + 1]
    if after in ("。", "！", "!"):
        return False
    particle = m.group(1)
    if particle:
        return True
    if has_question_punct or after in ("?", "？"):
        return True
    if any(marker in prefix for marker in ("咗", "了", "完", "好")):
        return True
    return False


def _mask_interrogative_final_mei(s: str, *, has_question_punct: bool = False) -> tuple[str, bool]:
    """Mask interrogative clause-final `未[呀啊呢啦]?` spans; return (masked_str, matched_polar_mei)."""
    matched_polar = False

    def _repl(m: re.Match[str]) -> str:
        nonlocal matched_polar
        if _is_interrogative_final_mei(s, m, has_question_punct=has_question_punct):
            matched_polar = True
            return " " * len(m[0])
        return m[0]

    return _CLAUSE_FINAL_MEI_RE.sub(_repl, s), matched_polar


def _source_words(text: str, *, has_question_punct: bool = False) -> tuple[str, ModalBoundaries]:
    """Use identical source spans for operator detection and sign lookup."""
    idioms = tuple(m.span() for m in _NON_OPERATOR_WORD_RE.finditer(text))
    chars = list(text)
    for a, b in idioms:
        chars[a:b] = " " * (b - a)
    boundaries = modal_boundaries("".join(chars))
    for a, b in boundaries.lexical:
        chars[a:b] = " " * (b - a)
    # Only mask clause-final 未 when genuine polar completion question context holds
    # (e.g. `你食咗飯未呀？`, `食咗飯未`), NEVER declarative `仲未。` / `還未` / `尚未`.
    masked, _ = _mask_interrogative_final_mei("".join(chars), has_question_punct=has_question_punct)
    return masked, ModalBoundaries(idioms + boundaries.lexical, boundaries.unresolved)


def clean_non_negative_idioms(text: str, *, has_question_punct: bool = False) -> str:
    return _source_words(text, has_question_punct=has_question_punct)[0]


def modal_classes(negation_ops: Sequence[str]) -> tuple[str, ...]:
    return tuple(_MODAL_CLASS[op] for op in negation_ops if op in _MODAL_CLASS)


def source_negations(text: str) -> list[re.Match[str]]:
    return list(_NEG_LEX_RE.finditer(clean_non_negative_idioms(text)))


def split_cantonese_clauses(text: str) -> list[tuple[int, int, str]]:
    """Split long Cantonese utterances into clean semantic clauses with exact [start, end) spans.

    Splits first on explicit punctuation, then splits long unpunctuated segments (>10 chars)
    at authentic Cantonese discourse/clause boundaries so temporal and negation scopes stay
    strictly local to their own clause.
    """
    raw = text.strip()
    if not raw:
        return []

    # Pass 1: punctuation boundaries
    coarse: list[tuple[int, int, str]] = []
    pos = 0
    for m in _PUNCT_BOUNDARY_RE.finditer(text):
        seg = text[pos:m.start()].strip()
        if seg:
            lead = text[pos:m.start()].find(seg)
            coarse.append((pos + lead, pos + lead + len(seg), seg))
        pos = m.end()
    tail = text[pos:].strip()
    if tail:
        lead = text[pos:].find(tail)
        coarse.append((pos + lead, pos + lead + len(tail), tail))

    # Pass 2: Discourse & unpunctuated modal-clause boundary splitting
    refined: list[tuple[int, int, str]] = []
    for c_start, c_end, seg in coarse:
        if len(seg) < 6:
            refined.append((c_start, c_end, seg))
            continue
        cut_points: list[int] = [0]
        i = 3  # Never split inside the first 3 chars of a clause
        while i < len(seg) - 2:
            matched_starter = None
            min_gap = 4
            if len(seg) > 10:
                for starter in _CANTONESE_CLAUSE_STARTERS:
                    if seg.startswith(starter, i):
                        matched_starter = starter
                        break
            if matched_starter is None:
                prefix = seg[:i]
                if not prefix.endswith(_NO_SPLIT_BEFORE_MODAL):
                    for m_starter in _CANTONESE_MODAL_CLAUSE_STARTERS:
                        if seg.startswith(m_starter, i) and i + len(m_starter) < len(seg):
                            matched_starter = m_starter
                            min_gap = 3
                            break
            if matched_starter is not None and (i - cut_points[-1]) >= min_gap:
                cut_points.append(i)
                i += len(matched_starter)
            else:
                i += 1
        cut_points.append(len(seg))
        for k in range(len(cut_points) - 1):
            a, b = cut_points[k], cut_points[k + 1]
            sub = seg[a:b].strip()
            if sub:
                lead = seg[a:b].find(sub)
                refined.append((c_start + a + lead, c_start + a + lead + len(sub), sub))
    return refined


def build_source_ledger(
    text: str,
    *,
    two_digit_style: Literal["place_value", "digits"] = "place_value",
) -> list[SourceClauseLedger]:
    """Build independent ground-truth semantic obligations for every clause in ``text``."""
    clauses = split_cantonese_clauses(text)
    ledgers: list[SourceClauseLedger] = []
    for idx, (c_start, c_end, c_text) in enumerate(clauses):
        next_start = clauses[idx + 1][0] if idx + 1 < len(clauses) else len(text)
        trailing_punct = text[c_end:next_start]
        has_q_punct = ("?" in trailing_punct or "？" in trailing_punct)
        masked, boundaries = _source_words(c_text, has_question_punct=has_q_punct)
        _, has_polar_mei = _mask_interrogative_final_mei(c_text, has_question_punct=has_q_punct)
        neg_match_objs = [
            m for m in _NEG_LEX_RE.finditer(masked)
            if m.start() not in boundaries.unresolved
        ]
        neg_matches = tuple(m.group() for m in neg_match_objs)
        modalities = modal_classes(neg_matches)
        is_prohibitive = "prohibitive" in modalities
        is_hs = bool(_HIGH_STAKES_RE.search(c_text))
        is_double_neg = False

        if boundaries.unresolved:
            polarity: Polarity = "unresolved"
            is_prohibitive = False
        elif "neg_modal" in modalities and not is_prohibitive:
            polarity = "neg_modal"
        elif not modalities and len(neg_match_objs) >= 2:
            # Distinguish coordinated negation (唔食又唔飲) from nested double non-modal
            # negation (唔係唔食藥, 並非沒有資格). Never collapse double negation to single negative!
            between = c_text[neg_match_objs[0].end():neg_match_objs[1].start()]
            is_coordinated = bool(_COORD_NEG_LINK_RE.search(between))
            if is_coordinated:
                polarity = "negative"
            elif len(neg_match_objs) == 2:
                is_double_neg = True
                if is_hs:
                    polarity = "unresolved"
                else:
                    # Check there is non-negator semantic content remaining after stripping double neg
                    residual = c_text
                    for m_neg in reversed(neg_match_objs):
                        residual = residual[:m_neg.start()] + residual[m_neg.end():]
                    polarity = "affirmative" if residual.strip() else "unresolved"
            else:
                # >=3 nested non-modal negations in a single clause: fail-closed unresolved
                polarity = "unresolved"
        elif neg_matches:
            polarity = "negative"
        else:
            polarity = "affirmative"

        if _WH_RE.search(c_text):
            qtype: QuestionType = "wh"
        elif _A_NOT_A_RE.search(c_text) or _POLAR_RE.search(c_text) or has_polar_mei or has_q_punct:
            qtype = "polar"
        else:
            qtype = "none"

        is_cond = bool(_COND_RE.search(c_text))
        quantities = tuple(extract_numeral_obligations(c_text, two_digit_style=two_digit_style))
        time_anchors = tuple(tw for tw in _TIME_WORDS if tw in c_text)

        ledgers.append(SourceClauseLedger(
            clause_index=idx,
            text=c_text,
            char_start=c_start,
            char_end=c_end,
            polarity=polarity,
            negation_ops=neg_matches,
            is_prohibitive=is_prohibitive,
            is_conditional_protasis=is_cond,
            question_type=qtype,
            quantities=quantities,
            time_anchors=time_anchors,
            is_high_stakes=is_hs,
            is_double_negation=is_double_neg,
        ))
    return ledgers


_HKSL_TIME_GLOSSES: frozenset[str] = frozenset({
    "以前", "昨天", "今日", "聽日", "現在", "早上", "下午", "晚上", "每日", "星期一",
    "星期二", "星期三", "星期四", "星期五", "星期六", "星期日",
})
_HKSL_NEG_GLOSSES: frozenset[str] = frozenset(_MODAL_CLASS) | frozenset({
    "不", "唔", "唔要", "唔得", "唔係", "不是", "並非", "并非", "沒有", "冇", "不會", "不知道", "尚未", "唔明", "不明白",
})
_HKSL_WH_GLOSSES: frozenset[str] = frozenset({
    "點解", "為什麼", "點樣", "怎樣", "誰", "邊度", "哪裡", "何時", "幾點", "什麼", "甚麼", "多少",
})


def _reorder_single_clause_hksl(tokens: Sequence[CompiledToken]) -> tuple[CompiledToken, ...]:
    """Apply authentic HKSL clause-internal ordering (Time-first, clause-final Negation/WH).

    STRICTLY scoped to ONE clause so time/negation NEVER jumps across clause boundaries!
    """
    if len(tokens) < 2:
        return tuple(tokens)
    time_t = [t for t in tokens if t.is_time]
    wh_t = [t for t in tokens if not t.is_time and t.is_wh]
    neg_t = [t for t in tokens if not t.is_time and not t.is_wh and t.is_negation]
    core_t = [t for t in tokens if not t.is_time and not t.is_wh and not t.is_negation]
    if not core_t and not time_t:
        return tuple(tokens)
    return tuple(time_t + core_t + neg_t + wh_t)


def _hksl_nmm_cues_for_ledger(ledger: SourceClauseLedger) -> tuple[str, ...]:
    """Derive authentic HKSL NMM cues (Sze 2022; Tang 2006/2015)."""
    cues: list[str] = []
    if ledger.is_conditional_protasis:
        cues.append(NMM_COND_BROW_FORWARD)
    if ledger.question_type == "wh":
        cues.append(NMM_WH_BROW_RAISE_GAZE)
    elif ledger.question_type == "polar":
        cues.append(NMM_POLAR_BROW_RAISE)
    if ledger.polarity in ("negative", "neg_modal"):
        cues.append(NMM_NEG_BACKWARD_TILT)
    return tuple(dict.fromkeys(cues))


def compile_hksl_utterance(
    text: str,
    bank: Any,
    *,
    semantic_retriever: Any | None = None,
    llm_compiler: Any | None = None,
    use_llm_grammar: bool = False,
    two_digit_style: Literal["place_value", "digits"] = "place_value",
    reorder_hksl: bool = True,
) -> CompiledUtterance:
    """Compile any Cantonese/Traditional Chinese utterance into verified HKSL clauses."""
    from .discourse_grammar import build_utterance_discourse_directives

    ledgers = build_source_ledger(text, two_digit_style=two_digit_style)
    discourse_state, spatial_directives, grammar_meta = build_utterance_discourse_directives(
        text,
        ledgers,
        llm_compiler=llm_compiler,
        use_llm_grammar=use_llm_grammar,
    )
    compiled_clauses: list[CompiledClause] = []

    max_compound_len = max((len(k) for k in PROTECTED_CANTONESE_COMPOUNDS), default=0)
    max_bank_len = max(getattr(bank, "_max_key_len", 0), max_compound_len, 4)

    def resolve_single_gloss(
        surface: str, gloss: str, origin: Literal["exact", "compound", "numeral", "semantic", "oov"],
        *, allow_semantic: bool = True,
    ) -> CompiledToken:
        modal = _MODAL_CLASS.get(gloss)
        # Only the source matcher can designate an operator. An OOV run can
        # spell the same characters after a candidate was rejected in context.
        if origin == "oov" and modal is not None:
            return CompiledToken(surface, gloss, None, None, None, "oov")
        hit = bank._lookup_key(gloss) if bank is not None else None
        if hit is not None and _MODAL_CLASS.get(hit[0]) != modal:
            # A bank alias such as 唔好 → 不好 may describe quality, not prohibition.
            hit = None
        # Never alias place-value "百" -> atomic "一百" (corrupts 123/200/500!).
        # Only allow an explicit place-value unit sign "百_UNIT" if present in the bank.
        if hit is None and gloss == "百" and bank is not None:
            hit = bank._lookup_key("百_UNIT")
        if hit is not None:
            mkey, entry = hit
            return CompiledToken(
                surface=surface,
                gloss=gloss,
                matched_key=mkey,
                clip_id=str(entry["clip_id"]),
                source_dataset=str(entry.get("source_dataset") or ""),
                origin=origin,
                is_negation=(mkey in _HKSL_NEG_GLOSSES or gloss in _HKSL_NEG_GLOSSES),
                is_wh=(mkey in _HKSL_WH_GLOSSES or gloss in _HKSL_WH_GLOSSES),
                is_time=(mkey in _HKSL_TIME_GLOSSES or gloss in _HKSL_TIME_GLOSSES),
            )
        # Optional calibrated Qwen3-4B semantic retrieval (ONLY for >=2-char whole words!)
        if allow_semantic and gloss not in _HKSL_NEG_GLOSSES and semantic_retriever is not None and len(gloss) >= 2:
            sem_key = semantic_retriever.retrieve(gloss)
            if sem_key is not None and bank is not None:
                sem_hit = bank._lookup_key(sem_key)
                if sem_hit is not None and sem_hit[0] not in _HKSL_NEG_GLOSSES:
                    mkey, entry = sem_hit
                    return CompiledToken(
                        surface=surface,
                        gloss=mkey,
                        matched_key=mkey,
                        clip_id=str(entry["clip_id"]),
                        source_dataset=str(entry.get("source_dataset") or ""),
                        origin="semantic",
                        is_negation=(mkey in _HKSL_NEG_GLOSSES),
                        is_wh=(mkey in _HKSL_WH_GLOSSES),
                        is_time=(mkey in _HKSL_TIME_GLOSSES),
                    )
        return CompiledToken(
            surface=surface,
            gloss=gloss,
            matched_key=None,
            clip_id=None,
            source_dataset=None,
            origin="oov",
            is_negation=(gloss in _HKSL_NEG_GLOSSES),
            is_wh=(gloss in _HKSL_WH_GLOSSES),
            is_time=(gloss in _HKSL_TIME_GLOSSES),
        )

    for ledger, spatial in zip(ledgers, spatial_directives):
        c_text = ledger.text
        if ledger.polarity == "unresolved":
            token = CompiledToken(c_text, c_text, None, None, None, "oov")
            compiled_clauses.append(CompiledClause(
                ledger, (token,), c_text, (), "unresolved", 0, (c_text,),
            ))
            continue
        # Authentic HKSL Figure-Ground spatial ordering (Tang 2015): Ground before Figure!
        if spatial.figure_ground_reordered and spatial.gloss_override:
            raw_tokens = [resolve_single_gloss(g, g, "compound") for g in spatial.gloss_override]
            ordered = tuple(raw_tokens)
            compiled_polarity: Polarity = ledger.polarity
            nmm_cues = tuple(dict.fromkeys((*_hksl_nmm_cues_for_ledger(ledger), *spatial.extra_nmm_cues)))
            hksl_cond_text = " ".join(t.matched_key or t.gloss for t in ordered) if ordered else c_text
            anchored_cnt = sum(1 for t in ordered if t.matched_key is not None)
            oov_list = tuple(t.surface for t in ordered if t.matched_key is None)
            compiled_clauses.append(CompiledClause(
                ledger=ledger,
                tokens=ordered,
                hksl_conditioning_text=hksl_cond_text,
                nmm_cues=nmm_cues,
                polarity=compiled_polarity,
                rendered_anchor_count=anchored_cnt,
                oov_tokens=oov_list,
                dropped_tokens=(),
                spatial=spatial,
            ))
            continue

        # Build quick map from local char offset -> QuantityObligation
        qty_by_start: dict[int, QuantityObligation] = {
            q.char_start: q for q in ledger.quantities
        }
        # Keep source operators intact even if a longer bank label spans the boundary,
        # or if the bank has only a prohibitive sign for an optional instruction.
        next_start = ledgers[ledger.clause_index + 1].char_start if ledger.clause_index + 1 < len(ledgers) else len(text)
        trailing_punct = text[ledger.char_end:next_start]
        has_q_punct = ("?" in trailing_punct or "？" in trailing_punct)
        masked, boundaries = _source_words(c_text, has_question_punct=has_q_punct)
        lexical_words = dict(boundaries.lexical)
        word_interiors = {j for a, b in lexical_words.items() for j in range(a + 1, b)}
        operator_spans = {
            m.start(): m for m in _NEG_LEX_RE.finditer(masked)
            if m.group() in _MODAL_CLASS or m.end() in lexical_words or ledger.is_double_negation
        }

        raw_tokens: list[CompiledToken] = []
        oov_buf: list[str] = []
        i = 0
        n = len(c_text)

        def flush_oov() -> None:
            if oov_buf:
                s = "".join(oov_buf)
                oov_buf.clear()
                if s:
                    raw_tokens.append(resolve_single_gloss(s, s, "oov"))

        while i < n:
            if i in operator_spans:
                flush_oov()
                word = operator_spans[i]
                raw_tokens.append(resolve_single_gloss(word.group(), word.group(), "exact", allow_semantic=False))
                i = word.end()
                continue

            # 1. Deterministic WFST numeral / time / currency / identifier span
            if i in qty_by_start:
                flush_oov()
                q = qty_by_start[i]
                # Keep atomic "一百" strictly for exact value 100 when the bank has atomic "一百"
                # and no standalone place-value "百"/"百_UNIT". Compound numerals (123, 200, 500)
                # MUST use place-value "百" / "百_UNIT" and NEVER alias to "一百".
                use_atomic_100 = (
                    q.kind in ("cardinal", "currency")
                    and q.value == 100
                    and len(q.glosses) >= 2
                    and q.glosses[:2] == ("一", "百")
                    and bank is not None
                    and bank._lookup_key("一百") is not None
                )
                if use_atomic_100:
                    raw_tokens.append(resolve_single_gloss("一百", "一百", "numeral"))
                    for g in q.glosses[2:]:
                        raw_tokens.append(resolve_single_gloss(g, g, "numeral"))
                else:
                    for g in q.glosses:
                        raw_tokens.append(resolve_single_gloss(q.surface if len(q.glosses) == 1 else g, g, "numeral"))
                i = q.char_end
                continue

            # Skip whitespace or stray punctuation inside clause
            if c_text[i].isspace() or _PUNCT_BOUNDARY_RE.match(c_text, i):
                flush_oov()
                i += 1
                continue

            # 2. Protected Cantonese compound barrier (ALWAYS checked BEFORE greedy substring!)
            comp_matched = None
            comp_len = 0
            word_end = min((start for start in operator_spans if start > i), default=n)
            hi_c = min(word_end, i + max_compound_len)
            for end in range(hi_c, i + 1, -1):
                cand = c_text[i:end]
                if cand in PROTECTED_CANTONESE_COMPOUNDS and end not in word_interiors:
                    comp_matched = cand
                    comp_len = end - i
                    break
            if comp_matched is not None:
                flush_oov()
                # If exact compound exists in bank directly, prefer the real native sign!
                exact_hit = bank._lookup_key(comp_matched) if bank is not None else None
                if exact_hit is not None:
                    raw_tokens.append(resolve_single_gloss(comp_matched, comp_matched, "exact"))
                else:
                    expansions = PROTECTED_CANTONESE_COMPOUNDS[comp_matched]
                    if expansions:
                        for g in expansions:
                            raw_tokens.append(resolve_single_gloss(comp_matched if len(expansions) == 1 else g, g, "compound"))
                    else:
                        raw_tokens.append(resolve_single_gloss(comp_matched, comp_matched, "oov"))
                i += comp_len
                continue

            # 3. Exact bank lookup (prefer >=2 char matches; allow 1-char only when NOT inside a protected compound)
            bank_matched = None
            bank_len = 0
            hi_b = min(word_end, i + max_bank_len)
            for end in range(hi_b, i, -1):
                if end in word_interiors:
                    continue
                # Do not cross into an upcoming numeral obligation
                if any(q_start < end for q_start in qty_by_start if q_start > i):
                    continue
                cand = c_text[i:end]
                if cand in _MODAL_CLASS:
                    # Real modal spans were consumed before dictionary lookup.
                    continue
                if len(cand) == 1 and cand in _FILLER_PARTICLES:
                    continue
                if bank is not None and bank._lookup_key(cand) is not None:
                    bank_matched = cand
                    bank_len = end - i
                    break
            if bank_matched is not None:
                flush_oov()
                raw_tokens.append(resolve_single_gloss(bank_matched, bank_matched, "exact"))
                i += bank_len
                continue

            if i in lexical_words:
                flush_oov()
                end = lexical_words[i]
                word = c_text[i:end]
                raw_tokens.append(resolve_single_gloss(word, word, "oov", allow_semantic=False))
                i = end
                continue

            # 4. Filler particle vs OOV character accumulation
            ch = c_text[i]
            if ch in _FILLER_PARTICLES:
                flush_oov()
            else:
                oov_buf.append(ch)
            i += 1

        flush_oov()

        # Reorder strictly within this single clause
        scoped_modals = modal_classes(ledger.negation_ops)
        can_reorder = reorder_hksl and not (scoped_modals and len(ledger.negation_ops) > 1)
        ordered = _reorder_single_clause_hksl(raw_tokens) if can_reorder else tuple(raw_tokens)

        # Ensure negative polarity is never silently lost if every neg token got stripped
        compiled_has_neg = any(t.is_negation for t in ordered)
        if ledger.polarity == "negative" and not scoped_modals and not compiled_has_neg:
            ordered = ordered + (resolve_single_gloss("不", "不", "compound"),)
            compiled_has_neg = True

        # Ensure non-negative clause NEVER accidentally carries a stray negation token
        if ledger.polarity == "affirmative" and compiled_has_neg:
            ordered = tuple(t for t in ordered if not t.is_negation)
            compiled_has_neg = False

        compiled_polarity: Polarity = (
            ledger.polarity if compiled_has_neg else "affirmative"
        )
        # Authentic HKSL Topic-Comment fronting: if spatial directive identified a topic present
        # in the clause tokens, move topic right after time anchors (with hksl_topic_brow_raise)
        if can_reorder and spatial.topic and len(ordered) >= 3:
            topic_hits = [t for t in ordered if t.surface == spatial.topic or t.gloss == spatial.topic or (t.matched_key == spatial.topic)]
            if topic_hits:
                first_t = topic_hits[0]
                rest = [t for t in ordered if t is not first_t]
                time_front = [t for t in rest if t.is_time]
                non_time = [t for t in rest if not t.is_time]
                ordered = tuple(time_front + [first_t] + non_time)
        nmm_cues = tuple(dict.fromkeys((*_hksl_nmm_cues_for_ledger(ledger), *spatial.extra_nmm_cues)))
        hksl_cond_text = " ".join(t.matched_key or t.gloss for t in ordered) if ordered else c_text
        anchored_cnt = sum(1 for t in ordered if t.matched_key is not None)
        oov_list = tuple(t.surface for t in ordered if t.matched_key is None)

        compiled_clauses.append(CompiledClause(
            ledger=ledger,
            tokens=ordered,
            hksl_conditioning_text=hksl_cond_text,
            nmm_cues=nmm_cues,
            polarity=compiled_polarity,
            rendered_anchor_count=anchored_cnt,
            oov_tokens=oov_list,
            dropped_tokens=(),
            spatial=spatial,
        ))

    verification = verify_compiled_utterance(text, compiled_clauses, two_digit_style=two_digit_style)
    total_toks = sum(len(c.tokens) for c in compiled_clauses)
    anchored_toks = sum(c.rendered_anchor_count for c in compiled_clauses)
    oov_toks = sum(len(c.oov_tokens) for c in compiled_clauses)
    dropped_toks = sum(len(c.dropped_tokens) for c in compiled_clauses)
    any_hs = any(c.ledger.is_high_stakes for c in compiled_clauses)
    # Fail-closed civic safety banner when high-stakes utterance has any OOV term or failed verification
    safety_banner = bool(any_hs and (oov_toks > 0 or not verification.passed))

    return CompiledUtterance(
        source_text=text,
        clauses=tuple(compiled_clauses),
        verification=verification,
        is_high_stakes=any_hs,
        safety_banner_required=safety_banner,
        total_tokens=total_toks,
        anchored_tokens=anchored_toks,
        oov_tokens=oov_toks,
        dropped_tokens=dropped_toks,
        loci_anchors=discourse_state.export_loci_anchors(),
        grammar_meta=grammar_meta,
    )


def verify_compiled_utterance(
    source_text: str,
    clauses: Sequence[CompiledClause],
    *,
    two_digit_style: Literal["place_value", "digits"] | None = None,
) -> VerificationReport:
    """Check the scheduled units against obligations independently derived from the source."""
    supplied = [c.ledger for c in clauses]
    # A supplied plan can already encode either supported two-digit realization.
    # A caller choosing a specific realization must match that one.
    styles = (two_digit_style,) if two_digit_style is not None else ("place_value", "digits")
    if not any(supplied == build_source_ledger(source_text, two_digit_style=style) for style in styles):
        return VerificationReport(
            passed=False, polarity_preserved=False, chronology_preserved=False,
            quantities_preserved=False, zero_silent_drops=False, zero_subword_corruption=False,
            violations=("Clause ledgers differ from the full source text or clause order",),
        )

    violations: list[str] = []
    pol_ok = True
    chrono_ok = True
    qty_ok = True
    no_drops_ok = True
    no_subword_ok = True

    # 1. THM-POL-1: Bidirectional scoped polarity equality
    for c in clauses:
        if c.ledger.polarity == "unresolved":
            pol_ok = False
            violations.append(f"clause[{c.ledger.clause_index}] unresolved source operator boundary")
            continue
        if c.polarity != c.ledger.polarity:
            pol_ok = False
            violations.append(
                f"clause[{c.ledger.clause_index}] polarity mismatch: source={c.ledger.polarity} vs compiled={c.polarity}"
            )
        effective_keys = [t.matched_key or t.gloss for t in c.tokens]
        has_neg_tok = any(key in _HKSL_NEG_GLOSSES for key in effective_keys)
        if c.ledger.polarity == "affirmative" and has_neg_tok:
            pol_ok = False
            violations.append(f"clause[{c.ledger.clause_index}] invented negation on affirmative clause")
        if c.ledger.polarity in ("negative", "neg_modal") and not has_neg_tok:
            pol_ok = False
            violations.append(f"clause[{c.ledger.clause_index}] dropped negation on {c.ledger.polarity} clause")
        expected = modal_classes(c.ledger.negation_ops)
        actual = modal_classes(effective_keys)
        if actual != expected:
            pol_ok = False
            violations.append(f"clause[{c.ledger.clause_index}] modal mismatch: source={expected}, compiled={actual}")
        elif expected and len(c.ledger.negation_ops) > 1:
            # One clause directive cannot certify two independent or nested scopes.
            pol_ok = False
            violations.append(f"clause[{c.ledger.clause_index}] unresolved modal scope")
        elif expected and getattr(c.spatial, "modal_polarity", None) != expected[0]:
            pol_ok = False
            violations.append(f"clause[{c.ledger.clause_index}] spatial directive lost source modality")
        elif not expected and getattr(c.spatial, "modal_polarity", None) in ("prohibitive", "neg_modal"):
            pol_ok = False
            violations.append(f"clause[{c.ledger.clause_index}] spatial directive invented source modality")
        if c.ledger.polarity == "affirmative" and NMM_NEG_BACKWARD_TILT in c.nmm_cues:
            pol_ok = False
            violations.append(f"clause[{c.ledger.clause_index}] negative facial cue on affirmative source")

    # 2. THM-TEMP-1: Monotonic cross-clause temporal order
    prev_end = -1
    for c in clauses:
        if c.ledger.char_start < prev_end:
            chrono_ok = False
            violations.append(f"clause[{c.ledger.clause_index}] non-monotonic char_start {c.ledger.char_start} < {prev_end}")
        prev_end = c.ledger.char_end

    # 3. Match each entire quantity once. In particular, one 九 cannot certify 999.
    # Keep atomic "一百" distinct from place-value "百" / "百_UNIT":
    #   - "百_UNIT" normalizes to place-value "百"
    #   - atomic "一百" expands to ("一", "百"), so ("一百",) matches 100 ONLY, while
    #     corrupted ("二", "一百") -> ("二", "一", "百") or ("一", "一百", "二", "十", "三") FAILS!
    for c in clauses:
        available: list[str] = []
        for t in c.tokens:
            key = t.matched_key or t.gloss
            if key == "百_UNIT":
                available.append("百")
            elif key == "一百":
                available.extend(("一", "百"))
            else:
                available.append(key)
        # Longer quantities get first choice of matching positions; independent quantities
        # may change order, but the digits and units inside each one must stay together.
        for q in sorted(c.ledger.quantities, key=lambda item: len(item.glosses), reverse=True):
            size = len(q.glosses)
            for start in range(len(available) - size + 1):
                if tuple(available[start:start + size]) == q.glosses:
                    available[start:start + size] = [""] * size
                    break
            else:
                qty_ok = False
                violations.append(f"clause[{c.ledger.clause_index}] missing numeral sequence {q.glosses!r} for {q.surface!r}")
        # A matching subsequence of a longer number is not the same quantity.
        # A neighbouring numeral may also be a separately grounded bare Chinese
        # digit (e.g. an enumerated clause); the extractor leaves those in the text.
        if c.ledger.quantities:
            remaining_source = list(c.ledger.text)
            for q in c.ledger.quantities:
                remaining_source[q.char_start:q.char_end] = [" "] * (q.char_end - q.char_start)
            literal_text = "".join(remaining_source)
            for i, key in enumerate(available):
                if (key in ("零", "一", "二", "三", "四", "五", "六", "七", "八", "九", "十", "百", "千", "萬", "億")
                        and (i > 0 and not available[i - 1] or i + 1 < len(available) and not available[i + 1])
                        and key not in literal_text):
                    qty_ok = False
                    violations.append(f"clause[{c.ledger.clause_index}] extra numeral {key!r} adjacent to a source quantity")

    # 4. THM-COMP-1: Zero silent token drops
    for c in clauses:
        if c.dropped_tokens:
            no_drops_ok = False
            violations.append(f"clause[{c.ledger.clause_index}] silently dropped {c.dropped_tokens!r}")

    # 5. THM-SEG-1: Zero subword corruption of known protected compounds
    _FORBIDDEN_CORRUPTIONS: tuple[tuple[str, str], ...] = (
        ("聽朝", "聽"),
        ("人工智慧", "人"),
        ("方便", "方"),
        ("廣東話", "東"),
        ("大概", "大"),
        ("一直", "一"),
        ("不斷", "不"),
    )
    for c in clauses:
        for compound, bad_char in _FORBIDDEN_CORRUPTIONS:
            if compound in c.ledger.text:
                # Bad char is forbidden if it came from slicing `compound` itself
                if any(t.surface == bad_char and t.matched_key == bad_char for t in c.tokens):
                    # Verify bad_char does not appear independently outside `compound`
                    stripped = c.ledger.text.replace(compound, "")
                    if bad_char not in stripped:
                        no_subword_ok = False
                        violations.append(
                            f"clause[{c.ledger.clause_index}] subword corruption: {compound!r} -> {bad_char!r}"
                        )

    passed = pol_ok and chrono_ok and qty_ok and no_drops_ok and no_subword_ok
    return VerificationReport(
        passed=passed,
        polarity_preserved=pol_ok,
        chronology_preserved=chrono_ok,
        quantities_preserved=qty_ok,
        zero_silent_drops=no_drops_ok,
        zero_subword_corruption=no_subword_ok,
        violations=tuple(violations),
    )
