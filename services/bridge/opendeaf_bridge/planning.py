"""Language-scoped phrase retrieval and conservative sign-order cues for the family UI."""

from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path
from typing import Annotated, Literal, Sequence

from pydantic import BaseModel, Field, StrictBool, StringConstraints

Label = Annotated[str, StringConstraints(strip_whitespace=True, max_length=2000)]
Code = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=48)
]
Text = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=4000)
]
Tag = Literal["[BROW_UP_YN_Q]", "[BROW_FURROW_WH_Q]", "[HEADSHAKE_NEG]"]


class KnownPhrase(BaseModel):
    id: Code
    signLanguage: Code
    meaningYue: Label = ""
    meaningZh: Label = ""
    meaningEn: Label = ""
    glossHint: Label = ""
    isHighStakes: bool = False


class PlanRequest(BaseModel):
    text: Text
    spoken_language: Code = "yue"
    written_script: Code = "zh-Hant-HK"
    sign_language: Code = "family"
    known_phrases: list[KnownPhrase] = Field(default_factory=list, max_length=500)


class ChatRequest(PlanRequest):
    confirmed_by_signer: StrictBool = False


class Span(BaseModel):
    text: str
    start: int
    end: int


class SignPlan(BaseModel):
    caption: str
    llm_suggestion: str | None = None
    sign_language: str
    written_script: str
    gloss_sequence: list[str]
    nmm_tags: list[Tag]
    matched_phrase_ids: list[str]
    fingerspelling_spans: list[Span]
    is_high_stakes: bool
    backend: str = "local-fallback"


PlanResponse = SignPlan


def _compile_safety_lexicon() -> re.Pattern[str]:
    lexicon_path = (
        Path(__file__).resolve().parents[3]
        / "packages"
        / "safety-lexicon"
        / "safety-lexicon.json"
    )
    data = json.loads(lexicon_path.read_text(encoding="utf-8"))
    cjk = "|".join(re.escape(term) for term in data["cjk_terms"])
    nums = "|".join(re.escape(num) for num in data["emergency_numbers"])
    en = "|".join(data["english_patterns"])
    return re.compile(
        rf"(?:{cjk})|(?<!\d)(?:{nums})(?!\d)|(?<![A-Za-z])(?:{en})(?![A-Za-z])",
        re.IGNORECASE,
    )


DANGER = _compile_safety_lexicon()


def _norm_apostrophes(text: str) -> str:
    return text.replace("’", "'").replace("‘", "'").replace("ʼ", "'")


def is_high_stakes_text(text: str) -> bool:
    return bool(DANGER.search(_norm_apostrophes(unicodedata.normalize("NFKC", text))))


def merge_nmm_tags(base_tags: Sequence[Tag], extra_tags: Sequence[Tag] = ()) -> list[Tag]:
    merged = list(dict.fromkeys([*base_tags, *extra_tags]))
    if "[BROW_FURROW_WH_Q]" in merged and "[BROW_UP_YN_Q]" in merged:
        merged = [tag for tag in merged if tag != "[BROW_UP_YN_Q]"]
    return merged


CLAUSE_FINAL_MEI = re.compile(r"未[呀啊呢啦]?(?=$|[?？!！。，,、\s])")
NEG = re.compile(
    r"唔|冇|咪|不是|不|別|别|没|沒|無|无|未|\b(?:no|not|never|cannot|without)\b|n't\b",
    re.I,
)
WH = re.compile(
    r"邊[個度間日樣啲處]|幾[時多點耐歲錢]|几[时多点岁钱]|多久|"
    r"(?<![\d零〇一二兩两三四五六七八九十百半])點[樣去食寫做算解]|"
    r"咩|乜|哪[里裡儿個个]?|誰|谁|什么|甚麼|怎[樣么麼]|為什麼|为什么|多少|何時|何时|"
    r"\b(?:who|whom|where|when|why|what|how|which)\b",
    re.I,
)
# A-not-A (1-2 char reduplication + lexicalized pairs) is a question construction;
# only an independent negative should trigger [HEADSHAKE_NEG].
A_NOT_A = re.compile(
    r"係咪|系咪|有冇|有沒有|有没有|([\u3400-\u9fff]{1,2})(?:唔|不)\1"
)
YN = re.compile(
    r"[?？]|[嗎吗嘛]|未[呀啊呢啦]?(?=$|[?？!！。，,、\s])|"
    r"係咪|系咪|是不是|有冇|要不要|好唔好|得唔得|"
    r"^(?:do|did|does|are|is|can|could|would|will|have|has)\s+(?:you|I|we|they|he|she|it|the|this|that)\b",
    re.I,
)
TIME = re.compile(
    r"今日|今天|明天|聽日|昨天|尋日|今晚|晚上|早上|下午|\b(?:today|tomorrow|yesterday|tonight|this morning|this afternoon)\b",
    re.I,
)
TOKEN = re.compile(
    r"[A-Za-z]+(?:['’‘][A-Za-z]+)?|\d+(?::\d+)?|"
    r"係咪|系咪|有冇|有沒有|有没有|([\u3400-\u9fff]{1,2})(?:唔|不)\1|"
    r"食飯|吃饭|飲水|喝水|唔係|不是|落樓|下楼|醫院|医院|[\u3400-\u9fff]|[^\W_]",
    re.UNICODE,
)
_CJK_NAME_CHAR = (
    r"(?:(?![去食吃飲喝係是有冇唔不要嚟來在喺嘅的了咗過嗎吗呢未啦呀嘛])[\u3400-\u9fff])"
)
NAME_NUMBER = re.compile(
    rf"\d+(?:[:.]\d+)*|[零〇一二兩两三四五六七八九十百千]+|"
    rf"(?!(?:小心|小時))(?:阿|小){_CJK_NAME_CHAR}{{1,2}}|"
    rf"\b[A-Z]{{2,}}\b|[A-Z][a-z]+(?:[-'’‘][A-Z]?[a-z]+)*"
)
COMMON = set(
    "a an i are is do does did have has where who what when which why how can could would will "
    "yes no hello hi please say eat drink water meet lets let hospital emergency contract pill "
    "medicine consent take call ask tell tomorrow today yesterday tonight this that he she they "
    "we my your our the go come see thanks thank again family dad downstairs don't never not "
    "at to in on of for or and".split()
)


def key(text: str) -> str:
    normalized = _norm_apostrophes(unicodedata.normalize("NFKC", text)).strip().casefold()
    return re.sub(r"[\s.!。！]+$", "", normalized)


# Small, inspectable topic-comment patterns. Keep source tokens for unfamiliar constructions.
EN_SVO = re.compile(
    r"^(i|you|we|they|he|she)\s+(?:(do not|don't|does not|doesn't|did not|didn't|must not|mustn't|cannot|can't|will not|won't|never)\s+)?"
    r"(drink|eat|take|need|want|visit|meet|see)\s+([\w' -]+?)[.!?]?$",
    re.I,
)
ZH_SVO = re.compile(
    r"^(我哋|我們|我们|我|你|佢|他|她)(唔好|唔|不|沒|没|還未|还未|未)?(食|吃|飲|喝|要|見|见|去)([^，。？！,!?]+)[。？！]?$"
)
ZH_TRAILING_PARTICLES = re.compile(r"(?:嗎|吗|呢|未|啦|了|呀|嘛)+$")


def topic_gloss(text: str) -> list[str]:
    norm = _norm_apostrophes(text)
    topics = [m.group().upper() for m in TIME.finditer(norm)]
    rest = TIME.sub(" ", norm).strip()
    en_svo = EN_SVO.fullmatch(rest)
    if en_svo:
        subject, negative, verb, obj = en_svo.groups()
        return (
            topics
            + [obj.strip().upper(), subject.upper()]
            + ([negative.upper()] if negative else [])
            + [verb.upper()]
        )
    if not A_NOT_A.search(rest):
        zh_svo = ZH_SVO.fullmatch(rest)
        if zh_svo:
            subject, negative, verb, obj = zh_svo.groups()
            clean_obj = ZH_TRAILING_PARTICLES.sub("", obj.strip()).strip()
            return (
                topics
                + ([clean_obj.upper()] if clean_obj else [])
                + [subject.upper()]
                + ([negative.upper()] if negative else [])
                + [verb.upper()]
            )
    return topics + [m.group().upper() for m in TOKEN.finditer(rest)]


def _is_sentence_initial(text: str, start: int) -> bool:
    prefix = text[:start]
    if not prefix.strip():
        return True
    return bool(re.search(r"[.!?。！？]\s*$", prefix))


def _extract_fingerspelling_spans(text: str) -> list[Span]:
    spans: list[Span] = []
    for m in NAME_NUMBER.finditer(text):
        tok = m.group()
        if _norm_apostrophes(tok).casefold() in COMMON:
            continue
        if (
            tok.isascii()
            and tok[0].isalpha()
            and not tok.isupper()
            and _is_sentence_initial(text, m.start())
        ):
            continue
        spans.append(Span(text=tok, start=m.start(), end=m.end()))
    return spans


def local_plan(req: PlanRequest) -> SignPlan:
    text = req.text
    scope = [p for p in req.known_phrases if p.signLanguage == req.sign_language]

    def exact(clause: str) -> list[KnownPhrase]:
        return [
            p
            for p in scope
            if key(clause)
            in {key(v) for v in (p.meaningYue, p.meaningZh, p.meaningEn) if v.strip()}
        ]

    whole = exact(text)
    matches = whole if len(whole) == 1 else []
    if not whole:
        clauses = re.findall(r"[^.!?。！？]+[.!?。！？]*", text)
        parts = [exact(c) for c in clauses]
        if len(parts) > 1 and all(len(rows) == 1 for rows in parts):
            matches = [rows[0] for rows in parts]
    tags: list[Tag] = []
    polarity_text = (
        _norm_apostrophes(CLAUSE_FINAL_MEI.sub("", A_NOT_A.sub("", text)))
        .replace("唔該", "")
        .replace("唔该", "")
        .replace("唔好意思", "")
    )
    if NEG.search(polarity_text):
        tags.append("[HEADSHAKE_NEG]")
    if WH.search(text):
        tags.append("[BROW_FURROW_WH_Q]")
    elif YN.search(text) or A_NOT_A.search(text):
        tags.append("[BROW_UP_YN_Q]")
    tags = merge_nmm_tags(tags)
    caption_field = {
        "zh-Hant-HK": "meaningYue",
        "zh-Hans": "meaningZh",
        "en": "meaningEn",
    }.get(req.written_script)
    labels = [getattr(p, caption_field, "") for p in matches] if caption_field else []
    if len(matches) == 1 and labels and labels[0] and key(labels[0]) == key(text):
        caption = text
    else:
        caption = (
            (". " if req.written_script == "en" else "。").join(labels)
            if matches and all(labels)
            else ""
        )
    gloss = [g for p in matches for g in p.glossHint.split()] or topic_gloss(text)
    spans = [] if matches else _extract_fingerspelling_spans(text)
    return SignPlan(
        caption=caption or text,
        llm_suggestion=None,
        written_script=req.written_script,
        sign_language=req.sign_language,
        gloss_sequence=gloss,
        nmm_tags=tags,
        matched_phrase_ids=[p.id for p in matches],
        fingerspelling_spans=spans,
        is_high_stakes=bool(
            is_high_stakes_text(text) or any(p.isHighStakes for p in matches)
        ),
    )
