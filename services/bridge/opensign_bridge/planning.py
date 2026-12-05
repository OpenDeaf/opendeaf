"""Language-scoped phrase retrieval and conservative sign-order cues for the family UI."""

import re
import unicodedata
from typing import Annotated, Literal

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
    sign_language: str
    written_script: str
    gloss_sequence: list[str]
    nmm_tags: list[Tag]
    matched_phrase_ids: list[str]
    fingerspelling_spans: list[Span]
    is_high_stakes: bool
    backend: str = "local-fallback"


DANGER = re.compile(
    r"食藥|食药|吃藥|吃药|醫院|医院|急救|急症|緊急|紧急|同意|合約|合约|合同|簽署|签署|藥|药|\b(?:medicines?|medications?|pills?|dosage|hospitals?|emergenc(?:y|ies)|consent|contracts?|legal|ambulance)\b",
    re.I,
)
NEG = re.compile(
    r"唔|冇|咪|不是|不|別|别|没|沒|無|无|\b(?:no|not|never|cannot|without)\b|n['’]t\b",
    re.I,
)
WH = re.compile(
    r"邊個|邊度|幾時|幾多|點解|點樣|咩|乜|哪[里裡儿個个]?|誰|谁|什么|甚麼|怎[樣么麼]|為什麼|为什么|多少|何時|何时|\b(?:who|whom|where|when|why|what|how|which)\b",
    re.I,
)
# A-not-A is a question construction; only a separate negative should trigger a headshake.
A_NOT_A = re.compile(r"係咪|系咪|有冇|有沒有|有没有|([\u3400-\u9fff])(?:唔|不)\1")
YN = re.compile(
    r"[?？]|[嗎吗嘛]|係咪|系咪|是不是|有冇|要不要|好唔好|得唔得|^(?:do|did|does|are|is|can|could|would|will|have|has)\s+(?:you|I|we|they|he|she|it|the|this|that)\b",
    re.I,
)
TIME = re.compile(
    r"今日|今天|明天|聽日|昨天|尋日|今晚|晚上|早上|下午|\b(?:today|tomorrow|yesterday|tonight|this morning|this afternoon)\b",
    re.I,
)
TOKEN = re.compile(
    r"[A-Za-z]+(?:['’][A-Za-z]+)?|\d+(?::\d+)?|食飯|吃饭|飲水|喝水|唔係|不是|落樓|下楼|醫院|医院|[\u3400-\u9fff]|[^\W_]",
    re.UNICODE,
)
NAME_NUMBER = re.compile(
    r"\d+(?:[:.]\d+)*|[零〇一二兩两三四五六七八九十百千]+|(?:阿|小)[\u3400-\u9fff]{1,2}|[A-Z][a-z]+(?:[-'][A-Z]?[a-z]+)*|\b[A-Z]{2,}\b"
)
COMMON = set(
    "a an i are is do does did have has where who what when which why how can could would will yes no hello hi please say eat drink water meet lets let hospital emergency contract pill medicine consent take call ask tell tomorrow today yesterday tonight this that he she they we my your our the go come see thanks thank again family dad downstairs don't never not".split()
)


def key(text: str) -> str:
    return re.sub(
        r"[\s.!。！]+$", "", unicodedata.normalize("NFKC", text).strip().casefold()
    )


# Small, inspectable topic-comment patterns. Keep source tokens for unfamiliar constructions.
EN_SVO = re.compile(
    r"^(i|you|we|they|he|she)\s+(?:(do not|don't|must not|cannot|can't|never)\s+)?"
    r"(drink|eat|take|need|want|visit|meet|see)\s+([\w' -]+?)[.!?]?$",
    re.I,
)
ZH_SVO = re.compile(
    r"^(我哋|我們|我们|我|你|佢|他|她)(唔好|唔|不|沒|没)?(食|吃|飲|喝|要|見|见|去)([^，。？！,!?]+)[。？！]?$"
)


def topic_gloss(text: str) -> list[str]:
    topics = [m.group().upper() for m in TIME.finditer(text)]
    rest = TIME.sub(" ", text).strip()
    svo = EN_SVO.fullmatch(rest) or ZH_SVO.fullmatch(rest)
    if svo:
        subject, negative, verb, obj = svo.groups()
        return (
            topics
            + [obj.strip().upper(), subject.upper()]
            + ([negative.upper()] if negative else [])
            + [verb.upper()]
        )
    return topics + [t.upper() for t in TOKEN.findall(rest)]


def local_plan(req: PlanRequest) -> SignPlan:
    text = req.text
    scope = [p for p in req.known_phrases if p.signLanguage == req.sign_language]

    def exact(clause):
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
    polarity_text = A_NOT_A.sub("", text).replace("唔該", "").replace("唔好意思", "")
    if NEG.search(polarity_text):
        tags.append("[HEADSHAKE_NEG]")
    if WH.search(text):
        tags.append("[BROW_FURROW_WH_Q]")
    elif YN.search(text) or A_NOT_A.search(text):
        tags.append("[BROW_UP_YN_Q]")
    caption_field = {
        "zh-Hant-HK": "meaningYue",
        "zh-Hans": "meaningZh",
        "en": "meaningEn",
    }.get(req.written_script)
    labels = [getattr(p, caption_field, "") for p in matches] if caption_field else []
    caption = (
        (". " if req.written_script == "en" else "。").join(labels)
        if all(labels)
        else ""
    )
    gloss = [g for p in matches for g in p.glossHint.split()] or topic_gloss(text)
    spans = (
        []
        if matches
        else [
            Span(text=m.group(), start=m.start(), end=m.end())
            for m in NAME_NUMBER.finditer(text)
            if m.group().casefold() not in COMMON
        ]
    )
    return SignPlan(
        caption=caption or text,
        written_script=req.written_script,
        sign_language=req.sign_language,
        gloss_sequence=gloss,
        nmm_tags=tags,
        matched_phrase_ids=[p.id for p in matches],
        fingerspelling_spans=spans,
        is_high_stakes=bool(
            DANGER.search(text) or any(p.isHighStakes for p in matches)
        ),
    )
