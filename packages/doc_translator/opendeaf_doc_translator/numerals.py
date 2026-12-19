# SPDX-License-Identifier: Apache-2.0
"""Dedicated HKSL Numeral & Quantity Compositor (THM-NUM-2).

Zero-float, priority-ordered typed quantity extractor + recursive base-10,000
bijective HKSL cardinal transducer over ``0 <= n < 10**12``.

Key formal guarantees:
  1. **Zero floats**: All scalar and range quantities are stored as normalized exact
     rationals (``value_num``, ``value_den`` with ``gcd(|num|, den) == 1``).
  2. **THM-NUM-2 Bijection**: For every integer ``0 <= n < 10**12``,
     ``parse_hksl_quantity_glosses(decompose_hksl_cardinal(n)) == n``.
  3. **Strict ``一百`` vs ``百_UNIT`` separation**: Standalone 100 maps to ``('一百',)``
     whereas multiplicative hundreds (e.g. 123, 200) use ``'百_UNIT'``; ``('一', '一百')``
     is rejected with ``ValueError``.
  4. **SignUnitV2 hand-lock atoms**: Every emitted numeral atom carries
     ``gap_before_frames=2`` and ``pose_space_hand_lock=True``.
"""

from __future__ import annotations

from fractions import Fraction
import math
import re
from typing import TYPE_CHECKING, Literal, Sequence

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .source_doc import CodePointSpan

if TYPE_CHECKING:
    from .clause_plan_v2 import SignUnitV2

MAX_CARDINAL_EXCLUSIVE: int = 10**12

QuantityKind = Literal[
    "statutory_ref",
    "phone_hotline",
    "date",
    "time",
    "currency",
    "percentage",
    "dosage",
    "fraction",
    "range",
    "inequality",
    "identifier",
    "cardinal",
]

InequalityKind = Literal["eq", "le", "lt", "ge", "gt", "approx", "range"]

_DIGIT_TO_ZH: tuple[str, ...] = ("零", "一", "二", "三", "四", "五", "六", "七", "八", "九")
_ZH_TO_DIGIT: dict[str, int] = {
    "零": 0, "〇": 0, "一": 1, "二": 2, "兩": 2, "两": 2,
    "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9,
}

# Canonical unit normalization across bilingual ZH + EN documents (supports Cap. 1 Section 10B checks)
_CANONICAL_UNITS: dict[str, str] = {
    # Currencies
    "HK$": "HKD", "HKD": "HKD", "港元": "HKD", "港幣": "HKD", "港币": "HKD", "蚊": "HKD", "元": "HKD", "$": "HKD",
    "US$": "USD", "USD": "USD", "美元": "USD", "美金": "USD",
    "CNY": "CNY", "RMB": "CNY", "¥": "CNY", "人民幣": "CNY", "人民币": "CNY",
    "EUR": "EUR", "€": "EUR", "歐元": "EUR", "歐羅": "EUR", "欧元": "EUR",
    "GBP": "GBP", "£": "GBP", "英鎊": "GBP", "英镑": "GBP",
    "JPY": "JPY", "日圓": "JPY", "日元": "JPY",
    "MOP$": "MOP", "MOP": "MOP", "澳門元": "MOP", "澳門幣": "MOP",
    # Dosages / SI
    "mg": "mg", "毫克": "mg",
    "mcg": "mcg", "ug": "mcg", "µg": "mcg", "微克": "mcg",
    "g": "g", "克": "g",
    "ml": "ml", "mL": "ml", "毫升": "ml",
    "iu": "iu", "IU": "iu",
    "粒": "tablet", "片": "tablet", "tablet": "tablet", "tablets": "tablet", "pill": "tablet", "pills": "tablet",
    # Time / calendar durations
    "日": "day", "天": "day", "工作天": "day", "個工作天": "day", "day": "day", "days": "day",
    "周年": "year", "週年": "year",
    "週": "week", "周": "week", "星期": "week", "week": "week", "weeks": "week",
    "月": "month", "個月": "month", "month": "month", "months": "month",
    "年": "year", "year": "year", "years": "year",
    "小時": "hour", "小时": "hour", "鐘": "hour", "hour": "hour", "hours": "hour",
    "分鐘": "minute", "分钟": "minute", "minute": "minute", "minutes": "minute",
    # General counts
    "次": "time_count", "人": "person", "people": "person", "歲": "age_year", "岁": "age_year",
    "碗": "bowl", "杯": "cup", "匙": "spoon", "個": "count", "个": "count",
    "%": "percent", "百分比": "percent",
}

_CURRENCY_GLOSSES: dict[str, str] = {
    "HKD": "港元",
    "USD": "美元",
    "CNY": "人民幣",
    "EUR": "歐元",
    "GBP": "英鎊",
    "JPY": "日圓",
    "MOP": "澳門元",
}

_UNIT_GLOSSES: dict[str, str] = {
    "mg": "毫克",
    "mcg": "微克",
    "g": "克",
    "ml": "毫升",
    "iu": "國際單位",
    "tablet": "粒",
    "day": "日",
    "week": "星期",
    "month": "月",
    "year": "年",
    "hour": "小時",
    "minute": "分鐘",
    "time_count": "次",
    "person": "人",
    "age_year": "歲",
    "bowl": "碗",
    "cup": "杯",
    "spoon": "匙",
    "percent": "百分比",
}

_INEQUALITY_MAP: dict[str, InequalityKind] = {
    "<=": "le", "≤": "le", "不超過": "le", "不超过": "le", "最多": "le", "上限": "le",
    "at most": "le", "no more than": "le", "not exceeding": "le", "up to": "le",
    ">=": "ge", "≥": "ge", "不少於": "ge", "不少于": "ge", "至少": "ge", "最少": "ge",
    "at least": "ge", "not less than": "ge",
    "<": "lt", "少於": "lt", "少于": "lt", "低於": "lt", "低于": "lt", "未滿": "lt",
    "less than": "lt", "under": "lt",
    ">": "gt", "超過": "gt", "超过": "gt", "多於": "gt", "多于": "gt", "高於": "gt", "高于": "gt", "逾": "gt",
    "more than": "gt", "over": "gt",
    "約": "approx", "约": "approx", "大約": "approx", "大约": "approx", "大概": "approx",
    "about": "approx", "approx": "approx", "approximately": "approx",
}

_INEQUALITY_GLOSS: dict[InequalityKind, tuple[str, ...]] = {
    "eq": (),
    "le": ("最多",),
    "lt": ("少於",),
    "ge": ("至少",),
    "gt": ("超過",),
    "approx": ("大約",),
    "range": (),
}

# Non-numeric Chinese/Cantonese idioms that contain numeral characters and MUST NEVER
# be extracted as cardinal quantities.
NON_NUMERIC_ZH_IDIOMS: frozenset[str] = frozenset({
    "不斷", "不停", "不錯", "不少", "不單止", "不止", "不僅", "不但", "不過",
    "十分", "十足", "十字架", "十字路口",
    "九龍", "九龍塘", "九龍城", "九龍灣",
    "星期一", "星期二", "星期三", "星期四", "星期五", "星期六", "星期日",
    "禮拜一", "禮拜二", "禮拜三", "禮拜四", "禮拜五", "禮拜六", "禮拜日",
    "萬一", "千萬", "萬聖", "萬聖節", "萬能", "萬歲",
    "一般", "一直", "一直以來", "一併", "進一步", "一步步", "一定", "一陣",
    "一起", "一共", "一樣", "一切", "一面", "一邊", "一齊", "一於", "一早",
    "一時", "一下", "一啲", "一點", "一如", "一致", "一旦", "一向", "一律",
    "一貫", "一再", "一概", "一味", "一心", "一舉", "一系列", "一體",
    "百事", "百分比", "百葉", "百科", "百姓", "百貨",
    "千層", "二手", "三文治", "四圍", "五花茶", "六合彩", "八達通",
    "兩邊", "兩岸", "雙方", "兩者", "三思", "四處", "五官",
})

_SCALE_MULT: dict[str, int] = {
    "千": 10**3,
    "萬": 10**4,
    "万": 10**4,
    "億": 10**8,
    "亿": 10**8,
    "million": 10**6,
    "billion": 10**9,
}


class QuantityObligationV2(BaseModel):
    """Zero-float exact rational / literal quantity obligation anchored to canonical_text."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    obligation_id: str = Field(..., min_length=1)
    kind: QuantityKind
    surface: str = Field(..., min_length=1)
    span: CodePointSpan
    value_num: int | None = None
    value_den: int | None = None
    range_hi_num: int | None = None
    range_hi_den: int | None = None
    literal_id: str | None = None
    unit_canonical: str | None = None
    inequality: InequalityKind = "eq"
    glosses: tuple[str, ...] = ()
    numeral_glosses: tuple[str, ...] = ()
    range_hi_glosses: tuple[str, ...] = ()

    @model_validator(mode="after")
    def _validate_rationals(self) -> "QuantityObligationV2":
        if (self.value_num is None) != (self.value_den is None):
            raise ValueError("value_num and value_den must both be set or both None")
        if self.value_den is not None:
            if type(self.value_num) is not int or type(self.value_den) is not int:
                raise ValueError("value_num and value_den must be exact integers (zero floats)")
            if self.value_den <= 0:
                raise ValueError(f"value_den must be positive, got {self.value_den}")
            if math.gcd(abs(self.value_num), self.value_den) != 1:
                raise ValueError(
                    f"Rational {self.value_num}/{self.value_den} must be in lowest terms"
                )
        if (self.range_hi_num is None) != (self.range_hi_den is None):
            raise ValueError("range_hi_num and range_hi_den must both be set or both None")
        if self.range_hi_den is not None:
            if type(self.range_hi_num) is not int or type(self.range_hi_den) is not int:
                raise ValueError("range_hi_num and range_hi_den must be exact integers")
            if self.range_hi_den <= 0:
                raise ValueError(f"range_hi_den must be positive, got {self.range_hi_den}")
            if math.gcd(abs(self.range_hi_num), self.range_hi_den) != 1:
                raise ValueError(
                    f"Range rational {self.range_hi_num}/{self.range_hi_den} must be in lowest terms"
                )
        return self

    @classmethod
    def from_fraction(
        cls,
        *,
        obligation_id: str,
        kind: QuantityKind,
        surface: str,
        span: CodePointSpan,
        value: Fraction | None = None,
        range_hi: Fraction | None = None,
        literal_id: str | None = None,
        unit_canonical: str | None = None,
        inequality: InequalityKind = "eq",
        glosses: Sequence[str] = (),
        numeral_glosses: Sequence[str] = (),
        range_hi_glosses: Sequence[str] = (),
    ) -> "QuantityObligationV2":
        return cls(
            obligation_id=obligation_id,
            kind=kind,
            surface=surface,
            span=span,
            value_num=value.numerator if value is not None else None,
            value_den=value.denominator if value is not None else None,
            range_hi_num=range_hi.numerator if range_hi is not None else None,
            range_hi_den=range_hi.denominator if range_hi is not None else None,
            literal_id=literal_id,
            unit_canonical=unit_canonical,
            inequality=inequality,
            glosses=tuple(glosses),
            numeral_glosses=tuple(numeral_glosses),
            range_hi_glosses=tuple(range_hi_glosses),
        )

    @property
    def value(self) -> Fraction | None:
        if self.value_num is None or self.value_den is None:
            return None
        return Fraction(self.value_num, self.value_den)

    @property
    def range_hi(self) -> Fraction | None:
        if self.range_hi_num is None or self.range_hi_den is None:
            return None
        return Fraction(self.range_hi_num, self.range_hi_den)


# =============================================================================
# THM-NUM-2: Recursive Base-10,000 Bijective HKSL Cardinal Transducer (0..10^12-1)
# =============================================================================


def _decompose_group_9999(
    g: int,
    *,
    is_top_group: bool,
    allow_standalone_100: bool,
) -> list[str]:
    """Decompose ``1 <= g <= 9999`` into canonical HKSL place-value glosses."""
    if g == 100 and allow_standalone_100:
        return ["一百"]

    out: list[str] = []
    thousands = g // 1000
    rem = g % 1000
    hundreds = rem // 100
    rem %= 100
    tens = rem // 10
    ones = rem % 10

    need_zero = False
    if thousands:
        out.extend((_DIGIT_TO_ZH[thousands], "千_UNIT"))
    if hundreds:
        out.extend((_DIGIT_TO_ZH[hundreds], "百_UNIT"))
    elif out and (tens or ones):
        need_zero = True

    if tens:
        if need_zero:
            out.append("零")
            need_zero = False
        if tens == 1 and not out and is_top_group:
            out.append("十")
        else:
            out.extend((_DIGIT_TO_ZH[tens], "十"))
    elif out and ones:
        need_zero = True

    if ones:
        if need_zero:
            out.append("零")
        out.append(_DIGIT_TO_ZH[ones])

    return out


def decompose_hksl_cardinal(n: int) -> tuple[str, ...]:
    """Bijective recursive base-10,000 HKSL cardinal compositor over ``0 <= n < 10**12``.

    Examples:
      - ``0`` -> ``('零',)``
      - ``12`` -> ``('十', '二')``
      - ``56`` -> ``('五', '十', '六')``
      - ``78`` -> ``('七', '十', '八')``
      - ``100`` -> ``('一百',)`` (standalone lexical 100, never used as x100 multiplier)
      - ``123`` -> ``('一', '百_UNIT', '二', '十', '三')``
      - ``100_000`` -> ``('十', '萬_UNIT')``
    """
    if type(n) is not int or n < 0 or n >= MAX_CARDINAL_EXCLUSIVE:
        raise ValueError(f"HKSL cardinal must be an int in [0, 10^12), got {n!r}")

    if n == 0:
        return ("零",)
    if n == 100:
        return ("一百",)

    yi = n // 10**8
    wan = (n % 10**8) // 10**4
    rem = n % 10**4

    out: list[str] = []
    emitted = False
    pending_zero = False

    if yi:
        out.extend(_decompose_group_9999(yi, is_top_group=True, allow_standalone_100=False))
        out.append("億_UNIT")
        emitted = True

    if wan:
        if emitted and wan < 1000:
            out.append("零")
        out.extend(_decompose_group_9999(wan, is_top_group=not emitted, allow_standalone_100=False))
        out.append("萬_UNIT")
        emitted = True
        pending_zero = False
    elif emitted and rem:
        pending_zero = True

    if rem:
        if emitted and (pending_zero or rem < 1000):
            out.append("零")
        out.extend(_decompose_group_9999(rem, is_top_group=not emitted, allow_standalone_100=False))

    return tuple(out)


def parse_hksl_quantity_glosses(glosses: Sequence[str]) -> int:
    """Exact bijective inverse of :func:`decompose_hksl_cardinal` over ``0 <= n < 10**12``.

    Strictly separates standalone ``'一百'`` (100) from multiplicative ``'百_UNIT'`` (x100)
    and rejects malformed or ambiguous gloss sequences (such as ``('一', '一百')`` or bare
    adjacent digits ``('五', '六')``).
    """
    if not glosses:
        raise ValueError("Empty HKSL numeral gloss sequence")
    toks = tuple(glosses)
    if toks == ("零",):
        return 0
    if toks == ("一百",):
        return 100

    total = 0
    section = 0
    current_digit: int | None = None
    last_inner_unit = 10000  # strictly decreasing within a 4-digit group: 1000 > 100 > 10
    seen_yi = False
    seen_wan = False
    prev_was_zero = False

    for idx, tok in enumerate(toks):
        if tok == "一百":
            if current_digit is not None:
                raise ValueError(
                    f"Standalone '一百' cannot follow multiplier digit in {toks!r}; use '百_UNIT'"
                )
            if last_inner_unit <= 100:
                raise ValueError(f"Misplaced standalone '一百' in {toks!r}")
            section += 100
            last_inner_unit = 100
            prev_was_zero = False
            continue

        if tok == "零":
            if idx == 0 or idx == len(toks) - 1 or prev_was_zero or current_digit is not None:
                raise ValueError(f"Malformed '零' placement in {toks!r}")
            prev_was_zero = True
            continue

        if tok in _ZH_TO_DIGIT and tok not in ("零", "〇"):
            if current_digit is not None:
                raise ValueError(f"Adjacent bare digits in cardinal gloss sequence: {toks!r}")
            current_digit = _ZH_TO_DIGIT[tok]
            prev_was_zero = False
            continue

        if tok == "十":
            if last_inner_unit <= 10:
                raise ValueError(f"Duplicate/out-of-order '十' in {toks!r}")
            mult = 1 if current_digit is None else current_digit
            if mult < 1 or mult > 9:
                raise ValueError(f"Invalid '十' multiplier {mult} in {toks!r}")
            section += mult * 10
            current_digit = None
            last_inner_unit = 10
            prev_was_zero = False
            continue

        if tok == "百_UNIT":
            if current_digit is None or current_digit < 1 or current_digit > 9:
                raise ValueError(f"'百_UNIT' requires a preceding digit 1..9 in {toks!r}")
            if last_inner_unit <= 100:
                raise ValueError(f"Duplicate/out-of-order '百_UNIT' in {toks!r}")
            section += current_digit * 100
            current_digit = None
            last_inner_unit = 100
            prev_was_zero = False
            continue

        if tok == "千_UNIT":
            if current_digit is None or current_digit < 1 or current_digit > 9:
                raise ValueError(f"'千_UNIT' requires a preceding digit 1..9 in {toks!r}")
            if last_inner_unit <= 1000:
                raise ValueError(f"Duplicate/out-of-order '千_UNIT' in {toks!r}")
            section += current_digit * 1000
            current_digit = None
            last_inner_unit = 1000
            prev_was_zero = False
            continue

        if tok == "萬_UNIT":
            if seen_wan:
                raise ValueError(f"Duplicate '萬_UNIT' in {toks!r}")
            if current_digit is not None:
                section += current_digit
                current_digit = None
            if section <= 0 or section > 9999:
                raise ValueError(f"Invalid section {section} before '萬_UNIT' in {toks!r}")
            total += section * 10**4
            section = 0
            last_inner_unit = 10000
            seen_wan = True
            prev_was_zero = False
            continue

        if tok == "億_UNIT":
            if seen_yi or seen_wan:
                raise ValueError(f"Duplicate or out-of-order '億_UNIT' in {toks!r}")
            if current_digit is not None:
                section += current_digit
                current_digit = None
            if section <= 0 or section > 9999:
                raise ValueError(f"Invalid section {section} before '億_UNIT' in {toks!r}")
            total += section * 10**8
            section = 0
            last_inner_unit = 10000
            seen_yi = True
            prev_was_zero = False
            continue

        raise ValueError(f"Unexpected token {tok!r} in HKSL cardinal gloss sequence {toks!r}")

    if current_digit is not None:
        section += current_digit
    total += section

    if total < 0 or total >= MAX_CARDINAL_EXCLUSIVE:
        raise ValueError(f"Parsed HKSL quantity {total} outside [0, 10^12)")
    return total


def digits_to_hksl_glosses(digits: str) -> tuple[str, ...]:
    """Convert an identifier digit/alphanumeric string digit-by-digit preserving leading zeros."""
    if not digits:
        raise ValueError("Identifier digit string cannot be empty")
    out: list[str] = []
    for ch in digits:
        if ch.isdigit():
            out.append(_DIGIT_TO_ZH[int(ch)])
        elif ch.isalpha():
            out.append(ch.upper())
        elif ch == "+":
            out.append("加")
    if not out:
        raise ValueError(f"No transducible characters in identifier {digits!r}")
    return tuple(out)


def parse_hksl_digit_glosses(glosses: Sequence[str]) -> str:
    """Inverse of :func:`digits_to_hksl_glosses` preserving leading zeros."""
    out: list[str] = []
    for tok in glosses:
        if tok in _ZH_TO_DIGIT:
            out.append(str(_ZH_TO_DIGIT[tok]))
        elif tok == "加":
            out.append("+")
        elif len(tok) == 1 and tok.isascii() and tok.isalpha():
            out.append(tok.upper())
        else:
            raise ValueError(f"Unexpected token {tok!r} in digit identifier sequence {glosses!r}")
    return "".join(out)


def _exact_decimal_parts(value: Fraction) -> tuple[bool, int, str] | None:
    """Return ``(is_neg, whole_int, frac_digits)`` iff ``value`` has a finite base-10 expansion."""
    is_neg = value < 0
    num = abs(value.numerator)
    den = value.denominator
    k2 = 0
    while den % 2 == 0:
        den //= 2
        k2 += 1
    k5 = 0
    while den % 5 == 0:
        den //= 5
        k5 += 1
    if den != 1:
        return None
    scale = max(k2, k5)
    if scale == 0:
        return (is_neg, num, "")
    scaled = num * (2 ** (scale - k2)) * (5 ** (scale - k5))
    pow10 = 10**scale
    whole = scaled // pow10
    frac = str(scaled % pow10).zfill(scale).rstrip("0")
    return (is_neg, whole, frac)


def decompose_hksl_rational(
    value: Fraction,
    *,
    prefer_fraction: bool = False,
) -> tuple[str, ...]:
    """Compose an exact rational ``Fraction`` into bijective HKSL glosses with zero floats."""
    is_neg = value < 0
    abs_val = abs(value)
    prefix = ("負",) if is_neg else ()

    if prefer_fraction and abs_val.denominator > 1:
        return (
            prefix
            + decompose_hksl_cardinal(abs_val.denominator)
            + ("分之",)
            + decompose_hksl_cardinal(abs_val.numerator)
        )

    dec = _exact_decimal_parts(abs_val)
    if dec is not None:
        _, whole, frac_digits = dec
        if not frac_digits:
            return prefix + decompose_hksl_cardinal(whole)
        return prefix + decompose_hksl_cardinal(whole) + ("點",) + digits_to_hksl_glosses(frac_digits)

    return (
        prefix
        + decompose_hksl_cardinal(abs_val.denominator)
        + ("分之",)
        + decompose_hksl_cardinal(abs_val.numerator)
    )


def parse_hksl_signed_decimal_glosses(glosses: Sequence[str]) -> Fraction:
    """Exact inverse of :func:`decompose_hksl_rational` (integers, decimals, fractions, signed)."""
    if not glosses:
        raise ValueError("Empty rational gloss sequence")
    toks = list(glosses)
    sign = 1
    if toks[0] == "負":
        sign = -1
        toks = toks[1:]
    if not toks:
        raise ValueError("Lone '負' without quantity")

    if "分之" in toks:
        idx = toks.index("分之")
        den = parse_hksl_quantity_glosses(toks[:idx])
        num = parse_hksl_quantity_glosses(toks[idx + 1 :])
        if den <= 0:
            raise ValueError(f"Non-positive fraction denominator {den}")
        return Fraction(sign * num, den)

    if "點" in toks:
        idx = toks.index("點")
        whole = parse_hksl_quantity_glosses(toks[:idx])
        frac_str = parse_hksl_digit_glosses(toks[idx + 1 :])
        if not frac_str or not frac_str.isdigit():
            raise ValueError(f"Invalid fractional digits in {glosses!r}")
        return sign * (Fraction(whole) + Fraction(int(frac_str), 10 ** len(frac_str)))

    return Fraction(sign * parse_hksl_quantity_glosses(toks), 1)


# =============================================================================
# HK Cantonese & Chinese Numeral Text Parser (廿/卅/卌 + 兩萬五 / 二百五 / 一千二)
# =============================================================================

_ZH_UNIT_VAL: dict[str, int] = {
    "十": 10, "百": 100, "千": 1000, "萬": 10**4, "万": 10**4, "億": 10**8, "亿": 10**8,
}


def parse_chinese_cardinal(text: str) -> int | None:
    """Parse Chinese & HK Cantonese cardinal numerals up to ``10**12 - 1``.

    Supports:
      - Cantonese shorthands ``廿`` (20), ``卅`` (30), ``卌`` (40)
      - Cantonese trailing-unit ellipsis: ``兩萬五`` -> 25000, ``二百五`` -> 250, ``一千二`` -> 1200
      - Explicit zero cancels ellipsis: ``二百零五`` -> 205, ``一千零二`` -> 1002
    """
    s = text.strip()
    if not s:
        return None

    # Expand Cantonese 20/30/40 contractions cleanly before place-value parsing
    expanded = (
        s.replace("廿", "二十")
        .replace("卅", "三十")
        .replace("卌", "四十")
    )

    # Pure bare digits: single digit ok, multi-digit bare string is identifier not cardinal
    if all(ch in _ZH_TO_DIGIT for ch in expanded):
        if len(expanded) == 1:
            return _ZH_TO_DIGIT[expanded]
        return None

    if not all(ch in _ZH_TO_DIGIT or ch in _ZH_UNIT_VAL for ch in expanded):
        return None

    total = 0
    section = 0
    current_digit: int | None = None
    last_unit_scale: int | None = None
    saw_zero_since_unit = False

    for ch in expanded:
        if ch in ("零", "〇"):
            if current_digit is not None:
                return None
            saw_zero_since_unit = True
            continue

        if ch in _ZH_TO_DIGIT:
            if current_digit is not None:
                return None
            current_digit = _ZH_TO_DIGIT[ch]
            continue

        unit = _ZH_UNIT_VAL[ch]
        if unit >= 10**4:
            if current_digit is not None:
                section += current_digit
                current_digit = None
            if section == 0:
                if ch in ("萬", "万", "億", "亿"):
                    return None
            total += section * unit
            section = 0
            last_unit_scale = unit
            saw_zero_since_unit = False
        else:
            mult = 1 if (current_digit is None and ch == "十") else current_digit
            if mult is None:
                return None
            section += mult * unit
            current_digit = None
            last_unit_scale = unit
            saw_zero_since_unit = False

    if current_digit is not None:
        # Cantonese shorthand ellipsis: e.g. 兩萬五 (25000), 二百五 (250), 一千二 (1200),
        # while 二百零五 (saw_zero_since_unit=True) stays 205!
        if (
            not saw_zero_since_unit
            and last_unit_scale in (100, 1000, 10**4, 10**8)
            and current_digit > 0
        ):
            extra = current_digit * (last_unit_scale // 10)
            if last_unit_scale >= 10**4:
                total += extra
            else:
                section += extra
        else:
            section += current_digit

    val = total + section
    return val if 0 <= val < MAX_CARDINAL_EXCLUSIVE else None


def _parse_arabic_fraction(num_str: str, scale_str: str | None = None) -> Fraction:
    cleaned = num_str.replace(",", "").strip()
    val = Fraction(cleaned)
    if scale_str:
        mult = _SCALE_MULT.get(scale_str.lower(), _SCALE_MULT.get(scale_str, 1))
        val *= mult
    return val


def _parse_chinese_decimal(text: str) -> Fraction | None:
    s = text.strip()
    if "點" in s or "点" in s:
        sep = "點" if "點" in s else "点"
        whole_s, frac_s = s.split(sep, 1)
        whole = parse_chinese_cardinal(whole_s)
        if whole is None or not frac_s or not all(ch in _ZH_TO_DIGIT for ch in frac_s):
            return None
        frac_digits = "".join(str(_ZH_TO_DIGIT[ch]) for ch in frac_s)
        return Fraction(whole) + Fraction(int(frac_digits), 10 ** len(frac_digits))
    val = parse_chinese_cardinal(s)
    return Fraction(val, 1) if val is not None else None


def _is_non_numeric_idiom_span(text: str, lo: int, hi: int) -> bool:
    win_lo = max(0, lo - 4)
    win_hi = min(len(text), hi + 4)
    window = text[win_lo:win_hi]
    for idiom in NON_NUMERIC_ZH_IDIOMS:
        pos = window.find(idiom)
        while pos != -1:
            i_lo = win_lo + pos
            i_hi = i_lo + len(idiom)
            if max(lo, i_lo) < min(hi, i_hi):
                return True
            pos = window.find(idiom, pos + 1)
    return False


# =============================================================================
# Priority-Ordered Typed Quantity Extractor (9 Tiers)
# =============================================================================

_INEQ_PREFIX_PATTERN = (
    r"(?:<=|>=|≤|≥|<|>|不超過|不超过|最多|上限|不少於|不少于|至少|最少|超過|超过|多於|多于|少於|少于|低於|低于|高於|高于|逾|大約|大约|大概|約|约|"
    r"at\s+most|no\s+more\s+than|not\s+exceeding|up\s+to|at\s+least|not\s+less\s+than|less\s+than|more\s+than|about|approx\.?)"
)

# Tier 1: Statutory refs
_STATUTORY_RE = re.compile(
    r"(?:Cap\.?\s*\d+[A-Z]?(?:\s*,\s*(?:Section|Sec\.?|s\.?)\s*\d+[A-Z]?(?:\(\d+\))?)?)"
    r"|(?:(?:Section|Sec\.?|Article|Regulation)\s*\d+[A-Z]?(?:\(\d+\))?)"
    r"|(?:第\s*(?:\d+[A-Z]?(?:\(\d+\))?|[一二三四五六七八九十百千]+[A-Z]?)\s*(?:條|章|節|款)(?:[A-Z])?)",
    re.IGNORECASE,
)

# Tier 2: Phones / hotlines
_PHONE_INTL_RE = re.compile(
    r"(?<![\d+])(?:\+852[\s\-]?|\(852\)[\s\-]?|852[\s\-])([2356789]\d{3}[\s\-]?\d{4})(?!\d)"
)
_PHONE_LOCAL_RE = re.compile(
    r"(?:(?:電話|熱線|致電|聯絡|hotline|tel|phone)\s*[:：]?\s*)([2356789]\d{3}[\s\-]?\d{4})(?!\d)",
    re.IGNORECASE,
)
_HOTLINE_RE = re.compile(
    r"(?<![\dA-Za-z$¥€£.,\-])(999|1823|18222|182182|18288)(?![\dA-Za-z,%毫克元蚊日號樓室.萬万億亿千])"
)

# Tier 3: Dates
_DATE_ISO_RE = re.compile(r"(?<!\d)((?:19|20)\d{2})-(0?[1-9]|1[0-2])-(0?[1-9]|[12]\d|3[01])(?!\d)")
_DATE_DMY_RE = re.compile(r"(?<!\d)(0?[1-9]|[12]\d|3[01])/(0?[1-9]|1[0-2])/((?:19|20)\d{2})(?!\d)")
_DATE_ZH_YMD_RE = re.compile(
    r"(\d{4}|[零〇一二三四五六七八九]{4})年\s*"
    r"(\d{1,2}|[一二三四五六七八九十]{1,3})月\s*"
    r"(\d{1,2}|[一二三四五六七八九十廿卅]{1,3})([日號号])"
)
_DATE_ZH_MD_RE = re.compile(
    r"(?<![\d一二三四五六七八九十])(\d{1,2}|[一二三四五六七八九十]{1,3})月\s*"
    r"(\d{1,2}|[一二三四五六七八九十廿卅]{1,3})([日號号])"
)

# Tier 4: Times
_TIME_COLON_RE = re.compile(
    r"(?<!\d)(\d{1,2}):(\d{2})(?:\s*(a\.?m\.?|p\.?m\.?))?(?!\d)",
    re.IGNORECASE,
)
_TIME_ZH_RE = re.compile(
    r"(朝早|早上|上午|中午|下晝|下午|傍晚|晚上|夜晚|凌晨)?\s*"
    r"(\d{1,2}|[零一二兩两三四五六七八九十]{1,3})[點点]"
    r"(半|正|(?:\d{1,2}|[零一二三四五六七八九十]{1,3})分(?:鐘|钟)?)?"
)

# Tier 5: Multi-currency (with optional preceding inequality)
_CURR_PREFIX_RE = re.compile(
    rf"(?:(?P<ineq>{_INEQ_PREFIX_PATTERN})\s*)?"
    r"(?P<curr>HK\$|HKD|US\$|USD|CNY|RMB|EUR|GBP|JPY|MOP\$|MOP|€|£|¥|\$)\s*"
    r"(?P<num>\d{1,3}(?:,\d{3})+|\d+)(?:\.(?P<frac>\d+))?\s*"
    r"(?P<scale>萬|万|億|亿|千|million|billion)?",
    re.IGNORECASE,
)
_CURR_ARABIC_SUFFIX_RE = re.compile(
    rf"(?:(?P<ineq>{_INEQ_PREFIX_PATTERN})\s*)?"
    r"(?<![\d.,])(?P<num>\d{1,3}(?:,\d{3})+|\d+)(?:\.(?P<frac>\d+))?\s*"
    r"(?P<scale>萬|万|億|亿|千)?\s*"
    r"(?P<curr>港元|港幣|港币|蚊|美元|美金|人民幣|人民币|歐元|歐羅|英鎊|日圓|日元|澳門元|澳門幣|HKD|USD|CNY|RMB|元)"
)
_CURR_ZH_SUFFIX_RE = re.compile(
    rf"(?:(?P<ineq>{_INEQ_PREFIX_PATTERN})\s*)?"
    r"(?P<num>[零〇一二兩两三四五六七八九十廿卅卌百千萬万億亿]+)\s*"
    r"(?P<curr>港元|港幣|港币|蚊|美元|美金|人民幣|人民币|歐元|英鎊|日圓|澳門元|元)"
)

# Tier 6: Percentages / dosages / fractions
_PCT_ARABIC_RE = re.compile(
    rf"(?:(?P<ineq>{_INEQ_PREFIX_PATTERN})\s*)?"
    r"(?<![\d])(?P<num>-?\d{1,3}(?:,\d{3})*(?:\.\d+)?|-?\d+(?:\.\d+)?)\s*%"
)
_PCT_ZH_RE = re.compile(
    rf"(?:(?P<ineq>{_INEQ_PREFIX_PATTERN})\s*)?"
    r"(?P<neg>負|负)?百分之(?P<num>[零〇一二兩两三四五六七八九十廿卅卌百千點点]+)"
)
_FRAC_ARABIC_RE = re.compile(
    r"(?<!\d)(\d+)\s*/\s*(\d+)\s*(粒|片|匙|杯|碗|毫升|毫克|克|小時|日|天|tablets?|pills?)?",
    re.IGNORECASE,
)
_FRAC_ZH_RE = re.compile(
    r"([一二兩两三四五六七八九十]+)分之([一二兩两三四五六七八九十]+)\s*(粒|片|匙|杯|碗)?"
)
_DOSAGE_ARABIC_RE = re.compile(
    rf"(?:(?P<ineq>{_INEQ_PREFIX_PATTERN})\s*)?"
    r"(?<!\d)(?P<num>\d+(?:\.\d+)?)\s*(?P<unit>mg|mcg|ug|µg|ml|mL|iu|IU|g|毫克|微克|毫升|克|粒|片)(?![A-Za-z])"
)
_DOSAGE_ZH_RE = re.compile(
    rf"(?:(?P<ineq>{_INEQ_PREFIX_PATTERN})\s*)?"
    r"(?P<num>[零一二兩两三四五六七八九十百點点]+)\s*(?P<unit>毫克|微克|毫升|粒|片)"
)

# Tier 7: Ranges & non-currency inequalities
_RANGE_ARABIC_RE = re.compile(
    r"(?<!\d)(\d+(?:\.\d+)?)\s*(?:-|–|—|~|至|到|\bto\b)\s*(\d+(?:\.\d+)?)\s*"
    r"(個工作天|工作天|周年|週年|日|天|週(?!年)|周(?!年)|星期|個月|月|年|小時|分鐘|次|粒|人|歲|days?|hours?|minutes?|weeks?|months?|years?)?",
    re.IGNORECASE,
)
_RANGE_ZH_RE = re.compile(
    r"([一二兩两三四五六七八九十廿卅]+)\s*(?:至|到)\s*([一二兩两三四五六七八九十廿卅]+)\s*"
    r"(個工作天|工作天|周年|週年|日|天|週(?!年)|周(?!年)|星期|個月|月|年|小時|分鐘|次|粒|人|歲)?"
)
_INEQ_GENERAL_RE = re.compile(
    rf"(?P<ineq>{_INEQ_PREFIX_PATTERN})\s*"
    r"(?P<num>\d{1,3}(?:,\d{3})*(?:\.\d+)?|\d+(?:\.\d+)?|[一二兩两三四五六七八九十廿卅卌百千萬万億亿]+)\s*"
    r"(?P<scale>萬|万|億|亿|千)?\s*"
    r"(?P<unit>個工作天|工作天|周年|週年|日|天|週(?!年)|周(?!年)|星期|個月|月|年|小時|分鐘|次|粒|人|歲|days?|hours?|minutes?|weeks?|months?|years?|people)?",
    re.IGNORECASE,
)

# Tier 8: Multi-digit IDs (digit-by-digit preserving leading zeros)
_ID_BUS_RE = re.compile(
    r"(?:(巴士|路線|小巴|城巴|九巴|新巴|bus|route)\s*([0-9]+[A-Z]?)\s*(號|号|線|线)?)"
    r"|(?:([0-9]+[A-Z]?)\s*(號|号)(巴士|線|线|窗口|櫃位|閘口|月台))",
    re.IGNORECASE,
)
_ID_ROOM_FLOOR_RE = re.compile(
    r"(?<!\d)([0-9]+[A-Z]?)\s*(室|房|號房|樓|楼|座|號舖|號位|/F)"
    r"|(?:(Room|Flat|Unit|Floor|No\.?|編號|代碼|代號)\s*#?\s*(0*\d+[A-Z]?))",
    re.IGNORECASE,
)
_ID_LEADING_ZERO_RE = re.compile(r"(?<![\d.A-Za-z])(0\d+)(?![\d.])")

# Tier 9: Arbitrary-scale cardinals + HK Cantonese shorthands
_CARDINAL_ARABIC_RE = re.compile(
    r"(?<![\d.,\-])(?P<num>\d{1,3}(?:,\d{3})+|\d+)(?:\.(?P<frac>\d+))?\s*"
    r"(?P<scale>萬|万|億|亿|千|million|billion)?\s*"
    r"(?P<unit>個工作天|工作天|周年|週年|日|天|週(?!年)|周(?!年)|星期|個月|月|年|小時|分鐘|次|人|歲|碗|杯|個|个|days?|hours?|minutes?|weeks?|months?|years?|people)?",
    re.IGNORECASE,
)
_CARDINAL_ZH_RE = re.compile(
    r"(?<![零〇一二兩两三四五六七八九十廿卅卌百千萬万億亿])"
    r"(?P<num>[零〇一二兩两三四五六七八九十廿卅卌百千萬万億亿]{1,16})"
    r"(?P<unit>周年|週年|日|天|週(?!年)|周(?!年)|星期|個月|月|年|小時|分鐘|次|人|歲|碗|杯)?"
)


def _normalize_inequality(raw: str | None) -> InequalityKind:
    if not raw:
        return "eq"
    key = re.sub(r"\s+", " ", raw.strip().lower()).rstrip(".")
    return _INEQUALITY_MAP.get(key, _INEQUALITY_MAP.get(raw.strip(), "eq"))


def _parse_date_component(raw: str) -> int | None:
    if raw.isdigit():
        return int(raw)
    if all(ch in _ZH_TO_DIGIT for ch in raw) and len(raw) == 4:
        return int("".join(str(_ZH_TO_DIGIT[ch]) for ch in raw))
    return parse_chinese_cardinal(raw)


def _statutory_glosses(surface: str) -> tuple[str, ...]:
    out: list[str] = []
    if "Cap" in surface or "cap" in surface or "章" in surface:
        out.append("第")
    for token in re.findall(r"\d+|[A-Za-z]+|[第條章節款]", surface):
        if token.isdigit():
            out.extend(digits_to_hksl_glosses(token))
        elif token.lower() in ("cap", "chapter"):
            out.append("章")
        elif token.lower() in ("section", "sec", "s"):
            out.append("條")
        elif token.lower() in ("article", "regulation"):
            out.append("條")
        elif token in ("第", "條", "章", "節", "款"):
            out.append(token)
        else:
            out.append(token.upper())
    return tuple(out) if out else (surface,)


def extract_quantities(
    text: str,
    *,
    base_offset: int = 0,
) -> tuple[QuantityObligationV2, ...]:
    """Extract all typed quantity/identifier obligations in 9-tier priority order."""
    occupied: list[tuple[int, int]] = []
    obligations: list[QuantityObligationV2] = []
    seq = 0

    def overlaps(lo: int, hi: int) -> bool:
        return any(max(lo, s) < min(hi, e) for s, e in occupied)

    def add(
        *,
        kind: QuantityKind,
        lo: int,
        hi: int,
        value: Fraction | None = None,
        range_hi: Fraction | None = None,
        literal_id: str | None = None,
        unit_canonical: str | None = None,
        inequality: InequalityKind = "eq",
        glosses: Sequence[str] = (),
        numeral_glosses: Sequence[str] = (),
        range_hi_glosses: Sequence[str] = (),
    ) -> None:
        nonlocal seq
        if lo >= hi or overlaps(lo, hi):
            return
        seq += 1
        occupied.append((lo, hi))
        obligations.append(
            QuantityObligationV2.from_fraction(
                obligation_id=f"q_{base_offset + lo}_{base_offset + hi}",
                kind=kind,
                surface=text[lo:hi],
                span=CodePointSpan(lo=base_offset + lo, hi=base_offset + hi),
                value=value,
                range_hi=range_hi,
                literal_id=literal_id,
                unit_canonical=unit_canonical,
                inequality=inequality,
                glosses=glosses,
                numeral_glosses=numeral_glosses,
                range_hi_glosses=range_hi_glosses,
            )
        )

    # --- Tier 1: Statutory references ---
    for m in _STATUTORY_RE.finditer(text):
        lo, hi = m.span()
        surf = m.group(0).strip()
        glosses = _statutory_glosses(surf)
        add(
            kind="statutory_ref",
            lo=lo,
            hi=hi,
            literal_id=surf,
            unit_canonical="statutory_ref",
            glosses=glosses,
            numeral_glosses=glosses,
        )

    # --- Tier 2: Phones / hotlines ---
    for m in _PHONE_INTL_RE.finditer(text):
        lo, hi = m.span()
        raw = m.group(0)
        digits = "".join(ch for ch in raw if ch.isdigit())
        lit = ("+" + digits) if raw.strip().startswith("+") else digits
        ng = digits_to_hksl_glosses(lit)
        add(
            kind="phone_hotline",
            lo=lo,
            hi=hi,
            literal_id=lit,
            unit_canonical="phone",
            glosses=("電話",) + ng,
            numeral_glosses=ng,
        )
    for m in _PHONE_LOCAL_RE.finditer(text):
        lo, hi = m.span(1)
        digits = "".join(ch for ch in m.group(1) if ch.isdigit())
        ng = digits_to_hksl_glosses(digits)
        add(
            kind="phone_hotline",
            lo=lo,
            hi=hi,
            literal_id=digits,
            unit_canonical="phone",
            glosses=("電話",) + ng,
            numeral_glosses=ng,
        )
    for m in _HOTLINE_RE.finditer(text):
        lo, hi = m.span(1)
        digits = m.group(1)
        ng = digits_to_hksl_glosses(digits)
        add(
            kind="phone_hotline",
            lo=lo,
            hi=hi,
            literal_id=digits,
            unit_canonical="hotline",
            glosses=ng,
            numeral_glosses=ng,
        )

    # --- Tier 3: Dates ---
    for m in _DATE_ISO_RE.finditer(text):
        lo, hi = m.span()
        y, mo, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if 1 <= mo <= 12 and 1 <= d <= 31:
            lit = f"{y:04d}-{mo:02d}-{d:02d}"
            g = digits_to_hksl_glosses(f"{y:04d}") + ("年",) + decompose_hksl_cardinal(mo) + ("月",) + decompose_hksl_cardinal(d) + ("日",)
            add(kind="date", lo=lo, hi=hi, literal_id=lit, unit_canonical="date_ymd", glosses=g, numeral_glosses=g)

    for m in _DATE_DMY_RE.finditer(text):
        lo, hi = m.span()
        d, mo, y = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if 1 <= mo <= 12 and 1 <= d <= 31:
            lit = f"{y:04d}-{mo:02d}-{d:02d}"
            g = digits_to_hksl_glosses(f"{y:04d}") + ("年",) + decompose_hksl_cardinal(mo) + ("月",) + decompose_hksl_cardinal(d) + ("日",)
            add(kind="date", lo=lo, hi=hi, literal_id=lit, unit_canonical="date_ymd", glosses=g, numeral_glosses=g)

    for m in _DATE_ZH_YMD_RE.finditer(text):
        lo, hi = m.span()
        y = _parse_date_component(m.group(1))
        mo = _parse_date_component(m.group(2))
        d = _parse_date_component(m.group(3))
        if y is not None and mo is not None and d is not None and 1 <= mo <= 12 and 1 <= d <= 31:
            lit = f"{y:04d}-{mo:02d}-{d:02d}"
            day_u = "號" if m.group(4) in ("號", "号") else "日"
            g = digits_to_hksl_glosses(f"{y:04d}") + ("年",) + decompose_hksl_cardinal(mo) + ("月",) + decompose_hksl_cardinal(d) + (day_u,)
            add(kind="date", lo=lo, hi=hi, literal_id=lit, unit_canonical="date_ymd", glosses=g, numeral_glosses=g)

    for m in _DATE_ZH_MD_RE.finditer(text):
        lo, hi = m.span()
        mo = _parse_date_component(m.group(1))
        d = _parse_date_component(m.group(2))
        if mo is not None and d is not None and 1 <= mo <= 12 and 1 <= d <= 31:
            lit = f"{mo:02d}-{d:02d}"
            day_u = "號" if m.group(3) in ("號", "号") else "日"
            g = decompose_hksl_cardinal(mo) + ("月",) + decompose_hksl_cardinal(d) + (day_u,)
            add(kind="date", lo=lo, hi=hi, literal_id=lit, unit_canonical="date_md", glosses=g, numeral_glosses=g)

    # --- Tier 4: Times ---
    for m in _TIME_COLON_RE.finditer(text):
        lo, hi = m.span()
        hh, mm = int(m.group(1)), int(m.group(2))
        ampm = (m.group(3) or "").lower().replace(".", "")
        if ampm == "pm" and 1 <= hh <= 11:
            hh += 12
        elif ampm == "am" and hh == 12:
            hh = 0
        if 0 <= hh <= 23 and 0 <= mm <= 59:
            val = Fraction(hh * 60 + mm, 60)
            g_list = list(decompose_hksl_cardinal(hh)) + ["點"]
            if mm == 30:
                g_list.append("半")
            elif mm > 0:
                g_list.extend(decompose_hksl_cardinal(mm))
                g_list.append("分鐘")
            add(
                kind="time",
                lo=lo,
                hi=hi,
                value=val,
                literal_id=f"{hh:02d}:{mm:02d}",
                unit_canonical="time_hm",
                glosses=g_list,
                numeral_glosses=g_list,
            )

    for m in _TIME_ZH_RE.finditer(text):
        lo, hi = m.span()
        if overlaps(lo, hi):
            continue
        period = m.group(1) or ""
        hr_raw = m.group(2)
        min_raw = m.group(3) or ""
        # Avoid matching non-numeric "一點" ("a bit") when no period and no half/minutes
        if hr_raw == "一" and not period and not min_raw:
            continue
        hh = int(hr_raw) if hr_raw.isdigit() else parse_chinese_cardinal(hr_raw)
        if hh is None or not (0 <= hh <= 24):
            continue
        mm = 0
        if min_raw == "半":
            mm = 30
        elif min_raw and min_raw != "正":
            m_clean = re.sub(r"分(?:鐘|钟)?$", "", min_raw)
            mm_parsed = int(m_clean) if m_clean.isdigit() else parse_chinese_cardinal(m_clean)
            if mm_parsed is None or not (0 <= mm_parsed <= 59):
                continue
            mm = mm_parsed
        hh_24 = hh + 12 if (period in ("下晝", "下午", "傍晚", "晚上", "夜晚") and 1 <= hh <= 11) else hh
        val = Fraction(hh_24 * 60 + mm, 60)
        g_list: list[str] = []
        if period in ("下晝", "下午"):
            g_list.append("下午")
        elif period in ("朝早", "早上", "上午"):
            g_list.append("早上")
        elif period in ("晚上", "夜晚", "傍晚"):
            g_list.append("晚上")
        elif period == "中午":
            g_list.append("中午")
        g_list.extend(decompose_hksl_cardinal(hh))
        g_list.append("點")
        if mm == 30:
            g_list.append("半")
        elif mm > 0:
            g_list.extend(decompose_hksl_cardinal(mm))
            g_list.append("分鐘")
        add(
            kind="time",
            lo=lo,
            hi=hi,
            value=val,
            literal_id=f"{hh_24:02d}:{mm:02d}",
            unit_canonical="time_hm",
            glosses=g_list,
            numeral_glosses=g_list,
        )

    # --- Tier 5: Multi-currency ---
    for m in _CURR_PREFIX_RE.finditer(text):
        lo, hi = m.span()
        ineq = _normalize_inequality(m.group("ineq"))
        curr_raw = m.group("curr").upper()
        unit = _CANONICAL_UNITS.get(curr_raw, _CANONICAL_UNITS.get(m.group("curr"), "HKD"))
        num_s = m.group("num") + (f".{m.group('frac')}" if m.group("frac") else "")
        val = _parse_arabic_fraction(num_s, m.group("scale"))
        if val >= MAX_CARDINAL_EXCLUSIVE:
            continue
        ng = decompose_hksl_rational(val)
        g = _INEQUALITY_GLOSS[ineq] + ng + (_CURRENCY_GLOSSES[unit],)
        add(
            kind="currency",
            lo=lo,
            hi=hi,
            value=val,
            unit_canonical=unit,
            inequality=ineq,
            glosses=g,
            numeral_glosses=ng,
        )

    for m in _CURR_ARABIC_SUFFIX_RE.finditer(text):
        lo, hi = m.span()
        ineq = _normalize_inequality(m.group("ineq"))
        curr_raw = m.group("curr")
        unit = _CANONICAL_UNITS.get(curr_raw, _CANONICAL_UNITS.get(curr_raw.upper(), "HKD"))
        num_s = m.group("num") + (f".{m.group('frac')}" if m.group("frac") else "")
        val = _parse_arabic_fraction(num_s, m.group("scale"))
        if val >= MAX_CARDINAL_EXCLUSIVE:
            continue
        ng = decompose_hksl_rational(val)
        g = _INEQUALITY_GLOSS[ineq] + ng + (_CURRENCY_GLOSSES[unit],)
        add(
            kind="currency",
            lo=lo,
            hi=hi,
            value=val,
            unit_canonical=unit,
            inequality=ineq,
            glosses=g,
            numeral_glosses=ng,
        )

    for m in _CURR_ZH_SUFFIX_RE.finditer(text):
        lo, hi = m.span()
        val_int = parse_chinese_cardinal(m.group("num"))
        if val_int is None:
            continue
        ineq = _normalize_inequality(m.group("ineq"))
        unit = _CANONICAL_UNITS.get(m.group("curr"), "HKD")
        val = Fraction(val_int, 1)
        ng = decompose_hksl_cardinal(val_int)
        g = _INEQUALITY_GLOSS[ineq] + ng + (_CURRENCY_GLOSSES[unit],)
        add(
            kind="currency",
            lo=lo,
            hi=hi,
            value=val,
            unit_canonical=unit,
            inequality=ineq,
            glosses=g,
            numeral_glosses=ng,
        )

    # --- Tier 6: Percentages, fractions, dosages ---
    for m in _PCT_ARABIC_RE.finditer(text):
        lo, hi = m.span()
        ineq = _normalize_inequality(m.group("ineq"))
        val = _parse_arabic_fraction(m.group("num"))
        ng = decompose_hksl_rational(val)
        g = _INEQUALITY_GLOSS[ineq] + ng + ("百分比",)
        add(
            kind="percentage",
            lo=lo,
            hi=hi,
            value=val,
            unit_canonical="percent",
            inequality=ineq,
            glosses=g,
            numeral_glosses=ng,
        )

    for m in _PCT_ZH_RE.finditer(text):
        lo, hi = m.span()
        ineq = _normalize_inequality(m.group("ineq"))
        val = _parse_chinese_decimal(m.group("num"))
        if val is None:
            continue
        if m.group("neg"):
            val = -val
        ng = decompose_hksl_rational(val)
        g = _INEQUALITY_GLOSS[ineq] + ng + ("百分比",)
        add(
            kind="percentage",
            lo=lo,
            hi=hi,
            value=val,
            unit_canonical="percent",
            inequality=ineq,
            glosses=g,
            numeral_glosses=ng,
        )

    for m in _FRAC_ARABIC_RE.finditer(text):
        lo, hi = m.span()
        num, den = int(m.group(1)), int(m.group(2))
        if den <= 0:
            continue
        val = Fraction(num, den)
        unit_raw = m.group(3)
        unit = _CANONICAL_UNITS.get(unit_raw.lower() if unit_raw else "", _CANONICAL_UNITS.get(unit_raw or "", None))
        ng = decompose_hksl_rational(val, prefer_fraction=True)
        u_gloss = (_UNIT_GLOSSES[unit],) if unit and unit in _UNIT_GLOSSES else ()
        add(
            kind="fraction",
            lo=lo,
            hi=hi,
            value=val,
            unit_canonical=unit,
            glosses=ng + u_gloss,
            numeral_glosses=ng,
        )

    for m in _FRAC_ZH_RE.finditer(text):
        lo, hi = m.span()
        den = parse_chinese_cardinal(m.group(1))
        num = parse_chinese_cardinal(m.group(2))
        if not den or num is None or den <= 0:
            continue
        val = Fraction(num, den)
        unit_raw = m.group(3)
        unit = _CANONICAL_UNITS.get(unit_raw or "", None)
        ng = decompose_hksl_rational(val, prefer_fraction=True)
        u_gloss = (_UNIT_GLOSSES[unit],) if unit and unit in _UNIT_GLOSSES else ()
        add(
            kind="fraction",
            lo=lo,
            hi=hi,
            value=val,
            unit_canonical=unit,
            glosses=ng + u_gloss,
            numeral_glosses=ng,
        )

    for m in _DOSAGE_ARABIC_RE.finditer(text):
        lo, hi = m.span()
        ineq = _normalize_inequality(m.group("ineq"))
        val = _parse_arabic_fraction(m.group("num"))
        unit_raw = m.group("unit")
        unit = _CANONICAL_UNITS.get(unit_raw, _CANONICAL_UNITS.get(unit_raw.lower(), unit_raw.lower()))
        ng = decompose_hksl_rational(val)
        u_gloss = (_UNIT_GLOSSES[unit],) if unit in _UNIT_GLOSSES else (unit_raw,)
        g = _INEQUALITY_GLOSS[ineq] + ng + u_gloss
        add(
            kind="dosage",
            lo=lo,
            hi=hi,
            value=val,
            unit_canonical=unit,
            inequality=ineq,
            glosses=g,
            numeral_glosses=ng,
        )

    for m in _DOSAGE_ZH_RE.finditer(text):
        lo, hi = m.span()
        val = _parse_chinese_decimal(m.group("num"))
        if val is None:
            continue
        ineq = _normalize_inequality(m.group("ineq"))
        unit_raw = m.group("unit")
        unit = _CANONICAL_UNITS.get(unit_raw, unit_raw)
        ng = decompose_hksl_rational(val)
        u_gloss = (_UNIT_GLOSSES[unit],) if unit in _UNIT_GLOSSES else (unit_raw,)
        g = _INEQUALITY_GLOSS[ineq] + ng + u_gloss
        add(
            kind="dosage",
            lo=lo,
            hi=hi,
            value=val,
            unit_canonical=unit,
            inequality=ineq,
            glosses=g,
            numeral_glosses=ng,
        )

    # --- Tier 7: Ranges & non-currency inequalities ---
    for m in _RANGE_ARABIC_RE.finditer(text):
        lo, hi = m.span()
        v_lo = _parse_arabic_fraction(m.group(1))
        v_hi = _parse_arabic_fraction(m.group(2))
        if v_lo > v_hi:
            continue
        unit_raw = m.group(3)
        unit = _CANONICAL_UNITS.get(unit_raw or "", _CANONICAL_UNITS.get((unit_raw or "").lower(), None))
        ng_lo = decompose_hksl_rational(v_lo)
        ng_hi = decompose_hksl_rational(v_hi)
        u_gloss = (_UNIT_GLOSSES[unit],) if unit and unit in _UNIT_GLOSSES else ()
        g = ng_lo + ("至",) + ng_hi + u_gloss
        add(
            kind="range",
            lo=lo,
            hi=hi,
            value=v_lo,
            range_hi=v_hi,
            unit_canonical=unit,
            inequality="range",
            glosses=g,
            numeral_glosses=ng_lo,
            range_hi_glosses=ng_hi,
        )

    for m in _RANGE_ZH_RE.finditer(text):
        lo, hi = m.span()
        v_lo_i = parse_chinese_cardinal(m.group(1))
        v_hi_i = parse_chinese_cardinal(m.group(2))
        if v_lo_i is None or v_hi_i is None or v_lo_i > v_hi_i:
            continue
        unit_raw = m.group(3)
        unit = _CANONICAL_UNITS.get(unit_raw or "", None)
        ng_lo = decompose_hksl_cardinal(v_lo_i)
        ng_hi = decompose_hksl_cardinal(v_hi_i)
        u_gloss = (_UNIT_GLOSSES[unit],) if unit and unit in _UNIT_GLOSSES else ()
        g = ng_lo + ("至",) + ng_hi + u_gloss
        add(
            kind="range",
            lo=lo,
            hi=hi,
            value=Fraction(v_lo_i, 1),
            range_hi=Fraction(v_hi_i, 1),
            unit_canonical=unit,
            inequality="range",
            glosses=g,
            numeral_glosses=ng_lo,
            range_hi_glosses=ng_hi,
        )

    for m in _INEQ_GENERAL_RE.finditer(text):
        lo, hi = m.span()
        if overlaps(lo, hi):
            continue
        ineq = _normalize_inequality(m.group("ineq"))
        num_raw = m.group("num")
        scale_raw = m.group("scale")
        if num_raw[0].isdigit():
            val = _parse_arabic_fraction(num_raw, scale_raw)
        else:
            parsed = parse_chinese_cardinal(num_raw)
            if parsed is None:
                continue
            val = Fraction(parsed, 1) * (_SCALE_MULT.get(scale_raw or "", 1))
        if val >= MAX_CARDINAL_EXCLUSIVE:
            continue
        unit_raw = m.group("unit")
        unit = _CANONICAL_UNITS.get(unit_raw or "", _CANONICAL_UNITS.get((unit_raw or "").lower(), None))
        ng = decompose_hksl_rational(val)
        u_gloss = (_UNIT_GLOSSES[unit],) if unit and unit in _UNIT_GLOSSES else ()
        g = _INEQUALITY_GLOSS[ineq] + ng + u_gloss
        add(
            kind="inequality",
            lo=lo,
            hi=hi,
            value=val,
            unit_canonical=unit,
            inequality=ineq,
            glosses=g,
            numeral_glosses=ng,
        )

    # --- Tier 8: Multi-digit IDs (digit-by-digit preserving leading zeros) ---
    for m in _ID_BUS_RE.finditer(text):
        lo, hi = m.span()
        if m.group(2) is not None:
            prefix = m.group(1)
            code = m.group(2).upper()
            ng = digits_to_hksl_glosses(code)
            lead = ("巴士",) if prefix.lower() in ("巴士", "bus", "九巴", "城巴", "新巴") else ("路線",)
            g = lead + ng + ("號",)
        else:
            code = m.group(4).upper()
            ng = digits_to_hksl_glosses(code)
            tail = m.group(6)
            g = ng + ("號", tail)
        add(
            kind="identifier",
            lo=lo,
            hi=hi,
            literal_id=code,
            unit_canonical="route_id",
            glosses=g,
            numeral_glosses=ng,
        )

    for m in _ID_ROOM_FLOOR_RE.finditer(text):
        lo, hi = m.span()
        if m.group(1) is not None:
            code = m.group(1).upper()
            sfx = m.group(2)
            ng = digits_to_hksl_glosses(code)
            if sfx in ("樓", "楼", "/F"):
                unit_c = "floor"
                g = ng + ("樓",)
            elif sfx in ("室", "房", "號房"):
                unit_c = "room"
                g = ng + ("室",)
            else:
                unit_c = "unit_id"
                g = ng + (sfx,)
        else:
            pfx = m.group(3).lower()
            code = m.group(4).upper()
            ng = digits_to_hksl_glosses(code)
            if pfx == "floor":
                unit_c = "floor"
                g = ng + ("樓",)
            elif pfx in ("room", "flat", "unit"):
                unit_c = "room"
                g = ng + ("室",)
            else:
                unit_c = "id"
                g = ng
        add(
            kind="identifier",
            lo=lo,
            hi=hi,
            literal_id=code,
            unit_canonical=unit_c,
            glosses=g,
            numeral_glosses=ng,
        )

    for m in _ID_LEADING_ZERO_RE.finditer(text):
        lo, hi = m.span(1)
        code = m.group(1)
        ng = digits_to_hksl_glosses(code)
        add(
            kind="identifier",
            lo=lo,
            hi=hi,
            literal_id=code,
            unit_canonical="id",
            glosses=ng,
            numeral_glosses=ng,
        )

    # --- Tier 9: Arbitrary-scale cardinals + HK Cantonese shorthands ---
    for m in _CARDINAL_ARABIC_RE.finditer(text):
        lo, hi = m.span()
        if overlaps(lo, hi):
            continue
        num_s = m.group("num") + (f".{m.group('frac')}" if m.group("frac") else "")
        val = _parse_arabic_fraction(num_s, m.group("scale"))
        if val < 0 or val >= MAX_CARDINAL_EXCLUSIVE:
            continue
        unit_raw = m.group("unit")
        unit = _CANONICAL_UNITS.get(unit_raw or "", _CANONICAL_UNITS.get((unit_raw or "").lower(), None))
        ng = decompose_hksl_rational(val)
        u_gloss = (_UNIT_GLOSSES[unit],) if unit and unit in _UNIT_GLOSSES else ()
        add(
            kind="cardinal",
            lo=lo,
            hi=hi,
            value=val,
            unit_canonical=unit,
            glosses=ng + u_gloss,
            numeral_glosses=ng,
        )

    for m in _CARDINAL_ZH_RE.finditer(text):
        lo, hi = m.span()
        if overlaps(lo, hi):
            continue
        num_lo, num_hi = m.span("num")
        if _is_non_numeric_idiom_span(text, num_lo, num_hi):
            continue
        num_raw = m.group("num")
        unit_raw = m.group("unit")
        # Guard bare single "一" without unit unless standing alone as a number
        if num_raw == "一" and not unit_raw:
            continue
        val_int = parse_chinese_cardinal(num_raw)
        if val_int is None:
            continue
        unit = _CANONICAL_UNITS.get(unit_raw or "", None)
        ng = decompose_hksl_cardinal(val_int)
        u_gloss = (_UNIT_GLOSSES[unit],) if unit and unit in _UNIT_GLOSSES else ()
        add(
            kind="cardinal",
            lo=lo,
            hi=hi,
            value=Fraction(val_int, 1),
            unit_canonical=unit,
            glosses=ng + u_gloss,
            numeral_glosses=ng,
        )

    obligations.sort(key=lambda ob: ob.span.lo)
    return tuple(obligations)


def compose_quantity_sign_units(obligation: QuantityObligationV2) -> tuple["SignUnitV2", ...]:
    """Emit ``SignUnitV2`` atoms for ``obligation`` with ``gap_before_frames=2`` & ``pose_space_hand_lock=True``."""
    from .clause_plan_v2 import SignUnitV2

    units: list[SignUnitV2] = []
    for gloss in obligation.glosses:
        units.append(
            SignUnitV2(
                gloss=gloss,
                source_span=obligation.span,
                is_numeral_atom=True,
                gap_before_frames=2,
                pose_space_hand_lock=True,
                quantity_ref_id=obligation.obligation_id,
            )
        )
    return tuple(units)


__all__ = [
    "InequalityKind",
    "MAX_CARDINAL_EXCLUSIVE",
    "NON_NUMERIC_ZH_IDIOMS",
    "QuantityKind",
    "QuantityObligationV2",
    "compose_quantity_sign_units",
    "decompose_hksl_cardinal",
    "decompose_hksl_rational",
    "digits_to_hksl_glosses",
    "extract_quantities",
    "parse_chinese_cardinal",
    "parse_hksl_digit_glosses",
    "parse_hksl_quantity_glosses",
    "parse_hksl_signed_decimal_glosses",
]
