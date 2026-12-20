"""Deterministic, Bijective HKSL Numeral, Time, Date, Identifier & Currency WFST.

Runs BEFORE punctuation stripping and lexicon segmentation so Arabic digits (``56``,
``12``, ``78``, ``123``, ``15蚊``, ``78號``, ``999``, ``2026年``) and Chinese numerals
(``五十六``, ``十二``, ``一百二十三``, ``二百四十五蚊``, ``九點半``) are deterministically
transduced into verified HKSL gloss sequences with exact rational quantities and literal
identifier preservation.

Formal property (``THM-NUM-1`` & ``THM-NUM-2``):
  For every integer ``n`` in ``[0, 999999999999]``,
  ``parse_hksl_cardinal_glosses(int_to_hksl_glosses(n)) == n``.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import re
from typing import Literal, Sequence

MAX_HKSL_CARDINAL = 999_999_999_999

_DIGIT_TO_ZH: tuple[str, ...] = ("零", "一", "二", "三", "四", "五", "六", "七", "八", "九")
_ZH_TO_DIGIT: dict[str, int] = {
    "零": 0, "〇": 0, "一": 1, "二": 2, "兩": 2, "两": 2,
    "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9,
}
_ZH_SMALL_UNIT_VAL: dict[str, int] = {"十": 10, "百": 100, "千": 1000}
_ZH_BIG_UNIT_VAL: dict[str, int] = {
    "萬": 10_000, "万": 10_000, "億": 100_000_000, "亿": 100_000_000,
}
_ZH_UNIT_VAL: dict[str, int] = {**_ZH_SMALL_UNIT_VAL, **_ZH_BIG_UNIT_VAL}

# Exact pattern order matters: match specific structured forms (clock, currency, route/ID,
# year/date, decimal/cardinal) before bare numbers.
_CLOCK_COLON_RE = re.compile(r"(?<!\d)(\d{1,2}):(\d{2})(?!\d)")
_HKD_PREFIX_RE = re.compile(
    r"(?<![A-Za-z])(HK\$|US\$|USD(?:\s*\$)?|HKD(?:\s*\$)?|CNY(?:\s*¥)?|RMB(?:\s*¥)?|EUR(?:\s*€)?|GBP(?:\s*£)?|¥|€|£|\$)\s*"
    r"((?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)",
    re.IGNORECASE,
)
_ARABIC_WITH_SUFFIX_RE = re.compile(
    r"(?<!\d)((?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)\s*"
    r"(年|月|日|號|号|蚊|元|毫克|毫|克|粒|次|碗|分鐘|分钟|小時|小时|點半|点半|點|点|歲|岁|個|个|級|级|層|层|%)?"
)
_ZH_NUM_RUN_RE = re.compile(
    r"(?<![一二兩两三四五六七八九十百千萬万億亿零〇])"
    r"([零〇一二兩两三四五六七八九十百千萬万億亿]{1,16})"
    r"(點半|点半|點|点|分鐘|分钟|蚊|元|毫克|克|粒|次|碗|號|号|月|日|年|歲|岁|個|个|級|级|層|层)?"
)

# Common non-numeric Chinese idioms containing number characters that must NEVER be
# parsed as cardinal quantities (e.g. 一直, 一定, 一陣, 一起, 一般, 一共, 一樣, 十分,
# 百事可樂, 千層糕, 萬聖節, 兩邊, 一百%, etc.).
_NON_NUMERIC_ZH_CONTEXTS: frozenset[str] = frozenset({
    "一直", "一定", "一陣", "一起", "一般", "一共", "一樣", "一切", "一面", "一邊",
    "一齊", "一於", "一早", "一直以來", "一時", "一下", "一啲", "一點",
    "十分", "十字架", "十足", "百事", "百分比", "百葉", "千層", "萬聖", "萬一",
    "千萬", "二手", "三文治", "四圍", "五花茶", "星期一", "星期二", "星期三",
    "星期四", "星期五", "星期六", "九龍", "九龍塘",
})

# Suffixes that indicate an identifier/code (digit-by-digit) rather than a cardinal count
_IDENTIFIER_SUFFIXES: frozenset[str] = frozenset({"號", "号", "年"})
_HOTLINE_LITERAL_CODES: frozenset[str] = frozenset({"999", "110", "112", "119", "911", "1823", "18222"})


@dataclass(frozen=True)
class QuantityObligation:
    """Exact typed numerical/identifier obligation extracted from source text."""

    surface: str
    char_start: int
    char_end: int
    kind: Literal["cardinal", "identifier", "currency", "time", "date"]
    value: Fraction | None
    literal_digits: str | None
    unit: str | None
    glosses: tuple[str, ...]


def _under_10000_to_glosses(n: int, *, has_higher: bool) -> list[str]:
    """Convert ``1 <= n <= 9999`` to HKSL place-value glosses with optional higher-section zero."""
    out: list[str] = []
    thousands = n // 1000
    rem = n % 1000
    hundreds = rem // 100
    rem %= 100
    tens = rem // 10
    ones = rem % 10

    need_zero = False
    if thousands:
        out.extend((_DIGIT_TO_ZH[thousands], "千"))
    elif has_higher and (hundreds or tens or ones):
        need_zero = True

    if hundreds:
        if need_zero:
            out.append("零")
            need_zero = False
        out.extend((_DIGIT_TO_ZH[hundreds], "百"))
    elif (out or has_higher) and (tens or ones):
        need_zero = True

    if tens:
        if need_zero:
            out.append("零")
            need_zero = False
        # Cantonese/HKSL omits leading 一 in 10..19 ONLY when there is no higher place value
        if tens == 1 and not out and not has_higher:
            out.append("十")
        else:
            out.extend((_DIGIT_TO_ZH[tens], "十"))
    elif (out or has_higher) and ones:
        need_zero = True

    if ones:
        if need_zero:
            out.append("零")
        out.append(_DIGIT_TO_ZH[ones])
    return out


def int_to_hksl_glosses(n: int, *, style: Literal["place_value", "digits"] = "place_value") -> tuple[str, ...]:
    """Convert integer ``0 <= n <= 999_999_999_999`` to canonical HKSL gloss sequence.

    ``place_value`` produces authentic Cantonese/HKSL structured numerals with 4-digit myriad
    grouping (``萬`` = 10^4, ``億`` = 10^8):
      - ``0..9`` -> ``('零',) .. ('九',)``
      - ``10`` -> ``('十',)``
      - ``12`` -> ``('十', '二')``
      - ``56`` -> ``('五', '十', '六')``
      - ``100`` -> ``('一', '百')``
      - ``123`` -> ``('一', '百', '二', '十', '三')``
      - ``205`` -> ``('二', '百', '零', '五')``
      - ``100000`` -> ``('十', '萬')``
      - ``250000`` -> ``('二', '十', '五', '萬')``
      - ``100000000`` -> ``('一', '億')``
    ``digits`` emits digit-by-digit (used for years ``2026``, hotlines ``999``, bus IDs ``78號``).
    """
    if type(n) is not int or n < 0 or n > MAX_HKSL_CARDINAL:
        raise ValueError(f"HKSL numeral out of supported range [0, {MAX_HKSL_CARDINAL}]: {n!r}")

    if style == "digits":
        return tuple(_DIGIT_TO_ZH[int(ch)] for ch in str(n))

    if n < 10:
        return (_DIGIT_TO_ZH[n],)

    yi = n // 100_000_000
    rem = n % 100_000_000
    wan = rem // 10_000
    low = rem % 10_000

    out: list[str] = []
    if yi:
        out.extend(_under_10000_to_glosses(yi, has_higher=False))
        out.append("億")
    if wan:
        out.extend(_under_10000_to_glosses(wan, has_higher=bool(out)))
        out.append("萬")
    if low:
        out.extend(_under_10000_to_glosses(low, has_higher=bool(out)))

    return tuple(out)


def parse_hksl_cardinal_glosses(glosses: Sequence[str]) -> int:
    """Exact inverse of ``int_to_hksl_glosses(..., style='place_value')`` for ``0..999_999_999_999``."""
    if not glosses:
        raise ValueError("Empty numeral gloss sequence")
    if len(glosses) == 1 and glosses[0] in _ZH_TO_DIGIT:
        return _ZH_TO_DIGIT[glosses[0]]

    total = 0
    section = 0
    current_digit: int | None = None
    last_big_unit = 10**12
    last_small_unit = 10_000

    for tok in glosses:
        if tok == "零" or tok == "〇":
            current_digit = None
            continue
        if tok in _ZH_TO_DIGIT:
            if current_digit is not None:
                raise ValueError(f"Adjacent bare digits in place_value numeral: {glosses!r}")
            current_digit = _ZH_TO_DIGIT[tok]
            continue
        if tok in _ZH_SMALL_UNIT_VAL:
            unit = _ZH_SMALL_UNIT_VAL[tok]
            if unit >= last_small_unit:
                raise ValueError(f"Out-of-order small unit {tok!r} in {glosses!r}")
            mult = 1 if (current_digit is None and tok == "十") else current_digit
            if mult is None:
                raise ValueError(f"Missing multiplier before unit {tok!r} in {glosses!r}")
            section += mult * unit
            current_digit = None
            last_small_unit = unit
            continue
        if tok in _ZH_BIG_UNIT_VAL:
            unit = _ZH_BIG_UNIT_VAL[tok]
            if unit >= last_big_unit:
                raise ValueError(f"Out-of-order big unit {tok!r} in {glosses!r}")
            sec_val = section + (current_digit or 0)
            if sec_val == 0:
                raise ValueError(f"Missing multiplier before unit {tok!r} in {glosses!r}")
            total += sec_val * unit
            section = 0
            current_digit = None
            last_big_unit = unit
            last_small_unit = 10_000
            continue
        raise ValueError(f"Unexpected token {tok!r} in numeral gloss sequence {glosses!r}")

    total += section + (current_digit or 0)
    return total


def digits_str_to_hksl_glosses(digits: str) -> tuple[str, ...]:
    """Convert an identifier digit string (preserving leading zeros, e.g. ``'007'``) to glosses."""
    if not digits or not digits.isdigit():
        raise ValueError(f"Expected ASCII digit string, got {digits!r}")
    return tuple(_DIGIT_TO_ZH[int(ch)] for ch in digits)


def parse_chinese_numeral_text(text: str) -> int | None:
    """Parse a well-formed Chinese/Cantonese cardinal numeral including colloquial shorthand.

    Examples:
      - ``五十六`` -> ``56``
      - ``二百四十五`` -> ``245``
      - ``兩萬五`` -> ``25000`` (colloquial shorthand; ``兩萬零五`` -> ``20005``)
      - ``二百五`` -> ``250`` (colloquial shorthand; ``二百零五`` -> ``205``)
      - ``十萬`` -> ``100000``
      - ``二十五萬`` -> ``250000``
    """
    s = text.strip()
    if not s:
        return None
    # Pure digit string like 九九九 or 二零二六
    if all(ch in _ZH_TO_DIGIT for ch in s):
        if len(s) == 1:
            return _ZH_TO_DIGIT[s]
        return None
    if not all(ch in _ZH_TO_DIGIT or ch in _ZH_UNIT_VAL for ch in s):
        return None

    total = 0
    section = 0
    current_digit: int | None = None
    last_big_unit = 10**12
    last_small_unit = 10_000
    last_unit: int | None = None
    saw_zero = False

    for ch in s:
        if ch in ("零", "〇"):
            current_digit = None
            saw_zero = True
            continue
        if ch in _ZH_TO_DIGIT:
            if current_digit is not None:
                return None
            current_digit = _ZH_TO_DIGIT[ch]
            continue
        if ch in _ZH_SMALL_UNIT_VAL:
            unit = _ZH_SMALL_UNIT_VAL[ch]
            if unit >= last_small_unit:
                return None
            mult = 1 if (current_digit is None and ch == "十") else current_digit
            if mult is None:
                return None
            section += mult * unit
            current_digit = None
            last_small_unit = unit
            last_unit = unit
            saw_zero = False
            continue
        if ch in _ZH_BIG_UNIT_VAL:
            unit = _ZH_BIG_UNIT_VAL[ch]
            if unit >= last_big_unit:
                return None
            sec_val = section + (current_digit or 0)
            if sec_val == 0:
                return None
            total += sec_val * unit
            section = 0
            current_digit = None
            last_big_unit = unit
            last_small_unit = 10_000
            last_unit = unit
            saw_zero = False
            continue

    if current_digit is not None:
        if last_unit is None or last_unit == 10 or saw_zero:
            section += current_digit
        else:
            # Authentic Cantonese/Chinese trailing shorthand:
            # 兩萬五 -> 25000 (5 * 1000), 二百五 -> 250 (5 * 10), 三千二 -> 3200 (2 * 100)
            # Explicit medial 零 (二百零五 -> 205, 兩萬零五 -> 20005) took the saw_zero branch above.
            section += current_digit * (last_unit // 10)
    total += section
    return total if 0 <= total <= MAX_HKSL_CARDINAL else None


def _is_non_numeric_context(text: str, start: int, end: int) -> bool:
    """Prevent non-numeric Cantonese idioms (一直, 不斷, 九龍塘, 星期五, 十分...) from numeral parsing."""
    lo = max(0, start - 3)
    hi = min(len(text), end + 3)
    window = text[lo:hi]
    for idiom in _NON_NUMERIC_ZH_CONTEXTS:
        if idiom in window:
            # Verify the matched span actually overlaps the idiom inside window
            idx = window.find(idiom)
            while idx != -1:
                i_lo = lo + idx
                i_hi = i_lo + len(idiom)
                if not (end <= i_lo or start >= i_hi):
                    return True
                idx = window.find(idiom, idx + 1)
    return False


def _unit_to_glosses(unit: str | None) -> tuple[str, ...]:
    if not unit:
        return ()
    u = unit.strip()
    mapping: dict[str, tuple[str, ...]] = {
        "點半": ("點", "半"),
        "点半": ("點", "半"),
        "點": ("點",),
        "点": ("點",),
        "分鐘": ("分鐘",),
        "分钟": ("分鐘",),
        "小時": ("小時",),
        "小时": ("小時",),
        "蚊": ("元",),
        "元": ("元",),
        "毫": ("毫",),
        "毫克": ("毫克",),
        "克": ("克",),
        "粒": ("粒",),
        "次": ("次",),
        "碗": ("碗",),
        "號": ("號",),
        "号": ("號",),
        "年": ("年",),
        "月": ("月",),
        "日": ("日",),
        "歲": ("歲",),
        "岁": ("歲",),
        "級": ("級",),
        "级": ("級",),
        "層": ("層",),
        "层": ("層",),
        "%": ("百分比",),
    }
    return mapping.get(u, ())


def _currency_prefix_info(prefix: str) -> tuple[str, tuple[str, ...]]:
    """Map currency prefix token to canonical ISO currency code and HKSL unit gloss."""
    p = re.sub(r"\s+", "", prefix).upper()
    if p.startswith("US"):
        return "USD", ("美元",)
    if p.startswith("CNY") or p.startswith("RMB") or p == "¥":
        return "CNY", ("人民幣",)
    if p.startswith("EUR") or p == "€":
        return "EUR", ("歐元",)
    if p.startswith("GBP") or p == "£":
        return "GBP", ("英鎊",)
    return "HKD", ("元",)


def _int_to_glosses_safe(val_int: int, digits_fallback: str, *, style: Literal["place_value", "digits"] = "place_value") -> list[str]:
    if 0 <= val_int <= MAX_HKSL_CARDINAL:
        return list(int_to_hksl_glosses(val_int, style=style))
    return list(digits_str_to_hksl_glosses(digits_fallback))


def extract_numeral_obligations(
    text: str,
    *,
    two_digit_style: Literal["place_value", "digits"] = "place_value",
) -> list[QuantityObligation]:
    """Extract all non-overlapping numeral, time, date, identifier, and currency obligations."""
    occupied: list[tuple[int, int]] = []
    obligations: list[QuantityObligation] = []

    def overlaps(a: int, b: int) -> bool:
        return any(not (b <= s or a >= e) for s, e in occupied)

    def add(ob: QuantityObligation) -> None:
        occupied.append((ob.char_start, ob.char_end))
        obligations.append(ob)

    # 1. Clock format HH:MM (e.g. 9:30, 14:15)
    for m in _CLOCK_COLON_RE.finditer(text):
        a, b = m.span()
        if overlaps(a, b):
            continue
        hh, mm = int(m.group(1)), int(m.group(2))
        if 0 <= hh <= 23 and 0 <= mm <= 59:
            glosses = list(int_to_hksl_glosses(hh)) + ["點"]
            if mm == 30:
                glosses.append("半")
            elif mm > 0:
                glosses.extend(int_to_hksl_glosses(mm))
                glosses.append("分鐘")
            add(QuantityObligation(
                surface=m.group(0),
                char_start=a,
                char_end=b,
                kind="time",
                value=Fraction(hh * 60 + mm, 60),
                literal_digits=m.group(0),
                unit="time_hm",
                glosses=tuple(glosses),
            ))

    # 2. Currency prefix ($50, HK$12,500, HK$250,000, US$50, EUR 100)
    for m in _HKD_PREFIX_RE.finditer(text):
        a, b = m.span()
        if overlaps(a, b):
            continue
        curr_code, curr_glosses = _currency_prefix_info(m.group(1))
        raw_num = m.group(2)
        num_s = raw_num.replace(",", "")
        if "." in num_s:
            whole_s, frac_s = num_s.split(".", 1)
            glosses = _int_to_glosses_safe(int(whole_s), whole_s) + ["點"] + list(digits_str_to_hksl_glosses(frac_s)) + list(curr_glosses)
        else:
            glosses = _int_to_glosses_safe(int(num_s), num_s) + list(curr_glosses)
        add(QuantityObligation(
            surface=m.group(0),
            char_start=a,
            char_end=b,
            kind="currency",
            value=Fraction(num_s),
            literal_digits=num_s,
            unit=curr_code,
            glosses=tuple(glosses),
        ))

    # 3. Arabic numerals with optional Cantonese unit/suffix (supports comma-grouped amounts)
    for m in _ARABIC_WITH_SUFFIX_RE.finditer(text):
        a, b = m.span()
        if overlaps(a, b):
            continue
        raw_num = m.group(1)
        has_comma = "," in raw_num
        num_s = raw_num.replace(",", "")
        suffix = m.group(2)
        if "." in num_s:
            whole_s, frac_s = num_s.split(".", 1)
            val_int = int(whole_s)
            glosses = _int_to_glosses_safe(val_int, whole_s) + ["點"] + list(digits_str_to_hksl_glosses(frac_s))
            glosses.extend(_unit_to_glosses(suffix))
            add(QuantityObligation(
                surface=m.group(0),
                char_start=a,
                char_end=b,
                kind="currency" if suffix in ("蚊", "元", "毫") else "cardinal",
                value=Fraction(num_s),
                literal_digits=num_s,
                unit=suffix,
                glosses=tuple(glosses),
            ))
            continue

        # Leading-zero codes (007), emergency hotlines (999), 4-digit years (2026), or bus/route IDs (78號)
        is_leading_zero = len(num_s) > 1 and num_s.startswith("0")
        is_year = suffix == "年" and len(num_s) == 4 and not has_comma
        is_hotline = num_s in _HOTLINE_LITERAL_CODES and not suffix and not has_comma
        is_route_id = suffix in ("號", "号") and not has_comma and (len(num_s) >= 2 and int(num_s) > 31 or "巴士" in text[max(0, a - 6):a])
        is_long_id = len(num_s) >= 5 and not suffix and not has_comma

        if is_leading_zero or is_year or is_hotline or is_route_id or is_long_id:
            glosses = list(digits_str_to_hksl_glosses(num_s)) + list(_unit_to_glosses(suffix))
            kind: Literal["cardinal", "identifier", "currency", "time", "date"] = (
                "date" if is_year else "identifier"
            )
            add(QuantityObligation(
                surface=m.group(0),
                char_start=a,
                char_end=b,
                kind=kind,
                value=None if (is_leading_zero or is_hotline or is_route_id or is_long_id) else Fraction(int(num_s)),
                literal_digits=num_s,
                unit=suffix,
                glosses=tuple(glosses),
            ))
            continue

        val_int = int(num_s)
        style: Literal["place_value", "digits"] = (
            two_digit_style if 10 <= val_int <= 99 and suffix not in ("點", "点", "點半", "点半", "月", "日") else "place_value"
        )
        glosses = _int_to_glosses_safe(val_int, num_s, style=style) + list(_unit_to_glosses(suffix))
        if suffix in ("蚊", "元", "毫"):
            kind = "currency"
        elif suffix in ("點", "点", "點半", "点半", "分鐘", "分钟", "小時", "小时"):
            kind = "time"
        elif suffix in ("月", "日", "號", "号"):
            kind = "date"
        else:
            kind = "cardinal"
        add(QuantityObligation(
            surface=m.group(0),
            char_start=a,
            char_end=b,
            kind=kind,
            value=Fraction(val_int),
            literal_digits=num_s,
            unit=suffix,
            glosses=tuple(glosses),
        ))

    # 4. Chinese numerals (e.g. 五十六, 十二, 二百四十五蚊, 九點半, 兩粒, 九九九)
    for m in _ZH_NUM_RUN_RE.finditer(text):
        a, b = m.span()
        if overlaps(a, b):
            continue
        raw_num = m.group(1)
        suffix = m.group(2)
        if _is_non_numeric_context(text, a, b):
            continue
        # Pure repeated digit hotlines in Chinese like 九九九
        if len(raw_num) >= 3 and all(ch in _ZH_TO_DIGIT for ch in raw_num):
            digits_str = "".join(str(_ZH_TO_DIGIT[ch]) for ch in raw_num)
            glosses = list(digits_str_to_hksl_glosses(digits_str)) + list(_unit_to_glosses(suffix))
            add(QuantityObligation(
                surface=m.group(0),
                char_start=a,
                char_end=b,
                kind="identifier",
                value=None,
                literal_digits=digits_str,
                unit=suffix,
                glosses=tuple(glosses),
            ))
            continue

        # Single bare Chinese numeral without suffix (e.g. 一個 -> let normal lexicon handle unless explicit unit)
        if len(raw_num) == 1 and not suffix:
            continue

        val = parse_chinese_numeral_text(raw_num)
        if val is None:
            continue

        # Special case: exact bank key like 九點 (keep atomic if single digit + 點 without 半)
        style_zh: Literal["place_value", "digits"] = (
            two_digit_style if 10 <= val <= 99 and suffix not in ("點", "点", "點半", "点半", "月", "日") else "place_value"
        )
        glosses = list(int_to_hksl_glosses(val, style=style_zh)) + list(_unit_to_glosses(suffix))
        if suffix in ("蚊", "元", "毫"):
            kind = "currency"
        elif suffix in ("點", "点", "點半", "点半", "分鐘", "分钟", "小時", "小时"):
            kind = "time"
        elif suffix in ("月", "日", "號", "号", "年"):
            kind = "date"
        else:
            kind = "cardinal"
        add(QuantityObligation(
            surface=m.group(0),
            char_start=a,
            char_end=b,
            kind=kind,
            value=Fraction(val),
            literal_digits=str(val),
            unit=suffix,
            glosses=tuple(glosses),
        ))

    obligations.sort(key=lambda ob: ob.char_start)
    return obligations
