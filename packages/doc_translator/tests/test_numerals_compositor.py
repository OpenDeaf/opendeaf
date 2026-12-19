# SPDX-License-Identifier: Apache-2.0
"""Exhaustive THM-NUM-2 bijection & HK civic/Cantonese numeral compositor tests."""

from __future__ import annotations

from fractions import Fraction
import random

import pytest

from opendeaf_doc_translator import (
    compose_quantity_sign_units,
    decompose_hksl_cardinal,
    decompose_hksl_rational,
    extract_quantities,
    parse_chinese_cardinal,
    parse_hksl_quantity_glosses,
    parse_hksl_signed_decimal_glosses,
)


def test_thm_num_2_exhaustive_bijection_0_to_10000() -> None:
    """Exhaustive bijection + injectivity proof over ALL 10,001 integers 0..10,000."""
    seen_gloss_tuples: set[tuple[str, ...]] = set()
    for n in range(0, 10_001):
        glosses = decompose_hksl_cardinal(n)
        assert glosses not in seen_gloss_tuples, f"Collision on {n}: {glosses}"
        seen_gloss_tuples.add(glosses)
        recovered = parse_hksl_quantity_glosses(glosses)
        assert recovered == n, f"Bijection failed for {n}: {glosses} -> {recovered}"


def test_thm_num_2_stratified_bijection_up_to_10_pow_12() -> None:
    """Stratified bijection test across every order of magnitude up to 10^12 - 1."""
    boundaries: list[int] = [
        10_000, 10_001, 10_010, 10_012, 10_100, 10_101, 11_000, 12_500, 25_000,
        99_999, 100_000, 100_001, 100_010, 100_100, 101_000, 110_000, 250_000,
        999_999, 1_000_000, 1_000_001, 1_250_000, 9_999_999, 10_000_000,
        99_999_999, 100_000_000, 100_000_001, 100_000_010, 100_000_100,
        100_001_000, 100_010_000, 100_100_000, 101_000_000, 120_000_000,
        999_999_999, 1_000_000_000, 12_345_678_901, 100_000_000_000,
        900_000_000_001, 999_999_999_998, 999_999_999_999,
    ]
    rng = random.Random(20261218)
    for exp in range(4, 12):
        lo = 10**exp
        hi = 10 ** (exp + 1) - 1
        for _ in range(250):
            boundaries.append(rng.randint(lo, hi))

    for n in boundaries:
        glosses = decompose_hksl_cardinal(n)
        assert parse_hksl_quantity_glosses(glosses) == n

    # Out-of-range and non-int inputs rejected
    for bad in (-1, 10**12, True, False, 1.5):
        with pytest.raises(ValueError):
            decompose_hksl_cardinal(bad)  # type: ignore[arg-type]


def test_canonical_glosses_and_strict_hundred_unit_separation() -> None:
    assert decompose_hksl_cardinal(0) == ("零",)
    assert decompose_hksl_cardinal(12) == ("十", "二")
    assert decompose_hksl_cardinal(56) == ("五", "十", "六")
    assert decompose_hksl_cardinal(78) == ("七", "十", "八")
    assert decompose_hksl_cardinal(100) == ("一百",)
    assert decompose_hksl_cardinal(123) == ("一", "百_UNIT", "二", "十", "三")
    assert decompose_hksl_cardinal(100_000) == ("十", "萬_UNIT")

    # Strict separation: "一" + "一百" MUST fail; bare "百_UNIT" MUST fail; adjacent digits MUST fail
    with pytest.raises(ValueError):
        parse_hksl_quantity_glosses(("一", "一百", "二", "十", "三"))
    with pytest.raises(ValueError):
        parse_hksl_quantity_glosses(("百_UNIT",))
    with pytest.raises(ValueError):
        parse_hksl_quantity_glosses(("五", "六"))
    with pytest.raises(ValueError):
        parse_hksl_quantity_glosses(("一", "百", "二", "十", "三"))


def test_cantonese_shorthands_and_zero_cancellation() -> None:
    assert parse_chinese_cardinal("廿") == 20
    assert parse_chinese_cardinal("廿八") == 28
    assert parse_chinese_cardinal("卅") == 30
    assert parse_chinese_cardinal("卅五") == 35
    assert parse_chinese_cardinal("卌") == 40
    assert parse_chinese_cardinal("卌二") == 42
    assert parse_chinese_cardinal("兩萬五") == 25_000
    assert parse_chinese_cardinal("二百五") == 250
    assert parse_chinese_cardinal("一千二") == 1_200
    # Explicit 零 cancels Cantonese shorthand ellipsis!
    assert parse_chinese_cardinal("二百零五") == 205
    assert parse_chinese_cardinal("一千零二") == 1_002
    assert parse_chinese_cardinal("兩萬零五") == 20_005


def test_priority_tier_1_through_4_statutory_phones_dates_times() -> None:
    # (1) Statutory refs
    qs_stat = extract_quantities("根據 Cap. 1 及 Section 10B 與第10B條規定")
    assert [q.kind for q in qs_stat] == ["statutory_ref", "statutory_ref", "statutory_ref"]
    assert [q.literal_id for q in qs_stat] == ["Cap. 1", "Section 10B", "第10B條"]

    # (2) Phones / hotlines
    qs_phone = extract_quantities("請致電 +852 2823-1234、999 或 1823")
    assert [q.kind for q in qs_phone] == ["phone_hotline", "phone_hotline", "phone_hotline"]
    assert [q.literal_id for q in qs_phone] == ["+85228231234", "999", "1823"]

    # (3) Dates
    qs_date = extract_quantities("日期：2026-12-18、18/12/2026、2026年12月18日、十月廿八號")
    assert [q.kind for q in qs_date] == ["date", "date", "date", "date"]
    assert [q.literal_id for q in qs_date] == ["2026-12-18", "2026-12-18", "2026-12-18", "10-28"]

    # (4) Times
    qs_time = extract_quantities("會議於 9:30 及下晝三點半舉行")
    assert [q.kind for q in qs_time] == ["time", "time"]
    assert qs_time[0].literal_id == "09:30" and qs_time[0].value == Fraction(19, 2)
    assert qs_time[1].literal_id == "15:30" and qs_time[1].value == Fraction(31, 2)


def test_priority_tier_5_multi_currency_exact_zero_float() -> None:
    cases = [
        ("HK$12,500", Fraction(12_500), "HKD"),
        ("HK$250,000", Fraction(250_000), "HKD"),
        ("HK$1,250,000.50", Fraction(2_500_001, 2), "HKD"),
        ("US$50", Fraction(50), "USD"),
        ("CNY 300", Fraction(300), "CNY"),
        ("15蚊", Fraction(15), "HKD"),
        ("二百四十五蚊", Fraction(245), "HKD"),
        ("兩萬五蚊", Fraction(25_000), "HKD"),
        ("50萬港元", Fraction(500_000), "HKD"),
        ("1.2億港元", Fraction(120_000_000), "HKD"),
    ]
    for surface, expected_val, expected_curr in cases:
        qs = extract_quantities(f"費用為{surface}。")
        assert len(qs) == 1, f"Expected 1 currency for {surface}, got {qs}"
        q = qs[0]
        assert q.kind == "currency"
        assert q.value == expected_val
        assert q.unit_canonical == expected_curr
        # Zero floats: strictly exact ints
        assert type(q.value_num) is int and type(q.value_den) is int
        # Round-trip numeral_glosses back to exact Fraction
        assert parse_hksl_signed_decimal_glosses(q.numeral_glosses) == expected_val

    # Specifically ensure US$50 emits 美元, never 港元
    us50 = extract_quantities("US$50")[0]
    assert us50.unit_canonical == "USD"
    assert us50.glosses[-1] == "美元"


def test_priority_tier_6_to_9_pct_dosage_range_ineq_ids_and_idiom_guards() -> None:
    # (6) Percentages, dosages, fractions
    qs6 = extract_quantities("通脹 15.5%、跌幅 -3.2%、折扣百分之五十、服食 500mg、0.5毫克及 1/2粒")
    vals6 = [(q.kind, q.value, q.unit_canonical) for q in qs6]
    assert vals6 == [
        ("percentage", Fraction(31, 2), "percent"),
        ("percentage", Fraction(-16, 5), "percent"),
        ("percentage", Fraction(50), "percent"),
        ("dosage", Fraction(500), "mg"),
        ("dosage", Fraction(1, 2), "mg"),
        ("fraction", Fraction(1, 2), "tablet"),
    ]
    for q in qs6:
        assert parse_hksl_signed_decimal_glosses(q.numeral_glosses) == q.value

    # (7) Ranges & inequalities
    q_range = extract_quantities("需時 3-5日")[0]
    assert q_range.kind == "range" and q_range.inequality == "range"
    assert q_range.value == Fraction(3) and q_range.range_hi == Fraction(5) and q_range.unit_canonical == "day"

    q_le_sym = extract_quantities("入息 <= HK$20,000")[0]
    assert q_le_sym.inequality == "le" and q_le_sym.value == Fraction(20_000) and q_le_sym.unit_canonical == "HKD"

    q_le_zh = extract_quantities("資產不超過 HK$20,000")[0]
    assert q_le_zh.inequality == "le" and q_le_zh.value == Fraction(20_000) and q_le_zh.unit_canonical == "HKD"

    q_ge_zh = extract_quantities("等候不少於 7日")[0]
    assert q_ge_zh.inequality == "ge" and q_ge_zh.value == Fraction(7) and q_ge_zh.unit_canonical == "day"

    # (8) Multi-digit IDs preserving leading zeros digit-by-digit
    qs_id = extract_quantities("搭巴士78號，特務 007，前往 1205室及 18樓")
    assert [(q.kind, q.literal_id) for q in qs_id] == [
        ("identifier", "78"),
        ("identifier", "007"),
        ("identifier", "1205"),
        ("identifier", "18"),
    ]
    assert qs_id[0].glosses == ("巴士", "七", "八", "號")
    assert qs_id[1].glosses == ("零", "零", "七")
    assert qs_id[2].glosses == ("一", "二", "零", "五", "室")
    assert qs_id[3].glosses == ("一", "八", "樓")

    # (9) Non-numeric Cantonese idiom guard -> ZERO false quantities!
    idiom_text = "系統不斷進步，表現十分理想，星期五去九龍塘，萬一有事一般會一直一併進一步處理。"
    assert extract_quantities(idiom_text) == ()


def test_compose_quantity_sign_units_hand_lock_and_tight_gap() -> None:
    q = extract_quantities("共有 123 人")[0]
    units = compose_quantity_sign_units(q)
    assert [u.gloss for u in units] == ["一", "百_UNIT", "二", "十", "三", "人"]
    for u in units:
        assert u.is_numeral_atom is True
        assert u.gap_before_frames == 2
        assert u.pose_space_hand_lock is True
        assert u.quantity_ref_id == q.obligation_id

    # Rational round-trip check
    assert parse_hksl_signed_decimal_glosses(decompose_hksl_rational(Fraction(-16, 5))) == Fraction(-16, 5)
    assert parse_hksl_signed_decimal_glosses(decompose_hksl_rational(Fraction(1, 3), prefer_fraction=True)) == Fraction(1, 3)
