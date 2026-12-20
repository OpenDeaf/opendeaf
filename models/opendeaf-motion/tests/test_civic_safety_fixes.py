"""Comprehensive Red-Team Regression Suite for Live Civic Safety & Formal Bend v2 Fixes.

Covers every defect audited across:
  1. Formal Bend v2 (formal/OpenDeafKernel.bend, LAWS.bend, PROOF.bend) — 18 real machine-verified laws
     including Law 10 LocusNone rejection + Laws 13-17 (Status6, Gate, LocusV2, QtyList, NumBij),
     plus real subprocess execution in scripts/prove_opendeaf_wave2.py (zero hardcoded theater!).
  2. clause_compiler.py — declarative `仲未。` / `還未` not stripped to affirmative, `除非` conditional,
     double non-modal negation (`唔係唔食藥`, `並非沒有資格`), duplicate compound key cleanup,
     and separation of atomic `一百` from place-value `百` / `百_UNIT`.
  3. discourse_grammar.py — atomic LRU eviction + overflow re-anchor on 5th 3P referent (zero collision),
     broadened `not_yet` detection, Cantonese passive (`被`/`畀`/`俾`) actor/recipient preservation,
     and `_verify_llm_clause_safety()` accepting HKSL Chinese numeral glosses for Arabic digits.
  4. hksl_numerals.py & lexicon_bank.py — comma-grouped amounts (`HK$12,500`, `HK$250,000`),
     currency code preservation (`US$50` -> USD), amounts >= 100,000 without crash,
     `parse_hksl_cardinal_glosses(("十", "萬")) == 100000`, Cantonese shorthand (`兩萬五` -> 25000,
     `二百五` -> 250, `二百零五` -> 205), and removal of `"百": ("一百",)` alias corruption.
  5. planning.py, main.py & motion_v3.py — `local_plan()` idiom safety (`不斷進步`, `無問題`, `唔該晒`),
     civic mode blocking `OPENDEAF_V3_ALLOW_ALL_WORDS` high-stakes bypass, fail-closed abstention
     before streaming binary OD3M chunks when civic verification fails, blocking `fallback_sample`
     in high-stakes mode, and backward-compatible `LOC_FL`/`LOC_FR` on `LociAnchors`.
"""
from __future__ import annotations

import ast
from dataclasses import replace
from fractions import Fraction
import json
from pathlib import Path
import shutil
import sys
from types import SimpleNamespace
from uuid import uuid4

import pytest
from pydantic import ValidationError
import torch

_REPO_ROOT = Path(__file__).resolve().parents[3]
for _extra in (
    _REPO_ROOT / "models" / "opendeaf-motion",
    _REPO_ROOT / "services" / "bridge",
    _REPO_ROOT / "packages" / "pose" / "python",
    _REPO_ROOT / "scripts",
):
    if str(_extra) not in sys.path:
        sys.path.insert(0, str(_extra))

from opendeaf_motion.clause_compiler import (
    NMM_COND_BROW_FORWARD,
    NMM_NEG_BACKWARD_TILT,
    PROTECTED_CANTONESE_COMPOUNDS,
    build_source_ledger,
    compile_hksl_utterance,
    verify_compiled_utterance,
)
from opendeaf_motion.discourse_grammar import (
    DiscourseState,
    _verify_llm_clause_safety,
    analyze_clause_discourse,
    detect_modal_polarity,
)
from opendeaf_motion.hksl_numerals import (
    extract_numeral_obligations,
    int_to_hksl_glosses,
    parse_chinese_numeral_text,
    parse_hksl_cardinal_glosses,
)
from opendeaf_motion.lexicon_bank import HKSL_CANONICAL_ALIASES, HKSLLexiconBank


def _bank(*keys: str) -> HKSLLexiconBank:
    return HKSLLexiconBank(
        {k: [{"clip_id": f"cid_{k}", "source_dataset": "fixture"}] for k in keys},
        {f"cid_{k}": torch.zeros((24, 8), dtype=torch.float32) for k in keys},
        latent_dim=8,
    )


# ============================================================================
# 1. FORMAL BEND v2 & HONEST PROVER SCRIPT (NO HARDCODED passed: True THEATER)
# ============================================================================
def test_bend_v2_all_18_laws_verified_by_real_compiler(tmp_path):
    import prove_opendeaf_wave2 as prover

    # Verify scripts/prove_opendeaf_wave2.py contains NO hardcoded dict entry `"passed": True`
    src = (_REPO_ROOT / "scripts" / "prove_opendeaf_wave2.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.Dict):
            for k, v in zip(node.keys, node.values):
                if (
                    isinstance(k, ast.Constant)
                    and k.value == "passed"
                    and isinstance(v, ast.Constant)
                    and v.value is True
                ):
                    pytest.fail("Hardcoded '\"passed\": True' dict literal found in prove_opendeaf_wave2.py")

    res = prover.verify_bend_formal_proofs(repo_root=_REPO_ROOT)
    assert res["law_count"] == 18
    assert res["sha256"]["formal/OpenDeafKernel.bend"]
    assert res["sha256"]["formal/LAWS.bend"]
    assert res["sha256"]["formal/PROOF.bend"]
    assert res["passed"] is True, f"Bend verification failed: {res}"
    assert res["verified"] is True
    assert res["exit_code"] == 0
    assert "ALL PROOFS CHECK" in res["stdout"]
    assert len(res["proven_laws"]) == 18
    for law_name in (
        "directional_rejects_same_locus",
        "status6_off_diag_rejected",
        "high_stakes_gate_fail_closed",
        "locus_v2_none_and_overflow_safe",
        "qty_list_conserves_all",
        "place_value_round_trip",
    ):
        assert law_name in res["proven_laws"]

    # Missing bend binary MUST honestly report passed=False (never theater!)
    unverified = prover.verify_bend_formal_proofs(repo_root=_REPO_ROOT, bend_bin="/nonexistent/bend")
    assert unverified["passed"] is False
    assert unverified["verified"] is False
    assert unverified["exit_code"] is None
    assert "UNVERIFIED" in unverified["verdict"]
    assert unverified["proven_laws"] == []

    # Broken Bend proof MUST honestly report passed=False and non-zero exit code!
    broken_formal = tmp_path / "formal"
    shutil.copytree(_REPO_ROOT / "formal", broken_formal)
    (broken_formal / "PROOF.bend").write_text(
        (broken_formal / "PROOF.bend").read_text(encoding="utf-8").replace(
            "def Laws.backpressure_rejects_overflow():\n  {==}",
            "def Laws.backpressure_rejects_overflow():\n  False{}",
        ),
        encoding="utf-8",
    )
    failed = prover.verify_bend_formal_proofs(repo_root=tmp_path)
    assert failed["passed"] is False
    assert failed["exit_code"] != 0
    assert failed["proven_laws"] == []


# ============================================================================
# 2. CLAUSE COMPILER: 仲未/還未, 除非, DOUBLE NEGATION, DUPLICATE KEYS, 百 vs 一百
# ============================================================================
@pytest.mark.parametrize("decl_not_yet", ["仲未。", "仲未", "還未", "還未。", "仍未", "尚未", "我仲未。", "我未。"])
def test_declarative_not_yet_never_stripped_to_affirmative(decl_not_yet):
    bank = _bank("尚未", "我", "不")
    utt = compile_hksl_utterance(decl_not_yet, bank)
    assert len(utt.clauses) == 1
    clause = utt.clauses[0]
    assert clause.ledger.polarity == "negative", (decl_not_yet, clause.ledger)
    assert clause.polarity == "negative", (decl_not_yet, clause)
    assert clause.spatial.modal_polarity == "not_yet", (decl_not_yet, clause.spatial)
    assert clause.ledger.question_type == "none", (decl_not_yet, clause.ledger)
    assert NMM_NEG_BACKWARD_TILT in clause.nmm_cues
    assert utt.verification.passed


@pytest.mark.parametrize("polar_q", ["你食咗飯未呀？", "你食咗飯未", "食飯未？", "食飯未呀"])
def test_interrogative_clause_final_mei_stays_polar_question(polar_q):
    bank = _bank("你", "食飯")
    utt = compile_hksl_utterance(polar_q, bank)
    clause = utt.clauses[0]
    assert clause.polarity == "affirmative"
    assert clause.ledger.question_type == "polar"
    assert utt.verification.passed


def test_conditional_unless_cue_and_relation():
    bank = _bank("除非", "醫生", "落雨", "去", "停", "藥", "唔好")
    utt = compile_hksl_utterance("除非醫生指示，唔好停藥", bank)
    assert len(utt.clauses) == 2
    first = utt.clauses[0]
    assert first.ledger.is_conditional_protasis is True
    assert NMM_COND_BROW_FORWARD in first.nmm_cues
    assert first.spatial.relation == "CONDITION"


def test_double_non_modal_negation_never_collapses_to_single_negative():
    bank = _bank("食藥", "藥", "資格", "去", "不", "唔", "唔係", "沒有")

    # High-stakes double negation ("唔係唔食藥") MUST fail-closed as unresolved, NEVER single negative!
    hs = compile_hksl_utterance("唔係唔食藥", bank)
    c_hs = hs.clauses[0]
    assert hs.is_high_stakes is True
    assert c_hs.ledger.is_double_negation is True
    assert c_hs.polarity == "unresolved"
    assert c_hs.polarity != "negative"
    assert hs.verification.passed is False
    assert hs.safety_banner_required is True

    # Non-high-stakes double negation ("並非沒有資格", "唔係唔去") MUST emit qualified affirmative, NEVER single negative!
    for phrase, expected_core in (("並非沒有資格", "資格"), ("唔係唔去", "去")):
        utt = compile_hksl_utterance(phrase, bank)
        c = utt.clauses[0]
        assert c.ledger.is_double_negation is True
        assert c.polarity == "affirmative", (phrase, c)
        assert c.polarity != "negative"
        assert NMM_NEG_BACKWARD_TILT not in c.nmm_cues
        assert not any(t.is_negation for t in c.tokens)
        assert any(expected_core in (t.gloss, t.surface) for t in c.tokens)
        assert utt.verification.passed

    # Coordinated negation ("唔食又唔飲") MUST remain negative!
    coord = compile_hksl_utterance("唔食又唔飲", _bank("食", "飲", "唔", "不"))
    assert coord.clauses[0].polarity == "negative"
    assert coord.clauses[0].ledger.is_double_negation is False


def test_protected_cantonese_compounds_has_zero_duplicate_keys():
    path = _REPO_ROOT / "models" / "opendeaf-motion" / "opendeaf_motion" / "clause_compiler.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "PROTECTED_CANTONESE_COMPOUNDS":
                    assert isinstance(node.value, ast.Dict)
                    keys = [k.value for k in node.value.keys if isinstance(k, ast.Constant)]
                    assert len(keys) == len(set(keys)), f"Duplicate keys in PROTECTED_CANTONESE_COMPOUNDS!"
    assert PROTECTED_CANTONESE_COMPOUNDS["醫療券"] == ("醫院", "錢")
    assert PROTECTED_CANTONESE_COMPOUNDS["預算案"] == ("政府", "錢", "計劃")


def test_hundred_place_value_separated_from_atomic_yibai():
    # lexicon_bank must NOT alias 百 -> 一百
    assert "百" not in HKSL_CANONICAL_ALIASES

    # Bank with atomic 一百 ONLY (no 百 / 百_UNIT)
    bank_atomic_only = _bank("一", "二", "三", "五", "十", "一百", "元")
    # Compound numerals MUST NOT match 一百!
    for text in ("123", "200", "500"):
        utt = compile_hksl_utterance(text, bank_atomic_only)
        assert utt.verification.passed, (text, utt.verification.violations)
        matched_keys = [t.matched_key for c in utt.clauses for t in c.tokens]
        assert "一百" not in matched_keys, f"Corrupted {text} by aliasing 百->一百: {matched_keys}"
    # Atomic 100 CAN match atomic 一百 cleanly
    utt_100 = compile_hksl_utterance("100", bank_atomic_only)
    assert utt_100.verification.passed
    assert [t.matched_key for t in utt_100.clauses[0].tokens] == ["一百"]

    # Verifier MUST REJECT forged ("二", "一百") for "200" and ("一", "一百", "二", "十", "三") for "123"!
    for text in ("200", "123", "500"):
        utt = compile_hksl_utterance(text, bank_atomic_only)
        clause = utt.clauses[0]
        corrupted = replace(
            clause,
            tokens=tuple(
                replace(t, matched_key="一百", clip_id="cid_一百") if t.gloss == "百" else t
                for t in clause.tokens
            ),
        )
        rep = verify_compiled_utterance(text, [corrupted])
        assert rep.quantities_preserved is False, f"Verifier failed to reject 百->一百 corruption on {text}"
        assert rep.passed is False

    # Bank with BOTH atomic 一百 and place-value 百_UNIT keeps them cleanly separated!
    bank_both = _bank("一", "二", "三", "五", "十", "一百", "百_UNIT")
    assert [t.matched_key for t in compile_hksl_utterance("100", bank_both).clauses[0].tokens] == ["一百"]
    assert [t.matched_key for t in compile_hksl_utterance("200", bank_both).clauses[0].tokens] == ["二", "百_UNIT"]
    assert [t.matched_key for t in compile_hksl_utterance("123", bank_both).clauses[0].tokens] == [
        "一", "百_UNIT", "二", "十", "三",
    ]


# ============================================================================
# 3. DISCOURSE GRAMMAR: LRU EVICTION, NOT_YET, CANTONESE PASSIVE, LLM DIGITS
# ============================================================================
def test_discourse_state_5th_referent_atomic_lru_eviction_zero_collision():
    state = DiscourseState()
    s1 = state.bind_referent("特首")
    s2 = state.bind_referent("市民")
    s3 = state.bind_referent("醫生")
    s4 = state.bind_referent("病人")
    assert len({s1, s2, s3, s4}) == 4
    assert state.overflow_transitions == []

    # Touch 特首 so 市民 becomes least-recently-used!
    assert state.bind_referent("特首") == s1

    # 5th referent MUST evict LRU (市民 @ LOC_R) atomically and record explicit overflow_reanchor!
    s5 = state.bind_referent("護士")
    assert s5 == s2  # LOC_R was LRU
    assert "市民" not in state.referent_to_locus
    assert state.referent_to_locus["護士"] == s5
    assert state.locus_to_referent[s5] == "護士"
    # Strict bijection invariant: no two referents ever share a slot!
    assert len(state.referent_to_locus) == len(state.locus_to_referent) == 4
    assert all(state.locus_to_referent[slot] == ref for ref, slot in state.referent_to_locus.items())
    assert len(state.overflow_transitions) == 1
    assert state.overflow_transitions[0] == {
        "event": "overflow_reanchor",
        "slot": s5,
        "evicted_referent": "市民",
        "new_referent": "護士",
    }


@pytest.mark.parametrize(
    "text",
    ["仲未。", "仍未公布", "還未批核", "尚未完成", "暫未收到", "病人未簽名", "報告未出"],
)
def test_broadened_not_yet_detection(text):
    assert detect_modal_polarity(text, "negative") == "not_yet"


@pytest.mark.parametrize(
    ("text", "expected_verb"),
    [
        ("病人畀醫生轉介", "轉介"),
        ("病人被醫生轉介", "轉介"),
        ("病人俾醫生轉介", "轉介"),
        ("病人畀醫生轉介去專科", "轉介"),
    ],
)
def test_cantonese_passive_preserves_actor_and_recipient_without_inversion(text, expected_verb):
    state = DiscourseState()
    d = analyze_clause_discourse(0, text, "affirmative", state)
    assert state.referent_to_locus["病人"] == "LOC_L"
    assert state.referent_to_locus["醫生"] == "LOC_R"
    # Actor MUST be 醫生 (LOC_R) and Recipient MUST be 病人 (LOC_L) — NEVER inverted!
    assert d.is_passive is True
    assert d.actor_locus == "LOC_R"
    assert d.recipient_locus == "LOC_L"
    assert d.directional_verb == expected_verb


def test_active_dative_and_agreeing_verbs_not_misclassified_as_passive():
    for text, exp_actor, exp_rec in (
        ("我幫你", "SIGNER", "ADDRESSEE"),
        ("你幫我", "ADDRESSEE", "SIGNER"),
        ("我俾你", "SIGNER", "ADDRESSEE"),
        ("我俾你錢", "SIGNER", "ADDRESSEE"),
        ("我話俾你聽", "SIGNER", "ADDRESSEE"),
    ):
        state = DiscourseState()
        d = analyze_clause_discourse(0, text, "affirmative", state)
        assert d.is_passive is False, (text, d)
        assert (d.actor_locus, d.recipient_locus) == (exp_actor, exp_rec), (text, d)


def test_verify_llm_clause_safety_accepts_hksl_chinese_numeral_glosses():
    # Valid Chinese HKSL glosses MUST satisfy Arabic source digits!
    for digits, glosses in (
        ({"56"}, ["五", "十", "六", "分鐘"]),
        ({"56"}, ["五十六"]),
        ({"123"}, ["一", "百", "二", "十", "三", "人"]),
        ({"25000"}, ["兩萬五", "元"]),
        ({"250000"}, ["二", "十", "五", "萬", "元"]),
        ({"999"}, ["九", "九", "九"]),
        ({"007"}, ["零", "零", "七"]),
    ):
        ok, reason = _verify_llm_clause_safety(
            "affirmative",
            digits,
            {"glosses": glosses, "polarity": "affirmative", "actor_locus": "NONE", "recipient_locus": "NONE"},
        )
        assert ok is True, f"Falsely rejected valid HKSL numeral {glosses} for {digits}: {reason}"

    # Wrong / dropped / leading-zero-stripped quantities MUST STILL BE REJECTED!
    for digits, bad_glosses in (
        ({"56"}, ["五", "十", "七"]),
        ({"56"}, ["分鐘"]),
        ({"999"}, ["九"]),
        ({"007"}, ["七"]),
        ({"500"}, ["五", "一百"]),
    ):
        ok, reason = _verify_llm_clause_safety(
            "affirmative",
            digits,
            {"glosses": bad_glosses, "polarity": "affirmative", "actor_locus": "NONE", "recipient_locus": "NONE"},
        )
        assert ok is False and "missing_quantity" in reason, (digits, bad_glosses, ok, reason)


# ============================================================================
# 4. HKSL NUMERALS: COMMAS, CURRENCY CODES, >=100K, ("十","萬"), SHORTHAND
# ============================================================================
def test_hksl_numerals_commas_currency_large_amounts_and_shorthand():
    # Comma-grouped amounts (never truncated at comma, never crashes >= 100,000!)
    ob_12500, = extract_numeral_obligations("資助金額為HK$12,500")
    assert ob_12500.kind == "currency"
    assert ob_12500.value == Fraction(12500)
    assert ob_12500.unit == "HKD"
    assert ob_12500.glosses == ("一", "萬", "二", "千", "五", "百", "元")

    ob_250k, = extract_numeral_obligations("上限為HK$250,000")
    assert ob_250k.kind == "currency"
    assert ob_250k.value == Fraction(250_000)
    assert ob_250k.unit == "HKD"
    assert ob_250k.glosses == ("二", "十", "五", "萬", "元")

    # Clause compiler must NOT split "HK$12,500" or "HK$250,000" at the thousands comma!
    ledgers = build_source_ledger("資助上限為HK$250,000")
    assert len(ledgers) == 1
    assert len(ledgers[0].quantities) == 1
    assert ledgers[0].quantities[0].value == Fraction(250_000)

    # Currency code preservation: US$50 MUST be USD (NOT HKD!)
    ob_usd, = extract_numeral_obligations("收費US$50")
    assert ob_usd.kind == "currency"
    assert ob_usd.value == Fraction(50)
    assert ob_usd.unit == "USD"
    assert ob_usd.glosses == ("五", "十", "美元")

    # Amounts >= 100,000 & parse_hksl_cardinal_glosses(("十", "萬"))
    assert int_to_hksl_glosses(100_000) == ("十", "萬")
    assert parse_hksl_cardinal_glosses(("十", "萬")) == 100_000
    for large_n in (
        100_000, 100_005, 125_000, 250_000, 999_999,
        1_000_000, 12_345_678, 100_000_000, 100_050_003, 999_999_999_999,
    ):
        g = int_to_hksl_glosses(large_n)
        assert parse_hksl_cardinal_glosses(g) == large_n, (large_n, g)

    # Cantonese shorthand: 兩萬五 -> 25000, 二百五 -> 250, 二百零五 -> 205, 兩萬零五 -> 20005
    assert parse_chinese_numeral_text("兩萬五") == 25_000
    assert parse_chinese_numeral_text("二百五") == 250
    assert parse_chinese_numeral_text("二百零五") == 205
    assert parse_chinese_numeral_text("兩萬零五") == 20_005
    assert parse_chinese_numeral_text("三千二") == 3_200
    assert parse_chinese_numeral_text("三千零二") == 3_002
    assert parse_chinese_numeral_text("十萬") == 100_000
    assert parse_chinese_numeral_text("二十五萬") == 250_000

    ob_25k, = extract_numeral_obligations("月薪兩萬五蚊")
    assert ob_25k.value == Fraction(25_000)
    ob_250, = extract_numeral_obligations("一共二百五蚊")
    assert ob_250.value == Fraction(250)
    ob_205, = extract_numeral_obligations("一共二百零五蚊")
    assert ob_205.value == Fraction(205)


# ============================================================================
# 5. BRIDGE PLANNING, CIVIC FAIL-CLOSED GATE & MOTION V3 LOCI ANCHORS
# ============================================================================
def test_bridge_local_plan_zero_false_headshake_neg_on_idioms():
    from opendeaf_bridge.planning import PlanRequest, local_plan

    for positive_idiom in ("不斷進步", "無問題", "唔該晒", "不停學習", "冇問題", "唔緊要", "唔使客氣"):
        plan = local_plan(PlanRequest(text=positive_idiom, sign_language="hksl"))
        assert "[HEADSHAKE_NEG]" not in plan.nmm_tags, (positive_idiom, plan.nmm_tags)

    # Declarative 仲未。 / 還未 still triggers negation (not polar question!)
    for decl_not_yet in ("仲未。", "還未"):
        plan = local_plan(PlanRequest(text=decl_not_yet, sign_language="hksl"))
        assert "[HEADSHAKE_NEG]" in plan.nmm_tags
        assert "[BROW_UP_YN_Q]" not in plan.nmm_tags


def test_bridge_civic_mode_blocks_allow_all_words_high_stakes_bypass(monkeypatch):
    from fastapi.testclient import TestClient
    from opendeaf_bridge import main as bridge_main

    monkeypatch.setenv("OPENDEAF_V3_ALLOW_ALL_WORDS", "1")

    # 1. With civic_receipt_v1 capability -> high-stakes MUST stay blocked!
    for text in ("take 500 mg", "call 999", "每日食兩粒藥", "唔好空肚食"):
        cmd = bridge_main.MotionV3SynthesisCommand(
            type="synthesize", text=text, sign_language="hksl", capabilities=["civic_receipt_v1"],
        )
        elig = bridge_main._evaluate_v3_synthesis_eligibility(cmd)
        assert elig["eligible"] is False, (text, elig)
        assert elig["status"] == "blocked_high_stakes"

    # 2. With OPENDEAF_CIVIC_MODE=1 env -> high-stakes MUST stay blocked even without capability flag!
    monkeypatch.setenv("OPENDEAF_CIVIC_MODE", "1")
    with TestClient(bridge_main.app) as client:
        with client.websocket_connect("/api/v3/motion/stream") as ws:
            ws.send_json({
                "type": "synthesize",
                "text": "take 500 mg",
                "sign_language": "hksl",
                "fallback_sample": True,
            })
            msg = ws.receive_json()
            assert msg["type"] == "error" and msg["code"] == "safety_blocked"


def test_bridge_civic_verification_failure_abstains_before_any_od3m_binary_chunk(monkeypatch):
    from contextlib import asynccontextmanager
    from fastapi.testclient import TestClient
    from opendeaf_pose.motion_v3 import MotionFrame
    from opendeaf_bridge import main as bridge_main
    from opendeaf_bridge.motion_v3_runtime import MotionV3Runtime, PreparedMotionStream

    runtime = MotionV3Runtime()

    @asynccontextmanager
    async def _fake_stream(*args, **kwargs):
        yield PreparedMotionStream(
            engine_info={"cfm_mode": "test"},
            controls_applied=(),
            motion=iter([[MotionFrame()] * 6]),
            anchor_schedule=None,  # Causes build_civic_receipt -> verification_passed=False!
        )

    monkeypatch.setattr(runtime, "stream_synthesize", _fake_stream)
    monkeypatch.setattr(bridge_main, "motion_v3_runtime", runtime)

    with TestClient(bridge_main.app) as client:
        with client.websocket_connect("/api/v3/motion/stream") as ws:
            ws.send_json({
                "type": "synthesize",
                "text": "we eat dinner at home",
                "sign_language": "hksl",
                "capabilities": ["civic_receipt_v1", "incremental_commits_v1"],
            })
            first = ws.receive_json()
            second = ws.receive_json()
            assert first["type"] == "civic_receipt"
            assert first["verification_passed"] is False
            assert second["type"] == "abstain"
            assert second["code"] == "civic_verification_failed"
            # Verify WebSocket closes cleanly with ZERO binary OD3M frames sent!
            msg = ws.receive()
            assert msg["type"] == "websocket.close"


def test_bridge_blocks_fallback_sample_in_high_stakes_mode(monkeypatch):
    from contextlib import asynccontextmanager
    from fastapi.testclient import TestClient
    from opendeaf_bridge import main as bridge_main
    from opendeaf_bridge.motion_v3_runtime import ModelUnavailableError, MotionV3Runtime

    # Even when OPENDEAF_V3_ALLOW_ALL_WORDS=1 lets a high-stakes family prompt reach synthesis,
    # ModelUnavailableError MUST NEVER silently stream a diagnostic fallback sample!
    monkeypatch.setenv("OPENDEAF_V3_ALLOW_ALL_WORDS", "1")
    monkeypatch.delenv("OPENDEAF_CIVIC_MODE", raising=False)

    runtime = MotionV3Runtime()

    @asynccontextmanager
    async def _unavailable(*args, **kwargs):
        raise ModelUnavailableError("checkpoints offline")
        yield  # pragma: no cover

    monkeypatch.setattr(runtime, "stream_synthesize", _unavailable)
    monkeypatch.setattr(bridge_main, "motion_v3_runtime", runtime)

    with TestClient(bridge_main.app) as client:
        with client.websocket_connect("/api/v3/motion/stream") as ws:
            ws.send_json({
                "type": "synthesize",
                "text": "爸爸記得食兩粒藥",
                "sign_language": "hksl",
                "fallback_sample": True,
            })
            msg = ws.receive_json()
            assert msg["type"] == "error"
            assert msg["code"] == "v3_model_unavailable"


def test_motion_v3_loci_anchors_supports_optional_loc_fl_and_loc_fr_backward_compat():
    from opendeaf_pose import motion_v3 as wire

    sid = str(uuid4())
    # 1. Backward-compatible 2-slot & 4-slot payloads MUST NOT emit LOC_FL/LOC_FR when unset!
    legacy_4 = wire.LociAnchors(
        LOC_L=[-0.25, 1.24, 0.40],
        LOC_R=[0.25, 1.24, 0.40],
        LOC_CENTER=[0.0, 1.15, 0.45],
        LOC_TOP=[0.0, 1.38, 0.42],
    )
    dumped_4 = legacy_4.model_dump(mode="json")
    assert set(dumped_4.keys()) == {"LOC_L", "LOC_R", "LOC_CENTER", "LOC_TOP"}
    assert "LOC_FL" not in dumped_4 and "LOC_FR" not in dumped_4

    # 2. Optional LOC_FL and LOC_FR 3D float tuples validate & round-trip cleanly!
    loci_msg_dict = {
        "type": "loci",
        "schema_id": wire.SCHEMA_ID,
        "stream_id": sid,
        "metadata_revision": 1,
        "anchors": {
            "LOC_L": [-0.25, 1.24, 0.40],
            "LOC_R": [0.25, 1.24, 0.40],
            "LOC_FL": [-0.38, 1.24, 0.35],
            "LOC_FR": [0.38, 1.24, 0.35],
        },
        "source_span_ids": ["clause-0"],
    }
    parsed = wire.CONTROL_MESSAGES.validate_json(json.dumps(loci_msg_dict))
    assert parsed.anchors.LOC_FL == (-0.38, 1.24, 0.35)
    assert parsed.anchors.LOC_FR == (0.38, 1.24, 0.35)
    assert json.loads(parsed.model_dump_json()) == loci_msg_dict

    # 3. Invalid LOC_FL / LOC_FR (bools, NaN/Inf, wrong length) and unknown loci still fail closed!
    for bad in (
        {"LOC_FL": [True, 0.0, 0.0]},
        {"LOC_FR": [0.1, 0.2]},
        {"LOC_FL": [float("nan"), 0.0, 0.0]},
        {"LOC_UNKNOWN": [0.0, 0.0, 0.0]},
    ):
        with pytest.raises(ValidationError):
            wire.LociAnchors(LOC_L=None, LOC_R=None, **bad)


def test_unpunctuated_cantonese_modal_clause_splitting() -> None:
    """Unpunctuated Cantonese multi-clause speech splits cleanly before modal imperatives."""
    ledgers = build_source_ledger("我今日仲未食午飯唔使等我")
    assert len(ledgers) == 2
    assert ledgers[0].text == "我今日仲未食午飯"
    assert ledgers[0].polarity == "negative"
    assert ledgers[1].text == "唔使等我"
    assert ledgers[1].polarity == "neg_modal"

    short_ledgers = build_source_ledger("我未食唔使等")
    assert len(short_ledgers) == 2
    assert short_ledgers[0].text == "我未食"
    assert short_ledgers[1].text == "唔使等"

    # Coordinated "唔使等亦唔好入場" must NOT split on "亦唔好"
    coord_ledgers = build_source_ledger("唔使等亦唔好入場")
    assert len(coord_ledgers) == 1

