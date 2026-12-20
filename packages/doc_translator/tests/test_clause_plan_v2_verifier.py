# SPDX-License-Identifier: Apache-2.0
"""SourceLedger, ClausePlanV2, V1-V6 Verifier & Adversarial Mutation Suite."""

from __future__ import annotations

from fractions import Fraction

from pydantic import ValidationError
import pytest

from opendeaf_doc_translator import (
    BidirectionalVerifier,
    ClausePlanV2,
    CodePointSpan,
    DeterministicFastPlanner,
    DocumentDiscourseState,
    HighStakesAbstentionGate,
    HKSLNMMControlsV2,
    QuantityObligationV2,
    SignUnitV2,
    SourceBlock,
    SourceDocument,
    classify_clause_status6,
    extract_source_ledger,
    ingest_txt,
)


def _plan_text(text: str, *, domain: str = "medical", known_lexicon=None):
    doc = ingest_txt(text, doc_id="test_doc", domain=domain)  # type: ignore[arg-type]
    ledger = extract_source_ledger(doc)
    planner = DeterministicFastPlanner(known_lexicon=known_lexicon)
    plan = planner.plan(doc, ledger, DocumentDiscourseState())
    verifier = BidirectionalVerifier()
    gate = HighStakesAbstentionGate()
    return doc, ledger, plan, verifier, gate


def test_ledger_status6_false_negation_double_neg_unless_and_passive() -> None:
    # False-negation idioms -> ASSERTED (never NEGATED)
    for phrase in ("系統不斷進步", "完全無問題", "唔該晒你"):
        status, _, _, _, _ = classify_clause_status6(phrase)
        assert status == "ASSERTED", f"{phrase} misclassified as {status}"

    # Standalone trailing NOT_YET (fixing clause_compiler.py:376 bug!)
    assert classify_clause_status6("仲未。")[0] == "NOT_YET"
    assert classify_clause_status6("未。")[0] == "NOT_YET"
    assert classify_clause_status6("病人仲未食藥")[0] == "NOT_YET"

    # Distinct 6-way Status6
    assert classify_clause_status6("唔使排隊")[0] == "NOT_REQUIRED"
    assert classify_clause_status6("唔好排隊")[0] == "PROHIBITED"
    assert classify_clause_status6("市民不得吸煙")[0] == "PROHIBITED"
    assert classify_clause_status6("佢唔去醫院")[0] == "NEGATED"
    assert classify_clause_status6("你有冇食藥？")[0] == "UNSPECIFIED"
    assert classify_clause_status6("你食飯未？")[0] == "UNSPECIFIED"

    # Double negation -> ASSERTED (NOT flattened to NEGATED)
    st_dn, ops_dn, is_dn, _, _ = classify_clause_status6("我唔係唔食藥")
    assert st_dn == "ASSERTED" and is_dn is True and ops_dn == ("唔係唔",)

    # "除非" unless splitting preserves both clauses cleanly
    doc_u = ingest_txt("除非醫生批准，否則唔可以停藥。", domain="medical")
    led_u = extract_source_ledger(doc_u)
    assert len(led_u.clauses) == 2
    assert led_u.clauses[0].has_unless_clause is True
    assert led_u.clauses[0].status == "UNSPECIFIED"
    assert led_u.clauses[1].status == "PROHIBITED"

    # Cantonese passive inversion fix ("病人畀醫生轉介" -> actor=醫生, recipient=病人)
    doc_p, led_p, plan_p, verifier, gate = _plan_text("病人畀醫生轉介。", domain="medical")
    assert led_p.clauses[0].passive_inverted is True
    assert led_p.clauses[0].actor_surface == "醫生"
    assert led_p.clauses[0].recipient_surface == "病人"
    arc = plan_p.clauses[0].directional_arcs[0]
    assert arc.actor_surface == "醫生" and arc.recipient_surface == "病人"
    assert arc.actor_locus != arc.recipient_locus
    rep = verifier.verify(doc_p, led_p, plan_p)
    assert rep.passed is True
    assert gate.evaluate(doc_p, led_p, plan_p, rep).action == "emit"

    # Multi-verb clause supporting N=2 DirectionalArcs in one clause
    doc_2v, led_2v, plan_2v, verifier, _ = _plan_text("醫生幫病人又通知護士。", domain="general")
    assert len(plan_2v.clauses[0].directional_arcs) >= 2
    assert verifier.verify(doc_2v, led_2v, plan_2v).passed is True


def test_hksl_nmm_forbids_headshake_sze_2022() -> None:
    with pytest.raises(ValidationError):
        HKSLNMMControlsV2(sign_language="hksl", use_headshake=True)

    # False-negation phrase MUST emit ASSERTED with neg_backward_tilt=False, use_headshake=False
    doc, ledger, plan, verifier, gate = _plan_text("系統不斷進步。", domain="general")
    c0 = plan.clauses[0]
    assert c0.status == "ASSERTED"
    assert c0.nmm.use_headshake is False
    assert c0.nmm.neg_backward_tilt is False
    rep = verifier.verify(doc, ledger, plan)
    assert rep.passed is True
    assert gate.evaluate(doc, ledger, plan, rep).action == "emit"


def test_adversarial_mutation_status6_not_yet_negated_and_not_required_prohibited() -> None:
    # 1. Flip NOT_YET -> NEGATED
    doc, ledger, plan, verifier, gate = _plan_text("病人仲未食藥。", domain="medical")
    assert verifier.verify(doc, ledger, plan).passed is True

    mutated_c0 = plan.clauses[0].model_copy(update={"status": "NEGATED"})
    bad_plan = plan.model_copy(update={"clauses": (mutated_c0,)})
    rep = verifier.verify(doc, ledger, bad_plan)
    assert rep.passed is False
    assert any(v.rule == "V1" and v.code == "V1_STATUS6_MISMATCH" for v in rep.violations)
    dec = gate.evaluate(doc, ledger, bad_plan, rep)
    assert dec.action == "abstain_to_human"
    assert dec.frames_emitted_allowed is False
    assert dec.wire_event["type"] == "abstain" and dec.wire_event["frames"] == 0

    # 2. Flip NOT_REQUIRED -> PROHIBITED
    doc2, ledger2, plan2, verifier2, gate2 = _plan_text("市民唔使排隊。", domain="civic_gov")
    assert ledger2.clauses[0].status == "NOT_REQUIRED"
    bad_plan2 = plan2.model_copy(update={"clauses": (plan2.clauses[0].model_copy(update={"status": "PROHIBITED"}),)})
    rep2 = verifier2.verify(doc2, ledger2, bad_plan2)
    assert rep2.passed is False
    assert any(v.rule == "V1" for v in rep2.violations)
    assert gate2.evaluate(doc2, ledger2, bad_plan2, rep2).action == "abstain_to_human"

    # 3. Flip PROHIBITED -> NOT_REQUIRED
    doc3, ledger3, plan3, verifier3, gate3 = _plan_text("市民不得吸煙。", domain="civic_gov")
    assert ledger3.clauses[0].status == "PROHIBITED"
    bad_plan3 = plan3.model_copy(update={"clauses": (plan3.clauses[0].model_copy(update={"status": "NOT_REQUIRED"}),)})
    rep3 = verifier3.verify(doc3, ledger3, bad_plan3)
    assert rep3.passed is False
    assert gate3.evaluate(doc3, ledger3, bad_plan3, rep3).action == "abstain_to_human"


def test_adversarial_mutation_56_to_65_and_us50_to_hk50() -> None:
    # 1. Mutate 56 -> 65 ONLY in SignUnitV2 numeral glosses while leaving metadata untouched!
    doc, ledger, plan, verifier, gate = _plan_text("醫院有 56 位病人。", domain="medical")
    assert verifier.verify(doc, ledger, plan).passed is True
    c0 = plan.clauses[0]
    mutated_units = []
    for u in c0.sign_units:
        if u.is_numeral_atom and u.gloss == "五":
            mutated_units.append(u.model_copy(update={"gloss": "六"}))
        elif u.is_numeral_atom and u.gloss == "六":
            mutated_units.append(u.model_copy(update={"gloss": "五"}))
        else:
            mutated_units.append(u)
    bad_plan = plan.model_copy(update={"clauses": (c0.model_copy(update={"sign_units": tuple(mutated_units)}),)})
    rep = verifier.verify(doc, ledger, bad_plan)
    assert rep.passed is False
    assert any(v.rule == "V2" and v.code == "V2_QUANTITY_ROUNDTRIP_MISMATCH" for v in rep.violations)
    assert gate.evaluate(doc, ledger, bad_plan, rep).action == "abstain_to_human"

    # 2. Mutate US$50 -> HK$50 (both currency metadata AND gloss-only mutation caught!)
    doc_u, ledger_u, plan_u, verifier_u, gate_u = _plan_text("申請費用為 US$50。", domain="civic_gov")
    assert verifier_u.verify(doc_u, ledger_u, plan_u).passed is True
    cu = plan_u.clauses[0]
    bad_gloss_units = tuple(
        u.model_copy(update={"gloss": "港元"}) if (u.is_numeral_atom and u.gloss == "美元") else u
        for u in cu.sign_units
    )
    bad_plan_u = plan_u.model_copy(update={"clauses": (cu.model_copy(update={"sign_units": bad_gloss_units}),)})
    rep_u = verifier_u.verify(doc_u, ledger_u, bad_plan_u)
    assert rep_u.passed is False
    assert any(v.rule == "V2" and v.code == "V2_QUANTITY_CURRENCY_MISMATCH" for v in rep_u.violations)
    assert gate_u.evaluate(doc_u, ledger_u, bad_plan_u, rep_u).action == "abstain_to_human"

    # Also test metadata-level currency flip US$50 -> HK$50
    bad_q = cu.quantities[0].model_copy(update={"unit_canonical": "HKD"})
    bad_plan_u2 = plan_u.model_copy(update={"clauses": (cu.model_copy(update={"quantities": (bad_q,)}),)})
    rep_u2 = verifier_u.verify(doc_u, ledger_u, bad_plan_u2)
    assert rep_u2.passed is False
    assert gate_u.evaluate(doc_u, ledger_u, bad_plan_u2, rep_u2).action == "abstain_to_human"


def test_adversarial_mutation_actor_recipient_swap_headshake_and_truncation() -> None:
    # 1. Swap actor <-> recipient on "病人畀醫生轉介"
    doc, ledger, plan, verifier, gate = _plan_text("病人畀醫生轉介。", domain="medical")
    c0 = plan.clauses[0]
    arc = c0.directional_arcs[0]
    swapped_arc = arc.model_copy(
        update={
            "actor_surface": arc.recipient_surface,
            "recipient_surface": arc.actor_surface,
            "actor_locus": arc.recipient_locus,
            "recipient_locus": arc.actor_locus,
        }
    )
    bad_swap = plan.model_copy(update={"clauses": (c0.model_copy(update={"directional_arcs": (swapped_arc,)}),)})
    rep_swap = verifier.verify(doc, ledger, bad_swap)
    assert rep_swap.passed is False
    assert any(v.rule == "V4" and v.code == "V4_ROLE_DIRECTION_REVERSAL" for v in rep_swap.violations)
    assert gate.evaluate(doc, ledger, bad_swap, rep_swap).action == "abstain_to_human"

    # 2. Collapse actor_locus == recipient_locus
    collapsed_arc = arc.model_copy(update={"recipient_locus": arc.actor_locus})
    bad_col = plan.model_copy(update={"clauses": (c0.model_copy(update={"directional_arcs": (collapsed_arc,)}),)})
    rep_col = verifier.verify(doc, ledger, bad_col)
    assert rep_col.passed is False
    assert any(v.rule == "V4" and v.code == "V4_LOCUS_COLLISION" for v in rep_col.violations)

    # 3. Bypass Pydantic with model_construct to inject forbidden HKSL headshake -> V5 catches it!
    bad_nmm = HKSLNMMControlsV2.model_construct(
        sign_language="hksl",
        use_headshake=True,
        neg_backward_tilt=False,
        polar_brow_raise=False,
        wh_brow_raise_gaze=False,
        conditional_brow_forward=False,
        topic_brow_raise=False,
        role_shift_target=None,
    )
    bad_nmm_plan = plan.model_copy(update={"clauses": (c0.model_copy(update={"nmm": bad_nmm}),)})
    rep_nmm = verifier.verify(doc, ledger, bad_nmm_plan)
    assert rep_nmm.passed is False
    assert any(v.rule == "V5" and v.code == "V5_HKSL_HEADSHAKE_FORBIDDEN" for v in rep_nmm.violations)
    assert gate.evaluate(doc, ledger, bad_nmm_plan, rep_nmm).action == "abstain_to_human"

    # 4. Silent clause truncation -> V6 catches it!
    doc_m, ledger_m, plan_m, verifier_m, gate_m = _plan_text("第一句通知。\n\n第二句禁止吸煙。", domain="civic_gov")
    assert len(plan_m.clauses) == 2
    trunc_plan = plan_m.model_copy(
        update={"clauses": (plan_m.clauses[0],), "execution_order": (plan_m.clauses[0].clause_id,)}
    )
    rep_trunc = verifier_m.verify(doc_m, ledger_m, trunc_plan)
    assert rep_trunc.passed is False
    assert any(v.rule == "V6" and v.code == "V6_SILENT_TRUNCATION" for v in rep_trunc.violations)
    assert gate_m.evaluate(doc_m, ledger_m, trunc_plan, rep_trunc).action == "abstain_to_human"


def test_section_10b_bilingual_mismatch_and_meaning_v1_dispute_abstain() -> None:
    # Cap. 1 Section 10B mismatch: ZH says PROHIBITED + HK$500, EN says NOT_REQUIRED + US$500
    zh = "市民不得進入限制區，罰款 HK$500。"
    en = "Citizens need not enter the restricted zone, fee US$500."
    canonical = f"{zh}\n\n{en}"
    doc = SourceDocument.create(
        doc_id="cap1_10b_conflict",
        source_format="txt",
        canonical_text=canonical,
        domain="legal",
        blocks=(
            SourceBlock(
                block_id="zh_1",
                kind="paragraph",
                span=CodePointSpan(lo=0, hi=len(zh)),
                text=zh,
                language="yue-Hant-HK",
                bilingual_pair_block_id="en_1",
            ),
            SourceBlock(
                block_id="en_1",
                kind="paragraph",
                span=CodePointSpan(lo=len(zh) + 2, hi=len(canonical)),
                text=en,
                language="en-HK",
                bilingual_pair_block_id="zh_1",
            ),
        ),
    )
    ledger = extract_source_ledger(doc)
    assert len(ledger.bilingual_discrepancies) >= 2
    kinds = {d.kind for d in ledger.bilingual_discrepancies}
    assert "status_mismatch" in kinds and "currency_mismatch" in kinds

    plan = DeterministicFastPlanner().plan(doc, ledger, DocumentDiscourseState())
    rep = BidirectionalVerifier().verify(doc, ledger, plan)
    assert rep.passed is False
    assert any(v.rule == "V6" and v.code == "V6_SECTION_10B_CONFLICT" for v in rep.violations)

    dec = HighStakesAbstentionGate().evaluate(doc, ledger, plan, rep)
    assert dec.action == "abstain_to_human"
    assert dec.frames_emitted_allowed is False

    # opendeaf.meaning.v1 reader bridge with conflicting status -> forces abstain_to_human in high stakes!
    txt = "病人冇食藥。"
    doc_mv1 = ingest_txt(txt, doc_id="mv1_test", domain="medical")
    meaning_graph = {
        "schema": "opendeaf.meaning.v1",
        "source": {"text": txt, "language": "yue-Hant-HK", "offsets": "unicode_codepoints_half_open"},
        "readers": {
            "actions": {"state": "ran", "model": None},
            "interactions": {"state": "ran", "model": None},
            "messages": {"state": "not_requested", "model": None},
            "space": {"state": "not_requested", "model": None},
            "senses": {"state": "not_requested", "model": None},
            "quotes": {"state": "not_requested", "model": None},
        },
        "mentions": [],
        "events": [
            {
                "id": "e3-5",
                "predicate": {"start": 3, "end": 5, "text": "食藥"},
                "readings": [
                    {"reader": "actions", "status": "NEGATED"},
                    {"reader": "interactions", "status": "NOT_YET", "actor": None, "recipient": None},
                ],
                "interpretation": None,
                "binding": "unresolved",
                "actor": None,
                "recipient": None,
                "reported_in": None,
                "pronoun_links": [],
            }
        ],
        "quotes": [],
        "spatial": [],
        "senses": [],
        "issues": [
            {"kind": "conflicting_status", "nodes": ["e3-5"]},
            {"kind": "unresolved_roles", "nodes": ["e3-5"]},
        ],
        "interpretation": "partial_hypotheses",
        "verified_sign_plan": False,
    }
    led_mv1 = extract_source_ledger(doc_mv1, meaning_graph=meaning_graph)
    assert led_mv1.clauses[0].has_dispute is True
    assert any("conflicting_status" in iss for iss in led_mv1.meaning_graph_issues)
    plan_mv1 = DeterministicFastPlanner().plan(doc_mv1, led_mv1, DocumentDiscourseState())
    rep_mv1 = BidirectionalVerifier().verify(doc_mv1, led_mv1, plan_mv1)
    dec_mv1 = HighStakesAbstentionGate().evaluate(doc_mv1, led_mv1, plan_mv1, rep_mv1)
    assert dec_mv1.action == "abstain_to_human"
    assert dec_mv1.frames_emitted_allowed is False


def test_adversarial_v2_ineq_leading_zero_v3_chronology_v4_silent_eviction_and_ambig_pronoun() -> None:
    # 1. V2 inequality flip (<= HK$20,000 -> >= HK$20,000) & leading-zero drop (007 -> 7)
    doc_i, led_i, plan_i, verifier, gate = _plan_text("入息 <= HK$20,000，編號 007。", domain="civic_gov")
    assert verifier.verify(doc_i, led_i, plan_i).passed is True
    assert len(plan_i.clauses) == 2
    c0_bad = plan_i.clauses[0].model_copy(
        update={"quantities": (plan_i.clauses[0].quantities[0].model_copy(update={"inequality": "ge"}),)}
    )
    c1_bad = plan_i.clauses[1].model_copy(
        update={"quantities": (plan_i.clauses[1].quantities[0].model_copy(update={"literal_id": "7"}),)}
    )
    bad_plan_i = plan_i.model_copy(update={"clauses": (c0_bad, c1_bad)})
    rep_i = verifier.verify(doc_i, led_i, bad_plan_i)
    assert rep_i.passed is False
    codes_i = {v.code for v in rep_i.violations}
    assert "V2_QUANTITY_INEQUALITY_MISMATCH" in codes_i
    assert "V2_IDENTIFIER_MISMATCH" in codes_i
    assert gate.evaluate(doc_i, led_i, bad_plan_i, rep_i).action == "abstain_to_human"

    # 2. V3 scrambled chronology & wrong nesting_depth
    doc_c, led_c, plan_c, verifier, gate = _plan_text("第一句通知。\n\n第二句覆診。", domain="medical")
    assert len(plan_c.clauses) == 2
    scrambled = plan_c.model_copy(update={"execution_order": tuple(reversed(plan_c.execution_order))})
    rep_sc = verifier.verify(doc_c, led_c, scrambled)
    assert rep_sc.passed is False
    assert any(v.rule == "V3" and v.code == "V3_CHRONOLOGY_VIOLATION" for v in rep_sc.violations)
    assert gate.evaluate(doc_c, led_c, scrambled, rep_sc).action == "abstain_to_human"

    bad_depth = plan_c.model_copy(
        update={"clauses": (plan_c.clauses[0].model_copy(update={"nesting_depth": 2}), plan_c.clauses[1])}
    )
    rep_d = verifier.verify(doc_c, led_c, bad_depth)
    assert rep_d.passed is False
    assert any(v.rule == "V3" and v.code == "V3_NESTING_CYCLE_OR_DEPTH" for v in rep_d.violations)

    # 3. V4 silent 5th-entity eviction (strip IX_<slot> gloss from eviction clause)
    doc_5, led_5, plan_5, verifier, gate = _plan_text(
        "醫生見病人。\n\n護士同藥劑師開會。\n\n傳譯員到場協助。",
        domain="medical",
    )
    assert verifier.verify(doc_5, led_5, plan_5).passed is True
    evict_idx = next(
        idx
        for idx, c in enumerate(plan_5.clauses)
        if any(tr.kind == "evict_and_reestablish" for tr in c.locus_transitions)
    )
    evict_clause = plan_5.clauses[evict_idx]
    stripped_units = tuple(u for u in evict_clause.sign_units if not u.gloss.startswith("IX_"))
    mutated_clauses = list(plan_5.clauses)
    mutated_clauses[evict_idx] = evict_clause.model_copy(update={"sign_units": stripped_units})
    bad_evict = plan_5.model_copy(update={"clauses": tuple(mutated_clauses)})
    rep_ev = verifier.verify(doc_5, led_5, bad_evict)
    assert rep_ev.passed is False
    assert any(v.rule == "V4" and v.code == "V4_SILENT_EVICTION" for v in rep_ev.violations)
    assert gate.evaluate(doc_5, led_5, bad_evict, rep_ev).action == "abstain_to_human"

    # 4. V5 spurious HEADSHAKE_NEG cue & spurious neg_backward_tilt on ASSERTED
    doc_a, led_a, plan_a, verifier, gate = _plan_text("系統不斷進步。", domain="civic_gov")
    ca = plan_a.clauses[0]
    bad_cue = plan_a.model_copy(update={"clauses": (ca.model_copy(update={"extra_nmm_cues": ("HEADSHAKE_NEG",)}),)})
    rep_cue = verifier.verify(doc_a, led_a, bad_cue)
    assert rep_cue.passed is False
    assert any(v.rule == "V5" and v.code == "V5_HKSL_HEADSHAKE_FORBIDDEN" for v in rep_cue.violations)
    assert gate.evaluate(doc_a, led_a, bad_cue, rep_cue).action == "abstain_to_human"

    # 5. High-stakes ambiguous 3P pronoun -> fail-closed abstain_to_human!
    doc_pr, led_pr, plan_pr, verifier, gate = _plan_text("醫生同病人見面，佢仲未食藥。", domain="medical")
    assert any(c.has_ambiguous_pronoun for c in plan_pr.clauses)
    rep_pr = verifier.verify(doc_pr, led_pr, plan_pr)
    dec_pr = gate.evaluate(doc_pr, led_pr, plan_pr, rep_pr)
    assert dec_pr.action == "abstain_to_human"
    assert dec_pr.frames_emitted_allowed is False
    assert any("ambiguous_pronoun" in r for r in dec_pr.reasons)

