from dataclasses import replace
from fractions import Fraction

import pytest
import torch

from opendeaf_motion.clause_compiler import compile_hksl_utterance, verify_compiled_utterance
from opendeaf_motion.lexicon_bank import HKSLLexiconBank


def bank_with(*keys):
    return HKSLLexiconBank(
        {key: [{"clip_id": key, "source_dataset": "fixture"}] for key in keys},
        {key: torch.zeros(12, 4) for key in keys}, latent_dim=4,
    )


def test_external_plan_cannot_substitute_omit_or_reorder_source_ledgers():
    bank = bank_with("食", "藥", "唔好")
    original = compile_hksl_utterance("唔好食藥，食", bank)
    first, last = original.clauses
    positive = compile_hksl_utterance("食", bank).clauses[0]
    for supplied in (
        (positive, last),
        (replace(first, ledger=replace(first.ledger, negation_ops=())), last),
        (replace(first, ledger=replace(first.ledger, char_start=1)), last),
        (first,), (last, first), (first, first), (),
    ):
        assert not verify_compiled_utterance(original.source_text, supplied).passed
        forged = replace(original, clauses=supplied, total_tokens=sum(len(c.tokens) for c in supplied))
        with pytest.raises(ValueError, match="source verification"):
            bank.plan_utterance_anchors(original.source_text, compiled=forged)


def test_external_polarity_uses_actual_bank_key_despite_forged_flags_or_gloss():
    bank = bank_with("不", "等")
    for source, replacement, fake_flag in (("不等", "等", True), ("等", "不", False)):
        utt = compile_hksl_utterance(source, bank)
        clause, = utt.clauses
        tokens = tuple(
            replace(t, matched_key=replacement, clip_id=replacement, is_negation=fake_flag)
            if (t.gloss == "不" or source == "等") else t
            for t in clause.tokens
        )
        bad = replace(utt, clauses=(replace(clause, tokens=tokens),))
        assert not verify_compiled_utterance(source, bad.clauses).polarity_preserved
        with pytest.raises(ValueError, match="source verification"):
            bank.plan_utterance_anchors(source, compiled=bad)


def test_quantities_verify_rendered_order_multiplicity_and_milligram_unit():
    bank = bank_with("九", "一", "二", "五", "三", "毫克", "點")
    for text, bad_keys in (("999", ("九",)), ("112", ("二", "一", "一")), ("3.5 毫克", ("三", "點", "五", "九"))):
        utt = compile_hksl_utterance(text, bank)
        clause, = utt.clauses
        if text == "3.5 毫克":
            q, = clause.ledger.quantities
            assert (q.value, q.unit, q.kind) == (Fraction(7, 2), "毫克", "cardinal")
        assert bank.plan_utterance_anchors(text, compiled=utt)
        bad_tokens = tuple(replace(t, matched_key=k, clip_id=k) for t, k in zip(clause.tokens, bad_keys))
        bad = replace(utt, clauses=(replace(clause, tokens=bad_tokens),), total_tokens=len(bad_tokens))
        assert not verify_compiled_utterance(text, bad.clauses).quantities_preserved
        with pytest.raises(ValueError, match="source verification"):
            bank.plan_utterance_anchors(text, compiled=bad)

    numeric = compile_hksl_utterance("12", bank, two_digit_style="digits")
    assert numeric.verification.passed
    assert bank.plan_utterance_anchors("12", compiled=numeric)
    assert bank.plan_utterance_anchors("12", compiled=numeric, two_digit_style="digits")
    with pytest.raises(ValueError, match="source verification"):
        bank.plan_utterance_anchors("12", compiled=numeric, two_digit_style="place_value")

    hotline = compile_hksl_utterance("打999", bank)
    clause, = hotline.clauses
    extra_digit = replace(clause, tokens=(*clause.tokens, clause.tokens[-1]))
    assert not verify_compiled_utterance(hotline.source_text, [extra_digit]).quantities_preserved


@pytest.mark.parametrize("op", ["唔好", "唔使", "唔得", "唔要"])
def test_legacy_anchor_api_preserves_unknown_operator_as_one_unit(op):
    bank = bank_with("不好", "不要", "不可以", "不", "好", "要", "得", "等")
    assert (op, None, None) in bank.segment_text(op + "等")
    plan = bank.plan_anchors_for_text(op + "等")
    assert [span.matched_key for span in plan.spans] == ["等"]


def test_external_plan_cannot_override_source_high_stakes_flag():
    bank = bank_with("三", "毫克")
    utt = compile_hksl_utterance("3毫克", bank)
    assert utt.is_high_stakes
    with pytest.raises(ValueError, match="high-stakes"):
        bank.plan_utterance_anchors(utt.source_text, compiled=replace(utt, is_high_stakes=False))


def test_external_affirmative_clause_requires_a_nonempty_unit():
    bank = bank_with("食")
    utt = compile_hksl_utterance("食", bank)
    clause, = utt.clauses
    token, = clause.tokens
    for units in ((), (replace(token, matched_key=None, clip_id=None, gloss=" "),)):
        with pytest.raises(ValueError, match="nonempty signing units"):
            bank.plan_utterance_anchors(utt.source_text, compiled=replace(
                utt, clauses=(replace(clause, tokens=units),), total_tokens=len(units),
            ))
