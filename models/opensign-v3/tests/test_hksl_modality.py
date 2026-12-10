"""Regression probes for preserving modality from Cantonese all the way to anchor scheduling."""
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from opensign_v3.clause_compiler import compile_hksl_utterance, verify_compiled_utterance
from opensign_v3.discourse_grammar import _verify_llm_clause_safety
from opensign_v3.lexicon_bank import HKSLLexiconBank


def bank_with(*keys):
    return HKSLLexiconBank(
        {key: [{"clip_id": key, "source_dataset": "fixture"}] for key in keys},
        {key: torch.zeros(24, 8) for key in keys}, latent_dim=8,
    )


@pytest.mark.parametrize("optional", ["唔使", "不用", "不必", "毋須"])
def test_missing_optional_operator_abstains_even_with_prohibition_candidates(optional):
    bank = bank_with("你", "等", "禁止", "不要", "不好", "你" + optional)
    # Deliberately return a polarity-changing near neighbour for everything.
    bank.attach_semantic_retriever(SimpleNamespace(retrieve=lambda _: "不要"))
    sched = bank.plan_utterance_anchors(f"你{optional}等，禁止等")
    first, second = sched.compiled.clauses
    assert sched.compiled.verification.passed
    assert (first.polarity, first.spatial.modal_polarity) == ("neg_modal", "neg_modal")
    modal, = [token for token in first.tokens if token.is_negation]
    assert (modal.gloss, modal.matched_key, modal.origin) == (optional, None, "oov")
    assert first.oov_tokens == (optional,)
    assert (second.polarity, second.spatial.modal_polarity) == ("negative", "prohibitive")
    windows = [w for w in sched.windows if w.clause_index == 0]
    assert optional in " ".join(w.conditioning_text for w in windows).split()
    assert all(s.matched_key not in ("禁止", "不要", "不好") for w in windows for s in w.spans)
    assert any(s.matched_key == "禁止" for w in sched.windows if w.clause_index == 1 for s in w.spans)


def test_optional_and_prohibitive_anchors_and_verifier_preserve_exact_operator():
    bank = bank_with("唔使", "唔好", "不好", "等")
    utt = compile_hksl_utterance("唔使等，唔好等", bank)
    assert [c.spatial.modal_polarity for c in utt.clauses] == ["neg_modal", "prohibitive"]
    assert [[t.matched_key for t in c.tokens if t.is_negation] for c in utt.clauses] == [["唔使"], ["唔好"]]
    first, second = utt.clauses
    forged = replace(first, tokens=tuple(replace(t, matched_key="唔好") if t.is_negation else t for t in first.tokens))
    assert not verify_compiled_utterance(utt.source_text, [forged, second]).polarity_preserved
    # A matching category label must not conceal a conflicting lexical realization.
    for label, gloss in [("prohibitive", "唔好"), ("neg_modal", "唔好"), ("neg_modal", "等")]:
        ok, _ = _verify_llm_clause_safety("neg_modal", set(), {"polarity": label, "glosses": [gloss]})
        assert not ok
    assert _verify_llm_clause_safety("neg_modal", set(), {"polarity": "neg_modal", "glosses": ["等", "不必"]})[0]


def test_compound_idioms_and_mixed_scope_do_not_claim_a_verified_prohibition():
    bank = bank_with("不好", "等", "入場")
    no_anchor = compile_hksl_utterance("唔好等", bank)
    assert "唔好" in no_anchor.clauses[0].oov_tokens
    assert "不好" not in no_anchor.clauses[0].hksl_conditioning_text
    for text in ("唔好意思", "唔使客氣", "別人", "特別"):
        clause, = compile_hksl_utterance(text, bank).clauses
        assert clause.polarity == clause.spatial.modal_polarity == "affirmative"
    lexical_bank = bank_with("不", "唔", "唔使", "不可", "使用", "可能")
    for text in ("我唔使用現金", "不可能去"):
        utt = compile_hksl_utterance(text, lexical_bank)
        assert utt.verification.passed
        assert utt.clauses[0].spatial.modal_polarity == "negative"
        assert all(t.matched_key not in ("唔使", "不可") for t in utt.clauses[0].tokens)
    mixed = compile_hksl_utterance("唔使等亦唔好入場", bank)
    assert not mixed.verification.polarity_preserved
    assert any("unresolved modal scope" in v for v in mixed.verification.violations)
