"""Regression probes for preserving modality from Cantonese all the way to anchor scheduling."""
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from opendeaf_motion.clause_compiler import compile_hksl_utterance, verify_compiled_utterance
from opendeaf_motion.discourse_grammar import _verify_llm_clause_safety
from opendeaf_motion.lexicon_bank import HKSLLexiconBank


def bank_with(*keys):
    return HKSLLexiconBank(
        {key: [{"clip_id": key, "source_dataset": "fixture"}] for key in keys},
        {key: torch.zeros(24, 8) for key in keys}, latent_dim=8,
    )


@pytest.mark.parametrize("optional", ["唔使", "不用", "不必", "毋須", "無需要", "无需要"])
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


@pytest.mark.parametrize("text", [
    "千萬別等", "大家別等", "市民別等", "今日別等", "記得別等", "唔該別等",
    "本書別擺喺張枱上面", "大家别等",
])
def test_prohibition_survives_subjects_time_and_politeness(text):
    op = "别" if "别" in text else "別"
    utt = compile_hksl_utterance(text, bank_with(op, "等", "千萬", "唔該", "本書", "枱"))
    clause, = utt.clauses
    assert clause.ledger.negation_ops == (op,)
    assert clause.spatial.modal_polarity == "prohibitive"
    assert clause.polarity == "negative"
    assert not clause.spatial.figure_ground_reordered
    assert [t.matched_key for t in clause.tokens if t.is_negation] == [op]
    assert utt.verification.passed


@pytest.mark.parametrize("word", ["別人", "特別", "區別", "类别", "別處", "別墅", "告別"])
def test_nonmodal_lexical_word_survives_a_bank_of_only_its_component_characters(word):
    bank = bank_with(*word)
    utt = compile_hksl_utterance(word, bank, semantic_retriever=SimpleNamespace(retrieve=lambda _: word[-1]))
    clause, = utt.clauses
    token, = clause.tokens
    assert (token.gloss, token.matched_key, token.is_negation) == (word, None, False)
    assert clause.oov_tokens == (word,)
    assert clause.polarity == clause.spatial.modal_polarity == "affirmative"
    assert utt.verification.passed


def test_longer_exact_bank_word_and_following_prohibition_are_both_preserved():
    utt = compile_hksl_utterance("特別行政區市民別等", bank_with("特別行政區", "市民", "等", "別"))
    clause, = utt.clauses
    assert clause.ledger.negation_ops == ("別",)
    assert [t.matched_key for t in clause.tokens] == ["特別行政區", "市民", "等", "別"]
    assert utt.verification.passed


def test_a_not_a_question_and_idiom_cannot_be_cut_into_modal_bank_keys():
    bank = bank_with("你好", "唔好", "等", "我唔", "該")
    utt = compile_hksl_utterance("你好唔好等？我唔該你", bank)
    question, polite = utt.clauses
    assert question.ledger.question_type == "polar"
    assert [t.surface for t in question.tokens] == ["你", "好唔好", "等"]
    assert "唔該" in polite.oov_tokens
    assert all(c.polarity == "affirmative" for c in utt.clauses)
    assert utt.verification.passed


@pytest.mark.parametrize(("text", "neg", "word", "forbidden"), [
    ("不可能去", "不", "可能", "不可"), ("我唔使用現金", "唔", "使用", "唔使"),
])
def test_unanchored_lexical_negation_cannot_reassemble_an_overlapping_bank_modal(text, neg, word, forbidden):
    utt = compile_hksl_utterance(text, bank_with("可", "能", "去", "我", "用", "現金", forbidden))
    clause, = utt.clauses
    assert clause.ledger.negation_ops == (neg,)
    assert clause.spatial.modal_polarity == "negative"
    assert {t.gloss for t in clause.tokens if t.matched_key is None} == {neg, word}
    assert all(t.matched_key != forbidden for t in clause.tokens)
    assert utt.verification.passed


@pytest.mark.parametrize(("neg", "antonym", "wrong_modal"), [("唔要", "要", "不要"), ("唔得", "得", "不可以")])
def test_unresolved_negative_word_cannot_retrieve_its_affirmative_neighbour(neg, antonym, wrong_modal):
    bank = bank_with(antonym, wrong_modal)
    utt = compile_hksl_utterance(neg, bank, semantic_retriever=SimpleNamespace(retrieve=lambda _: antonym))
    clause, = utt.clauses
    token, = clause.tokens
    assert (token.gloss, token.matched_key, token.is_negation) == (neg, None, True)
    assert clause.polarity == clause.spatial.modal_polarity == "negative"
    assert utt.verification.passed


@pytest.mark.parametrize(("source", "op"), [
    ("別離開", "別"), ("請別離開", "別"), ("市民別離開庇護中心", "別"),
    ("請別致電999", "別"), ("非緊急別致電999", "別"), ("別扭開", "別"),
    ("危險區別靠近", "別"), ("禁區別入", "別"), ("隔離區別進入", "別"),
    ("警告別靠近", "別"), ("呢個別食", "別"), ("這個別吃", "別"), ("別處理", "別"),
    ("请别离开", "别"), ("分別處理之後請別離開", "別"), ("你別叫別人走", "別"),
])
def test_prohibition_uses_source_constituents_even_against_crossing_clip_names(source, op):
    bank = bank_with(op, "別離", "別致", "別扭", "區別", "個別", "告別", "別處", "別人",
                     "離開", "致電", "靠近", "進入", "扭開", "處理", "分別", "九")
    for source_bank in (None, bank):
        utt = compile_hksl_utterance(source, source_bank)
        assert utt.verification.passed
        assert [n for c in utt.clauses for n in c.ledger.negation_ops] == [op]
        clause, = [c for c in utt.clauses if c.ledger.is_prohibitive]
        assert clause.spatial.modal_polarity == "prohibitive"
        assert [t.gloss for t in clause.tokens if t.is_negation] == [op]
        if source == "呢個別食":
            assert "呢個" in [t.surface for t in clause.tokens]
    assert [key for _, key, _ in bank.segment_text(source)].count(op) == 1
    assert op in [s.matched_key for s in bank.plan_anchors_for_text(source).spans]


@pytest.mark.parametrize(("source", "word", "ops"), [
    ("功能界別", "界別", ()), ("向朋友道別", "道別", ()), ("有別於以前", "有別於", ()),
    ("資料不可靠", "可靠", ("不",)), ("呢個方法不可行", "可行", ("不",)),
    ("佢不可愛", "可愛", ("不",)), ("不可思議", "不可思議", ()), ("不要緊", "不要緊", ()),
    ("唔使得", "使得", ("唔",)), ("不要緊張", "緊張", ("不要",)),
    ("請別人離開", "別人", ()), ("分別處理", "分別", ()),
])
def test_lexical_source_meaning_survives_absent_and_misleading_bank_entries(source, word, ops):
    bank = bank_with(word, "別", "唔使", "不可", "不要", "不", "唔")
    for source_bank in (None, bank):
        utt = compile_hksl_utterance(source, source_bank)
        clause, = utt.clauses
        assert utt.verification.passed and clause.ledger.negation_ops == ops
        assert clause.ledger.is_prohibitive == (ops == ("不要",))
        assert word in [t.surface for t in clause.tokens]
    legacy = bank.segment_text(source)
    assert word in [key for _, key, _ in legacy]
    assert not ({key for _, key, _ in legacy} & ({"別", "不可", "唔使", "不要"} - set(ops)))


def test_unresolved_boundary_preserves_source_and_withholds_verification():
    bank = bank_with("別", "名醫", "別名", "出席", "請")
    text = "請別名醫出席"
    schedule = bank.plan_utterance_anchors(text)
    clause, = schedule.compiled.clauses
    assert clause.polarity == "unresolved"
    assert clause.ledger.negation_ops == () and not clause.ledger.is_prohibitive
    assert len(clause.tokens) == 1 and clause.oov_tokens == (text,)
    assert not clause.nmm_cues and not schedule.windows[0].spans
    assert not schedule.compiled.verification.passed
    assert bank.segment_text(text) == [(text, None, None)]
    with pytest.raises(ValueError):
        bank.plan_utterance_anchors(text, compiled=schedule.compiled)


def test_verified_plan_cannot_add_a_prohibitive_directive_to_a_lexical_source():
    source = "功能界別"
    utt = compile_hksl_utterance(source, bank_with("功能", "界別"))
    clause, = utt.clauses
    forged = replace(clause, spatial=replace(clause.spatial, modal_polarity="prohibitive"))
    assert not verify_compiled_utterance(source, [forged]).passed
    forged = replace(clause, nmm_cues=("hksl_neg_backward_tilt",))
    assert not verify_compiled_utterance(source, [forged]).passed
