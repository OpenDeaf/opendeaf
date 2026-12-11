"""Ground learned unit IDs in the installed HKSL motion bank, preserving their order."""
from __future__ import annotations

import re

from .clause_compiler import (
    CompiledClause, CompiledToken, CompiledUtterance, build_source_ledger,
    verify_compiled_utterance,
)


class LearnedPlanRejected(ValueError):
    """The learned text plan abstained or lacks a complete supported motion realization."""


# Bare Chinese digits can escape the general source ledger. The current motion
# pack has no separately grounded counted-object classifier realizations.
_COUNTED_OBJECT = re.compile(r"[零〇一二兩两三四五六七八九十百千萬万0-9]\s*[張张份件本]")


def _asset(bank, code, unit):
    if not unit or unit.get("renderable") is not True:
        raise LearnedPlanRejected(f"Planner unit has no verified motion binding: {code}")
    key = unit.get("key")
    clip_id = unit.get("clip_id")
    entries = bank.entries.get(key, ())
    if not clip_id and unit.get("allow_unique_key_lookup") is True and len(entries) == 1:
        clip_id = entries[0]["clip_id"]
    entry = next((e for e in entries if e["clip_id"] == clip_id), None)
    if entry is None or clip_id not in bank.latents_by_clip:
        raise LearnedPlanRejected(f"Required motion asset is unavailable for planner unit {code}")
    return CompiledToken(key, key, key, clip_id, entry.get("source_dataset"), "learned")


def ground_learned_plan(text, codes, catalog, bank):
    """Validate the source ledger and bind only catalog-attested realizations.

    These structural checks cannot certify open-domain meaning or signer comprehension.
    """
    if not codes:
        raise LearnedPlanRejected("The learned HKSL planner abstained")
    if catalog.get("language") != "hksl" or list(codes) not in catalog.get("renderable_plans", ()):
        raise LearnedPlanRejected("This learned plan has no attested complete HKSL motion binding")
    ledgers = build_source_ledger(text)
    if len(ledgers) != 1:
        raise LearnedPlanRejected("This motion plan requires a single source clause")
    ledger = ledgers[0]
    # This packet format has lexical motion only; it does not carry timed nonmanual controls.
    if ledger.question_type != "none" or "?" in text or "？" in text or ledger.is_conditional_protasis:
        raise LearnedPlanRejected("The learned motion plan cannot realize these question or conditional controls")

    if _COUNTED_OBJECT.search(ledger.text):
        raise LearnedPlanRejected("The learned motion pack cannot realize counted-object source obligations")

    units = [catalog["units"].get(code) for code in codes]
    tokens = tuple(_asset(bank, code, unit) for code, unit in zip(codes, units, strict=True))
    time_anchors = {anchor for unit in units for anchor in unit.get("time_anchors", ())}
    if set(ledger.time_anchors) - time_anchors:
        raise LearnedPlanRejected("The learned motion plan omits a source time reference")
    clause = CompiledClause(ledger, tokens, " ".join(token.gloss for token in tokens),
                            (), ledger.polarity, len(tokens), ())
    report = verify_compiled_utterance(text, (clause,))
    if not report.passed:
        raise LearnedPlanRejected("Learned plan fails source obligations: " + ", ".join(report.violations))
    return CompiledUtterance(
        text, (clause,), report, ledger.is_high_stakes, True, len(tokens), len(tokens), 0, 0,
        grammar_meta={"compiler": "learned_planner", "unit_ids": list(codes),
                      "semantic_status": "unreviewed_model_plan"},
    )
