"""Ground learned unit IDs in the installed HKSL motion bank, preserving their order."""
from __future__ import annotations

import weakref
from copy import deepcopy
from dataclasses import replace

import torch

from .clause_compiler import (
    CompiledClause, CompiledToken, CompiledUtterance, build_source_ledger,
    verify_compiled_utterance,
)


class LearnedPlanRejected(ValueError):
    """The learned text plan abstained or lacks a complete supported motion realization."""


class IssuedLearnedSchedules:
    """Keep the accepted motion private for as long as its public schedule is in use."""

    def __init__(self):
        self._records = {}

    def issue(self, accepted):
        # Frozen dataclasses still contain mutable dictionaries and tensors. Expose
        # a snapshot so callers cannot change a stream already consuming accepted.
        public = deepcopy(accepted)
        key = id(public)
        records = self._records
        reference = weakref.ref(public, lambda _: records.pop(key, None))
        records[key] = (reference, accepted)
        return public

    def accepted(self, text, public):
        record = self._records.get(id(public))
        if record is None or record[0]() is not public or record[1].source_text != text:
            raise LearnedPlanRejected("The learned HKSL path requires an accepted schedule issued for this text")
        original = record[1]
        if (replace(public, windows=()) != replace(original, windows=())
                or len(public.windows) != len(original.windows)):
            raise LearnedPlanRejected("The accepted learned motion schedule was modified")
        for visible, actual in zip(public.windows, original.windows, strict=True):
            if (replace(visible, anchor_latents=None, anchor_mask=None) != replace(actual, anchor_latents=None, anchor_mask=None)
                    or not torch.equal(visible.anchor_latents, actual.anchor_latents)
                    or not torch.equal(visible.anchor_mask, actual.anchor_mask)):
                raise LearnedPlanRejected("The accepted learned motion window was modified")
        return original


def _source_form(text):
    # Ignore whitespace and final statement stops only. Internal punctuation,
    # quotation, questions, and every lexical character remain significant.
    return "".join(text.split()).rstrip("。.")


def _asset(bank, code, unit):
    if not unit or unit.get("renderable") is not True:
        raise LearnedPlanRejected(f"Planner unit has no verified motion binding: {code}")
    key = unit.get("key")
    clip_id = unit.get("clip_id")
    entries = bank.entries.get(key, ())
    if not key or not clip_id:
        raise LearnedPlanRejected(f"Planner unit requires an exact motion asset: {code}")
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
    if len(codes) != 1 or catalog.get("language") != "hksl" or list(codes) not in catalog.get("renderable_plans", ()):
        raise LearnedPlanRejected("This learned plan has no attested complete HKSL motion binding")
    ledgers = build_source_ledger(text)
    if len(ledgers) != 1:
        raise LearnedPlanRejected("This motion plan requires a single source clause")
    ledger = ledgers[0]
    # This packet format has lexical motion only; it does not carry timed nonmanual controls.
    if ledger.question_type != "none" or "?" in text or "？" in text or ledger.is_conditional_protasis:
        raise LearnedPlanRejected("The learned motion plan cannot realize these question or conditional controls")

    code, = codes
    unit = catalog["units"].get(code)
    forms = unit.get("source_forms") if unit else None
    if not isinstance(forms, (list, tuple)) or _source_form(text) not in forms:
        raise LearnedPlanRejected("The complete source expression is not bound to this learned motion unit")
    tokens = (_asset(bank, code, unit),)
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
