# SPDX-License-Identifier: Apache-2.0
"""Bidirectional Deterministic Verifier (V1-V6) & Fail-Closed HighStakesAbstentionGate.

Mechanically verifies EVERY ``ClausePlanV2`` against the independent ``SourceLedger``
and immutable ``SourceDocument`` across 6 orthogonal laws:
  - **V1**: Exact 6-way ``Status6`` conservation + lexical operator fidelity
  - **V2**: Exact rational ``Fraction`` quantity / currency / inequality / ID round-trip
    (re-parsing actual emitted ``SignUnitV2`` numeral glosses!)
  - **V3**: Span bounds, DAG acyclicity, exact nesting depth, and chronological order
  - **V4**: Spatial injectivity, >= 0.20 m 3D separation, actor->recipient direction,
    and zero silent 3P eviction
  - **V5**: Authentic HKSL NMM safety (``use_headshake=False`` per Sze 2022)
  - **V6**: Zero silent truncation, SHA-256 provenance binding, and Cap. 1 Section 10B

``HighStakesAbstentionGate`` is strictly FAIL-CLOSED: in ``civic_gov`` / ``medical`` /
``legal`` (or high-stakes) mode, ANY violation, OOV, dispute, ambiguous pronoun,
Cap. 1 Section 10B conflict, or low confidence forces ``abstain_to_human`` with 0
3D frames emitted and PCPD-redacted excerpts. Cannot be bypassed by environment variables.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from .clause_plan_v2 import ClauseNodeV2, ClausePlanV2, SignUnitV2
from .discourse import (
    MIN_REQUIRED_SEPARATION_M,
    THIRD_PERSON_SLOTS,
    LocusSlot8,
    locus_distance_m,
)
from .ledger import ClauseObligation, SourceLedger
from .numerals import (
    _CURRENCY_GLOSSES,
    _INEQUALITY_GLOSS,
    _UNIT_GLOSSES,
    QuantityObligationV2,
    parse_hksl_digit_glosses,
    parse_hksl_signed_decimal_glosses,
)
from .source_doc import CodePointSpan, DomainRisk, SourceDocument

HIGH_STAKES_DOMAINS: frozenset[DomainRisk] = frozenset({"civic_gov", "medical", "legal"})

_NEGATED_GLOSSES = frozenset({
    "不", "唔", "無", "冇", "沒有", "唔係", "不是", "不會", "唔會", "唔明", "唔舒服", "不知道", "不開心", "不鍾意", "唔夠", "非",
})
_NOT_YET_GLOSSES = frozenset({"未", "仲未", "還未", "還沒", "尚未"})
_PROHIBITED_GLOSSES = frozenset({"不可以", "禁止", "嚴禁", "切勿", "唔好", "唔准", "不准", "不得", "不可"})
_NOT_REQUIRED_GLOSSES = frozenset({"唔使", "不用", "不必", "無須", "毋須", "不需要", "唔需要"})
_ALL_FORBIDDEN_ON_ASSERTED = _NEGATED_GLOSSES | _NOT_YET_GLOSSES | _PROHIBITED_GLOSSES | _NOT_REQUIRED_GLOSSES

_INEQ_GLOSS_SET = frozenset(g for gs in _INEQUALITY_GLOSS.values() for g in gs)
_CURRENCY_GLOSS_TO_CODE = {v: k for k, v in _CURRENCY_GLOSSES.items()}
_UNIT_GLOSS_SET = frozenset(_UNIT_GLOSSES.values()) | frozenset({"號", "室", "樓", "座", "巴士", "路線", "電話"})


class VerificationViolation(BaseModel):
    """One deterministic verification failure emitted by V1-V6."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    rule: Literal["V1", "V2", "V3", "V4", "V5", "V6"]
    code: str
    clause_id: str | None = None
    message: str
    source_span: CodePointSpan | None = None


class VerificationReport(BaseModel):
    """Complete V1-V6 verification report."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    passed: bool
    violations: tuple[VerificationViolation, ...] = ()
    checked_rules: tuple[str, ...] = ("V1", "V2", "V3", "V4", "V5", "V6")


class GateDecision(BaseModel):
    """Fail-closed safety gate decision governing 3D rendering emission."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    action: Literal["emit", "abstain_to_human"]
    frames_emitted_allowed: bool
    is_high_stakes: bool
    reasons: tuple[str, ...] = ()
    highlighted_spans: tuple[CodePointSpan, ...] = ()
    redacted_excerpts: tuple[str, ...] = ()
    report: VerificationReport
    wire_event: dict[str, Any] = Field(default_factory=dict)


def _check_v1_status6(
    ledger_clause: ClauseObligation,
    plan_clause: ClauseNodeV2,
    violations: list[VerificationViolation],
) -> None:
    if plan_clause.status != ledger_clause.status:
        violations.append(
            VerificationViolation(
                rule="V1",
                code="V1_STATUS6_MISMATCH",
                clause_id=plan_clause.clause_id,
                message=(
                    f"Status6 mismatch on clause {plan_clause.clause_id}: "
                    f"ledger={ledger_clause.status} != plan={plan_clause.status}"
                ),
                source_span=ledger_clause.span,
            )
        )
        return

    non_num_glosses = {u.gloss for u in plan_clause.sign_units if not u.is_numeral_atom}
    status = ledger_clause.status
    if status == "NEGATED" and not (non_num_glosses & _NEGATED_GLOSSES):
        violations.append(
            VerificationViolation(
                rule="V1",
                code="V1_MISSING_LEXICAL_OPERATOR",
                clause_id=plan_clause.clause_id,
                message=f"NEGATED clause {plan_clause.clause_id} lacks clause-final HKSL lexical negation gloss",
                source_span=ledger_clause.span,
            )
        )
    elif status == "NOT_YET" and not (non_num_glosses & _NOT_YET_GLOSSES):
        violations.append(
            VerificationViolation(
                rule="V1",
                code="V1_MISSING_LEXICAL_OPERATOR",
                clause_id=plan_clause.clause_id,
                message=f"NOT_YET clause {plan_clause.clause_id} lacks NOT_YET aspect gloss ('未'/'仲未')",
                source_span=ledger_clause.span,
            )
        )
    elif status == "PROHIBITED" and not (non_num_glosses & _PROHIBITED_GLOSSES):
        violations.append(
            VerificationViolation(
                rule="V1",
                code="V1_MISSING_LEXICAL_OPERATOR",
                clause_id=plan_clause.clause_id,
                message=f"PROHIBITED clause {plan_clause.clause_id} lacks prohibitive modal gloss",
                source_span=ledger_clause.span,
            )
        )
    elif status == "NOT_REQUIRED" and not (non_num_glosses & _NOT_REQUIRED_GLOSSES):
        violations.append(
            VerificationViolation(
                rule="V1",
                code="V1_MISSING_LEXICAL_OPERATOR",
                clause_id=plan_clause.clause_id,
                message=f"NOT_REQUIRED clause {plan_clause.clause_id} lacks non-obligation gloss ('唔使'/'不用')",
                source_span=ledger_clause.span,
            )
        )
    elif status == "ASSERTED":
        spurious = non_num_glosses & _ALL_FORBIDDEN_ON_ASSERTED
        if spurious:
            violations.append(
                VerificationViolation(
                    rule="V1",
                    code="V1_SPURIOUS_NEGATION_ON_ASSERTED",
                    clause_id=plan_clause.clause_id,
                    message=f"ASSERTED clause {plan_clause.clause_id} emitted forbidden negation gloss(es): {sorted(spurious)}",
                    source_span=ledger_clause.span,
                )
            )


def _roundtrip_verify_quantity_units(
    lq: QuantityObligationV2,
    units: list[SignUnitV2],
    clause_id: str,
    violations: list[VerificationViolation],
) -> None:
    if not units:
        violations.append(
            VerificationViolation(
                rule="V2",
                code="V2_QUANTITY_UNITS_MISSING",
                clause_id=clause_id,
                message=f"No SignUnitV2 numeral atoms emitted for quantity {lq.obligation_id} ({lq.surface!r})",
                source_span=lq.span,
            )
        )
        return

    for u in units:
        if u.gap_before_frames != 2 or not u.pose_space_hand_lock:
            violations.append(
                VerificationViolation(
                    rule="V2",
                    code="V2_NUMERAL_ATOM_LOCK_VIOLATION",
                    clause_id=clause_id,
                    message=(
                        f"Numeral atom {u.gloss!r} for {lq.obligation_id} must have "
                        f"gap_before_frames=2 and pose_space_hand_lock=True"
                    ),
                    source_span=lq.span,
                )
            )
            return

    emitted_glosses = tuple(u.gloss for u in units)

    # Exact structural gloss match for dates, times, statutory_refs
    if lq.kind in ("date", "time", "statutory_ref"):
        if emitted_glosses != lq.glosses:
            violations.append(
                VerificationViolation(
                    rule="V2",
                    code="V2_IDENTIFIER_MISMATCH",
                    clause_id=clause_id,
                    message=f"Gloss mismatch for {lq.kind} {lq.surface!r}: expected {lq.glosses}, got {emitted_glosses}",
                    source_span=lq.span,
                )
            )
        return

    # Digit-by-digit identifiers and phones
    if lq.kind in ("identifier", "phone_hotline"):
        core = [g for g in emitted_glosses if g not in _UNIT_GLOSS_SET]
        try:
            recovered_id = parse_hksl_digit_glosses(core)
        except ValueError as exc:
            violations.append(
                VerificationViolation(
                    rule="V2",
                    code="V2_QUANTITY_ROUNDTRIP_MISMATCH",
                    clause_id=clause_id,
                    message=f"Failed to round-trip identifier {lq.surface!r}: {exc}",
                    source_span=lq.span,
                )
            )
            return
        if lq.literal_id is not None and recovered_id != lq.literal_id:
            violations.append(
                VerificationViolation(
                    rule="V2",
                    code="V2_IDENTIFIER_MISMATCH",
                    clause_id=clause_id,
                    message=f"Identifier round-trip mismatch: expected {lq.literal_id!r}, recovered {recovered_id!r}",
                    source_span=lq.span,
                )
            )
        return

    # Ranges (lo 至 hi [unit])
    if lq.kind == "range":
        toks = list(emitted_glosses)
        if toks and toks[-1] in _UNIT_GLOSS_SET:
            toks = toks[:-1]
        if "至" not in toks:
            violations.append(
                VerificationViolation(
                    rule="V2",
                    code="V2_QUANTITY_ROUNDTRIP_MISMATCH",
                    clause_id=clause_id,
                    message=f"Range glosses missing '至' separator for {lq.surface!r}: {emitted_glosses}",
                    source_span=lq.span,
                )
            )
            return
        sep = toks.index("至")
        try:
            rec_lo = parse_hksl_signed_decimal_glosses(toks[:sep])
            rec_hi = parse_hksl_signed_decimal_glosses(toks[sep + 1 :])
        except ValueError as exc:
            violations.append(
                VerificationViolation(
                    rule="V2",
                    code="V2_QUANTITY_ROUNDTRIP_MISMATCH",
                    clause_id=clause_id,
                    message=f"Failed to round-trip range {lq.surface!r}: {exc}",
                    source_span=lq.span,
                )
            )
            return
        if rec_lo != lq.value or rec_hi != lq.range_hi:
            violations.append(
                VerificationViolation(
                    rule="V2",
                    code="V2_QUANTITY_VALUE_MISMATCH",
                    clause_id=clause_id,
                    message=f"Range round-trip mismatch: expected ({lq.value}, {lq.range_hi}), got ({rec_lo}, {rec_hi})",
                    source_span=lq.span,
                )
            )
        return

    # Scalar rational obligations (currency, percentage, dosage, fraction, inequality, cardinal)
    toks = list(emitted_glosses)
    expected_ineq_gloss = _INEQUALITY_GLOSS[lq.inequality]
    if expected_ineq_gloss:
        if tuple(toks[: len(expected_ineq_gloss)]) != expected_ineq_gloss:
            violations.append(
                VerificationViolation(
                    rule="V2",
                    code="V2_QUANTITY_INEQUALITY_MISMATCH",
                    clause_id=clause_id,
                    message=(
                        f"Inequality gloss mismatch for {lq.surface!r}: expected prefix "
                        f"{expected_ineq_gloss}, got {tuple(toks[:1])}"
                    ),
                    source_span=lq.span,
                )
            )
            return
        toks = toks[len(expected_ineq_gloss) :]
    elif toks and toks[0] in _INEQ_GLOSS_SET:
        violations.append(
            VerificationViolation(
                rule="V2",
                code="V2_QUANTITY_INEQUALITY_MISMATCH",
                clause_id=clause_id,
                message=f"Spurious inequality gloss {toks[0]!r} on exact quantity {lq.surface!r}",
                source_span=lq.span,
            )
        )
        return

    if lq.kind == "currency":
        if not toks or toks[-1] not in _CURRENCY_GLOSS_TO_CODE:
            violations.append(
                VerificationViolation(
                    rule="V2",
                    code="V2_QUANTITY_CURRENCY_MISMATCH",
                    clause_id=clause_id,
                    message=f"Currency gloss missing for {lq.surface!r}: {emitted_glosses}",
                    source_span=lq.span,
                )
            )
            return
        rec_curr = _CURRENCY_GLOSS_TO_CODE[toks[-1]]
        if rec_curr != lq.unit_canonical:
            violations.append(
                VerificationViolation(
                    rule="V2",
                    code="V2_QUANTITY_CURRENCY_MISMATCH",
                    clause_id=clause_id,
                    message=f"Currency gloss mismatch for {lq.surface!r}: ledger={lq.unit_canonical} != emitted={rec_curr}",
                    source_span=lq.span,
                )
            )
            return
        toks = toks[:-1]
    elif lq.unit_canonical and lq.unit_canonical in _UNIT_GLOSSES:
        exp_unit_g = _UNIT_GLOSSES[lq.unit_canonical]
        if not toks or toks[-1] != exp_unit_g:
            violations.append(
                VerificationViolation(
                    rule="V2",
                    code="V2_QUANTITY_UNIT_MISMATCH",
                    clause_id=clause_id,
                    message=f"Unit gloss mismatch for {lq.surface!r}: expected {exp_unit_g!r}, got {toks[-1:]!r}",
                    source_span=lq.span,
                )
            )
            return
        toks = toks[:-1]

    try:
        recovered_val = parse_hksl_signed_decimal_glosses(toks)
    except ValueError as exc:
        violations.append(
            VerificationViolation(
                rule="V2",
                code="V2_QUANTITY_ROUNDTRIP_MISMATCH",
                clause_id=clause_id,
                message=f"Cannot invert HKSL numeral glosses {toks!r} for {lq.surface!r}: {exc}",
                source_span=lq.span,
            )
        )
        return

    if lq.value is not None and recovered_val != lq.value:
        violations.append(
            VerificationViolation(
                rule="V2",
                code="V2_QUANTITY_ROUNDTRIP_MISMATCH",
                clause_id=clause_id,
                message=(
                    f"Quantity round-trip value mismatch for {lq.surface!r}: "
                    f"ledger={lq.value} != recovered={recovered_val} (glosses={toks!r})"
                ),
                source_span=lq.span,
            )
        )


def _check_v2_quantities(
    ledger_clause: ClauseObligation,
    plan_clause: ClauseNodeV2,
    violations: list[VerificationViolation],
) -> None:
    plan_q_by_id = {q.obligation_id: q for q in plan_clause.quantities}
    units_by_qid: dict[str, list[SignUnitV2]] = {}
    for u in plan_clause.sign_units:
        if u.quantity_ref_id is not None:
            units_by_qid.setdefault(u.quantity_ref_id, []).append(u)

    for lq in ledger_clause.quantities:
        pq = plan_q_by_id.get(lq.obligation_id)
        if pq is None:
            violations.append(
                VerificationViolation(
                    rule="V2",
                    code="V2_QUANTITY_MISSING",
                    clause_id=plan_clause.clause_id,
                    message=f"Missing quantity obligation {lq.obligation_id} ({lq.surface!r})",
                    source_span=lq.span,
                )
            )
            continue

        if (pq.value_num, pq.value_den) != (lq.value_num, lq.value_den) or (
            pq.range_hi_num,
            pq.range_hi_den,
        ) != (lq.range_hi_num, lq.range_hi_den):
            violations.append(
                VerificationViolation(
                    rule="V2",
                    code="V2_QUANTITY_VALUE_MISMATCH",
                    clause_id=plan_clause.clause_id,
                    message=(
                        f"Quantity value mutated on {lq.obligation_id}: "
                        f"ledger={lq.value}/{lq.range_hi} != plan={pq.value}/{pq.range_hi}"
                    ),
                    source_span=lq.span,
                )
            )
        if pq.unit_canonical != lq.unit_canonical:
            code = "V2_QUANTITY_CURRENCY_MISMATCH" if lq.kind == "currency" else "V2_QUANTITY_UNIT_MISMATCH"
            violations.append(
                VerificationViolation(
                    rule="V2",
                    code=code,
                    clause_id=plan_clause.clause_id,
                    message=(
                        f"Unit/currency mutated on {lq.obligation_id}: "
                        f"ledger={lq.unit_canonical!r} != plan={pq.unit_canonical!r}"
                    ),
                    source_span=lq.span,
                )
            )
        if pq.inequality != lq.inequality:
            violations.append(
                VerificationViolation(
                    rule="V2",
                    code="V2_QUANTITY_INEQUALITY_MISMATCH",
                    clause_id=plan_clause.clause_id,
                    message=(
                        f"Inequality mutated on {lq.obligation_id}: "
                        f"ledger={lq.inequality!r} != plan={pq.inequality!r}"
                    ),
                    source_span=lq.span,
                )
            )
        if pq.literal_id != lq.literal_id:
            violations.append(
                VerificationViolation(
                    rule="V2",
                    code="V2_IDENTIFIER_MISMATCH",
                    clause_id=plan_clause.clause_id,
                    message=(
                        f"Identifier mutated on {lq.obligation_id}: "
                        f"ledger={lq.literal_id!r} != plan={pq.literal_id!r}"
                    ),
                    source_span=lq.span,
                )
            )

        # Independently round-trip emitted SignUnitV2 numeral glosses!
        _roundtrip_verify_quantity_units(
            lq,
            units_by_qid.get(lq.obligation_id, []),
            plan_clause.clause_id,
            violations,
        )

    # Detect hallucinated extra quantities not present in SourceLedger
    ledger_ids = {q.obligation_id for q in ledger_clause.quantities}
    for pq in plan_clause.quantities:
        if pq.obligation_id not in ledger_ids:
            violations.append(
                VerificationViolation(
                    rule="V2",
                    code="V2_HALLUCINATED_QUANTITY",
                    clause_id=plan_clause.clause_id,
                    message=f"Plan contains hallucinated quantity {pq.obligation_id} ({pq.surface!r})",
                    source_span=pq.span,
                )
            )


def _check_v3_structure_chronology(
    doc: SourceDocument,
    plan: ClausePlanV2,
    violations: list[VerificationViolation],
) -> None:
    text_len = len(doc.canonical_text)
    by_id: dict[str, ClauseNodeV2] = {}
    for c in plan.clauses:
        if c.source_span.hi > text_len:
            violations.append(
                VerificationViolation(
                    rule="V3",
                    code="V3_SPAN_OUT_OF_BOUNDS",
                    clause_id=c.clause_id,
                    message=f"Clause {c.clause_id} span {c.source_span} exceeds canonical_text len {text_len}",
                    source_span=c.source_span,
                )
            )
        by_id[c.clause_id] = c

    # Check parent references, acyclicity, and exact nesting_depth
    for c in plan.clauses:
        seen: set[str] = {c.clause_id}
        depth = 0
        curr = c
        while curr.parent_clause_id is not None:
            pid = curr.parent_clause_id
            if pid not in by_id:
                violations.append(
                    VerificationViolation(
                        rule="V3",
                        code="V3_NESTING_CYCLE_OR_DEPTH",
                        clause_id=c.clause_id,
                        message=f"Dangling parent_clause_id {pid!r} on clause {c.clause_id}",
                        source_span=c.source_span,
                    )
                )
                depth = -1
                break
            if pid in seen:
                violations.append(
                    VerificationViolation(
                        rule="V3",
                        code="V3_NESTING_CYCLE_OR_DEPTH",
                        clause_id=c.clause_id,
                        message=f"Cycle detected in parent_clause_id chain at {pid!r}",
                        source_span=c.source_span,
                    )
                )
                depth = -1
                break
            seen.add(pid)
            depth += 1
            curr = by_id[pid]
        if depth >= 0 and c.nesting_depth != depth:
            violations.append(
                VerificationViolation(
                    rule="V3",
                    code="V3_NESTING_CYCLE_OR_DEPTH",
                    clause_id=c.clause_id,
                    message=f"Clause {c.clause_id} nesting_depth={c.nesting_depth} != true depth {depth}",
                    source_span=c.source_span,
                )
            )

    # Check execution_order bijection, parent-before-child, and root chronology
    if len(plan.execution_order) != len(by_id) or set(plan.execution_order) != set(by_id):
        violations.append(
            VerificationViolation(
                rule="V3",
                code="V3_CHRONOLOGY_VIOLATION",
                clause_id=None,
                message="execution_order is not a bijection over planned clause IDs",
            )
        )
        return

    pos = {cid: idx for idx, cid in enumerate(plan.execution_order)}
    for c in plan.clauses:
        if c.parent_clause_id is not None and c.parent_clause_id in pos:
            if pos[c.parent_clause_id] >= pos[c.clause_id]:
                violations.append(
                    VerificationViolation(
                        rule="V3",
                        code="V3_CHRONOLOGY_VIOLATION",
                        clause_id=c.clause_id,
                        message=(
                            f"Parent clause {c.parent_clause_id} scheduled after child {c.clause_id} "
                            f"in execution_order"
                        ),
                        source_span=c.source_span,
                    )
                )

    roots_in_exec = [by_id[cid] for cid in plan.execution_order if by_id[cid].parent_clause_id is None]
    for a, b in zip(roots_in_exec, roots_in_exec[1:]):
        if a.source_span.lo > b.source_span.lo:
            violations.append(
                VerificationViolation(
                    rule="V3",
                    code="V3_CHRONOLOGY_VIOLATION",
                    clause_id=b.clause_id,
                    message=(
                        f"Root clause chronology inverted: {a.clause_id}@{a.source_span.lo} "
                        f"scheduled before {b.clause_id}@{b.source_span.lo}"
                    ),
                    source_span=b.source_span,
                )
            )


def _check_v4_spatial(
    ledger: SourceLedger,
    plan: ClausePlanV2,
    violations: list[VerificationViolation],
) -> None:
    ledger_by_id = {c.clause_id: c for c in ledger.clauses}
    plan_by_id = {c.clause_id: c for c in plan.clauses}

    # Track per-epoch active 3P slot bindings to catch silent collisions/evictions & swapped actor/recipient loci
    epoch_slot_to_ent: dict[int, dict[LocusSlot8, str]] = {}
    epoch_surface_to_slot: dict[int, dict[str, LocusSlot8]] = {}

    ordered_ids = [cid for cid in plan.execution_order if cid in plan_by_id]
    if len(ordered_ids) != len(plan.clauses):
        ordered_ids = [c.clause_id for c in plan.clauses]

    for cid in ordered_ids:
        pc = plan_by_id[cid]
        lc = ledger_by_id.get(cid)
        slot_map = epoch_slot_to_ent.setdefault(pc.epoch_id, {})
        surf_map = epoch_surface_to_slot.setdefault(pc.epoch_id, {})
        clause_glosses = {u.gloss for u in pc.sign_units}

        # Apply explicit LocusTransitions in order
        for tr in pc.locus_transitions:
            if tr.kind == "epoch_reset":
                slot_map.clear()
                surf_map.clear()
            elif tr.kind == "establish" and tr.slot in THIRD_PERSON_SLOTS and tr.new_entity_id:
                existing = slot_map.get(tr.slot)
                if existing is not None and existing != tr.new_entity_id:
                    violations.append(
                        VerificationViolation(
                            rule="V4",
                            code="V4_LOCUS_COLLISION",
                            clause_id=cid,
                            message=(
                                f"Silent 3P locus collision on {tr.slot} in epoch {pc.epoch_id}: "
                                f"occupied by {existing!r}, established {tr.new_entity_id!r} without eviction"
                            ),
                            source_span=pc.source_span,
                        )
                    )
                slot_map[tr.slot] = tr.new_entity_id
                if tr.new_entity_name:
                    surf_map[tr.new_entity_name] = tr.slot
            elif tr.kind == "evict_and_reestablish" and tr.slot in THIRD_PERSON_SLOTS and tr.new_entity_id:
                expected_anchor = f"IX_{tr.slot}"
                if tr.anchor_gloss != expected_anchor or expected_anchor not in clause_glosses:
                    violations.append(
                        VerificationViolation(
                            rule="V4",
                            code="V4_SILENT_EVICTION",
                            clause_id=cid,
                            message=(
                                f"Eviction on {tr.slot} in clause {cid} missing explicit re-anchor gloss {expected_anchor!r}"
                            ),
                            source_span=pc.source_span,
                        )
                    )
                if tr.evicted_entity_name:
                    surf_map.pop(tr.evicted_entity_name, None)
                slot_map[tr.slot] = tr.new_entity_id
                if tr.new_entity_name:
                    surf_map[tr.new_entity_name] = tr.slot

        # Verify pairwise 3D Euclidean separation >= 0.20 m across all distinct slots used in clause
        used_slots: list[LocusSlot8] = list(slot_map.keys())
        for arc in pc.directional_arcs:
            if arc.actor_locus not in used_slots:
                used_slots.append(arc.actor_locus)
            if arc.recipient_locus not in used_slots:
                used_slots.append(arc.recipient_locus)
        for i in range(len(used_slots)):
            for j in range(i + 1, len(used_slots)):
                dist = locus_distance_m(used_slots[i], used_slots[j])
                if dist < MIN_REQUIRED_SEPARATION_M:
                    violations.append(
                        VerificationViolation(
                            rule="V4",
                            code="V4_LOCUS_SEPARATION_VIOLATION",
                            clause_id=cid,
                            message=(
                                f"3D locus separation {used_slots[i]}<->{used_slots[j]} = {dist:.3f}m < {MIN_REQUIRED_SEPARATION_M}m"
                            ),
                            source_span=pc.source_span,
                        )
                    )

        # Verify every DirectionalArc is strictly injective (actor_locus != recipient_locus)
        for arc in pc.directional_arcs:
            if arc.actor_locus == arc.recipient_locus:
                violations.append(
                    VerificationViolation(
                        rule="V4",
                        code="V4_LOCUS_COLLISION",
                        clause_id=cid,
                        message=(
                            f"DirectionalArc {arc.verb_gloss!r} collapsed actor and recipient to same locus {arc.actor_locus}"
                        ),
                        source_span=arc.source_span or pc.source_span,
                    )
                )
            elif locus_distance_m(arc.actor_locus, arc.recipient_locus) < MIN_REQUIRED_SEPARATION_M:
                violations.append(
                    VerificationViolation(
                        rule="V4",
                        code="V4_LOCUS_SEPARATION_VIOLATION",
                        clause_id=cid,
                        message=f"DirectionalArc {arc.verb_gloss!r} endpoints closer than {MIN_REQUIRED_SEPARATION_M}m",
                        source_span=arc.source_span or pc.source_span,
                    )
                )

            # Verify entity->slot consistency (catches actor_locus <-> recipient_locus swaps!)
            if arc.actor_entity_id and arc.actor_locus in THIRD_PERSON_SLOTS:
                bound = slot_map.get(arc.actor_locus)
                if bound is not None and bound != arc.actor_entity_id:
                    violations.append(
                        VerificationViolation(
                            rule="V4",
                            code="V4_ROLE_DIRECTION_REVERSAL",
                            clause_id=cid,
                            message=(
                                f"DirectionalArc actor_entity_id {arc.actor_entity_id!r} does not occupy "
                                f"actor_locus {arc.actor_locus} (occupied by {bound!r})"
                            ),
                            source_span=arc.source_span or pc.source_span,
                        )
                    )
            if arc.recipient_entity_id and arc.recipient_locus in THIRD_PERSON_SLOTS:
                bound = slot_map.get(arc.recipient_locus)
                if bound is not None and bound != arc.recipient_entity_id:
                    violations.append(
                        VerificationViolation(
                            rule="V4",
                            code="V4_ROLE_DIRECTION_REVERSAL",
                            clause_id=cid,
                            message=(
                                f"DirectionalArc recipient_entity_id {arc.recipient_entity_id!r} does not occupy "
                                f"recipient_locus {arc.recipient_locus} (occupied by {bound!r})"
                            ),
                            source_span=arc.source_span or pc.source_span,
                        )
                    )

        # Cross-check directional events against SourceLedger (catches actor <-> recipient inversion!)
        if lc is not None and lc.directional_events:
            if len(pc.directional_arcs) < len(lc.directional_events):
                violations.append(
                    VerificationViolation(
                        rule="V4",
                        code="V4_MISSING_DIRECTIONAL_ARC",
                        clause_id=cid,
                        message=(
                            f"Clause {cid} dropped directional verb(s): ledger has {len(lc.directional_events)}, "
                            f"plan has {len(pc.directional_arcs)}"
                        ),
                        source_span=lc.span,
                    )
                )
            for idx, ev in enumerate(lc.directional_events):
                if idx >= len(pc.directional_arcs):
                    break
                arc = pc.directional_arcs[idx]
                if (
                    arc.actor_surface is not None
                    and arc.recipient_surface is not None
                    and (arc.actor_surface != ev.actor_surface or arc.recipient_surface != ev.recipient_surface)
                ):
                    violations.append(
                        VerificationViolation(
                            rule="V4",
                            code="V4_ROLE_DIRECTION_REVERSAL",
                            clause_id=cid,
                            message=(
                                f"Directional role reversal on {ev.verb_surface!r}: "
                                f"ledger=({ev.actor_surface}->{ev.recipient_surface}) != "
                                f"plan=({arc.actor_surface}->{arc.recipient_surface})"
                            ),
                            source_span=ev.span,
                        )
                    )
                # Also verify locus matches surface's established epoch locus
                exp_actor_slot = surf_map.get(ev.actor_surface)
                exp_recip_slot = surf_map.get(ev.recipient_surface)
                if exp_actor_slot is not None and arc.actor_locus != exp_actor_slot:
                    violations.append(
                        VerificationViolation(
                            rule="V4",
                            code="V4_ROLE_DIRECTION_REVERSAL",
                            clause_id=cid,
                            message=(
                                f"Actor locus mismatch for {ev.actor_surface!r}: "
                                f"expected {exp_actor_slot}, got {arc.actor_locus}"
                            ),
                            source_span=ev.span,
                        )
                    )
                if exp_recip_slot is not None and arc.recipient_locus != exp_recip_slot:
                    violations.append(
                        VerificationViolation(
                            rule="V4",
                            code="V4_ROLE_DIRECTION_REVERSAL",
                            clause_id=cid,
                            message=(
                                f"Recipient locus mismatch for {ev.recipient_surface!r}: "
                                f"expected {exp_recip_slot}, got {arc.recipient_locus}"
                            ),
                            source_span=ev.span,
                        )
                    )


def _check_v5_nmm(
    plan: ClausePlanV2,
    violations: list[VerificationViolation],
) -> None:
    for c in plan.clauses:
        if plan.sign_language == "hksl":
            if c.nmm.use_headshake or c.nmm.sign_language != "hksl":
                violations.append(
                    VerificationViolation(
                        rule="V5",
                        code="V5_HKSL_HEADSHAKE_FORBIDDEN",
                        clause_id=c.clause_id,
                        message=f"Clause {c.clause_id} violated Sze 2022 HKSL NMM safety (use_headshake/sign_language)",
                        source_span=c.source_span,
                    )
                )
            for cue in c.extra_nmm_cues:
                if "headshake" in cue.lower():
                    violations.append(
                        VerificationViolation(
                            rule="V5",
                            code="V5_HKSL_HEADSHAKE_FORBIDDEN",
                            clause_id=c.clause_id,
                            message=f"Clause {c.clause_id} emitted forbidden headshake cue {cue!r} for HKSL",
                            source_span=c.source_span,
                        )
                    )
            if c.status == "ASSERTED" and c.nmm.neg_backward_tilt:
                violations.append(
                    VerificationViolation(
                        rule="V5",
                        code="V5_NMM_POLARITY_MISMATCH",
                        clause_id=c.clause_id,
                        message=f"ASSERTED clause {c.clause_id} must not enable neg_backward_tilt",
                        source_span=c.source_span,
                    )
                )
            if c.status == "NEGATED" and not c.nmm.neg_backward_tilt:
                violations.append(
                    VerificationViolation(
                        rule="V5",
                        code="V5_NMM_POLARITY_MISMATCH",
                        clause_id=c.clause_id,
                        message=f"NEGATED clause {c.clause_id} should enable HKSL neg_backward_tilt",
                        source_span=c.source_span,
                    )
                )


def _check_v6_truncation_and_10b(
    doc: SourceDocument,
    ledger: SourceLedger,
    plan: ClausePlanV2,
    violations: list[VerificationViolation],
) -> None:
    if plan.source_sha256 != doc.sha256 or ledger.source_sha256 != doc.sha256:
        violations.append(
            VerificationViolation(
                rule="V6",
                code="V6_PROVENANCE_HASH_MISMATCH",
                clause_id=None,
                message="source_sha256 mismatch across SourceDocument, SourceLedger, and ClausePlanV2",
            )
        )

    ledger_ids = {c.clause_id for c in ledger.clauses}
    plan_ids = {c.clause_id for c in plan.clauses}
    missing = sorted(ledger_ids - plan_ids)
    extra = sorted(plan_ids - ledger_ids)
    if missing:
        violations.append(
            VerificationViolation(
                rule="V6",
                code="V6_SILENT_TRUNCATION",
                clause_id=missing[0],
                message=f"ClausePlanV2 silently truncated {len(missing)} clause(s): {missing}",
            )
        )
    if extra:
        violations.append(
            VerificationViolation(
                rule="V6",
                code="V6_HALLUCINATED_CLAUSE",
                clause_id=extra[0],
                message=f"ClausePlanV2 introduced unknown clause(s): {extra}",
            )
        )

    covered_blocks = {c.block_id for c in plan.clauses}
    for blk in doc.blocks:
        if blk.block_id not in covered_blocks:
            violations.append(
                VerificationViolation(
                    rule="V6",
                    code="V6_SILENT_TRUNCATION",
                    clause_id=None,
                    message=f"SourceBlock {blk.block_id!r} ({blk.kind}) was silently omitted from ClausePlanV2",
                    source_span=blk.span,
                )
            )

    for disc in ledger.bilingual_discrepancies:
        zh_blk = doc.block_by_id(disc.zh_block_id)
        violations.append(
            VerificationViolation(
                rule="V6",
                code="V6_SECTION_10B_CONFLICT",
                clause_id=None,
                message=(
                    f"{disc.statutory_basis} {disc.kind}: {disc.zh_summary} vs {disc.en_summary}"
                ),
                source_span=zh_blk.span if zh_blk is not None else None,
            )
        )


class BidirectionalVerifier:
    """Deterministic V1-V6 verifier for ``(SourceDocument, SourceLedger, ClausePlanV2)``."""

    def verify(
        self,
        doc: SourceDocument,
        ledger: SourceLedger,
        plan: ClausePlanV2,
    ) -> VerificationReport:
        violations: list[VerificationViolation] = []

        # V6 checked first so truncation / 10B / hash errors are always captured
        _check_v6_truncation_and_10b(doc, ledger, plan, violations)

        plan_by_id = {c.clause_id: c for c in plan.clauses}
        for lc in ledger.clauses:
            pc = plan_by_id.get(lc.clause_id)
            if pc is None:
                continue
            _check_v1_status6(lc, pc, violations)
            _check_v2_quantities(lc, pc, violations)

        _check_v3_structure_chronology(doc, plan, violations)
        _check_v4_spatial(ledger, plan, violations)
        _check_v5_nmm(plan, violations)

        return VerificationReport(
            passed=(len(violations) == 0),
            violations=tuple(violations),
        )


class HighStakesAbstentionGate:
    """Fail-closed high-stakes safety gate.

    In ``civic_gov`` / ``medical`` / ``legal`` (or high-stakes) mode, ANY violation,
    OOV, dispute, ambiguous pronoun, Cap. 1 Section 10B conflict, or low confidence
    forces ``abstain_to_human`` with 0 frames allowed and PCPD-redacted excerpts.
    """

    def __init__(self, *, min_high_stakes_confidence: float = 0.85) -> None:
        self._min_high_stakes_confidence = min_high_stakes_confidence

    def evaluate(
        self,
        doc: SourceDocument,
        ledger: SourceLedger,
        plan: ClausePlanV2,
        report: VerificationReport,
    ) -> GateDecision:
        is_high_stakes = doc.domain in HIGH_STAKES_DOMAINS or ledger.is_high_stakes
        reasons: list[str] = []
        spans: list[CodePointSpan] = []

        if not report.passed:
            for v in report.violations:
                reasons.append(f"{v.rule}:{v.code}:{v.message}")
                if v.source_span is not None:
                    spans.append(v.source_span)

        if is_high_stakes:
            if ledger.bilingual_discrepancies:
                for disc in ledger.bilingual_discrepancies:
                    reasons.append(f"section_10b_conflict:{disc.kind}:{disc.zh_block_id}<->{disc.en_block_id}")
                    blk = doc.block_by_id(disc.zh_block_id)
                    if blk is not None:
                        spans.append(blk.span)
            for lc in ledger.clauses:
                if lc.has_dispute:
                    reasons.append(f"ledger_dispute:{lc.clause_id}:{','.join(lc.dispute_reasons)}")
                    spans.append(lc.span)
            if ledger.meaning_graph_issues:
                reasons.append(f"meaning_graph_issues:{','.join(ledger.meaning_graph_issues)}")
            for pc in plan.clauses:
                if pc.has_oov or any(u.is_oov for u in pc.sign_units):
                    reasons.append(f"oov_in_high_stakes:{pc.clause_id}")
                    spans.append(pc.source_span)
                if pc.has_ambiguous_pronoun:
                    reasons.append(f"ambiguous_pronoun_in_high_stakes:{pc.clause_id}")
                    spans.append(pc.source_span)
            if plan.overall_confidence < self._min_high_stakes_confidence:
                reasons.append(
                    f"low_confidence_high_stakes:{plan.overall_confidence:.3f}<{self._min_high_stakes_confidence:.3f}"
                )

        dedup_reasons = tuple(dict.fromkeys(reasons))
        # Deduplicate spans preserving order
        seen_sp: set[tuple[int, int]] = set()
        dedup_spans: list[CodePointSpan] = []
        for sp in spans:
            key = (sp.lo, sp.hi)
            if key not in seen_sp:
                seen_sp.add(key)
                dedup_spans.append(sp)
        if dedup_reasons and not dedup_spans and doc.blocks:
            dedup_spans.append(doc.blocks[0].span)

        redacted = tuple(doc.redacted_excerpt(sp) for sp in dedup_spans)

        if dedup_reasons:
            wire_event: dict[str, Any] = {
                "type": "abstain",
                "action": "abstain_to_human",
                "frames": 0,
                "doc_id": doc.doc_id,
                "source_sha256": doc.sha256,
                "is_high_stakes": is_high_stakes,
                "reasons": list(dedup_reasons),
                "spans": [{"lo": sp.lo, "hi": sp.hi} for sp in dedup_spans],
                "redacted_excerpts": list(redacted),
            }
            return GateDecision(
                action="abstain_to_human",
                frames_emitted_allowed=False,
                is_high_stakes=is_high_stakes,
                reasons=dedup_reasons,
                highlighted_spans=tuple(dedup_spans),
                redacted_excerpts=redacted,
                report=report,
                wire_event=wire_event,
            )

        return GateDecision(
            action="emit",
            frames_emitted_allowed=True,
            is_high_stakes=is_high_stakes,
            reasons=(),
            highlighted_spans=(),
            redacted_excerpts=(),
            report=report,
            wire_event={
                "type": "plan_verified",
                "action": "emit",
                "doc_id": doc.doc_id,
                "source_sha256": doc.sha256,
                "planner_tier": plan.planner_tier,
                "clauses": len(plan.clauses),
            },
        )


__all__ = [
    "BidirectionalVerifier",
    "GateDecision",
    "HIGH_STAKES_DOMAINS",
    "HighStakesAbstentionGate",
    "VerificationReport",
    "VerificationViolation",
]
