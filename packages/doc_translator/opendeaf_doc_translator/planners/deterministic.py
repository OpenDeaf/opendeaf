# SPDX-License-Identifier: Apache-2.0
"""Tier 0 Deterministic Fast-Path HKSL Planner (<5 ms pure Python).

Compiles ``(SourceDocument, SourceLedger, DocumentDiscourseState)`` directly into a
verified hierarchical ``ClausePlanV2`` with:
  - Exact 6-way ``Status6`` lexical operators (HKSL clause-final placement)
  - Authentic Sze (2022) HKSL NMM controls (``use_headshake=False``)
  - Dedicated ``HKSLNumeralCompositor`` ``SignUnitV2`` atoms (``gap_before_frames=2``,
    ``pose_space_hand_lock=True``)
  - Multi-verb ``DirectionalArc[]`` support per clause + Cantonese passive fix
  - Epoch resets on ``heading_level <= 2`` / table transitions / topic shifts
  - LRU unpinned eviction with explicit ``IX_<slot>`` re-anchor glosses
"""

from __future__ import annotations

import re
from typing import Collection, Sequence

from ..clause_plan_v2 import (
    ClauseNodeV2,
    ClausePlanV2,
    DirectionalArc,
    DiscourseRelationV2,
    HKSLNMMControlsV2,
    PlannerTierName,
    SignUnitV2,
    topological_execution_order,
)
from ..discourse import (
    THIRD_PERSON_PRONOUNS,
    DocumentDiscourseState,
    LocusSlot8,
    LocusTransition,
)
from ..ledger import (
    FALSE_NEGATION_IDIOMS,
    ClauseObligation,
    SourceLedger,
    Status6,
)
from ..numerals import compose_quantity_sign_units
from ..source_doc import SourceBlock, SourceDocument

# Known 3P entity nouns recognized deterministically during fast-path planning
_KNOWN_ENTITIES: tuple[str, ...] = (
    "香港特別行政區政府", "特區政府", "醫院管理局", "香港天文台", "行政長官",
    "醫管局", "立法會", "天文台", "衞生署", "衛生署", "警務處", "港鐵",
    "特首", "政府", "警方", "警員", "市民大眾", "市民", "居民", "長者", "老人家",
    "病人", "患者", "醫生", "護士", "藥劑師", "老師", "學生", "校長", "警察",
    "消防員", "司機", "傳譯員", "職員", "申請人", "委員", "爸爸", "媽媽",
    "婆婆", "公公", "朋友", "同事", "老闆", "鄰居",
)
_KNOWN_ENTITY_RE = re.compile(
    "|".join(re.escape(w) for w in sorted(_KNOWN_ENTITIES, key=len, reverse=True))
)
_PRONOUN_3P_RE = re.compile(
    r"(?<![A-Za-z])(?:佢哋|他們|她們|他们|她们|佢|他|她|\bhe\b|\bshe\b|\bthey\b)(?![A-Za-z])",
    re.IGNORECASE,
)

# Protected semantic compounds mapped cleanly to positive HKSL glosses
_COMPOUND_GLOSSES: dict[str, tuple[str, ...]] = {
    "不斷進步": ("繼續", "進步"),
    "不斷": ("繼續",),
    "無問題": ("好", "沒事"),
    "冇問題": ("好", "沒事"),
    "唔該晒": ("多謝",),
    "唔該": ("多謝",),
    "唔好意思": ("對不起",),
    "唔使客氣": ("客氣",),
    "食藥": ("食藥",),
    "停藥": ("停", "藥"),
    "轉介": ("轉介",),
    "覆診": ("看醫生",),
    "排隊": ("排隊",),
    "吸煙": ("吸煙",),
    "申請": ("申請",),
    "批准": ("批准",),
    "退燒": ("退燒",),
    "出院": ("出院",),
    "醫院": ("醫院",),
    "急症室": ("醫院", "急"),
    "庇護中心": ("安全", "地方"),
    "八號風球": ("八", "號", "颱風"),
    "黑色暴雨": ("黑", "大", "雨"),
    "醫療券": ("醫療券",),
    "津貼": ("津貼",),
}

_STATUS6_FINAL_OPERATOR: dict[Status6, str | None] = {
    "ASSERTED": None,
    "UNSPECIFIED": None,
    "NEGATED": "唔",
    "NOT_YET": "未",
    "PROHIBITED": "不可以",
    "NOT_REQUIRED": "唔使",
}

_RELATION_GLOSS: dict[DiscourseRelationV2, str | None] = {
    "ROOT": None,
    "NONE": None,
    "SEQUENCE": "之後",
    "BEFORE": "以前",
    "AFTER": "之後",
    "CONTRAST": "但是",
    "CONDITION": "如果",
    "UNLESS": "除非",
    "CAUSE": "因為",
    "RESULT": "所以",
    "PURPOSE": "為了",
    "ELABORATION": None,
    "ATTRIBUTION": "話",
    "TABLE_CELL": None,
    "FOOTNOTE": "備註",
}

_VALID_RELATIONS: frozenset[str] = frozenset(_RELATION_GLOSS.keys())

# Words stripped from raw content chunking (already captured by Status6 or punctuation)
_STRIP_OPERATOR_RE = re.compile(
    r"(唔係唔|不是不|並非不|嚴禁|严禁|禁止|切勿|切忌|不得|唔准|不准|唔可以|不可以|不可|唔好|不要|"
    r"唔使|唔需要|不需要|無須|无须|毋須|無需|不用|不必|仲未|還未|還沒|尚未|未曾|未|"
    r"唔係|不是|唔會|不會|沒有|没有|冇|唔|不|無|非|"
    r"除非|否則|如果|只要|但係|但是|因為|所以|"
    r"\bmust\s+not\b|\bshall\s+not\b|\bneed\s+not\b|\bnot\s+yet\b|\bdo\s+not\b|\bnot\b|\bunless\b)",
    re.IGNORECASE,
)


def _detect_oov_terms(
    clause_text: str,
    known_lexicon: Collection[str] | None,
) -> tuple[str, ...]:
    if known_lexicon is None:
        return ()
    known_set = set(known_lexicon)
    # Check bracketed OOV markers or explicit rare medical/technical tokens absent from known_lexicon
    oov: list[str] = []
    for tok in re.findall(r"[A-Za-z][A-Za-z0-9\-]{2,}|[\u4e00-\u9fff]{2,}", clause_text):
        if tok not in known_set and tok not in _COMPOUND_GLOSSES:
            oov.append(tok)
    return tuple(dict.fromkeys(oov))


def _extract_content_glosses(
    clause: ClauseObligation,
    emitted_entity_names: set[str],
    known_lexicon: Collection[str] | None,
) -> tuple[list[SignUnitV2], bool]:
    """Extract clean lexical content SignUnitV2 atoms outside quantity spans."""
    text = clause.text
    base = clause.span.lo
    # Mask out quantity spans so quantities are ONLY emitted via compose_quantity_sign_units()
    chars = list(text)
    for q in clause.quantities:
        q_lo = max(0, q.span.lo - base)
        q_hi = min(len(text), q.span.hi - base)
        for k in range(q_lo, q_hi):
            chars[k] = " "
    residual = "".join(chars)

    units: list[SignUnitV2] = []
    has_oov = False

    # 1. Extract protected compounds first (e.g. 不斷進步 -> 繼續, 進步; 無問題 -> 好, 沒事)
    for comp in sorted(_COMPOUND_GLOSSES, key=len, reverse=True):
        if comp in residual:
            for g in _COMPOUND_GLOSSES[comp]:
                units.append(SignUnitV2(gloss=g, source_span=clause.span))
            residual = residual.replace(comp, " ")

    # 2. Strip already-encoded Status6 / relation operators (so ASSERTED never leaks negation words!)
    residual = _STRIP_OPERATOR_RE.sub(" ", residual)
    # Remove punctuation
    residual = re.sub(r"[，,。！？!?；;：:、「」『』（）()\[\]《》\"'—–\-…\t\n]+", " ", residual)

    # 3. Extract remaining lexical tokens
    for raw_tok in re.findall(r"[\u4e00-\u9fff]+|[A-Za-z][A-Za-z0-9_]*", residual):
        tok = raw_tok.strip()
        if not tok or tok in emitted_entity_names:
            continue
        # Guard against bare single negation chars leaking onto ASSERTED clauses
        if clause.status == "ASSERTED" and tok in ("不", "唔", "冇", "無", "未", "非"):
            continue
        is_oov = known_lexicon is not None and tok not in known_lexicon
        if is_oov:
            has_oov = True
        units.append(
            SignUnitV2(
                gloss=tok,
                source_span=clause.span,
                is_oov=is_oov,
            )
        )

    return units, has_oov


class DeterministicFastPlanner:
    """Tier 0 deterministic HKSL planner (<5 ms) compliant with all V1-V6 laws."""

    def __init__(
        self,
        *,
        known_lexicon: Collection[str] | None = None,
        base_confidence: float = 0.96,
    ) -> None:
        self._known_lexicon = frozenset(known_lexicon) if known_lexicon is not None else None
        self._base_confidence = base_confidence

    @property
    def tier_name(self) -> PlannerTierName:
        return "tier0_deterministic"

    def plan(
        self,
        doc: SourceDocument,
        ledger: SourceLedger,
        discourse: DocumentDiscourseState,
    ) -> ClausePlanV2:
        clauses_by_block: dict[str, list[ClauseObligation]] = {}
        for lc in ledger.clauses:
            clauses_by_block.setdefault(lc.block_id, []).append(lc)

        block_first_clause: dict[str, str] = {}
        footnote_ref_to_clause: dict[str, str] = {}
        active_heading_clause_id: str | None = None
        active_heading_depth: int = -1

        planned_nodes: list[ClauseNodeV2] = []
        prev_block: SourceBlock | None = None

        for blk in doc.blocks:
            blk_clauses = clauses_by_block.get(blk.block_id, [])
            if not blk_clauses:
                prev_block = blk
                continue

            # Trigger epoch reset on heading_level <= 2 or table boundary
            epoch_reset, reset_tr = discourse.on_block_transition(blk, prev_block)
            prev_block = blk

            block_parent_id: str | None = None
            block_depth: int = 0
            if blk.kind == "heading":
                if blk.heading_level is not None and blk.heading_level <= 2:
                    block_parent_id = None
                    block_depth = 0
                elif active_heading_clause_id is not None:
                    block_parent_id = active_heading_clause_id
                    block_depth = active_heading_depth + 1
            elif blk.kind == "footnote" and blk.footnote_id and blk.footnote_id in footnote_ref_to_clause:
                block_parent_id = footnote_ref_to_clause[blk.footnote_id]
                # Find parent depth
                parent_node = next((n for n in planned_nodes if n.clause_id == block_parent_id), None)
                block_depth = (parent_node.nesting_depth + 1) if parent_node is not None else 1
            elif active_heading_clause_id is not None:
                block_parent_id = active_heading_clause_id
                block_depth = active_heading_depth + 1

            first_clause_in_block_id: str | None = None
            for idx_in_blk, lc in enumerate(blk_clauses):
                discontinuity = discourse.consume_discontinuity()
                transitions: list[LocusTransition] = []
                if idx_in_blk == 0 and epoch_reset and reset_tr is not None:
                    transitions.append(reset_tr)

                sign_units: list[SignUnitV2] = []
                emitted_entities: set[str] = set()
                has_ambig_pronoun = False

                # Determine relation and hierarchy
                rel_raw = lc.relation_hint if lc.relation_hint in _VALID_RELATIONS else "NONE"
                if blk.kind == "heading" and idx_in_blk == 0:
                    rel: DiscourseRelationV2 = "ROOT"
                elif blk.kind == "table":
                    rel = "TABLE_CELL"
                elif blk.kind == "footnote":
                    rel = "FOOTNOTE"
                else:
                    rel = rel_raw  # type: ignore[assignment]

                if idx_in_blk == 0:
                    parent_id = block_parent_id
                    depth = block_depth
                elif rel in ("CONDITION", "UNLESS", "CONTRAST", "CAUSE", "RESULT", "PURPOSE", "SEQUENCE") and first_clause_in_block_id is not None:
                    parent_id = first_clause_in_block_id
                    depth = block_depth + 1
                else:
                    parent_id = block_parent_id
                    depth = block_depth

                # Emit relation cue gloss if applicable
                rel_gloss = _RELATION_GLOSS.get(rel)
                if rel_gloss is not None:
                    sign_units.append(SignUnitV2(gloss=rel_gloss, source_span=lc.span))

                # 1. Bind entities referenced in directional events and known entity mentions
                mention_surfaces: list[str] = []
                for ev in lc.directional_events:
                    for surf in (ev.actor_surface, ev.recipient_surface):
                        if surf not in mention_surfaces:
                            mention_surfaces.append(surf)
                for m in _KNOWN_ENTITY_RE.finditer(lc.text):
                    surf = m.group(0)
                    if surf not in mention_surfaces:
                        mention_surfaces.append(surf)

                surface_to_record = {}
                for surf in mention_surfaces:
                    if surf.lower() in THIRD_PERSON_PRONOUNS:
                        pres = discourse.resolve_pronoun(surf)
                        if pres.ambiguous or not pres.resolved:
                            has_ambig_pronoun = True
                        elif pres.slot is not None:
                            ent_rec = discourse.get_entity(pres.entity_id or "")
                            if ent_rec is not None:
                                surface_to_record[surf] = ent_rec
                        continue

                    rec, tr = discourse.bind_entity(surf, span=lc.span)
                    surface_to_record[surf] = rec
                    if tr is not None:
                        transitions.append(tr)
                        if tr.anchor_gloss is not None:
                            sign_units.append(
                                SignUnitV2(
                                    gloss=tr.anchor_gloss,
                                    source_span=lc.span,
                                    locus=tr.slot,
                                )
                            )
                    if rec.canonical_name not in emitted_entities:
                        emitted_entities.add(rec.canonical_name)
                        emitted_entities.add(surf)
                        sign_units.append(
                            SignUnitV2(
                                gloss=rec.canonical_name,
                                source_span=lc.span,
                                locus=rec.slot,
                            )
                        )

                # 2. Check standalone 3P pronouns in text for conservative ambiguity pinning
                for pm in _PRONOUN_3P_RE.finditer(lc.text):
                    p_surf = pm.group(0)
                    if p_surf in surface_to_record:
                        continue
                    pres = discourse.resolve_pronoun(p_surf)
                    if pres.ambiguous or not pres.resolved:
                        has_ambig_pronoun = True
                    elif pres.slot is not None:
                        sign_units.append(
                            SignUnitV2(
                                gloss=f"IX_{pres.slot}",
                                source_span=lc.span,
                                locus=pres.slot,
                            )
                        )

                # 3. Emit DirectionalArc[] (supports N agreeing verbs per clause!)
                arcs: list[DirectionalArc] = []
                for ev in lc.directional_events:
                    a_rec = surface_to_record.get(ev.actor_surface)
                    r_rec = surface_to_record.get(ev.recipient_surface)
                    if a_rec is None and ev.actor_surface.lower() not in THIRD_PERSON_PRONOUNS:
                        a_rec, tr = discourse.bind_entity(ev.actor_surface, span=ev.span)
                        if tr is not None:
                            transitions.append(tr)
                            if tr.anchor_gloss is not None:
                                sign_units.append(SignUnitV2(gloss=tr.anchor_gloss, source_span=ev.span, locus=tr.slot))
                    if r_rec is None and ev.recipient_surface.lower() not in THIRD_PERSON_PRONOUNS:
                        r_rec, tr = discourse.bind_entity(ev.recipient_surface, span=ev.span)
                        if tr is not None:
                            transitions.append(tr)
                            if tr.anchor_gloss is not None:
                                sign_units.append(SignUnitV2(gloss=tr.anchor_gloss, source_span=ev.span, locus=tr.slot))
                    if a_rec is not None and r_rec is not None and a_rec.slot != r_rec.slot:
                        arcs.append(
                            DirectionalArc(
                                verb_gloss=ev.verb_surface,
                                actor_surface=ev.actor_surface,
                                recipient_surface=ev.recipient_surface,
                                actor_entity_id=a_rec.entity_id,
                                recipient_entity_id=r_rec.entity_id,
                                actor_locus=a_rec.slot,
                                recipient_locus=r_rec.slot,
                                source_span=ev.span,
                            )
                        )
                        sign_units.append(
                            SignUnitV2(
                                gloss=ev.verb_surface,
                                source_span=ev.span,
                                locus=r_rec.slot,
                            )
                        )

                # 4. Emit quantity SignUnitV2 atoms (gap_before_frames=2, pose_space_hand_lock=True)
                for q in lc.quantities:
                    sign_units.extend(compose_quantity_sign_units(q))

                # 5. Emit residual lexical content glosses
                content_units, has_oov = _extract_content_glosses(lc, emitted_entities, self._known_lexicon)
                sign_units.extend(content_units)

                # 6. Emit authentic HKSL clause-final Status6 operator
                final_op = _STATUS6_FINAL_OPERATOR[lc.status]
                if final_op is not None:
                    sign_units.append(SignUnitV2(gloss=final_op, source_span=lc.span))

                # Ensure every clause has at least one SignUnitV2
                if not sign_units:
                    fallback_g = lc.text.strip()[:16] or "續"
                    sign_units.append(SignUnitV2(gloss=fallback_g, source_span=lc.span))

                # 7. Authentic Sze (2022) HKSL NMM Controls (use_headshake ALWAYS False!)
                nmm = HKSLNMMControlsV2(
                    sign_language="hksl",
                    use_headshake=False,
                    neg_backward_tilt=(lc.status == "NEGATED"),
                    polar_brow_raise=(lc.question_type == "polar"),
                    wh_brow_raise_gaze=(lc.question_type == "wh"),
                    conditional_brow_forward=(rel in ("CONDITION", "UNLESS")),
                    topic_brow_raise=(blk.kind == "heading"),
                )

                clause_conf = self._base_confidence
                if has_oov or has_ambig_pronoun or lc.has_dispute:
                    clause_conf = min(clause_conf, 0.65)

                node = ClauseNodeV2(
                    clause_id=lc.clause_id,
                    block_id=lc.block_id,
                    parent_clause_id=parent_id,
                    nesting_depth=depth,
                    source_span=lc.span,
                    epoch_id=discourse.epoch_id,
                    discontinuity_before=discontinuity,
                    relation=rel,
                    status=lc.status,
                    sign_units=tuple(sign_units),
                    directional_arcs=tuple(arcs),
                    locus_transitions=tuple(transitions),
                    nmm=nmm,
                    quantities=lc.quantities,
                    confidence=clause_conf,
                    has_oov=has_oov,
                    has_ambiguous_pronoun=has_ambig_pronoun,
                )
                planned_nodes.append(node)

                if idx_in_blk == 0:
                    first_clause_in_block_id = lc.clause_id
                    block_first_clause[blk.block_id] = lc.clause_id
                    if blk.kind == "heading":
                        active_heading_clause_id = lc.clause_id
                        active_heading_depth = depth
                    for fn_ref in blk.footnote_refs:
                        footnote_ref_to_clause.setdefault(fn_ref, lc.clause_id)

        exec_order = topological_execution_order(planned_nodes)
        overall_conf = min((n.confidence for n in planned_nodes), default=self._base_confidence)
        return ClausePlanV2(
            doc_id=doc.doc_id,
            source_sha256=doc.sha256,
            sign_language="hksl",
            planner_tier="tier0_deterministic",
            clauses=tuple(planned_nodes),
            execution_order=exec_order,
            discourse_epochs=discourse.epoch_id + 1,
            overall_confidence=overall_conf,
        )


__all__ = ["DeterministicFastPlanner"]
