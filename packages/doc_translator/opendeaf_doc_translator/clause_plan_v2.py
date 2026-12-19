# SPDX-License-Identifier: Apache-2.0
"""ClausePlanV2: Hierarchical Multi-Clause HKSL Intermediate Representation.

Supports:
  - Hierarchical multi-clause trees (``parent_clause_id``, ``nesting_depth``,
    topological ``execution_order``).
  - Full ``DiscourseRelationV2`` taxonomy.
  - Multiple directional agreeing verbs per clause via ``DirectionalArc[]``.
  - Authentic HKSL non-manual markers via ``HKSLNMMControlsV2``, strictly enforcing
    ``use_headshake=False`` for ``hksl`` per Sze (Lingua 2022).
  - Numeral atom hand-lock & tight timing (``gap_before_frames=2``,
    ``pose_space_hand_lock=True``).
"""

from __future__ import annotations

import heapq
from typing import Literal, Sequence

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .discourse import LocusSlot8, LocusTransition
from .ledger import Status6
from .numerals import QuantityObligationV2
from .source_doc import CodePointSpan

CLAUSE_PLAN_SCHEMA_VERSION = "opendeaf.clause_plan.v2"

SignLanguageCode = Literal["hksl", "asl", "csl", "bsl"]
PlannerTierName = Literal["tier0_deterministic", "tier1_edge_r30m17", "tier2_pro_doc"]

DiscourseRelationV2 = Literal[
    "ROOT",
    "NONE",
    "SEQUENCE",
    "BEFORE",
    "AFTER",
    "CONTRAST",
    "CONDITION",
    "UNLESS",
    "CAUSE",
    "RESULT",
    "PURPOSE",
    "ELABORATION",
    "ATTRIBUTION",
    "TABLE_CELL",
    "FOOTNOTE",
]


class HKSLNMMControlsV2(BaseModel):
    """Authentic HKSL Non-Manual Marker controls (Sze, Lingua 2022; Tang 2006/2015).

    Strictly enforces ``use_headshake=False`` when ``sign_language == 'hksl'``:
    HKSL negation uses clause-final lexical negation + backward head tilt, NOT
    ASL-style continuous headshake.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    sign_language: SignLanguageCode = "hksl"
    use_headshake: bool = False
    neg_backward_tilt: bool = False
    polar_brow_raise: bool = False
    wh_brow_raise_gaze: bool = False
    conditional_brow_forward: bool = False
    topic_brow_raise: bool = False
    role_shift_target: LocusSlot8 | None = None

    @model_validator(mode="after")
    def _enforce_hksl_no_headshake(self) -> "HKSLNMMControlsV2":
        if self.sign_language == "hksl" and self.use_headshake:
            raise ValueError(
                "HKSLNMMControlsV2 forbids use_headshake=True for hksl (Sze 2022); "
                "use neg_backward_tilt=True paired with clause-final lexical negation"
            )
        return self


class DirectionalArc(BaseModel):
    """One agreeing/directional verb trajectory (actor_locus -> recipient_locus).

    ``ClauseNodeV2.directional_arcs`` is a tuple supporting N verbs per clause.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    verb_gloss: str = Field(..., min_length=1)
    actor_surface: str | None = None
    recipient_surface: str | None = None
    actor_entity_id: str | None = None
    recipient_entity_id: str | None = None
    actor_locus: LocusSlot8
    recipient_locus: LocusSlot8
    source_span: CodePointSpan | None = None


class SignUnitV2(BaseModel):
    """One atomic gloss unit within a planned clause."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    gloss: str = Field(..., min_length=1)
    source_span: CodePointSpan | None = None
    locus: LocusSlot8 | None = None
    is_numeral_atom: bool = False
    is_oov: bool = False
    gap_before_frames: int = Field(default=4, ge=0)
    pose_space_hand_lock: bool = False
    quantity_ref_id: str | None = None


class ClauseNodeV2(BaseModel):
    """One hierarchical clause node inside ``ClausePlanV2``."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    clause_id: str = Field(..., min_length=1)
    block_id: str = Field(..., min_length=1)
    parent_clause_id: str | None = None
    nesting_depth: int = Field(default=0, ge=0)
    source_span: CodePointSpan
    epoch_id: int = Field(default=0, ge=0)
    discontinuity_before: bool = False
    relation: DiscourseRelationV2 = "NONE"
    status: Status6
    sign_units: tuple[SignUnitV2, ...] = ()
    directional_arcs: tuple[DirectionalArc, ...] = ()
    locus_transitions: tuple[LocusTransition, ...] = ()
    nmm: HKSLNMMControlsV2 = Field(default_factory=HKSLNMMControlsV2)
    extra_nmm_cues: tuple[str, ...] = ()
    quantities: tuple[QuantityObligationV2, ...] = ()
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    has_oov: bool = False
    has_ambiguous_pronoun: bool = False


def topological_execution_order(clauses: Sequence[ClauseNodeV2]) -> tuple[str, ...]:
    """Compute deterministic chronological topological execution order over clause DAG."""
    by_id: dict[str, ClauseNodeV2] = {}
    order_idx: dict[str, int] = {}
    for idx, c in enumerate(clauses):
        if c.clause_id in by_id:
            raise ValueError(f"Duplicate clause_id in ClausePlanV2: {c.clause_id!r}")
        by_id[c.clause_id] = c
        order_idx[c.clause_id] = idx

    children: dict[str, list[str]] = {cid: [] for cid in by_id}
    indegree: dict[str, int] = {cid: 0 for cid in by_id}

    for c in clauses:
        if c.parent_clause_id is not None:
            if c.parent_clause_id not in by_id:
                raise ValueError(
                    f"Clause {c.clause_id!r} references missing parent_clause_id {c.parent_clause_id!r}"
                )
            if c.parent_clause_id == c.clause_id:
                raise ValueError(f"Clause {c.clause_id!r} cannot be its own parent")
            children[c.parent_clause_id].append(c.clause_id)
            indegree[c.clause_id] += 1

    heap: list[tuple[int, int, str]] = [
        (by_id[cid].source_span.lo, order_idx[cid], cid)
        for cid, deg in indegree.items()
        if deg == 0
    ]
    heapq.heapify(heap)

    result: list[str] = []
    while heap:
        _, _, cid = heapq.heappop(heap)
        result.append(cid)
        for ch in children[cid]:
            indegree[ch] -= 1
            if indegree[ch] == 0:
                heapq.heappush(heap, (by_id[ch].source_span.lo, order_idx[ch], ch))

    if len(result) != len(clauses):
        raise ValueError("Cycle detected in ClausePlanV2 parent_clause_id hierarchy")
    return tuple(result)


class ClausePlanV2(BaseModel):
    """Hierarchical multi-clause HKSL plan (`opendeaf.clause_plan.v2`)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: Literal["opendeaf.clause_plan.v2"] = CLAUSE_PLAN_SCHEMA_VERSION
    doc_id: str = Field(..., min_length=1)
    source_sha256: str = Field(..., min_length=64, max_length=64)
    sign_language: SignLanguageCode = "hksl"
    planner_tier: PlannerTierName
    clauses: tuple[ClauseNodeV2, ...]
    execution_order: tuple[str, ...]
    discourse_epochs: int = Field(default=1, ge=1)
    overall_confidence: float = Field(default=1.0, ge=0.0, le=1.0)

    def clause_by_id(self, clause_id: str) -> ClauseNodeV2 | None:
        for c in self.clauses:
            if c.clause_id == clause_id:
                return c
        return None


__all__ = [
    "CLAUSE_PLAN_SCHEMA_VERSION",
    "ClauseNodeV2",
    "ClausePlanV2",
    "DirectionalArc",
    "DiscourseRelationV2",
    "HKSLNMMControlsV2",
    "PlannerTierName",
    "SignLanguageCode",
    "SignUnitV2",
    "topological_execution_order",
]
