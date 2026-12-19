# SPDX-License-Identifier: Apache-2.0
"""Two-Tier Router orchestrating Tier 0 Fast-Path, Tier 1 OpenDeaf-Edge, and Tier 2 OpenDeaf-Pro.

Routing & escalation policy:
  - **Tier 0 Deterministic Fast-Path (<5ms)**: Simple daily single-clause short utterances
    (``txt``/``asr``, ``domain='general'``, 1 clause, <= 32 chars, no high-stakes/tables/disputes).
  - **Tier 1 OpenDeaf-Edge (r30m17 4B)**: General short multi-clause / everyday utterances
    (<= 4 clauses, <= 280 chars, no tables/footnotes/bilingual pairs, not high-stakes).
  - **Tier 2 OpenDeaf-Pro (35B-A3B)**: Directly selected for PDF, DOCX, HTML, news, civic/gov,
    medical, legal, tables/footnotes/bilingual pairs, multi-clause/long docs, or high-stakes.
  - **Dynamic Escalation**: If Tier 0 or Tier 1 fails V1-V6 verification OR returns confidence
    below ``escalation_confidence_threshold``, automatically escalates to Tier 2 ``ProDocPlanner``
    on a fresh ``DocumentDiscourseState`` and re-verifies through ``BidirectionalVerifier`` +
    fail-closed ``HighStakesAbstentionGate``.
"""

from __future__ import annotations

import time
from typing import Any, Literal, Mapping

from pydantic import BaseModel, ConfigDict

from .clause_plan_v2 import ClausePlanV2, PlannerTierName
from .discourse import DocumentDiscourseState
from .ledger import SourceLedger, extract_source_ledger
from .planners.deterministic import DeterministicFastPlanner
from .planners.edge_r30m17 import EdgeR30M17Planner
from .planners.pro_doc import ProDocPlanner
from .planners.protocol import PlannerBackend
from .source_doc import SourceDocument
from .verifier import (
    HIGH_STAKES_DOMAINS,
    BidirectionalVerifier,
    GateDecision,
    HighStakesAbstentionGate,
    VerificationReport,
)


class RoutingDecision(BaseModel):
    """Audit trace of which planner tier handled the document and any escalation path."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    selected_tier: PlannerTierName
    initial_tier: PlannerTierName
    escalated_from: Literal["tier0_deterministic", "tier1_edge_r30m17"] | None = None
    escalation_reasons: tuple[str, ...] = ()
    latency_ms: float


class TranslationResult(BaseModel):
    """Complete end-to-end Pillar B translation bundle."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    document: SourceDocument
    ledger: SourceLedger
    plan: ClausePlanV2
    verification: VerificationReport
    gate: GateDecision
    routing: RoutingDecision


class TwoTierRouter:
    """Two-Tier Router + BidirectionalVerifier + Fail-Closed HighStakesAbstentionGate."""

    def __init__(
        self,
        *,
        tier0_planner: PlannerBackend | None = None,
        tier1_planner: PlannerBackend | None = None,
        tier2_planner: PlannerBackend | None = None,
        verifier: BidirectionalVerifier | None = None,
        gate: HighStakesAbstentionGate | None = None,
        escalation_confidence_threshold: float = 0.80,
        fast_path_max_chars: int = 32,
        edge_max_chars: int = 280,
        edge_max_clauses: int = 4,
    ) -> None:
        self._tier0: PlannerBackend = tier0_planner or DeterministicFastPlanner()
        self._tier1: PlannerBackend = tier1_planner or EdgeR30M17Planner()
        self._tier2: PlannerBackend = tier2_planner or ProDocPlanner()
        self._verifier = verifier or BidirectionalVerifier()
        self._gate = gate or HighStakesAbstentionGate()
        self._escalation_threshold = escalation_confidence_threshold
        self._fast_path_max_chars = fast_path_max_chars
        self._edge_max_chars = edge_max_chars
        self._edge_max_clauses = edge_max_clauses

    def select_initial_tier(
        self,
        doc: SourceDocument,
        ledger: SourceLedger,
    ) -> PlannerTierName:
        """Deterministically choose initial planner tier from document & SourceLedger complexity."""
        has_rich_structure = any(
            b.kind in ("table", "footnote", "heading") or b.bilingual_pair_block_id is not None
            for b in doc.blocks
        )
        is_high_stakes = doc.domain in HIGH_STAKES_DOMAINS or ledger.is_high_stakes
        has_disputes = any(c.has_dispute for c in ledger.clauses) or bool(ledger.bilingual_discrepancies)

        if (
            doc.source_format in ("pdf", "docx", "html")
            or doc.domain == "news"
            or is_high_stakes
            or has_rich_structure
            or has_disputes
            or len(ledger.clauses) > self._edge_max_clauses
            or len(doc.canonical_text) > self._edge_max_chars
        ):
            return "tier2_pro_doc"

        if (
            doc.source_format in ("txt", "asr")
            and doc.domain == "general"
            and len(ledger.clauses) == 1
            and len(doc.canonical_text) <= self._fast_path_max_chars
            and not ledger.clauses[0].has_unless_clause
            and not ledger.clauses[0].directional_events
        ):
            return "tier0_deterministic"

        return "tier1_edge_r30m17"

    def _planner_for(self, tier: PlannerTierName) -> PlannerBackend:
        if tier == "tier0_deterministic":
            return self._tier0
        if tier == "tier1_edge_r30m17":
            return self._tier1
        return self._tier2

    def translate(
        self,
        doc: SourceDocument,
        *,
        meaning_graph: Mapping[str, Any] | None = None,
        force_tier: PlannerTierName | None = None,
    ) -> TranslationResult:
        """Run full Pillar B pipeline: SourceLedger -> Router -> Plan -> V1-V6 Verifier -> Gate."""
        t0 = time.perf_counter()
        ledger = extract_source_ledger(doc, meaning_graph=meaning_graph)
        initial_tier = force_tier or self.select_initial_tier(doc, ledger)

        discourse = DocumentDiscourseState()
        plan = self._planner_for(initial_tier).plan(doc, ledger, discourse)
        report = self._verifier.verify(doc, ledger, plan)

        selected_tier: PlannerTierName = initial_tier
        escalated_from: Literal["tier0_deterministic", "tier1_edge_r30m17"] | None = None
        escalation_reasons: list[str] = []

        # Escalate to Tier 2 OpenDeaf-Pro if Tier 0/1 failed verification or has low confidence
        if initial_tier != "tier2_pro_doc" and force_tier is None:
            if not report.passed:
                escalation_reasons.append(
                    f"verification_failed:{','.join(sorted({v.code for v in report.violations}))}"
                )
            if plan.overall_confidence < self._escalation_threshold:
                escalation_reasons.append(
                    f"low_confidence:{plan.overall_confidence:.3f}<{self._escalation_threshold:.3f}"
                )
            if any(c.has_ambiguous_pronoun for c in plan.clauses):
                escalation_reasons.append("ambiguous_pronoun")

            if escalation_reasons:
                escalated_from = initial_tier
                selected_tier = "tier2_pro_doc"
                pro_discourse = DocumentDiscourseState()
                plan = self._tier2.plan(doc, ledger, pro_discourse)
                report = self._verifier.verify(doc, ledger, plan)

        gate_decision = self._gate.evaluate(doc, ledger, plan, report)
        latency_ms = (time.perf_counter() - t0) * 1000.0

        routing = RoutingDecision(
            selected_tier=selected_tier,
            initial_tier=initial_tier,
            escalated_from=escalated_from,
            escalation_reasons=tuple(escalation_reasons),
            latency_ms=round(latency_ms, 3),
        )
        return TranslationResult(
            document=doc,
            ledger=ledger,
            plan=plan,
            verification=report,
            gate=gate_decision,
            routing=routing,
        )


__all__ = [
    "RoutingDecision",
    "TranslationResult",
    "TwoTierRouter",
]
