# SPDX-License-Identifier: Apache-2.0
"""Tier 2 OpenDeaf-Pro (Qwen3.5-35B-A3B MoE 262K ctx) Multi-Clause & PDF Planner.

Handles long documents, PDFs, DOCX tables/footnotes, news articles, civic/medical/legal
high-stakes discourse, and escalated low-confidence or verifier-rejected Tier 1 turns.
"""

from __future__ import annotations

import json
from typing import Any, Callable

from ..clause_plan_v2 import ClausePlanV2, PlannerTierName
from ..discourse import DocumentDiscourseState
from ..ledger import SourceLedger
from ..source_doc import SourceDocument
from .deterministic import DeterministicFastPlanner
from .protocol import PlannerError

ProModelCallable = Callable[[str, SourceDocument, SourceLedger, DocumentDiscourseState], ClausePlanV2 | dict[str, Any]]


def build_pro_doc_prompt(
    doc: SourceDocument,
    ledger: SourceLedger,
    discourse: DocumentDiscourseState,
) -> str:
    """Build structured ``/think`` document-level prompt for OpenDeaf-Pro 35B-A3B."""
    payload = {
        "mode": "/think",
        "model_family": "OpenDeaf-Pro-Qwen3.5-35B-A3B",
        "sign_language": "hksl",
        "doc_id": doc.doc_id,
        "source_format": doc.source_format,
        "domain": doc.domain,
        "source_sha256": doc.sha256,
        "is_high_stakes": ledger.is_high_stakes,
        "blocks": [
            {
                "block_id": b.block_id,
                "kind": b.kind,
                "heading_level": b.heading_level,
                "page": b.page,
                "bilingual_pair_block_id": b.bilingual_pair_block_id,
                "footnote_id": b.footnote_id,
                "footnote_refs": list(b.footnote_refs),
                "cell_count": len(b.cells),
            }
            for b in doc.blocks
        ],
        "clauses": [
            {
                "clause_id": c.clause_id,
                "block_id": c.block_id,
                "span": [c.span.lo, c.span.hi],
                "status": c.status,
                "relation_hint": c.relation_hint,
                "has_unless_clause": c.has_unless_clause,
                "double_negation_resolved": c.double_negation_resolved,
                "directional_events": [
                    {
                        "actor": ev.actor_surface,
                        "recipient": ev.recipient_surface,
                        "verb": ev.verb_surface,
                        "passive_inverted": ev.passive_inverted,
                    }
                    for ev in c.directional_events
                ],
                "quantities": [
                    {
                        "id": q.obligation_id,
                        "kind": q.kind,
                        "value": str(q.value) if q.value is not None else None,
                        "range_hi": str(q.range_hi) if q.range_hi is not None else None,
                        "unit": q.unit_canonical,
                        "inequality": q.inequality,
                        "literal_id": q.literal_id,
                    }
                    for q in c.quantities
                ],
            }
            for c in ledger.clauses
        ],
        "bilingual_discrepancies": [d.model_dump() for d in ledger.bilingual_discrepancies],
        "loci_anchors": discourse.export_loci_anchors(),
    }
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))


class ProDocPlanner:
    """Tier 2 OpenDeaf-Pro multi-clause / PDF / high-stakes planner."""

    def __init__(
        self,
        *,
        model_fn: ProModelCallable | None = None,
        endpoint_url: str | None = None,
        model_name: str = "opendeaf-pro-qwen3.5-35b-a3b",
        default_confidence: float = 0.95,
        fallback_planner: DeterministicFastPlanner | None = None,
    ) -> None:
        self._model_fn = model_fn
        self._endpoint_url = endpoint_url
        self._model_name = model_name
        self._default_confidence = default_confidence
        self._fallback = fallback_planner or DeterministicFastPlanner(base_confidence=default_confidence)
        self.last_prompt: str | None = None

    @property
    def tier_name(self) -> PlannerTierName:
        return "tier2_pro_doc"

    def plan(
        self,
        doc: SourceDocument,
        ledger: SourceLedger,
        discourse: DocumentDiscourseState,
    ) -> ClausePlanV2:
        prompt = build_pro_doc_prompt(doc, ledger, discourse)
        self.last_prompt = prompt

        if self._model_fn is not None:
            raw = self._model_fn(prompt, doc, ledger, discourse)
            if isinstance(raw, ClausePlanV2):
                return raw.model_copy(update={"planner_tier": "tier2_pro_doc"})
            if isinstance(raw, dict):
                raw_copy = dict(raw)
                raw_copy["planner_tier"] = "tier2_pro_doc"
                return ClausePlanV2.model_validate(raw_copy)
            raise PlannerError(f"ProDocPlanner model_fn returned unsupported type {type(raw)!r}")

        if self._endpoint_url is not None:
            return self._invoke_http_endpoint(prompt)

        base_plan = self._fallback.plan(doc, ledger, discourse)
        return base_plan.model_copy(
            update={
                "planner_tier": "tier2_pro_doc",
                "overall_confidence": min(base_plan.overall_confidence, self._default_confidence),
            }
        )

    def _invoke_http_endpoint(self, prompt: str) -> ClausePlanV2:
        try:
            import httpx
        except ImportError as exc:
            raise PlannerError("httpx is required for live ProDocPlanner HTTP calls") from exc
        resp = httpx.post(
            self._endpoint_url,  # type: ignore[arg-type]
            json={"model": self._model_name, "prompt": prompt},
            timeout=60.0,
        )
        resp.raise_for_status()
        data = resp.json()
        data["planner_tier"] = "tier2_pro_doc"
        return ClausePlanV2.model_validate(data)


__all__ = [
    "ProDocPlanner",
    "ProModelCallable",
    "build_pro_doc_prompt",
]
