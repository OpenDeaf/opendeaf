# SPDX-License-Identifier: Apache-2.0
"""Tier 1 OpenDeaf-Edge (Qwen3.5-4B r30m17) Planner Adapter.

Targets low-latency everyday Cantonese/English short utterances (on-device MLX or
local OpenAI-compatible runtime). Supports an injectable ``model_fn`` for clean
offline deterministic testing and builds structured ``/no_think`` prompts grounded
in ``SourceLedger`` constraints.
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

EdgeModelCallable = Callable[[str, SourceDocument, SourceLedger, DocumentDiscourseState], ClausePlanV2 | dict[str, Any]]


def build_edge_r30m17_prompt(
    doc: SourceDocument,
    ledger: SourceLedger,
    discourse: DocumentDiscourseState,
) -> str:
    """Build a compact /no_think prompt anchoring OpenDeaf-Edge 4B to SourceLedger invariants."""
    payload = {
        "mode": "/no_think",
        "model_family": "OpenDeaf-Edge-r30m17-4B",
        "sign_language": "hksl",
        "doc_id": doc.doc_id,
        "source_sha256": doc.sha256,
        "loci_anchors": discourse.export_loci_anchors(),
        "clauses": [
            {
                "clause_id": c.clause_id,
                "span": [c.span.lo, c.span.hi],
                "text": c.text,
                "status": c.status,
                "quantities": [
                    {
                        "id": q.obligation_id,
                        "kind": q.kind,
                        "value": str(q.value) if q.value is not None else None,
                        "unit": q.unit_canonical,
                        "inequality": q.inequality,
                        "literal_id": q.literal_id,
                    }
                    for q in c.quantities
                ],
            }
            for c in ledger.clauses
        ],
    }
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))


class EdgeR30M17Planner:
    """Tier 1 OpenDeaf-Edge r30m17 (4B) planner adapter."""

    def __init__(
        self,
        *,
        model_fn: EdgeModelCallable | None = None,
        endpoint_url: str | None = None,
        model_name: str = "opendeaf-edge-qwen3.5-4b-r30m17",
        default_confidence: float = 0.90,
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
        return "tier1_edge_r30m17"

    def plan(
        self,
        doc: SourceDocument,
        ledger: SourceLedger,
        discourse: DocumentDiscourseState,
    ) -> ClausePlanV2:
        prompt = build_edge_r30m17_prompt(doc, ledger, discourse)
        self.last_prompt = prompt

        if self._model_fn is not None:
            raw = self._model_fn(prompt, doc, ledger, discourse)
            if isinstance(raw, ClausePlanV2):
                return raw.model_copy(update={"planner_tier": "tier1_edge_r30m17"})
            if isinstance(raw, dict):
                raw_copy = dict(raw)
                raw_copy["planner_tier"] = "tier1_edge_r30m17"
                return ClausePlanV2.model_validate(raw_copy)
            raise PlannerError(f"EdgeR30M17Planner model_fn returned unsupported type {type(raw)!r}")

        if self._endpoint_url is not None:
            return self._invoke_http_endpoint(prompt)

        # Clean offline local adapter path backed by verified deterministic scaffolding
        base_plan = self._fallback.plan(doc, ledger, discourse)
        conf = min(base_plan.overall_confidence, self._default_confidence)
        return base_plan.model_copy(
            update={
                "planner_tier": "tier1_edge_r30m17",
                "overall_confidence": conf,
            }
        )

    def _invoke_http_endpoint(self, prompt: str) -> ClausePlanV2:
        try:
            import httpx
        except ImportError as exc:
            raise PlannerError("httpx is required for live EdgeR30M17Planner HTTP calls") from exc
        resp = httpx.post(
            self._endpoint_url,  # type: ignore[arg-type]
            json={"model": self._model_name, "prompt": prompt},
            timeout=15.0,
        )
        resp.raise_for_status()
        data = resp.json()
        data["planner_tier"] = "tier1_edge_r30m17"
        return ClausePlanV2.model_validate(data)


__all__ = [
    "EdgeModelCallable",
    "EdgeR30M17Planner",
    "build_edge_r30m17_prompt",
]
