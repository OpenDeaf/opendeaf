# SPDX-License-Identifier: Apache-2.0
"""Planner protocol and shared errors for Pillar B Two-Tier routing."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from ..clause_plan_v2 import ClausePlanV2, PlannerTierName
from ..discourse import DocumentDiscourseState
from ..ledger import SourceLedger
from ..source_doc import SourceDocument


class PlannerError(RuntimeError):
    """Raised when a planner backend fails to produce a valid ClausePlanV2."""


@runtime_checkable
class PlannerBackend(Protocol):
    """Common protocol for Tier 0 (Deterministic), Tier 1 (Edge r30m17), and Tier 2 (Pro Doc)."""

    @property
    def tier_name(self) -> PlannerTierName: ...

    def plan(
        self,
        doc: SourceDocument,
        ledger: SourceLedger,
        discourse: DocumentDiscourseState,
    ) -> ClausePlanV2: ...


__all__ = [
    "PlannerBackend",
    "PlannerError",
]
