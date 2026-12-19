# SPDX-License-Identifier: Apache-2.0
"""Document-level HKSL Spatial Discourse State (8-Slot 3D Geometry & Zero-Collision Registry).

Implements:
  - Unified 8-slot 3D signing space (``SIGNER``, ``ADDRESSEE``, ``L1``/``LOC_L``,
    ``R1``/``LOC_R``, ``L2``/``LOC_FL``, ``R2``/``LOC_FR``, ``CENTER``, ``TOP``) with
    verified pairwise Euclidean separation >= 0.20 m (minimum 0.2366 m >= 0.232 m).
  - Cross-sentence entity registry with alias linking.
  - Epoch resets on ``heading_level <= 2``, topic shifts, and table transitions
    (emitting ``discontinuity_before=True``).
  - Conservative pronoun binding (ambiguous 3P pronouns remain unresolved and pin
    their candidate entities so they cannot be evicted).
  - Zero silent 5th-entity collision: LRU unpinned eviction atomically updates BOTH
    ``entity_to_slot`` and ``slot_to_entity`` maps and emits an explicit
    ``LocusTransition(kind="evict_and_reestablish", anchor_gloss="IX_<slot>")``.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Literal, Sequence
import unicodedata

from pydantic import BaseModel, ConfigDict

from .source_doc import CodePointSpan, SourceBlock

LocusSlot8 = Literal["SIGNER", "ADDRESSEE", "L1", "R1", "L2", "R2", "CENTER", "TOP"]

THIRD_PERSON_SLOTS: tuple[LocusSlot8, ...] = ("L1", "R1", "L2", "R2")

MIN_REQUIRED_SEPARATION_M: float = 0.20

# Signer-centric right-handed 3D signing-space coordinates (meters, relative to chest origin).
# Pairwise Euclidean minimum across all 28 pairs is dist(L1, L2) = dist(R1, R2) = 0.23664 m >= 0.232 m.
LOCUS_COORDS_3D: dict[LocusSlot8, tuple[float, float, float]] = {
    "SIGNER": (0.00, 0.00, 0.05),
    "CENTER": (0.00, 0.04, 0.30),
    "ADDRESSEE": (0.00, 0.06, 0.56),
    "L1": (-0.24, 0.04, 0.32),
    "R1": (0.24, 0.04, 0.32),
    "L2": (-0.44, 0.08, 0.44),
    "R2": (0.44, 0.08, 0.44),
    "TOP": (0.00, 0.30, 0.32),
}

LOCUS_ALIASES: dict[str, LocusSlot8] = {
    "SIGNER": "SIGNER",
    "ADDRESSEE": "ADDRESSEE",
    "L1": "L1",
    "LOC_L": "L1",
    "R1": "R1",
    "LOC_R": "R1",
    "L2": "L2",
    "LOC_FL": "L2",
    "LOC_FAR_L": "L2",
    "R2": "R2",
    "LOC_FR": "R2",
    "LOC_FAR_R": "R2",
    "CENTER": "CENTER",
    "TOP": "TOP",
}

LEGACY_LOCUS_NAMES: dict[LocusSlot8, str] = {
    "SIGNER": "SIGNER",
    "ADDRESSEE": "ADDRESSEE",
    "L1": "LOC_L",
    "R1": "LOC_R",
    "L2": "LOC_FL",
    "R2": "LOC_FR",
    "CENTER": "CENTER",
    "TOP": "TOP",
}

FIRST_PERSON_PRONOUNS: frozenset[str] = frozenset({"我", "我哋", "我們", "我们", "i", "we", "me", "us"})
SECOND_PERSON_PRONOUNS: frozenset[str] = frozenset({"你", "你哋", "你們", "你们", "您", "you"})
THIRD_PERSON_PRONOUNS: frozenset[str] = frozenset({
    "佢", "佢哋", "他", "她", "它", "牠", "他們", "她們", "他们", "她们", "he", "she", "they", "him", "her", "them",
})

# Built-in Hong Kong bilingual/civic entity alias equivalence classes
_BUILTIN_ALIAS_GROUPS: tuple[tuple[str, ...], ...] = (
    ("醫管局", "醫院管理局", "Hospital Authority", "HA"),
    ("政府", "特區政府", "香港特區政府", "香港特別行政區政府", "Government", "HKSAR Government"),
    ("特首", "行政長官", "Chief Executive"),
    ("立法會", "LegCo", "Legislative Council"),
    ("天文台", "香港天文台", "HKO", "Hong Kong Observatory"),
    ("港鐵", "港鐵公司", "MTR"),
    ("衞生署", "衛生署", "Department of Health"),
    ("警務處", "警方", "警察", "Hong Kong Police"),
)


def _norm_entity_key(name: str) -> str:
    return unicodedata.normalize("NFKC", name).strip().casefold()


_BUILTIN_CANONICAL_LOOKUP: dict[str, str] = {}
for _group in _BUILTIN_ALIAS_GROUPS:
    _canon = _group[0]
    for _alias in _group:
        _BUILTIN_CANONICAL_LOOKUP[_norm_entity_key(_alias)] = _canon


def normalize_locus_slot(slot: str) -> LocusSlot8:
    key = slot.strip().upper()
    if key not in LOCUS_ALIASES:
        raise ValueError(f"Unknown 8-slot locus name: {slot!r}")
    return LOCUS_ALIASES[key]


def to_legacy_locus_name(slot: LocusSlot8) -> str:
    return LEGACY_LOCUS_NAMES[slot]


def locus_distance_m(a: LocusSlot8, b: LocusSlot8) -> float:
    ax, ay, az = LOCUS_COORDS_3D[a]
    bx, by, bz = LOCUS_COORDS_3D[b]
    return math.sqrt((ax - bx) ** 2 + (ay - by) ** 2 + (az - bz) ** 2)


def min_pairwise_locus_separation_m() -> float:
    slots = list(LOCUS_COORDS_3D.keys())
    min_d = float("inf")
    for i in range(len(slots)):
        for j in range(i + 1, len(slots)):
            d = locus_distance_m(slots[i], slots[j])
            if d < min_d:
                min_d = d
    return min_d


class EntityRecord(BaseModel):
    """Immutable snapshot of a tracked discourse entity and its spatial slot."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    entity_id: str
    canonical_name: str
    aliases: tuple[str, ...] = ()
    slot: LocusSlot8
    epoch_id: int
    last_used_seq: int
    pinned: bool = False
    first_mention_span: CodePointSpan | None = None


class LocusTransition(BaseModel):
    """Explicit auditable spatial state transition (establish, evict+reestablish, epoch reset)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal["establish", "evict_and_reestablish", "epoch_reset", "pin_ambiguous"]
    epoch_id: int
    slot: LocusSlot8 | None = None
    new_entity_id: str | None = None
    new_entity_name: str | None = None
    evicted_entity_id: str | None = None
    evicted_entity_name: str | None = None
    anchor_gloss: str | None = None
    reason: str = ""


class PronounResolution(BaseModel):
    """Result of conservative pronoun resolution against DocumentDiscourseState."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    pronoun: str
    resolved: bool
    ambiguous: bool = False
    slot: LocusSlot8 | None = None
    entity_id: str | None = None
    candidate_entity_ids: tuple[str, ...] = ()


@dataclass
class _MutableEntity:
    entity_id: str
    canonical_name: str
    aliases: set[str]
    slot: LocusSlot8
    epoch_id: int
    last_used_seq: int
    pinned: bool = False
    first_mention_span: CodePointSpan | None = None

    def snapshot(self) -> EntityRecord:
        return EntityRecord(
            entity_id=self.entity_id,
            canonical_name=self.canonical_name,
            aliases=tuple(sorted(self.aliases)),
            slot=self.slot,
            epoch_id=self.epoch_id,
            last_used_seq=self.last_used_seq,
            pinned=self.pinned,
            first_mention_span=self.first_mention_span,
        )


class DocumentDiscourseState:
    """Cross-sentence spatial discourse state manager with strict 3P injectivity."""

    def __init__(self) -> None:
        self._epoch_id: int = 0
        self._seq: int = 0
        self._entity_counter: int = 0
        self._discontinuity_pending: bool = False

        # Active epoch bijective maps for third-person slots (L1, R1, L2, R2)
        self._entity_to_slot: dict[str, LocusSlot8] = {}
        self._slot_to_entity: dict[LocusSlot8, str] = {}
        self._entities: dict[str, _MutableEntity] = {}
        self._alias_to_entity_id: dict[str, str] = {}
        self._history: list[LocusTransition] = []

    @property
    def epoch_id(self) -> int:
        return self._epoch_id

    @property
    def transition_history(self) -> tuple[LocusTransition, ...]:
        return tuple(self._history)

    @property
    def entity_to_slot(self) -> dict[str, LocusSlot8]:
        return dict(self._entity_to_slot)

    @property
    def slot_to_entity(self) -> dict[LocusSlot8, str]:
        return dict(self._slot_to_entity)

    def active_entities(self) -> tuple[EntityRecord, ...]:
        return tuple(
            self._entities[eid].snapshot()
            for eid in self._entity_to_slot
            if eid in self._entities
        )

    def consume_discontinuity(self) -> bool:
        val = self._discontinuity_pending
        self._discontinuity_pending = False
        return val

    def verify_bijection(self) -> None:
        """Assert strict 1-to-1 bijection between active 3P entities and spatial slots."""
        if len(self._entity_to_slot) != len(self._slot_to_entity):
            raise AssertionError(
                f"Spatial map cardinality mismatch: entity_to_slot={self._entity_to_slot} "
                f"vs slot_to_entity={self._slot_to_entity}"
            )
        for eid, slot in self._entity_to_slot.items():
            if self._slot_to_entity.get(slot) != eid:
                raise AssertionError(
                    f"Bijection broken: entity {eid!r} -> {slot!r}, "
                    f"but slot {slot!r} -> {self._slot_to_entity.get(slot)!r}"
                )

    def advance_epoch(self, *, reason: str) -> LocusTransition:
        """Reset 3P spatial loci for a new discourse epoch and arm discontinuity_before=True."""
        self._epoch_id += 1
        self._entity_to_slot.clear()
        self._slot_to_entity.clear()
        self._alias_to_entity_id.clear()
        self._discontinuity_pending = True
        tr = LocusTransition(
            kind="epoch_reset",
            epoch_id=self._epoch_id,
            reason=reason,
        )
        self._history.append(tr)
        self.verify_bijection()
        return tr

    def on_block_transition(
        self,
        block: SourceBlock,
        prev_block: SourceBlock | None = None,
        *,
        topic_shift: bool = False,
    ) -> tuple[bool, LocusTransition | None]:
        """Trigger an epoch reset on heading_level <= 2, topic shift, or table boundary."""
        reason: str | None = None
        if block.kind == "heading" and block.heading_level is not None and block.heading_level <= 2:
            if prev_block is not None:
                reason = f"heading_level_{block.heading_level}"
        elif topic_shift:
            reason = "topic_shift"
        elif prev_block is not None and (block.kind == "table" or prev_block.kind == "table") and block.kind != prev_block.kind:
            reason = f"table_transition_{prev_block.kind}_to_{block.kind}"

        if reason is not None:
            tr = self.advance_epoch(reason=reason)
            return True, tr
        return False, None

    def link_alias(self, entity_id_or_name: str, alias: str) -> EntityRecord:
        """Register an additional surface alias for an active entity in the current epoch."""
        clean_alias = alias.strip()
        if not clean_alias:
            raise ValueError("Alias cannot be empty")
        eid = self._resolve_existing_entity_id(entity_id_or_name)
        if eid is None or eid not in self._entity_to_slot:
            raise KeyError(f"Active entity not found in epoch {self._epoch_id}: {entity_id_or_name!r}")
        ent = self._entities[eid]
        ent.aliases.add(clean_alias)
        self._alias_to_entity_id[_norm_entity_key(clean_alias)] = eid
        return ent.snapshot()

    def _resolve_existing_entity_id(self, name_or_id: str) -> str | None:
        if name_or_id in self._entity_to_slot:
            return name_or_id
        key = _norm_entity_key(name_or_id)
        if key in self._alias_to_entity_id:
            eid = self._alias_to_entity_id[key]
            if eid in self._entity_to_slot:
                return eid
        builtin = _BUILTIN_CANONICAL_LOOKUP.get(key)
        if builtin is not None:
            bkey = _norm_entity_key(builtin)
            if bkey in self._alias_to_entity_id:
                eid = self._alias_to_entity_id[bkey]
                if eid in self._entity_to_slot:
                    return eid
        return None

    def bind_entity(
        self,
        name: str,
        *,
        aliases: Sequence[str] = (),
        span: CodePointSpan | None = None,
        pinned: bool = False,
        preferred_slot: LocusSlot8 | None = None,
    ) -> tuple[EntityRecord, LocusTransition | None]:
        """Bind a referent to a spatial locus with zero silent 5th-entity collision."""
        clean = name.strip()
        if not clean:
            raise ValueError("Entity name must be non-empty")
        norm_key = _norm_entity_key(clean)
        self._seq += 1

        # 1P / 2P deictic slots
        if norm_key in FIRST_PERSON_PRONOUNS:
            return (
                EntityRecord(
                    entity_id="ent_signer",
                    canonical_name=clean,
                    aliases=(clean,),
                    slot="SIGNER",
                    epoch_id=self._epoch_id,
                    last_used_seq=self._seq,
                    pinned=True,
                    first_mention_span=span,
                ),
                None,
            )
        if norm_key in SECOND_PERSON_PRONOUNS:
            return (
                EntityRecord(
                    entity_id="ent_addressee",
                    canonical_name=clean,
                    aliases=(clean,),
                    slot="ADDRESSEE",
                    epoch_id=self._epoch_id,
                    last_used_seq=self._seq,
                    pinned=True,
                    first_mention_span=span,
                ),
                None,
            )

        # Existing active entity in current epoch (direct or alias match)
        existing_eid = self._resolve_existing_entity_id(clean)
        if existing_eid is not None:
            ent = self._entities[existing_eid]
            ent.last_used_seq = self._seq
            ent.aliases.add(clean)
            self._alias_to_entity_id[norm_key] = existing_eid
            for al in aliases:
                if al.strip():
                    ent.aliases.add(al.strip())
                    self._alias_to_entity_id[_norm_entity_key(al)] = existing_eid
            if pinned:
                ent.pinned = True
            return ent.snapshot(), None

        # Canonicalize known HK aliases
        canonical = _BUILTIN_CANONICAL_LOOKUP.get(norm_key, clean)
        all_aliases = {clean, canonical, *(a.strip() for a in aliases if a.strip())}

        # Fixed non-3P slot (e.g. CENTER / TOP) if explicitly requested
        if preferred_slot in ("CENTER", "TOP"):
            self._entity_counter += 1
            eid = f"ent_{self._entity_counter}"
            ent = _MutableEntity(
                entity_id=eid,
                canonical_name=canonical,
                aliases=all_aliases,
                slot=preferred_slot,
                epoch_id=self._epoch_id,
                last_used_seq=self._seq,
                pinned=pinned,
                first_mention_span=span,
            )
            self._entities[eid] = ent
            tr = LocusTransition(
                kind="establish",
                epoch_id=self._epoch_id,
                slot=preferred_slot,
                new_entity_id=eid,
                new_entity_name=canonical,
                anchor_gloss=f"IX_{preferred_slot}",
                reason="explicit_fixed_slot",
            )
            self._history.append(tr)
            return ent.snapshot(), tr

        # Allocate free 3P slot (L1, R1, L2, R2)
        chosen_slot: LocusSlot8 | None = None
        if preferred_slot in THIRD_PERSON_SLOTS and preferred_slot not in self._slot_to_entity:
            chosen_slot = preferred_slot
        else:
            for s in THIRD_PERSON_SLOTS:
                if s not in self._slot_to_entity:
                    chosen_slot = s
                    break

        evicted_eid: str | None = None
        evicted_name: str | None = None

        if chosen_slot is None:
            # All 4 third-person slots are occupied -> LRU unpinned eviction (NEVER silent collision!)
            unpinned_candidates = [
                (self._entities[eid].last_used_seq, slot, eid)
                for slot, eid in self._slot_to_entity.items()
                if not self._entities[eid].pinned
            ]
            if not unpinned_candidates:
                # All 4 slots are pinned (e.g. unresolved ambiguity); force clean epoch reset
                self.advance_epoch(reason="all_3p_slots_pinned")
                chosen_slot = THIRD_PERSON_SLOTS[0]
            else:
                unpinned_candidates.sort(key=lambda item: item[0])
                _, chosen_slot, evicted_eid = unpinned_candidates[0]
                evicted_ent = self._entities[evicted_eid]
                evicted_name = evicted_ent.canonical_name
                # Atomically remove evicted entity from BOTH maps and alias table
                del self._entity_to_slot[evicted_eid]
                del self._slot_to_entity[chosen_slot]
                for al_key in [k for k, v in self._alias_to_entity_id.items() if v == evicted_eid]:
                    del self._alias_to_entity_id[al_key]

        self._entity_counter += 1
        new_eid = f"ent_{self._entity_counter}"
        new_ent = _MutableEntity(
            entity_id=new_eid,
            canonical_name=canonical,
            aliases=all_aliases,
            slot=chosen_slot,
            epoch_id=self._epoch_id,
            last_used_seq=self._seq,
            pinned=pinned,
            first_mention_span=span,
        )
        self._entities[new_eid] = new_ent
        self._entity_to_slot[new_eid] = chosen_slot
        self._slot_to_entity[chosen_slot] = new_eid
        for al in all_aliases:
            self._alias_to_entity_id[_norm_entity_key(al)] = new_eid
        self.verify_bijection()

        if evicted_eid is not None:
            tr = LocusTransition(
                kind="evict_and_reestablish",
                epoch_id=self._epoch_id,
                slot=chosen_slot,
                new_entity_id=new_eid,
                new_entity_name=canonical,
                evicted_entity_id=evicted_eid,
                evicted_entity_name=evicted_name,
                anchor_gloss=f"IX_{chosen_slot}",
                reason="lru_unpinned_eviction",
            )
        else:
            tr = LocusTransition(
                kind="establish",
                epoch_id=self._epoch_id,
                slot=chosen_slot,
                new_entity_id=new_eid,
                new_entity_name=canonical,
                anchor_gloss=f"IX_{chosen_slot}",
                reason="fresh_3p_allocation",
            )
        self._history.append(tr)
        return new_ent.snapshot(), tr

    def resolve_pronoun(self, pronoun: str) -> PronounResolution:
        """Conservative pronoun binding: ambiguous 3P stays unresolved and pins candidates."""
        clean = pronoun.strip()
        key = _norm_entity_key(clean)
        if key in FIRST_PERSON_PRONOUNS:
            return PronounResolution(pronoun=clean, resolved=True, slot="SIGNER", entity_id="ent_signer")
        if key in SECOND_PERSON_PRONOUNS:
            return PronounResolution(pronoun=clean, resolved=True, slot="ADDRESSEE", entity_id="ent_addressee")
        if key not in THIRD_PERSON_PRONOUNS:
            raise ValueError(f"Unrecognized pronoun: {pronoun!r}")

        active_3p = [self._entities[eid] for eid in self._entity_to_slot]
        if len(active_3p) == 1:
            target = active_3p[0]
            self._seq += 1
            target.last_used_seq = self._seq
            return PronounResolution(
                pronoun=clean,
                resolved=True,
                ambiguous=False,
                slot=target.slot,
                entity_id=target.entity_id,
                candidate_entity_ids=(target.entity_id,),
            )

        # Zero or >=2 active 3P candidates -> conservative unresolved + pin candidates!
        cand_ids = tuple(ent.entity_id for ent in active_3p)
        for ent in active_3p:
            ent.pinned = True
        if active_3p:
            self._history.append(
                LocusTransition(
                    kind="pin_ambiguous",
                    epoch_id=self._epoch_id,
                    reason=f"ambiguous_3p_pronoun:{clean}:candidates={','.join(cand_ids)}",
                )
            )
        return PronounResolution(
            pronoun=clean,
            resolved=False,
            ambiguous=True,
            slot=None,
            entity_id=None,
            candidate_entity_ids=cand_ids,
        )

    def get_entity(self, entity_id_or_name: str) -> EntityRecord | None:
        eid = self._resolve_existing_entity_id(entity_id_or_name)
        if eid is None:
            return None
        return self._entities[eid].snapshot()

    def export_loci_anchors(self) -> dict[str, str | None]:
        """Export active 3P spatial anchors using canonical 8-slot names + legacy aliases."""
        out: dict[str, str | None] = {}
        for slot in THIRD_PERSON_SLOTS:
            eid = self._slot_to_entity.get(slot)
            name = self._entities[eid].canonical_name if eid is not None else None
            out[slot] = name
            out[LEGACY_LOCUS_NAMES[slot]] = name
        return out


__all__ = [
    "DocumentDiscourseState",
    "EntityRecord",
    "FIRST_PERSON_PRONOUNS",
    "LEGACY_LOCUS_NAMES",
    "LOCUS_ALIASES",
    "LOCUS_COORDS_3D",
    "LocusSlot8",
    "LocusTransition",
    "MIN_REQUIRED_SEPARATION_M",
    "PronounResolution",
    "SECOND_PERSON_PRONOUNS",
    "THIRD_PERSON_PRONOUNS",
    "THIRD_PERSON_SLOTS",
    "locus_distance_m",
    "min_pairwise_locus_separation_m",
    "normalize_locus_slot",
    "to_legacy_locus_name",
]
