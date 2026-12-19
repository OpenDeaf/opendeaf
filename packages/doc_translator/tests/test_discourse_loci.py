# SPDX-License-Identifier: Apache-2.0
"""Tests for DocumentDiscourseState: 8-slot 3D geometry, epoch resets, LRU eviction & pronoun pinning."""

from __future__ import annotations

from opendeaf_doc_translator import (
    LOCUS_COORDS_3D,
    MIN_REQUIRED_SEPARATION_M,
    CodePointSpan,
    DocumentDiscourseState,
    SourceBlock,
    locus_distance_m,
    min_pairwise_locus_separation_m,
    normalize_locus_slot,
    to_legacy_locus_name,
)


def test_unified_8_slot_geometry_separation_ge_0232m() -> None:
    expected_slots = {"SIGNER", "ADDRESSEE", "L1", "R1", "L2", "R2", "CENTER", "TOP"}
    assert set(LOCUS_COORDS_3D.keys()) == expected_slots

    # Alias normalization (LOC_L/LOC_R/LOC_FL/LOC_FR <-> L1/R1/L2/R2)
    assert normalize_locus_slot("LOC_L") == "L1"
    assert normalize_locus_slot("LOC_R") == "R1"
    assert normalize_locus_slot("LOC_FL") == "L2"
    assert normalize_locus_slot("LOC_FR") == "R2"
    assert to_legacy_locus_name("L1") == "LOC_L"
    assert to_legacy_locus_name("R2") == "LOC_FR"

    min_dist = min_pairwise_locus_separation_m()
    assert min_dist >= MIN_REQUIRED_SEPARATION_M
    assert min_dist >= 0.232, f"Expected min pairwise 3D separation >= 0.232 m, got {min_dist:.4f} m"

    slots = list(LOCUS_COORDS_3D.keys())
    for i in range(len(slots)):
        for j in range(i + 1, len(slots)):
            assert locus_distance_m(slots[i], slots[j]) >= 0.232


def test_zero_silent_5th_entity_collision_and_atomic_lru_eviction() -> None:
    state = DocumentDiscourseState()

    # Bind 4 distinct 3P entities -> fills L1, R1, L2, R2
    e1, t1 = state.bind_entity("醫生")
    e2, t2 = state.bind_entity("病人")
    e3, t3 = state.bind_entity("護士")
    e4, t4 = state.bind_entity("藥劑師")
    assert [e.slot for e in (e1, e2, e3, e4)] == ["L1", "R1", "L2", "R2"]
    assert all(t is not None and t.kind == "establish" for t in (t1, t2, t3, t4))
    state.verify_bijection()

    # Touch "醫生" (L1) so "病人" (R1) becomes the LRU unpinned candidate!
    e1_again, t_none = state.bind_entity("醫生")
    assert e1_again.entity_id == e1.entity_id and e1_again.slot == "L1"
    assert t_none is None

    # 5th entity arrives -> MUST evict LRU unpinned ("病人" on R1), atomically update BOTH maps,
    # and emit explicit evict_and_reestablish with IX_R1!
    e5, t5 = state.bind_entity("物理治療師")
    assert e5.slot == "R1"
    assert t5 is not None
    assert t5.kind == "evict_and_reestablish"
    assert t5.evicted_entity_id == e2.entity_id
    assert t5.evicted_entity_name == "病人"
    assert t5.new_entity_id == e5.entity_id
    assert t5.anchor_gloss == "IX_R1"

    # Both maps updated atomically: evicted entity gone, new entity mapped 1-to-1
    state.verify_bijection()
    assert e2.entity_id not in state.entity_to_slot
    assert state.entity_to_slot[e5.entity_id] == "R1"
    assert state.slot_to_entity["R1"] == e5.entity_id
    assert len(state.entity_to_slot) == 4


def test_ten_entities_across_five_sections_zero_collision_and_epoch_resets() -> None:
    state = DocumentDiscourseState()
    entities_by_section = [
        ("第一節", ["醫生", "病人", "護士", "藥劑師", "社工"]),  # 5 entities in section 1 -> triggers LRU eviction
        ("第二節", ["特首", "立法會"]),
        ("第三節", ["天文台", "市民"]),
        ("第四節", ["警方"]),
        ("第五節", ["醫管局", "醫院管理局"]),  # Alias pair -> MUST share one slot!
    ]

    prev_block: SourceBlock | None = None
    offset = 0
    epoch_resets = 0
    evictions = 0

    for sec_idx, (sec_title, names) in enumerate(entities_by_section, start=1):
        h_blk = SourceBlock(
            block_id=f"h_{sec_idx}",
            kind="heading",
            heading_level=2,
            span=CodePointSpan(lo=offset, hi=offset + len(sec_title)),
            text=sec_title,
        )
        offset += len(sec_title) + 1
        did_reset, tr_reset = state.on_block_transition(h_blk, prev_block)
        prev_block = h_blk
        if sec_idx > 1:
            assert did_reset is True
            assert tr_reset is not None and tr_reset.kind == "epoch_reset"
            assert state.consume_discontinuity() is True
            assert len(state.entity_to_slot) == 0
            epoch_resets += 1

        for name in names:
            _, tr = state.bind_entity(name)
            state.verify_bijection()
            if tr is not None and tr.kind == "evict_and_reestablish":
                evictions += 1
                assert tr.anchor_gloss == f"IX_{tr.slot}"

    assert epoch_resets == 4  # 5 sections -> 4 transitions
    assert state.epoch_id == 4
    assert evictions == 1
    # In section 5, "醫管局" and "醫院管理局" collapsed into 1 single entity via alias linking!
    assert len(state.active_entities()) == 1
    assert state.active_entities()[0].canonical_name == "醫管局"

    # Table transition MUST also trigger epoch reset with discontinuity_before=True
    p_blk = SourceBlock(block_id="p_t", kind="paragraph", span=CodePointSpan(lo=0, hi=2), text="前文")
    tbl_blk = SourceBlock(
        block_id="tbl_t",
        kind="table",
        span=CodePointSpan(lo=3, hi=5),
        text="表格",
        cells=(
            # minimal cell
            __import__("opendeaf_doc_translator").TableCell(
                row=0, col=0, text="表格", span=CodePointSpan(lo=3, hi=5), is_header=True
            ),
        ),
    )
    did_tbl_reset, _ = state.on_block_transition(tbl_blk, p_blk)
    assert did_tbl_reset is True
    assert state.consume_discontinuity() is True


def test_conservative_pronoun_binding_pins_ambiguous_candidates() -> None:
    state = DocumentDiscourseState()

    # 1P / 2P always unambiguous
    assert state.resolve_pronoun("我").slot == "SIGNER"
    assert state.resolve_pronoun("你").slot == "ADDRESSEE"

    # Single 3P entity -> unambiguous resolution
    e1, _ = state.bind_entity("醫生")
    r_single = state.resolve_pronoun("佢")
    assert r_single.resolved is True and r_single.ambiguous is False and r_single.slot == e1.slot

    # Introduce second 3P entity -> 3P pronoun becomes ambiguous, stays unresolved, and PINS both!
    e2, _ = state.bind_entity("病人")
    r_ambig = state.resolve_pronoun("佢")
    assert r_ambig.resolved is False
    assert r_ambig.ambiguous is True
    assert r_ambig.slot is None
    assert set(r_ambig.candidate_entity_ids) == {e1.entity_id, e2.entity_id}

    # Verify both candidates are pinned and CANNOT be evicted when 3 more entities arrive!
    assert state.get_entity("醫生").pinned is True  # type: ignore[union-attr]
    assert state.get_entity("病人").pinned is True  # type: ignore[union-attr]

    e3, _ = state.bind_entity("護士")
    e4, _ = state.bind_entity("藥劑師")
    e5, t5 = state.bind_entity("社工")
    assert t5 is not None and t5.kind == "evict_and_reestablish"
    # Evicted MUST be unpinned e3 ("護士"), NEVER pinned e1/e2!
    assert t5.evicted_entity_id == e3.entity_id
    assert state.get_entity("醫生") is not None
    assert state.get_entity("病人") is not None
    state.verify_bijection()
