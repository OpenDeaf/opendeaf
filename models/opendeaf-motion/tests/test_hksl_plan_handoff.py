from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from opendeaf_bridge.motion_v3_runtime import MotionV3Runtime
from opendeaf_bridge.planning import build_clause_plans
from opendeaf_motion.clause_compiler import compile_hksl_utterance
from opendeaf_motion.discourse_grammar import ClauseSpatialDirective
from opendeaf_motion.inference import OpenDeafMotionEngine
from opendeaf_motion.lexicon_bank import HKSLLexiconBank
from opendeaf_motion.vae import MotionVAEConfig


def make_engine(words=("我", "你", "食", "飯", "幫")):
    bank = HKSLLexiconBank(
        {word: [{"clip_id": word, "source_dataset": "fixture"}] for word in words},
        {word: torch.zeros(5, 3) for word in words}, latent_dim=3,
    )
    vae = SimpleNamespace(config=MotionVAEConfig())
    cfm = SimpleNamespace(config=SimpleNamespace(mode="euclidean_fk"))
    engine = OpenDeafMotionEngine(vae, cfm, None, torch.device("cpu"), torch.float32, lexicon_bank=bank)
    engine._conditioning = lambda *args, **kwargs: torch.zeros(1, 1, 3)
    def draw(cond, n, horizon, *, kv_cache, **kwargs):
        rotations = torch.tensor([1., 0., 0., 0., 1., 0.]).repeat(1, n, 55, 1)
        return SimpleNamespace(latents=None, root_xyz=torch.zeros(1, n, 3),
                               rot6d=rotations, face_weights=torch.zeros(1, n, 52)), kv_cache
    cfm.sample_chunk_cached = draw
    return engine, bank


def test_render_and_receipt_share_the_exact_full_source_schedule(monkeypatch):
    engine, bank = make_engine()
    text = "我食，你食。"
    plan = build_clause_plans(text, sign_language="hksl")
    count = []
    make_schedule = bank.plan_utterance_anchors
    def record(source, **kwargs):
        count.append(source)
        return make_schedule(source, fluent_trim=False, window_max_frames=5, **kwargs)
    monkeypatch.setattr(bank, "plan_utterance_anchors", record)
    runtime = MotionV3Runtime()
    monkeypatch.setattr(runtime, "_require_engine", lambda: (engine, {}))
    stream = runtime._prepare_stream_synthesis(text, plan, 3, 6, {})
    schedule = stream.anchor_schedule
    chunks = list(stream.motion)
    receipt = runtime.build_civic_receipt(text, anchor_schedule=schedule)
    assert count == [text]
    assert schedule.total_frames == sum(map(len, chunks)) == 20
    assert [len(c) for c in chunks] == [3, 6, 6, 5]
    assert [w["clause_index"] for w in receipt["windows"]] == [0, 0, 1, 1]
    assert [w["anchors"][0]["clip_id"] for w in receipt["windows"]] == ["我", "食", "你", "食"]
    assert [w["end_frame"] for w in receipt["windows"]] == [5, 10, 15, 20]
    assert runtime.build_civic_receipt(text, anchor_schedule=None)["verification_passed"] is False


@pytest.mark.parametrize(("text", "clauses"), [
    ("我食飯.你飲茶", ["我食飯", "你飲茶"]),
    ("我食飯...你飲茶", ["我食飯", "你飲茶"]),
    ("。 我食飯……你飲茶。", ["我食飯", "你飲茶"]),
    ("3.5 毫克，唔好空肚食", ["3.5 毫克", "唔好空肚食"]),
])
def test_bridge_default_spans_align_with_the_compiled_full_source(text, clauses):
    from opendeaf_bridge.main import MotionV3SynthesisCommand, _resolve_v3_clause_plans

    engine, _ = make_engine()
    plan = _resolve_v3_clause_plans(MotionV3SynthesisCommand(type="synthesize", text=text))
    schedule = engine.prepare_anchor_schedule(text, plan=plan)
    assert [c.ledger.text for c in schedule.compiled.clauses] == clauses
    if text.startswith("3.5"):
        quantity, = schedule.compiled.clauses[0].ledger.quantities
        assert quantity.literal_digits == "3.5" and quantity.unit == "毫克"


def test_client_spans_align_across_punctuation_and_repetitions():
    from opendeaf_bridge.main import MotionV3SynthesisCommand, _resolve_v3_clause_plans

    engine, _ = make_engine()
    text = "。 我食飯。 我食飯，你飲茶"
    command = MotionV3SynthesisCommand(type="synthesize", text=text, plan=[
        {"text": "我食飯"}, {"text": "我食飯", "char_end": 10}, {"text": "你飲茶"},
    ])
    plan = _resolve_v3_clause_plans(command)
    assert [(c.char_start, c.char_end) for c in plan] == [(2, 5), (7, 10), (11, 14)]
    assert engine.prepare_anchor_schedule(text, plan=plan) is not None


@pytest.mark.parametrize(("text", "items"), [
    ("我食，你食", [{"text": "我食"}, {"text": "你食", "char_start": 2}]),
    ("我唔好食", [{"text": "我"}, {"text": "食"}]),
    ("食飯，唔好去", [{"text": "食飯"}]),
    ("3.5毫克", [{"text": "3"}, {"text": "5毫克"}]),
])
def test_client_plan_must_cover_the_source(text, items):
    from opendeaf_bridge.main import MotionV3SynthesisCommand, _resolve_v3_clause_plans

    with pytest.raises(ValueError, match="source"):
        _resolve_v3_clause_plans(MotionV3SynthesisCommand(type="synthesize", text=text, plan=items))


def test_timed_render_uses_exact_receipted_windows_and_preserves_modal(monkeypatch):
    engine, bank = make_engine(words=("不好", "等", "我", "食"))
    text = "唔好等。我食"
    for value, word in enumerate(("等", "我", "食"), 1):
        bank.latents_by_clip[word].fill_(value)
    plan = [{"text": "唔好等", "duration_frames": 6, "sign_language": None}, {"text": "我食"}]
    monkeypatch.setattr(bank, "plan_anchors_for_text", lambda *a, **kw: pytest.fail("legacy modal alias"))
    make_schedule = bank.plan_utterance_anchors
    calls = []
    def record(source, **kwargs):
        calls.append(source)
        return make_schedule(source, window_max_frames=5, fluent_trim=False, **kwargs)
    monkeypatch.setattr(bank, "plan_utterance_anchors", record)

    masks = []
    original_draw = engine.cfm.sample_chunk_cached
    def draw(*args, **kwargs):
        masks.append(kwargs["anchor_mask"])
        return original_draw(*args, **kwargs)
    monkeypatch.setattr(engine.cfm, "sample_chunk_cached", draw)
    runtime = MotionV3Runtime()
    monkeypatch.setattr(runtime, "_require_engine", lambda: (engine, {}))
    stream = runtime._prepare_stream_synthesis(text, plan, 3, 6, {"duration_frames": 13})
    schedule = stream.anchor_schedule
    assert [len(c) for c in stream.motion] == [3, 6, 4]
    assert calls == [text]
    assert sum(w.total_frames for w in schedule.windows if w.clause_index == 0) == 6
    torch.testing.assert_close(torch.cat(masks, dim=1), torch.cat([w.anchor_mask for w in schedule.windows], dim=1))
    receipt = runtime.build_civic_receipt(text, anchor_schedule=schedule)
    assert receipt["verification_passed"] and receipt["windows"][-1]["end_frame"] == 13
    assert [a["clip_id"] for w in receipt["windows"] for a in w["anchors"]] == ["等", "我", "食"]
    assert "唔好" in receipt["clauses"][0]["glosses"]
    assert all(w.total_frames >= len(w.unit_ranges) for w in schedule.windows)
    for win in schedule.windows:
        for span in win.spans:
            actual = win.anchor_latents[:, span.start_frame:span.end_frame]
            assert torch.all(actual == bank.latents_by_clip[span.clip_id][0])


def test_unavailable_or_explicitly_disabled_schedule_never_recompiles(monkeypatch):
    engine, bank = make_engine()
    monkeypatch.setattr(bank, "plan_anchors_for_text", lambda *a, **kw: pytest.fail("fallback recompiled"))
    # Two signed units cannot be represented in one frame.
    assert engine.prepare_anchor_schedule("我食", duration_frames=1) is None
    monkeypatch.setattr(bank, "plan_utterance_anchors", lambda *a, **kw: pytest.fail("fallback recompiled"))
    captured = []
    original = engine.cfm.sample_chunk_cached
    def draw(*args, **kwargs):
        captured.append(kwargs["anchor_mask"])
        return original(*args, **kwargs)
    monkeypatch.setattr(engine.cfm, "sample_chunk_cached", draw)
    for duration in (1, 10):
        assert len(list(engine.stream_chunks("我食", duration_frames=duration, anchor_schedule=None))[0]) == min(3, duration)
    assert captured and all(mask is None for mask in captured)


def test_trusted_compiled_order_reaches_condition_and_window(monkeypatch):
    engine, bank = make_engine()
    text = "我食"
    original = compile_hksl_utterance(text, bank)
    clause = original.clauses[0]
    accepted = replace(original, clauses=(replace(clause, tokens=clause.tokens[::-1]),))
    schedule = bank.plan_utterance_anchors(text, compiled=accepted, window_max_frames=5, fluent_trim=False)
    monkeypatch.setattr(bank, "plan_utterance_anchors", lambda *a, **kw: pytest.fail("recompiled accepted plan"))
    cond = []
    def capture(phrase, *_args, **_kwargs):
        cond.append(phrase)
        return torch.zeros(1, 1, 3)
    monkeypatch.setattr(engine, "_conditioning", capture)
    assert len(engine.synthesize(text, anchor_schedule=schedule)) == 10
    assert cond == ["食", "我"]
    with pytest.raises(ValueError, match="conflicts"):
        list(engine.stream_chunks("別句", anchor_schedule=schedule))
    with pytest.raises(ValueError, match="conflicts"):
        list(engine.stream_chunks(text, anchor_schedule=schedule, duration_frames=3))


def test_exact_clip_validation_and_ambiguous_direction_across_windows():
    _, bank = make_engine()
    original = compile_hksl_utterance("我幫你幫我", bank)
    clause = original.clauses[0]
    directive = ClauseSpatialDirective(0, actor_locus="SIGNER", recipient_locus="ADDRESSEE", directional_verb="幫")
    accepted = replace(original, clauses=(replace(clause, spatial=directive),))
    schedule = bank.plan_utterance_anchors(original.source_text, compiled=accepted,
                                          window_max_frames=5, fluent_trim=False)
    assert len(schedule.windows) == 5
    assert all(w.spatial.directional_verb == "" for w in schedule.windows)
    assert all(w.spatial.actor_locus == "SIGNER" for w in schedule.windows)
    invalid = replace(clause.tokens[0], matched_key="食", clip_id="我")
    bad_plan = replace(original, clauses=(replace(clause, tokens=(invalid, *clause.tokens[1:])),))
    with pytest.raises(ValueError, match="unavailable bank entry"):
        bank.plan_utterance_anchors(original.source_text, compiled=bad_plan)


def test_single_frame_window_tail_preserves_emitted_velocity(monkeypatch):
    from opendeaf_motion import inference

    engine, bank = make_engine()
    text = "我，食"
    for key in bank.latents_by_clip:
        bank.latents_by_clip[key] = torch.zeros(10, 3)
    schedule = bank.plan_utterance_anchors(text, fluent_trim=False)
    assert [win.total_frames for win in schedule.windows] == [10, 10]
    draw = engine.cfm.sample_chunk_cached
    pack = inference.motion_frames
    stitch = inference.stitch_seam_c1
    emitted, seams = [], []

    def moving_chunk(cond, n, horizon, **kwargs):
        out, cache = draw(cond, n, horizon, **kwargs)
        out.root_xyz[0, :, 0] = (torch.arange(n) + kwargs["frame_offset"]) * 0.001
        return out, cache

    def record(root, rot, face):
        emitted.append(root.clone())
        return pack(root, rot, face)

    def check_tail(root, rot, face, *args, **kwargs):
        assert len(root) == len(rot) == len(face) == 2
        torch.testing.assert_close(root, torch.cat(emitted)[-2:])
        assert root[1, 0] > root[0, 0]
        seams.append(len(torch.cat(emitted)))
        return stitch(root, rot, face, *args, **kwargs)

    monkeypatch.setattr(engine.cfm, "sample_chunk_cached", moving_chunk)
    monkeypatch.setattr(inference, "motion_frames", record)
    monkeypatch.setattr(inference, "stitch_seam_c1", check_tail)
    assert sum(map(len, engine.stream_chunks(text, anchor_schedule=schedule))) == 20
    assert seams == [10]


def _learned_engine(outputs, *, approved=None):
    engine, bank = make_engine(words=("給我", "給你"))
    engine.planner_adapter = "adapter-fixture"
    engine._learned_planner = SimpleNamespace(
        catalog={
            "language": "hksl",
            "units": {"M": {"key": "給我", "clip_id": "給我", "renderable": True, "source_forms": ["畀我", "給我"]},
                      "Y": {"key": "給你", "clip_id": "給你", "renderable": True, "source_forms": ["畀你", "給你"]}},
            "renderable_plans": approved or [["M"], ["Y"]],
        },
        plan=lambda text, language: outputs.get(text),
    )
    return engine, bank


def test_learned_planner_drives_both_synthesis_paths_without_rule_selection(monkeypatch):
    engine, bank = _learned_engine({"畀我": ("M",), "畀你": ("Y",)})
    original_draw = engine.cfm.sample_chunk_cached
    used = []
    for i, clip in enumerate(("給我", "給你"), 1):
        bank.latents_by_clip[clip].fill_(i)

    def draw(*args, **kwargs):
        used.append(kwargs["anchor_latents"])
        return original_draw(*args, **kwargs)

    monkeypatch.setattr(engine.cfm, "sample_chunk_cached", draw)
    def forbidden(*args, **kwargs):
        pytest.fail("learned planning called the legacy grammar or word lookup")
    monkeypatch.setattr("opendeaf_motion.lexicon_bank.compile_hksl_utterance", forbidden)
    monkeypatch.setattr("opendeaf_motion.discourse_grammar.build_utterance_discourse_directives", forbidden)
    monkeypatch.setattr(bank, "segment_text", forbidden)
    schedule = engine.prepare_anchor_schedule("畀我")
    assert schedule.compiled.grammar_meta["unit_ids"] == ["M"]
    assert [(s.clip_id, s.source_dataset) for w in schedule.windows for s in w.spans] == [("給我", "fixture")]
    assert len(engine.synthesize("畀你", duration_frames=5)) == 5
    assert used and all(torch.all(z == 2) for z in used)
    used.clear()
    frames = list(engine.stream_chunks("畀我", anchor_schedule=schedule))
    assert sum(map(len, frames)) == schedule.total_frames
    assert used and all(torch.all(z == 1) for z in used)

    runtime = MotionV3Runtime()
    receipt = runtime.build_civic_receipt("畀我", anchor_schedule=schedule)
    assert not receipt["verification_passed"] and "learned_plan_semantics_unreviewed" in receipt["violations"]
    assert receipt["windows"][0]["anchors"][0]["clip_id"] == "給我"


@pytest.mark.parametrize(("text", "codes", "reason"), [
    ("畀你揀", None, "abstained"),
    ("畀你", ("M", "Y"), "attested complete"),
    ("畀你", ("UNAVAILABLE",), "attested complete"),
    ("唔好畀我", ("M",), "complete source"),
    ("畀我兩張", ("M",), "complete source"),
    ("聽日畀你", ("Y",), "complete source"),
    ("咪轉交畀我", ("M",), "complete source"),
    ("使乜轉交畀你", ("Y",), "complete source|question"),
    ("並非給我", ("M",), "complete source"),
    ("明日給你", ("Y",), "complete source"),
    ("是否給你", ("Y",), "complete source|question"),
    ("請把她的票交還給我。", ("M",), "complete source"),
    ("畀我", ("Y",), "complete source"),
    ("？畀你", ("Y",), "question or conditional"),
    ("畀你？", ("Y",), "question or conditional"),
    ("畀我，畀你", ("M",), "single source clause"),
])
def test_learned_abstention_or_incomplete_plan_never_enters_dit(text, codes, reason):
    from opendeaf_motion.learned_plan_handoff import LearnedPlanRejected
    engine, _ = _learned_engine({text: codes})
    with pytest.raises(LearnedPlanRejected, match=reason):
        engine.synthesize(text)


def test_only_complete_isolated_source_can_bind_an_exact_motion_asset():
    from opendeaf_motion.learned_plan_handoff import LearnedPlanRejected
    text = "  畀 我。 "
    engine, bank = _learned_engine({text: ("M",), "fixture": ("Y", "M")}, approved=[["M"], ["Y", "M"]])
    with pytest.raises(LearnedPlanRejected, match="attested complete"):
        engine.prepare_anchor_schedule("fixture")
    schedule = engine.prepare_anchor_schedule(text)
    assert [s.clip_id for w in schedule.windows for s in w.spans] == ["給我"]
    assert schedule.windows[0].conditioning_text == "給我"
    # A same-key substitute must not replace the exact catalog clip.
    bank.entries["給我"] = [{"clip_id": "alt", "source_dataset": "fixture"}]
    bank.latents_by_clip["alt"] = torch.ones(10, 3)
    with pytest.raises(LearnedPlanRejected, match="motion asset"):
        engine.prepare_anchor_schedule(text)
    with pytest.raises(LearnedPlanRejected, match="accepted schedule"):
        list(engine.stream_chunks(text, anchor_schedule=None))


def test_learned_planner_load_is_lazy_and_does_not_replace_motion_encoder(monkeypatch):
    from opendeaf_motion.learned_planner import LearnedPlanner
    engine, _ = _learned_engine({"畀你": ("Y",)})
    planner = engine._learned_planner
    engine._learned_planner = None
    engine.encoder = object()
    original_encoder = engine.encoder
    loads = []
    monkeypatch.setattr(LearnedPlanner, "load", lambda *a, **kw: loads.append((a, kw)) or planner)
    from opendeaf_motion.learned_plan_handoff import LearnedPlanRejected
    with pytest.raises(LearnedPlanRejected, match="motion bank"):
        engine.prepare_anchor_schedule("畀你", use_lexicon=False)
    assert not loads
    for _ in range(2):
        assert engine.prepare_anchor_schedule("畀你").rendered_anchored_tokens == 1
    assert len(loads) == 1 and engine.encoder is original_encoder


def test_bridge_reports_learned_abstention_for_preview_and_stream(monkeypatch):
    from fastapi.testclient import TestClient
    from opendeaf_bridge import main
    engine, _ = _learned_engine({})
    runtime = MotionV3Runtime()
    runtime._loaded_state = SimpleNamespace(config=runtime._desired_config(), engine=engine)
    monkeypatch.setenv("OPENDEAF_V3_RESEARCH_OPEN_DOMAIN", "1")
    monkeypatch.setattr(runtime, "_require_engine", lambda: (engine, {}))
    monkeypatch.setattr(main, "motion_v3_runtime", runtime)
    preview = runtime.build_civic_receipt("畀我")
    assert not preview["verification_passed"]
    assert any("abstained" in reason for reason in preview["violations"])
    with TestClient(main.app) as client:
        with client.websocket_connect("/api/v3/motion/stream") as socket:
            socket.send_json({"type": "synthesize", "text": "畀我", "fallback_sample": True})
            msg = socket.receive_json()
            assert msg["type"] == "error" and msg["code"] == "learned_plan_unrenderable"


@pytest.mark.parametrize("options", [
    {"nmm_tags": ["[HEADSHAKE_NEG]"]},
    {"caption_register": "text_en"},
    {"plan": [{"text": "畀我", "nmm_tags": ["[HEADSHAKE_NEG]"], "controls_requested": []}]},
    {"plan": [{"text": "畀我", "controls_requested": ["[BROW_UP_YN_Q]"]}]},
    {"plan": [{"text": "畀我", "polarity": "negative"}]},
    {"plan": [{"text": "畀我", "sentence_type": "yn_question"}]},
    {"plan": [{"text": "畀我", "gloss_override": "給你"}]},
    {"plan": ["畀", "我"]},
])
def test_learned_motion_rejects_caller_semantics_even_with_a_prepared_schedule(options):
    from opendeaf_motion.learned_plan_handoff import LearnedPlanRejected
    engine, _ = _learned_engine({"畀我": ("M",)})
    schedule = engine.prepare_anchor_schedule("畀我")
    with pytest.raises(LearnedPlanRejected):
        engine.synthesize("畀我", anchor_schedule=schedule, **options)


def test_learned_motion_rejects_legacy_forged_mutated_and_cross_engine_schedules():
    from opendeaf_motion.learned_plan_handoff import LearnedPlanRejected
    text = "畀我"
    engine, bank = _learned_engine({text: ("M",)})
    other, _ = _learned_engine({text: ("M",)})
    clean = engine.prepare_anchor_schedule(text)
    legacy = bank.plan_utterance_anchors(text)
    runtime = MotionV3Runtime()
    runtime._loaded_state = SimpleNamespace(config=runtime._desired_config(), engine=engine)
    for schedule in (legacy, replace(clean, total_tokens=2), other.prepare_anchor_schedule(text)):
        with pytest.raises(LearnedPlanRejected, match="accepted schedule"):
            list(engine.stream_chunks(text, anchor_schedule=schedule))
        receipt = runtime.build_civic_receipt(text, anchor_schedule=schedule)
        assert not receipt["verification_passed"] and not receipt["windows"]
    with pytest.raises(LearnedPlanRejected, match="motion bank"):
        list(engine.stream_chunks(text, anchor_schedule=clean, use_lexicon=False))
    with pytest.raises(LearnedPlanRejected, match="HKSL utterance"):
        list(engine.stream_chunks(text, sign_language="asl", plan=[{"text": text, "sign_language": "hksl"}], anchor_schedule=None))
    clean.windows[0].anchor_mask.zero_()
    with pytest.raises(LearnedPlanRejected, match="window was modified"):
        engine.synthesize(text, anchor_schedule=clean)
    assert "unissued_or_modified_learned_schedule" in runtime.build_civic_receipt(text, anchor_schedule=clean)["violations"]


def test_bridge_rejects_learned_control_overrides_and_corrupt_adapter_before_output(monkeypatch):
    from fastapi.testclient import TestClient
    from opendeaf_bridge import main
    from opendeaf_motion.learned_planner import LearnedPlanner
    engine, _ = _learned_engine({"畀我": ("M",), "咪轉交畀我": ("M",)})
    runtime = MotionV3Runtime()
    runtime._loaded_state = SimpleNamespace(config=runtime._desired_config(), engine=engine)
    monkeypatch.setattr(runtime, "_require_engine", lambda: (engine, {}))
    monkeypatch.setattr(main, "motion_v3_runtime", runtime)
    # Exercise the planner boundary even when the optional open-domain gate admits a prompt.
    monkeypatch.setenv("OPENDEAF_V3_ALLOW_ALL_WORDS", "1")
    with TestClient(main.app) as client:
        for command in ({"text": "畀我", "nmm_tags": ["[HEADSHAKE_NEG]"]},
                        {"text": "畀我", "plan": [{"text": "畀我", "nmm_tags": ["[BROW_UP_YN_Q]"]}]},
                        {"text": "咪轉交畀我"}):
            with client.websocket_connect("/api/v3/motion/stream") as socket:
                socket.send_json({"type": "synthesize", "fallback_sample": True, **command})
                msg = socket.receive_json()
                assert msg["type"] == "error" and msg["code"] == "learned_plan_unrenderable"
        engine._learned_planner = None
        def corrupt(*args, **kwargs):
            raise ValueError("fixture: corrupt adapter")
        monkeypatch.setattr(LearnedPlanner, "load", corrupt)
        result = client.post("/api/v3/civic/verify", json={"text": "畀我"})
        assert result.status_code == 200
        assert not result.json()["verification_passed"] and not result.json()["windows"]
        with client.websocket_connect("/api/v3/motion/stream") as socket:
            socket.send_json({"type": "synthesize", "text": "畀我", "fallback_sample": True})
            assert socket.receive_json()["code"] == "learned_plan_unrenderable"


def test_changed_planner_config_cannot_certify_legacy_or_foreign_schedule(monkeypatch):
    from fastapi.testclient import TestClient
    from opendeaf_bridge import main

    monkeypatch.delenv("OPENDEAF_V3_PLANNER_ADAPTER", raising=False)
    engine, bank = make_engine(words=("給我", "我"))
    text = "給我"
    legacy = bank.plan_utterance_anchors(text)
    runtime = MotionV3Runtime()
    runtime._loaded_state = SimpleNamespace(config=runtime._desired_config(), engine=engine)
    monkeypatch.setattr(main, "motion_v3_runtime", runtime)
    assert runtime.build_civic_receipt(text, anchor_schedule=legacy)["verification_passed"]

    monkeypatch.setenv("OPENDEAF_V3_PLANNER_ADAPTER", "/new/adapter")
    def stale_bank_called(*args, **kwargs):
        pytest.fail("Civic preview consulted an engine for a superseded configuration")

    monkeypatch.setattr(bank, "plan_utterance_anchors", stale_bank_called)
    with TestClient(main.app) as client:
        for source in (text, "咪轉交畀我", "使乜轉交畀你"):
            receipt = client.post("/api/v3/civic/verify", json={"text": source}).json()
            assert not receipt["verification_passed"] and not receipt["windows"]
    for state in (runtime._loaded_state, None):
        runtime._loaded_state = state
        receipt = runtime.build_civic_receipt(text, anchor_schedule=legacy)
        assert not receipt["verification_passed"] and not receipt["windows"]
        assert "active_schedule_issuer_unavailable" in receipt["violations"]
