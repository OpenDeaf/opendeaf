from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from opendeaf_bridge.motion_v3_runtime import MotionV3Runtime
from opendeaf_bridge.planning import build_clause_plans
from opensign_v3.clause_compiler import compile_hksl_utterance
from opensign_v3.discourse_grammar import ClauseSpatialDirective
from opensign_v3.inference import OpenSignV3Engine
from opensign_v3.lexicon_bank import HKSLLexiconBank
from opensign_v3.vae import MotionVAEConfig


def make_engine():
    words = ("我", "你", "食", "飯", "幫")
    bank = HKSLLexiconBank(
        {word: [{"clip_id": word, "source_dataset": "fixture"}] for word in words},
        {word: torch.zeros(5, 3) for word in words}, latent_dim=3,
    )
    vae = SimpleNamespace(config=MotionVAEConfig())
    cfm = SimpleNamespace(config=SimpleNamespace(mode="euclidean_fk"))
    engine = OpenSignV3Engine(vae, cfm, None, torch.device("cpu"), torch.float32, lexicon_bank=bank)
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
