"""Unit tests for P1 Open-Book HKSLLexiconBank & Anchor-Conditioned CFM training/inference."""

from __future__ import annotations

from types import SimpleNamespace
import numpy as np
import torch

from opendeaf_motion.cfm import CFMConfig, ChunkFlowMatchingHead
from opendeaf_motion.inference import OpenDeafMotionEngine
from opendeaf_motion.lexicon_bank import (
    HKSLLexiconBank,
    detect_double_demo_cutoff,
    extract_index_keys,
)
from opendeaf_motion.cache_embeddings import CaptionEncoder
from opendeaf_motion.train_cfm import _sample_self_supervised_anchors
from opendeaf_motion.vae import MotionVAE, MotionVAEConfig


def _make_dummy_bank(latent_dim: int = 16) -> HKSLLexiconBank:
    def _entry(cid: str, src: str, yue: str, n: int) -> dict:
        return {
            "clip_id": cid,
            "source_dataset": src,
            "signer_id": "s0",
            "split": "train",
            "num_frames": n,
            "text_yue": yue,
            "text_zh_hant": yue,
            "priority": 1 if "SLCO" in src else 2,
        }

    entries = {
        "食": [_entry("hku_eat", "HKU-HKSLLEX", "食", 40)],
        "飯": [_entry("hku_rice", "HKU-HKSLLEX", "飯", 42)],
        "食飯": [_entry("slco_eatmeal", "CUHK-SLCO-Consented", "食飯", 62)],
        "返": [_entry("hku_return", "HKU-HKSLLEX", "返", 32)],
        "去": [_entry("hku_go", "HKU-HKSLLEX", "去", 30)],
        "屋企": [_entry("hku_home", "HKU-HKSLLEX", "屋企", 54)],
        "飲": [_entry("hku_drink", "HKU-HKSLLEX", "飲", 48)],
        "水": [_entry("hku_water", "HKU-HKSLLEX", "水", 36)],
        "我": [_entry("hku_me", "HKU-HKSLLEX", "我", 28)],
        "你": [_entry("hku_you", "HKU-HKSLLEX", "你", 28)],
        "今日": [_entry("hku_today", "HKU-HKSLLEX", "今日", 36)],
        "聽日": [_entry("hku_tmrw", "HKU-HKSLLEX", "聽日", 36)],
        "晚上": [_entry("hku_night", "HKU-HKSLLEX", "晚上", 38)],
        "醫院": [_entry("hku_hosp", "HKU-HKSLLEX", "醫院", 44)],
        "不": [_entry("hku_not", "HKU-HKSLLEX", "不", 30)],
        "尚未": [_entry("hku_notyet", "HKU-HKSLLEX", "尚未", 34)],
        "邊度": [_entry("hku_where", "HKU-HKSLLEX", "邊度", 36)],
        "買": [_entry("hku_buy", "HKU-HKSLLEX", "買", 34)],
        "菜": [_entry("hku_veg", "HKU-HKSLLEX", "菜", 34)],
        "早晨/早安Goodmorning": [_entry("hku_gm", "HKU-HKSLLEX", "早晨/早安Goodmorning", 46)],
        "返學/上學": [_entry("hku_school", "HKU-HKSLLEX", "返學/上學", 48)],
    }
    latents = {
        e[0]["clip_id"]: torch.full((e[0]["num_frames"], latent_dim), float(i + 1), dtype=torch.float16)
        for i, e in enumerate(entries.values())
    }
    return HKSLLexiconBank(entries=entries, latents_by_clip=latents, latent_dim=latent_dim)


def test_lexicon_bank_longest_match_and_aliases(tmp_path):
    bank = _make_dummy_bank(latent_dim=16)
    saved = bank.save(tmp_path / "bank.pt")
    loaded = HKSLLexiconBank.load(saved)

    # Longest-match prefers 食飯 (62f SLCO) over 食 + 飯!
    plan = loaded.plan_anchors_for_text("返屋企食飯", sign_language="hksl", gap_frames=8)
    assert plan is not None
    assert [s.matched_key for s in plan.spans] == ["返", "屋企", "食飯"]
    assert plan.spans[2].clip_id == "slco_eatmeal"
    assert plan.total_frames == 32 + 8 + 54 + 8 + 62
    assert plan.anchor_latents.shape == (1, plan.total_frames, 16)
    assert plan.anchor_mask.shape == (1, plan.total_frames, 1)
    # Transition gaps must be strictly unmasked (anchor_mask == 0) so CFM glides smoothly!
    assert float(plan.anchor_mask[0, 32:40, 0].abs().max()) == 0.0
    assert float(plan.anchor_mask[0, 94:102, 0].abs().max()) == 0.0
    # Interior of 食飯 must have full anchor_mask == 1.0 and exact SLCO latent value (3.0)
    assert float(plan.anchor_mask[0, 120, 0]) == 1.0
    assert float(plan.anchor_latents[0, 120, 0]) == 3.0

    # Alias: 吃飯 -> 食飯; particles skipped; unknown tail 豆腐花 stays unmasked!
    plan_mix = loaded.plan_anchors_for_text("吃飯嘅豆腐花", sign_language="hksl", gap_frames=8)
    assert plan_mix is not None
    assert [s.matched_key for s in plan_mix.spans] == ["食飯"]
    assert plan_mix.total_frames > 62 + 8
    assert float(plan_mix.anchor_mask[0, 70:, 0].abs().max()) == 0.0

    # Pure unknown or non-HKSL returns None -> seamless closed-book fallback
    assert loaded.plan_anchors_for_text("豆腐花", sign_language="hksl") is None
    assert loaded.plan_anchors_for_text("食飯", sign_language="asl") is None


def test_extract_index_keys_and_hksl_grammar_reordering():
    assert extract_index_keys("早晨/早安Goodmorning")[:2] == ["早晨", "早安"]
    assert extract_index_keys("返學/上學") == ["返學", "上學"]
    assert "西瓜" in extract_index_keys("西瓜Watermelon")
    assert extract_index_keys("iPhone") == ["iPhone"]

    bank = _make_dummy_bank(latent_dim=16)

    # Slash & bilingual keys automatically searchable
    assert bank.plan_anchors_for_text("早晨", sign_language="hksl") is not None
    assert bank.plan_anchors_for_text("早安", sign_language="hksl") is not None
    assert bank.plan_anchors_for_text("返學", sign_language="hksl") is not None

    # HKSL Time-fronting + Clause-final Negation: 我聽日唔去醫院 -> 聽日 我 去 醫院 不
    p_neg = bank.plan_anchors_for_text("我聽日唔去醫院", sign_language="hksl")
    assert p_neg is not None
    assert [s.matched_key for s in p_neg.spans] == ["聽日", "我", "去", "醫院", "不"]
    assert p_neg.coverage == 1.0

    # HKSL WH-final + skip locative 喺: 你喺邊度食飯 -> 你 食飯 邊度
    p_wh = bank.plan_anchors_for_text("你喺邊度食飯", sign_language="hksl")
    assert p_wh is not None
    assert [s.matched_key for s in p_wh.spans] == ["你", "食飯", "邊度"]
    assert p_wh.coverage == 1.0

    # Aspect particle skipped + 未 -> 尚未: 你食咗飯未 -> 你 食飯 尚未
    p_perf = bank.plan_anchors_for_text("你食咗飯未", sign_language="hksl")
    assert p_perf is not None
    assert [s.matched_key for s in p_perf.spans] == ["你", "食飯", "尚未"]
    assert p_perf.coverage == 1.0

    # Multi-gloss expansion: 今晚買餸去屋企 -> 今日 晚上 買 菜 去 屋企
    p_multi = bank.plan_anchors_for_text("今晚買餸去屋企", sign_language="hksl")
    assert p_multi is not None
    assert [s.matched_key for s in p_multi.spans] == ["今日", "晚上", "買", "菜", "去", "屋企"]
    assert p_multi.coverage == 1.0


def test_detect_double_demo_cutoff_distinguishes_repeats_from_compounds():
    def _make_frames(arm_seq: np.ndarray) -> list:
        frames = []
        for row in arm_seq:
            rot = np.zeros((55, 6), dtype=np.float32)
            rot[7:15] = row.reshape(8, 6)
            frames.append(SimpleNamespace(rotations=rot))
        return frames

    # 1. Genuine 2x identical demonstration with mid-clip return to rest (110 frames)
    t = np.linspace(0.0, np.pi, 55, dtype=np.float32)
    bump = np.sin(t)[:, None]  # starts at 0, peaks at 1, returns to 0
    pose_a = np.linspace(0.2, 1.0, 48, dtype=np.float32)[None, :]
    double_demo = np.concatenate([bump * pose_a, bump * pose_a], axis=0)
    cutoff = detect_double_demo_cutoff(_make_frames(double_demo))
    assert cutoff is not None
    assert 48 <= cutoff <= 62

    # 2. Two-part compound sign with two orthogonal arm trajectories -> must NOT cut!
    pose_b = np.concatenate([pose_a[:, :24], -pose_a[:, 24:]], axis=1)
    compound = np.concatenate([bump * pose_a, bump * pose_b], axis=0)
    assert detect_double_demo_cutoff(_make_frames(compound)) is None

    # 3. Single sustained sign without mid-valley -> must NOT cut!
    single_t = np.linspace(0.0, np.pi, 100, dtype=np.float32)
    single = np.sin(single_t)[:, None] * pose_a
    assert detect_double_demo_cutoff(_make_frames(single)) is None


def test_self_supervised_anchors_and_streaming_with_bank():
    torch.manual_seed(7)
    vae_cfg = MotionVAEConfig(
        body_latent_dim=8, lh_latent_dim=8, rh_latent_dim=8,
        upper_face_latent_dim=4, gaze_latent_dim=2, tongue_latent_dim=1,
        latent_layout="6group",
    )
    vae = MotionVAE(vae_cfg).eval()
    D = vae.config.latent_dim
    cfm_cfg = CFMConfig(
        mode="euclidean_fk", latent_dim=D, latent_layout="6group",
        latent_part_dims=(8, 8, 8, 7), latent_6group_dims=(8, 8, 8, 4, 2, 1),
        cond_dim=32, d_model=32, d_ff=64, num_layers=1, n_heads=2,
        chunk_size=6, first_chunk_frames=3, window_frames=32,
    )
    cfm = ChunkFlowMatchingHead(cfm_cfg).eval()
    enc = CaptionEncoder("hashed_test", "hashed_test", device=torch.device("cpu"), max_text_len=32, cond_dim=32, dtype="float32")
    bank = _make_dummy_bank(latent_dim=D)

    # 1. Self-supervised anchor sampler shapes & zero padding
    z = torch.randn(8, 48, D)
    valid = torch.ones(8, 48, dtype=torch.bool)
    valid[:, 40:] = False
    a_lat, a_mask = _sample_self_supervised_anchors(z, valid, anchor_prob=0.75, noise_std=0.04)
    assert a_lat.shape == (8, 48, D)
    assert a_mask.shape == (8, 48, 1)
    assert float(a_mask[:, 40:].abs().max()) == 0.0
    assert (a_mask.amax(dim=(1, 2)) > 0.5).any()

    # 2. End-to-end streaming inference with LexiconBank attached (fluent multi-clause schedule)
    engine = OpenDeafMotionEngine(vae, cfm, enc, torch.device("cpu"), "float32", lexicon_bank=bank)
    assert engine.info()["lexicon_bank_keys"] == len(bank)
    sched = bank.plan_utterance_anchors("返屋企食飯", sign_language="hksl")
    assert sched is not None and sched.dropped_tokens == ()
    frames = [f for chunk in engine.stream_chunks("返屋企食飯", sign_language="hksl", num_steps=2, seed=42) for f in chunk]
    assert len(frames) == sched.total_frames
