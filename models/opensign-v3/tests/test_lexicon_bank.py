"""Unit tests for P1 Open-Book HKSLLexiconBank & Anchor-Conditioned CFM training/inference."""

from __future__ import annotations

import torch

from opensign_v3.cfm import CFMConfig, ChunkFlowMatchingHead
from opensign_v3.inference import OpenSignV3Engine
from opensign_v3.lexicon_bank import HKSLLexiconBank
from opensign_v3.cache_embeddings import CaptionEncoder
from opensign_v3.train_cfm import _sample_self_supervised_anchors
from opensign_v3.vae import MotionVAE, MotionVAEConfig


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
        "食飯": [_entry("slco_eatmeal", "CUHK-SLCO-Consented", "食飯", 66)],
        "返": [_entry("hku_return", "HKU-HKSLLEX", "返", 32)],
        "屋企": [_entry("hku_home", "HKU-HKSLLEX", "屋企", 54)],
        "飲": [_entry("hku_drink", "HKU-HKSLLEX", "飲", 48)],
        "水": [_entry("hku_water", "HKU-HKSLLEX", "水", 36)],
    }
    latents = {
        "hku_eat": torch.full((40, latent_dim), 1.0, dtype=torch.float16),
        "hku_rice": torch.full((42, latent_dim), 2.0, dtype=torch.float16),
        "slco_eatmeal": torch.full((66, latent_dim), 3.0, dtype=torch.float16),
        "hku_return": torch.full((32, latent_dim), 4.0, dtype=torch.float16),
        "hku_home": torch.full((54, latent_dim), 5.0, dtype=torch.float16),
        "hku_drink": torch.full((48, latent_dim), 6.0, dtype=torch.float16),
        "hku_water": torch.full((36, latent_dim), 7.0, dtype=torch.float16),
    }
    return HKSLLexiconBank(entries=entries, latents_by_clip=latents, latent_dim=latent_dim)


def test_lexicon_bank_longest_match_and_aliases(tmp_path):
    bank = _make_dummy_bank(latent_dim=16)
    saved = bank.save(tmp_path / "bank.pt")
    loaded = HKSLLexiconBank.load(saved)

    # Longest-match prefers 食飯 (66f SLCO) over 食 + 飯!
    plan = loaded.plan_anchors_for_text("返屋企食飯", sign_language="hksl", gap_frames=8)
    assert plan is not None
    assert [s.matched_key for s in plan.spans] == ["返", "屋企", "食飯"]
    assert plan.spans[2].clip_id == "slco_eatmeal"
    assert plan.total_frames == 32 + 8 + 54 + 8 + 66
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
    assert plan_mix.total_frames > 66 + 8
    assert float(plan_mix.anchor_mask[0, 74:, 0].abs().max()) == 0.0

    # Pure unknown or non-HKSL returns None -> seamless closed-book fallback
    assert loaded.plan_anchors_for_text("豆腐花", sign_language="hksl") is None
    assert loaded.plan_anchors_for_text("食飯", sign_language="asl") is None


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

    # 2. End-to-end streaming inference with LexiconBank attached
    engine = OpenSignV3Engine(vae, cfm, enc, torch.device("cpu"), "float32", lexicon_bank=bank)
    assert engine.info()["lexicon_bank_keys"] == len(bank)
    frames = [f for chunk in engine.stream_chunks("返屋企食飯", sign_language="hksl", num_steps=2, seed=42) for f in chunk]
    assert len(frames) == 32 + 8 + 54 + 8 + 66
