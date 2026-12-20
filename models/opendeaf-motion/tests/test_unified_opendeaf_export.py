"""Unit tests for All-in-One OpenDeaf unified export, loader, modal fallback, and bridge wiring."""
from __future__ import annotations

import json
from pathlib import Path
import sys

import pytest
import torch
from safetensors.torch import save_file

from opendeaf_motion.cfm import CFMConfig, ChunkFlowMatchingHead, PILLAR_A_CONTROLS
from opendeaf_motion.inference import OpenDeafMotionEngine
from opendeaf_motion.modal_boundaries import modal_boundaries
from opendeaf_motion.unified_model import OpenDeafModel, UNIFIED_SCHEMA
from opendeaf_motion.vae import MotionVAE, MotionVAEConfig


def _make_mini_checkpoints(tmp_path: Path) -> tuple[Path, Path]:
    vae_dir = tmp_path / "vae"
    cfm_dir = tmp_path / "cfm"
    vae_dir.mkdir()
    cfm_dir.mkdir()

    vae_cfg = MotionVAEConfig(
        d_model=64,
        d_ff=128,
        n_heads=4,
        num_enc_layers=1,
        num_dec_layers=1,
        latent_layout="6group",
        body_latent_dim=8,
        lh_latent_dim=8,
        rh_latent_dim=8,
        upper_face_latent_dim=4,
        gaze_latent_dim=3,
        tongue_latent_dim=1,
        first_chunk_frames=3,
        window_frames=24,
    )
    vae = MotionVAE(vae_cfg)
    save_file(vae.state_dict(), str(vae_dir / "model.safetensors"))
    (vae_dir / "vae_config.json").write_text(json.dumps(vae_cfg.to_dict()), encoding="utf-8")

    cfm_cfg = CFMConfig(
        mode="euclidean_fk",
        latent_dim=32,
        cond_dim=64,
        discourse_dim=128,
        d_model=64,
        d_ff=128,
        n_heads=4,
        num_layers=1,
        chunk_size=6,
        first_chunk_frames=3,
        window_frames=24,
        latent_layout="6group",
        latent_part_dims=(8, 8, 8, 8),
        latent_6group_dims=(8, 8, 8, 4, 3, 1),
        use_shortcut_step_embed=True,
        shortcut_distilled_cfg=True,
        shortcut_default_steps=4,
    )
    head = ChunkFlowMatchingHead(cfm_cfg)
    save_file(head.state_dict(), str(cfm_dir / "model.safetensors"))
    cfm_json = cfm_cfg.to_dict()
    cfm_json["supported_controls"] = list(PILLAR_A_CONTROLS)
    cfm_json["standardized_latents"] = True
    (cfm_dir / "cfm_config.json").write_text(json.dumps(cfm_json), encoding="utf-8")
    save_file(
        {"latent_mean": torch.zeros(32), "latent_std": torch.ones(32)},
        str(cfm_dir / "latent_stats.safetensors"),
    )
    (cfm_dir / "text_encoder.json").write_text(
        json.dumps(
            {
                "backend": "hashed_test",
                "model_name": "mini-r30m17",
                "cond_dim": 64,
                "max_text_len": 48,
                "include_language_prefix": True,
            }
        ),
        encoding="utf-8",
    )
    return vae_dir, cfm_dir


def test_unified_export_single_safetensors_and_sign_roundtrip(tmp_path: Path) -> None:
    scripts_dir = Path(__file__).resolve().parents[3] / "scripts"
    if str(scripts_dir) not in sys.path:
        sys.path.insert(0, str(scripts_dir))
    from export_unified_opendeaf import export_unified_bundle

    vae_dir, cfm_dir = _make_mini_checkpoints(tmp_path)
    bundle_dir = tmp_path / "OpenDeaf-Mini"
    summary = export_unified_bundle(
        model_name="OpenDeaf-Mini",
        base_planner=None,
        backbone_type="qwen3_5_vl",
        lora_adapter=None,
        cfm_dir=cfm_dir,
        vae_dir=vae_dir,
        output_dir=bundle_dir,
        dtype="float32",
        backend="hashed_test",
    )
    assert summary["schema"] == UNIFIED_SCHEMA
    assert (bundle_dir / "model.safetensors").is_file()
    assert (bundle_dir / "config.json").is_file()
    assert (bundle_dir / "MANIFEST.sha256").is_file()
    assert (bundle_dir / "README.md").is_file()

    # Load All-in-One OpenDeafModel and run end-to-end text -> 3D sign + OD3M bytes
    model = OpenDeafModel.from_pretrained(bundle_dir, device="cpu", dtype="float32")
    out = model.sign(
        "我今日仲未食飯，唔使等我",
        status="NOT_YET",
        nmm_tags=("[HKSL_NEG_BACKWARD_TILT]",),
        seed=42,
        use_lexicon=False,
    )
    assert out.num_frames > 0
    assert out.duration_s > 0
    assert len(out.frames) == out.num_frames
    assert len(out.od3m_chunks) >= 1
    assert "[STATUS_NOT_YET]" in out.controls_applied
    assert "[HKSL_NEG_BACKWARD_TILT]" in out.controls_applied

    # OpenDeafMotionEngine.from_unified loads the exact same bundle seamlessly
    eng = OpenDeafMotionEngine.from_unified(bundle_dir, device="cpu", dtype="float32")
    assert eng.info()["ready"] is True
    assert "[STATUS_NOT_YET]" in eng.info()["supported_controls"]


def test_bridge_runtime_loads_unified_model_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    scripts_dir = Path(__file__).resolve().parents[3] / "scripts"
    if str(scripts_dir) not in sys.path:
        sys.path.insert(0, str(scripts_dir))
    from export_unified_opendeaf import export_unified_bundle
    from opendeaf_bridge.motion_v3_runtime import MotionV3Runtime

    vae_dir, cfm_dir = _make_mini_checkpoints(tmp_path)
    bundle_dir = tmp_path / "OpenDeaf-BridgeTest"
    export_unified_bundle(
        model_name="OpenDeaf-BridgeTest",
        base_planner=None,
        backbone_type="qwen3_5_vl",
        lora_adapter=None,
        cfm_dir=cfm_dir,
        vae_dir=vae_dir,
        output_dir=bundle_dir,
        dtype="float32",
        backend="hashed_test",
    )
    monkeypatch.setenv("OPENDEAF_V3_UNIFIED_MODEL", str(bundle_dir))
    monkeypatch.setenv("OPENDEAF_V3_DEVICE", "cpu")
    monkeypatch.setenv("OPENDEAF_V3_DTYPE", "float32")
    rt = MotionV3Runtime()
    engine, info = rt.ensure_loaded()
    assert engine is not None
    assert info is not None and info["ready"] is True
    frames, _, applied = rt.synthesize_with_metadata("我今日冇食午飯", seed=7)
    assert len(frames) > 0


def test_modal_boundaries_fallback_without_jieba(monkeypatch: pytest.MonkeyPatch) -> None:
    import opendeaf_motion.modal_boundaries as mb

    mb._resources.cache_clear()
    monkeypatch.setattr(mb, "_resources", lambda: (None, None))
    res = modal_boundaries("佢好特別，唔使得擔心，呢件事不要緊。")
    assert len(res.lexical) >= 3
    assert res.unresolved == ()
    res_trailing = modal_boundaries("你別")
    assert res_trailing.unresolved == (1,)
