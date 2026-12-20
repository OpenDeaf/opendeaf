"""CPU unit tests for Track 2: OpenDeaf1-0.8B Offline Edge Pipeline.

Covers:
  1. TA-OPD sparse top-K Forward-KL + Reverse-KL (tail-aware) + Ground-Truth CE +
     Counterfactual SimPO/DPO margin losses (exactness, finite gradients, convergence).
  2. Teacher sparse top-K cache (.safetensors & .pt) + student LoRA distillation
     producing exact od7_lora.py-compatible adapter.safetensors + fit.json + non-finite guard.
  3. Pure-PyTorch symmetric per-group INT4 quantize -> pack (uint8) -> unpack ->
     dequantize round-trip accuracy (cos_sim > 0.99, ~4x vs FP16 / ~7.5x vs FP32).
  4. Full export_edge_offline_bundle.py packaging on synthetic mini 0.8B-style planner
     (with distilled LoRA permanently folded!) + mini MotionCFM + mini MotionVAE,
     verifying layout, FP16 motion weights, INT4 packed planner, optional dep skip,
     and MANIFEST.sha256 integrity verification.
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys

import pytest
from safetensors.torch import load_file, save_file
import torch
import torch.nn.functional as F

_SCRIPTS_DIR = Path(__file__).resolve().parents[3] / "scripts"
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

import distill_ta_opd_08b as distill  # noqa: E402
import export_edge_offline_bundle as edge_export  # noqa: E402
from opendeaf_motion.cache_embeddings import apply_qwen_mlp_lora  # noqa: E402
from opendeaf_motion.cfm import CFMConfig, ChunkFlowMatchingHead, PILLAR_A_CONTROLS  # noqa: E402
from opendeaf_motion.vae import MotionVAE, MotionVAEConfig  # noqa: E402


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_mini_motion_checkpoints(tmp_path: Path, *, cond_dim: int = 128) -> tuple[Path, Path, MotionVAE, ChunkFlowMatchingHead]:
    vae_dir = tmp_path / "vae"
    cfm_dir = tmp_path / "cfm"
    vae_dir.mkdir(parents=True, exist_ok=True)
    cfm_dir.mkdir(parents=True, exist_ok=True)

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
        cond_dim=cond_dim,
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
        {"latent_mean": torch.linspace(-0.2, 0.2, 32), "latent_std": torch.linspace(0.8, 1.2, 32)},
        str(cfm_dir / "latent_stats.safetensors"),
    )
    return vae_dir, cfm_dir, vae, head


# ---------------------------------------------------------------------------
# 1. TA-OPD Sparse Top-K KL + CE + Counterfactual DPO Loss Tests
# ---------------------------------------------------------------------------


def test_ta_opd_sparse_topk_kl_and_dpo_losses_and_gradients() -> None:
    torch.manual_seed(17)
    N, V, K = 12, 128, 16
    teacher_logits = torch.randn(N, V) * 2.0
    teacher_lp_full = F.log_softmax(teacher_logits, dim=-1)
    topk_lps, topk_ids = torch.topk(teacher_lp_full, k=K, dim=-1)

    # Exact identity: student == teacher => both Forward-KL and Reverse-KL ~ 0
    fwd_same, rev_same = distill.compute_sparse_topk_kl_losses(
        teacher_logits.clone(), topk_ids, topk_lps, temperature=1.0, teacher_temperature=1.0
    )
    assert float(fwd_same.item()) < 1e-4
    assert float(rev_same.item()) < 1e-4

    # Divergent student: positive KL and finite non-zero gradients on BOTH in-topk & out-of-topk logits!
    student_logits = (torch.randn(N, V) * 1.5).requires_grad_(True)
    targets = topk_ids[:, 0]
    losses = distill.compute_ta_opd_token_losses(
        student_logits,
        targets,
        topk_ids,
        topk_lps,
        alpha_ce=0.25,
        alpha_fwd_kl=0.25,
        alpha_rev_kl=0.50,
        temperature=1.0,
        teacher_temperature=1.0,
    )
    assert all(torch.isfinite(v).item() for v in losses.values())
    assert float(losses["fwd_kl"].item()) > 0.05
    assert float(losses["rev_kl"].item()) > 0.05
    losses["total"].backward()
    assert student_logits.grad is not None
    assert torch.isfinite(student_logits.grad).all().item()

    # Specifically verify tail bucket supplies non-zero Reverse-KL gradient to non-topk logits
    s_rev = torch.zeros(N, V, requires_grad=True)
    _, rev_only = distill.compute_sparse_topk_kl_losses(s_rev, topk_ids, topk_lps)
    rev_only.backward()
    assert s_rev.grad is not None
    topk_mask = torch.zeros(N, V, dtype=torch.bool).scatter_(1, topk_ids, True)
    outside_grad_norm = float(s_rev.grad[~topk_mask].abs().mean().item())
    assert outside_grad_norm > 1e-5, "Tail bucket must penalize student mass outside teacher top-K"

    # Counterfactual SimPO & DPO margin loss: strictly decreases as chosen - rejected grows
    chosen_bad = torch.tensor([-2.0, -1.8, -1.9], requires_grad=True)
    rejected_bad = torch.tensor([-0.8, -0.7, -0.9], requires_grad=True)
    loss_bad, margin_bad = distill.compute_counterfactual_dpo_margin_loss(
        chosen_bad, rejected_bad, beta=2.0, gamma=0.5
    )
    loss_bad.backward()
    assert torch.isfinite(loss_bad).item()
    assert chosen_bad.grad is not None and (chosen_bad.grad < 0).all().item()  # pushes chosen logp UP
    assert rejected_bad.grad is not None and (rejected_bad.grad > 0).all().item()  # pushes rejected logp DOWN

    chosen_good = torch.tensor([-0.2, -0.3, -0.1])
    rejected_good = torch.tensor([-2.5, -2.2, -2.4])
    loss_good, margin_good = distill.compute_counterfactual_dpo_margin_loss(
        chosen_good, rejected_good, beta=2.0, gamma=0.5
    )
    assert float(loss_good.item()) < float(loss_bad.item())
    assert float(margin_good.item()) > float(margin_bad.item())

    # Reference-anchored DPO variant also finite & decreasing
    ref_c = torch.tensor([-1.5, -1.5, -1.5])
    ref_r = torch.tensor([-1.5, -1.5, -1.5])
    loss_dpo_bad, _ = distill.compute_counterfactual_dpo_margin_loss(
        chosen_bad.detach(), rejected_bad.detach(), beta=2.0, gamma=0.0, ref_chosen_avg_logp=ref_c, ref_rejected_avg_logp=ref_r
    )
    loss_dpo_good, _ = distill.compute_counterfactual_dpo_margin_loss(
        chosen_good, rejected_good, beta=2.0, gamma=0.0, ref_chosen_avg_logp=ref_c, ref_rejected_avg_logp=ref_r
    )
    assert float(loss_dpo_good.item()) < float(loss_dpo_bad.item())


# ---------------------------------------------------------------------------
# 2. Toy Teacher -> Cache -> Student TA-OPD Distillation & od7_lora Parity
# ---------------------------------------------------------------------------


def test_ta_opd_distillation_convergence_and_od7_lora_compatibility(tmp_path: Path) -> None:
    distill.seed_everything(2026)
    cfg = distill.TinyQwenConfig(
        vocab_size=96,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
    )
    tok = distill.TinyCharTokenizer(vocab_size=cfg.vocab_size)
    teacher = distill.TinyQwenLanguageModel(cfg)
    student = distill.TinyQwenLanguageModel(cfg)
    base_state = {k: v.detach().clone() for k, v in student.state_dict().items()}

    # Make teacher confident on a consistent target pattern
    with torch.no_grad():
        for p in teacher.parameters():
            p.mul_(1.4)

    def _head(m: distill.TinyQwenLanguageModel):
        return lambda h: F.linear(h, m.embed_tokens.weight).float()

    sft_rows = [
        {"id": f"r{i:03d}", "family": "status30", "prompt": f"HKSL status test {i}: 仲未食飯", "answer": chr(ord("A") + (i % 6))}
        for i in range(16)
    ]
    dpo_pairs = [
        {"id": f"d{i:03d}", "prompt": f"HKSL counterfactual {i}: 仲未食飯", "chosen": "C", "rejected": "B"}
        for i in range(8)
    ]

    # Precompute teacher sparse top-K cache in BOTH .safetensors and .pt formats
    sf_cache = tmp_path / "teacher_topk.safetensors"
    pt_cache = tmp_path / "teacher_topk.pt"
    meta_sf = distill.precompute_teacher_cache_from_model(
        teacher_lm=teacher,
        teacher_head_fn=_head(teacher),
        tokenizer=tok,
        rows=sft_rows,
        output_path=sf_cache,
        topk=16,
        teacher_temperature=1.0,
        batch_size=4,
        use_chat_template=False,
        teacher_name="Qwen3.5-4B+r30m17-toy",
    )
    meta_pt = distill.precompute_teacher_cache_from_model(
        teacher_lm=teacher,
        teacher_head_fn=_head(teacher),
        tokenizer=tok,
        rows=sft_rows,
        output_path=pt_cache,
        topk=16,
        teacher_temperature=1.0,
        batch_size=4,
        use_chat_template=False,
        teacher_name="Qwen3.5-4B+r30m17-toy",
    )
    assert meta_sf["topk"] == 16 and meta_pt["topk"] == 16
    t_sf, _ = distill.load_teacher_cache(sf_cache)
    t_pt, _ = distill.load_teacher_cache(pt_cache)
    assert torch.equal(t_sf["topk_ids"], t_pt["topk_ids"])
    assert torch.equal(t_sf["topk_logprobs"], t_pt["topk_logprobs"])

    # Train student via TA-OPD (with one injected non-finite step to prove skip guard works!)
    tok_dpo = distill.tokenize_dpo_pairs(dpo_pairs, tok, use_chat_template=False)
    out_dir = tmp_path / "student_ta_opd"
    res = distill.train_student_ta_opd_on_model(
        student_lm=student,
        student_head_fn=_head(student),
        teacher_cache_path=sf_cache,
        output_dir=out_dir,
        tag="taopdtest",
        base_tag="q08",
        train_target="lora",
        lora_rank=8,
        lora_scale=2.0,
        epochs=6,
        batch_size=4,
        learning_rate=8e-3,
        seed=121701,
        alpha_ce=0.25,
        alpha_fwd_kl=0.25,
        alpha_rev_kl=0.50,
        alpha_dpo=0.20,
        tokenized_dpo_pairs=tok_dpo,
        dataset_rows=sft_rows,
        inject_nonfinite_step=3,
    )

    assert res["skipped_nonfinite_steps"] == 1
    assert res["initial_loss"] is not None and res["final_loss"] is not None
    assert res["final_loss"] < res["initial_loss"] * 0.65, (
        f"Expected clear distillation loss decrease: initial={res['initial_loss']} -> final={res['final_loss']}"
    )

    adapter_file = out_dir / "adapter.safetensors"
    fit_file = out_dir / "fit.json"
    metrics_file = out_dir / "train_metrics.jsonl"
    assert adapter_file.is_file() and fit_file.is_file() and metrics_file.is_file()

    # Verify exact od7_lora.py keys, FP32 dtype, SHA-256 & fit.json schema
    adapter_tensors = load_file(str(adapter_file), device="cpu")
    expected_keys = {
        f"layers.{i}.mlp.{proj}.{ab}"
        for i in range(cfg.num_hidden_layers)
        for proj in ("gate_proj", "up_proj", "down_proj")
        for ab in ("A", "B")
    }
    assert set(adapter_tensors.keys()) == expected_keys
    assert all(t.dtype == torch.float32 and torch.isfinite(t).all().item() for t in adapter_tensors.values())

    fit_meta = json.loads(fit_file.read_text(encoding="utf-8"))
    assert fit_meta["tag"] == "taopdtest"
    assert fit_meta["base"] == "q08"
    assert fit_meta["rank"] == 8
    assert fit_meta["scale"] == 2.0
    assert fit_meta["checkpoint"] == distill.sha256_file(adapter_file)
    for k, v in distill.OD7_POLICY.items():
        assert fit_meta[k] == v

    # Verify opendeaf_motion.cache_embeddings.apply_qwen_mlp_lora loads BOTH unmerged & merged with exact parity
    student_unmerged = distill.TinyQwenLanguageModel(cfg)
    student_unmerged.load_state_dict(base_state)
    student_merged = distill.TinyQwenLanguageModel(cfg)
    student_merged.load_state_dict(base_state)

    info_unmerged = apply_qwen_mlp_lora(student_unmerged, out_dir, merge_lora=False)
    info_merged = apply_qwen_mlp_lora(student_merged, out_dir, merge_lora=True)
    assert info_unmerged["lora_sha256"] == fit_meta["checkpoint"]
    assert info_merged["lora_merged"] is True

    probe_ids = torch.randint(2, cfg.vocab_size, (2, 10))
    with torch.no_grad():
        h_unmerged = student_unmerged(probe_ids).last_hidden_state
        h_merged = student_merged(probe_ids).last_hidden_state
    assert torch.allclose(h_unmerged, h_merged, atol=1e-5, rtol=1e-4)

    # Verify JSONL metrics log has one row per step and marks step 3 as skipped_nonfinite
    metric_lines = [json.loads(line) for line in metrics_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(metric_lines) == res["steps"]
    assert metric_lines[2]["skipped_nonfinite"] is True


# ---------------------------------------------------------------------------
# 3. Pure-PyTorch INT4 Groupwise Quantize -> Pack -> Unpack -> Dequantize
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("shape", "group_size", "min_ratio_vs_fp16"),
    [
        ((512, 1024), 64, 3.70),   # Exact Qwen3.5-0.8B width=1024, group_size=64 -> 3.7647x vs FP16 (7.5294x vs FP32)
        ((512, 1024), 128, 3.85),  # group_size=128 -> 3.8788x vs FP16 (7.7576x vs FP32)
        ((137, 250), 64, 3.50),    # Non-divisible width testing right-padding & exact unpadding
    ],
)
def test_int4_groupwise_quantize_pack_dequantize_roundtrip(
    shape: tuple[int, int], group_size: int, min_ratio_vs_fp16: float
) -> None:
    torch.manual_seed(99)
    weight = torch.randn(shape, dtype=torch.float32) * 0.04
    # Include an all-zero row to verify zero-scale edge case reconstructs to exact 0.0
    weight[0].zero_()

    q = edge_export.quantize_int4_groupwise(weight, group_size=group_size)
    assert q.qweight.dtype == torch.uint8
    assert q.scales.dtype == torch.float16
    assert q.orig_shape == shape

    deq = edge_export.dequantize_int4_groupwise(
        q.qweight, q.scales, orig_shape=shape, group_size=group_size, dtype=torch.float32
    )
    assert deq.shape == weight.shape
    assert torch.isfinite(deq).all().item()
    assert torch.equal(deq[0], torch.zeros_like(deq[0]))

    ratio_fp16 = q.fp16_bytes / q.int4_bytes
    ratio_fp32 = q.fp32_bytes / q.int4_bytes
    assert ratio_fp16 >= min_ratio_vs_fp16, f"Expected >= {min_ratio_vs_fp16}x vs FP16, got {ratio_fp16:.3f}x"
    assert ratio_fp32 >= 2.0 * min_ratio_vs_fp16
    assert q.cos_sim > 0.99, f"Expected cos_sim > 0.99, got {q.cos_sim:.6f}"
    assert q.rel_rmse < 0.14


# ---------------------------------------------------------------------------
# 4. Full End-to-End .opendeaf Offline Edge Bundle Export & Integrity Check
# ---------------------------------------------------------------------------


def test_export_edge_offline_bundle_end_to_end(tmp_path: Path) -> None:
    distill.seed_everything(314)

    # 1. Create synthetic mini 0.8B-style linear planner (2D weights >= 4096 elems for INT4)
    planner_cfg = distill.TinyQwenConfig(
        vocab_size=256,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=4,
    )
    planner = distill.TinyQwenLanguageModel(planner_cfg)
    raw_planner_sd = {k: v.detach().clone() for k, v in planner.state_dict().items()}

    # 2. Create a valid od7_lora adapter on this planner so we verify permanent LoRA folding!
    adapter_dir = tmp_path / "distilled_lora"
    adapter_dir.mkdir()
    lora_tensors: dict[str, torch.Tensor] = {}
    rank = 8
    for idx in range(planner_cfg.num_hidden_layers):
        for proj, (out_f, in_f) in (
            ("gate_proj", (planner_cfg.intermediate_size, planner_cfg.hidden_size)),
            ("up_proj", (planner_cfg.intermediate_size, planner_cfg.hidden_size)),
            ("down_proj", (planner_cfg.hidden_size, planner_cfg.intermediate_size)),
        ):
            lora_tensors[f"layers.{idx}.mlp.{proj}.A"] = torch.randn(rank, in_f, dtype=torch.float32) * 0.05
            lora_tensors[f"layers.{idx}.mlp.{proj}.B"] = torch.randn(out_f, rank, dtype=torch.float32) * 0.05
    adapter_path = adapter_dir / "adapter.safetensors"
    save_file(lora_tensors, str(adapter_path))
    (adapter_dir / "fit.json").write_text(
        json.dumps({"tag": "mini08b", "rank": rank, "scale": 2.0, "checkpoint": edge_export.sha256_file(adapter_path)}),
        encoding="utf-8",
    )

    # Reference merged state dict for accuracy comparison
    expected_merged_sd = {k: v.clone() for k, v in raw_planner_sd.items()}
    edge_export.fold_lora_into_state_dict(expected_merged_sd, adapter_dir)

    # 3. Create mini MotionCFM, MotionVAE, and a tiny synthetic lexicon file
    vae_dir, cfm_dir, _, _ = _make_mini_motion_checkpoints(tmp_path, cond_dim=planner_cfg.hidden_size)
    lex_path = tmp_path / "hksl_mini_lexicon.pt"
    torch.save({"entries": ["你好", "多謝"], "version": 1}, str(lex_path))

    # 4. Run full offline mobile .opendeaf packager
    bundle_dir = tmp_path / "OpenDeaf1-0.8B.opendeaf"
    manifest = edge_export.export_edge_offline_bundle(
        model_name="OpenDeaf-0.8B-Mini",
        output_dir=bundle_dir,
        cfm_dir=cfm_dir,
        vae_dir=vae_dir,
        planner_state_dict=raw_planner_sd,
        planner_config=planner_cfg.to_dict(),
        lora_adapter=adapter_dir,
        group_size=64,
        min_quant_numel=4096,
        quantize_embeddings=True,
        lexicon_bank=lex_path,
        export_onnx=True,
        export_coreml=True,
        export_mlx=True,
    )

    # Verify directory layout
    assert (bundle_dir / "planner" / "model_int4.safetensors").is_file()
    assert (bundle_dir / "planner" / "quantization_config.json").is_file()
    assert (bundle_dir / "planner" / "config.json").is_file()
    assert (bundle_dir / "motion_cfm_fp16.safetensors").is_file()
    assert (bundle_dir / "cfm_config.json").is_file()
    assert (bundle_dir / "motion_vae_fp16.safetensors").is_file()
    assert (bundle_dir / "vae_config.json").is_file()
    assert (bundle_dir / "latent_stats.safetensors").is_file()
    assert (bundle_dir / "lexicon" / "hksl_mini_lexicon.pt").is_file()
    assert (bundle_dir / "bundle_manifest.json").is_file()
    assert (bundle_dir / "MANIFEST.sha256").is_file()

    # Verify FP16 motion weights and FP32 latent_stats
    cfm_fp16 = load_file(str(bundle_dir / "motion_cfm_fp16.safetensors"), device="cpu")
    vae_fp16 = load_file(str(bundle_dir / "motion_vae_fp16.safetensors"), device="cpu")
    stats_fp32 = load_file(str(bundle_dir / "latent_stats.safetensors"), device="cpu")
    assert all(t.dtype == torch.float16 for t in cfm_fp16.values() if t.is_floating_point())
    assert all(t.dtype == torch.float16 for t in vae_fp16.values() if t.is_floating_point())
    assert stats_fp32["latent_mean"].dtype == torch.float32
    assert stats_fp32["latent_std"].dtype == torch.float32

    # Verify INT4 packed planner weights, compression ratios, and LoRA-merged dequantization parity
    planner_int4 = load_file(str(bundle_dir / "planner" / "model_int4.safetensors"), device="cpu")
    assert "layers.0.mlp.gate_proj.weight.qweight" in planner_int4
    assert planner_int4["layers.0.mlp.gate_proj.weight.qweight"].dtype == torch.uint8
    assert planner_int4["layers.0.mlp.gate_proj.weight.scales"].dtype == torch.float16

    qsum = manifest["components"]["planner"]["quantization"]
    assert qsum["num_quantized_tensors"] >= 15  # embed_tokens + 2 layers x (4 attn + 3 mlp) = 15
    assert qsum["compression_vs_fp16"] > 3.5
    assert qsum["compression_vs_fp32"] > 7.0
    assert qsum["mean_cos_sim"] > 0.99
    assert manifest["components"]["planner"]["lora_merged"] is True

    reconstructed_sd = edge_export.dequantize_planner_state_dict(bundle_dir / "planner", dtype=torch.float32)
    assert set(reconstructed_sd.keys()) == set(expected_merged_sd.keys())
    for k, ref_w in expected_merged_sd.items():
        got_w = reconstructed_sd[k]
        assert got_w.shape == ref_w.shape
        if ref_w.ndim == 2 and ref_w.numel() >= 4096:
            cos = float(F.cosine_similarity(got_w.flatten(), ref_w.flatten(), dim=0).item())
            assert cos > 0.99, f"Low INT4 dequant cosine sim on {k}: {cos}"

    # Verify LoRA delta was truly folded (gate_proj reconstructed closer to merged than raw)
    gate_key = "layers.0.mlp.gate_proj.weight"
    err_merged = float((reconstructed_sd[gate_key] - expected_merged_sd[gate_key]).square().mean().item())
    err_unmerged = float((reconstructed_sd[gate_key] - raw_planner_sd[gate_key]).square().mean().item())
    assert err_merged < err_unmerged

    # Verify disk budget & total compression vs FP32
    budget = manifest["disk_budget"]
    assert budget["within_budget"] is True
    assert budget["planner_int4_mb"] > 0.0
    assert budget["cfm_fp16_mb"] > 0.0
    assert budget["vae_fp16_mb"] > 0.0
    assert budget["lexicon_mb"] > 0.0
    assert budget["total_bundle_mb"] < budget["uncompressed_fp32_mb"]
    assert budget["total_compression_vs_fp32"] > 2.5

    # Verify optional exports gracefully skip when missing (never crash!)
    opt = manifest["optional_exports"]
    if importlib.util.find_spec("mlx_lm") is None:
        assert opt["mlx_int4"]["status"] == "skipped_missing_optional_dep"
    if importlib.util.find_spec("onnx") is None:
        assert opt["onnx_fp16"]["status"] == "skipped_missing_optional_dep"
    if importlib.util.find_spec("coremltools") is None:
        assert opt["coreml_fp16"]["status"] == "skipped_missing_optional_dep"

    # Verify MANIFEST.sha256 passes cleanly AND catches tampering
    verified = edge_export.verify_edge_bundle_manifest(bundle_dir)
    assert verified["verified"] is True
    assert verified["verified_files"] >= 10

    tamper_target = bundle_dir / "motion_vae_fp16.safetensors"
    orig_bytes = tamper_target.read_bytes()
    tamper_target.write_bytes(orig_bytes[:-1] + bytes([orig_bytes[-1] ^ 0xFF]))
    with pytest.raises(ValueError, match="checksum mismatch"):
        edge_export.verify_edge_bundle_manifest(bundle_dir)


# ---------------------------------------------------------------------------
# 5. Mobile Traceable Wrappers & CLI Dry-Run Smoke Tests
# ---------------------------------------------------------------------------


def test_mobile_traceable_wrappers_match_native_modules(tmp_path: Path) -> None:
    torch.manual_seed(7)
    _, _, vae, head = _make_mini_motion_checkpoints(tmp_path, cond_dim=64)
    vae.eval()
    head.eval()

    mean = torch.linspace(-0.1, 0.1, 32)
    std = torch.linspace(0.9, 1.1, 32)
    vae_wrap = edge_export.MotionVAEDecodeWrapper(vae, latent_mean=mean, latent_std=std).eval()
    cfm_wrap = edge_export.CFMVelocityStepWrapper(head).eval()

    z = torch.randn(1, 6, 32)
    with torch.no_grad():
        r_w, rot_w, f_w = vae_wrap(z)
        dec = vae.decode(z * std + mean)
    assert torch.allclose(r_w, dec.root_xyz, atol=1e-6)
    assert torch.allclose(rot_w, dec.rot6d, atol=1e-6)
    assert torch.allclose(f_w, dec.face_weights, atol=1e-6)

    x_t = torch.randn(1, 6, 32)
    t = torch.tensor([0.25])
    cond = torch.randn(1, 10, 64)
    dur = torch.tensor([18.0])
    disc = torch.zeros(1, 128)
    step = torch.tensor([0.25])
    with torch.no_grad():
        v_w = cfm_wrap(x_t, t, cond, dur, disc, step)
        v_ref = head(x_t, t, cond, dur, discourse_state=disc, step_size=step)
    assert torch.allclose(v_w, v_ref, atol=1e-6)


def test_distill_cli_dry_run_synthetic(tmp_path: Path) -> None:
    out_dir = tmp_path / "cli_dry_run"
    rc = distill.main(["--dry-run-synthetic", "--output-dir", str(out_dir), "--max-steps", "8", "--seed", "123"])
    assert rc == 0
    assert (out_dir / "teacher_topk.safetensors").is_file()
    assert (out_dir / "student_lora" / "adapter.safetensors").is_file()
    assert (out_dir / "student_lora" / "fit.json").is_file()
    assert (out_dir / "student_lora" / "train_metrics.jsonl").is_file()

    # Verify fit.json source hashes match eval/probes/odq/od7_lora.py revision() exactly
    odq_dir = Path(__file__).resolve().parents[3] / "eval" / "probes" / "odq"
    if odq_dir.is_dir():
        fit_meta = json.loads((out_dir / "student_lora" / "fit.json").read_text(encoding="utf-8"))
        for fname in ("od7_lora.py", "od7_fit.py", "odq_quant.py", "od7_core.py", "od7_model.py"):
            assert fit_meta["source"][fname] == distill.sha256_file(odq_dir / fname)


def test_export_edge_cli_state_dict_and_verify_only(tmp_path: Path) -> None:
    distill.seed_everything(55)
    planner_cfg = distill.TinyQwenConfig(
        vocab_size=256,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=1,
        num_attention_heads=4,
    )
    planner = distill.TinyQwenLanguageModel(planner_cfg)
    planner_src = tmp_path / "planner_src"
    planner_src.mkdir()
    save_file(planner.state_dict(), str(planner_src / "model.safetensors"))
    (planner_src / "config.json").write_text(json.dumps(planner_cfg.to_dict()), encoding="utf-8")

    vae_dir, cfm_dir, _, _ = _make_mini_motion_checkpoints(tmp_path, cond_dim=128)
    bundle_dir = tmp_path / "OpenDeaf-0.8B-CLI.opendeaf"

    rc = edge_export.main(
        [
            "--model-name", "OpenDeaf-0.8B-CLI",
            "--base-planner", str(planner_src),
            "--planner-backend", "state_dict",
            "--cfm-dir", str(cfm_dir),
            "--vae-dir", str(vae_dir),
            "--output-dir", str(bundle_dir),
            "--group-size", "128",
        ]
    )
    assert rc == 0
    assert (bundle_dir / "MANIFEST.sha256").is_file()

    rc_verify = edge_export.main(["--output-dir", str(bundle_dir), "--verify-only"])
    assert rc_verify == 0

