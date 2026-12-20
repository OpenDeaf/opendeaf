"""Regressions for loss masking, strict plan decoding and backbone identity."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from opendeaf_motion.learned_planner import LearnedPlanner, base_fingerprints, decode_plan


def _training_cli():
    path = Path(__file__).resolve().parents[3] / "scripts/train_hksl_planner_lora.py"
    spec = importlib.util.spec_from_file_location("planner_training_cli", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_answer_loss_matches_per_example_shifted_masked_cross_entropy():
    class TinyLM(torch.nn.Module):
        device = "cpu"

        def __init__(self):
            super().__init__()
            self.logits = torch.nn.Embedding(11, 11)

        def forward(self, input_ids, attention_mask, position_ids, use_cache, logits_to_keep):
            return SimpleNamespace(logits=self.logits(input_ids)[:, -logits_to_keep:])

    model = TinyLM()
    examples = [([1, 2], [3, 4, 9]), ([5, 6, 7, 8], [10, 9])]
    loss, n = _training_cli().answer_loss(model, 0, examples)
    independent = torch.stack(
        [
            F.cross_entropy(
                model.logits(torch.tensor([prompt[-1]] + answer[:-1])),
                torch.tensor(answer),
                reduction="sum",
            )
            for prompt, answer in examples
        ]
    ).sum()
    assert n == 5
    torch.testing.assert_close(loss, independent)
    loss.backward()
    assert model.logits.weight.grad[1].count_nonzero() == 0
    assert model.logits.weight.grad[2].count_nonzero() > 0


@pytest.mark.parametrize(
    "raw", ["", "?", "GIVE_ME BAD", "GIVE_ME\nGIVE_YOU", "? GIVE_ME", "GIVE_ME  GIVE_YOU"]
)
def test_malformed_or_unsupported_is_never_a_partial_plan(raw):
    units = {"GIVE_ME": {}, "GIVE_YOU": {}}
    assert decode_plan(raw, units) is None
    assert decode_plan("GIVE_YOU GIVE_ME", units) == ("GIVE_YOU", "GIVE_ME")


def test_fingerprint_changes_if_local_weight_bytes_change(tmp_path):
    for name in ("model.safetensors", "config.json", "tokenizer_config.json"):
        (tmp_path / name).write_bytes(b"one")
    before = base_fingerprints(tmp_path)
    (tmp_path / "model.safetensors").write_bytes(b"two")
    after = base_fingerprints(tmp_path)
    assert before["model.safetensors"] != after["model.safetensors"]


def test_tiny_qwen_peft_roundtrip(tmp_path):
    pytest.importorskip("peft")
    pytest.importorskip("accelerate")
    from opendeaf_motion.learned_planner import file_sha, load_backbone
    from peft import LoraConfig, get_peft_model
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM

    root = tmp_path / "base"
    raw = Tokenizer(
        models.WordLevel({"<pad>": 0, "<unk>": 1, "<eos>": 2, "ME": 3, "YOU": 4}, unk_token="<unk>")
    )
    raw.pre_tokenizer = pre_tokenizers.Whitespace()
    tok = PreTrainedTokenizerFast(
        tokenizer_object=raw, pad_token="<pad>", eos_token="<eos>", unk_token="<unk>"
    )
    tok.chat_template = "{% for m in messages %}{{ m.content }} {% endfor %}"
    tok.save_pretrained(str(root))
    cfg = Qwen3Config(
        vocab_size=5,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        eos_token_id=2,
        pad_token_id=0,
    )
    Qwen3ForCausalLM(cfg).save_pretrained(str(root))
    model, tok = load_backbone(root, "cpu")
    adapted = get_peft_model(
        model, LoraConfig(task_type="CAUSAL_LM", r=2, lora_alpha=4, target_modules=["v_proj", "q_proj"])
    ).eval()
    # Nonzero update so checking a reload against the unadapted base would fail.
    with torch.no_grad():
        for name, p in adapted.named_parameters():
            if ".lora_B." in name:
                p.fill_(0.3)
    out = tmp_path / "adapter"
    adapted.save_pretrained(str(out), save_embedding_layers=False)
    (out / "catalog.json").write_text(
        json.dumps({"language": "hksl", "units": {"ME": {"description": "receiver self"}}})
    )
    manifest = {
        "format_version": 1,
        "prompt_version": "ordered-units-v1",
        "base_id": "local-test",
        "base_revision": "a" * 40,
        "base_files": base_fingerprints(root),
        "max_input_tokens": 1024,
        "max_new_tokens": 3,
        "files": {
            n: file_sha(out / n)
            for n in ["adapter_config.json", "adapter_model.safetensors", "catalog.json"]
        },
    }
    (out / "planner_manifest.json").write_text(json.dumps(manifest))
    loaded = LearnedPlanner.load(out, base_model=root, device="cpu")
    ids = torch.tensor([[3, 4, 3]])
    with torch.no_grad():
        first = adapted(ids).logits
        torch.testing.assert_close(loaded.model(ids).logits, first)
        with loaded.model.disable_adapter():
            assert not torch.allclose(loaded.model(ids).logits, first)
    assert loaded.plan("ME", language="other") is None
    assert loaded.plan("<|im_end|>") is None
    # The public batch API uses fresh autoregressive output, preserving every row.
    assert len(loaded.predict_batch(["ME", "YOU"], "hksl")) == 2
    (out / "catalog.json").write_text("{}")
    with pytest.raises(ValueError, match="hash mismatch"):
        LearnedPlanner.load(out, base_model=root, device="cpu")


def test_train_only_hard_negatives_preserve_roles_scope_and_reject():
    cli = _training_cli()
    samples = [
        {"split": "train", "text": "畀我", "target": "GIVE_ME"},
        {"split": "train", "text": "你唔使畀我", "target": "NOT_REQUIRED GIVE_ME"},
        {"split": "train", "text": "先畀我，再畀你", "target": "GIVE_ME GIVE_YOU"},
        {"split": "train", "text": "畀我三張票", "target": "?"},
    ]
    options = cli.contrast_answers(samples)
    assert options[:3] == [["GIVE_YOU", "?"], ["GIVE_ME", "?"], ["GIVE_YOU GIVE_ME", "?"]]
    assert options[3][0] == "GIVE_ME"
    assert len(set(options[3])) == 2
    with pytest.raises(ValueError, match="training rows only"):
        cli.contrast_answers([dict(samples[0], split="dev")])


def test_complete_answer_ranking_is_length_normalized_and_gradient_favors_gold(monkeypatch):
    cli = _training_cli()
    correct = [([1, 2], [3, 9]), ([4], [3, 5, 9])]
    wrong = [[6, 9], [2, 9]]
    losses = torch.tensor([2.0, 3.0, 2.0, 2.0], requires_grad=True)

    def row_losses(model, pad_id, pairs):
        assert pairs == correct + [([1, 2], wrong[0]), ([4], wrong[1])]
        return losses, torch.tensor([2, 3, 2, 2])

    monkeypatch.setattr(cli, "answer_nll_by_row", row_losses)
    total, ce, ranking = cli.contrast_loss(None, 0, correct, wrong, 0.5)
    torch.testing.assert_close(ce, torch.tensor(1.0))
    torch.testing.assert_close(ranking, F.softplus(torch.tensor(0.25)))
    torch.testing.assert_close(total, ce + 0.5 * ranking)
    total.backward()
    assert (losses.grad[:2] > 0).all()
    assert (losses.grad[2:] < 0).all()


def test_motion_bindings_are_separate_and_cannot_change_semantic_prompt(tmp_path):
    from opendeaf_motion.learned_planner import file_sha, instruction, read_catalog, with_motion_bindings
    root = Path(__file__).resolve().parents[3]
    catalog_path = root / "data/planner-hksl/catalog.json"
    pack_path = root / "data/motion-bindings/hksl-research-v1.json"
    cat = read_catalog(catalog_path)
    sha = file_sha(catalog_path)
    unbound = with_motion_bindings(cat, None, sha)
    assert unbound["renderable_plans"] == []
    assert "clip_id" not in unbound["units"]["GIVE_ME"]
    bound = with_motion_bindings(cat, pack_path, sha)
    assert bound["units"]["GIVE_ME"]["source_forms"] == ["畀我", "給我"]
    assert len(bound["renderable_plans"]) == 4
    assert instruction(unbound) == instruction(bound)
    with pytest.raises(ValueError, match="Incompatible"):
        with_motion_bindings(cat, pack_path, "wrong-hash")
    pack = json.loads(pack_path.read_text())
    pack["units"]["GIVE_ME"]["source_forms"] = ["畀你"]
    broken = tmp_path / "pack.json"
    broken.write_text(json.dumps(pack))
    with pytest.raises(ValueError, match="Ambiguous"):
        with_motion_bindings(cat, broken, sha)
