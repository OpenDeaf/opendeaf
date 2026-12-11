"""Language-conditioned, planner-only Qwen LoRA. No sign rules enter model inference."""

from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path

import torch

FORMAT_VERSION = 1
PROMPT_VERSION = "ordered-units-v1"
ID_RE = re.compile(r"[A-Za-z][A-Za-z0-9_-]*")
SPECIAL = re.compile(r"<\|[^\n]*?\|>|</?think>")


def file_sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as infile:
        for chunk in iter(lambda: infile.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_catalog(path: Path) -> dict:
    catalog = json.loads(path.read_text(encoding="utf8"))
    units = catalog.get("units")
    if not isinstance(units, dict) or not units or not isinstance(catalog.get("language"), str):
        raise ValueError("Expected a language and nonempty units in planner catalog")
    for code, unit in units.items():
        if (
            not ID_RE.fullmatch(code)
            or not isinstance(unit.get("description"), str)
            or not unit["description"].strip()
        ):
            raise ValueError(f"Invalid planner catalog unit: {code!r}")
    return catalog


def with_motion_bindings(catalog: dict, pack_path: Path | None, catalog_sha: str) -> dict:
    """Keep model meanings independent of locally licensed motion references."""
    result = dict(catalog, units={k: {"description": u["description"]} for k, u in catalog["units"].items()},
                  renderable_plans=[])
    result.setdefault("isolated_meanings", [v[0] for v in catalog.get("renderable_plans", []) if len(v) == 1])
    if not pack_path:
        return result
    pack = json.loads(Path(pack_path).read_text(encoding="utf8"))
    if (pack.get("schema") != "opendeaf.motion-bindings.v1" or pack.get("language") != catalog["language"]
            or pack.get("semantic_catalog_sha256") != catalog_sha or not isinstance(pack.get("units"), dict)):
        raise ValueError("Incompatible motion binding pack or semantic catalog")
    used_forms = set()
    for code, data in pack["units"].items():
        if (code not in result["units"] or not isinstance(data, dict) or
                any(not isinstance(data.get(k), str) or not data[k].strip() for k in ("key", "clip_id"))):
            raise ValueError("Invalid motion binding identifier")
        forms = data.get("source_forms")
        if not isinstance(forms, list) or not forms or any(not isinstance(t, str) or not t.strip() for t in forms):
            raise ValueError("Motion binding needs complete source expressions")
        if used_forms.intersection(forms) or len(forms) != len(set(forms)):
            raise ValueError("Ambiguous source expression in motion binding pack")
        used_forms.update(forms)
        result["units"][code].update(key=data["key"], clip_id=data["clip_id"], source_forms=forms, renderable=True)
        result["renderable_plans"].append([code])
    return result


def resolve_base(base_model: str, revision: str) -> Path:
    if not re.fullmatch(r"[a-f0-9]{40}", revision):
        raise ValueError("Pass the full base model revision")
    local = Path(base_model).expanduser()
    if local.is_dir():
        return local
    from huggingface_hub import snapshot_download

    return Path(
        snapshot_download(
            repo_id=base_model,
            revision=revision,
            allow_patterns=["*.json", "*.safetensors", "*.txt", "*.jinja", "*.model"],
        )
    )


def base_fingerprints(base: Path) -> dict[str, str]:
    """Identify the actual local backbone and tokenizer, including offline overrides."""
    index = base / "model.safetensors.index.json"
    if index.is_file():
        shards = set(json.loads(index.read_text())["weight_map"].values())
    else:
        shards = {"model.safetensors"}
    if not shards or any(Path(name).name != name for name in shards):
        raise ValueError("Invalid base model shard names")
    files = set(shards) | {"config.json", "tokenizer_config.json"}
    files.update(
        name
        for name in (
            "model.safetensors.index.json",
            "generation_config.json",
            "tokenizer.json",
            "vocab.json",
            "merges.txt",
            "tokenizer.model",
            "chat_template.jinja",
            "added_tokens.json",
            "special_tokens_map.json",
        )
        if (base / name).is_file()
    )
    return {name: file_sha(base / name) for name in sorted(files)}


def load_backbone(base: Path, device: str):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dtype = torch.bfloat16 if torch.device(device).type == "cuda" else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(base, local_files_only=True, padding_side="left")
    if tokenizer.eos_token_id is None:
        raise ValueError("The planner tokenizer requires EOS")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        base,
        local_files_only=True,
        use_safetensors=True,
        torch_dtype=dtype,
        attn_implementation="sdpa",
        device_map={"": device},
    )
    return model, tokenizer


def instruction(catalog: dict) -> str:
    options = "\n".join(f"{unit} {details['description']}" for unit, details in catalog["units"].items())
    return (
        f"Translate the entire utterance into an ordered {catalog['language']} plan. "
        "Output only the exact unit codes separated by spaces. Preserve every meaning. "
        "If any part is unsupported or ambiguous, output ? alone.\n" + options
    )


def prompt_tokens(tokenizer, system: str, text: str) -> list[int]:
    formatted = tokenizer.apply_chat_template(
        [{"role": "system", "content": system}, {"role": "user", "content": text}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    return tokenizer.encode(formatted, add_special_tokens=False)


def decode_plan(raw: str, units: dict) -> tuple[str, ...] | None:
    if not raw or raw == "?":
        return None
    codes = tuple(raw.split(" "))
    return codes if all(code in units for code in codes) else None


class LearnedPlanner:
    """Own the adapted backbone separately from the frozen motion caption encoder."""

    def __init__(self, model, tokenizer, catalog: dict, manifest: dict):
        self.model = model
        self.tokenizer = tokenizer
        self.catalog = catalog
        self.manifest = manifest
        self.system = instruction(catalog)

    @classmethod
    def load(cls, adapter_dir, *, base_model=None, device="cuda", bindings=None):
        from peft import PeftModel

        root = Path(adapter_dir)
        manifest = json.loads((root / "planner_manifest.json").read_text())
        if manifest["format_version"] != FORMAT_VERSION or manifest["prompt_version"] != PROMPT_VERSION:
            raise ValueError("Incompatible learned planner format")
        for filename in ("adapter_model.safetensors", "adapter_config.json", "catalog.json"):
            if file_sha(root / filename) != manifest["files"][filename]:
                raise ValueError(f"Planner artifact hash mismatch: {filename}")
        catalog = with_motion_bindings(read_catalog(root / "catalog.json"),
                                       bindings or os.getenv("OPENDEAF_V3_PLANNER_BINDINGS"),
                                       manifest["files"]["catalog.json"])
        base = resolve_base(str(base_model or manifest["base_id"]), manifest["base_revision"])
        if base_fingerprints(base) != manifest["base_files"]:
            raise ValueError("Planner base model or tokenizer differs from training")
        model, tokenizer = load_backbone(base, device)
        adapted = PeftModel.from_pretrained(model, str(root), is_trainable=False).eval()
        return cls(adapted, tokenizer, catalog, manifest)

    @torch.inference_mode()
    def predict_batch(self, texts: list[str], language: str) -> list[tuple[str, str]]:
        """Return (raw answer, status); invalid/overlong output cannot become a partial plan."""
        answers = [("", "input") for _ in texts]
        if language != self.catalog["language"]:
            return answers
        prompts, locations = [], []
        for idx, text in enumerate(texts):
            if not isinstance(text, str) or not text.strip() or len(text) > 8192 or SPECIAL.search(text):
                continue
            ids = prompt_tokens(self.tokenizer, self.system, text)
            if len(ids) <= self.manifest["max_input_tokens"]:
                prompts.append(ids)
                locations.append(idx)
        if not prompts:
            return answers
        batch = self.tokenizer.pad({"input_ids": prompts}, padding=True, return_tensors="pt").to(
            self.model.device
        )
        width = batch["input_ids"].shape[1]
        eos = self.tokenizer.eos_token_id
        generated = self.model.generate(
            **batch,
            max_new_tokens=self.manifest["max_new_tokens"],
            do_sample=False,
            num_beams=1,
            eos_token_id=eos,
            pad_token_id=self.tokenizer.pad_token_id,
            use_cache=True,
        )
        for idx, tokens in zip(locations, generated[:, width:].tolist()):
            ended = eos in tokens
            raw = self.tokenizer.decode(
                tokens[: tokens.index(eos)] if ended else tokens, skip_special_tokens=False
            ).strip()
            status = "invalid"
            if ended:
                if raw == "?":
                    status = "abstain"
                elif decode_plan(raw, self.catalog["units"]) is not None:
                    status = "ok"
            answers[idx] = (raw, status)
        return answers

    def plan(self, text: str, language: str = "hksl") -> tuple[str, ...] | None:
        raw, status = self.predict_batch([text], language)[0]
        return decode_plan(raw, self.catalog["units"]) if status == "ok" else None


def main() -> None:
    """Print the learned plan and whether the local catalog defines a motion realization."""
    import argparse

    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("text", nargs="+", help="One or more complete utterances")
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--base-model", help="An offline copy of the pinned Qwen snapshot")
    parser.add_argument("--language", default="hksl")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    planner = LearnedPlanner.load(args.adapter, base_model=args.base_model, device=args.device)
    predictions = planner.predict_batch(args.text, args.language)
    for source, (raw, status) in zip(args.text, predictions, strict=True):
        units = list(decode_plan(raw, planner.catalog["units"]) or ()) if status == "ok" else []
        print(json.dumps({"text": source, "status": status, "units": units,
                          "has_catalog_motion": bool(units) and units in planner.catalog["renderable_plans"]},
                         ensure_ascii=False))


if __name__ == "__main__":
    main()
