"""Build a random-access caption cache with one SQLite row per clip."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sqlite3
import tempfile
from pathlib import Path

import torch
import torch.nn.functional as F

from .dataset import conditioning_prompt, index_clips


def resolve_device(device):
    return torch.device(("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device)


DTYPES = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}


class CaptionEncoder:
    """The cache builder and serving engine share tokenization, truncation and pooling."""
    def __init__(self, model_name, backend, *, max_text_len, device, dtype, cond_dim=128,
                 local_files_only=False):
        self.backend, self.model_name = backend, model_name
        self.device, self.max_text_len = resolve_device(device), max_text_len
        if max_text_len < 1 or cond_dim < 1 or dtype not in DTYPES:
            raise ValueError("Invalid caption encoder dimensions or dtype")
        self.storage_dtype = DTYPES[dtype] if dtype != "float32" else torch.float16
        self.cond_dim = cond_dim
        if backend == "hashed_test":
            return
        if backend != "hf":
            raise ValueError(f"Unknown text encoder backend {backend!r}")
        from transformers import AutoModel, AutoTokenizer

        def load_local_first(cls, **kwargs):
            try:
                return cls.from_pretrained(model_name, local_files_only=True, **kwargs)
            except OSError:
                if local_files_only:
                    raise
                return cls.from_pretrained(model_name, **kwargs)

        self.tokenizer = load_local_first(AutoTokenizer)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "right"
        compute_dtype = DTYPES[dtype] if self.device.type != "cpu" else torch.float32
        self.model = load_local_first(AutoModel, torch_dtype=compute_dtype).to(self.device).eval()
        self.model.requires_grad_(False)
        if hasattr(self.model.config, "use_cache"):
            self.model.config.use_cache = False
        self.cond_dim = self.model.config.hidden_size

    def _hashed_tokens(self, prompt):
        # One vector per character. Hash its trailing 1/2/3-grams and add a position signal.
        prompt = prompt[:self.max_text_len]
        frequencies = torch.exp(-torch.arange(self.cond_dim, dtype=torch.float32) / self.cond_dim * 8)
        rows = []
        for i in range(len(prompt)):
            phases = []
            for width in range(1, min(i + 1, 3) + 1):
                digest = hashlib.blake2s(prompt[i + 1 - width:i + 1].encode(), digest_size=4).digest()
                phases.append(int.from_bytes(digest, "little") % 65521)
            phase = torch.tensor(phases)[:, None] * frequencies
            rows.append(phase.sin().sum(0) + 0.1 * ((i + 1) * frequencies).cos())
        return torch.stack(rows)

    @torch.no_grad()
    def encode(self, prompts):
        if self.backend == "hashed_test":
            tokens = [self._hashed_tokens(p) for p in prompts]
        else:
            batch = self.tokenizer(prompts, return_tensors="pt", padding=True, truncation=True,
                                   max_length=self.max_text_len).to(self.device)
            hidden = self.model(**batch, return_dict=True).last_hidden_state
            tokens = [row[mask.bool()] for row, mask in zip(hidden, batch.attention_mask)]
        return [(row.to(device="cpu", dtype=self.storage_dtype).contiguous(),
                 F.normalize(row.float().mean(0), dim=0).cpu()) for row in tokens]


def _blob(tensor):
    return tensor.contiguous().view(torch.uint8).numpy().tobytes()


def build_embedding_cache(shard_paths, output_path, *, model_name_or_path="Qwen/Qwen3-4B",
                          backend="hf", max_text_len=64, batch_size=16, device="auto",
                          dtype="bfloat16", local_files_only=False, cond_dim=128):
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    records = index_clips(shard_paths)
    if not records:
        raise ValueError("No caption records in the supplied shards")
    encoder = CaptionEncoder(model_name_or_path, backend, max_text_len=max_text_len, device=device,
                             dtype=dtype, local_files_only=local_files_only, cond_dim=cond_dim)
    meta = dict(model_name=str(model_name_or_path) if backend == "hf" else "hashed_test",
                backend=backend, max_text_len=max_text_len, cond_dim=encoder.cond_dim,
                dtype=str(encoder.storage_dtype).split(".")[-1], encoder_dtype=dtype, count=len(records), version=1)
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        tmp_path = Path(tmp.name)
    try:
        db = sqlite3.connect(tmp_path)
        try:
            db.execute("CREATE TABLE metadata (payload TEXT NOT NULL)")
            db.execute("INSERT INTO metadata VALUES (?)", (json.dumps(meta),))
            db.execute("CREATE TABLE clips (id TEXT PRIMARY KEY, prompt TEXT, length INTEGER, tokens BLOB, pooled BLOB)")
            for start in range(0, len(records), batch_size):
                rows = records[start:start + batch_size]
                prompts = [conditioning_prompt(r.meta, r.text) for r in rows]
                for record, prompt, (tokens, pooled) in zip(rows, prompts, encoder.encode(prompts), strict=True):
                    db.execute("INSERT INTO clips VALUES (?,?,?,?,?)", (
                        record.meta["clip_id"], prompt, len(tokens), _blob(tokens), _blob(pooled)))
            db.commit()
        finally:
            db.close()
        os.replace(tmp_path, path)
    finally:
        tmp_path.unlink(missing_ok=True)
    return meta


class EmbeddingCache:
    def __init__(self, path):
        self.path = Path(path).resolve()
        self._db = self._pid = None
        self.metadata = json.loads(self._connect().execute("SELECT payload FROM metadata").fetchone()[0])

    def __getstate__(self):
        return {**self.__dict__, "_db": None, "_pid": None}

    def _connect(self):
        if self._pid != os.getpid():
            if self._db is not None:
                self._db.close()
            self._db = sqlite3.connect(self.path.as_uri() + "?mode=ro", uri=True)
            self._pid = os.getpid()
        return self._db

    def get(self, clip_id, *, prompt=None):
        row = self._connect().execute("SELECT prompt,length,tokens,pooled FROM clips WHERE id=?", (clip_id,)).fetchone()
        if row is None:
            raise KeyError(f"Missing cached caption for {clip_id}")
        saved_prompt, length, tokens, pooled = row
        if prompt is not None and saved_prompt != prompt:
            raise ValueError(f"Caption changed since caching for {clip_id}")
        # Every stored token is valid. Padding exists only in collated batches.
        tokens = torch.frombuffer(bytearray(tokens), dtype=DTYPES[self.metadata["dtype"]])
        return dict(cond_tokens=tokens.view(length, self.metadata["cond_dim"]),
                    cond_mask=torch.ones(length, dtype=torch.bool),
                    pooled_embedding=torch.frombuffer(bytearray(pooled), dtype=torch.float32))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shards", nargs="+", required=True)
    parser.add_argument("--output", "--output-path", required=True)
    parser.add_argument("--model-name-or-path", default="Qwen/Qwen3-4B")
    parser.add_argument("--backend", choices=("hf", "hashed_test"), default="hf")
    parser.add_argument("--max-text-len", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--cond-dim", type=int, default=128, help="Hashed test encoder width")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--dtype", choices=DTYPES, default="bfloat16")
    parser.add_argument("--local-files-only", action="store_true")
    args = vars(parser.parse_args())
    print(json.dumps(build_embedding_cache(args.pop("shards"), args.pop("output"), **args)))


if __name__ == "__main__":
    main()
