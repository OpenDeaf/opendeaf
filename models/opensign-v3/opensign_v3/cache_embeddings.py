"""Build a random-access caption cache with optional paired Phase 2 prompts."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sqlite3
import tempfile
import threading
from contextlib import closing
from itertools import islice
from pathlib import Path

import torch
import torch.nn.functional as F

from .dataset import CaptionMode, CaptionSampling, _caption_options, conditioning_prompt, index_clips


def resolve_device(device):
    return torch.device(("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device)


DTYPES = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}
CACHE_SCHEMA_VERSION = 2
PAIRED_CACHE_VERSION = 3


class CaptionEncoder:
    """The cache builder and serving engine share tokenization, truncation and pooling."""
    def __init__(self, model_name, backend, *, max_text_len, device, dtype, cond_dim=128,
                 local_files_only=False):
        self.backend, self.model_name = backend, model_name
        self.device, self.max_text_len = resolve_device(device), max_text_len
        if max_text_len < 1 or cond_dim < 1 or dtype not in DTYPES:
            raise ValueError("Invalid caption encoder dimensions or dtype")
        self.storage_dtype = DTYPES[dtype]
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
                          dtype="bfloat16", local_files_only=False, cond_dim=128, manifest=None,
                          release_track=None, caption_mode: CaptionMode | None = None,
                          include_language_prefix: bool = False, caption_sampling: CaptionSampling = "priority"):
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    prefix = _caption_options(caption_mode, include_language_prefix, caption_sampling)
    version = PAIRED_CACHE_VERSION if prefix or caption_sampling == "random_dual" else CACHE_SCHEMA_VERSION
    records = index_clips(shard_paths, release_track=release_track, require_valid_caption=True, manifest=manifest)
    if not records:
        raise ValueError("No caption records in the supplied shards")
    encoder = CaptionEncoder(model_name_or_path, backend, max_text_len=max_text_len, device=device,
                             dtype=dtype, local_files_only=local_files_only, cond_dim=cond_dim)
    meta = dict(model_name=str(model_name_or_path) if backend == "hf" else "hashed_test",
                backend=backend, max_text_len=max_text_len, cond_dim=encoder.cond_dim,
                dtype=dtype, pooled_dtype="float32", encoder_dtype=dtype, count=len(records),
                version=version, schema_version=version)
    if version == PAIRED_CACHE_VERSION:
        meta.update(include_language_prefix=prefix, caption_sampling=caption_sampling)

    def caption_rows():
        for record in records:
            prompts = (conditioning_prompt(record.meta, text, include_language_prefix=prefix, caption_field=field)
                       for field, text in record.caption_choices(caption_sampling))
            for prompt in dict.fromkeys(prompts):
                yield record.meta["clip_id"], prompt

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        tmp_path = Path(tmp.name)
    try:
        with closing(sqlite3.connect(tmp_path, timeout=5)) as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.execute("CREATE TABLE metadata (payload TEXT NOT NULL)")
            db.execute("INSERT INTO metadata VALUES (?)", (json.dumps(meta),))
            paired = version == PAIRED_CACHE_VERSION
            # Give v3 a persistent insertion order so get(id) always resolves to
            # the priority caption, including after a SQLite VACUUM.
            key = "ordinal INTEGER PRIMARY KEY, id TEXT NOT NULL" if paired else "id TEXT PRIMARY KEY"
            unique = ", UNIQUE(id, prompt)" if paired else ""
            db.execute(f"""CREATE TABLE clips ({key}, prompt TEXT NOT NULL, length INTEGER NOT NULL,
                       tokens BLOB NOT NULL, pooled BLOB NOT NULL, dtype TEXT NOT NULL, schema_version INTEGER NOT NULL{unique})""")
            pending = caption_rows()
            while rows := list(islice(pending, batch_size)):
                embeddings = encoder.encode([prompt for _, prompt in rows])
                for (clip_id, prompt), (tokens, pooled) in zip(rows, embeddings, strict=True):
                    db.execute("INSERT INTO clips(id,prompt,length,tokens,pooled,dtype,schema_version) VALUES (?,?,?,?,?,?,?)", (
                        clip_id, prompt, len(tokens), _blob(tokens), _blob(pooled), dtype, version))
            db.commit()
        try:
            os.link(tmp_path, path)  # Publish a fully checkpointed first generation atomically.
        except FileExistsError:
            # Replacing a live WAL inode can pair a new database with the previous
            # generation's -wal/-shm. Let SQLite publish the rebuild in one transaction.
            with closing(sqlite3.connect(tmp_path)) as src, closing(sqlite3.connect(path, timeout=5)) as dst:
                dst.execute("PRAGMA journal_mode=WAL")
                src.backup(dst)
    finally:
        tmp_path.unlink(missing_ok=True)
    return meta


class EmbeddingCache:
    def __init__(self, path):
        self.path = Path(path).resolve()
        self._local = threading.local()
        try:
            db = self._connect()
            self._metadata_json, = db.execute("SELECT payload FROM metadata").fetchone()
            self.metadata = json.loads(self._metadata_json)
            self._version = self.metadata.get("schema_version", self.metadata.get("version"))
            if type(self._version) is not int or self._version not in (1, CACHE_SCHEMA_VERSION, PAIRED_CACHE_VERSION):
                raise ValueError(f"Unsupported embedding cache schema_version {self._version!r}")
            columns = {row[1] for row in db.execute("PRAGMA table_info(clips)")}
            expected = {"dtype", "schema_version"} if self._version >= CACHE_SCHEMA_VERSION else set()
            if self._version == PAIRED_CACHE_VERSION:
                expected.add("ordinal")
            if (columns & {"dtype", "schema_version", "ordinal"} != expected
                    or self.metadata.get("version", self._version) != self._version):
                raise ValueError("Embedding cache table and metadata schema_version disagree")
            if self.metadata.get("dtype") not in DTYPES or self.metadata.get("pooled_dtype", "float32") != "float32":
                raise ValueError("Unsupported embedding cache dtype")
            if type(self.metadata.get("cond_dim")) is not int or self.metadata["cond_dim"] <= 0:
                raise ValueError("Invalid embedding cache cond_dim")
        finally:
            self.close()

    def __getstate__(self):
        return {k: v for k, v in vars(self).items() if k != "_local"}

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._local = threading.local()

    def _connect(self):
        if getattr(self._local, "pid", None) != os.getpid():
            self.close()
            self._local.db = sqlite3.connect(self.path.as_uri() + "?mode=ro", uri=True, timeout=5)
            self._local.pid = os.getpid()
        return self._local.db

    def close(self):
        """Release this thread's read connection. A subsequent get reopens it."""
        if hasattr(self._local, "db"):
            self._local.db.close()
            del self._local.db, self._local.pid

    def get(self, clip_id, *, prompt=None):
        columns = "prompt,length,tokens,pooled"
        if self._version >= CACHE_SCHEMA_VERSION:
            columns += ",dtype,schema_version"
        # Read metadata in the same SQLite snapshot as the blobs. A v1 reader
        # spanning a rebuild must never decode a new BF16 row as its original FP16.
        query = f"SELECT metadata.payload,{columns} FROM clips CROSS JOIN metadata WHERE id=?"
        params = (clip_id,)
        if self._version == PAIRED_CACHE_VERSION:
            # Priority is inserted first for each clip. Prefer an exact requested
            # prompt and let the same stale-caption check protect every version.
            query += " ORDER BY (prompt=?) DESC, clips.rowid LIMIT 1"
            params = (clip_id, prompt)
        row = self._connect().execute(query, params).fetchone()
        if row is None:
            raise KeyError(f"Missing cached caption for {clip_id}")
        if row[0] != self._metadata_json:
            raise ValueError("Embedding cache metadata changed since opening (dtype or encoder rebuild)")
        saved_prompt, length, tokens, pooled = row[1:5]
        dtype = self.metadata["dtype"]
        if self._version >= CACHE_SCHEMA_VERSION and row[5:] != (dtype, self._version):
            raise ValueError(f"Embedding dtype or schema_version mismatch for {clip_id}")
        if prompt is not None and saved_prompt != prompt:
            raise ValueError(f"Caption changed since caching for {clip_id}")
        # Every stored token is valid. Padding exists only in collated batches.
        width = self.metadata["cond_dim"]
        if (type(length) is not int or length <= 0 or len(pooled) != width * 4
                or len(tokens) != length * width * DTYPES[dtype].itemsize):
            raise ValueError(f"Invalid embedding blob size for {clip_id} ({dtype})")
        tokens = torch.frombuffer(bytearray(tokens), dtype=DTYPES[dtype])
        return dict(cond_tokens=tokens.view(length, width),
                    cond_mask=torch.ones(length, dtype=torch.bool),
                    pooled_embedding=torch.frombuffer(bytearray(pooled), dtype=torch.float32))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shards", nargs="+", required=True)
    parser.add_argument("--output", "--output-path", required=True)
    parser.add_argument("--manifest", type=Path, help="Validated dataset manifest JSONL including upstream artifacts")
    parser.add_argument("--release-track", help="Select compatible source release tracks")
    parser.add_argument("--caption-mode", choices=("legacy", "language_prefix"))
    parser.add_argument("--include-language-prefix", action="store_true")
    parser.add_argument("--caption-sampling", choices=("priority", "random_dual"), default="priority")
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
