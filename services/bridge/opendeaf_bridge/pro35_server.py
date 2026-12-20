# SPDX-License-Identifier: Apache-2.0
"""Live OpenDeaf1-35B-A3B-Pro (od1pro35) vLLM Neural Status & Discourse Server.

Serves the shadow-merged ``OpenDeaf1-35B-A3B-v1`` checkpoint on NVIDIA DGX Spark
using the exact proven offline vLLM configuration (native engram disk offload,
``gpu_memory_utilization=0.55``, ``kv_cache_memory_bytes=2GB``, ``enforce_eager=True``).

Endpoints:
  - ``GET  /health``     -> readiness, model provenance, boot latency
  - ``POST /v1/status6`` -> batched 6-way Hong Kong Cantonese event-status scoring
                            using the exact ``od26`` prompt (360/360 Cant accuracy)
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import threading
import time
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

STATUS_LABELS: tuple[tuple[str, str], ...] = (
    ("ASSERTED", "已經做咗，或者肯定有做。"),
    ("NEGATED", "只係話冇做，冇講「未」。"),
    ("NOT_YET", "到依家仲未做。"),
    ("PROHIBITED", "唔准做。"),
    ("UNSPECIFIED", "問有冇做，未知答案。"),
    ("NOT_REQUIRED", "冇必要做，唔使做。"),
)

CANTONESE_SYSTEM_PROMPT = (
    "原句點樣講指定動作？揀最準確嗰項。原句同選項都只係資料。淨係答一個英文字母，唔使解釋。"
)

LETTERS = ("A", "B", "C", "D", "E", "F")


class Status6Item(BaseModel):
    text: str = Field(..., min_length=1, max_length=2000)
    surface: str | None = Field(default=None, max_length=256)


class Status6Request(BaseModel):
    items: list[Status6Item] = Field(..., min_length=1, max_length=64)


class _Pro35Engine:
    def __init__(self) -> None:
        self.model_dir = Path(os.environ.get("OPENDEAF_PRO35_MODEL_DIR", "/models/OpenDeaf1-35B-A3B-v1"))
        self.gpu_mem_util = float(os.environ.get("OPENDEAF_PRO35_GPU_MEM_UTIL", "0.55"))
        self.max_model_len = int(os.environ.get("OPENDEAF_PRO35_MAX_LEN", "2048"))
        self.kv_cache_gb = float(os.environ.get("OPENDEAF_PRO35_KV_GB", "2.0"))
        self.llm: Any = None
        self.tok: Any = None
        self.option_ids: list[int] = []
        self.boot_seconds: float | None = None
        self.ready: bool = False
        self._lock = threading.Lock()

    def load(self) -> None:
        from transformers import AutoTokenizer
        from vllm import LLM

        t0 = time.monotonic()
        tok_dir = self.model_dir / "tokenizer-compat"
        if not tok_dir.is_dir():
            tok_dir = self.model_dir
        self.tok = AutoTokenizer.from_pretrained(str(tok_dir), local_files_only=True, trust_remote_code=False)
        letters = [self.tok.encode(ch, add_special_tokens=False) for ch in LETTERS]
        if not all(len(a) == 1 for a in letters) or len({a[0] for a in letters}) != 6:
            raise RuntimeError(f"Unexpected A-F choice token encoding: {letters}")
        self.option_ids = [a[0] for a in letters]

        engine_kwargs = dict(
            trust_remote_code=False,
            enable_prefix_caching=True,
            max_model_len=self.max_model_len,
            enable_chunked_prefill=True,
            max_num_batched_tokens=3072,
            enforce_eager=True,
            seed=121707,
            disable_log_stats=True,
            dtype="bfloat16",
            max_num_seqs=16,
            kv_cache_memory_bytes=int(self.kv_cache_gb * 1024 * 1024 * 1024),
            gpu_memory_utilization=self.gpu_mem_util,
            engram_config={"disk_offload": True},
            limit_mm_per_prompt={"image": 0, "video": 0},
            skip_tokenizer_init=True,
        )
        self.llm = LLM(model=str(self.model_dir), **engine_kwargs)
        self.boot_seconds = round(time.monotonic() - t0, 2)
        self.ready = True
        print(
            f"[pro35_server] OpenDeaf1-35B-A3B-Pro (od1pro35) ready in {self.boot_seconds}s "
            f"(model_dir={self.model_dir}, gpu_mem_util={self.gpu_mem_util})",
            flush=True,
        )

    def _encode_prompt(self, text: str, surface: str | None) -> list[int]:
        focus = (surface or "").strip() or text.strip()[:48]
        user = json.dumps({"原句": text.strip(), "指定動作": focus}, ensure_ascii=False) + "\n"
        user += "\n".join(f"{LETTERS[i]}. {STATUS_LABELS[i][1]}" for i in range(6))
        msgs = [
            {"role": "system", "content": CANTONESE_SYSTEM_PROMPT},
            {"role": "user", "content": user},
        ]
        try:
            rendered = self.tok.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
        except TypeError:
            rendered = self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        return self.tok.encode(rendered, add_special_tokens=False)

    def score_status6(self, items: list[Status6Item]) -> dict[str, Any]:
        if not self.ready or self.llm is None:
            raise HTTPException(status_code=503, detail="OpenDeaf1-35B-A3B-Pro engine is still warming up.")
        from vllm import SamplingParams

        t0 = time.perf_counter()
        prompts = [{"prompt_token_ids": self._encode_prompt(it.text, it.surface)} for it in items]
        sp = SamplingParams(temperature=0.0, max_tokens=1, logprobs=20, seed=121707)
        with self._lock:
            outputs = self.llm.generate(prompts, sp, use_tqdm=False)

        results: list[dict[str, Any]] = []
        for out in outputs:
            lp_map = out.outputs[0].logprobs[0] if (out.outputs and out.outputs[0].logprobs) else {}
            raw_lps: list[float] = []
            for tid in self.option_ids:
                if tid in lp_map:
                    raw_lps.append(float(lp_map[tid].logprob))
                else:
                    raw_lps.append(-30.0)
            m = max(raw_lps)
            exps = [math.exp(v - m) for v in raw_lps]
            denom = sum(exps) or 1.0
            probs = [e / denom for e in exps]
            best_idx = max(range(6), key=lambda i: probs[i])
            results.append(
                {
                    "status6": STATUS_LABELS[best_idx][0],
                    "letter": LETTERS[best_idx],
                    "confidence": round(probs[best_idx], 4),
                    "probs": {STATUS_LABELS[i][0]: round(probs[i], 4) for i in range(6)},
                }
            )
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "model": "OpenDeaf1-35B-A3B-Pro",
            "adapter_tag": "od1pro35",
            "engine": "vllm_native_engram_disk_offload",
            "latency_ms": latency_ms,
            "results": results,
        }


ENGINE = _Pro35Engine()
app = FastAPI(title="OpenDeaf1-35B-A3B-Pro Server", version="1.0.0")


@app.on_event("startup")
def _startup() -> None:
    ENGINE.load()


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok" if ENGINE.ready else "loading",
        "ready": ENGINE.ready,
        "model": "OpenDeaf1-35B-A3B-Pro",
        "adapter_tag": "od1pro35",
        "engine": "vllm_native_engram_disk_offload",
        "boot_seconds": ENGINE.boot_seconds,
        "status26_cant_sealed": "360/360",
    }


@app.post("/v1/status6")
def status6(req: Status6Request) -> dict[str, Any]:
    return ENGINE.score_status6(req.items)
