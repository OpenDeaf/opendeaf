# OpenDeaf Bridge Service (`services/bridge`)

FastAPI service providing the local/on-premise API for **OpenDeaf**:

- **Live Sign Motion Streaming** (`/api/v3/motion/...`, WebSocket & REST `opendeaf.motion.v3` 55-bone `opendeaf.vrm55.v1` binary chunks)
- **Universal Clean-Room Document Translation** (`/api/v3/doc/translate`, `/api/v3/doc/upload`, `/api/v3/doc/health`) backed by `packages/doc_translator` (PDF / DOCX / HTML / Markdown / Plain Text -> `SourceLedger` -> `ClausePlanV2` -> V1–V6 Verifier & High-Stakes Abstention Gate)
- **Optional 35B-A3B Pro vLLM Status Server** (`opendeaf_bridge/pro35_server.py`) for batched 6-way Hong Kong Cantonese event-status scoring

## Quickstart

From the repository root:

```sh
PYTHONPATH=packages/pose/python:packages/doc_translator:models/opendeaf-motion:services/bridge \
  python -m uvicorn opendeaf_bridge.main:app --host 127.0.0.1 --port 8731
```

Check health:

```sh
curl -s http://127.0.0.1:8731/api/health
curl -s http://127.0.0.1:8731/api/v3/doc/health
```

## Optional Backends (Zero Keys Required by Default)

The bridge runs cleanly without API keys or cloud accounts. Configure optional local LLM, ASR, or OpenDeaf Motion checkpoints via environment variables:

| Environment variable | Purpose |
| :--- | :--- |
| `OPENDEAF_LLM_BASE_URL` | Local Ollama server (e.g. `http://127.0.0.1:11434`) or OpenAI-compatible `/v1` endpoint |
| `OPENDEAF_LLM_BACKEND` | `ollama` or `openai-compatible` |
| `OPENDEAF_LLM_MODEL` | Installed model identifier (e.g. `OpenDeaf1-4B`) |
| `OPENDEAF_LLM_API_KEY` | Optional bearer token for a remote OpenAI-compatible LLM server |
| `OPENDEAF_ASR_BACKEND` | `sensevoice`, `whisper.cpp`, or `openai-compatible` |
| `OPENDEAF_ASR_BASE_URL` | Local ASR server URL |
| `OPENDEAF_ASR_MODEL` | OpenAI-compatible transcription model (default `whisper-1`) |
| `OPENDEAF_ASR_API_KEY` | Optional bearer token for the configured ASR server |
| `OPENDEAF_PRO35_MODEL_DIR` | Local path to `OpenDeaf/OpenDeaf1-35B-A3B-Pro` safetensors for `pro35_server.py` |

## Tests

```sh
PYTHONPATH=packages/pose/python:packages/doc_translator:models/opendeaf-motion:services/bridge \
  pytest services/bridge/tests/test_doc_api.py services/bridge/tests/test_civic_wave2.py
```
