# Private OpenDeaf multimodal workers

Apache-2.0 worker code. Each backend and checkpoint retains its own licence. The default pair uses CPU Tesseract and local INT8 faster-whisper. Both apps are single-purpose OpenAI-compatible endpoints. They do not translate, synthesize speech, call cloud services or start models during a dry run.

## Connect Bridge

Use **one network namespace** for Bridge and the workers. For containerized Bridge, use a dedicated worker sidecar sharing its network namespace (`network_mode: service:<bridge-service>` in Compose) or an equivalent isolated deployment. No worker host ports are required. Set these **full URLs** on the Bridge process when deploying it.

```sh
export OPENDEAF_VLM_ENDPOINT=http://127.0.0.1:8736/v1/chat/completions
export OPENDEAF_ASR_ENDPOINT=http://127.0.0.1:8737/v1/audio/transcriptions
export OPENDEAF_REDACT_REMOTE_PII=1
```

The launcher accepts only `127.0.0.1`. Bridge and both workers must share the same loopback interface. These services have no public authentication or TLS listener. Never expose the ports to the internet.

| Local route | Contract |
|---|---|
| `GET /health` on each port | 200 for available prerequisites, 503 otherwise. No recognition or model load. ASR checks local files and import availability. A successful call does not benchmark inference. |
| `POST /v1/chat/completions` | JSON chat messages with exactly one `image_url.url` data URI. PNG, JPEG, WebP, BMP or single-page TIFF. 10 MiB decoded file, 20 MP, 12,000 px per axis, 15 MiB request. Text is in `choices[0].message.content`. Top-level `layout` contains Tesseract lines and [left, top, right, bottom] boxes in upright pixels. VLM mode retains line breaks without inferring boxes. `response_format={"type":"json_object"}` puts text and layout in a JSON string. |
| `POST /v1/audio/transcriptions` | Multipart `file` containing mono 16 kHz signed 16-bit PCM RIFF WAV as normalized by Bridge/FFmpeg. 16 MiB envelope, eight minutes max. `language` accepts `yue`, `zh`, `en` or `auto`. The default `segments` and `timeline` are arrays of exact `[start_s, end_s, text]` triples. `response_format=verbose_json` returns OpenAI segment objects with `start`, `end`, `id`, `text` and keeps triples in `timeline`. Timestamps come from the recognizer. |

The configured local backend controls the model. Client prompts, filenames and model IDs do not select hosts or executables. Send one page or clip per request. Each process admits one media request at a time and returns 429 while busy. Invalid media gets a 4xx response. Backend failure gets a generic 5xx. Review uncertain numbers, medical text and Cantonese output before signing.

## Provision offline

Use an approved Linux Python 3.11+ environment with FastAPI, Uvicorn, NumPy, current Pillow, faster-whisper and compatible CPU CTranslate2. Supply Tesseract 5 with the TSV config and `chi_tra`, `chi_sim`, `eng` trained data. FFmpeg is required at the media-normalization layer, not by the production ASR process. Use an offline wheelhouse or a prepared image with its dependencies pinned and reviewed.

If needed, convert a locally licensed Whisper checkpoint with the [CTranslate2 conversion procedure](https://github.com/SYSTRAN/faster-whisper#model-conversion). The converter needs Transformers and CPU PyTorch in the preparation environment. Keep the entire converted directory including vocabulary, tokenizer, preprocessor, config and model.bin.

```sh
export OPENDEAF_WHISPER_DIR="$HOME/models/whisper-large-v3-turbo-ct2"
src="$HOME/models/whisper-large-v3-turbo"
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUDA_VISIBLE_DEVICES="" \
  ct2-transformers-converter --model "$src" --output_dir "$OPENDEAF_WHISPER_DIR" \
  --copy_files tokenizer.json preprocessor_config.json --quantization int8
```

Optional local Qwen-VL requires an already provisioned, separately budgeted and privately audited server in the same network namespace. Set `OPENDEAF_QWEN_VL_PORT` to its numeric loopback port and `OPENDEAF_QWEN_VL_MODEL` to its served ID. The adapter checks `/health`, sends a fixed OCR instruction and a re-encoded image to `/v1/chat/completions`, and refuses redirects. Leave the port unset for CPU OCR. Disable payload logging, persistent caches and egress on any optional server before activation.

## Operate and verify

```sh
bash -n start_workers.sh
./start_workers.sh --dry-run
python3 -B -m unittest -v test_workers
```

Tests require HTTPX, a recent Starlette TestClient with client address support, the three Tesseract language packs and FFmpeg. They use real CPU OCR and FFmpeg, a deterministic substitute for the Whisper decoder and a stubbed loopback VLM. A synthetic 40-second WAV exercises the upload path beyond 1 MiB. No test requires model weights or network access.

Live mode requires Linux, Bash 4.3+ and at least 14 GiB of available memory. Start both workers from this directory in a protected cgroup. On a Linux host with a delegated user manager and cgroup v2, use the [systemd memory controls](https://www.freedesktop.org/software/systemd/man/latest/systemd.resource-control.html) below. For a sidecar configure equivalent 6 GiB memory and zero swap limits, mount the CT2 directory read-only, set its absolute `OPENDEAF_WHISPER_DIR`, and run `./start_workers.sh --run` inside that scope.

```sh
systemd-run --user --scope -p MemoryMax=6G -p MemorySwapMax=0 ./start_workers.sh --run
# In the same network namespace, from a second shell
curl --fail http://127.0.0.1:8736/health
curl --fail http://127.0.0.1:8737/health
```

The default command only prints a plan. Live mode refuses insufficient host memory and active swap without a zero-swap cgroup. It runs in the foreground. Interrupting it terminates only its own two child servers. Perform an offline smoke test with consented Cantonese, Mandarin and English samples before release. Verify accuracy, timestamp order, memory peaks and absence of payload logs on the deployed path.

## Retention boundary

The workers stream bounded request bodies into RAM, skip temporary upload files, discard filenames and metadata, and use in-memory PCM or Tesseract pipes. They set `Cache-Control: no-store`, suppress decoder details and disable access logs, core dumps, Hub downloads and CUDA through the launcher. Only model weights remain cached by the ASR process. This is application-level zero retention. Python and native allocators cannot promise immediate memory scrubbing.

Keep request logging, swap, crash collection, tracing, proxy buffering and egress disabled throughout the media path. Restrict operator access and include Bridge, the client and any optional VLM in retention checks. These controls support data minimization, retention and security under Hong Kong’s [PDPO data protection principles](https://www.pcpd.org.hk/english/resources_centre/publications/files/guidance_ethical_e.pdf#page=40). A deployment still needs its own purpose, consent, retention and security review.
