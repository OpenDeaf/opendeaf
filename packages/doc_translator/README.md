# OpenDeaf multimodal document translation

Install the optional image, PDF and HTTP adapters from the repository root with
`python -m pip install 'packages/doc_translator[multimodal]'`. The subtitle reader
needs only the base document translator. No model weights or external binaries ship with the package.

| Input | Processing |
| --- | --- |
| TXT, Markdown, HTML, DOCX, PDF | Existing document planners and verifier. A PDF with no text blocks falls back to per-page PDFium rendering and OCR. |
| PNG, JPEG, WebP, BMP, TIFF | Pillow decodes and orients the image. The VLM runs first when configured, followed by local Tesseract with installed `chi_tra`, `chi_sim` and/or `eng` language data. |
| UTF-8 SRT, WebVTT | Native parser preserves cue boundaries and overlaps. |
| WAV, MP3, M4A, OGG, MP4, MOV, MKV | Install an external `ffmpeg` executable. The first audio track becomes temporary 16 kHz mono PCM, then a timestamped ASR backend supplies the cues. |

## Setup and privacy

- Set `OPENDEAF_VLM_ENDPOINT` and `OPENDEAF_VLM_MODEL` for OpenAI-compatible chat completions with image input. The requested JSON has verbatim text, ordered layout blocks, warnings and numbers. Only the transcription is used for signing. The ledger derives quantities independently.
- Set `OPENDEAF_ASR_ENDPOINT` and `OPENDEAF_ASR_MODEL` for OpenAI-compatible audio transcriptions returning `verbose_json` with timed `segments`. Both adapters accept a server root, a base ending in `/v1`, or a complete request URL. Optional credentials use `OPENDEAF_VLM_API_KEY` and `OPENDEAF_ASR_API_KEY`.
- Local ASR uses an installed `faster-whisper` with `OPENDEAF_FASTER_WHISPER_MODEL` pointing to a complete local directory, or `openai-whisper` with `OPENDEAF_WHISPER_MODEL` pointing to a local checkpoint. The default lookup checks the cached base model for each. No upload triggers a weights download. Operators supply and license their own models and executables.
- `OPENDEAF_REDACT_REMOTE_PII=1` is the default. Images and voice recordings cannot be reliably anonymized before recognition, so the bridge blocks off-host VLM and ASR calls, including LAN destinations. It permits loopback only, disables environment proxies and redirects, strips image metadata, and omits original filenames. Only point loopback URLs to trusted local processors. Setting the flag to `0` permits unredacted media to leave the machine.
- The source ledger retains original text locally. The bridge masks indexed identifiers in excerpts and motion text. Review OCR and speech recognition against the original, especially numbers and warnings. Six deterministic checks compare the plan with the extracted text. Automated checks do not establish signing accuracy. The evaluation status remains `"human_or_deaf_validation": false`.

For local OCR and transcription, see the [worker setup guide](../../scripts/multimodal_workers/README.md).
The bundled worker scripts have stricter limits of 20 megapixels per image and eight minutes per recording.

## Web workbench

From `apps/family-chat`, run `npm ci` and `npm run dev` with Node.js 22. The development server forwards `/api` to `http://127.0.0.1:8731` by default. Set `OPENDEAF_BRIDGE_URL` to use a different trusted bridge. Uploads go to that bridge.

The optional camera tool fetches a MediaPipe model from Google on first use. Set `VITE_HOLISTIC_MODEL_URL` to a self-hosted copy before starting or building the app to avoid that download. Browser speech recognition may use an external service.

## Bridge

Send a multipart `file` to `POST /api/v3/multimodal/translate` with the existing document form fields. `POST /api/v3/doc/upload` also accepts SRT, WebVTT and scanned PDFs. `GET /api/v3/multimodal/capabilities` reports dependencies and candidate backends in priority order without probing model servers. A configured endpoint is unverified until a request succeeds.

Timed responses include a source digest and ordered `segments`. Each segment includes the original `start_s` and `end_s`, a unique document ID, clauses, quantities, verification and emission decisions. Only play permitted clause `stream_payload` commands through `/api/v3/motion/stream`. Schedule playback from the cue times. ASR alignment is limited to the timestamps supplied by the model.

Uploads are limited to 10 MiB, subtitle sources to 2 MiB, scans to 32 pages and 24 megapixels per image, and decoded audio to ten minutes. Timelines allow up to 1,000 cues of 4,000 characters each, with a 250,000-character total. Invalid input returns HTTP 400, limit violations 413, bad backend responses 502 and missing backends 503.
