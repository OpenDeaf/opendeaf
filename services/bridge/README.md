# Run the family chat

From the OpenSign repository root, run the bridge and the Vite app in two terminals.

```sh
.venv/bin/python -m uvicorn opensign_bridge.main:app --app-dir services/bridge --port 8731
```

```sh
npm run build
npm run dev:chat
```

Open `http://localhost:5173`. The Vite server proxies `/api` to the bridge. Set `OPENSIGN_BRIDGE_URL` when starting Vite to use another address. A production web host should serve the built app and reverse-proxy `/api` to the bridge. Camera and microphone access require localhost or HTTPS.

The app starts in Family Home Signs with Cantonese input and traditional Cantonese captions. The seven illustrated demo motions have labels in all three scripts. Choose HKSL, CSL or ASL in Calibration studio to enroll the family’s recordings for that language. Playback uses a full-phrase recording or an ordered sequence of enrolled clauses that covers the whole message. Unfamiliar messages keep their written caption and can show sign-order or fingerspelling cues.

All pose matching runs in the browser. Calibration stores pose clips on the device, and JSON export backs them up. Camera video stays in memory until the user shares it. Speech via the browser uses the browser’s speech service. Bridge ASR sends microphone audio to the configured ASR server. The planner sends typed text and matching phrase labels to the bridge. A configured LLM receives the text and language selections. Dad’s camera guesses require visual confirmation before an AI request.

## Optional backends

The bridge works without keys. `GET /api/health` reports configuration. When the LLM is offline, the chat endpoint returns a labeled offline acknowledgment.

| Environment setting | Value |
| --- | --- |
| `OPENSIGN_LLM_BASE_URL` | Ollama server root such as `http://127.0.0.1:11434`, or an OpenAI-compatible API base ending in `/v1` |
| `OPENSIGN_LLM_BACKEND` | `ollama` or `openai-compatible`. The default recognizes the standard Ollama port. |
| `OPENSIGN_LLM_MODEL` | Installed model identifier. Defaults to `qwen3:8b`. |
| `OPENSIGN_LLM_API_KEY` | Optional bearer token for the configured LLM |
| `OPENSIGN_ASR_BACKEND` | `sensevoice`, `whisper.cpp`, or `openai-compatible` |
| `OPENSIGN_ASR_BASE_URL` | SenseVoiceSmall or whisper.cpp server root, or OpenAI-compatible Whisper API base ending in `/v1` |
| `OPENSIGN_ASR_MODEL` | OpenAI-compatible transcription model. Defaults to `whisper-1`. |
| `OPENSIGN_ASR_API_KEY` | Optional bearer token for the configured ASR server |

The app uploads mono 16 kHz WAV when bridge ASR is selected. The adapters use the SenseVoice `/api/v1/asr`, whisper.cpp `/inference`, or Whisper `/audio/transcriptions` HTTP interface.

The procedural signer, simulator and personal phrase bank work without a model download. The camera tracker uses the bundled MediaPipe WASM runtime and fetches Google’s Holistic Landmarker model on first use. For offline camera tracking, serve the model from a local URL and set `VITE_HOLISTIC_MODEL_URL` before starting Vite or building the app. If tracking is unavailable, the camera can still record and share the original video.
