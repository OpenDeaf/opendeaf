# SPDX-License-Identifier: Apache-2.0
"""In-process CPU tests. No service, network, external media or model download."""
from contextlib import ExitStack
from concurrent.futures import ThreadPoolExecutor
import base64
from io import BytesIO
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from threading import Event
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
import wave

from fastapi.testclient import TestClient
import numpy as np
from PIL import Image, ImageDraw, ImageFont, PngImagePlugin

if __package__:
    from . import asr_worker as asr, ocr_vlm_worker as ocr
else:
    import asr_worker as asr
    import ocr_vlm_worker as ocr

ROOT = Path(__file__).resolve().parent
VISION = "/v1/chat/completions"
AUDIO = "/v1/audio/transcriptions"
CANARY = "private-example-never-log"


def png():
    image = Image.new("RGB", (800, 240), "white")
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default(size=64)
    draw.text((40, 25), "OPENDEAF 2026", fill="black", font=font)
    draw.text((40, 125), "GATE 42", fill="black", font=font)
    meta = PngImagePlugin.PngInfo()
    meta.add_text("Description", CANARY)
    out = BytesIO()
    image.save(out, format="PNG", pnginfo=meta)
    return out.getvalue()


def chat(data=None):
    url = data or "data:image/png;base64," + base64.b64encode(png()).decode("ascii")
    return {"model": "local", "messages": [{"role": "user", "content": [
        {"type": "text", "text": CANARY}, {"type": "image_url", "image_url": {"url": url}}]}]}


def wav(seconds=2, rate=16000):
    data = BytesIO()
    samples = np.sin(np.arange(rate * seconds) * (2 * np.pi * 440 / rate))
    with wave.open(data, "wb") as stream:
        stream.setparams((1, 2, rate, 0, "NONE", "not compressed"))
        stream.writeframes((samples * 8192).astype("<i2").tobytes())
    return data.getvalue()


def model_with(rows):
    model = Mock()
    model.transcribe.side_effect = lambda *a, **kw: (
        (SimpleNamespace(start=start, end=end, text=text) for start, end, text in rows),
        SimpleNamespace(language=kw["language"] or "yue"))
    return model


class Workers(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        directory = stack.enter_context(tempfile.TemporaryDirectory(dir=ROOT))
        self.scratch = Path(directory)
        stack.enter_context(patch.dict(os.environ, {
            "OPENDEAF_QWEN_VL_PORT": "0", "OPENDEAF_WHISPER_DIR": directory,
            "TMPDIR": directory, "TMP": directory, "TEMP": directory}))
        stack.enter_context(patch.object(tempfile, "tempdir", directory))
        self.v = stack.enter_context(TestClient(ocr.app))
        self.a = stack.enter_context(TestClient(asr.app))
        for name in ("tempfile.NamedTemporaryFile", "tempfile.TemporaryFile",
                     "tempfile.SpooledTemporaryFile", "starlette.formparsers.SpooledTemporaryFile",
                     "tempfile.mkstemp", "socket.create_connection"):
            guard = stack.enter_context(patch(name, side_effect=AssertionError(name)))
            stack.callback(guard.assert_not_called)
        stack.callback(self.check_scratch)

    def check_scratch(self):
        self.assertEqual(list(self.scratch.iterdir()), [])

    def upload(self, data, **fields):
        return self.a.post(AUDIO, data={"model": "whisper-1", **fields},
                           files={"file": (CANARY + ".wav", data, "audio/wav")})

    def test_health_without_model_load(self):
        with patch.object(asr, "load_model") as load:
            r = self.a.get("/health")
            self.assertEqual(r.status_code, 503)
            self.assertFalse(r.json()["ready"])
            self.assertNotIn(str(self.scratch), r.text)
            load.assert_not_called()
        with patch.object(ocr.shutil, "which", return_value=None):
            self.assertEqual(self.v.get("/health").status_code, 503)
        for client in (self.a, self.v):
            self.assertEqual(client.get("/health").headers["cache-control"], "no-store")
            self.assertEqual(client.get("/docs").status_code, 404)

    def test_real_tesseract_png_and_layout(self):
        self.assertTrue(self.v.get("/health").json()["ready"],
                        "Install Tesseract with chi_tra, chi_sim and eng for the CPU integration test")
        r = self.v.post(VISION, json=chat())
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual(r.headers["cache-control"], "no-store")
        self.assertNotIn(CANARY, r.text)
        result = r.json()
        self.assertEqual(result["object"], "chat.completion")
        text = result["choices"][0]["message"]["content"]
        self.assertIn("2026", text)
        self.assertIn("42", text)
        self.assertEqual(text, "\n".join(l["text"] for l in result["layout"]))
        self.assertLess(result["layout"][0]["bbox"][1], result["layout"][-1]["bbox"][1])
        for line in result["layout"]:
            x, y, x2, y2 = line["bbox"]
            self.assertTrue(0 <= x < x2 <= 800 and 0 <= y < y2 <= 240)

    def test_metadata_and_instructions_removed(self):
        with patch.object(ocr, "recognize", return_value=("local", "通知", [])) as recog:
            r = self.v.post(VISION, json=dict(chat(), response_format={"type": "json_object"}))
        self.assertEqual(r.status_code, 200)
        self.assertNotIn(CANARY.encode(), recog.call_args.args[0])
        self.assertEqual(json.loads(r.json()["choices"][0]["message"]["content"])["text"], "通知")

    def test_loopback_vlm_only_and_truncation(self):
        choice = {"finish_reason": "stop", "message": {"content": "通知\n2026"}}
        with patch.dict(os.environ, OPENDEAF_QWEN_VL_PORT="8790"), patch.object(ocr, "HTTPConnection") as conn:
            client = conn.return_value
            client.getresponse.return_value.status = 200
            client.getresponse.return_value.read.return_value = json.dumps({"choices": [choice]}).encode()
            r = self.v.post(VISION, json=chat())
            self.assertEqual(r.json()["choices"][0]["message"]["content"], "通知\n2026")
            conn.assert_called_once_with("127.0.0.1", 8790, timeout=60)
            self.assertNotIn(CANARY.encode(), client.request.call_args.kwargs["body"])
            client.getresponse.return_value.status = 302
            self.assertEqual(self.v.post(VISION, json=chat()).status_code, 503)
            self.assertEqual(conn.call_count, 2)
            self.assertEqual(client.close.call_count, 2)
            client.getresponse.return_value.status = 200
            choice["finish_reason"] = "length"
            client.getresponse.return_value.read.return_value = json.dumps({"choices": [choice]}).encode()
            self.assertEqual(self.v.post(VISION, json=chat()).status_code, 502)

    def test_reject_network_and_bad_images(self):
        for url in ("https://example.invalid/", "file:///private", "data:image/png;base64,%!",
                    "data:image/png;base64,QQ==", "data:image/svg+xml;base64,QQ=="):
            r = self.v.post(VISION, json=chat(url))
            self.assertIn(r.status_code, (400, 415))
        duplicate = chat()
        duplicate["messages"] *= 2
        self.assertEqual(self.v.post(VISION, json=duplicate).status_code, 400)
        with patch.object(ocr, "MAX_PIXELS", 2):
            self.assertEqual(self.v.post(VISION, json=chat()).status_code, 413)
        self.assertEqual(self.v.post(VISION, json={}).status_code, 400)
        self.assertEqual(self.v.post(VISION, content=b"1", headers={"Content-Length": "99999999"}).status_code, 413)

    def test_audio_timestamps_and_large_in_memory_upload(self):
        timeline = [[.025, .755, "你好"], [.755, 1.925, "Hello"]]
        model = model_with(timeline)
        with patch.object(asr, "load_model", return_value=model):
            data = wav(40)
            self.assertGreater(len(data), 1024 * 1024)
            r = self.upload(data, language="zh-HK")
            self.assertEqual(r.status_code, 200, r.text)
            self.assertEqual(r.headers["cache-control"], "no-store")
            self.assertEqual(r.json()["segments"], timeline)
            self.assertEqual(r.json()["language"], "yue")
            self.assertNotIn(CANARY, r.text)
            samples = model.transcribe.call_args.args[0]
            self.assertEqual(samples.shape, (640000,))
            self.assertEqual(samples.dtype, np.float32)
            self.assertAlmostEqual(float(samples.max()), .25, places=4)
            self.assertFalse(model.transcribe.call_args.kwargs["without_timestamps"])
            self.assertEqual(model.transcribe.call_args.kwargs["task"], "transcribe")

    def test_ffmpeg_pipe_wav(self):
        encoded = subprocess.run(
            ["ffmpeg", "-v", "error", "-nostdin", "-protocol_whitelist", "pipe",
             "-i", "pipe:0", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le",
             "-f", "wav", "pipe:1"],
            input=wav(rate=44100), capture_output=True, check=True).stdout
        model = model_with([[0., 1.5, "早晨"]])
        with patch.object(asr, "load_model", return_value=model):
            reply = self.upload(encoded, language="yue")
        self.assertEqual(reply.json()["duration"], 2.)
        self.assertEqual(reply.json()["segments"], [[0., 1.5, "早晨"]])
        self.assertEqual(model.transcribe.call_args.args[0].shape, (32000,))

    def test_health_reports_local_ct2_files_without_inference(self):
        with patch.object(asr, "model_path") as path, patch.object(asr, "find_spec", return_value=True), \
             patch.object(asr, "load_model") as model:
            path.return_value.is_absolute.return_value = True
            file = path.return_value.__truediv__.return_value
            file.is_file.return_value = True
            file.stat.return_value.st_size = 1
            self.assertEqual(self.a.get("/health").status_code, 200)
            file.stat.return_value.st_size = 0
            self.assertEqual(self.a.get("/health").status_code, 503)
            model.assert_not_called()

    def test_reject_spoofed_forwarded_peer(self):
        with patch.dict(os.environ, OPENDEAF_WORKER_CLIENT_CIDR="198.51.100.0/24"):
            app = asr.worker(AUDIO, 256, lambda: ("fixture", True), lambda *args: {})
        with TestClient(app, client=("192.0.2.10", 2345)) as public:
            r = public.get("/health", headers={"X-Forwarded-For": "198.51.100.4"})
            self.assertEqual(r.status_code, 403)
        with TestClient(app, client=("198.51.100.4", 1234)) as private:
            self.assertEqual(private.get("/health").status_code, 200)
            self.assertEqual(private.post(AUDIO, content=iter([b"x" * 240, b"x" * 32])).status_code, 413)

    def test_one_request_at_a_time(self):
        entered, release = Event(), Event()

        def process(*args):
            entered.set()
            release.wait(timeout=5)
            return {}

        app = asr.worker(AUDIO, 64, lambda: ("fixture", True), process)
        with TestClient(app) as client, ThreadPoolExecutor(max_workers=1) as pool:
            first = pool.submit(client.post, AUDIO, content=b"x")
            try:
                self.assertTrue(entered.wait(timeout=3))
                self.assertEqual(client.post(AUDIO, content=b"x").status_code, 429)
                self.assertEqual(client.get("/health").status_code, 200)
            finally:
                release.set()
            self.assertEqual(first.result().status_code, 200)

    def test_openai_verbose_and_languages(self):
        model = model_with([[.125, .875, "測試"]])
        with patch.object(asr, "load_model", return_value=model):
            for language, expected in (("yue", "yue"), ("en", "en"), ("zh", "zh"), ("auto", None)):
                r = self.upload(wav(), response_format="verbose_json", language=language)
                self.assertEqual(r.status_code, 200)
                self.assertEqual(model.transcribe.call_args.kwargs["language"], expected)
                self.assertEqual(r.json()["segments"][0],
                                 {"id": 0, "start": .125, "end": .875, "text": "測試"})
                self.assertEqual(r.json()["timeline"], [[.125, .875, "測試"]])

    def test_no_fake_transcript(self):
        self.assertEqual(self.upload(wav()).status_code, 503)
        with patch.object(asr, "load_model", return_value=model_with([])):
            self.assertEqual(self.upload(wav()).json()["segments"], [])
        for row in ((-1, .2, "wrong"), (0, float("nan"), "wrong"), (1, .9, "wrong"), (0, 10, "wrong")):
            with patch.object(asr, "load_model", return_value=model_with([row])):
                self.assertEqual(self.upload(wav()).status_code, 502)

    def test_malformed_audio_and_multipart(self):
        with patch.object(asr, "load_model") as load:
            self.assertEqual(self.upload(wav(), language="bad").status_code, 400)
            self.assertEqual(self.upload(b"not WAV").status_code, 415)
            self.assertEqual(self.upload(wav(rate=8000)).status_code, 415)
            self.assertEqual(self.upload(wav()[:-8]).status_code, 400)
            self.assertEqual(self.a.post(AUDIO, content=b"junk",
                             headers={"Content-Type": "multipart/form-data; boundary=test"}).status_code, 400)
            files = [("file", ("a.wav", wav())), ("file", ("b.wav", wav()))]
            self.assertEqual(self.a.post(AUDIO, files=files).status_code, 400)
            with patch.object(asr, "MAX_SECONDS", 1):
                self.assertEqual(self.upload(wav()).status_code, 413)
            load.assert_not_called()

    def test_no_sensitive_backend_error(self):
        with patch.object(asr, "load_model", side_effect=RuntimeError(CANARY)), \
             patch.object(ocr, "recognize", side_effect=RuntimeError(CANARY)):
            for r in (self.upload(wav()), self.v.post(VISION, json=chat())):
                self.assertEqual(r.status_code, 502)
                self.assertNotIn(CANARY, r.text)
                self.assertEqual(r.headers["cache-control"], "no-store")

    def test_ct2_configuration_is_local_cpu_only(self):
        fake = Mock()
        asr.load_model.cache_clear()
        self.addCleanup(asr.load_model.cache_clear)
        with patch.dict(sys.modules, faster_whisper=fake), patch.dict(os.environ), \
             patch.object(asr, "readiness", return_value=("faster-whisper", True)):
            self.assertIs(asr.load_model(), asr.load_model())
            self.assertEqual(os.environ["HF_HUB_OFFLINE"], "1")
            self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"], "")
            fake.WhisperModel.assert_called_once_with(
                str(self.scratch), device="cpu", compute_type="int8",
                cpu_threads=2, num_workers=1, local_files_only=True)

    def test_dry_run_and_bind_restrictions(self):
        script = str(ROOT / "start_workers.sh")
        host = "127.0.0.1"
        run = subprocess.run([script, "--dry-run"], text=True, capture_output=True,
                             env=dict(os.environ, OPENDEAF_WORKER_BIND=host), check=True)
        self.assertIn(f"OPENDEAF_VLM_ENDPOINT=http://{host}:8736{VISION}", run.stdout)
        self.assertIn(f"OPENDEAF_ASR_ENDPOINT=http://{host}:8737{AUDIO}", run.stdout)
        for address in ("0.0.0.0", "198.51.100.4", "::"):
            bad = subprocess.run([script, "--dry-run"], capture_output=True,
                                 env=dict(os.environ, OPENDEAF_WORKER_BIND=address))
            self.assertNotEqual(bad.returncode, 0)


if __name__ == "__main__":
    unittest.main()
