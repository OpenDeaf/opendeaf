import json
import httpx
import pytest
from fastapi.testclient import TestClient
from opendeaf_bridge import main

client = TestClient(main.app)


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    for name in (
        "OPENDEAF_LLM_BASE_URL",
        "OPENDEAF_ASR_BASE_URL",
        "OPENDEAF_LLM_BACKEND",
    ):
        monkeypatch.delenv(name, raising=False)


def test_health():
    r = client.get("/api/health").json()
    assert (
        r["status"] == "ok" and r["llm_backend"] == r["asr_backend"] == "local-fallback"
    )
    assert r["supported_languages"]["sign"] == ["hksl", "csl", "asl", "family"]


@pytest.mark.parametrize(
    "text,tags,stakes",
    [
        ("係咪唔食藥？", ["[HEADSHAKE_NEG]", "[BROW_UP_YN_Q]"], True),
        ("不去医院吗？", ["[HEADSHAKE_NEG]", "[BROW_UP_YN_Q]"], True),
        ("Why can't I take the pill?", ["[HEADSHAKE_NEG]", "[BROW_FURROW_WH_Q]"], True),
        ("你去邊度？", ["[BROW_FURROW_WH_Q]"], False),
        ("你在哪里？", ["[BROW_FURROW_WH_Q]"], False),
        ("Are you home?", ["[BROW_UP_YN_Q]"], False),
    ],
)
def test_plan_tags(text, tags, stakes):
    r = client.post("/api/plan-sign", json={"text": text}).json()
    assert set(r["nmm_tags"]) == set(tags) and r["is_high_stakes"] is stakes


def test_oov_and_topic():
    text = "Meet Alice at 12 tomorrow"
    r = client.post("/api/plan-sign", json={"text": text}).json()
    assert r["gloss_sequence"][0] == "TOMORROW"
    for span in r["fingerspelling_spans"]:
        assert span["text"] == text[span["start"] : span["end"]]
    assert {"Alice", "12"} <= {s["text"] for s in r["fingerspelling_spans"]}


def test_scoped_match_and_caption():
    p = {
        "id": "1",
        "signLanguage": "family",
        "meaningYue": "食飯",
        "meaningEn": "Eat",
        "glossHint": "EAT",
    }
    req = {"text": "Eat", "known_phrases": [p]}
    plan = client.post("/api/plan-sign", json=req).json()
    assert plan["caption"] == "食飯" and plan["matched_phrase_ids"] == ["1"]
    for changes in (
        {"text": "Don't eat"},
        {"sign_language": "asl"},
        {"known_phrases": [p, {**p, "id": "2"}]},
    ):
        assert not client.post("/api/plan-sign", json={**req, **changes}).json()[
            "matched_phrase_ids"
        ]


@pytest.mark.parametrize("extra", [{}, {"confirmed_by_signer": False}])
def test_refuse_unconfirmed(extra):
    assert client.post("/api/chat", json={"text": "hello", **extra}).status_code == 400


def test_confirmed_offline_reply():
    reply = client.post(
        "/api/chat", json={"text": "hello", "confirmed_by_signer": True}
    ).json()
    assert (
        reply["label"] == "AI assistant"
        and reply["suggested_sign_plan"]["caption"] == reply["text"]
    )


def test_asr_unconfigured():
    r = client.post("/api/asr", files={"file": ("turn.wav", b"audio", "audio/wav")})
    assert r.json()["status"] == "unconfigured"


@pytest.mark.parametrize(
    "backend,endpoint",
    [("ollama", "/api/chat"), ("openai-compatible", "/v1/chat/completions")],
)
def test_configured_llm(monkeypatch, backend, endpoint):
    monkeypatch.setenv("OPENDEAF_LLM_BACKEND", backend)
    monkeypatch.setenv(
        "OPENDEAF_LLM_BASE_URL",
        "http://local" + ("/v1" if backend == "openai-compatible" else ""),
    )

    async def post(self, url, **kwargs):
        assert url.endswith(endpoint)
        msg = {
            "content": json.dumps(
                {"caption": "唔去", "gloss_sequence": ["GO", "NOT"], "nmm_tags": []}
            )
        }
        return httpx.Response(
            200,
            request=httpx.Request("POST", url),
            json={"message": msg, "choices": [{"message": msg}]},
        )

    monkeypatch.setattr(httpx.AsyncClient, "post", post)
    r = client.post("/api/plan-sign", json={"text": "Do not go"}).json()
    assert (
        r["backend"] == backend
        and r["caption"] == "唔去"
        and "[HEADSHAKE_NEG]" in r["nmm_tags"]
    )


@pytest.mark.parametrize(
    "backend,path,field",
    [
        ("sensevoice", "/api/v1/asr", "files"),
        ("whisper.cpp", "/inference", "file"),
        ("openai-compatible", "/audio/transcriptions", "file"),
    ],
)
def test_asr_adapters(monkeypatch, backend, path, field):
    monkeypatch.setenv("OPENDEAF_ASR_BASE_URL", "http://local")
    monkeypatch.setenv("OPENDEAF_ASR_BACKEND", backend)

    async def post(self, url, **kwargs):
        assert url.endswith(path) and field in kwargs["files"]
        return httpx.Response(
            200,
            request=httpx.Request("POST", url),
            json={"text": "hello", "result": [{"clean_text": "hello"}]},
        )

    monkeypatch.setattr(httpx.AsyncClient, "post", post)
    r = client.post("/api/asr", files={"file": ("turn.wav", b"audio", "audio/wav")})
    assert r.json()["text"] == "hello"


@pytest.mark.parametrize(
    "text,expected",
    [
        ("I do not drink water", ["WATER", "I", "DO NOT", "DRINK"]),
        ("我唔食藥", ["藥", "我", "唔", "食"]),
        ("我不喝水", ["水", "我", "不", "喝"]),
    ],
)
def test_topic_comment_preserves_negation(text, expected):
    r = client.post("/api/plan-sign", json={"text": text}).json()
    assert r["gloss_sequence"] == expected and r["nmm_tags"] == ["[HEADSHAKE_NEG]"]


def test_multi_clause_full_coverage():
    phrases = [
        {
            "id": "water",
            "signLanguage": "family",
            "meaningEn": "Drink water",
            "meaningYue": "飲水",
        },
        {
            "id": "hello",
            "signLanguage": "family",
            "meaningEn": "Hello",
            "meaningYue": "你好",
        },
    ]

    def plan(text):
        return client.post(
            "/api/plan-sign", json={"text": text, "known_phrases": phrases}
        ).json()

    assert plan("Drink water. Hello!")["matched_phrase_ids"] == ["water", "hello"]
    assert plan("Drink water. Hello!")["caption"] == "飲水。你好"
    assert not plan("Drink water?")["matched_phrase_ids"]
    assert not plan("Drink water. Call Alice.")["matched_phrase_ids"]


@pytest.mark.parametrize("text", ["係咪飲水", "你喝不喝水", "有冇飲水？"])
def test_a_not_a_is_a_question_without_independent_negation(text):
    plan = client.post("/api/plan-sign", json={"text": text}).json()
    assert plan["nmm_tags"] == ["[BROW_UP_YN_Q]"]
