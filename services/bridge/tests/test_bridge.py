import json
import logging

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
        "OPENDEAF_ASR_BACKEND",
    ):
        monkeypatch.delenv(name, raising=False)


def test_health():
    r = client.get("/api/health").json()
    assert (
        r["status"] == "ok" and r["llm_backend"] == r["asr_backend"] == "local-fallback"
    )
    assert r["supported_languages"]["sign"] == ["hksl", "csl", "asl", "family"]


@pytest.mark.parametrize(
    "text",
    [
        "叫白車",
        "打999",
        "Call 911",
        "睇醫生做手術",
        "I have an allergy to this dose",
        "唔好食藥",
    ],
)
def test_unified_safety_lexicon_triggers_high_stakes(text):
    r = client.post("/api/plan-sign", json={"text": text}).json()
    assert r["is_high_stakes"] is True


@pytest.mark.parametrize(
    "text,tags,stakes",
    [
        ("係咪唔食藥？", ["[HEADSHAKE_NEG]", "[BROW_UP_YN_Q]"], True),
        ("不去医院吗？", ["[HEADSHAKE_NEG]", "[BROW_UP_YN_Q]"], True),
        ("Why can't I take the pill?", ["[HEADSHAKE_NEG]", "[BROW_FURROW_WH_Q]"], True),
        ("你去邊度？", ["[BROW_FURROW_WH_Q]"], False),
        ("你在哪里？", ["[BROW_FURROW_WH_Q]"], False),
        ("Are you home?", ["[BROW_UP_YN_Q]"], False),
        ("幾點食藥？", ["[BROW_FURROW_WH_Q]"], True),
        ("點去醫院？", ["[BROW_FURROW_WH_Q]"], True),
        ("几点吃药？", ["[BROW_FURROW_WH_Q]"], True),
        ("邊間診所？", ["[BROW_FURROW_WH_Q]"], True),
        ("要等幾耐？", ["[BROW_FURROW_WH_Q]"], False),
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


def test_fingerspelling_cjk_names_and_sentence_initial_english():
    assert [
        s["text"]
        for s in client.post("/api/plan-sign", json={"text": "阿明去醫院"}).json()[
            "fingerspelling_spans"
        ]
    ] == ["阿明"]
    assert [
        s["text"]
        for s in client.post("/api/plan-sign", json={"text": "小明吃药"}).json()[
            "fingerspelling_spans"
        ]
    ] == ["小明"]
    assert (
        client.post("/api/plan-sign", json={"text": "Good morning"}).json()[
            "fingerspelling_spans"
        ]
        == []
    )
    assert [
        s["text"]
        for s in client.post(
            "/api/plan-sign", json={"text": "Good morning, Alice"}
        ).json()["fingerspelling_spans"]
    ] == ["Alice"]
    assert [
        s["text"]
        for s in client.post("/api/plan-sign", json={"text": "ICU tomorrow"}).json()[
            "fingerspelling_spans"
        ]
    ] == ["ICU"]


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
def test_configured_llm_preserves_verbatim_caption_and_merges_tags(
    monkeypatch, backend, endpoint
):
    monkeypatch.setenv("OPENDEAF_LLM_BACKEND", backend)
    monkeypatch.setenv(
        "OPENDEAF_LLM_BASE_URL",
        "http://local" + ("/v1" if backend == "openai-compatible" else ""),
    )

    async def post(self, url, **kwargs):
        assert url.endswith(endpoint)
        msg = {
            "content": json.dumps(
                {
                    "caption": "唔去",
                    "gloss_sequence": ["GO", "NOT"],
                    "nmm_tags": ["[BROW_UP_YN_Q]"],
                }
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
        and r["caption"] == "Do not go"
        and r["llm_suggestion"] == "唔去"
        and r["gloss_sequence"] == ["GO", "NOT"]
        and "[HEADSHAKE_NEG]" in r["nmm_tags"]
    )

    # WH wins over YN when merging NMM tags
    wh = client.post("/api/plan-sign", json={"text": "Why go?"}).json()
    assert "[BROW_FURROW_WH_Q]" in wh["nmm_tags"]
    assert "[BROW_UP_YN_Q]" not in wh["nmm_tags"]


def test_high_stakes_suppresses_llm_suggestion_and_rechecks_proposal(monkeypatch):
    monkeypatch.setenv("OPENDEAF_LLM_BACKEND", "ollama")
    monkeypatch.setenv("OPENDEAF_LLM_BASE_URL", "http://local")

    async def post(self, url, **kwargs):
        msg = {
            "content": json.dumps(
                {
                    "caption": "快去醫院睇醫生",
                    "gloss_sequence": ["HOSPITAL", "GO"],
                    "nmm_tags": [],
                }
            )
        }
        return httpx.Response(
            200,
            request=httpx.Request("POST", url),
            json={"message": msg},
        )

    monkeypatch.setattr(httpx.AsyncClient, "post", post)
    # Input looks benign, but LLM proposal triggers high-stakes -> must flag high-stakes and suppress rewrite!
    r = client.post("/api/plan-sign", json={"text": "Feel dizzy"}).json()
    assert r["caption"] == "Feel dizzy"
    assert r["is_high_stakes"] is True
    assert r["llm_suggestion"] is None


def test_chat_uses_local_plan_without_second_llm_roundtrip(monkeypatch):
    monkeypatch.setenv("OPENDEAF_LLM_BACKEND", "ollama")
    monkeypatch.setenv("OPENDEAF_LLM_BASE_URL", "http://local")
    calls = 0

    async def post(self, url, **kwargs):
        nonlocal calls
        calls += 1
        return httpx.Response(
            200,
            request=httpx.Request("POST", url),
            json={"message": {"content": "我五點見你"}},
        )

    monkeypatch.setattr(httpx.AsyncClient, "post", post)
    r = client.post(
        "/api/chat", json={"text": "你好", "confirmed_by_signer": True}
    ).json()
    assert calls == 1
    assert r["text"] == "我五點見你"
    assert r["suggested_sign_plan"]["backend"] == "local-fallback"


@pytest.mark.parametrize(
    "env_vars",
    [
        {"OPENDEAF_LLM_BACKEND": "invalid-backend", "OPENDEAF_LLM_BASE_URL": "http://local"},
        {"OPENDEAF_LLM_BASE_URL": "file:///etc/passwd"},
        {"OPENDEAF_LLM_BASE_URL": "ftp://example.com"},
        {"OPENDEAF_LLM_BASE_URL": "localhost:11434"},
    ],
)
def test_invalid_llm_config_returns_503(monkeypatch, env_vars):
    for k, v in env_vars.items():
        monkeypatch.setenv(k, v)
    assert client.post("/api/plan-sign", json={"text": "hello"}).status_code == 503
    assert client.get("/api/health").status_code == 503


def test_invalid_asr_url_returns_503(monkeypatch):
    monkeypatch.setenv("OPENDEAF_ASR_BASE_URL", "file:///etc/passwd")
    r = client.post("/api/asr", files={"file": ("turn.wav", b"audio", "audio/wav")})
    assert r.status_code == 503


def test_remote_failure_logged_with_warning(monkeypatch, caplog):
    monkeypatch.setenv("OPENDEAF_LLM_BACKEND", "ollama")
    monkeypatch.setenv("OPENDEAF_LLM_BASE_URL", "http://local")

    async def post(self, url, **kwargs):
        raise httpx.ConnectError("connection refused")

    monkeypatch.setattr(httpx.AsyncClient, "post", post)
    with caplog.at_level(logging.WARNING):
        r = client.post("/api/plan-sign", json={"text": "你好"}).json()
    assert r["backend"] == "local-fallback"
    assert any("Remote LLM sign-planning failed" in rec.message for rec in caplog.records)


@pytest.mark.parametrize(
    "backend,path,field",
    [
        ("sensevoice", "/api/v1/asr", "files"),
        ("whisper.cpp", "/inference", "file"),
        ("openai-compatible", "/audio/transcriptions", "file"),
    ],
)
def test_asr_adapters_and_mime_normalization(monkeypatch, backend, path, field):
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
    r = client.post(
        "/api/asr",
        files={"file": ("turn.webm", b"audio", " Audio/WebM ; codecs=opus ")},
    )
    assert r.status_code == 200 and r.json()["text"] == "hello"


@pytest.mark.parametrize(
    "text,expected",
    [
        ("I do not drink water", ["WATER", "I", "DO NOT", "DRINK"]),
        ("I don’t drink water", ["WATER", "I", "DON'T", "DRINK"]),
        ("我唔食藥", ["藥", "我", "唔", "食"]),
        ("我不喝水", ["水", "我", "不", "喝"]),
    ],
)
def test_topic_comment_preserves_negation(text, expected):
    r = client.post("/api/plan-sign", json={"text": text}).json()
    assert r["gloss_sequence"] == expected and r["nmm_tags"] == ["[HEADSHAKE_NEG]"]


def test_zh_svo_guards_a_not_a_and_strips_particles():
    p1 = client.post("/api/plan-sign", json={"text": "你喝不喝水"}).json()
    assert p1["gloss_sequence"] != ["不喝水", "你", "喝"]
    assert "不喝水" not in p1["gloss_sequence"]
    assert p1["nmm_tags"] == ["[BROW_UP_YN_Q]"]

    p2 = client.post("/api/plan-sign", json={"text": "你去唔去醫院？"}).json()
    assert p2["gloss_sequence"] != ["唔去醫院", "你", "去"]
    assert "唔去醫院" not in p2["gloss_sequence"]
    assert p2["nmm_tags"] == ["[BROW_UP_YN_Q]"]

    p3 = client.post("/api/plan-sign", json={"text": "你食飯未"}).json()
    assert p3["gloss_sequence"] == ["飯", "你", "食"]
    assert p3["nmm_tags"] == ["[BROW_UP_YN_Q]"]

    # Clock time with 點 must NOT falsely trigger WH-question
    p4 = client.post("/api/plan-sign", json={"text": "我五點食藥"}).json()
    assert "[BROW_FURROW_WH_Q]" not in p4["nmm_tags"]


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


@pytest.mark.parametrize(
    "text",
    [
        "係咪飲水",
        "你喝不喝水",
        "有冇飲水？",
        "同意不同意",
        "喜歡唔喜歡",
        "方便不方便",
        "食飯唔食飯",
        "食飯未",
    ],
)
def test_a_not_a_and_clause_final_mei_are_questions_without_negation(text):
    plan = client.post("/api/plan-sign", json={"text": text}).json()
    assert plan["nmm_tags"] == ["[BROW_UP_YN_Q]"]


@pytest.mark.parametrize(
    "text",
    ["我未食藥", "我还未吃药", "我未同意做手術"],
)
def test_preverbal_mei_triggers_headshake_negation(text):
    plan = client.post("/api/plan-sign", json={"text": text}).json()
    assert "[HEADSHAKE_NEG]" in plan["nmm_tags"]
    assert plan["is_high_stakes"] is True


@pytest.mark.parametrize(
    "text",
    ["I can't breathe", "I can’t breathe", "I cannot breathe"],
)
def test_breathing_distress_flagged_high_stakes(text):
    plan = client.post("/api/plan-sign", json={"text": text}).json()
    assert plan["is_high_stakes"] is True


def test_high_stakes_consent_never_copies_llm_refusal_gloss_or_headshake(monkeypatch):
    monkeypatch.setenv("OPENDEAF_LLM_BACKEND", "ollama")
    monkeypatch.setenv("OPENDEAF_LLM_BASE_URL", "http://127.0.0.1:11434")

    class FakeClient:
        def __init__(self, *_, **__):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_):
            return False

        async def post(self, url, **kwargs):
            return httpx.Response(
                200,
                request=httpx.Request("POST", url),
                json={
                    "message": {
                        "content": json.dumps(
                            {
                                "caption": "我唔同意做手術",
                                "gloss_sequence": ["手術", "唔同意"],
                                "nmm_tags": ["[HEADSHAKE_NEG]"],
                            }
                        )
                    }
                },
            )

    monkeypatch.setattr(main.httpx, "AsyncClient", FakeClient)
    plan = client.post("/api/plan-sign", json={"text": "我同意做手術"}).json()
    assert plan["is_high_stakes"] is True
    assert plan["caption"] == "我同意做手術"
    assert plan["llm_suggestion"] is None
    assert "[HEADSHAKE_NEG]" not in plan["nmm_tags"]
    assert "唔同意" not in plan["gloss_sequence"]


def test_sensevoice_joins_cjk_segments_without_ascii_spaces(monkeypatch):
    monkeypatch.setenv("OPENDEAF_ASR_BACKEND", "sensevoice")
    monkeypatch.setenv("OPENDEAF_ASR_BASE_URL", "http://127.0.0.1:50000")

    class FakeClient:
        def __init__(self, *_, **__):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_):
            return False

        async def post(self, url, **kwargs):
            return httpx.Response(
                200,
                request=httpx.Request("POST", url),
                json={"result": [{"clean_text": "飲"}, {"clean_text": "水"}]},
            )

    monkeypatch.setattr(main.httpx, "AsyncClient", FakeClient)
    res = client.post(
        "/api/asr",
        data={"language": "yue"},
        files={"file": ("turn.wav", b"RIFF0000WAVE", "audio/wav")},
    )
    assert res.status_code == 200
    assert res.json()["text"] == "飲水"
