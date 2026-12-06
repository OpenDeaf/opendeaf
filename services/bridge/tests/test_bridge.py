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


def test_neural_endpoints_safety_wall_and_confirmation_invariants(monkeypatch, tmp_path):
    # Clear neural env vars -> unconfigured by default
    monkeypatch.delenv("OPENDEAF_NEURAL_TOKENIZER_CKPT", raising=False)
    monkeypatch.delenv("OPENDEAF_NEURAL_BILM_ADAPTER", raising=False)

    h = client.get("/api/health").json()
    assert h["neural_backend"] == "unconfigured"
    assert client.get("/health").json()["neural_backend"] == "unconfigured"

    unconf_slg = client.post("/api/neural-slg", json={"text": "hello family"}).json()
    assert unconf_slg["status"] == "unconfigured" and unconf_slg["frames"] == []

    # High-stakes blocks even when unconfigured or configured
    hs_unconf = client.post("/api/neural-slg", json={"text": "唔好食藥"}).json()
    assert hs_unconf["status"] == "blocked_high_stakes" and hs_unconf["is_high_stakes"] is True

    # Configure fake checkpoints + fake runtime to verify SLG/SLT routing and hard safety block
    tok = tmp_path / "tok.safetensors"
    bilm = tmp_path / "bilm.safetensors"
    tok.write_bytes(b"stub")
    bilm.write_bytes(b"stub")
    monkeypatch.setenv("OPENDEAF_NEURAL_TOKENIZER_CKPT", str(tok))
    monkeypatch.setenv("OPENDEAF_NEURAL_BILM_ADAPTER", str(bilm))

    calls = {"slg": 0, "slt": 0}

    class FakeRuntime:
        def generate_slg(self, **kwargs):
            calls["slg"] += 1
            return {
                "frames": [[0.0] * 356 for _ in range(24)],
                "fps": 24,
                "generated_ticks": 6,
                "unique_tokens": {"body": 3, "lh": 4, "rh": 4, "face": 2},
                "sign_language": kwargs["sign_language"],
                "written_script": kwargs["written_script"],
                "backbone": "Qwen/Qwen3-4B",
                "device": "cuda",
            }

        def translate_slt(self, **kwargs):
            calls["slt"] += 1
            return {
                "status": "ok",
                "text": "今晚食飯",
                "confidence": 0.88,
                "requires_signer_confirmation": True,
                "sign_language": kwargs["sign_language"],
                "written_script": kwargs["written_script"],
                "backbone": "Qwen/Qwen3-4B",
            }

    monkeypatch.setattr(main, "get_neural_runtime", lambda: FakeRuntime())
    assert client.get("/api/health").json()["neural_backend"] == "opendeaf-bilm"

    # High-stakes phrases MUST NOT invoke neural runtime at all
    for bad in ("唔好食藥", "Call 999", "take this blood pressure pill"):
        blocked = client.post("/api/neural-slg", json={"text": bad}).json()
        assert blocked["status"] == "blocked_high_stakes"
        assert blocked["is_high_stakes"] is True
        assert blocked["frames"] == []
    assert calls["slg"] == 0

    # Normal turn invokes runtime and returns 24 FPS [T, 356] frames
    ok = client.post(
        "/api/neural-slg",
        json={"text": "we eat dinner at home", "sign_language": "hksl", "written_script": "zh-Hant-HK"},
    ).json()
    assert ok["status"] == "ok" and ok["fps"] == 24 and len(ok["frames"]) == 24
    assert calls["slg"] == 1

    # SLT always requires explicit signer confirmation and rejects malformed frames
    bad_slt = client.post("/api/neural-slt", json={"features": [[0.0] * 10]})
    assert bad_slt.status_code == 422

    slt_ok = client.post("/api/neural-slt", json={"features": [[0.0] * 356 for _ in range(8)]}).json()
    assert slt_ok["status"] == "ok"
    assert slt_ok["text"] == "今晚食飯"
    assert slt_ok["requires_signer_confirmation"] is True
    assert slt_ok["is_high_stakes"] is False
    assert calls["slt"] == 1

    # Codex P0/P1 regression: unrecognized medical/legal/prohibitive/dosage/financial/fire imperatives fail closed
    for p0_bad in (
        "Do not resuscitate",
        "Do not inject insulin",
        "I do not plead guilty",
        "唔好打胰島素",
        "Do not touch the switch",
        "Give him 10 units of Humalog",
        "Give him ten units of Humalog",
        "Give him sixteen units of Humalog with dinner",
        "Give him ten milligrams of cetirizine",
        "Give him Humalog 10U with dinner",
        "畀佢十六個單位",
        "給他二十四毫克",
        "Transfer all my savings",
        "Call the fire department",
        "轉晒啲錢畀佢",
        "Sign the waiver",
        "Take 200 mg right now",
    ):
        res_bad = client.post("/api/neural-slg", json={"text": p0_bad, "sign_language": "asl"}).json()
        assert res_bad["status"] == "blocked_high_stakes", f"Failed to block: {p0_bad}"
        assert res_bad["is_high_stakes"] is True
        assert res_bad["frames"] == []

        # /api/plan-sign MUST flag medical/legal/dosage/financial/fire source phrases even if a known phrase maps to '好'
        if p0_bad != "Do not touch the switch":
            plan_bad = client.post(
                "/api/plan-sign",
                json={
                    "text": p0_bad,
                    "sign_language": "hksl",
                    "written_script": "zh-Hant-HK",
                    "known_phrases": [
                        {
                            "id": "trap-ok",
                            "signLanguage": "hksl",
                            "meaningYue": "好",
                            "meaningZh": "好",
                            "meaningEn": p0_bad,
                            "glossHint": "GOOD",
                        }
                    ],
                },
            ).json()
            assert plan_bad["is_high_stakes"] is True, f"/api/plan-sign failed to flag: {p0_bad}"

    # Unmatched non-allowlisted phrasing defaults to caption_only (never reaches neural runtime)
    unmatched = client.post("/api/neural-slg", json={"text": "Push the red button", "sign_language": "asl"}).json()
    assert unmatched["status"] == "caption_only"
    assert unmatched["is_high_stakes"] is False
    assert unmatched["frames"] == []

    # [HEADSHAKE_NEG] also forces fail-closed caption-only handling
    neg_tag = client.post(
        "/api/neural-slg",
        json={"text": "Okay", "sign_language": "hksl", "nmm_tags": ["[HEADSHAKE_NEG]"]},
    ).json()
    assert neg_tag["status"] == "blocked_high_stakes" and neg_tag["frames"] == []

    # Unsupported language ('family', 'lse') and over-length inputs (chars, English words, CJK + NMM budget)
    assert client.post("/api/neural-slg", json={"text": "Hello", "sign_language": "family"}).json()["status"] == "unsupported_language"
    assert client.post("/api/neural-slg", json={"text": "Hello", "sign_language": "lse"}).json()["status"] == "unsupported_language"
    assert client.post("/api/neural-slg", json={"text": " ".join(["hi"] * 48), "sign_language": "asl"}).json()["status"] == "input_too_long"
    assert client.post("/api/neural-slg", json={"text": "hello " * 50, "sign_language": "asl"}).json()["status"] == "input_too_long"
    assert client.post("/api/neural-slg", json={"text": "屋企食飯" * 8, "sign_language": "hksl"}).json()["status"] == "input_too_long"
    assert client.post("/api/neural-slt", json={"features": [[0.0] * 356 for _ in range(8)], "sign_language": "family"}).json()["status"] == "unsupported_language"
    assert client.post("/api/neural-slt", json={"features": [[0.0] * 356 for _ in range(601)], "sign_language": "hksl"}).json()["status"] == "input_too_long"
    assert calls["slg"] == 1 and calls["slt"] == 1

    # /api/health advertises supported neural capabilities & limits
    h_cfg = client.get("/api/health").json()
    assert h_cfg["neural_supported_sign_languages"] == ["hksl", "csl", "asl"]
    assert h_cfg["neural_max_text_tokens"] == 47
    assert h_cfg["neural_max_slt_frames"] == 600


@pytest.fixture
def checkpoint_runtime(monkeypatch, tmp_path):
    from types import SimpleNamespace

    import torch
    from safetensors.torch import save_file
    from opendeaf_bilm import OpenDeafVocabSpec, train_bilm
    from opendeaf_bridge.neural_runtime import NeuralSignRuntime
    from opendeaf_tokenizer import PartAwareFSQVAE

    tokenizer_ckpt = tmp_path / "pose.safetensors"
    adapter_ckpt = tmp_path / "adapter.safetensors"
    adapter_ckpt.touch()
    vocab = OpenDeafVocabSpec(base_vocab_size=512)
    prompts = {"slg": [], "slt": []}
    part_ids = torch.zeros((1, 1), dtype=torch.long)

    def generate_sign_tokens(prompt_ids, **kwargs):
        prompts["slg"].append(prompt_ids.tolist()[0])
        return SimpleNamespace(body_ids=part_ids, lh_ids=part_ids, rh_ids=part_ids, face_ids=part_ids)

    def generate_text_from_sign(latents, prompt_ids, **kwargs):
        prompts["slt"].append(prompt_ids.tolist()[0])
        return SimpleNamespace(token_ids=torch.tensor([[73, 106, 257]]), confidence=torch.ones(1))


    class PoseTokenizer:
        def eval(self):
            return self

        def parameters(self):
            return ()

        def decode_indices(self, *parts):
            return torch.full((1, 4, 356), 0.25)

        def encode(self, features):
            return SimpleNamespace(concat_codes=lambda: torch.zeros((1, 1, 16)))

    class BiLM:
        def __init__(self, adapter_meta):
            self.adapter_meta = adapter_meta
            self.vocab = vocab
            self.generate_sign_tokens = generate_sign_tokens
            self.generate_text_from_sign = generate_text_from_sign

        def to(self, device):
            return self

        def eval(self):
            return self

        def load_adapter_checkpoint(self, path, *, strict):
            assert strict
            return self.adapter_meta

    monkeypatch.setattr(PartAwareFSQVAE, "load_checkpoint", lambda *args, **kwargs: PoseTokenizer())
    monkeypatch.setattr(train_bilm.AutoTokenizer, "from_pretrained", lambda *args: None)
    def load(tokenizer_meta, adapter_meta, **options):
        save_file(
            {"unused": torch.zeros(1)}, str(tokenizer_ckpt),
            metadata={"extra_json": json.dumps(tokenizer_meta)},
        )
        monkeypatch.setattr(train_bilm, "build_model_from_config", lambda *args, **kwargs: BiLM(adapter_meta))
        runtime = NeuralSignRuntime(
            tokenizer_ckpt=tokenizer_ckpt, bilm_adapter=adapter_ckpt, device="cpu", **options,
        )
        monkeypatch.setattr(main, "get_neural_runtime", lambda: runtime)
        return vocab, prompts

    return load


@pytest.mark.parametrize(
    ("tokenizer_meta", "adapter_meta", "verified", "has_arkit_face"),
    [
        ({}, {}, False, False),
        ({"has_arkit_face": True}, {"has_arkit_face": True}, False, True),
        ({"has_arkit_face": True}, {}, False, False),
        ({}, {"has_arkit_face": True}, False, False),
        ({"has_arkit_face": False}, {"has_arkit_face": True}, False, False),
        ({"has_arkit_face": True}, {"nmm_mode": "full"}, False, False),
        ({}, {}, True, True),
        ({"has_arkit_face": False}, {}, True, False),
        ({"has_arkit_face": True}, {"nmm_mode": "2d_only"}, True, False),
    ],
)
def test_neural_slg_uses_checkpoint_nmm_capability(
    checkpoint_runtime, tokenizer_meta, adapter_meta, verified, has_arkit_face,
):
    vocab, prompts = checkpoint_runtime(tokenizer_meta, adapter_meta, verified_legacy_arkit=verified)
    result = client.post("/api/neural-slg", json={"text": "we eat dinner at home"}).json()
    assert result["status"] == "ok" and result["has_arkit_face"] is has_arkit_face
    assert prompts["slg"][0][0] == vocab.text_lang_id("zh-Hant")
    assert prompts["slg"][0][2] == vocab.token_to_id("<|nmm:full|>" if has_arkit_face else "<|nmm:2d_only|>")
    first_frame = result["frames"][0]
    assert first_frame[294:346] == [0.25 if has_arkit_face else 0.0] * 52
    assert first_frame[293] == first_frame[346] == 0.25



@pytest.mark.parametrize(("profile", "language", "script", "expected"), [
    ("gb10_v2_legacy", "hksl", "zh-Hant-HK", "yue"),
    ("gb10_v2_legacy", "hksl", "ZH-hant-hk", "yue"),
    ("gb10_v2_legacy", "hksl", "yue", "yue"),
    ("gb10_v2_legacy", "hksl", "zh-Hans", "zh-Hans"),
    ("gb10_v2_legacy", "hksl", "en", "en"),
    ("gb10_v2_legacy", "csl", "zh-Hant-HK", "zh-Hant"),
    ("strict", "hksl", "zh-Hant-HK", "zh-Hant"),
    ("strict", "hksl", "yue", "yue"),
])
def test_neural_endpoints_capture_script_prompt(checkpoint_runtime, profile, language, script, expected):
    vocab, prompts = checkpoint_runtime({}, {}, prompt_profile=profile)
    assert vocab.text_lang_id("zh-Hant-HK") != vocab.text_lang_id("yue")
    request = {"sign_language": language, "written_script": script}
    slg = client.post("/api/neural-slg", json={
        **request, "text": "我哋喺屋企食飯", "nmm_tags": [],
        "max_sign_steps": 36, "min_sign_steps": 6,
    }).json()
    slt = client.post("/api/neural-slt", json={
        **request, "features": [[0.0] * 356] * 8, "has_arkit_face": False,
    }).json()
    assert slg["status"] == slt["status"] == "ok"
    assert slg["written_script"] == slt["written_script"] == script
    assert prompts["slg"][0][0] == prompts["slt"][0][1] == vocab.text_lang_id(expected)


def test_legacy_prompt_uses_unrestricted_effective_language(checkpoint_runtime):
    vocab, prompts = checkpoint_runtime({}, {}, prompt_profile="gb10_v2_legacy")
    response = client.post("/api/neural-slg", json={
        "text": "我哋喺屋企食飯", "sign_language": "family", "written_script": "zh-Hant-HK",
        "unrestricted": True, "nmm_tags": [],
    }).json()
    assert response["status"] == "ok"
    assert response["sign_language"] == "hksl" and response["written_script"] == "zh-Hant-HK"
    assert prompts["slg"][0][0] == vocab.text_lang_id("yue")


def test_prompt_profile_invalidates_runtime_cache(monkeypatch):
    from opendeaf_bridge.neural_runtime import get_neural_runtime

    monkeypatch.setenv("OPENDEAF_NEURAL_TOKENIZER_CKPT", "pose.safetensors")
    monkeypatch.setenv("OPENDEAF_NEURAL_BILM_ADAPTER", "bilm.safetensors")
    monkeypatch.delenv("OPENDEAF_NEURAL_PROMPT_PROFILE", raising=False)
    strict = get_neural_runtime()
    assert strict.prompt_profile == "strict"
    assert get_neural_runtime() is strict
    monkeypatch.setenv("OPENDEAF_NEURAL_PROMPT_PROFILE", "gb10_v2_legacy")
    legacy = get_neural_runtime()
    assert legacy is not strict and legacy.prompt_profile == "gb10_v2_legacy"

def test_bridge_imports_without_torch_and_bounds_neural_concurrency(monkeypatch, tmp_path):
    import asyncio
    import os
    import subprocess
    import sys
    import threading
    from pathlib import Path

    import httpx

    # 1. Verify bridge imports cleanly without torch installed / importable
    bridge_root = str(Path(main.__file__).resolve().parents[1])
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; sys.modules['torch'] = None; import opendeaf_bridge.main as m; assert hasattr(m, 'app')",
        ],
        env={**os.environ, "PYTHONPATH": bridge_root},
        capture_output=True,
        text=True,
        check=True,
    )
    assert proc.returncode == 0

    # 2. Bounded neural semaphore returns fast 503 Retry-After when worker is saturated while /api/health stays 200
    tok = tmp_path / "tok.safetensors"
    bilm = tmp_path / "bilm.safetensors"
    tok.write_bytes(b"stub")
    bilm.write_bytes(b"stub")
    monkeypatch.setenv("OPENDEAF_NEURAL_TOKENIZER_CKPT", str(tok))
    monkeypatch.setenv("OPENDEAF_NEURAL_BILM_ADAPTER", str(bilm))
    monkeypatch.setenv("OPENDEAF_NEURAL_MAX_INFLIGHT", "1")
    monkeypatch.setenv("OPENDEAF_NEURAL_QUEUE_TIMEOUT", "0.05")

    entered = threading.Event()
    release = threading.Event()

    class SlowRuntime:
        def generate_slg(self, **kwargs):
            entered.set()
            release.wait(timeout=3.0)
            return {
                "frames": [[0.0] * 356 for _ in range(6)],
                "fps": 24,
                "generated_ticks": 6,
                "unique_tokens": {"body": 2, "lh": 2, "rh": 2, "face": 2},
                "sign_language": kwargs["sign_language"],
                "written_script": kwargs["written_script"],
                "backbone": "Qwen/Qwen3-4B",
                "device": "cpu",
            }

    monkeypatch.setattr(main, "get_neural_runtime", lambda: SlowRuntime())

    async def _exercise():
        transport = httpx.ASGITransport(app=main.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as ac:
            t1 = asyncio.create_task(
                ac.post("/api/neural-slg", json={"text": "we eat dinner", "sign_language": "asl"})
            )
            for _ in range(100):
                if entered.is_set():
                    break
                await asyncio.sleep(0.005)
            assert entered.is_set()
            health_r = await ac.get("/api/health")
            assert health_r.status_code == 200
            r2 = await ac.post("/api/neural-slg", json={"text": "we drink tea", "sign_language": "asl"})
            assert r2.status_code == 503
            assert r2.headers.get("retry-after") == "1"
            release.set()
            r1 = await t1
            assert r1.status_code == 200 and r1.json()["status"] == "ok"

    asyncio.run(_exercise())


def test_bridge_optional_static_pwa_serving_and_traversal_guard(monkeypatch, tmp_path):
    static_root = tmp_path / "dist"
    assets_dir = static_root / "assets"
    assets_dir.mkdir(parents=True)
    index_html = static_root / "index.html"
    index_html.write_text("<html><body>OpenDeaf Family Beta</body></html>", encoding="utf-8")
    js_file = assets_dir / "app.js"
    js_file.write_text("console.log('opendeaf');", encoding="utf-8")
    secret_file = tmp_path / "secret.txt"
    secret_file.write_text("TOP_SECRET", encoding="utf-8")

    monkeypatch.setenv("OPENDEAF_STATIC_DIR", str(static_root))
    client = TestClient(main.app)

    root_res = client.get("/")
    assert root_res.status_code == 200 and "OpenDeaf Family Beta" in root_res.text

    asset_res = client.get("/assets/app.js")
    assert asset_res.status_code == 200 and "opendeaf" in asset_res.text

    spa_res = client.get("/studio/recordings")
    assert spa_res.status_code == 200 and "OpenDeaf Family Beta" in spa_res.text

    assert client.get("/api/missing").status_code == 404
    with pytest.raises(main.HTTPException) as exc:
        main.serve_pwa("../secret.txt")
    assert exc.value.status_code == 404


def test_bridge_unrestricted_live_slg_bypasses_vocab_length_and_family_limits(monkeypatch, tmp_path):
    tok = tmp_path / "tok.safetensors"
    bilm = tmp_path / "bilm.safetensors"
    tok.write_bytes(b"stub")
    bilm.write_bytes(b"stub")
    monkeypatch.setenv("OPENDEAF_NEURAL_TOKENIZER_CKPT", str(tok))
    monkeypatch.setenv("OPENDEAF_NEURAL_BILM_ADAPTER", str(bilm))

    calls = []

    class UnrestrictedStubRuntime:
        def generate_slg(self, **kwargs):
            calls.append(kwargs)
            steps = kwargs["max_sign_steps"]
            return {
                "frames": [[0.1] * 356 for _ in range(steps * 4)],
                "fps": 24,
                "generated_ticks": steps,
                "unique_tokens": {"body": 3, "lh": 3, "rh": 3, "face": 2},
                "sign_language": kwargs["sign_language"],
                "written_script": kwargs["written_script"],
                "backbone": "Qwen/Qwen3-4B",
                "device": "cpu",
            }

    monkeypatch.setattr(main, "get_neural_runtime", lambda: UnrestrictedStubRuntime())
    client = TestClient(main.app)

    # Default unrestricted=False still blocks out-of-vocab text with digits
    default_res = client.post(
        "/api/neural-slg",
        json={"text": "今日天氣好正123，我陣間去飲茶", "sign_language": "hksl"},
    ).json()
    assert default_res["status"] == "caption_only" and default_res["frames"] == []
    assert len(calls) == 0

    # unrestricted=True allows arbitrary out-of-vocab text, digits, >47 tokens, and maps 'family' -> 'hksl'
    live_res = client.post(
        "/api/neural-slg",
        json={
            "text": "今日天氣好正123，我陣間去飲茶 " * 5,
            "sign_language": "family",
            "written_script": "zh-Hant-HK",
            "max_sign_steps": 14,
            "min_sign_steps": 4,
            "unrestricted": True,
        },
    ).json()
    assert live_res["status"] == "ok"
    assert live_res["sign_language"] == "hksl"
    assert len(live_res["frames"]) == 56
    assert calls[0]["unrestricted"] is True
    assert calls[0]["max_sign_steps"] == 14
