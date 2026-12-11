"""Wave 2 Civic Safety, Receipt, and Slow-Client Backpressure Tests (THM-SLA-4 & THM-SLA-5)."""
from __future__ import annotations

import asyncio
import time
from types import SimpleNamespace

import anyio
import pytest
from fastapi.testclient import TestClient

from opendeaf_bridge import main as bridge_main


def test_civic_verify_endpoint_returns_unverified_cold_receipt_and_high_stakes_banner(monkeypatch):
    monkeypatch.setattr(bridge_main, "motion_v3_runtime", bridge_main.MotionV3Runtime())
    client = TestClient(bridge_main.app)
    resp = client.post(
        "/api/v3/civic/verify",
        json={"text": "每日食兩次，每次一粒五百毫克，唔好空肚食", "sign_language": "hksl"},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["type"] == "civic_receipt"
    assert body["schema_id"] == "opendeaf.civic_receipt.v1"
    assert body["is_high_stakes"] is True
    assert body["safety_banner_required"] is True
    assert body["dropped_token_count"] == 0
    assert body["verification_passed"] is body["bend_laws_verified"] is False
    assert body["clause_count"] == 0
    assert body["violations"] == ["preview_schedule_unavailable"]
    assert len(body["manifest_hash"]) == 24


def test_civic_preview_shares_model_slot_with_streams(monkeypatch):
    runtime = bridge_main.MotionV3Runtime()
    calls = []

    def preview(text, **kwargs):
        assert runtime._synth_lock.locked()
        calls.append(text)
        return None

    bank = SimpleNamespace(plan_utterance_anchors=preview)
    runtime._loaded_state = SimpleNamespace(config=runtime._desired_config(), engine=SimpleNamespace(lexicon_bank=bank))
    monkeypatch.setattr(bridge_main, "motion_v3_runtime", runtime)
    client = TestClient(bridge_main.app)
    path = "/api/v3/civic/verify"
    request = {"text": "大家好", "sign_language": "hksl"}
    with runtime._synthesis_slot():
        response = client.post(path, json=request)
        assert response.status_code == 503
        assert response.headers["Retry-After"] == "1"
        assert not calls
    response = client.post(path, json=request)
    assert response.status_code == 200
    assert response.json()["violations"] == ["preview_schedule_unavailable"]
    assert response.json()["verification_passed"] is False
    assert calls == ["大家好"]


def test_thm_sla_4_slow_client_send_timeout_evicts_promptly():
    class _StalledWebSocket:
        async def send_bytes(self, chunk: bytes) -> None:
            await anyio.sleep(5.0)

    async def _run():
        t0 = time.monotonic()
        with pytest.raises(TimeoutError):
            await bridge_main._send_bytes_bounded(_StalledWebSocket(), b"chunk", timeout_s=0.15)
        return time.monotonic() - t0

    elapsed = asyncio.run(_run())
    assert elapsed < 0.5, f"Slow-client send timeout took too long: {elapsed:.2f}s"
