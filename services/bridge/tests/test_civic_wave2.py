"""Wave 2 Civic Safety, Receipt, and Slow-Client Backpressure Tests (THM-SLA-4 & THM-SLA-5)."""
from __future__ import annotations

import asyncio
import time

import anyio
import pytest
from fastapi.testclient import TestClient

from opendeaf_bridge import main as bridge_main


def test_civic_verify_endpoint_returns_receipt_and_high_stakes_banner():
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
    assert body["bend_laws_verified"] is True
    assert len(body["manifest_hash"]) == 24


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
