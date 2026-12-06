import json
import sys
from types import ModuleType
from uuid import UUID

import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from opendeaf_bridge import main
from opendeaf_bridge.motion_v3_runtime import MotionV3Runtime, stream_frames_as_od3m_chunks
from opendeaf_pose import motion_v3 as wire

SOCKET = "/api/v3/motion/stream"
DIAGNOSTIC = "diag_thumb_index_pinch"


@pytest.fixture
def client(monkeypatch):
    for name in ("VAE_CKPT", "CFM_CKPT", "TEXT_ENCODER", "DEVICE", "DTYPE", "SAMPLES_DIR"):
        monkeypatch.delenv(f"OPENDEAF_V3_{name}", raising=False)
    monkeypatch.setattr(main, "motion_v3_runtime", MotionV3Runtime())
    with TestClient(main.app) as client:
        yield client


def read_stream(socket):
    start = wire.CONTROL_MESSAGES.validate_json(socket.receive_text())
    assert isinstance(start, wire.StartMessage)
    assert start.rig_id == wire.RIG_ID
    assert start.rig_hash == wire.RIG_HASH
    assert start.fps == wire.FPS
    frames = []
    lengths = []
    while True:
        payload = socket.receive_bytes()
        chunk = wire.unpack_chunk(payload)
        assert len(payload) == wire.HEADER.size + wire.FRAME_SIZE * len(chunk.frames)
        assert chunk.stream_id == UUID(start.stream_id)
        assert chunk.first_frame_index == len(frames)
        assert chunk.metadata_revision == start.metadata_revision
        assert payload[6:8] == (b"\x01\x00" if chunk.final else b"\x00\x00")
        frames.extend(chunk.frames)
        lengths.append(len(chunk.frames))
        if chunk.final:
            break
    with pytest.raises(WebSocketDisconnect) as closed:
        socket.receive_bytes()
    assert closed.value.code == 1000
    return start, frames, lengths


def read_error(client, request):
    with client.websocket_connect(SOCKET) as socket:
        socket.send_json(request)
        error = socket.receive_json()
        assert error["type"] == "error"
        assert error["message"]
        with pytest.raises(WebSocketDisconnect) as closed:
            socket.receive_text()
        assert closed.value.code == 1000
        return error["code"]


def test_status_and_safe_sample_downloads(client, tmp_path, monkeypatch):
    sample_path = main.motion_v3_runtime.sample_path(DIAGNOSTIC)
    sample = sample_path.read_bytes()
    clips = tmp_path / "clips"
    clips.mkdir()
    (clips / "HKSL sample.od3m").write_bytes(sample)
    secret = tmp_path / "outside.od3m"
    secret.write_bytes(sample)
    (clips / "linked.od3m").symlink_to(secret)
    monkeypatch.setenv("OPENDEAF_V3_SAMPLES_DIR", str(clips))

    status = client.get("/api/v3/status").json()
    assert status == {
        "schema_id": wire.SCHEMA_ID, "rig_id": wire.RIG_ID, "rig_hash": wire.RIG_HASH,
        "fps": 30, "v3_model_ready": False, "engine_info": None,
        "available_samples": [
            "HKSL sample", "diag_index_pip_100deg", "diag_open_hands",
            "diag_palm_turnover_fixed_elbow", DIAGNOSTIC,
        ],
    }
    samples = client.get("/api/v3/samples").json()["samples"]
    assert {"name": "HKSL sample", "size_bytes": len(sample)} in samples
    assert {"name": DIAGNOSTIC, "size_bytes": len(sample)} in samples
    for name in (DIAGNOSTIC, f"{DIAGNOSTIC}.od3m", "HKSL%20sample"):
        response = client.get(f"/api/v3/samples/{name}")
        assert response.status_code == 200
        assert response.headers["content-type"] == "application/octet-stream"
        assert response.content == sample
    for name in ("%2E%2E%2Foutside.od3m", "..%5Coutside.od3m", "%252E%252E%252Foutside.od3m", "linked.od3m"):
        assert client.get(f"/api/v3/samples/{name}").status_code == 404
    assert read_error(client, {"type": "sample", "name": "../outside.od3m"}) == "sample_not_found"


def test_sample_mode_rechunks_diagnostic(client):
    expected = wire.unpack_chunk(client.get(f"/api/v3/samples/{DIAGNOSTIC}").content)
    with client.websocket_connect(SOCKET) as socket:
        socket.send_json({"mode": "sample", "name": DIAGNOSTIC, "chunk_size": 6})
        start, frames, lengths = read_stream(socket)
    assert tuple(frames) == expected.frames
    assert lengths == [6] * 10
    assert start.stream_id != str(expected.stream_id)


def test_configured_but_unavailable_model_preserves_sample_preview(client, monkeypatch):
    monkeypatch.setenv("OPENDEAF_V3_VAE_CKPT", "vae")
    monkeypatch.setenv("OPENDEAF_V3_CFM_CKPT", "cfm")
    monkeypatch.setitem(sys.modules, "opensign_v3.inference", None)
    assert client.get("/health").status_code == 200
    assert client.get("/api/v3/status").json()["v3_model_ready"] is False
    command = {"type": "synthesize", "text": "we eat dinner at home"}
    assert read_error(client, command) == "v3_model_unavailable"
    with client.websocket_connect(SOCKET) as socket:
        socket.send_json({**command, "fallback_sample": DIAGNOSTIC, "chunk_size": 7})
        _, frames, lengths = read_stream(socket)
    assert len(frames) == 60
    assert lengths == [7] * 8 + [4]


def test_synthesis_uses_configured_engine_and_applies_safety_first(client, monkeypatch):
    calls = []
    expected = [wire.MotionFrame(root=(i / 8, 1., 0.)) for i in range(13)]

    class FakeEngine:
        @classmethod
        def from_checkpoints(cls, vae_dir, cfm_dir, **options):
            calls.append(("load", vae_dir, cfm_dir, options))
            return cls()

        def info(self):
            return {"device": "mock"}

        def synthesize(self, text, **options):
            calls.append(("synthesize", text, options))
            return expected

    inference = ModuleType("opensign_v3.inference")
    inference.OpenSignV3Engine = FakeEngine
    monkeypatch.setitem(sys.modules, "opensign_v3.inference", inference)
    monkeypatch.setenv("OPENDEAF_V3_VAE_CKPT", "vae")
    monkeypatch.setenv("OPENDEAF_V3_CFM_CKPT", "cfm")
    monkeypatch.setenv("OPENDEAF_V3_TEXT_ENCODER", "text-encoder")
    monkeypatch.setenv("OPENDEAF_V3_DEVICE", "cpu")
    for unsafe in ("唔好食藥", "Call 999", "Do not resuscitate", "take this blood pressure pill"):
        assert read_error(client, {
            "type": "synthesize", "text": unsafe, "fallback_sample": True,
        }) == "safety_blocked"
    assert not calls

    status = client.get("/api/v3/status").json()
    assert status["v3_model_ready"] is True
    assert status["engine_info"] == {"device": "mock"}
    command = {
        "type": "synthesize", "text": "we eat dinner at home", "sign_language": "hksl",
        "chunk_size": 6, "duration_frames": 13, "num_steps": 8, "solver": "midpoint",
        "cfg_scales": [1.6, 3.2, 3.2, 2.2], "seed": 23,
    }
    with client.websocket_connect(SOCKET) as socket:
        socket.send_json(command)
        _, frames, lengths = read_stream(socket)
    assert frames == expected
    assert lengths == [6, 6, 1]
    assert calls == [
        ("load", "vae", "cfm", {"text_encoder_model": "text-encoder", "device": "cpu", "dtype": "bfloat16"}),
        ("synthesize", command["text"], {
            "sign_language": "hksl", "duration_frames": 13, "num_steps": 8,
            "solver": "midpoint", "cfg_scales": (1.6, 3.2, 3.2, 2.2), "seed": 23,
        }),
    ]


@pytest.mark.parametrize("command", [
    [],
    {"type": "sample", "chunk_size": 0},
    {"type": "sample", "chunk_size": "6"},
    {"type": "synthesize", "text": "dinner", "cfg_scales": [1, 2]},
])
def test_malformed_commands_close_with_protocol_error(client, command):
    assert read_error(client, command) == "invalid_request"


def test_pack_stream_loci_and_empty_final_chunk():
    stream_id = "01234567-89AB-4DEF-8123-0123456789AB"
    start, loci, chunks = stream_frames_as_od3m_chunks(
        [], stream_id=stream_id, loci_anchors={"LOC_L": [0., 1., 2.], "LOC_R": None},
        source_span_ids=["video:12-24"],
    )
    start = wire.CONTROL_MESSAGES.validate_json(json.dumps(start))
    loci = wire.CONTROL_MESSAGES.validate_json(json.dumps(loci))
    assert start.stream_id == stream_id.lower() == loci.stream_id
    assert loci.anchors.LOC_L == (0., 1., 2.)
    assert loci.source_span_ids == ["video:12-24"]
    assert start.metadata_revision < loci.metadata_revision
    assert len(chunks) == 1
    assert wire.unpack_chunk(chunks[0]) == wire.MotionChunk(
        UUID(stream_id), 0, loci.metadata_revision, True, (),
    )
