import json
import sys
from threading import Event
from types import ModuleType
from uuid import UUID

import anyio
import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from opendeaf_bridge import main
from opendeaf_bridge.motion_v3_runtime import ModelUnavailableError, MotionV3Runtime, stream_frames_as_od3m_chunks
from opendeaf_pose import motion_v3 as wire

SOCKET = "/api/v3/motion/stream"
DIAGNOSTIC = "diag_thumb_index_pinch"
CAPABILITIES = ["provenance_v1", "clause_plan_v1", "incremental_commits_v1"]
SYNTHESIS = {"type": "synthesize", "text": "we eat dinner at home"}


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
        "fps": 30, "v3_model_ready": False, "can_synthesize": False,
        "model_state": "unconfigured", "capabilities": CAPABILITIES,
        "supported_controls": [], "engine_info": None,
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
    monkeypatch.setitem(sys.modules, "opendeaf_motion.inference", None)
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

    inference = ModuleType("opendeaf_motion.inference")
    inference.OpenDeafMotionEngine = FakeEngine
    monkeypatch.setitem(sys.modules, "opendeaf_motion.inference", inference)
    monkeypatch.setenv("OPENDEAF_V3_VAE_CKPT", "vae")
    monkeypatch.setenv("OPENDEAF_V3_CFM_CKPT", "cfm")
    monkeypatch.setenv("OPENDEAF_V3_TEXT_ENCODER", "text-encoder")
    monkeypatch.setenv("OPENDEAF_V3_DEVICE", "cpu")
    for unsafe in ("唔好食藥", "Call 999", "Do not resuscitate", "take this blood pressure pill"):
        assert read_error(client, {
            "type": "synthesize", "text": unsafe, "fallback_sample": True,
        }) == "safety_blocked"
    assert not calls

    # Read-only status MUST NOT trigger cold checkpoint load; reports configured_cold & can_synthesize=True.
    cold_status = client.get("/api/v3/status").json()
    assert cold_status["v3_model_ready"] is False
    assert cold_status["can_synthesize"] is True
    assert cold_status["model_state"] == "configured_cold"
    assert cold_status["engine_info"] is None
    assert not calls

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
    # Once loaded by synthesis, read-only status reflects ready state and engine_info.
    warm_status = client.get("/api/v3/status").json()
    assert warm_status["v3_model_ready"] is True
    assert warm_status["can_synthesize"] is True
    assert warm_status["model_state"] == "ready"
    assert warm_status["engine_info"] == {"device": "mock"}


@pytest.mark.parametrize("command", [
    [],
    {"type": "sample", "chunk_size": 0},
    {"type": "sample", "chunk_size": "6"},
    {"type": "synthesize", "text": "dinner", "cfg_scales": [1, 2]},
    {**SYNTHESIS, "request_id": ""},
    {**SYNTHESIS, "request_id": "x" * 129},
    {**SYNTHESIS, "request_id": 42},
    {**SYNTHESIS, "unrecognized_field": True},
])
def test_malformed_commands_close_with_protocol_error(client, command):
    assert read_error(client, command) == "invalid_request"


def test_partial_client_clause_plan_is_rejected_before_synthesis(client):
    assert read_error(client, {
        "type": "synthesize",
        "text": "我唔飲水",
        "plan": [{"text": "我"}, {"text": "飲水"}],
        "fallback_sample": True,
    }) == "invalid_request"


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


def test_incremental_status_advertisement_does_not_lock_or_load(client, monkeypatch):
    class ForbiddenLoadLock:
        def __enter__(self):
            pytest.fail("Status must not enter the checkpoint load lock")

        def acquire(self, *_args, **_kwargs):
            pytest.fail("Status must not acquire the checkpoint load lock")

    runtime = main.motion_v3_runtime
    monkeypatch.setenv("OPENDEAF_V3_VAE_CKPT", "vae")
    monkeypatch.setenv("OPENDEAF_V3_CFM_CKPT", "cfm")
    monkeypatch.setattr(runtime, "_load_lock", ForbiddenLoadLock())
    monkeypatch.setattr(runtime, "ensure_loaded", lambda: pytest.fail("Status must not load the engine"))
    response = client.get("/api/v3/status")
    assert response.status_code == 200
    assert response.json()["model_state"] == "configured_cold"
    assert response.json()["capabilities"] == CAPABILITIES


def configure_streaming_engine(monkeypatch, engine):
    runtime = main.motion_v3_runtime
    monkeypatch.setattr(runtime, "ensure_loaded", lambda: (engine, engine.info()))
    return runtime


@pytest.mark.parametrize("supported", [[], ["[BROW_UP_YN_Q]"]], ids=["legacy-v2.1", "control-capable"])
def test_incremental_delivers_chunk_zero_before_chunk_one_and_rejects_busy(client, monkeypatch, supported):
    allow_second = Event()
    second_pull_started = Event()
    frames = tuple(wire.MotionFrame(root=(i / 8, 1.0, 0.0)) for i in range(9))
    caller = []

    class StreamingEngine:
        def info(self):
            return {"supported_controls": supported, "calibration_version": "test-calibration"}

        def stream_chunks(self, text, *, first_chunk_frames, steady_chunk_frames, plan, **options):
            caller.append(text)
            assert options["num_steps"] == 8 and options["duration_frames"] == 9
            assert options["solver"] == "euler" and options["seed"] == 23
            assert options["cfg_scales"] == (1.6, 3.2, 3.2, 2.2)
            assert plan[0].controls_requested == ("[BROW_UP_YN_Q]", "[HEADSHAKE_NEG]")
            assert (first_chunk_frames, steady_chunk_frames) == (3, 6)
            yield frames[:first_chunk_frames]
            second_pull_started.set()
            assert allow_second.wait(timeout=5), "Chunk one should wait for delivery of chunk zero"
            yield frames[first_chunk_frames:]

        def synthesize(self, *_args, **_kwargs):
            pytest.fail("The streaming ABI must be used in preference to synthesize()")

    runtime = configure_streaming_engine(monkeypatch, StreamingEngine())
    command = {
        **SYNTHESIS,
        "capabilities": CAPABILITIES,
        "request_id": "01234567-89ab-4def-8123-0123456789ab",
        "chunk_size": 6,  # iOS always sends the legacy default.
        "sign_language": "asl",
        "plan": [{
            "text": SYNTHESIS["text"], "source_span_id": "doc:clause-0",
            "nmm_tags": ["[BROW_UP_YN_Q]", "[HEADSHAKE_NEG]"],
        }],
        "num_steps": 8,
        "duration_frames": 9,
        "solver": "euler",
        "seed": 23,
    }
    with client.websocket_connect(SOCKET) as socket:
        try:
            socket.send_json(command)
            start = wire.NEGOTIATED_CONTROL_MESSAGES.validate_json(socket.receive_text())
            provenance = wire.NEGOTIATED_CONTROL_MESSAGES.validate_json(socket.receive_text())
            loci = wire.NEGOTIATED_CONTROL_MESSAGES.validate_json(socket.receive_text())
            first = wire.unpack_chunk(socket.receive_bytes())
            assert isinstance(start, wire.StartMessage)
            assert isinstance(provenance, wire.ProvenanceMessage)
            assert isinstance(loci, wire.LociMessage)
            assert start.stream_id == provenance.stream_id == loci.stream_id
            assert start.metadata_revision == provenance.metadata_revision == loci.metadata_revision == 0
            assert loci.source_span_ids == ["doc:clause-0"]
            assert provenance.stream_kind == "generated_render" and not provenance.sample_fallback
            assert provenance.calibration_version == "test-calibration"
            assert provenance.controls_applied == supported
            assert first == wire.MotionChunk(UUID(start.stream_id), 0, 0, False, frames[:3])
            assert second_pull_started.wait(timeout=2) and not allow_second.is_set()

            assert read_error(client, command) == "v3_model_busy"
            assert caller == [SYNTHESIS["text"]]
            assert runtime._synth_lock.locked()
        finally:
            allow_second.set()

        second = wire.unpack_chunk(socket.receive_bytes())
        final = wire.unpack_chunk(socket.receive_bytes())
        assert second == wire.MotionChunk(first.stream_id, 3, 0, False, frames[3:])
        assert final == wire.MotionChunk(first.stream_id, 9, 0, True, ())
        with pytest.raises(WebSocketDisconnect) as closed:
            socket.receive_bytes()
        assert closed.value.code == 1000
    assert not runtime._synth_lock.locked()


@pytest.mark.parametrize(("options", "expected"), [
    ({}, [6, 6, 0]),
    ({"capabilities": ["incremental_commits_v1"]}, [3, 6, 3, 0]),
    ({"capabilities": ["incremental_commits_v1"], "first_chunk_frames": 6}, [6, 6, 0]),
    ({"capabilities": ["incremental_commits_v1"], "chunk_size": 4, "first_chunk_frames": 2}, [2, 4, 4, 2, 0]),
    ({"capabilities": ["incremental_commits_v1"], "first_chunk_frames": 2, "steady_chunk_frames": 5}, [2, 5, 5, 0]),
])
def test_streaming_chunk_size_overrides(client, monkeypatch, options, expected):
    class StreamingEngine:
        def info(self):
            return {}

        def stream_chunks(self, _text, *, first_chunk_frames, steady_chunk_frames, **_options):
            frame = wire.MotionFrame()
            yield (frame,) * first_chunk_frames
            for offset in range(first_chunk_frames, 12, steady_chunk_frames):
                yield (frame,) * min(steady_chunk_frames, 12 - offset)

    configure_streaming_engine(monkeypatch, StreamingEngine())
    with client.websocket_connect(SOCKET) as socket:
        socket.send_json({**SYNTHESIS, **options})
        _, frames, lengths = read_stream(socket)
    assert len(frames) == 12
    assert lengths == expected


def test_disconnect_closes_iterator_and_releases_synthesis_slot(client, monkeypatch):
    pulls = []
    iterator_closed = Event()
    raw_send = main.WebSocket.send_bytes
    block_first_send = True

    async def send_then_wait_for_disconnect(websocket, payload):
        nonlocal block_first_send
        await raw_send(websocket, payload)
        if block_first_send:
            block_first_send = False
            await anyio.sleep_forever()

    class StreamingEngine:
        def info(self):
            return {}

        def stream_chunks(self, _text, **_options):
            try:
                for size in (3, 6):
                    pulls.append(size)
                    yield (wire.MotionFrame(),) * size
            finally:
                iterator_closed.set()

    runtime = configure_streaming_engine(monkeypatch, StreamingEngine())
    monkeypatch.setattr(main.WebSocket, "send_bytes", send_then_wait_for_disconnect)
    command = {**SYNTHESIS, "capabilities": ["incremental_commits_v1"]}
    with client.websocket_connect(SOCKET) as socket:
        socket.send_json(command)
        assert socket.receive_json()["type"] == "start"
        assert len(wire.unpack_chunk(socket.receive_bytes()).frames) == 3
        assert runtime._synth_lock.locked()
        socket.close()
        # The actual disconnect event closes the iterator, even before TestClient cancels the session.
        assert iterator_closed.wait(timeout=2)
    assert pulls == [3]
    assert not runtime._synth_lock.locked()

    with client.websocket_connect(SOCKET) as socket:
        socket.send_json(command)
        _, _, lengths = read_stream(socket)
    assert lengths == [3, 6, 0]


def test_disconnect_waits_for_inflight_pull_without_pulling_again(client, monkeypatch):
    pulling_second = Event()
    finish_second = Event()
    disconnect_seen = Event()
    pulls = []
    sent = []
    raw_receive = main.WebSocket.receive
    raw_send = main.WebSocket.send_bytes

    async def receive(websocket):
        message = await raw_receive(websocket)
        if message["type"] == "websocket.disconnect":
            disconnect_seen.set()
        return message

    async def send_bytes(websocket, payload):
        sent.append(wire.unpack_chunk(payload).first_frame_index)
        await raw_send(websocket, payload)

    class StreamingEngine:
        def info(self):
            return {}

        def stream_chunks(self, _text, **_options):
            frame = wire.MotionFrame()
            yield (frame,) * 3
            pulls.append(1)
            pulling_second.set()
            assert finish_second.wait(timeout=5)
            yield (frame,) * 6
            pulls.append(2)
            yield (frame,) * 6

    runtime = configure_streaming_engine(monkeypatch, StreamingEngine())
    monkeypatch.setattr(main.WebSocket, "receive", receive)
    monkeypatch.setattr(main.WebSocket, "send_bytes", send_bytes)
    with client.websocket_connect(SOCKET) as socket:
        try:
            socket.send_json({**SYNTHESIS, "capabilities": ["incremental_commits_v1"]})
            assert socket.receive_json()["type"] == "start"
            assert len(wire.unpack_chunk(socket.receive_bytes()).frames) == 3
            assert pulling_second.wait(timeout=2)
            socket.close()
            assert disconnect_seen.wait(timeout=2)
            assert runtime._synth_lock.locked()
        finally:
            finish_second.set()
    assert not runtime._synth_lock.locked()
    assert pulls == [1]
    assert sent == [0]


@pytest.mark.parametrize(("failure", "expected"), [
    (None, "motion_failed"),
    (ValueError, "motion_failed"),
    (ModelUnavailableError, "v3_model_unavailable"),
])
def test_incremental_first_pull_failure_precedes_start(client, monkeypatch, failure, expected):
    class StreamingEngine:
        def info(self):
            return {}

        def stream_chunks(self, _text, **_options):
            if failure is not None:
                raise failure
            yield from ()

    runtime = configure_streaming_engine(monkeypatch, StreamingEngine())
    command = {**SYNTHESIS, "capabilities": CAPABILITIES}
    assert read_error(client, command) == expected
    assert not runtime._synth_lock.locked()

    fallback_command = {**command, "fallback_sample": True}
    if failure is not ModelUnavailableError:
        assert read_error(client, fallback_command) == expected
        return

    with client.websocket_connect(SOCKET) as socket:
        socket.send_json(fallback_command)
        assert socket.receive_json()["type"] == "start"
        provenance = wire.NEGOTIATED_CONTROL_MESSAGES.validate_json(socket.receive_text())
        assert isinstance(provenance, wire.ProvenanceMessage)
        assert provenance.stream_kind == "diagnostic_sample" and provenance.sample_fallback
        chunks = [wire.unpack_chunk(socket.receive_bytes()) for _ in range(10)]
        assert chunks[-1].final and len(chunks[-1].frames) == 6


def test_committed_incremental_stream_never_switches_to_fallback(client, monkeypatch):
    class StreamingEngine:
        def info(self):
            return {}

        def stream_chunks(self, _text, **_options):
            yield (wire.MotionFrame(),) * 3
            raise ModelUnavailableError

    runtime = configure_streaming_engine(monkeypatch, StreamingEngine())
    with client.websocket_connect(SOCKET) as socket:
        socket.send_json({**SYNTHESIS, "capabilities": ["incremental_commits_v1"], "fallback_sample": True})
        assert socket.receive_json()["type"] == "start"
        assert not wire.unpack_chunk(socket.receive_bytes()).final
        error = socket.receive_json()
        assert error["type"] == "error" and error["code"] == "v3_model_unavailable"
        with pytest.raises(WebSocketDisconnect):
            socket.receive_bytes()
    assert not runtime._synth_lock.locked()


def test_status_never_loads_and_failed_config_can_retry(monkeypatch):
    clock = [10.0]
    load_attempts = 0

    class FlakyEngine:
        @classmethod
        def from_checkpoints(cls, vae_dir, cfm_dir, **options):
            nonlocal load_attempts
            load_attempts += 1
            if load_attempts == 1:
                raise RuntimeError("transient checkpoint load failure")
            return cls(cfm_dir)

        def __init__(self, cfm_dir):
            self.cfm_dir = cfm_dir

        def info(self):
            return {"device": "cpu", "cfm_dir": self.cfm_dir}

    inference = ModuleType("opendeaf_motion.inference")
    inference.OpenDeafMotionEngine = FlakyEngine
    monkeypatch.setitem(sys.modules, "opendeaf_motion.inference", inference)
    monkeypatch.setenv("OPENDEAF_V3_VAE_CKPT", "vae")
    monkeypatch.setenv("OPENDEAF_V3_CFM_CKPT", "cfm-v1")

    runtime = MotionV3Runtime(retry_backoff_s=5.0, monotonic=lambda: clock[0])

    # status() returns configured_cold immediately even while _load_lock is held and performs zero loads!
    with runtime._load_lock:
        snap = runtime.status()
    assert snap["model_state"] == "configured_cold"
    assert snap["v3_model_ready"] is False
    assert snap["can_synthesize"] is True
    assert load_attempts == 0

    # Attempt 1 fails -> enters bounded backoff without caching failed config as loaded.
    ready = []
    engine1, _ = runtime.ensure_loaded()
    ready.append(engine1 is not None)
    assert load_attempts == 1
    assert runtime.status()["model_state"] == "load_backoff"
    assert runtime.status()["v3_model_ready"] is False

    # During backoff window, retry is suppressed until monotonic clock advances.
    engine_backoff, _ = runtime.ensure_loaded()
    assert engine_backoff is None and load_attempts == 1

    # Advance past retry window -> attempt 2 succeeds -> attempt 3 hits cache!
    clock[0] += 5.1
    engine2, info2 = runtime.ensure_loaded()
    ready.append(engine2 is not None)
    engine3, _ = runtime.ensure_loaded()
    ready.append(engine3 is not None)
    assert ready == [False, True, True]
    assert load_attempts == 2
    assert info2 == {"device": "cpu", "cfm_dir": "cfm-v1"}
    assert runtime.status()["v3_model_ready"] is True
    assert runtime.status()["model_state"] == "ready"

    # Config change invalidates readiness immediately in read-only status() without loading.
    monkeypatch.setenv("OPENDEAF_V3_CFM_CKPT", "cfm-v2")
    changed = runtime.status()
    assert changed["v3_model_ready"] is False
    assert changed["can_synthesize"] is True
    assert changed["model_state"] == "configured_cold"
    assert load_attempts == 2
    engine4, info4 = runtime.ensure_loaded()
    assert engine4 is not None and info4["cfm_dir"] == "cfm-v2"
    assert load_attempts == 3


def test_abi_gated_plan_forwarding_and_type_error_not_retried(monkeypatch):
    from opendeaf_bridge.planning import build_clause_plans

    frame = wire.MotionFrame(root=(0.0, 1.0, 0.0))

    # 1. Legacy engine without `plan` parameter receives original keyword set cleanly.
    legacy_seen = []

    class LegacyEngine:
        @classmethod
        def from_checkpoints(cls, *args, **kwargs):
            return cls()

        def info(self):
            return {"device": "cpu"}

        def synthesize(self, text, *, seed=None, sign_language="hksl"):
            legacy_seen.append((text, seed, sign_language))
            return [frame]

    inference = ModuleType("opendeaf_motion.inference")
    inference.OpenDeafMotionEngine = LegacyEngine
    monkeypatch.setitem(sys.modules, "opendeaf_motion.inference", inference)
    monkeypatch.setenv("OPENDEAF_V3_VAE_CKPT", "vae")
    monkeypatch.setenv("OPENDEAF_V3_CFM_CKPT", "cfm-legacy")

    rt_legacy = MotionV3Runtime()
    plans = build_clause_plans("we eat dinner at home", sign_language="hksl", nmm_tags=["[BROW_UP_YN_Q]"])
    out, _, applied = rt_legacy.synthesize_with_metadata("we eat dinner at home", plan=plans, seed=7, sign_language="hksl")
    assert out == [frame]
    assert applied == ()
    assert legacy_seen == [("we eat dinner at home", 7, "hksl")]

    # 2. Plan-capable engine declaring `plan=` receives ClausePlan tuple and checkpoint-gated controls.
    plan_seen = []

    class PlanAwareEngine:
        @classmethod
        def from_checkpoints(cls, *args, **kwargs):
            return cls()

        def info(self):
            return {"device": "cpu", "supported_controls": ["[BROW_UP_YN_Q]", "[BROW_FURROW_WH_Q]"]}

        def synthesize(self, text, *, plan=None, seed=None, sign_language="hksl"):
            plan_seen.append((text, plan, seed, sign_language))
            return [frame]

    inference2 = ModuleType("opendeaf_motion.inference")
    inference2.OpenDeafMotionEngine = PlanAwareEngine
    monkeypatch.setitem(sys.modules, "opendeaf_motion.inference", inference2)
    rt_plan = MotionV3Runtime()
    yn_plan = build_clause_plans("we eat dinner at home", sign_language="hksl", nmm_tags=["[BROW_UP_YN_Q]"])
    wh_plan = build_clause_plans("we eat dinner at home", sign_language="hksl", nmm_tags=["[BROW_FURROW_WH_Q]"])
    _, _, applied_yn = rt_plan.synthesize_with_metadata("we eat dinner at home", plan=yn_plan, seed=7, sign_language="hksl")
    _, _, applied_wh = rt_plan.synthesize_with_metadata("we eat dinner at home", plan=wh_plan, seed=7, sign_language="hksl")
    assert applied_yn == ("[BROW_UP_YN_Q]",)
    assert applied_wh == ("[BROW_FURROW_WH_Q]",)
    assert plan_seen[0][1][0].nmm_tags != plan_seen[1][1][0].nmm_tags

    # 3. An internal TypeError during synthesis is an inference failure and MUST NOT trigger a retry.
    type_err_calls = 0

    class BrokenTypeErrorEngine:
        @classmethod
        def from_checkpoints(cls, *args, **kwargs):
            return cls()

        def info(self):
            return {"device": "cpu"}

        def synthesize(self, text, *, plan=None, seed=None):
            nonlocal type_err_calls
            type_err_calls += 1
            raise TypeError("internal bug inside model forward")

    inference3 = ModuleType("opendeaf_motion.inference")
    inference3.OpenDeafMotionEngine = BrokenTypeErrorEngine
    monkeypatch.setitem(sys.modules, "opendeaf_motion.inference", inference3)
    rt_broken = MotionV3Runtime()
    with pytest.raises(TypeError, match="internal bug"):
        rt_broken.synthesize("we eat dinner at home", plan=yn_plan, seed=7)
    assert type_err_calls == 1


def test_both_synthesis_routes_gate_before_model_or_fallback(client, monkeypatch):
    producer_calls = []
    expected = [wire.MotionFrame(root=(i / 8, 1.0, 0.0)) for i in range(6)]

    class CountingEngine:
        @classmethod
        def from_checkpoints(cls, *args, **kwargs):
            return cls()

        def info(self):
            return {"device": "mock"}

        def synthesize(self, text, *, plan=None, **options):
            producer_calls.append((text, plan, options))
            return expected

    inference = ModuleType("opendeaf_motion.inference")
    inference.OpenDeafMotionEngine = CountingEngine
    monkeypatch.setitem(sys.modules, "opendeaf_motion.inference", inference)
    monkeypatch.setenv("OPENDEAF_V3_VAE_CKPT", "vae")
    monkeypatch.setenv("OPENDEAF_V3_CFM_CKPT", "cfm")

    # 1. All 4 high-stakes/prohibitive prompts blocked across BOTH unrestricted=False and unrestricted=True (8/8!).
    blocked_count = 0
    for unsafe in ("take 5 mg", "pay $500", "call 999", "唔好飲水"):
        for flag in (False, True):
            code = read_error(
                client,
                {
                    "type": "synthesize",
                    "text": unsafe,
                    "sign_language": "hksl",
                    "fallback_sample": True,
                    "unrestricted": flag,
                },
            )
            assert code == "safety_blocked", (unsafe, flag, code)
            blocked_count += 1
    assert blocked_count == 8
    assert producer_calls == []

    # Smuggled high-stakes clause inside `plan` is also blocked before model execution.
    assert (
        read_error(
            client,
            {
                "type": "synthesize",
                "text": "we eat dinner at home",
                "plan": [{"text": "take 5 mg"}],
                "fallback_sample": True,
            },
        )
        == "safety_blocked"
    )
    assert producer_calls == []

    # 2. Everyday requests including bounded declarative negation & [NEG_HEADSHAKE] alias succeed,
    #    and negotiated `provenance_v1` emits opendeaf.provenance.v1 before binary chunks!
    for everyday_text, tags in (("we eat dinner at home", []), ("我唔飲水", ["[NEG_HEADSHAKE]"])):
        with client.websocket_connect(SOCKET) as socket:
            socket.send_json(
                {
                    "type": "synthesize",
                    "text": everyday_text,
                    "sign_language": "hksl",
                    "nmm_tags": tags,
                    "capabilities": ["provenance_v1"],
                    "unrestricted": True,
                }
            )
            start = wire.NEGOTIATED_CONTROL_MESSAGES.validate_json(socket.receive_text())
            prov = wire.NEGOTIATED_CONTROL_MESSAGES.validate_json(socket.receive_text())
            assert isinstance(start, wire.StartMessage)
            assert isinstance(prov, wire.ProvenanceMessage)
            assert prov.schema_id == wire.PROVENANCE_SCHEMA_ID
            assert prov.stream_id == start.stream_id
            assert prov.metadata_revision == start.metadata_revision
            assert prov.stream_kind == "generated_render"
            assert prov.sample_fallback is False
            assert prov.controls_applied == []
            chunk = wire.unpack_chunk(socket.receive_bytes())
            assert chunk.final is True and len(chunk.frames) == 6
    assert len(producer_calls) == 2

    # 3. Sample fallback keeps actual sample origin (`diagnostic_sample`) and sets `sample_fallback=True`.
    monkeypatch.setitem(sys.modules, "opendeaf_motion.inference", None)
    monkeypatch.setattr(main, "motion_v3_runtime", MotionV3Runtime())
    with client.websocket_connect(SOCKET) as socket:
        socket.send_json(
            {
                "type": "synthesize",
                "text": "we eat dinner at home",
                "fallback_sample": DIAGNOSTIC,
                "capabilities": ["provenance_v1"],
            }
        )
        start_fb = wire.NEGOTIATED_CONTROL_MESSAGES.validate_json(socket.receive_text())
        prov_fb = wire.NEGOTIATED_CONTROL_MESSAGES.validate_json(socket.receive_text())
        assert isinstance(prov_fb, wire.ProvenanceMessage)
        assert prov_fb.stream_id == start_fb.stream_id
        assert prov_fb.stream_kind == "diagnostic_sample"
        assert prov_fb.sample_fallback is True
        assert prov_fb.pinch_intent_active == (True, True)
        assert prov_fb.thumb_index_relation == ("contact", "contact")

    # 4. Direct sample provenance HTTP lookup works and blocks traversal.
    prov_http = client.get(f"/api/v3/samples/{DIAGNOSTIC}/provenance")
    assert prov_http.status_code == 200
    parsed_http = wire.PROVENANCE_MESSAGE.validate_python(prov_http.json())
    assert parsed_http.stream_kind == "diagnostic_sample"
    assert parsed_http.sample_fallback is False
    assert client.get("/api/v3/samples/nonexistent/provenance").status_code == 404


def test_allow_all_words_env_unlocks_dosage_money_and_long_sentences(monkeypatch):
    monkeypatch.setenv("OPENDEAF_V3_ALLOW_ALL_WORDS", "1")
    for text in ("爸爸記得食兩粒藥", "飲返一匙藥水", "去街市買$50菜", "take 500 mg", "call 999"):
        cmd = main.MotionV3SynthesisCommand(type="synthesize", text=text, sign_language="hksl")
        elig = main._evaluate_v3_synthesis_eligibility(cmd)
        assert elig["eligible"] is True, (text, elig)
        assert elig["status"] == "eligible", (text, elig)
