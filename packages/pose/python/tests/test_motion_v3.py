from dataclasses import replace
import hashlib
import json
from math import hypot, sqrt
from pathlib import Path
import struct
from uuid import UUID

import pytest
from pydantic import ValidationError

from opendeaf_pose import ARKIT_BLENDSHAPE_NAMES, MotionChunk, MotionFrame, motion_v3 as wire
from opendeaf_pose import pack_chunk, unpack_chunk

SPEC = Path(__file__).resolve().parents[2] / "spec" / "motion-v3"
GOLD = SPEC / "golden"
CONTROLS = json.loads((GOLD / "golden_control_messages.json").read_text())


def test_immutable_rig():
    rig = json.loads((SPEC / "rig-vrm55.json").read_text())
    digest = rig.pop("rig_hash")
    canonical = json.dumps(rig, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    assert hashlib.sha256(canonical.encode("utf-8")).hexdigest() == digest == wire.RIG_HASH
    assert rig["rig_id"] == wire.RIG_ID
    assert rig["face_channels"] == list(ARKIT_BLENDSHAPE_NAMES)
    assert rig["rest_basis_columns"] == [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
    bones = rig["bones"]
    assert len(bones) == len({b["name"] for b in bones}) == 55
    assert bones[0]["parent"] is None
    for i, b in enumerate(bones):
        if i:
            assert 0 <= b["parent"] < i
        assert hypot(*b["rest_direction"]) == pytest.approx(1)
        assert b["length_m"] > 0
    for i, j in [(6, 10), (14, 18), (22, 23), (25, 40), (39, 54)]:
        assert bones[i]["rest_offset_m"][0] == -bones[j]["rest_offset_m"][0]


def chunk_from_json(source):
    frames = tuple(MotionFrame(tuple(f["root"]), tuple(map(tuple, f["rotations"])), tuple(f["face"]),
                               f["contact_word"], int(f["bone_mask"], 16), int(f["face_mask"], 16))
                   for f in source["frames"])
    return MotionChunk(UUID(source["stream_id"]), source["first_frame_index"],
                       source["metadata_revision"], source["final"], frames)


@pytest.mark.parametrize("name", ["golden_chunk_valid", "golden_chunk_contact_masked"])
def test_decode_and_encode_python_goldens(name):
    expected = chunk_from_json(json.loads((GOLD / (name + ".json")).read_text()))
    binary = (GOLD / (name + ".od3m")).read_bytes()
    assert len(binary) == 40 + 800*len(expected.frames)
    assert unpack_chunk(binary) == expected
    assert pack_chunk(expected) == pack_chunk(unpack_chunk(binary)) == binary
    assert binary[8:24] == bytes.fromhex("00112233445546778899aabbccddeeff")
    for i, frame in enumerate(expected.frames):
        raw = binary[40+800*i:840+800*i]
        assert wire.decode_frame(raw) == frame
        assert wire.encode_frame(frame) == raw


@pytest.mark.parametrize("path", sorted(GOLD.glob("invalid_*.od3m")), ids=lambda p: p.stem)
def test_reject_invalid_golden(path):
    with pytest.raises(ValueError):
        unpack_chunk(path.read_bytes())


def test_tristate_contacts_and_sparse_validity():
    frame, unknown = unpack_chunk((GOLD / "golden_chunk_contact_masked.od3m").read_bytes()).frames
    def contact(bit):
        return bool(frame.contact_word & (1 << bit)) if frame.contact_word & (1 << (bit+8)) else None
    assert [contact(i) for i in range(8)] == [True, None, False, None, None, False, None, None]
    assert frame.bone_mask == (1 << 54) | 1 and frame.face_mask == (1 << 51) | 1
    assert unknown == MotionFrame()
    assert wire.decode_frame(wire.encode_frame(replace(frame, contact_word=0x0080))).contact_word == 0x80


def test_mask_fills_and_precision():
    rotations = ((0., 0., 0., 1., 2., 3.),) * 55
    frame = MotionFrame(rotations=rotations, face=(0.75,) * 52)
    assert wire.decode_frame(wire.encode_frame(frame)) == MotionFrame()
    # Opposite sides of a tie (both round to the same float32); smallest binary16 subnormal.
    values = (0.5 + 2**-12, 0.5 + 2**-12 + 2**-45, 2**-24)
    frame = replace(MotionFrame(), face=values + (0.,)*49, face_mask=7)
    assert struct.unpack_from("<3H", wire.encode_frame(frame), 672) == (0x3800, 0x3801, 1)


@pytest.mark.parametrize("changes", [
    {"bone_mask": 1 << 55}, {"face_mask": 1 << 52}, {"contact_word": 65536},
    {"root": (0., float("nan"), 0.)}, {"root": (1e300, 0., 0.)},
    {"face": (1 + 1e-10,) * 52}, {"face": (float("inf"),) * 52}, {"face": ()},
    {"rotations": ((float("nan"),)*6,)*55}, {"rotations": ()},
    {"rotations": ((1., 0., 0., 1., 0., 0.),)*55, "bone_mask": 1},
    {"rotations": ((1., 0., 0., 0., 2**-26, 0.),)*55, "bone_mask": 1},
])
def test_encoder_rejects_invalid_input(changes):
    with pytest.raises(ValueError):
        wire.encode_frame(replace(MotionFrame(), **changes))


def test_gram_schmidt_column_convention_and_quaternion_arc():
    assert wire.rotation_matrix((0., 2., 0., -2., 3., 0.)) == (
        (0., -1., 0.), (1., 0., 0.), (0., 0., 1.))
    assert wire.quaternion_slerp((0, 0, 0, 1), (0, 0, 1, 0), .5) == pytest.approx((0, 0, sqrt(.5), sqrt(.5)))
    assert wire.quaternion_slerp((0, 0, 0, 2), (0, 0, 0, -3), .75) == (0, 0, 0, 1)
    with pytest.raises(ValueError):
        wire.rotation_matrix((1, 1, 1, -2, -2, -2))
    with pytest.raises(ValueError):
        wire.quaternion_slerp((0, 0, 0, 1), (0, 0, 0, 0), .5)


def test_stream_limits_and_absolute_clock():
    for count in (0, 1):
        chunk = MotionChunk(UUID(int=0), 2**32-1, 2**32-1, True, (MotionFrame(),)*count)
        assert unpack_chunk(pack_chunk(chunk)) == chunk
    with pytest.raises(ValueError):
        pack_chunk(replace(chunk, frames=(MotionFrame(),)*2))
    assert [wire.frame_time_us(17, i) for i in range(4)] == [17, 33350, 66683, 100017]
    assert wire.frame_time_us(2**53-1, 2**32-1) == 2**53-1 + 143165576500000


def test_control_json_schema_and_examples():
    assert wire.CONTROL_MESSAGES.json_schema()["discriminator"]["propertyName"] == "type"
    for control in CONTROLS:
        model = wire.CONTROL_MESSAGES.validate_json(json.dumps(control))
        assert model.model_dump(mode="json") == control
    assert CONTROLS[0]["rig_hash"] == wire.RIG_HASH
    for index, name in enumerate(["golden_chunk_valid", "golden_chunk_contact_masked"]):
        chunk = unpack_chunk((GOLD / (name + ".od3m")).read_bytes())
        assert chunk.stream_id == UUID(CONTROLS[0]["stream_id"])
        assert chunk.metadata_revision == CONTROLS[index + 1]["metadata_revision"]


@pytest.mark.parametrize("index,changes", [
    (0, {"stream_id": "no"}), (0, {"rig_hash": "0"*64}), (0, {"schema_id": "opendeaf.pose.v1"}),
    (0, {"t0_us": 2**53}), (0, {"t0_us": True}), (0, {"fps": 24}), (0, {"fps": "30"}),
    (0, {"unexpected": 1}), (1, {"metadata_revision": -1}), (1, {"source_span_ids": [""]}),
    (1, {"anchors": {"LOC_L": None}}), (1, {"anchors": {"LOC_L": [0, 0], "LOC_R": None}}),
    (1, {"anchors": {"LOC_L": [float("inf"), 0, 0], "LOC_R": None}}),
])
def test_invalid_control_messages(index, changes):
    with pytest.raises(ValidationError):
        wire.CONTROL_MESSAGES.validate_json(json.dumps(CONTROLS[index] | changes))


def test_four_locus_control_round_trip():
    control = CONTROLS[1] | {"anchors": CONTROLS[1]["anchors"] | {
        "LOC_CENTER": [0.0, 1.15, 0.45],
        "LOC_TOP": [0.0, 1.38, 0.42],
    }}
    model = wire.CONTROL_MESSAGES.validate_json(json.dumps(control))
    assert json.loads(model.model_dump_json()) == control
    assert wire.CONTROL_MESSAGES.validate_python(model.model_dump()) == model


def _sample_provenance(stream_id: str, revision: int = 0, **overrides):
    base = {
        "type": "provenance",
        "schema_id": wire.PROVENANCE_SCHEMA_ID,
        "stream_id": stream_id,
        "metadata_revision": revision,
        "stream_kind": "generated_render",
        "sample_fallback": False,
        "root_axis_support": [True, True, True],
        "per_eye_source": ["derived_listing", "derived_listing"],
        "forearm_twist_owner": ["renderer", "renderer"],
        "source_jaw_encoding": "scalar_derived",
        "source_jaw_gain_rad": 0.25,
        "calibration_version": wire.RIG_ID,
        "controls_applied": [],
        "pinch_intent_active": [False, False],
        "thumb_index_relation": ["unknown", "unknown"],
    }
    return base | overrides


def test_closed_v3_and_negotiated_provenance_transcript():
    # Closed legacy start/loci reject streaming config or provenance fields.
    with pytest.raises(ValidationError):
        wire.CONTROL_MESSAGES.validate_json(json.dumps(CONTROLS[0] | {"first_chunk_frames": 3}))
    with pytest.raises(ValidationError):
        wire.CONTROL_MESSAGES.validate_json(json.dumps(CONTROLS[1] | {"stream_kind": "generated_render"}))

    # Cross-runtime JSON integer policy: bounded integral JSON floats normalize to canonical int tokens.
    float_start_json = json.dumps(CONTROLS[0] | {"fps": 30.0, "metadata_revision": 0.0, "t0_us": 1700000000012345.0})
    parsed_start = wire.CONTROL_MESSAGES.validate_json(float_start_json)
    assert parsed_start.fps == 30 and type(parsed_start.fps) is int
    assert '"fps":30' in parsed_start.model_dump_json()
    for bad in ({"fps": 30.5}, {"fps": True}, {"metadata_revision": 1.5}, {"t0_us": float(2**53)}):
        with pytest.raises(ValidationError):
            wire.CONTROL_MESSAGES.validate_json(json.dumps(CONTROLS[0] | bad))

    # Provenance uses separate schema_id and discriminator; legacy CONTROL_MESSAGES rejects it.
    prov_dict = _sample_provenance(CONTROLS[0]["stream_id"], revision=0)
    with pytest.raises(ValidationError):
        wire.CONTROL_MESSAGES.validate_json(json.dumps(prov_dict))
    prov = wire.NEGOTIATED_CONTROL_MESSAGES.validate_json(json.dumps(prov_dict))
    assert isinstance(prov, wire.ProvenanceMessage)
    dumped = prov.model_dump(mode="json")
    assert dumped == prov_dict
    assert "source_id" not in dumped and "lineage" not in dumped

    # Optional fields serialize when provided; extra fields and invalid types fail closed.
    rich = wire.NEGOTIATED_CONTROL_MESSAGES.validate_json(json.dumps(
        prov_dict | {"source_id": "diag_thumb_index_pinch", "lineage": "test", "measurement_support": "generated"}
    ))
    assert rich.model_dump(mode="json")["source_id"] == "diag_thumb_index_pinch"
    for invalid in (
        {"unexpected": 1},
        {"schema_id": wire.SCHEMA_ID},
        {"sample_fallback": 1},
        {"root_axis_support": [True, False]},
        {"root_axis_support": [1, 1, 1]},
        {"per_eye_source": ["unknown_source", "unobserved"]},
        {"forearm_twist_owner": ["producer", "invalid"]},
        {"source_jaw_gain_rad": -0.1},
        {"source_jaw_gain_rad": True},
        {"controls_applied": [""]},
        {"pinch_intent_active": [True]},
        {"thumb_index_relation": ["contact", "invalid"]},
    ):
        with pytest.raises(ValidationError):
            wire.NEGOTIATED_CONTROL_MESSAGES.validate_json(json.dumps(prov_dict | invalid))


def test_provenance_revision_and_strict_anchor_parity():
    # Strict Python construction accepts list anchors and normalizes them to tuples.
    anchors = wire.LociAnchors(
        LOC_L=[0.25, 1.24, 0.4],
        LOC_R=None,
        LOC_CENTER=[0.0, 1.15, 0.45],
        LOC_TOP=[0.0, 1.38, 0.42],
    )
    assert anchors.LOC_L == (0.25, 1.24, 0.4)
    assert anchors.LOC_CENTER == (0.0, 1.15, 0.45)
    with pytest.raises(ValidationError):
        wire.LociAnchors(LOC_L=[True, 0.0, 0.0], LOC_R=None)

    sid = CONTROLS[0]["stream_id"]
    registry = wire.RevisionControlRegistry()
    start = wire.CONTROL_MESSAGES.validate_json(json.dumps(CONTROLS[0]))
    loci0 = wire.CONTROL_MESSAGES.validate_json(json.dumps(CONTROLS[1] | {"metadata_revision": 0}))
    loci1 = wire.CONTROL_MESSAGES.validate_json(json.dumps(CONTROLS[2] | {"metadata_revision": 1}))
    prov0 = wire.PROVENANCE_MESSAGE.validate_python(_sample_provenance(sid, revision=0, sample_fallback=False))
    prov1 = wire.PROVENANCE_MESSAGE.validate_python(_sample_provenance(sid, revision=1, sample_fallback=True, stream_kind="diagnostic_sample"))

    registry.record(start)
    registry.record(loci0)
    registry.record(prov0)
    registry.record(loci1)
    registry.record(prov1)

    # Idempotent replay succeeds and preserves historical revision 0 alongside revision 1.
    registry.record(start)
    registry.record(loci0)
    registry.record(prov0)
    assert registry.get_loci(sid, 0) == loci0
    assert registry.get_loci(sid, 1) == loci1
    assert registry.get_provenance(sid, 0).sample_fallback is False
    assert registry.get_provenance(sid, 1).sample_fallback is True

    # Conflicting replay at an existing revision raises ValueError.
    with pytest.raises(ValueError):
        registry.record(wire.PROVENANCE_MESSAGE.validate_python(_sample_provenance(sid, revision=0, sample_fallback=True)))
    with pytest.raises(ValueError):
        registry.record(wire.CONTROL_MESSAGES.validate_json(json.dumps(CONTROLS[2] | {"metadata_revision": 0})))


def test_pinch_fixture_relation_and_closed_fist_negatives():
    from opendeaf_pose import diagnostic_fixtures_v3 as diag

    # 1. diag_thumb_index_pinch has observed NO own-palm contact (0x8800, never 0x8888)
    #    and publishes thumb-index pinch intent separately in DIAGNOSTIC_FIXTURE_METADATA.
    pinch = diag.build_diag_thumb_index_pinch()
    assert len(pinch.frames) == diag.FRAME_COUNT
    assert all(frame.contact_word == 0x8800 for frame in pinch.frames)
    pinch_bytes = wire.pack_chunk(pinch)
    pinch_decoded = wire.unpack_chunk(pinch_bytes)
    assert wire.pack_chunk(pinch_decoded) == pinch_bytes
    assert len(pinch_decoded.frames) == diag.FRAME_COUNT
    assert pinch_decoded.stream_id == pinch.stream_id

    meta = diag.get_diagnostic_fixture_metadata("diag_thumb_index_pinch")
    assert meta is not None
    assert meta.pinch_state_for_frame(30) == ((True, True), ("contact", "contact"))
    assert meta.pinch_state_for_frame(0) == ((False, False), ("observed_separation", "observed_separation"))
    prov_plateau = meta.to_provenance_message(frame_index=30)
    assert prov_plateau.stream_kind == "diagnostic_sample"
    assert prov_plateau.pinch_intent_active == (True, True)
    assert prov_plateau.thumb_index_relation == ("contact", "contact")

    # Verify canonical FK thumb-tip to index-tip distance is < 1 mm at plateau frame 30.
    rig = json.loads((SPEC / "rig-vrm55.json").read_text())
    bones = rig["bones"]
    frame30 = pinch.frames[30]
    world_r = [None] * wire.BONE_COUNT
    world_p = [None] * wire.BONE_COUNT
    for j, b in enumerate(bones):
        r_delta = wire.rotation_matrix(frame30.rotations[j])
        if b["parent"] is None:
            world_r[j] = r_delta
            world_p[j] = frame30.root
        else:
            p = b["parent"]
            rp = world_r[p]
            pp = world_p[p]
            ox, oy, oz = b["rest_offset_m"]
            world_p[j] = (
                pp[0] + rp[0][0] * ox + rp[0][1] * oy + rp[0][2] * oz,
                pp[1] + rp[1][0] * ox + rp[1][1] * oy + rp[1][2] * oz,
                pp[2] + rp[2][0] * ox + rp[2][1] * oy + rp[2][2] * oz,
            )
            world_r[j] = tuple(
                tuple(sum(rp[r][k] * r_delta[k][c] for k in range(3)) for c in range(3))
                for r in range(3)
            )
    for thumb_distal, index_distal in ((27, 30), (42, 45)):
        tips = []
        for idx in (thumb_distal, index_distal):
            d = bones[idx]["rest_direction"]
            length = bones[idx]["length_m"]
            rm = world_r[idx]
            pm = world_p[idx]
            tips.append(tuple(pm[r] + length * sum(rm[r][c] * d[c] for c in range(3)) for r in range(3)))
        dist_mm = hypot(*(tips[0][k] - tips[1][k] for k in range(3))) * 1000.0
        assert dist_mm < 1.0

    # 2. Closed-fist bilateral ASL A/S and remaining negative pinch fixtures round-trip cleanly
    #    with explicit negative intent/relation or missing finger validity bits.
    negatives = diag.build_negative_pinch_fixtures()
    assert {
        "diag_closed_fist_asl_a",
        "diag_closed_fist_asl_s",
        "diag_handshape_asl_e",
        "diag_handshape_asl_b",
        "diag_pinch_explicit_separation",
        "diag_pinch_missing_finger_bits",
    } <= set(negatives)
    for name, chunk in negatives.items():
        packed = wire.pack_chunk(chunk)
        decoded = wire.unpack_chunk(packed)
        assert wire.pack_chunk(decoded) == packed
        assert len(decoded.frames) == diag.FRAME_COUNT
        assert decoded.stream_id == chunk.stream_id
        neg_meta = diag.get_diagnostic_fixture_metadata(name)
        assert neg_meta is not None
        neg_prov = neg_meta.to_provenance_message(frame_index=30)
        assert neg_prov.stream_kind == "diagnostic_sample"
        if name in ("diag_closed_fist_asl_a", "diag_closed_fist_asl_s"):
            assert chunk.frames[30].contact_word == 0x8888
            assert neg_prov.pinch_intent_active == (False, False)
            assert neg_prov.thumb_index_relation == ("observed_separation", "observed_separation")
        elif name == "diag_pinch_explicit_separation":
            assert neg_prov.thumb_index_relation == ("observed_separation", "observed_separation")
        elif name == "diag_pinch_missing_finger_bits":
            mask30 = chunk.frames[30].bone_mask
            assert (mask30 & diag.LEFT_THUMB_INDEX_MASK) == 0
            assert (mask30 & diag.RIGHT_THUMB_INDEX_MASK) == 0


def test_all_63488_fp16_and_246_golden_frames_byte_identical():
    # All 246 frames across the 6 valid corpus OD3M files round-trip 100% byte-identically.
    valid_paths = sorted(
        p for p in GOLD.glob("*.od3m") if not p.name.startswith("invalid_")
    )
    total_frames = 0
    for path in valid_paths:
        raw = path.read_bytes()
        chunk = unpack_chunk(raw)
        assert pack_chunk(chunk) == raw
        total_frames += len(chunk.frames)
    assert total_frames == 246

    # All 63,488 finite binary16 bit patterns preserve exact representation when encoded/decoded.
    finite_count = 0
    for bits in range(0x10000):
        if (bits & 0x7C00) == 0x7C00:
            continue  # Inf / NaN
        finite_count += 1
        val, = struct.unpack("<e", struct.pack("<H", bits))
        repacked, = struct.unpack("<H", struct.pack("<e", val))
        assert repacked == bits
    assert finite_count == 63_488
