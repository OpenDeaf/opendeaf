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
