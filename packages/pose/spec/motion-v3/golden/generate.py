"""Rebuild the synthetic conformance corpus with the reference Python encoder.

From the repository root:
    PYTHONPATH=packages/pose/python .venv/bin/python packages/pose/spec/motion-v3/golden/generate.py
"""

from dataclasses import replace
import json
from pathlib import Path
import struct
from uuid import UUID

from opendeaf_pose import motion_v3 as wire

HERE = Path(__file__).resolve().parent
STREAM_ID = UUID("00112233-4455-4677-8899-aabbccddeeff")


def write_json(name, value):
    (HERE / name).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def synthetic_frame(index):
    # Column-major quarter turns and a skew input exercising Gram-Schmidt.
    turns = [
        wire.IDENTITY, (0., 1., 0., -1., 0., 0.), (0., 0., -1., 0., 1., 0.),
        (1., 0., 0., 0., 0., 1.), (0.6, 0.8, -0., -0.7, 0.6, 0.25),
    ]
    rotations = tuple(turns[(i + index + 1) % len(turns)] for i in range(55))
    face = [((7*i + index) % 65) / 64 for i in range(52)]
    face[0:6] = [2**-24, 2**-14, 1., -0., 0.5 + 2**-12 + 2**-45, 0.5 + 2**-12]
    return wire.MotionFrame((0.125*index, 0.951, -0.1875), rotations, tuple(face),
                            0xff00 | (1 << index), wire.BONE_MASK, wire.FACE_MASK)


def frame_json(frame):
    def quantize(fmt, v):
        return struct.unpack(fmt, struct.pack(fmt, v))[0]
    return {
        "root": [quantize("<f", v) for v in frame.root],
        "rotations": [[quantize("<e", v) for v in rot] if frame.bone_mask & (1 << i)
                      else list(wire.IDENTITY) for i, rot in enumerate(frame.rotations)],
        "face": [quantize("<e", v) if frame.face_mask & (1 << i) else 0.
                 for i, v in enumerate(frame.face)],
        "contact_word": frame.contact_word, "bone_mask": f"0x{frame.bone_mask:016x}",
        "face_mask": f"0x{frame.face_mask:016x}",
    }


def write_chunk(name, chunk):
    (HERE / (name + ".od3m")).write_bytes(wire.pack_chunk(chunk))
    sidecar = {"stream_id": str(chunk.stream_id), "first_frame_index": chunk.first_frame_index,
               "metadata_revision": chunk.metadata_revision, "final": chunk.final,
               "frames": [frame_json(f) for f in chunk.frames]}
    write_json(name + ".json", sidecar)


def generate():
    full = wire.MotionChunk(STREAM_ID, 258, 0x102, False, tuple(synthetic_frame(i) for i in range(4)))
    masked_frame = replace(synthetic_frame(4), bone_mask=(1 << 54) | 1, face_mask=(1 << 51) | 1,
                           contact_word=0x2501)
    # L_face observed contact, L_opp_palm and R_torso observed no-contact; other five unknown.
    masked = wire.MotionChunk(STREAM_ID, 262, 0x103, True, (masked_frame, wire.MotionFrame()))
    write_chunk("golden_chunk_valid", full)
    write_chunk("golden_chunk_contact_masked", masked)
    shared = {"schema_id": wire.SCHEMA_ID, "stream_id": str(STREAM_ID)}
    controls = [
        {**shared, "type": "start", "rig_id": wire.RIG_ID, "rig_hash": wire.RIG_HASH,
         "fps": 30, "t0_us": 1_700_000_000_012_345, "metadata_revision": 0},
        {**shared, "type": "loci", "metadata_revision": 0x102,
         "anchors": {"LOC_L": [0.25, 1.24, 0.4], "LOC_R": [-0.23, 1.18, 0.41]},
         "source_span_ids": ["pdf:wfa:p3:clause-2"]},
        {**shared, "type": "loci", "metadata_revision": 0x103,
         "anchors": {"LOC_L": None, "LOC_R": [-0.15, 1.22, 0.3]},
         "source_span_ids": ["pdf:wfa:p3:clause-3", "video:demo:8200-9100ms"]},
    ]
    write_json("golden_control_messages.json", controls)
    # A single mutated field per negative case, with offsets independent of the decoder.
    one = wire.pack_chunk(replace(masked, frames=(masked_frame,)))
    def mutate(offset, data):
        return one[:offset] + data + one[offset+len(data):]
    invalid = {
        "magic": mutate(0, b"ODP1"), "version": mutate(4, b"\x04\x00"),
        "flags": mutate(6, b"\x02\x00"), "stride": mutate(30, struct.pack("<H", 799)),
        "header_reserved": mutate(36, b"\x01"), "short_header": one[:39],
        "truncated": one[:-1], "oversized": one + b"\x00",
        "frame_index_overflow": wire.pack_chunk(masked)[:24] + b"\xff"*4 + wire.pack_chunk(masked)[28:],
        "frame_reserved": mutate(40+783, b"\x01"), "bone_mask": mutate(40+790, b"\x80"),
        "face_mask": mutate(40+798, b"\x10"), "root_nan": mutate(40, struct.pack("<I", 0x7fc00000)),
        "rotation_inf": mutate(40+12, struct.pack("<H", 0xfc00)),
        "zero_column": mutate(40+12, b"\x00"*6),
        "collinear": mutate(40+12, struct.pack("<6e", 1, 2, 3, -2, -4, -6)),
        "masked_rotation": mutate(40+24, b"\0\0"),
        "face_nan": mutate(40+672, struct.pack("<H", 0x7e00)),
        "face_range": mutate(40+672, struct.pack("<e", 1.25)),
        "masked_face": mutate(40+674, struct.pack("<e", -0.0)),
    }
    for name, data in invalid.items():
        (HERE / f"invalid_{name}.od3m").write_bytes(data)


if __name__ == "__main__":
    generate()
