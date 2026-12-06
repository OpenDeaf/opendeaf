"""opendeaf.motion.v3 binary frames, OD3M chunks, and WebSocket JSON controls."""

from __future__ import annotations

import math
import struct
from dataclasses import dataclass
from typing import Annotated, Literal, Sequence
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, SerializerFunctionWrapHandler, TypeAdapter, model_serializer

SCHEMA_ID = "opendeaf.motion.v3"
RIG_ID = "opensign.vrm55.v1"
RIG_HASH = "b879a2ad1a7405ee5ff22e4da811a7b67e0d48468c55419d5bceb7c95849e6de"
FPS = 30
FRAME_SIZE = 800
HEADER = struct.Struct("<4sHH16sIHHII")
ROOT = struct.Struct("<3f")
ROTATION = struct.Struct("<6e")
FACE = struct.Struct("<52e")
MASKS = struct.Struct("<QQ")
IDENTITY = (1., 0., 0., 0., 1., 0.)
IDENTITY_BYTES = ROTATION.pack(*IDENTITY)
BONE_COUNT, FACE_COUNT = 55, 52
BONE_MASK, FACE_MASK = (1 << BONE_COUNT) - 1, (1 << FACE_COUNT) - 1
MAX_SAFE_INTEGER = (1 << 53) - 1


def _uint(value: int, maximum: int, name: str) -> int:
    if type(value) is not int or not 0 <= value <= maximum:
        raise ValueError(f"{name} must be an integer in [0, {maximum}]")
    return value


def frame_time_us(t0_us: int, frame_index: int) -> int:
    _uint(t0_us, MAX_SAFE_INTEGER, "t0_us")
    _uint(frame_index, 0xffffffff, "frame_index")
    return t0_us + frame_index * 1_000_000 // FPS


def _finite(values: Sequence[float], size: int, name: str) -> None:
    if len(values) != size or not all(math.isfinite(v) for v in values):
        raise ValueError(f"{name} must contain {size} finite numbers")


def _cross(a: Sequence[float], b: Sequence[float]) -> tuple[float, float, float]:
    return (a[1]*b[2] - a[2]*b[1], a[2]*b[0] - a[0]*b[2], a[0]*b[1] - a[1]*b[0])


def _unit(values: Sequence[float]) -> tuple[float, ...]:
    length = math.hypot(*values)
    if not 0 < length < math.inf:
        raise ValueError("zero or unrepresentable vector norm")
    return tuple(x / length for x in values)


def rotation_matrix(rot6d: Sequence[float]) -> tuple[tuple[float, ...], ...]:
    """Return matrix ROWS; wire order is the first two COLUMNS."""
    _finite(rot6d, 6, "rotation")
    x, b = _unit(rot6d[:3]), _unit(rot6d[3:])
    normal = _cross(x, b)
    if math.hypot(*normal) <= 1e-6:
        raise ValueError("degenerate rotation columns")
    z = _unit(normal)
    y = _cross(z, x)  # normalized Gram-Schmidt residual
    return tuple(zip(x, y, z))


def quaternion_slerp(a: Sequence[float], b: Sequence[float], t: float) -> tuple[float, ...]:
    """Shortest-arc interpolation between (x, y, z, w) quaternions."""
    _finite(a, 4, "quaternion")
    _finite(b, 4, "quaternion")
    if not 0 <= t <= 1:
        raise ValueError("t must be in [0, 1]")
    qa, qb = _unit(a), _unit(b)
    dot = sum(x*y for x, y in zip(qa, qb))
    if dot < 0:
        qb, dot = tuple(-v for v in qb), -dot
    if dot > 0.9995:
        return _unit(tuple(x + t*(y-x) for x, y in zip(qa, qb)))
    angle = math.acos(dot)
    u, v = math.sin((1-t)*angle), math.sin(t*angle)
    return _unit(tuple(u*x + v*y for x, y in zip(qa, qb)))


@dataclass(frozen=True)
class MotionFrame:
    root: tuple[float, ...] = (0., 0., 0.)
    rotations: tuple[tuple[float, ...], ...] = (IDENTITY,) * BONE_COUNT
    face: tuple[float, ...] = (0.,) * FACE_COUNT
    contact_word: int = 0
    bone_mask: int = 0
    face_mask: int = 0


@dataclass(frozen=True)
class MotionChunk:
    stream_id: UUID
    first_frame_index: int
    metadata_revision: int
    final: bool
    frames: tuple[MotionFrame, ...]


def encode_frame(frame: MotionFrame) -> bytes:
    _uint(frame.contact_word, 0xffff, "contact_word")
    _uint(frame.bone_mask, BONE_MASK, "bone_mask")
    _uint(frame.face_mask, FACE_MASK, "face_mask")
    _finite(frame.root, 3, "root translation")
    if len(frame.rotations) != BONE_COUNT:
        raise ValueError("expected 55 rotations")
    _finite(frame.face, FACE_COUNT, "face")
    if not all(0 <= w <= 1 for w in frame.face):
        raise ValueError("face weights must be in [0, 1]")
    out = bytearray(FRAME_SIZE)
    try:
        ROOT.pack_into(out, 0, *frame.root)
        for i, rot in enumerate(frame.rotations):
            offset = 12 + i * ROTATION.size
            if frame.bone_mask & (1 << i):
                rotation_matrix(rot)
                ROTATION.pack_into(out, offset, *rot)
                rotation_matrix(ROTATION.unpack_from(out, offset))
            else:
                _finite(rot, 6, "masked rotation")
                ROTATION.pack_into(out, offset, *IDENTITY)
        FACE.pack_into(out, 672, *(v if frame.face_mask & (1 << i) else 0.
                                   for i, v in enumerate(frame.face)))
    except (OverflowError, struct.error) as exc:
        raise ValueError("value exceeds wire float range") from exc
    struct.pack_into("<H", out, 776, frame.contact_word)
    MASKS.pack_into(out, 784, frame.bone_mask, frame.face_mask)
    return bytes(out)


def decode_frame(data: bytes | memoryview) -> MotionFrame:
    if len(data) != FRAME_SIZE:
        raise ValueError("expected exactly 800 frame bytes")
    if any(data[778:784]):
        raise ValueError("nonzero frame padding")
    bone_mask, face_mask = MASKS.unpack_from(data, 784)
    _uint(bone_mask, BONE_MASK, "bone_mask")
    _uint(face_mask, FACE_MASK, "face_mask")
    root = ROOT.unpack_from(data)
    _finite(root, 3, "root translation")
    rotations = []
    for i in range(BONE_COUNT):
        offset = 12 + i * ROTATION.size
        rot = ROTATION.unpack_from(data, offset)
        if bone_mask & (1 << i):
            rotation_matrix(rot)
        elif data[offset:offset+ROTATION.size] != IDENTITY_BYTES:
            raise ValueError("masked bone must carry canonical identity")
        rotations.append(rot)
    face = FACE.unpack_from(data, 672)
    for i, weight in enumerate(face):
        if not 0 <= weight <= 1:
            raise ValueError("face weight outside [0, 1]")
        if not (face_mask & (1 << i)) and data[672+i*2:674+i*2] != b"\0\0":
            raise ValueError("masked channel must carry positive zero")
    contact_word, = struct.unpack_from("<H", data, 776)
    return MotionFrame(root, tuple(rotations), face, contact_word, bone_mask, face_mask)


def _check_range(first: int, count: int) -> None:
    _uint(first, 0xffffffff, "first_frame_index")
    _uint(count, 0xffff, "frame_count")
    if first + count > 1 << 32:
        raise ValueError("chunk frame indices exceed uint32")


def pack_chunk(chunk: MotionChunk) -> bytes:
    count = len(chunk.frames)
    _check_range(chunk.first_frame_index, count)
    _uint(chunk.metadata_revision, 0xffffffff, "metadata_revision")
    if type(chunk.final) is not bool or not isinstance(chunk.stream_id, UUID):
        raise ValueError("expected a UUID stream_id and boolean final")
    header = HEADER.pack(b"OD3M", 3, int(chunk.final), chunk.stream_id.bytes,
                         chunk.first_frame_index, count, FRAME_SIZE, chunk.metadata_revision, 0)
    return b"".join([header, *(encode_frame(frame) for frame in chunk.frames)])


def unpack_chunk(data: bytes | memoryview) -> MotionChunk:
    if len(data) < HEADER.size:
        raise ValueError("truncated OD3M header")
    magic, version, flags, uuid, first, count, stride, revision, reserved = HEADER.unpack_from(data)
    if (magic, version, stride, reserved) != (b"OD3M", 3, FRAME_SIZE, 0) or flags & ~1:
        raise ValueError("invalid OD3M header")
    _check_range(first, count)
    if len(data) != HEADER.size + count * FRAME_SIZE:
        raise ValueError("OD3M payload length mismatch")
    view = memoryview(data)
    frames = tuple(decode_frame(view[i:i+FRAME_SIZE])
                   for i in range(HEADER.size, len(view), FRAME_SIZE))
    return MotionChunk(UUID(bytes=uuid), first, revision, bool(flags), frames)


# CONTROL_MESSAGES.json_schema() exposes both schemas to clients.
StreamID = Annotated[str, Field(min_length=36, max_length=36, pattern=(
    r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$"
))]
UInt32 = Annotated[int, Field(ge=0, le=0xffffffff)]
Anchor = tuple[float, float, float]


class _Control(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", allow_inf_nan=False)
    schema_id: Literal["opendeaf.motion.v3"]
    stream_id: StreamID
    metadata_revision: UInt32


class StartMessage(_Control):
    type: Literal["start"]
    rig_id: Literal["opensign.vrm55.v1"]
    rig_hash: Literal["b879a2ad1a7405ee5ff22e4da811a7b67e0d48468c55419d5bceb7c95849e6de"]
    fps: Annotated[int, Field(strict=True, ge=30, le=30)]
    t0_us: Annotated[int, Field(ge=0, le=MAX_SAFE_INTEGER)]


class LociAnchors(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", allow_inf_nan=False)
    LOC_L: Anchor | None
    LOC_R: Anchor | None
    LOC_CENTER: Anchor | None = None
    LOC_TOP: Anchor | None = None

    @model_serializer(mode="wrap")
    def _serialize(self, handler: SerializerFunctionWrapHandler):
        data = handler(self)
        for locus in ("LOC_CENTER", "LOC_TOP"):
            if locus not in self.model_fields_set:
                data.pop(locus, None)
        return data


class LociMessage(_Control):
    type: Literal["loci"]
    anchors: LociAnchors
    source_span_ids: list[Annotated[str, Field(min_length=1)]]


CONTROL_MESSAGES = TypeAdapter(Annotated[StartMessage | LociMessage, Field(discriminator="type")])
