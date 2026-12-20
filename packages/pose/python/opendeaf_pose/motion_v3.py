"""opendeaf.motion.v3 binary frames, OD3M chunks, and WebSocket JSON controls."""

from __future__ import annotations

import math
import struct
from dataclasses import dataclass
from typing import Annotated, Any, Literal, Sequence
from uuid import UUID

from pydantic import (
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    SerializerFunctionWrapHandler,
    TypeAdapter,
    model_serializer,
)

SCHEMA_ID = "opendeaf.motion.v3"
PROVENANCE_SCHEMA_ID = "opendeaf.provenance.v1"
RIG_ID = "opendeaf.vrm55.v1"
RIG_HASH = "16b1a8583485545b7cd46d462481ab5419e791d28249488b3a4fba916fc0a738"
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


# CONTROL_MESSAGES.json_schema() exposes legacy start/loci schemas to clients.
# NEGOTIATED_CONTROL_MESSAGES extends discrimination with opendeaf.provenance.v1.
StreamID = Annotated[str, Field(min_length=36, max_length=36, pattern=(
    r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$"
))]
NonEmptyStr = Annotated[str, Field(min_length=1)]


def _parse_bounded_int(value: Any, *, minimum: int, maximum: int, name: str) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{name} must not be boolean")
    if isinstance(value, int):
        iv = value
    elif isinstance(value, float):
        if not math.isfinite(value) or not value.is_integer():
            raise ValueError(f"{name} must be a finite integral number")
        if abs(value) > MAX_SAFE_INTEGER:
            raise ValueError(f"{name} exceeds safe integer bounds")
        iv = int(value)
    else:
        raise ValueError(f"{name} must be an integer")
    if not minimum <= iv <= maximum:
        raise ValueError(f"{name} must be in [{minimum}, {maximum}]")
    return iv


def _coerce_u32(value: Any) -> int:
    return _parse_bounded_int(value, minimum=0, maximum=0xffffffff, name="u32")


def _coerce_fps30(value: Any) -> int:
    return _parse_bounded_int(value, minimum=FPS, maximum=FPS, name="fps")


def _coerce_t0_us(value: Any) -> int:
    return _parse_bounded_int(value, minimum=0, maximum=MAX_SAFE_INTEGER, name="t0_us")


def _coerce_anchor(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, (list, tuple)):
        if len(value) != 3:
            raise ValueError("anchor must have exactly 3 finite coordinates")
        coords: list[float] = []
        for coord in value:
            if isinstance(coord, bool) or not isinstance(coord, (int, float)):
                raise ValueError("anchor coordinates must be finite numbers")
            fval = float(coord)
            if not math.isfinite(fval):
                raise ValueError("anchor coordinates must be finite")
            coords.append(fval)
        return (coords[0], coords[1], coords[2])
    return value


def _coerce_strict_bool_tuple(value: Any, *, length: int, name: str) -> tuple[bool, ...]:
    if not isinstance(value, (list, tuple)) or len(value) != length:
        raise ValueError(f"{name} must have length {length}")
    if not all(type(v) is bool for v in value):
        raise ValueError(f"{name} elements must be booleans")
    return tuple(value)


def _coerce_str_tuple(value: Any, *, length: int, name: str) -> tuple[str, ...]:
    if not isinstance(value, (list, tuple)) or len(value) != length:
        raise ValueError(f"{name} must have length {length}")
    if not all(type(v) is str for v in value):
        raise ValueError(f"{name} elements must be strings")
    return tuple(value)


def _coerce_nonneg_finite_float(value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("expected finite non-negative number")
    fval = float(value)
    if not math.isfinite(fval) or fval < 0.0:
        raise ValueError("expected finite non-negative number")
    return fval


UInt32 = Annotated[int, BeforeValidator(_coerce_u32), Field(ge=0, le=0xffffffff)]
Fps30 = Annotated[int, BeforeValidator(_coerce_fps30), Field(ge=FPS, le=FPS)]
TimestampUs = Annotated[int, BeforeValidator(_coerce_t0_us), Field(ge=0, le=MAX_SAFE_INTEGER)]
Anchor = Annotated[tuple[float, float, float], BeforeValidator(_coerce_anchor)]

StreamKind = Literal[
    "capture_gold_multiview",
    "capture_broadcast_lift",
    "capture_phone_2d",
    "generated_render",
    "diagnostic_sample",
]
EyeSource = Literal["native_arkit", "derived_listing", "unobserved"]
ForearmTwistOwner = Literal["producer", "renderer", "none"]
SourceJawEncoding = Literal["measured_rotation", "scalar_derived"]
ThumbIndexRelation = Literal["unknown", "contact", "observed_separation"]
MeasurementSupport = Literal["measured", "derived", "generated", "unknown"]

BoolTriple = Annotated[
    tuple[bool, bool, bool],
    BeforeValidator(lambda v: _coerce_strict_bool_tuple(v, length=3, name="root_axis_support")),
]
BoolPair = Annotated[
    tuple[bool, bool],
    BeforeValidator(lambda v: _coerce_strict_bool_tuple(v, length=2, name="pinch_intent_active")),
]
EyeSourcePair = Annotated[
    tuple[EyeSource, EyeSource],
    BeforeValidator(lambda v: _coerce_str_tuple(v, length=2, name="per_eye_source")),
]
ForearmTwistOwnerPair = Annotated[
    tuple[ForearmTwistOwner, ForearmTwistOwner],
    BeforeValidator(lambda v: _coerce_str_tuple(v, length=2, name="forearm_twist_owner")),
]
ThumbIndexRelationPair = Annotated[
    tuple[ThumbIndexRelation, ThumbIndexRelation],
    BeforeValidator(lambda v: _coerce_str_tuple(v, length=2, name="thumb_index_relation")),
]
NonNegFiniteFloat = Annotated[float, BeforeValidator(_coerce_nonneg_finite_float), Field(ge=0.0)]


class _Control(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", allow_inf_nan=False)
    schema_id: Literal["opendeaf.motion.v3"]
    stream_id: StreamID
    metadata_revision: UInt32


class StartMessage(_Control):
    type: Literal["start"]
    rig_id: Literal["opendeaf.vrm55.v1"]
    rig_hash: Literal["16b1a8583485545b7cd46d462481ab5419e791d28249488b3a4fba916fc0a738"]
    fps: Fps30
    t0_us: TimestampUs


class LociAnchors(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", allow_inf_nan=False)
    LOC_L: Anchor | None
    LOC_R: Anchor | None
    LOC_CENTER: Anchor | None = None
    LOC_TOP: Anchor | None = None
    LOC_FL: Anchor | None = None
    LOC_FR: Anchor | None = None

    @model_serializer(mode="wrap")
    def _serialize(self, handler: SerializerFunctionWrapHandler):
        data = handler(self)
        for locus in ("LOC_CENTER", "LOC_TOP", "LOC_FL", "LOC_FR"):
            if locus not in self.model_fields_set:
                data.pop(locus, None)
        return data


class LociMessage(_Control):
    type: Literal["loci"]
    anchors: LociAnchors
    source_span_ids: list[NonEmptyStr]


class ProvenanceMessage(BaseModel):
    """Out-of-band negotiated provenance control (`opendeaf.provenance.v1`)."""

    model_config = ConfigDict(strict=True, extra="forbid", allow_inf_nan=False, frozen=True)
    type: Literal["provenance"] = "provenance"
    schema_id: Literal["opendeaf.provenance.v1"] = PROVENANCE_SCHEMA_ID
    stream_id: StreamID
    metadata_revision: UInt32
    stream_kind: StreamKind
    sample_fallback: bool
    root_axis_support: BoolTriple
    per_eye_source: EyeSourcePair
    forearm_twist_owner: ForearmTwistOwnerPair
    source_jaw_encoding: SourceJawEncoding
    source_jaw_gain_rad: NonNegFiniteFloat
    calibration_version: NonEmptyStr
    controls_applied: list[NonEmptyStr] = Field(default_factory=list)
    pinch_intent_active: BoolPair = (False, False)
    thumb_index_relation: ThumbIndexRelationPair = ("unknown", "unknown")
    source_id: NonEmptyStr | None = None
    lineage: NonEmptyStr | None = None
    measurement_support: MeasurementSupport | None = None

    @model_serializer(mode="wrap")
    def _serialize(self, handler: SerializerFunctionWrapHandler):
        data = handler(self)
        for optional_key in ("source_id", "lineage", "measurement_support"):
            if optional_key not in self.model_fields_set and data.get(optional_key) is None:
                data.pop(optional_key, None)
        return data


CONTROL_MESSAGES = TypeAdapter(Annotated[StartMessage | LociMessage, Field(discriminator="type")])
PROVENANCE_MESSAGE = TypeAdapter(ProvenanceMessage)
NEGOTIATED_CONTROL_MESSAGES = TypeAdapter(
    Annotated[StartMessage | LociMessage | ProvenanceMessage, Field(discriminator="type")]
)


class RevisionControlRegistry:
    """Immutable revision snapshot ledger keyed by `(stream_id, metadata_revision)`."""

    def __init__(self) -> None:
        self._starts: dict[str, StartMessage] = {}
        self._loci: dict[tuple[str, int], LociMessage] = {}
        self._provenance: dict[tuple[str, int], ProvenanceMessage] = {}

    def record(self, message: StartMessage | LociMessage | ProvenanceMessage) -> None:
        if isinstance(message, StartMessage):
            existing = self._starts.get(message.stream_id)
            if existing is not None and existing.model_dump(mode="json") != message.model_dump(mode="json"):
                raise ValueError(f"conflicting start message for stream {message.stream_id}")
            self._starts[message.stream_id] = message.model_copy(deep=True)
            return

        key = (message.stream_id, message.metadata_revision)
        if isinstance(message, LociMessage):
            existing_loci = self._loci.get(key)
            if existing_loci is not None and existing_loci.model_dump(mode="json") != message.model_dump(mode="json"):
                raise ValueError(f"conflicting loci snapshot for {key}")
            self._loci[key] = message.model_copy(deep=True)
            return

        if isinstance(message, ProvenanceMessage):
            existing_prov = self._provenance.get(key)
            if existing_prov is not None and existing_prov.model_dump(mode="json") != message.model_dump(mode="json"):
                raise ValueError(f"conflicting provenance snapshot for {key}")
            self._provenance[key] = message.model_copy(deep=True)
            return

        raise TypeError(f"unsupported control message type: {type(message).__name__}")

    def get_start(self, stream_id: str) -> StartMessage | None:
        msg = self._starts.get(stream_id)
        return msg.model_copy(deep=True) if msg is not None else None

    def get_loci(self, stream_id: str, metadata_revision: int) -> LociMessage | None:
        msg = self._loci.get((stream_id, metadata_revision))
        return msg.model_copy(deep=True) if msg is not None else None

    def get_provenance(self, stream_id: str, metadata_revision: int) -> ProvenanceMessage | None:
        msg = self._provenance.get((stream_id, metadata_revision))
        return msg.model_copy(deep=True) if msg is not None else None
