# OpenDeaf motion wire v3

`opendeaf.motion.v3` streams 30 Hz signer motion using rig `opensign.vrm55.v1`.
One WebSocket text message carries one UTF-8 JSON control object. One binary
message carries one complete OD3M chunk. The endpoint is `/api/v3/motion/stream`.
A chunk of four frames occupies 3,240 bytes. Six frames occupy 4,840 bytes.
The fixed frame payload is 24,000 bytes per second before headers and transport.

## Rig and rest pose

[rig-vrm55.json](rig-vrm55.json) is the immutable rig definition. Array index is
the wire index. The file contains all 55 parent indices, bone lengths, offsets,
directions, the shared rest basis, and the ordered 52 face channel names.
The rig is an independently defined reference T-pose. Distances are in meters.
Space is right-handed, with +X toward the signer's left, +Y up and +Z forward
from the signer. All consumers use anatomical left and right, including when
a preview mirrors the image.

| Bone indices | Names in wire order |
| --- | --- |
| 0–5 | hips, spine, chest, upperChest, neck, head |
| 6–9 | leftShoulder, leftUpperArm, leftLowerArm, leftHand |
| 10–13 | rightShoulder, rightUpperArm, rightLowerArm, rightHand |
| 14–17 | leftUpperLeg, leftLowerLeg, leftFoot, leftToes |
| 18–21 | rightUpperLeg, rightLowerLeg, rightFoot, rightToes |
| 22–24 | leftEye, rightEye, jaw |
| 25–39 | `left` followed by the 15 finger suffixes below |
| 40–54 | `right` followed by the same 15 suffixes |

The finger suffixes are ThumbMetacarpal, ThumbProximal, ThumbDistal,
IndexProximal, IndexIntermediate, IndexDistal, MiddleProximal,
MiddleIntermediate, MiddleDistal, RingProximal, RingIntermediate, RingDistal,
LittleProximal, LittleIntermediate, LittleDistal.

`parent` is null for hips. The root vector gives the absolute position of the hip
pivot in signer space. Every other `rest_offset_m` is the vector from its parent
pivot to its pivot in the parent's rest axes. `rest_direction` is a unit vector
from the joint toward its segment tip in its own rest axes. `length_m` measures
that segment, including at terminal joints. The rest tip is therefore
`rest_direction * length_m` from the pivot. Each branch has its own pivot offset.
The shared `rest_basis_columns` is the parent-relative rest rotation of **every**
joint. It is identity, so all joint axes align with signer space in the rest pose.

Use column vectors. For joint `j` with parent `p`, compose
`Rj = Rp * Rrest_j * Rdelta_j` and `Pj = Pp + Rp * rest_offset_m[j]`.
For hips, `Rj = Rrest_j * Rdelta_j` and `Pj = root`. A renderer maps these
canonical transforms into its avatar's bind axes and proportions.

The neck channel owns the neck transform. The head channel applies its local
delta on top of the neck. The jaw bone owns mandibular rotation. Each eye bone
owns its eyeball rotation. ARKit `jaw*` and `eyeLook*` weights may drive residual
soft-tissue morphs only. Disable any automatic joint rotation in those morphs.
A masked joint uses its identity delta for canonical reconstruction. Its mask
continues to indicate missing observation after reconstruction.

The face array follows the exact `ARKIT_BLENDSHAPE_NAMES` order in
[`packages/pose/ts/src/schema.ts`](../../ts/src/schema.ts). For example,
`browDownLeft` is 0, `jawOpen` is 24, and `tongueOut` is 51.

### Rig fingerprint

The v1 digest is `b879a2ad1a7405ee5ff22e4da811a7b67e0d48468c55419d5bceb7c95849e6de`.
To reproduce it, parse the rig JSON and remove the top-level `rig_hash` member.
Recursively sort object keys by ascending ASCII, preserve array order, serialize
compact UTF-8 JSON with no whitespace or terminal newline, and take SHA-256.
Strings and keys in this rig are ASCII. Numeric tokens are shortest round-trip
decimal, with no redundant zeros, and integer-valued numbers use integer notation.
Both Python compact sorted JSON and JavaScript `JSON.stringify` on recursively
sorted objects produce the same bytes for this document. Encode the digest as
64 lowercase hexadecimal characters. Any change to the rig's data requires a new
rig ID and digest. Check both against the supported pair at stream start.

## OD3M chunk

All multibyte numbers use little-endian byte order. Byte ranges below are
inclusive and zero-based. The UUID occupies its 16 octets in canonical UUID
text order, with the hyphens removed and each hex pair decoded. For example,
UUID prefix `00112233` starts with bytes `00 11 22 33`.

| Header bytes | Type | Value |
| --- | --- | --- |
| 0–3 | 4 octets | ASCII `OD3M` (`4f 44 33 4d`) |
| 4–5 | u16 | Major version 3 |
| 6–7 | u16 | Bit 0 marks the final chunk. All other bits must be zero. |
| 8–23 | 16 octets | Stream UUID |
| 24–27 | u32 | First frame's absolute zero-based index in the stream |
| 28–29 | u16 | Frame count |
| 30–31 | u16 | Frame stride, exactly 800 |
| 32–35 | u32 | Metadata revision for every frame in this chunk |
| 36–39 | u32 | Reserved, must be zero |

The total message length must equal `40 + frame_count * 800`. Check the header,
length and index range before allocating decoded frames. Reject partial headers,
missing payload, trailing bytes, unknown versions/flag bits and nonzero reserved
fields. All represented frame indices must fit in u32. A zero-frame chunk has
only a header and may carry the final flag. Four to six frames is the usual
batch size. A final chunk may be shorter.

## Frame

| Frame bytes | Type | Field |
| --- | --- | --- |
| 0–11 | 3 × IEEE binary32 | Root position x, y, z in meters |
| 12–671 | 55 × 6 × IEEE binary16 | Local rotation deltas in bone order |
| 672–775 | 52 × IEEE binary16 | ARKit face weights in channel order |
| 776–777 | u16 | Contact values and observation mask |
| 778–783 | 6 octets | Reserved, all zero |
| 784–791 | u64 | Bone validity. Bit `i` describes bone `i`. Bits 55–63 must be zero. |
| 792–799 | u64 | Face validity. Bit `i` describes face channel `i`. Bits 52–63 must be zero. |

A set validity bit means observed. Numeric values must be finite. Face weights
must be in the closed interval [0, 1]. A clear bone bit requires the six
binary16 words `3c00 0000 0000 0000 3c00 0000`. A clear face bit requires word
`0000`. Encoders replace finite masked rotations and in-range masked weights
with those fills. Decoders reject noncanonical fills and nonzero padding. For
observed values, signed zeros and finite subnormals are valid. Preserve their
bits when re-encoding. Use round-to-nearest, ties-to-even for wire floats.
Reject overflow and check valid rotation bases both before and after quantizing.
Preserve the original six wire values alongside any reconstructed rotation when
lossless binary round trips are required.

### Rotations and interpolation

Each bone has six numbers `[ax, ay, az, bx, by, bz]`, the first and second
**columns** of its local delta. Normalize the columns to obtain `x = a / |a|`
and `u = b / |b|`. Reject zero columns or `|x × u| <= 0.000001`. Set
`z = normalize(x × u)`, then `y = z × x`. This gives the normalized
Gram–Schmidt residual for the second column and enforces a right-handed basis.
The matrix is `[x y z]` in columns. For example, `[0,1,0, -1,0,0]` maps the
+X axis to +Y, a positive quarter turn about +Z.

For two observed samples, interpolate local rotations using unit quaternion
SLERP over the shortest arc. Quaternion components are (x, y, z, w). Negate the
second quaternion if the dot product is negative. For dot products above 0.9995,
normalized linear interpolation is equivalent to the desired precision. Normalize
the result. Missing observations retain their mask. Interpolation for display
must preserve the original committed frames.

### Contacts

For relation `i`, read the observation flag at bit `i+8` before interpreting
the value at bit `i`. A clear observation flag means unknown for either low-bit
value. A set observation flag and clear value means observed no-contact. Two
set bits mean observed contact. Preserve the full contact word when forwarding
or re-encoding a frame. Producers can write zero for an unknown value bit.

| Value bit | Observation bit | Relation (fingertips to target) |
| --- | --- | --- |
| 0 | 8 | L_face |
| 1 | 9 | L_torso |
| 2 | 10 | L_opp_palm |
| 3 | 11 | L_own_palm |
| 4 | 12 | R_face |
| 5 | 13 | R_torso |
| 6 | 14 | R_opp_palm |
| 7 | 15 | R_own_palm |

For example, `0x2501` marks left face contact, observed separation from the
opposite palm on the left and from the torso on the right, and five unknowns.

The 16-bit v3 contact word does **not** encode thumb–index pinch contact or
separation. Do not overload `L_own_palm` (`bit 3 / 11`) or `R_own_palm`
(`bit 7 / 15`) to carry thumb–index pinch intent. Explicit per-side pinch
intent and thumb–index relation live in the negotiated `opendeaf.provenance.v1`
control message below.

## Capability discovery and negotiated controls

Clients discover server capabilities without triggering a cold checkpoint load
via `GET /api/v3/status`, which advertises `capabilities` (for example
`["provenance_v1", "clause_plan_v1"]`), `supported_controls`, `model_state`,
and `can_synthesize` separately from `v3_model_ready`.

A client opts into negotiated extensions by passing a `capabilities` array on
its `/api/v3/motion/stream` command. Negotiated stream configuration parameters
such as `first_chunk_frames` and `steady_chunk_frames` live on the negotiated
request/stream configuration and MUST NOT be added to the closed `start`
control message. A legacy peer that omits `capabilities` receives only the
existing closed `start`/`loci` control grammar and OD3M binary chunks.

## Control messages and replay

The core schemas below use JSON objects with required members and closed field
sets (`extra="forbid"`). The Python `CONTROL_MESSAGES.validate_json` entry point
validates both legacy control types (`start` and `loci`), and
`CONTROL_MESSAGES.json_schema()` returns their discriminated JSON Schema.
The [control fixtures](golden/golden_control_messages.json) give complete
examples.

| Field | start | loci |
| --- | --- | --- |
| `type` | Literal `"start"` | Literal `"loci"` |
| `schema_id` | `"opendeaf.motion.v3"` | Same |
| `stream_id` | Lowercase UUID with hyphens at positions 8, 13, 18, 23 (zero-based) | Same stream |
| `metadata_revision` | Initial u32 revision | u32 snapshot revision |
| `rig_id` | `"opensign.vrm55.v1"` | — |
| `rig_hash` | Exact v1 digest above | — |
| `fps` | Integer 30 | — |
| `t0_us` | Integer in [0, 2⁵³ − 1], timestamp of frame zero in microseconds | — |
| `anchors` | — | Object with required `LOC_L`, `LOC_R` and optional `LOC_CENTER`, `LOC_TOP` |
| `source_span_ids` | — | Array of nonempty opaque strings identifying PDF clauses, video intervals, or other source spans |

### Integer JSON policy

Producers MUST emit canonical integer JSON tokens (for example `30`, `0`,
`1700000000012345`) with no decimal point or exponent for integer-typed fields
(`fps`, `t0_us`, `metadata_revision`). Across Python, TypeScript, and Swift,
decoders accept bounded integral JSON numbers in the field's exact closed range
(including JSON numbers whose mathematical value is an exact safe integer such
as `30.0`), and MUST reject booleans, strings, non-finite values, fractional
numbers (such as `30.5`), negative values, and values exceeding the field bound
(`2³² − 1` for `u32`, `2⁵³ − 1` for `t0_us`).

### Loci anchors

Each anchor is either a finite numeric `[x,y,z]` in signer-space meters or
JSON null for unassigned. `LOC_L` and `LOC_R` are always required. Optional
`LOC_CENTER` and `LOC_TOP` may be omitted when unused and MUST NOT be injected
during round-trip serialization when absent. An empty `source_span_ids` list
means no attached source. Treat each `loci` message as a complete replacement
snapshot. Initial metadata has both required loci unassigned and an empty
source-span list.

### Negotiated provenance control (`opendeaf.provenance.v1`)

When a client negotiates `"provenance_v1"`, the server emits a separately
discriminated closed control object with `type: "provenance"` and
`schema_id: "opendeaf.provenance.v1"` without altering the 40-byte OD3M header,
the 800-byte frame, or the closed `start` and `loci` schemas. Python exposes
`ProvenanceMessage` and `NEGOTIATED_CONTROL_MESSAGES`; TypeScript exposes
`decodeNegotiatedMotionControl` and `encodeNegotiatedMotionControl`.

| Field | Type / Values | Required |
| --- | --- | --- |
| `type` | Literal `"provenance"` | Yes |
| `schema_id` | Literal `"opendeaf.provenance.v1"` | Yes |
| `stream_id` | Lowercase UUID matching `start.stream_id` | Yes |
| `metadata_revision` | u32 snapshot revision | Yes |
| `stream_kind` | `"capture_gold_multiview" \| "capture_broadcast_lift" \| "capture_phone_2d" \| "generated_render" \| "diagnostic_sample"` | Yes |
| `sample_fallback` | Boolean (`true` when a synthesis request fell back to a sample; keeps the sample's actual `stream_kind`) | Yes |
| `root_axis_support` | 3-element boolean tuple `[x, y, z]` | Yes |
| `per_eye_source` | 2-element `[left, right]` tuple of `"native_arkit" \| "derived_listing" \| "unobserved"` | Yes |
| `forearm_twist_owner` | 2-element `[left, right]` tuple of `"producer" \| "renderer" \| "none"` | Yes |
| `source_jaw_encoding` | `"measured_rotation" \| "scalar_derived"` | Yes |
| `source_jaw_gain_rad` | Finite non-negative number (radians per unit scalar, e.g. `0.25`) | Yes |
| `calibration_version` | Nonempty string (e.g. `"opensign.vrm55.v1"`, `"openDeaf-rig-v2.0"`, `"legacy_valid_v1"`) | Yes |
| `controls_applied` | Array of nonempty canonical control strings applied by the checkpoint (empty `[]` when unsupported) | Yes |
| `pinch_intent_active` | 2-element `[left, right]` boolean tuple | Yes |
| `thumb_index_relation` | 2-element `[left, right]` tuple of `"unknown" \| "contact" \| "observed_separation"` | Yes |
| `source_id` | Nonempty string identifying the source clip, sample, or checkpoint | No |
| `lineage` | Nonempty string identifying the data/model lineage | No |
| `measurement_support` | `"measured" \| "derived" \| "generated" \| "unknown"` | No |

### Envelope ordering, historical revisions, gaps, and exclusive final end

On an ordered WebSocket:

1. Send `start` before any chunks or revision snapshots.
2. For each `metadata_revision` referenced by upcoming chunks, send the complete
   applicable `provenance` snapshot (when negotiated) and `loci` snapshot (when
   changed) **before** the first binary chunk referencing that revision.
3. New snapshots use monotonically increasing revision numbers. A binary chunk
   MUST NOT straddle a revision change.
4. Receivers store immutable snapshots keyed by `(stream_id, metadata_revision)`
   and retain historical revisions so playback, seeking, and replay resolve the
   exact revision originally committed with each frame rather than overwriting
   earlier frames with the latest revision.
5. A consumer must resolve the stream and revision before committing frames.

Frame `k` in a chunk has absolute index `i = first_frame_index + k`. Its timestamp
in microseconds is `t0_us + floor(i * 1_000_000 / 30)`. Use integer arithmetic
on the absolute index. Relative to frame zero the first four times are 0, 33333,
66666 and 100000 microseconds. Carry results in a type wider than JavaScript's
safe integer range when necessary.

A receiver identifies a committed frame by `(stream UUID, absolute frame index)`.
On reconnect or replay, replay the same `start` and needed metadata revisions.
A repeated snapshot for an existing `(stream_id, metadata_revision)` MUST be
field-for-field identical; any difference is a protocol error. Discard an
overlapping frame only when both its 800 bytes and its `metadata_revision` match
the prior commitment. A conflicting repeat is a protocol error. Missing indices
remain unfilled **gaps** until a later chunk supplies them; contiguous playback
MUST NOT skip past an unfilled gap or signal natural completion while any index
below the final boundary is missing. The final flag fixes the **exclusive final
end** index at `first_frame_index + frame_count`. Committing frames at or beyond
that exclusive end, or announcing a contradictory final end, is a protocol error.
Retransmitting the same final boundary is idempotent. These rules apply across
chunk boundaries.

## Conformance corpus

[golden/](golden/) contains a four-frame observed chunk and a two-frame final
chunk with sparse and empty observations. Their JSON sidecars record independently
quantized expected fields. Masks in the sidecars use 16 hexadecimal digits with
a `0x` prefix to preserve every bit in JavaScript. These sidecars are test data.
The 20 `invalid_*.od3m` files each isolate one rejection condition.

Run from the repository root with the project's installed dependencies.

```sh
PYTHONPATH=packages/pose/python .venv/bin/python packages/pose/spec/motion-v3/golden/generate.py
.venv/bin/pytest -q packages/pose/python/tests/test_motion_v3.py
npm --workspace @opendeaf/pose run build
npm --workspace @opendeaf/pose run typecheck
npm --workspace @opendeaf/pose test
swiftc -typecheck apps/ios/OpenDeaf/Core/MotionWireV3.swift
cat apps/ios/OpenDeaf/Core/MotionWireV3.swift packages/pose/spec/motion-v3/golden/verify_swift.swift | swift - packages/pose/spec/motion-v3/golden
```
