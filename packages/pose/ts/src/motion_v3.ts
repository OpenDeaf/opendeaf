// opendeaf.motion.v3 uses local rotation deltas in signer space. See spec/motion-v3/wire.md.
export const MOTION_SCHEMA_ID = "opendeaf.motion.v3";
export const PROVENANCE_SCHEMA_ID = "opendeaf.provenance.v1";
export const MOTION_RIG_ID = "opensign.vrm55.v1";
export const MOTION_RIG_HASH = "b879a2ad1a7405ee5ff22e4da811a7b67e0d48468c55419d5bceb7c95849e6de";
export const MOTION_FPS = 30;
export const MOTION_FRAME_SIZE = 800;
export const MOTION_HEADER_SIZE = 40;
const BONE_COUNT = 55;
const FACE_COUNT = 52;
const IDENTITY = [1, 0, 0, 0, 1, 0] as const;
const UUID = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/;
const U32_MAX = 0xffffffff;

export interface MotionFrame {
  root: readonly number[];
  rotations: readonly (readonly number[])[];
  face: readonly number[];
  contactWord: number;
  boneMask: bigint;
  faceMask: bigint;
}

export interface MotionChunk {
  streamId: string;
  firstFrameIndex: number;
  metadataRevision: number;
  final: boolean;
  frames: readonly MotionFrame[];
}

interface MotionControl {
  schema_id: typeof MOTION_SCHEMA_ID;
  stream_id: string;
  metadata_revision: number;
}

export interface StartMessage extends MotionControl {
  type: "start";
  rig_id: typeof MOTION_RIG_ID;
  rig_hash: typeof MOTION_RIG_HASH;
  fps: typeof MOTION_FPS;
  t0_us: number;
}

type Anchor = readonly [number, number, number] | null;

export interface LociAnchors {
  LOC_L: Anchor;
  LOC_R: Anchor;
  LOC_CENTER?: Anchor;
  LOC_TOP?: Anchor;
}

export interface LociMessage extends MotionControl {
  type: "loci";
  anchors: LociAnchors;
  source_span_ids: readonly string[];
}

export type MotionControlMessage = StartMessage | LociMessage;

export type StreamKind =
  | "capture_gold_multiview"
  | "capture_broadcast_lift"
  | "capture_phone_2d"
  | "generated_render"
  | "diagnostic_sample";
export type EyeSource = "native_arkit" | "derived_listing" | "unobserved";
export type ForearmTwistOwner = "producer" | "renderer" | "none";
export type SourceJawEncoding = "measured_rotation" | "scalar_derived";
export type ThumbIndexRelation = "unknown" | "contact" | "observed_separation";
export type MeasurementSupport = "measured" | "derived" | "generated" | "unknown";

export interface ProvenanceMessage {
  type: "provenance";
  schema_id: typeof PROVENANCE_SCHEMA_ID;
  stream_id: string;
  metadata_revision: number;
  stream_kind: StreamKind;
  sample_fallback: boolean;
  root_axis_support: readonly [boolean, boolean, boolean];
  per_eye_source: readonly [EyeSource, EyeSource];
  forearm_twist_owner: readonly [ForearmTwistOwner, ForearmTwistOwner];
  source_jaw_encoding: SourceJawEncoding;
  source_jaw_gain_rad: number;
  calibration_version: string;
  controls_applied: readonly string[];
  pinch_intent_active: readonly [boolean, boolean];
  thumb_index_relation: readonly [ThumbIndexRelation, ThumbIndexRelation];
  source_id?: string;
  lineage?: string;
  measurement_support?: MeasurementSupport;
}

export type NegotiatedMotionControlMessage = StartMessage | LociMessage | ProvenanceMessage;

const CONTROL_KEYS = ["schema_id", "stream_id", "metadata_revision", "type"] as const;
const REQUIRED_LOCI = ["LOC_L", "LOC_R"] as const;
const OPTIONAL_LOCI = ["LOC_CENTER", "LOC_TOP"] as const;
const REQUIRED_PROVENANCE_KEYS = [
  ...CONTROL_KEYS,
  "stream_kind",
  "sample_fallback",
  "root_axis_support",
  "per_eye_source",
  "forearm_twist_owner",
  "source_jaw_encoding",
  "source_jaw_gain_rad",
  "calibration_version",
  "controls_applied",
  "pinch_intent_active",
  "thumb_index_relation",
] as const;
const OPTIONAL_PROVENANCE_KEYS = ["source_id", "lineage", "measurement_support"] as const;

const STREAM_KINDS = new Set<string>([
  "capture_gold_multiview",
  "capture_broadcast_lift",
  "capture_phone_2d",
  "generated_render",
  "diagnostic_sample",
]);
const EYE_SOURCES = new Set<string>(["native_arkit", "derived_listing", "unobserved"]);
const FOREARM_OWNERS = new Set<string>(["producer", "renderer", "none"]);
const JAW_ENCODINGS = new Set<string>(["measured_rotation", "scalar_derived"]);
const THUMB_INDEX_RELATIONS = new Set<string>(["unknown", "contact", "observed_separation"]);
const MEASUREMENT_SUPPORTS = new Set<string>(["measured", "derived", "generated", "unknown"]);

function closedObject(
  value: unknown, required: readonly string[], optional: readonly string[] = [],
): Record<string, unknown> {
  if (typeof value !== "object" || value === null || Array.isArray(value)) {
    throw new RangeError("expected control object");
  }
  const keys = Object.keys(value);
  if (required.some(key => !keys.includes(key)) ||
      keys.some(key => !required.includes(key) && !optional.includes(key))) {
    throw new RangeError("invalid control fields");
  }
  return value as Record<string, unknown>;
}

function validateStreamId(value: unknown): void {
  if (typeof value !== "string" || value.length !== 36 || !UUID.test(value)) {
    throw new RangeError("invalid motion stream ID");
  }
}

function validateBoolTuple(value: unknown, length: number, name: string): void {
  if (!Array.isArray(value) || value.length !== length ||
      Array.from(value).some(item => typeof item !== "boolean")) {
    throw new RangeError(`invalid ${name}`);
  }
}

function validateEnumTuple(value: unknown, length: number, allowed: ReadonlySet<string>, name: string): void {
  if (!Array.isArray(value) || value.length !== length ||
      Array.from(value).some(item => typeof item !== "string" || !allowed.has(item))) {
    throw new RangeError(`invalid ${name}`);
  }
}

function validateProvenanceMessage(value: unknown): asserts value is ProvenanceMessage {
  const control = closedObject(value, REQUIRED_PROVENANCE_KEYS, OPTIONAL_PROVENANCE_KEYS);
  if (control.type !== "provenance" || control.schema_id !== PROVENANCE_SCHEMA_ID) {
    throw new RangeError("invalid provenance schema or type");
  }
  validateStreamId(control.stream_id);
  uint(control.metadata_revision as number, U32_MAX, "metadata revision");
  if (typeof control.stream_kind !== "string" || !STREAM_KINDS.has(control.stream_kind)) {
    throw new RangeError("invalid stream_kind");
  }
  if (typeof control.sample_fallback !== "boolean") {
    throw new RangeError("invalid sample_fallback");
  }
  validateBoolTuple(control.root_axis_support, 3, "root_axis_support");
  validateEnumTuple(control.per_eye_source, 2, EYE_SOURCES, "per_eye_source");
  validateEnumTuple(control.forearm_twist_owner, 2, FOREARM_OWNERS, "forearm_twist_owner");
  if (typeof control.source_jaw_encoding !== "string" || !JAW_ENCODINGS.has(control.source_jaw_encoding)) {
    throw new RangeError("invalid source_jaw_encoding");
  }
  if (typeof control.source_jaw_gain_rad !== "number" ||
      !Number.isFinite(control.source_jaw_gain_rad) || control.source_jaw_gain_rad < 0) {
    throw new RangeError("invalid source_jaw_gain_rad");
  }
  if (typeof control.calibration_version !== "string" || control.calibration_version.length === 0) {
    throw new RangeError("invalid calibration_version");
  }
  if (!Array.isArray(control.controls_applied) ||
      Array.from(control.controls_applied).some(item => typeof item !== "string" || item.length === 0)) {
    throw new RangeError("invalid controls_applied");
  }
  validateBoolTuple(control.pinch_intent_active, 2, "pinch_intent_active");
  validateEnumTuple(control.thumb_index_relation, 2, THUMB_INDEX_RELATIONS, "thumb_index_relation");
  if (control.source_id !== undefined && (typeof control.source_id !== "string" || control.source_id.length === 0)) {
    throw new RangeError("invalid source_id");
  }
  if (control.lineage !== undefined && (typeof control.lineage !== "string" || control.lineage.length === 0)) {
    throw new RangeError("invalid lineage");
  }
  if (control.measurement_support !== undefined &&
      (typeof control.measurement_support !== "string" || !MEASUREMENT_SUPPORTS.has(control.measurement_support))) {
    throw new RangeError("invalid measurement_support");
  }
}

function validateMotionControl(value: unknown): asserts value is MotionControlMessage {
  const type = (value as Partial<MotionControlMessage> | null)?.type;
  let control: Record<string, unknown>;
  if (type === "start") {
    control = closedObject(value, [...CONTROL_KEYS, "rig_id", "rig_hash", "fps", "t0_us"]);
    if (control.rig_id !== MOTION_RIG_ID || control.rig_hash !== MOTION_RIG_HASH ||
        typeof control.fps !== "number" || !Number.isSafeInteger(control.fps) || control.fps !== MOTION_FPS) {
      throw new RangeError("invalid motion rig or fps");
    }
    uint(control.t0_us as number, Number.MAX_SAFE_INTEGER, "t0_us");
  } else if (type === "loci") {
    control = closedObject(value, [...CONTROL_KEYS, "anchors", "source_span_ids"]);
    const anchors = closedObject(control.anchors, REQUIRED_LOCI, OPTIONAL_LOCI);
    for (const anchor of Object.values(anchors)) {
      if (anchor === null) continue;
      if (!Array.isArray(anchor)) throw new RangeError("invalid motion anchor");
      vector(anchor, 3);
    }
    if (!Array.isArray(control.source_span_ids) ||
        Array.from(control.source_span_ids).some(id => typeof id !== "string" || id.length === 0)) {
      throw new RangeError("invalid source span IDs");
    }
  } else {
    throw new RangeError("invalid motion control type");
  }
  if (control.schema_id !== MOTION_SCHEMA_ID) {
    throw new RangeError("invalid motion schema");
  }
  validateStreamId(control.stream_id);
  uint(control.metadata_revision as number, U32_MAX, "metadata revision");
}

function validateNegotiatedMotionControl(value: unknown): asserts value is NegotiatedMotionControlMessage {
  const type = (value as Partial<NegotiatedMotionControlMessage> | null)?.type;
  if (type === "provenance") {
    validateProvenanceMessage(value);
    return;
  }
  validateMotionControl(value);
}

export function decodeMotionControl(json: string): MotionControlMessage {
  const value: unknown = JSON.parse(json);
  validateMotionControl(value);
  return value;
}

export function encodeMotionControl(message: MotionControlMessage): string {
  validateMotionControl(message);
  return JSON.stringify(message);
}

export function decodeProvenanceMessage(json: string): ProvenanceMessage {
  const value: unknown = JSON.parse(json);
  validateProvenanceMessage(value);
  return value;
}

export function encodeProvenanceMessage(message: ProvenanceMessage): string {
  validateProvenanceMessage(message);
  return JSON.stringify(message);
}

export function decodeNegotiatedMotionControl(json: string): NegotiatedMotionControlMessage {
  const value: unknown = JSON.parse(json);
  validateNegotiatedMotionControl(value);
  return value;
}

export function encodeNegotiatedMotionControl(message: NegotiatedMotionControlMessage): string {
  validateNegotiatedMotionControl(message);
  return JSON.stringify(message);
}

function canonicalJson(value: unknown): string {
  if (Array.isArray(value)) {
    return `[${value.map(canonicalJson).join(",")}]`;
  }
  if (value !== null && typeof value === "object") {
    const record = value as Record<string, unknown>;
    const entries = Object.keys(record)
      .filter((k) => record[k] !== undefined)
      .sort()
      .map((k) => `${JSON.stringify(k)}:${canonicalJson(record[k])}`);
    return `{${entries.join(",")}}`;
  }
  return JSON.stringify(value);
}

function deepFreeze<T>(value: T): T {
  if (value !== null && typeof value === "object") {
    Object.freeze(value);
    for (const child of Object.values(value as Record<string, unknown>)) {
      deepFreeze(child);
    }
  }
  return value;
}

/**
 * Immutable revision snapshot ledger keyed by `(stream_id, metadata_revision)`.
 * Retains historical revisions across updates and rejects conflicting replays.
 */
export class MotionRevisionRegistry {
  private readonly starts = new Map<string, { message: StartMessage; canonical: string }>();
  private readonly loci = new Map<string, { message: LociMessage; canonical: string }>();
  private readonly provenance = new Map<string, { message: ProvenanceMessage; canonical: string }>();

  private revisionKey(streamId: string, metadataRevision: number): string {
    return `${streamId}:${metadataRevision}`;
  }

  record(message: NegotiatedMotionControlMessage): void {
    validateNegotiatedMotionControl(message);
    const snapshot = deepFreeze(structuredClone(message));
    const canonical = canonicalJson(snapshot);
    if (snapshot.type === "start") {
      const existing = this.starts.get(snapshot.stream_id);
      if (existing && existing.canonical !== canonical) {
        throw new RangeError(`conflicting start message for stream ${snapshot.stream_id}`);
      }
      this.starts.set(snapshot.stream_id, { message: snapshot, canonical });
      return;
    }
    const key = this.revisionKey(snapshot.stream_id, snapshot.metadata_revision);
    if (snapshot.type === "loci") {
      const existing = this.loci.get(key);
      if (existing && existing.canonical !== canonical) {
        throw new RangeError(`conflicting loci snapshot for ${key}`);
      }
      this.loci.set(key, { message: snapshot, canonical });
      return;
    }
    const existing = this.provenance.get(key);
    if (existing && existing.canonical !== canonical) {
      throw new RangeError(`conflicting provenance snapshot for ${key}`);
    }
    this.provenance.set(key, { message: snapshot, canonical });
  }

  getStart(streamId: string): StartMessage | undefined {
    return this.starts.get(streamId)?.message;
  }

  getLoci(streamId: string, metadataRevision: number): LociMessage | undefined {
    return this.loci.get(this.revisionKey(streamId, metadataRevision))?.message;
  }

  getProvenance(streamId: string, metadataRevision: number): ProvenanceMessage | undefined {
    return this.provenance.get(this.revisionKey(streamId, metadataRevision))?.message;
  }
}

function uint(value: number, maximum: number, name: string): void {
  if (typeof value !== "number" || !Number.isSafeInteger(value) || value < 0 || value > maximum) {
    throw new RangeError(`invalid ${name}`);
  }
}

export function motionFrameTimeUs(t0Us: number, frameIndex: number): bigint {
  uint(t0Us, Number.MAX_SAFE_INTEGER, "t0_us");
  uint(frameIndex, U32_MAX, "frame index");
  return BigInt(t0Us) + BigInt(frameIndex) * 1_000_000n / BigInt(MOTION_FPS);
}

function vector(values: readonly number[], size: number): void {
  if (values.length !== size) throw new RangeError("incorrect vector size");
  for (const value of values) {
    if (!Number.isFinite(value)) throw new RangeError("non-finite vector");
  }
}

function unit(values: readonly number[]): number[] {
  const norm = Math.hypot(...values);
  if (!Number.isFinite(norm) || norm === 0) throw new RangeError("invalid vector norm");
  return values.map((v) => v / norm);
}

function cross(a: readonly number[], b: readonly number[]): number[] {
  return [a[1]*b[2] - a[2]*b[1], a[2]*b[0] - a[0]*b[2], a[0]*b[1] - a[1]*b[0]];
}

/** Returns matrix rows. The wire carries the first two columns. */
export function motionRotationMatrix(rot6d: readonly number[]): number[][] {
  vector(rot6d, 6);
  const x = unit(rot6d.slice(0, 3));
  const normal = cross(x, unit(rot6d.slice(3)));
  if (Math.hypot(...normal) <= 1e-6) throw new RangeError("degenerate rotation columns");
  const z = unit(normal);
  const y = cross(z, x);
  return x.map((v, i) => [v, y[i], z[i]]);
}

/** Shortest-arc SLERP of (x, y, z, w) quaternions. */
export function motionQuaternionSlerp(a: readonly number[], b: readonly number[], t: number): number[] {
  vector(a, 4);
  vector(b, 4);
  if (!(t >= 0 && t <= 1)) throw new RangeError("invalid interpolation fraction");
  const qa = unit(a);
  let qb = unit(b);
  let dot = qa.reduce((sum, v, i) => sum + v * qb[i], 0);
  if (dot < 0) {
    qb = qb.map((v) => -v);
    dot = -dot;
  }
  if (dot > 0.9995) return unit(qa.map((v, i) => v + t * (qb[i] - v)));
  const angle = Math.acos(dot);
  return unit(qa.map((v, i) => Math.sin((1-t)*angle)*v + Math.sin(t*angle)*qb[i]));
}

// Convert binary64 directly to binary16 (round to nearest, ties to even).
// Going through float32 first can change the result near a half-precision midpoint.
function toHalf(value: number): number {
  if (!Number.isFinite(value)) throw new RangeError("non-finite half");
  const sign = value < 0 || Object.is(value, -0) ? 0x8000 : 0;
  const mag = Math.abs(value);
  if (mag === 0) return sign;
  if (mag >= 65520) throw new RangeError("half overflow");
  let exponent = Math.floor(Math.log2(mag));
  if (mag < 2 ** exponent) exponent--;
  const scale = 2 ** (Math.max(exponent, -14) - 10);
  const scaled = mag / scale;
  const lo = Math.floor(scaled);
  const frac = scaled - lo;
  const rounded = frac > 0.5 || (frac === 0.5 && lo % 2 === 1) ? lo + 1 : lo;
  return sign | (Math.max(0, exponent + 14) * 1024 + rounded);
}

function fromHalf(bits: number): number {
  const sign = bits & 0x8000 ? -1 : 1;
  const exponent = (bits >> 10) & 31;
  const fraction = bits & 1023;
  if (exponent === 31) throw new RangeError("non-finite half");
  if (exponent === 0) return sign * fraction * 2 ** -24;
  return sign * (1024 + fraction) * 2 ** (exponent - 25);
}

function validMask(mask: bigint, count: number): void {
  if (typeof mask !== "bigint" || mask < 0n || mask >> BigInt(count)) {
    throw new RangeError("invalid validity mask");
  }
}

function observed(mask: bigint, i: number): boolean {
  return (mask & (1n << BigInt(i))) !== 0n;
}

function viewOf(bytes: Uint8Array): DataView {
  return new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
}

function writeFrame(view: DataView, offset: number, frame: MotionFrame): void {
  validMask(frame.boneMask, BONE_COUNT);
  validMask(frame.faceMask, FACE_COUNT);
  uint(frame.contactWord, 0xffff, "contact word");
  vector(frame.root, 3);
  frame.root.forEach((v, i) => {
    if (!Number.isFinite(Math.fround(v))) throw new RangeError("root overflow");
    view.setFloat32(offset + i*4, v, true);
  });
  if (frame.rotations.length !== BONE_COUNT) throw new RangeError("expected 55 rotations");
  for (let i = 0; i < BONE_COUNT; i++) {
    const rot = frame.rotations[i];
    const valid = observed(frame.boneMask, i);
    if (valid) motionRotationMatrix(rot);
    else vector(rot, 6);
    const bits = (valid ? rot : IDENTITY).map(toHalf);
    if (valid) motionRotationMatrix(bits.map(fromHalf));
    bits.forEach((v, k) => view.setUint16(offset + 12 + 12*i + 2*k, v, true));
  }
  vector(frame.face, FACE_COUNT);
  frame.face.forEach((v, i) => {
    if (!(v >= 0 && v <= 1)) throw new RangeError("invalid face weight");
    view.setUint16(offset + 672 + i*2, observed(frame.faceMask, i) ? toHalf(v) : 0, true);
  });
  view.setUint16(offset + 776, frame.contactWord, true);
  // Header reserved field and frame padding are already zero in the new buffer.
  view.setBigUint64(offset + 784, frame.boneMask, true);
  view.setBigUint64(offset + 792, frame.faceMask, true);
}

function readFrame(view: DataView, offset: number): MotionFrame {
  const boneMask = view.getBigUint64(offset + 784, true);
  const faceMask = view.getBigUint64(offset + 792, true);
  validMask(boneMask, BONE_COUNT);
  validMask(faceMask, FACE_COUNT);
  for (let i = 778; i < 784; i++) {
    if (view.getUint8(offset + i)) throw new RangeError("nonzero frame padding");
  }
  const root = Array.from({ length: 3 }, (_, i) => view.getFloat32(offset + 4*i, true));
  vector(root, 3);
  const rotations = Array.from({ length: BONE_COUNT }, (_, i) => {
    const rot = Array.from({ length: 6 }, (_, k) => fromHalf(view.getUint16(offset + 12 + 12*i + 2*k, true)));
    if (observed(boneMask, i)) motionRotationMatrix(rot);
    else if (!rot.every((v, k) => Object.is(v, IDENTITY[k]))) throw new RangeError("invalid masked rotation");
    return rot;
  });
  const face = Array.from({ length: FACE_COUNT }, (_, i) => {
    const bits = view.getUint16(offset + 672 + 2*i, true);
    const weight = fromHalf(bits);
    if (weight < 0 || weight > 1 || (!observed(faceMask, i) && bits !== 0)) {
      throw new RangeError("invalid face weight or masked channel");
    }
    return weight;
  });
  return { root, rotations, face, contactWord: view.getUint16(offset + 776, true), boneMask, faceMask };
}

export function encodeMotionFrame(frame: MotionFrame): Uint8Array {
  const bytes = new Uint8Array(MOTION_FRAME_SIZE);
  writeFrame(viewOf(bytes), 0, frame);
  return bytes;
}

export function decodeMotionFrame(bytes: Uint8Array): MotionFrame {
  if (bytes.length !== MOTION_FRAME_SIZE) throw new RangeError("expected 800 frame bytes");
  return readFrame(viewOf(bytes), 0);
}

function checkRange(first: number, count: number): void {
  uint(first, U32_MAX, "first frame index");
  uint(count, 0xffff, "frame count");
  if (first + count > 0x100000000) throw new RangeError("chunk frame indices exceed uint32");
}

export function encodeMotionChunk(chunk: MotionChunk): Uint8Array {
  checkRange(chunk.firstFrameIndex, chunk.frames.length);
  uint(chunk.metadataRevision, U32_MAX, "metadata revision");
  if (typeof chunk.final !== "boolean" || typeof chunk.streamId !== "string" ||
      chunk.streamId.length !== 36 || !UUID.test(chunk.streamId)) throw new Error("invalid final flag or UUID");
  const bytes = new Uint8Array(MOTION_HEADER_SIZE + chunk.frames.length * MOTION_FRAME_SIZE);
  const view = viewOf(bytes);
  bytes.set([0x4f, 0x44, 0x33, 0x4d]);
  view.setUint16(4, 3, true);
  view.setUint16(6, Number(chunk.final), true);
  const hex = chunk.streamId.replaceAll("-", "");
  for (let i = 0; i < 16; i++) bytes[8+i] = parseInt(hex.slice(i*2, i*2+2), 16);
  view.setUint32(24, chunk.firstFrameIndex, true);
  view.setUint16(28, chunk.frames.length, true);
  view.setUint16(30, MOTION_FRAME_SIZE, true);
  view.setUint32(32, chunk.metadataRevision, true);
  for (let i = 0; i < chunk.frames.length; i++) {
    writeFrame(view, MOTION_HEADER_SIZE + i * MOTION_FRAME_SIZE, chunk.frames[i]);
  }
  return bytes;
}

export function decodeMotionChunk(bytes: Uint8Array): MotionChunk {
  if (bytes.length < MOTION_HEADER_SIZE) throw new RangeError("truncated OD3M header");
  const view = viewOf(bytes);
  const flags = view.getUint16(6, true);
  if (view.getUint32(0, false) !== 0x4f44334d || view.getUint16(4, true) !== 3 ||
      flags > 1 || view.getUint16(30, true) !== MOTION_FRAME_SIZE || view.getUint32(36, true) !== 0) {
    throw new Error("invalid OD3M header");
  }
  const firstFrameIndex = view.getUint32(24, true);
  const count = view.getUint16(28, true);
  checkRange(firstFrameIndex, count);
  if (bytes.length !== MOTION_HEADER_SIZE + count * MOTION_FRAME_SIZE) throw new RangeError("OD3M length mismatch");
  const hex = Array.from(bytes.subarray(8, 24), b => b.toString(16).padStart(2, "0")).join("");
  const streamId = [hex.slice(0,8), hex.slice(8,12), hex.slice(12,16), hex.slice(16,20), hex.slice(20)].join("-");
  const frames = Array.from({ length: count }, (_, i) => readFrame(view, MOTION_HEADER_SIZE + i*MOTION_FRAME_SIZE));
  return { streamId, firstFrameIndex, metadataRevision: view.getUint32(32, true), final: flags === 1, frames };
}
