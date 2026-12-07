import { createHash } from "node:crypto";
import { readFileSync, readdirSync } from "node:fs";
import { describe, expect, it } from "vitest";
import {
  ARKIT_BLENDSHAPE_NAMES, MOTION_RIG_HASH, PROVENANCE_SCHEMA_ID,
  MotionRevisionRegistry, decodeMotionChunk, decodeMotionFrame,
  encodeMotionChunk, encodeMotionFrame, motionFrameTimeUs, motionQuaternionSlerp,
  decodeMotionControl, encodeMotionControl,
  decodeNegotiatedMotionControl, encodeNegotiatedMotionControl,
  decodeProvenanceMessage, encodeProvenanceMessage,
  motionRotationMatrix, type MotionChunk, type MotionFrame, type ProvenanceMessage,
} from "../src/index.js";

const spec = new URL("../../spec/motion-v3/", import.meta.url);
const golden = new URL("golden/", spec);
const read = (name: string) => new Uint8Array(readFileSync(new URL(name, golden)));
const validNames = ["golden_chunk_valid", "golden_chunk_contact_masked"];
interface Sidecar {
  stream_id: string; first_frame_index: number; metadata_revision: number; final: boolean;
  frames: Array<{root: number[]; rotations: number[][]; face: number[];
    contact_word: number; bone_mask: string; face_mask: string}>;
}

function expectedChunk(name: string): MotionChunk {
  const s: Sidecar = JSON.parse(readFileSync(new URL(name + ".json", golden), "utf8"));
  return {
    streamId: s.stream_id, firstFrameIndex: s.first_frame_index, metadataRevision: s.metadata_revision,
    final: s.final, frames: s.frames.map(f => ({
      root: f.root, rotations: f.rotations, face: f.face, contactWord: f.contact_word,
      boneMask: BigInt(f.bone_mask), faceMask: BigInt(f.face_mask),
    })),
  };
}

function sortKeys(value: unknown): unknown {
  if (Array.isArray(value)) return value.map(sortKeys);
  if (value && typeof value === "object") {
    const obj = value as Record<string, unknown>;
    return Object.fromEntries(Object.keys(obj).sort().map(k => [k, sortKeys(obj[k])]));
  }
  return value;
}

describe("opendeaf.motion.v3", () => {
  it("freezes the rig hash, 55 bones and the canonical ARKit channel order", () => {
    const { rig_hash, ...rig } = JSON.parse(readFileSync(new URL("rig-vrm55.json", spec), "utf8"));
    const digest = createHash("sha256").update(JSON.stringify(sortKeys(rig))).digest("hex");
    expect(digest).toBe(rig_hash);
    expect(digest).toBe(MOTION_RIG_HASH);
    expect(rig.face_channels).toEqual(ARKIT_BLENDSHAPE_NAMES);
    expect(rig.bones).toHaveLength(55);
  });

  it.each(validNames)("reads every field and writes Python's exact bytes for %s", (name) => {
    const expected = expectedChunk(name);
    const raw = read(name + ".od3m");
    const container = new Uint8Array(raw.length + 7);
    container.set(raw, 3);
    const decoded = decodeMotionChunk(container.subarray(3, 3 + raw.length));
    expect(decoded).toEqual(expected);
    expect(encodeMotionChunk(expected)).toEqual(raw);
    expect(encodeMotionChunk(decoded)).toEqual(raw);
    for (const [i, frame] of expected.frames.entries()) {
      const bytes = raw.subarray(40 + 800*i, 840 + 800*i);
      expect(decodeMotionFrame(bytes)).toEqual(frame);
      expect(encodeMotionFrame(frame)).toEqual(bytes);
    }
  });

  it.each(readdirSync(golden).filter(name => /^invalid_.*\.od3m$/.test(name)))("rejects %s", (name) => {
    expect(() => decodeMotionChunk(read(name))).toThrow();
  });

  it("preserves unknown / observed-negative / observed-positive contacts and sparse high bits", () => {
    const [frame, empty] = decodeMotionChunk(read("golden_chunk_contact_masked.od3m")).frames;
    const state = Array.from({ length: 8 }, (_, i) =>
      (frame.contactWord & (1 << (8+i))) ? Boolean(frame.contactWord & (1 << i)) : null);
    expect(state).toEqual([true, null, false, null, null, false, null, null]);
    expect(frame.boneMask).toBe(1n | (1n << 54n));
    expect(frame.faceMask).toBe(1n | (1n << 51n));
    expect(empty.boneMask | empty.faceMask).toBe(0n);
  });

  it("rounds ties directly to binary16, including subnormals", () => {
    const frame = expectedChunk(validNames[0]).frames[0];
    const values = [0.5 + 2**-12, 0.5 + 2**-12 + 2**-45, 2**-25, 2**-25 + 2**-65, 3 * 2**-25, -0];
    const out = encodeMotionFrame({ ...frame, face: [...values, ...frame.face.slice(values.length)] });
    const view = new DataView(out.buffer, out.byteOffset, out.byteLength);
    expect(values.map((_, i) => view.getUint16(672 + 2*i, true))).toEqual([0x3800, 0x3801, 0, 1, 2, 0x8000]);
  });

  it("rejects non-finite inputs, unused bits, out-of-range weights and rotations lost on quantization", () => {
    const frame = expectedChunk(validNames[0]).frames[0];
    for (const changes of [
      { root: [Infinity, 0, 0] }, { root: [1e300, 0, 0] }, { boneMask: 1n << 55n },
      { faceMask: -1n }, { contactWord: 65536 }, { face: Array(52).fill(1 + 1e-10) },
      { face: Array(52).fill(NaN), faceMask: 0n }, { rotations: Array(55).fill([1, 0, 0, 0, 2**-26, 0]) },
      { rotations: Array(55).fill([1, 0, 0, 0, NaN, 0]), boneMask: 0n },
    ] satisfies Partial<MotionFrame>[]) {
      expect(() => encodeMotionFrame({ ...frame, ...changes })).toThrow();
    }
    const masked = decodeMotionFrame(encodeMotionFrame({ ...frame, boneMask: 0n, faceMask: 0n }));
    expect(masked.rotations.every(v => v.join(",") === "1,0,0,0,1,0")).toBe(true);
    expect(masked.face.every(v => Object.is(v, 0))).toBe(true);
  });

  it("reconstructs matrix columns, takes the shortest quaternion arc and uses the absolute clock", () => {
    const matrix = motionRotationMatrix([0, 2, 0, -2, 3, 0]);
    expect(matrix.flat().map(v => v || 0)).toEqual([0,-1,0,1,0,0,0,0,1]);
    expect(() => motionRotationMatrix([1,2,3,-2,-4,-6])).toThrow();
    const half = motionQuaternionSlerp([0,0,0,1], [0,0,1,0], 0.5);
    expect(half[2]).toBeCloseTo(Math.SQRT1_2, 12);
    expect(half[3]).toBeCloseTo(Math.SQRT1_2, 12);
    expect(motionQuaternionSlerp([0,0,0,2], [0,0,0,-3], 0.25)).toEqual([0,0,0,1]);
    expect(motionFrameTimeUs(Number.MAX_SAFE_INTEGER, 0xffffffff)).toBe(9007199254740991n + 143165576500000n);
  });
});

describe("motion control JSON", () => {
  const controls = JSON.parse(readFileSync(new URL("golden_control_messages.json", golden), "utf8"));

  it("round-trips start and legacy two-key loci controls without adding keys", () => {
    for (const control of controls) {
      const decoded = decodeMotionControl(JSON.stringify(control));
      expect(JSON.parse(encodeMotionControl(decoded))).toEqual(control);
    }
  });

  it("round-trips a four-locus control", () => {
    const control = {
      ...controls[1],
      anchors: { ...controls[1].anchors, LOC_CENTER: [0, 1.15, 0.45], LOC_TOP: [0, 1.38, 0.42] },
    };
    expect(JSON.parse(encodeMotionControl(decodeMotionControl(JSON.stringify(control))))).toEqual(control);
  });

  it.each([
    { index: 0, changes: { stream_id: "00112233-4455-4677-8899-AABBCCDDEEFF" } },
    { index: 0, changes: { rig_hash: "0".repeat(64) } },
    { index: 0, changes: { fps: "30" } },
    { index: 0, changes: { fps: 30.5 } },
    { index: 0, changes: { fps: true } },
    { index: 0, changes: { t0_us: Number.MAX_SAFE_INTEGER + 1 } },
    { index: 1, changes: { metadata_revision: -1 } },
    { index: 1, changes: { source_span_ids: [""] } },
    { index: 1, changes: { anchors: { LOC_L: null } } },
    { index: 1, changes: { anchors: { LOC_L: null, LOC_R: null, LOC_5: null } } },
    { index: 1, changes: { anchors: { LOC_L: null, LOC_R: null, LOC_TOP: [0, 1] } } },
  ])("rejects invalid control fields ($changes)", ({ index, changes }) => {
    const invalid = { ...controls[index], ...changes };
    expect(() => decodeMotionControl(JSON.stringify(invalid))).toThrow();
    expect(() => encodeMotionControl(invalid)).toThrow();
  });

  it("decodesNegotiatedProvenanceAndPreservesGoldenBytes", () => {
    const prov0: ProvenanceMessage = {
      type: "provenance",
      schema_id: PROVENANCE_SCHEMA_ID,
      stream_id: controls[0].stream_id,
      metadata_revision: 0,
      stream_kind: "generated_render",
      sample_fallback: false,
      root_axis_support: [true, true, true],
      per_eye_source: ["derived_listing", "derived_listing"],
      forearm_twist_owner: ["renderer", "renderer"],
      source_jaw_encoding: "scalar_derived",
      source_jaw_gain_rad: 0.25,
      calibration_version: "opensign.vrm55.v1",
      controls_applied: [],
      pinch_intent_active: [false, false],
      thumb_index_relation: ["unknown", "unknown"],
    };
    const encoded = encodeProvenanceMessage(prov0);
    // Legacy discriminator rejects provenance_v1; negotiated discriminator accepts it.
    expect(() => decodeMotionControl(encoded)).toThrow();
    expect(decodeProvenanceMessage(encoded)).toEqual(prov0);
    expect(decodeNegotiatedMotionControl(encoded)).toEqual(prov0);
    expect(JSON.parse(encodeNegotiatedMotionControl(prov0))).toEqual(prov0);

    // Rejects extra keys, non-boolean tuple values, negative gain, or invalid enums.
    for (const bad of [
      { ...prov0, extra: 1 },
      { ...prov0, root_axis_support: [true, false] },
      { ...prov0, pinch_intent_active: [1, 0] },
      { ...prov0, source_jaw_gain_rad: -0.25 },
      { ...prov0, stream_kind: "bogus" },
      { ...prov0, thumb_index_relation: ["contact", "bogus"] },
    ]) {
      expect(() => decodeNegotiatedMotionControl(JSON.stringify(bad))).toThrow();
    }

    // Immutable revision registry preserves historical revision 0 alongside revision 1 and rejects conflicts.
    const registry = new MotionRevisionRegistry();
    const start = decodeNegotiatedMotionControl(JSON.stringify(controls[0]));
    const loci0 = decodeNegotiatedMotionControl(JSON.stringify({ ...controls[1], metadata_revision: 0 }));
    const loci1 = decodeNegotiatedMotionControl(JSON.stringify({ ...controls[2], metadata_revision: 1 }));
    const prov1: ProvenanceMessage = {
      ...prov0,
      metadata_revision: 1,
      stream_kind: "diagnostic_sample",
      sample_fallback: true,
      pinch_intent_active: [true, true],
      thumb_index_relation: ["contact", "contact"],
    };
    registry.record(start);
    registry.record(loci0);
    registry.record(prov0);
    registry.record(loci1);
    registry.record(prov1);
    // Idempotent replay passes.
    registry.record(prov0);
    expect(registry.getProvenance(controls[0].stream_id, 0)?.sample_fallback).toBe(false);
    expect(registry.getProvenance(controls[0].stream_id, 1)?.sample_fallback).toBe(true);
    expect(registry.getLoci(controls[0].stream_id, 0)).toEqual(loci0);
    expect(registry.getLoci(controls[0].stream_id, 1)).toEqual(loci1);
    // Conflicting replay fails closed.
    expect(() => registry.record({ ...prov0, sample_fallback: true })).toThrow();

    // All valid golden OD3M chunks remain 100% byte-identical.
    for (const name of validNames) {
      const raw = read(name + ".od3m");
      expect(encodeMotionChunk(decodeMotionChunk(raw))).toEqual(raw);
    }
  });
});
