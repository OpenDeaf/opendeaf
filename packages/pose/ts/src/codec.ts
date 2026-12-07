import {
  SCHEMA_VERSION,
  TOTAL_FRAME_DIM,
  type CanonicalPoseClip,
  type CanonicalPoseFrame,
} from "./schema.js";

const MAGIC = 0x4f445031; // "ODP1"
const PREAMBLE_BYTES = 8;
const BYTES_PER_FRAME = TOTAL_FRAME_DIM * 4;

/**
 * Compact binary `.odpose` codec:
 *   Header: [magic: u32][headerJsonLen: u32][headerJsonUtf8][0..3 zero pad bytes]
 *   Payload: little-endian binary32 floats of shape [numFrames, TOTAL_FRAME_DIM]
 *
 * Keeps raw pose streams ~34 KB/sec in float32 (or ~17 KB/sec when gzipped/float16).
 */
export function encodeOdPoseBinary(clip: CanonicalPoseClip): Uint8Array {
  const numFrames = clip.frames.length;
  for (let i = 0; i < numFrames; i++) {
    if (clip.frames[i].features.length !== TOTAL_FRAME_DIM) {
      throw new RangeError(
        `Frame ${i} has ${clip.frames[i].features.length} features; expected ${TOTAL_FRAME_DIM}`,
      );
    }
  }
  const metadata = {
    schemaVersion: clip.schemaVersion,
    clipId: clip.clipId,
    fps: clip.fps,
    signLanguage: clip.signLanguage,
    spokenLanguage: clip.spokenLanguage,
    writtenScript: clip.writtenScript,
    handedness: clip.handedness,
    normalization: clip.normalization,
    provenance: clip.provenance,
    frameMeta: clip.frames.map((f) => ({
      frameIndex: f.frameIndex,
      timestampMs: f.timestampMs,
      confidence: f.confidence,
      masks: f.masks,
    })),
  };

  const headerBytes = new TextEncoder().encode(JSON.stringify(metadata));
  const padBytes = (4 - (headerBytes.byteLength % 4)) % 4;
  const paddedHeaderLen = headerBytes.byteLength + padBytes;
  const payloadBytes = numFrames * BYTES_PER_FRAME;
  const totalBytes = PREAMBLE_BYTES + paddedHeaderLen + payloadBytes;

  const buffer = new ArrayBuffer(totalBytes);
  const view = new DataView(buffer);
  view.setUint32(0, MAGIC, true);
  view.setUint32(4, headerBytes.byteLength, true);

  const u8 = new Uint8Array(buffer);
  u8.set(headerBytes, PREAMBLE_BYTES);

  const payloadOffset = PREAMBLE_BYTES + paddedHeaderLen;
  for (let i = 0; i < numFrames; i++) {
    const features = clip.frames[i].features;
    const frameBase = payloadOffset + i * BYTES_PER_FRAME;
    for (let j = 0; j < TOTAL_FRAME_DIM; j++) {
      view.setFloat32(frameBase + j * 4, features[j], true);
    }
  }
  return u8;
}

export function decodeOdPoseBinary(bytes: Uint8Array): CanonicalPoseClip {
  if (bytes.byteLength < PREAMBLE_BYTES) {
    throw new RangeError(`Truncated .odpose preamble: ${bytes.byteLength} < ${PREAMBLE_BYTES} bytes`);
  }
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const magic = view.getUint32(0, true);
  if (magic !== MAGIC) {
    throw new Error(`Invalid .odpose magic header: 0x${magic.toString(16)}`);
  }

  const headerLen = view.getUint32(4, true);
  const remainingAfterPreamble = bytes.byteLength - PREAMBLE_BYTES;
  if (headerLen === 0 || headerLen > remainingAfterPreamble) {
    throw new RangeError(`Invalid .odpose header length: ${headerLen} exceeds ${remainingAfterPreamble} remaining bytes`);
  }
  const padBytes = (4 - (headerLen % 4)) % 4;
  if (padBytes > remainingAfterPreamble - headerLen) {
    throw new RangeError(`Truncated .odpose padded header: requires ${headerLen + padBytes} bytes`);
  }
  const paddedHeaderLen = headerLen + padBytes;
  const headerJson = new TextDecoder("utf-8", { fatal: true }).decode(
    bytes.subarray(PREAMBLE_BYTES, PREAMBLE_BYTES + headerLen),
  );
  const meta: unknown = JSON.parse(headerJson);
  if (typeof meta !== "object" || meta === null || Array.isArray(meta)) {
    throw new Error("Invalid .odpose metadata object");
  }
  const record = meta as Record<string, unknown>;
  if (record.schemaVersion !== SCHEMA_VERSION) {
    throw new Error(`Unsupported pose schema version: ${String(record.schemaVersion)}`);
  }
  if (!Array.isArray(record.frameMeta)) {
    throw new Error("Invalid .odpose frameMeta array");
  }

  const numFrames = record.frameMeta.length;
  const payloadOffset = PREAMBLE_BYTES + paddedHeaderLen;
  const availablePayloadBytes = bytes.byteLength - payloadOffset;
  // Guard integer overflow before multiplying numFrames * BYTES_PER_FRAME.
  const maxFramesInView = Math.floor(availablePayloadBytes / BYTES_PER_FRAME);
  if (!Number.isSafeInteger(numFrames) || numFrames < 0 || numFrames > maxFramesInView) {
    throw new RangeError(
      `Truncated .odpose payload: frameMeta declares ${numFrames} frames, view holds at most ${maxFramesInView}`,
    );
  }
  const expectedPayloadBytes = numFrames * BYTES_PER_FRAME;
  if (availablePayloadBytes !== expectedPayloadBytes) {
    throw new RangeError(
      `Invalid .odpose payload length: expected ${expectedPayloadBytes} bytes, found ${availablePayloadBytes}`,
    );
  }

  const frames: CanonicalPoseFrame[] = record.frameMeta.map(
    (
      fm: {
        frameIndex: number;
        timestampMs: number;
        confidence: CanonicalPoseFrame["confidence"];
        masks: CanonicalPoseFrame["masks"];
      },
      i: number,
    ) => {
      const frameBase = payloadOffset + i * BYTES_PER_FRAME;
      const features = new Array<number>(TOTAL_FRAME_DIM);
      for (let j = 0; j < TOTAL_FRAME_DIM; j++) {
        features[j] = view.getFloat32(frameBase + j * 4, true);
      }
      return {
        frameIndex: fm.frameIndex,
        timestampMs: fm.timestampMs,
        features,
        confidence: fm.confidence,
        masks: fm.masks,
      };
    },
  );

  return {
    schemaVersion: record.schemaVersion as typeof SCHEMA_VERSION,
    clipId: record.clipId as string,
    fps: record.fps as number,
    signLanguage: record.signLanguage as CanonicalPoseClip["signLanguage"],
    spokenLanguage: record.spokenLanguage as CanonicalPoseClip["spokenLanguage"],
    writtenScript: record.writtenScript as CanonicalPoseClip["writtenScript"],
    handedness: record.handedness as CanonicalPoseClip["handedness"],
    normalization: record.normalization as CanonicalPoseClip["normalization"],
    provenance: record.provenance as CanonicalPoseClip["provenance"],
    frames,
  };
}
