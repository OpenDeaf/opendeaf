import {
  SCHEMA_VERSION,
  TOTAL_FRAME_DIM,
  type CanonicalPoseClip,
  type CanonicalPoseFrame,
} from "./schema.js";

const MAGIC = 0x4f535031; // "OSP1"

/**
 * Compact binary `.ospose` codec:
 *   Header: [magic: u32][headerJsonLen: u32][headerJsonUtf8]
 *   Payload: Float32Array of shape [numFrames, TOTAL_FRAME_DIM]
 *
 * Keeps raw pose streams ~34 KB/sec in float32 (or ~17 KB/sec when gzipped/float16).
 */
export function encodeOsPoseBinary(clip: CanonicalPoseClip): Uint8Array {
  const numFrames = clip.frames.length;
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
  const paddedHeaderLen = Math.ceil(headerBytes.byteLength / 4) * 4;
  const payloadBytes = numFrames * TOTAL_FRAME_DIM * 4;
  const totalBytes = 8 + paddedHeaderLen + payloadBytes;

  const buffer = new ArrayBuffer(totalBytes);
  const view = new DataView(buffer);
  view.setUint32(0, MAGIC, true);
  view.setUint32(4, headerBytes.byteLength, true);

  const u8 = new Uint8Array(buffer);
  u8.set(headerBytes, 8);

  const floatView = new Float32Array(buffer, 8 + paddedHeaderLen, numFrames * TOTAL_FRAME_DIM);
  for (let i = 0; i < numFrames; i++) {
    floatView.set(clip.frames[i].features, i * TOTAL_FRAME_DIM);
  }
  return u8;
}

export function decodeOsPoseBinary(bytes: Uint8Array): CanonicalPoseClip {
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const magic = view.getUint32(0, true);
  if (magic !== MAGIC) {
    throw new Error(`Invalid .ospose magic header: 0x${magic.toString(16)}`);
  }
  const headerLen = view.getUint32(4, true);
  const paddedHeaderLen = Math.ceil(headerLen / 4) * 4;
  const headerJson = new TextDecoder().decode(bytes.subarray(8, 8 + headerLen));
  const meta = JSON.parse(headerJson);

  if (meta.schemaVersion !== SCHEMA_VERSION) {
    throw new Error(`Unsupported pose schema version: ${meta.schemaVersion}`);
  }

  const numFrames: number = meta.frameMeta.length;
  const floatOffset = bytes.byteOffset + 8 + paddedHeaderLen;
  const floatView = new Float32Array(bytes.buffer, floatOffset, numFrames * TOTAL_FRAME_DIM);

  const frames: CanonicalPoseFrame[] = meta.frameMeta.map(
    (
      fm: {
        frameIndex: number;
        timestampMs: number;
        confidence: CanonicalPoseFrame["confidence"];
        masks: CanonicalPoseFrame["masks"];
      },
      i: number,
    ) => {
      const start = i * TOTAL_FRAME_DIM;
      return {
        frameIndex: fm.frameIndex,
        timestampMs: fm.timestampMs,
        features: Array.from(floatView.subarray(start, start + TOTAL_FRAME_DIM)),
        confidence: fm.confidence,
        masks: fm.masks,
      };
    },
  );

  return {
    schemaVersion: meta.schemaVersion,
    clipId: meta.clipId,
    fps: meta.fps,
    signLanguage: meta.signLanguage,
    spokenLanguage: meta.spokenLanguage,
    writtenScript: meta.writtenScript,
    handedness: meta.handedness,
    normalization: meta.normalization,
    provenance: meta.provenance,
    frames,
  };
}
