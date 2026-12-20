import simdLoader from "/opendeaf-vision-runtime/vision_wasm_internal.js?url";
import simdBinary from "/opendeaf-vision-runtime/vision_wasm_internal.wasm?url";
import cpuLoader from "/opendeaf-vision-runtime/vision_wasm_nosimd_internal.js?url";
import cpuBinary from "/opendeaf-vision-runtime/vision_wasm_nosimd_internal.wasm?url";
import {
  ARKIT_BLENDSHAPE_NAMES,
  basisToRot6d,
  computeTorsoBasis,
  normalizeHolisticFrames,
  resampleToCanonicalFps,
  smoothLandmarkSequence,
  type Landmark3D,
  type RawHolisticFrame,
  type Vec3,
} from "@opendeaf/pose";
import type {
  HolisticLandmarkerResult,
  HolisticLandmarker,
  Landmark,
} from "@mediapipe/tasks-vision";

const EPS = 1e-6;
const HAND_DETECTED_CONFIDENCE_FLOOR = 0.9;

function isFiniteLandmark(v?: Landmark | null): v is Landmark {
  return Boolean(
    v &&
      Number.isFinite(v.x) &&
      Number.isFinite(v.y) &&
      Number.isFinite(v.z),
  );
}

function handConfidence(v: Landmark): number {
  const vis = Number.isFinite(v.visibility) ? v.visibility : 0;
  const maybePresence = (v as { presence?: unknown }).presence;
  const pres =
    typeof maybePresence === "number" && Number.isFinite(maybePresence)
      ? maybePresence
      : 0;
  return Math.min(1, Math.max(HAND_DETECTED_CONFIDENCE_FLOOR, vis, pres));
}

function subVec(a: Vec3, b: Vec3): Vec3 {
  return { x: a.x - b.x, y: a.y - b.y, z: a.z - b.z };
}

function dotVec(a: Vec3, b: Vec3): number {
  return a.x * b.x + a.y * b.y + a.z * b.z;
}

function crossVec(a: Vec3, b: Vec3): Vec3 {
  return {
    x: a.y * b.z - a.z * b.y,
    y: a.z * b.x - a.x * b.z,
    z: a.x * b.y - a.y * b.x,
  };
}

function normalizeUnit(v: Vec3): Vec3 | null {
  const len = Math.sqrt(v.x * v.x + v.y * v.y + v.z * v.z);
  if (len < EPS) return null;
  return { x: v.x / len, y: v.y / len, z: v.z / len };
}

export async function createTracker(): Promise<HolisticLandmarker> {
  const { HolisticLandmarker, FilesetResolver } = await import(
    "@mediapipe/tasks-vision"
  );
  const simd = await FilesetResolver.isSimdSupported();
  const files = simd
    ? { wasmLoaderPath: simdLoader, wasmBinaryPath: simdBinary }
    : { wasmLoaderPath: cpuLoader, wasmBinaryPath: cpuBinary };
  return HolisticLandmarker.createFromOptions(files, {
    baseOptions: {
      modelAssetPath:
        import.meta.env.VITE_HOLISTIC_MODEL_URL ||
        "https://storage.googleapis.com/mediapipe-models/holistic_landmarker/holistic_landmarker/float16/1/holistic_landmarker.task",
    },
    runningMode: "VIDEO",
    outputFaceBlendshapes: true,
  });
}
const mid = (a: Landmark3D, b: Landmark3D): Landmark3D => ({
  x: (a.x + b.x) / 2,
  y: (a.y + b.y) / 2,
  z: (a.z + b.z) / 2,
  confidence: Math.min(a.confidence, b.confidence),
});
export function rawFrame(
  result: HolisticLandmarkerResult,
  timestampMs: number,
  aspect: number,
): RawHolisticFrame | null {
  const world = result.poseWorldLandmarks?.[0],
    p = world ?? result.poseLandmarks?.[0];
  if (!p || p.length < 25) return null;
  const safeAspect = Number.isFinite(aspect) && aspect > 0 ? aspect : 1;
  const pt = (v: Landmark, image = false): Landmark3D => ({
    x: -v.x,
    y: -v.y / (image ? safeAspect : 1),
    z: -v.z,
    confidence: Number.isFinite(v.visibility) ? v.visibility : 1,
  });
  const joints = p.map((v) => pt(v, !world));
  const body = [
    joints[0],
    mid(joints[11], joints[12]),
    joints[2],
    joints[5],
    joints[7],
    joints[8],
    joints[11],
    joints[12],
    joints[13],
    joints[14],
    joints[15],
    joints[16],
    mid(joints[23], joints[24]),
  ];
  function hand(
    worldHand: Landmark[][] | undefined,
    imageHand: Landmark[][] | undefined,
    wrist: Landmark3D,
  ) {
    const points = world ? worldHand?.[0] : imageHand?.[0];
    if (!points || points.length !== 21 || !points.every(isFiniteLandmark))
      return null;
    const local = points.map((v) => pt(v, !world)),
      anchor = local[0];
    // Hand world landmarks have their own origin. Put each wrist at the pose wrist.
    // Confidence is sourced from the hand detector itself rather than pose wrist visibility.
    return local.map((v, idx) => ({
      x: v.x - anchor.x + wrist.x,
      y: v.y - anchor.y + wrist.y,
      z: v.z - anchor.z + wrist.z,
      confidence: handConfidence(points[idx]),
    }));
  }
  function headRot6dFromFace(face: Landmark[] | undefined): number[] | null {
    if (!face || face.length <= 263) return null;
    const forehead = face[10],
      chin = face[152],
      rightEye = face[33],
      leftEye = face[263];
    if (
      !isFiniteLandmark(forehead) ||
      !isFiniteLandmark(chin) ||
      !isFiniteLandmark(rightEye) ||
      !isFiniteLandmark(leftEye)
    ) {
      return null;
    }
    const foreheadPt = pt(forehead, true),
      chinPt = pt(chin, true),
      rightEyePt = pt(rightEye, true),
      leftEyePt = pt(leftEye, true);
    const exW = normalizeUnit(subVec(rightEyePt, leftEyePt));
    const upW = subVec(foreheadPt, chinPt);
    if (!exW) return null;
    const ezW = normalizeUnit(crossVec(exW, upW));
    if (!ezW) return null;
    const eyW = normalizeUnit(crossVec(ezW, exW));
    if (!eyW) return null;
    const { basis } = computeTorsoBasis(body, true);
    const project = (v: Vec3): Vec3 => ({
      x: dotVec(basis.ex, v),
      y: dotVec(basis.ey, v),
      z: dotVec(basis.ez, v),
    });
    return basisToRot6d({
      ex: project(exW),
      ey: project(eyW),
      ez: project(ezW),
    });
  }
  const scores = new Map(
    result.faceBlendshapes?.[0]?.categories.map((c) => [
      c.categoryName,
      c.score,
    ]),
  );
  return {
    timestampMs,
    body,
    has3d: true,
    leftHand: hand(
      result.leftHandWorldLandmarks,
      result.leftHandLandmarks,
      body[10],
    ),
    rightHand: hand(
      result.rightHandWorldLandmarks,
      result.rightHandLandmarks,
      body[11],
    ),
    headRot6d: headRot6dFromFace(result.faceLandmarks?.[0]),
    arkitBlendshapes: scores.size
      ? ARKIT_BLENDSHAPE_NAMES.map((k) => scores.get(k) ?? 0)
      : null,
  };
}
export function cameraClip(raw: RawHolisticFrame[], signLanguage: string) {
  return normalizeHolisticFrames(
    resampleToCanonicalFps(smoothLandmarkSequence(raw)),
    {
      clipId: crypto.randomUUID(),
      signLanguage,
      provenance: {
        source: "mediapipe-web",
        extractorVersion: "holistic-0.10.22",
        license: "private-local",
        allowPublicTraining: false,
        allowCommercialRedistribution: false,
      },
    },
  );
}
