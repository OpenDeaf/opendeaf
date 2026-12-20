import {
  normalizeHolisticFrames,
  type Landmark3D,
  type RawHolisticFrame,
} from "@opendeaf/pose";
import type { PhraseEntry } from "./bank.js";

const labels = [
  ["wave", "你好", "你好", "Hello", "WAVE"],
  ["eat", "食飯", "吃饭", "Let's eat", "EAT"],
  ["water", "飲水", "喝水", "Drink water", "WATER"],
  [
    "downstairs",
    "落樓接你",
    "下楼接你",
    "Meet you downstairs",
    "DOWNSTAIRS MEET",
  ],
  ["again", "講多次", "再说一次", "Say that again", "AGAIN"],
  ["yes", "係", "是", "Yes", "YES"],
  ["no", "唔係", "不是", "No", "NO"],
] as const;
type Motion = (typeof labels)[number][0];
const point = (x: number, y: number, z = 0): Landmark3D => ({
  x,
  y,
  z,
  confidence: 1,
});

function hand(
  wrist: Landmark3D,
  curls: number[],
  tilt: number,
  left = false,
): Landmark3D[] {
  const out = [wrist];
  for (let finger = 0; finger < 5; finger++) {
    const thumb = finger === 0;
    const baseX = thumb ? -0.105 : (finger - 2.5) * 0.057;
    const baseY = thumb ? 0.06 : 0.21 - Math.abs(finger - 2) * 0.018;
    let x = baseX,
      y = baseY,
      z = 0;
    for (let j = 0; j < 4; j++) {
      if (j > 0) {
        const angle = curls[finger] * (0.65 + j * 0.55);
        x += thumb ? -0.037 * Math.cos(angle) : (finger - 2.5) * 0.005;
        y += (thumb ? 0.032 : 0.06) * Math.cos(angle);
        z += 0.055 * Math.sin(angle);
      }
      const dx = (left ? -1 : 1) * x;
      out.push(
        point(
          wrist.x + dx * Math.cos(tilt) - y * Math.sin(tilt),
          wrist.y + dx * Math.sin(tilt) + y * Math.cos(tilt),
          wrist.z + z,
        ),
      );
    }
  }
  return out;
}

export function syntheticFrames(
  motion: Motion,
  count = 36,
): RawHolisticFrame[] {
  return Array.from({ length: count }, (_, i) => {
    const t = i / Math.max(count - 1, 1),
      wave = Math.sin(t * 4 * Math.PI),
      pulse = (1 - Math.cos(t * 2 * Math.PI)) / 2;
    let rw = point(0.63, -0.4, 0.26),
      lw = point(-0.59, -0.55, 0.18);
    let curl = [0.25, 0.25, 0.25, 0.25, 0.25],
      tilt = 0,
      yaw = 0,
      pitch = 0;
    const shapes = new Array<number>(52).fill(0);
    switch (motion) {
      case "wave":
        rw = point(0.8 + 0.14 * wave, 0.43, 0.26);
        tilt = 0.4 * wave;
        curl = [0, 0, 0, 0, 0];
        shapes[43] = shapes[44] = 0.55;
        break;
      case "eat":
        rw = point(0.2 - 0.12 * pulse, -0.23 + 0.56 * pulse, 0.36);
        tilt = 0.9;
        curl = [0.8, 0.85, 0.87, 0.9, 0.92];
        shapes[24] = 0.4 * pulse;
        break;
      case "water":
        rw = point(0.32 - 0.14 * pulse, 0.03 + 0.35 * pulse, 0.35);
        tilt = 0.2 + 0.65 * pulse;
        curl = [0.15, 0.62, 0.64, 0.68, 0.7];
        shapes[37] = 0.7 * pulse;
        break;
      case "downstairs":
        rw = point(0.32, -0.16 - 0.59 * t, 0.3);
        lw = point(-0.5 + 0.36 * t, -0.4, 0.36);
        tilt = 2.9;
        curl = [0.9, 0, 0.3, 1.2, 1.2];
        break;
      case "again":
        rw = point(0.33 - 0.53 * pulse, -0.21 - 0.1 * pulse, 0.4);
        lw = point(-0.2, -0.4, 0.4);
        tilt = 1.1;
        curl = [0.3, 0.32, 0.32, 0.32, 0.32];
        shapes[2] = 0.65;
        break;
      case "yes":
        rw = point(0.38, -0.14 + 0.08 * wave, 0.35);
        tilt = 0.24 * wave;
        curl = [1.05, 1.3, 1.3, 1.3, 1.3];
        pitch = 0.27 * wave;
        break;
      case "no":
        rw = point(0.42 + 0.08 * wave, 0.04, 0.32);
        curl = [0.7, 0.3 * pulse, 0.3 * pulse, 1.3, 1.3];
        yaw = 0.54 * wave;
        shapes[0] = shapes[1] = 0.45;
        break;
    }
    const body = [
      point(0, 0.44, 0.19),
      point(0, 0.13),
      point(-0.075, 0.49, 0.14),
      point(0.075, 0.49, 0.14),
      point(-0.2, 0.45),
      point(0.2, 0.45),
      point(-0.5, 0),
      point(0.5, 0),
      point(-0.63, (lw.y - 0.45) / 2, 0.09),
      point(0.69, (rw.y - 0.44) / 2, 0.12),
      lw,
      rw,
      point(0, -1.22),
    ];
    return {
      timestampMs: (i * 1000) / 24,
      has3d: true,
      body,
      leftHand: hand(lw, [0.2, 0.3, 0.3, 0.3, 0.3], -0.2, true),
      rightHand: hand(rw, curl, tilt),
      arkitBlendshapes: shapes,
      headRot6d: [
        Math.cos(yaw),
        0,
        -Math.sin(yaw),
        Math.sin(yaw) * Math.sin(pitch),
        Math.cos(pitch),
        Math.cos(yaw) * Math.sin(pitch),
      ],
    };
  });
}

// These illustrated family demo motions have multilingual captions. They are not regional sign dictionaries.
export const starterPhrases: PhraseEntry[] = labels.map(
  ([key, meaningYue, meaningZh, meaningEn, glossHint]) => ({
    id: "demo-" + key,
    signLanguage: "family",
    meaningYue,
    meaningZh,
    meaningEn,
    glossHint,
    createdAt: "2026-01-01T00:00:00Z",
    isHighStakes: false,
    clips: [
      normalizeHolisticFrames(syntheticFrames(key), {
        clipId: "demo-" + key + "-1",
        signLanguage: "family",
        provenance: {
          source: "synthetic",
          extractorVersion: "family-demo.1",
          license: "apache-2.0",
          allowPublicTraining: true,
          allowCommercialRedistribution: true,
        },
      }),
    ],
  }),
);
