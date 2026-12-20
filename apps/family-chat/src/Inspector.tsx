import { useState } from "react";
import {
  ARKIT_BLENDSHAPE_NAMES,
  encodeOdPoseBinary,
  type CanonicalPoseClip,
} from "@opendeaf/pose";
import { downloadBlob } from "@opendeaf/avatar";
import { starterPhrases } from "@opendeaf/phrase-match";
import { CameraTurn } from "./CameraTurn";
export function Inspector({
  sign,
  last,
  onClip,
}: {
  sign: string;
  last: CanonicalPoseClip;
  onClip: (c: CanonicalPoseClip) => void;
}) {
  const [live, setLive] = useState<{
      clip: CanonicalPoseClip;
      count: number;
    } | null>(null),
    [index, setIndex] = useState(0);
  const clip = live?.clip ?? last,
    frame =
      clip.frames[
        live ? clip.frames.length - 1 : Math.min(index, clip.frames.length - 1)
      ];
  const v = frame.features;
  const metrics = [
    ["Canonical frame rate", clip.fps + " fps"],
    ["Frames", String(live?.count ?? clip.frames.length)],
    ...Object.entries(frame.confidence).map(([s, c]) => [
      s + " confidence",
      Math.round(c * 100) + "%",
    ]),
    [
      "Left thumb–index",
      frame.masks.hasLeftHand
        ? v[144].toFixed(3) + " palm lengths"
        : "Unobserved",
    ],
    [
      "Right thumb–index",
      frame.masks.hasRightHand
        ? v[246].toFixed(3) + " palm lengths"
        : "Unobserved",
    ],
    [
      "Brow raise",
      frame.masks.hasArkitFace
        ? v[294 + ARKIT_BLENDSHAPE_NAMES.indexOf("browInnerUp")].toFixed(2)
        : "Unobserved",
    ],
    [
      "Head yaw",
      Math.round((Math.atan2(-v[284], v[282]) * 180) / Math.PI) + "°",
    ],
    [
      "Headshake motion",
      Math.abs(v[290]) > 0.045 ? "Moving sideways" : "Steady",
    ],
  ];
  function choose(c: CanonicalPoseClip) {
    setIndex(0);
    setLive(null);
    onClip(c);
  }
  return (
    <>
      <div className="intro">
        <h1>Pose inspector</h1>
        <p>opendeaf.pose.v1 · 356 features per frame</p>
      </div>
      <div className="grid">
        <section className="card">
          <h2>Inspect a turn</h2>
          <CameraTurn
            sign={sign}
            onLive={(c, count) => setLive({ clip: c, count })}
            onTurn={(t) => {
              setLive(null);
              if (t.clip) choose(t.clip);
            }}
          />
          <label>
            Demo motion
            <select
              defaultValue=""
              onChange={(e) => {
                const p = starterPhrases.find((p) => p.id === e.target.value);
                if (p) choose(p.clips[0]);
              }}
            >
              <option value="" disabled>
                Choose a motion
              </option>
              {starterPhrases.map((p) => (
                <option key={p.id} value={p.id}>
                  {p.meaningYue} · {p.meaningEn}
                </option>
              ))}
            </select>
          </label>
          <label>
            Frame {frame.frameIndex + 1}
            <input
              type="range"
              disabled={!!live}
              min={0}
              max={clip.frames.length - 1}
              value={frame.frameIndex}
              onChange={(e) => setIndex(Number(e.target.value))}
            />
          </label>
          <button
            disabled={!!live}
            onClick={() =>
              downloadBlob(
                new Blob([new Uint8Array(encodeOdPoseBinary(clip))], {
                  type: "application/octet-stream",
                }),
                clip.clipId + ".odpose",
              )
            }
          >
            Download .odpose
          </button>
        </section>
        <section className="card">
          <h2>{live ? "Live pose" : "Recorded pose"}</h2>
          <dl className="metrics">
            {metrics.map(([key, value]) => (
              <div key={key}>
                <dt>{key}</dt>
                <dd>{value}</dd>
              </div>
            ))}
          </dl>
        </section>
      </div>
    </>
  );
}
