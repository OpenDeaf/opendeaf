import { useEffect, useRef, useState } from "react";
import { type CanonicalPoseClip, type RawHolisticFrame } from "@opendeaf/pose";
import { cameraClip, createTracker, rawFrame } from "./capture";
import type { HolisticLandmarker } from "@mediapipe/tasks-vision";

export interface Capture {
  clip: CanonicalPoseClip | null;
  original: Blob | null;
}
interface Props {
  sign: string;
  onTurn: (turn: Capture) => void;
  onLive?: (clip: CanonicalPoseClip, count: number) => void;
  onStart?: () => void;
  disabled?: boolean;
}

export function CameraTurn({ sign, onTurn, onLive, onStart, disabled }: Props) {
  const video = useRef<HTMLVideoElement>(null),
    stopRef = useRef<(() => void) | null>(null),
    lifetime = useRef(0);
  const [phase, setPhase] = useState<"idle" | "starting" | "recording">("idle"),
    [note, setNote] = useState("");
  const [guide, setGuide] = useState(false);
  const live = useRef(onLive);
  live.current = onLive;
  useEffect(
    () => () => {
      lifetime.current++;
      stopRef.current?.();
    },
    [sign],
  );
  async function start() {
    if (stopRef.current || phase !== "idle") return;
    const token = ++lifetime.current,
      active = () => token === lifetime.current;
    let stream: MediaStream | undefined,
      tracker: HolisticLandmarker | undefined,
      rec: MediaRecorder | undefined;
    let request = 0,
      timer: ReturnType<typeof setTimeout> | undefined,
      stopped = false,
      tracking = false,
      interrupted = false;
    const raw: RawHolisticFrame[] = [],
      detectedTimestamps: number[] = [],
      chunks: Blob[] = [];
    function deliver() {
      if (!active()) return;
      const continuous = detectedTimestamps.every(
        (ts, i) => i === 0 || ts - detectedTimestamps[i - 1] <= 600,
      );
      const observedHandFrames = raw.filter((frame) =>
        Boolean(frame.leftHand || frame.rightHand),
      ).length;
      const candidate =
        detectedTimestamps.length >= 4 &&
        observedHandFrames >= 4 &&
        !interrupted &&
        continuous
          ? cameraClip(raw, sign)
          : null;
      const clip =
        candidate &&
        candidate.frames.filter(
          (frame) => frame.masks.hasLeftHand || frame.masks.hasRightHand,
        ).length >= 4
          ? candidate
          : null;
      onTurn({
        clip,
        original: chunks.length
          ? new Blob(chunks, { type: rec?.mimeType })
          : null,
      });
      setPhase("idle");
      setGuide(false);
      setNote(
        clip
          ? "Turn captured."
          : "No usable pose captured. Try the simulator or share the original recording.",
      );
    }
    function stop() {
      if (stopped) return;
      stopped = true;
      cancelAnimationFrame(request);
      clearTimeout(timer);
      try {
        tracker?.close();
        if (rec && rec.state !== "inactive") {
          rec.onstop = deliver;
          try {
            rec.stop();
            return;
          } catch {
            rec.onstop = null;
          }
        }
      } finally {
        stream?.getTracks().forEach((t) => t.stop());
        if (video.current) video.current.srcObject = null;
        stopRef.current = null;
      }
      if (tracking) deliver();
      else if (active()) {
        setPhase("idle");
        setGuide(false);
        setNote("Camera stopped.");
      }
    }
    stopRef.current = stop;
    setPhase("starting");
    setNote("Opening camera…");
    onStart?.();
    try {
      stream = await navigator.mediaDevices.getUserMedia({
        video: {
          facingMode: "user",
          frameRate: { ideal: 60 },
          width: { ideal: 960 },
          height: { ideal: 720 },
        },
        audio: false,
      });
      if (stopped || !active()) {
        stream.getTracks().forEach((t) => t.stop());
        return;
      }
      const el = video.current!;
      el.srcObject = stream;
      await el.play();
      if (stopped || !active()) return;
      setGuide(true);
      setNote("Loading the on-device pose tracker…");
      let warning = "";
      try {
        tracker = await createTracker();
      } catch {
        warning =
          "Pose tracker unavailable. Recording the original video only.";
      }
      if (stopped || !active()) {
        tracker?.close();
        return;
      }
      if (typeof MediaRecorder !== "undefined") {
        try {
          rec = new MediaRecorder(stream);
          rec.ondataavailable = (e) => {
            if (e.data.size) chunks.push(e.data);
          };
          rec.start();
        } catch {
          rec = undefined;
        }
      }
      if (!tracker && !rec)
        throw new Error("Camera recording and pose tracking are unavailable.");
      const start = performance.now();
      let lastVideo = -1,
        lastLive = -1000;
      tracking = true;
      setPhase("recording");
      setNote(
        warning ||
          "Recording · " +
            Math.round(
              stream.getVideoTracks()[0].getSettings().frameRate ?? 0,
            ) +
            " fps camera",
      );
      function tick(now: number) {
        if (stopped) return;
        if (tracker && el.readyState >= 2 && lastVideo !== el.currentTime) {
          lastVideo = el.currentTime;
          try {
            const f = rawFrame(
              tracker.detectForVideo(el, now),
              now - start,
              el.videoWidth / el.videoHeight,
            );
            if (f) {
              detectedTimestamps.push(f.timestampMs);
              raw.push(f);
              if (live.current && now - lastLive >= 1000 / 24) {
                lastLive = now;
                live.current(
                  cameraClip(raw.slice(-2), sign),
                  Math.round(((now - start) * 24) / 1000) + 1,
                );
              }
            } else if (raw.length > 0) {
              const prev = raw[raw.length - 1];
              raw.push({
                timestampMs: now - start,
                body: prev.body.map((lm) => ({ ...lm, confidence: 0 })),
                leftHand: null,
                rightHand: null,
                headRot6d: null,
                arkitBlendshapes: null,
                faceRatios: null,
                has3d: prev.has3d,
              });
            }
          } catch {
            interrupted = true;
            tracker.close();
            tracker = undefined;
            setNote(
              "Tracking interrupted. Finish the original recording or retry.",
            );
          }
        }
        request = requestAnimationFrame(tick);
      }
      request = requestAnimationFrame(tick);
      timer = setTimeout(stop, 12000);
    } catch (e) {
      stop();
      if (active()) {
        setPhase("idle");
        setNote(
          e instanceof Error
            ? e.message
            : "Camera unavailable. Use the demo sign simulator.",
        );
      }
    }
  }
  return (
    <div className="capture">
      <div className={"camera-window " + (guide ? "shown" : "")}>
        <video ref={video} muted playsInline />
        <div className="frame-guide" aria-hidden="true" />
      </div>
      <div className="actions">
        <button
          type="button"
          className="primary"
          disabled={disabled && phase === "idle"}
          onClick={phase === "idle" ? start : () => stopRef.current?.()}
        >
          {phase === "idle"
            ? "Start camera turn"
            : phase === "starting"
              ? "Cancel camera"
              : "Stop camera turn"}
        </button>
      </div>
      <p className="status" role="status">
        {note}
      </p>
    </div>
  );
}
