import { useEffect, useRef, useState } from "react";
import {
  SignAvatarRenderer,
  SPEEDS,
  recordCanvasToVideoBlob,
  shareOrDownload,
  durationMs,
  type PlaybackSpeed,
} from "@opendeaf/avatar";
import type { CanonicalPoseClip } from "@opendeaf/pose";
export interface PlayerStep {
  gloss: string;
  source: "personal" | "starter" | "synthetic" | "unmapped";
}
export function AvatarPlayer({
  clip,
  sequence,
  title = "Sign playback",
  badge,
  steps,
  auto = false,
  compact = false,
}: {
  clip: CanonicalPoseClip;
  sequence?: CanonicalPoseClip[];
  title?: string;
  badge?: string;
  steps?: PlayerStep[];
  auto?: boolean;
  compact?: boolean;
}) {
  const ref = useRef<HTMLCanvasElement>(null),
    engine = useRef<SignAvatarRenderer | null>(null),
    record = useRef<AbortController | null>(null),
    vrmSelection = useRef(0);
  const [time, setTime] = useState(0),
    [playing, setPlaying] = useState(false),
    [speed, setSpeed] = useState<PlaybackSpeed>(1);
  const [angled, setAngled] = useState(false),
    [error, setError] = useState(""),
    [ready, setReady] = useState(false),
    [vrmEnabled, setVrmEnabled] = useState(true);
  const [encoding, setEncoding] = useState(false),
    [exported, setExported] = useState<Blob | null>(null);
  useEffect(() => {
    try {
      const r = new SignAvatarRenderer(ref.current!);
      engine.current = r;
      setReady(true);
      r.onFrame = (ms, p) => {
        setTime(ms);
        setPlaying(p);
      };
      const selection = ++vrmSelection.current;
      void r.loadVRMFromURL("/avatars/OpenDeafHuman.vrm").catch(() => {
        if (selection === vrmSelection.current && engine.current === r) {
          setVrmEnabled(false);
        }
      });
      return () => {
        record.current?.abort();
        r.dispose();
        engine.current = null;
      };
    } catch {
      setError("3D playback requires WebGL. The written caption is available.");
    }
  }, []);
  useEffect(() => {
    record.current?.abort();
    setEncoding(false);
    setExported(null);
    if (engine.current) {
      engine.current.setSequence(sequence ?? [clip]);
      if (auto && !matchMedia("(prefers-reduced-motion: reduce)").matches)
        engine.current.play();
    }
  }, [clip, sequence, auto]);
  async function exportVideo() {
    const r = engine.current;
    if (!r) return;
    const controller = new AbortController();
    record.current = controller;
    setEncoding(true);
    setError("");
    try {
      const blob = await recordCanvasToVideoBlob(
        ref.current!,
        r.duration / r.speed,
        () => {
          r.pause();
          r.scrub(0);
          r.play();
        },
        controller.signal,
      );
      if (!controller.signal.aborted) setExported(blob);
    } catch (e) {
      if (!controller.signal.aborted)
        setError(e instanceof Error ? e.message : "Video export failed.");
    } finally {
      if (!controller.signal.aborted) setEncoding(false);
    }
  }
  const clips = sequence && sequence.length > 0 ? sequence : [clip];
  let activeClipIndex = 0;
  {
    let acc = 0;
    for (let i = 0; i < clips.length; i++) {
      const d = durationMs(clips[i]);
      if (time < acc + d || i === clips.length - 1) {
        activeClipIndex = i;
        break;
      }
      acc += d;
    }
  }
  const stageBadge =
    badge ??
    (clip.provenance.source === "synthetic"
      ? "Synthetic demo"
      : "Personal recording");
  return (
    <div className="player">
      <div className="stage">
        <canvas aria-label={title} ref={ref} />
        <span className="stage-label">{stageBadge}</span>
      </div>
      {steps && steps.length > 0 && (
        <div className="gloss-strip" aria-label="Gloss sequence">
          {(() => {
            let clipCursor = 0;
            return steps.map((step, i) => {
              const isMapped = step.source !== "unmapped";
              const idx = isMapped ? clipCursor++ : -1;
              const isActive = isMapped && idx === activeClipIndex;
              return (
                <span
                  key={`${step.gloss}-${i}`}
                  className={
                    "gloss-pill " +
                    step.source +
                    (isActive ? " active" : "")
                  }
                >
                  {step.gloss}
                </span>
              );
            });
          })()}
        </div>
      )}
      <div className="controls">
        <button
          disabled={!ready || encoding}
          onClick={() =>
            playing ? engine.current?.pause() : engine.current?.play()
          }
        >
          {playing ? "Pause" : "Play"}
        </button>
        <button
          disabled={!ready || encoding}
          onClick={() => {
            const r = engine.current;
            r?.scrub(0);
            r?.play();
          }}
        >
          Replay
        </button>
        <label>
          Speed{" "}
          <select
            aria-label={title + " speed"}
            disabled={encoding}
            value={speed}
            onChange={(e) => {
              const s = Number(e.target.value) as PlaybackSpeed;
              setSpeed(s);
              if (engine.current) engine.current.speed = s;
              setExported(null);
            }}
          >
            {SPEEDS.map((s) => (
              <option key={s} value={s}>
                {s}×
              </option>
            ))}
          </select>
        </label>
        <button
          disabled={!ready || encoding}
          aria-pressed={angled}
          onClick={() => {
            engine.current?.setAngle(!angled);
            setAngled(!angled);
            setExported(null);
          }}
        >
          15° view
        </button>
      </div>
      <input
        className="scrub"
        aria-label={title + " timeline"}
        type="range"
        min={0}
        max={
          sequence
            ? sequence.reduce((t, c) => t + durationMs(c), 0)
            : durationMs(clip)
        }
        step="any"
        value={time}
        disabled={!ready || encoding}
        onChange={(e) => {
          engine.current?.pause();
          engine.current?.scrub(Number(e.target.value));
        }}
      />
      {!compact && (
        <div className="actions">
          <button
            disabled={!ready || encoding}
            onClick={() =>
              exported
                ? void shareOrDownload(
                    exported,
                    "opendeaf-sign." +
                      (exported.type.includes("mp4") ? "mp4" : "webm"),
                    title,
                  )
                : void exportVideo()
            }
          >
            {encoding
              ? "Recording playback…"
              : exported
                ? "Share / download video"
                : "Prepare video to share"}
          </button>
          <button
            disabled={!ready || encoding}
            aria-pressed={vrmEnabled}
            onClick={() => {
              const r = engine.current;
              if (!r) return;
              const selection = ++vrmSelection.current;
              if (vrmEnabled) {
                r.clearVRM();
                setVrmEnabled(false);
                setExported(null);
              } else {
                setVrmEnabled(true);
                void r.loadVRMFromURL("/avatars/OpenDeafHuman.vrm").catch(() => {
                  if (selection === vrmSelection.current && engine.current === r) {
                    setVrmEnabled(false);
                  }
                });
                setExported(null);
              }
            }}
          >
            {vrmEnabled ? "Human VRM" : "3D Rig"}
          </button>
          <label className="file">
            Load .vrm
            <input
              type="file"
              accept=".vrm"
              disabled={!ready || encoding}
              onChange={async (e) => {
                const f = e.target.files?.[0];
                e.target.value = "";
                const renderer = engine.current;
                if (!f || !renderer) return;
                const selection = ++vrmSelection.current;
                const current = () =>
                  selection === vrmSelection.current && engine.current === renderer;
                try {
                  await renderer.loadVRM(f);
                  if (current()) {
                    setVrmEnabled(true);
                    setError("");
                    setExported(null);
                  }
                } catch {
                  if (current()) setError("Could not load this VRM model.");
                }
              }}
            />
          </label>
        </div>
      )}
      {error && (
        <p className="status" role="status">
          {error}
        </p>
      )}
    </div>
  );
}
