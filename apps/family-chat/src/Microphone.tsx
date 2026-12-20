import { useEffect, useRef, useState } from "react";
import { locale, type Spoken } from "./domain";

interface Recognition {
  lang: string;
  continuous: boolean;
  interimResults: boolean;
  onstart: (() => void) | null;
  onresult:
    | ((event: { results: ArrayLike<{ 0: { transcript: string } }> }) => void)
    | null;
  onerror: ((event: { error: string }) => void) | null;
  onend: (() => void) | null;
  start(): void;
  stop(): void;
  abort(): void;
}
type SpeechWindow = Window & {
  SpeechRecognition?: new () => Recognition;
  webkitSpeechRecognition?: new () => Recognition;
};
type MicPhase = "idle" | "starting" | "recording" | "transcribing";

export function joinSpeechTranscripts(
  transcripts: readonly string[],
  spoken: Spoken,
): string {
  return transcripts
    .map((text) => text.trim())
    .filter(Boolean)
    .join(spoken === "en" ? " " : "");
}

async function wav(blob: Blob) {
  const audio = new AudioContext();
  try {
    const decoded = await audio.decodeAudioData(await blob.arrayBuffer());
    const offline = new OfflineAudioContext(
      1,
      Math.max(1, Math.ceil(decoded.duration * 16000)),
      16000,
    );
    const source = offline.createBufferSource();
    source.buffer = decoded;
    source.connect(offline.destination);
    source.start();
    const samples = (await offline.startRendering()).getChannelData(0);
    const bytes = new ArrayBuffer(44 + samples.length * 2),
      view = new DataView(bytes);
    const chars = (pos: number, str: string) => {
      for (let i = 0; i < str.length; i++)
        view.setUint8(pos + i, str.charCodeAt(i));
    };
    chars(0, "RIFF");
    view.setUint32(4, bytes.byteLength - 8, true);
    chars(8, "WAVEfmt ");
    view.setUint32(16, 16, true);
    view.setUint16(20, 1, true);
    view.setUint16(22, 1, true);
    view.setUint32(24, 16000, true);
    view.setUint32(28, 32000, true);
    view.setUint16(32, 2, true);
    view.setUint16(34, 16, true);
    chars(36, "data");
    view.setUint32(40, samples.length * 2, true);
    samples.forEach((s, i) =>
      view.setInt16(
        44 + i * 2,
        Math.max(-1, Math.min(1, s)) * (s < 0 ? 32768 : 32767),
        true,
      ),
    );
    return new Blob([bytes], { type: "audio/wav" });
  } finally {
    await audio.close();
  }
}
export function Microphone({
  spoken,
  onText,
}: {
  spoken: Spoken;
  onText: (v: string) => void;
}) {
  const [bridge, setBridge] = useState(false),
    [phase, setPhase] = useState<MicPhase>("idle"),
    [note, setNote] = useState("");
  const stop = useRef<(() => void) | null>(null),
    cancel = useRef<(() => void) | null>(null),
    seq = useRef(0);
  useEffect(
    () => () => {
      seq.current++;
      cancel.current?.();
    },
    [],
  );
  async function start() {
    if (phase !== "idle") return;
    const turn = ++seq.current,
      active = () => seq.current === turn;
    setPhase("starting");
    setNote("Starting microphone…");
    const finish = (message: string) => {
      if (active()) {
        seq.current++;
        stop.current = null;
        cancel.current = null;
        setPhase("idle");
        setNote(message);
      }
    };
    const transcribing = (message: string) => {
      setPhase("transcribing");
      setNote(message);
    };
    try {
      if (!bridge) {
        const w = window as SpeechWindow,
          Ctor = w.SpeechRecognition ?? w.webkitSpeechRecognition;
        if (!Ctor)
          throw new Error(
            "Browser speech is unavailable. Type a caption or choose bridge ASR.",
          );
        const rec = new Ctor();
        rec.lang = locale[spoken];
        rec.continuous = true;
        rec.interimResults = true;
        rec.onstart = () => {
          if (!active()) return;
          setPhase("recording");
          setNote("Listening · " + locale[spoken]);
        };
        rec.onresult = (e) => {
          if (active())
            onText(
              joinSpeechTranscripts(
                Array.from(e.results, (r) => r[0].transcript),
                spoken,
              ),
            );
        };
        rec.onerror = (e) => finish("Microphone: " + e.error);
        rec.onend = () => finish("Microphone stopped.");
        cancel.current = () => {
          try {
            rec.abort();
          } catch {
            /* Speech recognition has already ended. */
          }
        };
        stop.current = () => {
          transcribing("Finishing speech recognition…");
          try {
            rec.stop();
          } catch (e) {
            cancel.current?.();
            finish(
              e instanceof Error ? e.message : "Could not stop the microphone.",
            );
          }
        };
        rec.start();
        return;
      }
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      const release = () => stream.getTracks().forEach((t) => t.stop());
      if (!active()) {
        release();
        return;
      }
      let rec: MediaRecorder;
      try {
        rec = new MediaRecorder(stream);
      } catch (e) {
        release();
        throw e;
      }
      const parts: Blob[] = [];
      const controller = new AbortController();
      const end = () => {
        if (!active() || rec.state === "inactive") return;
        transcribing("Transcribing audio on the configured bridge…");
        try {
          rec.stop();
        } catch (e) {
          cancel.current?.();
          finish(
            e instanceof Error ? e.message : "Could not stop the microphone.",
          );
        }
      };
      const timer = setTimeout(end, 30000);
      const releaseRecording = () => {
        clearTimeout(timer);
        release();
      };
      cancel.current = () => {
        controller.abort();
        try {
          if (rec.state !== "inactive") rec.stop();
        } catch {
          /* Release the stream even if the recorder already failed. */
        } finally {
          releaseRecording();
        }
      };
      rec.onerror = () => {
        if (!active()) return;
        cancel.current?.();
        finish("Audio recording failed.");
      };
      rec.ondataavailable = (e) => {
        if (e.data.size) parts.push(e.data);
      };
      rec.onstop = async () => {
        releaseRecording();
        if (!active()) return;
        transcribing("Transcribing audio on the configured bridge…");
        try {
          const form = new FormData();
          form.set(
            "file",
            await wav(new Blob(parts, { type: rec.mimeType })),
            "turn.wav",
          );
          form.set("language", spoken);
          const r = await fetch("/api/asr", {
            method: "POST",
            body: form,
            signal: controller.signal,
          });
          if (!r.ok) throw new Error("The ASR bridge is unavailable.");
          const result = await r.json();
          if (active() && result.text) onText(result.text);
          finish(
            result.message ||
              (result.text ? "Transcript ready." : "No speech detected."),
          );
        } catch (e) {
          finish(e instanceof Error ? e.message : "Audio recognition failed.");
        }
      };
      stop.current = end;
      rec.start();
      setPhase("recording");
      setNote("Recording for bridge ASR · up to 30 seconds.");
    } catch (e) {
      cancel.current?.();
      finish(e instanceof Error ? e.message : "Microphone unavailable.");
    }
  }
  return (
    <div>
      <div className="actions">
        <button
          disabled={phase === "starting" || phase === "transcribing"}
          onClick={() =>
            phase === "recording" ? stop.current?.() : void start()
          }
        >
          {phase === "recording" ? "Stop microphone" : "Use microphone"}
        </button>
        <label className="check">
          <input
            type="checkbox"
            checked={bridge}
            disabled={phase !== "idle"}
            onChange={(e) => setBridge(e.target.checked)}
          />{" "}
          Bridge ASR
        </label>
      </div>
      {!bridge && (
        <p className="muted">Browser speech recognition may send audio to your browser’s speech service.</p>
      )}
      {note && (
        <p role="status" className="status">
          {note}
        </p>
      )}
    </div>
  );
}
