import { useRef, useState, type FormEvent } from "react";
import type { CanonicalPoseClip } from "@opendeaf/pose";
import {
  PhraseBank,
  findMatchingLabelEntry,
  starterPhrases,
  type PhraseEntry,
} from "@opendeaf/phrase-match";
import { downloadBlob, interpolatePose } from "@opendeaf/avatar";
import { CameraTurn } from "./CameraTurn";
import { AvatarPlayer } from "./AvatarPlayer";
import { highStakes, meaning, type Script } from "./domain";

type PhraseLabels = Pick<PhraseEntry, "meaningYue" | "meaningZh" | "meaningEn">;

export function prepareStudioEnrollment(
  bank: PhraseBank,
  signLanguage: string,
  labels: PhraseLabels,
  clips: CanonicalPoseClip[],
  targetId?: string,
) {
  const entries = bank.list();
  const existing = targetId
    ? entries.find((entry) => entry.id === targetId)
    : findMatchingLabelEntry(entries, signLanguage, labels);
  if (targetId && !existing) throw new Error("This phrase is no longer saved.");

  const next = new PhraseBank(entries);
  if (existing) {
    next.upsert({ ...existing, clips: [...existing.clips, ...clips] });
  } else {
    const { meaningYue, meaningZh, meaningEn } = labels;
    next.upsert({
      id: crypto.randomUUID(),
      signLanguage,
      ...labels,
      glossHint: meaningYue || meaningZh || meaningEn,
      clips,
      createdAt: new Date().toISOString(),
      isHighStakes: [meaningYue, meaningZh, meaningEn].some(highStakes),
    });
  }
  return { next, appended: !!existing };
}

export function createDemoRepetition(
  source: CanonicalPoseClip,
  signLanguage: string,
  clipId: string,
  timingShiftInFrames: number,
): CanonicalPoseClip {
  const last = source.frames.length - 1;
  const frames = source.frames.map((frame, i) => {
    if (i === 0 || i === last) return frame;
    const shift = timingShiftInFrames * Math.sin((Math.PI * i) / last);
    const sample = interpolatePose(source, ((i + shift) * 1000) / source.fps)!;
    return { ...sample, frameIndex: i, timestampMs: frame.timestampMs };
  });
  return { ...source, signLanguage, clipId, frames };
}

interface Props {
  sign: string;
  script: Script;
  bank: PhraseBank;
  save: (next: PhraseBank) => Promise<void>;
  available: boolean;
}
export function Studio({ sign, script, bank, save, available }: Props) {
  const [clips, setClips] = useState<CanonicalPoseClip[]>([]),
    [demo, setDemo] = useState(starterPhrases[0].id);
  const [labels, setLabels] = useState(["", "", ""]),
    [note, setNote] = useState(""),
    [busy, setBusy] = useState(false);
  const [appendId, setAppendId] = useState<string | null>(null);
  const [inspect, setInspect] = useState<CanonicalPoseClip | null>(null);
  const editorHeading = useRef<HTMLHeadingElement>(null);
  const entries = bank.list();
  const appendTo = entries.find((p) => p.id === appendId);
  const captureSign = appendTo?.signLanguage ?? sign;
  const draftLabels = {
    meaningYue: labels[0].trim(),
    meaningZh: labels[1].trim(),
    meaningEn: labels[2].trim(),
  };
  const existing = appendTo ?? findMatchingLabelEntry(entries, sign, draftLabels);
  const hasLabels = Object.values(draftLabels).some(Boolean);
  const add = (clip: CanonicalPoseClip) =>
    setClips((prev) => (prev.length < 3 ? [...prev, clip] : prev));
  async function persist(next: PhraseBank, message: string) {
    setBusy(true);
    try {
      await save(next);
      setNote(message);
      return true;
    } catch (e) {
      setNote(
        e instanceof Error ? e.message : "Could not save the phrase bank.",
      );
      return false;
    } finally {
      setBusy(false);
    }
  }
  async function enroll(e: FormEvent) {
    e.preventDefault();
    if (!available || busy || !clips.length || (!appendTo && !hasLabels)) return;
    try {
      const { next, appended } = prepareStudioEnrollment(
        bank,
        captureSign,
        draftLabels,
        clips,
        appendId ?? undefined,
      );
      const message = appended
        ? "Repetitions added to the saved phrase."
        : "Phrase saved on this device.";
      if (await persist(next, message)) {
        setClips([]);
        if (!appendTo) setLabels(["", "", ""]);
        setAppendId(null);
      }
    } catch (e) {
      setNote(e instanceof Error ? e.message : "Could not prepare the phrase.");
    }
  }
  async function importBank(file: File) {
    try {
      if (file.size > 100 * 1024 * 1024)
        throw new Error("Choose a backup under 100 MB.");
      const imported = PhraseBank.importJSON(await file.text()),
        next = new PhraseBank(bank.list());
      for (const p of imported.list()) {
        if (starterPhrases.some((s) => s.id === p.id))
          throw new Error("A phrase uses a reserved demo ID.");
        const old = next.list().find((s) => s.id === p.id);
        if (old && JSON.stringify(old) !== JSON.stringify(p))
          throw new Error(
            "A saved phrase has the same ID and different content. Import cancelled.",
          );
        next.upsert(p);
      }
      await persist(next, "Backup imported.");
    } catch (e) {
      setNote(e instanceof Error ? e.message : "Invalid backup.");
    }
  }
  return (
    <>
      <div className="intro">
        <h1>Calibration studio</h1>
        <p>Your private phrase bank</p>
      </div>
      <div className="privacy">Stored 100% locally on this device.</div>
      <div className="grid">
        <section className="card">
          <h2 ref={editorHeading} tabIndex={-1}>
            {appendTo
              ? `Add repetitions to ${meaning(appendTo, script)}`
              : "Record a phrase"}
          </h2>
          {appendTo && (
            <button
              type="button"
              disabled={busy || clips.length > 0}
              onClick={() => setAppendId(null)}
            >
              Cancel append
            </button>
          )}
          <p>
            Frame your head, chest and both hands. A dark matte long-sleeve
            shirt helps your fingers stand out. Aim for 60 fps.
          </p>
          <CameraTurn
            key={appendId ?? sign}
            sign={captureSign}
            disabled={clips.length >= 3 || busy}
            onTurn={(t) =>
              t.clip
                ? add(t.clip)
                : setNote(
                    "No tracked pose to enroll. Try again or add a demo repetition.",
                  )
            }
          />
          <div className="actions">
            <select
              aria-label="Demo motion"
              value={demo}
              onChange={(e) => setDemo(e.target.value)}
            >
              {starterPhrases.map((p) => (
                <option key={p.id} value={p.id}>
                  {meaning(p, script)}
                </option>
              ))}
            </select>
            <button
              disabled={clips.length >= 3 || busy}
              onClick={() => {
                const source = starterPhrases.find((p) => p.id === demo)!.clips[0];
                add(
                  createDemoRepetition(
                    source,
                    captureSign,
                    crypto.randomUUID(),
                    Math.random() * 1.5 - 0.75,
                  ),
                );
              }}
            >
              Add demo repetition
            </button>
          </div>
          <form onSubmit={enroll}>
            {!appendTo &&
              ["繁體粵文 · Cantonese", "简体中文 · Mandarin", "English"].map((s, i) => (
                <label key={s}>
                  {s}
                  <input
                    value={labels[i]}
                    maxLength={250}
                    disabled={busy}
                    onChange={(e) =>
                      setLabels(
                        labels.map((v, j) => (j === i ? e.target.value : v)),
                      )
                    }
                  />
                </label>
              ))}
            {!appendTo && existing && (
              <p>Repetitions will be added to {meaning(existing, script)}.</p>
            )}
            <button
              className="primary"
              disabled={
                !available ||
                busy ||
                !clips.length ||
                (!appendTo && !hasLabels)
              }
            >
              {existing ? "Save repetitions" : "Save phrase"} · {clips.length}/3 reps
            </button>
          </form>
        </section>
        <section className="card">
          <h2>Compare repetitions</h2>
          {!clips.length && (
            <p>
              Record a turn or add a demo repetition to preview the handshapes
              side by side.
            </p>
          )}
          <div className="rep-grid">
            {clips.map((c, i) => (
              <div key={c.clipId}>
                <h3>Rep {i + 1}</h3>
                <AvatarPlayer compact clip={c} title={"Rep " + (i + 1)} />
                <button
                  disabled={busy}
                  onClick={() => setClips((prev) => prev.filter((v) => v !== c))}
                >
                  Remove rep {i + 1}
                </button>
              </div>
            ))}
          </div>
        </section>
      </div>
      <section className="card">
        <h2>Saved phrases</h2>
        <div className="actions">
          <button
            disabled={!available}
            onClick={() =>
              downloadBlob(
                new Blob([bank.exportJSON()], { type: "application/json" }),
                "opendeaf-phrases.json",
              )
            }
          >
            Export JSON
          </button>
          <label className="file">
            Import JSON
            <input
              type="file"
              accept=".json,application/json"
              disabled={!available || busy}
              onChange={(e) => {
                const f = e.target.files?.[0];
                e.target.value = "";
                if (f) void importBank(f);
              }}
            />
          </label>
        </div>
        {!entries.length && <p>No personal phrases saved yet.</p>}
        {entries.map((p) => (
          <div className="saved" key={p.id}>
            <h3>
              {meaning(p, script)} <small>{p.signLanguage.toUpperCase()}</small>
            </h3>
            <button
              type="button"
              disabled={
                !available || busy || clips.length > 0 || appendId === p.id
              }
              onClick={() => {
                setAppendId(p.id);
                editorHeading.current?.focus();
              }}
            >
              Add repetition to existing phrase
            </button>
            {p.clips.map((c, i) => (
              <div className="actions" key={c.clipId}>
                <button onClick={() => setInspect(c)}>
                  Preview rep {i + 1}
                </button>
                <button
                  disabled={busy || appendId === p.id}
                  onClick={() => {
                    const next = new PhraseBank(bank.list());
                    next.deleteClip(p.id, c.clipId);
                    void persist(next, "Repetition deleted.").then((ok) => {
                      if (ok && inspect === c) setInspect(null);
                    });
                  }}
                >
                  Delete rep {i + 1}
                </button>
              </div>
            ))}
          </div>
        ))}
        {inspect && <AvatarPlayer clip={inspect} compact />}
      </section>
      <p role="status">{note}</p>
    </>
  );
}
