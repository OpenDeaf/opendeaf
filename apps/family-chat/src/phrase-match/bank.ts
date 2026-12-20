import {
  CANONICAL_FPS,
  SCHEMA_VERSION,
  TOTAL_FRAME_DIM,
  type CanonicalPoseClip,
} from "@opendeaf/pose";

export interface PhraseEntry {
  id: string;
  signLanguage: string;
  meaningYue: string;
  meaningZh: string;
  meaningEn: string;
  glossHint: string;
  clips: CanonicalPoseClip[];
  createdAt: string;
  isHighStakes: boolean;
}

type PhraseLabels = Pick<PhraseEntry, "meaningYue" | "meaningZh" | "meaningEn">;

export function normalizePhraseLabel(label: string): string {
  return (label ?? "")
    .trim()
    .normalize("NFKC")
    .replace(/[’‘ʼ]/g, "'")
    .toLowerCase()
    .replace(/[\s.!。！]+$/u, "");
}

function labelKeys(labels: Partial<PhraseLabels>): string[] {
  return [labels.meaningYue, labels.meaningZh, labels.meaningEn]
    .map((label) => normalizePhraseLabel(label ?? ""))
    .filter(Boolean);
}

export function findMatchingLabelEntry(
  personal: PhraseEntry[],
  signLanguage: string,
  labels: Partial<PhraseLabels>,
): PhraseEntry | undefined {
  const keys = new Set(labelKeys(labels));
  if (!keys.size) return undefined;
  return personal.find(
    (entry) =>
      entry.signLanguage === signLanguage &&
      labelKeys(entry).some((key) => keys.has(key)),
  );
}

export function mergeWithStarterPhrases(
  personal: PhraseEntry[],
  starters: PhraseEntry[],
): PhraseEntry[] {
  return [
    ...personal,
    ...starters.filter(
      (starter) => !findMatchingLabelEntry(personal, starter.signLanguage, starter),
    ),
  ];
}

const VERSION = "opendeaf.phrases.v1";
const isRecord = (value: unknown): value is Record<string, unknown> =>
  typeof value === "object" && value !== null;
const finite = (value: unknown): value is number =>
  typeof value === "number" && Number.isFinite(value);
const positive = (value: unknown) => finite(value) && value > 0;

function validClip(c: unknown, language: string): boolean {
  if (
    !isRecord(c) ||
    c.schemaVersion !== SCHEMA_VERSION ||
    c.fps !== CANONICAL_FPS ||
    c.signLanguage !== language ||
    typeof c.clipId !== "string" ||
    !c.clipId ||
    !["right", "left", "ambidextrous", "unknown"].includes(String(c.handedness))
  )
    return false;
  const n = c.normalization,
    p = c.provenance;
  if (
    !isRecord(n) ||
    !isRecord(n.origin) ||
    ![n.origin.x, n.origin.y, n.origin.z].every(finite) ||
    ![n.scale, n.leftPalmScale, n.rightPalmScale].every(positive) ||
    !isRecord(p) ||
    ![p.source, p.extractorVersion, p.license].every(
      (v) => typeof v === "string",
    ) ||
    ![p.allowPublicTraining, p.allowCommercialRedistribution].every(
      (v) => typeof v === "boolean",
    )
  )
    return false;
  return (
    Array.isArray(c.frames) &&
    c.frames.length > 0 &&
    c.frames.length <= 1440 &&
    c.frames.every((f, i) => {
      if (
        !isRecord(f) ||
        f.frameIndex !== i ||
        !finite(f.timestampMs) ||
        Math.abs(f.timestampMs - (i * 1000) / CANONICAL_FPS) > 1 ||
        !Array.isArray(f.features) ||
        f.features.length !== TOTAL_FRAME_DIM ||
        !f.features.every(finite)
      )
        return false;
      const conf = f.confidence,
        mask = f.masks;
      return (
        isRecord(conf) &&
        ["body", "leftHand", "rightHand", "face"].every(
          (k) => finite(conf[k]) && conf[k] >= 0 && conf[k] <= 1,
        ) &&
        isRecord(mask) &&
        [
          "has3d",
          "hasLeftHand",
          "hasRightHand",
          "hasArkitFace",
          "hasFaceRatios",
        ].every((k) => typeof mask[k] === "boolean")
      );
    })
  );
}

function validate(value: unknown): PhraseEntry {
  if (
    !isRecord(value) ||
    ![
      "id",
      "signLanguage",
      "meaningYue",
      "meaningZh",
      "meaningEn",
      "glossHint",
      "createdAt",
    ].every((k) => typeof value[k] === "string") ||
    !value.id ||
    !value.signLanguage ||
    !Number.isFinite(Date.parse(String(value.createdAt))) ||
    ![value.meaningYue, value.meaningZh, value.meaningEn].some((v) =>
      String(v).trim(),
    ) ||
    typeof value.isHighStakes !== "boolean" ||
    !Array.isArray(value.clips) ||
    !value.clips.length ||
    !value.clips.every((c) => validClip(c, String(value.signLanguage))) ||
    new Set(value.clips.map((c) => c.clipId)).size !== value.clips.length
  )
    throw new Error("Invalid phrase or pose clip in backup.");
  return value as unknown as PhraseEntry;
}

export class PhraseBank {
  private readonly entries = new Map<string, PhraseEntry>();
  constructor(entries: PhraseEntry[] = []) {
    for (const entry of entries) {
      if (this.entries.has(entry.id)) throw new Error("Duplicate phrase ID.");
      this.upsert(entry);
    }
  }
  list() {
    return Array.from(this.entries.values());
  }
  upsert(entry: PhraseEntry) {
    this.entries.set(entry.id, validate(entry));
  }
  deleteClip(id: string, clipId: string) {
    const entry = this.entries.get(id);
    if (!entry) return;
    const clips = entry.clips.filter((c) => c.clipId !== clipId);
    if (clips.length) this.upsert({ ...entry, clips });
    else this.entries.delete(id);
  }
  exportJSON(): string {
    return JSON.stringify({ version: VERSION, entries: this.list() });
  }
  static importJSON(json: string): PhraseBank {
    const data: unknown = JSON.parse(json);
    if (
      !isRecord(data) ||
      data.version !== VERSION ||
      !Array.isArray(data.entries)
    )
      throw new Error("Unsupported phrase backup.");
    return new PhraseBank(data.entries.map(validate));
  }
}

/** Select storage once. Never replace an unreadable saved bank with an empty bank. */
export async function openPhraseStore() {
  const key = "opendeaf.family-bank.v1";
  let db: IDBDatabase | undefined;
  if (typeof indexedDB !== "undefined") {
    try {
      db = await new Promise<IDBDatabase>((resolve, reject) => {
        const request = indexedDB.open(key, 1);
        request.onupgradeneeded = () =>
          request.result.createObjectStore("bank");
        request.onsuccess = () => resolve(request.result);
        request.onerror = () => reject(request.error);
      });
    } catch {
      /* Browsers can disable IndexedDB in private browsing. */
    }
  }
  let snapshot: string | undefined;
  const stale = () =>
    new Error("The phrase bank changed in another tab. Reload before saving.");
  function transaction(
    value?: string,
    expected?: string,
  ): Promise<string | undefined> {
    return new Promise((resolve, reject) => {
      const tx = db!.transaction(
        "bank",
        value === undefined ? "readonly" : "readwrite",
      );
      const store = tx.objectStore("bank");
      const req = store.get(key);
      let conflict = false;
      req.onsuccess = () => {
        if (value === undefined) return;
        if (req.result !== expected) {
          conflict = true;
          tx.abort();
        } else store.put(value, key);
      };
      tx.oncomplete = () =>
        resolve(
          value === undefined ? (req.result as string | undefined) : value,
        );
      tx.onabort = () =>
        reject(
          conflict
            ? stale()
            : (tx.error ?? new Error("Phrase bank storage failed.")),
        );
      tx.onerror = () => reject(tx.error);
    });
  }
  return {
    async load() {
      let json = db ? await transaction() : undefined;
      if (json === undefined) {
        // Migrate an existing localStorage backup when IndexedDB becomes available.
        const fallback = db
          ? (() => {
              try {
                return localStorage.getItem(key);
              } catch {
                return null;
              }
            })()
          : localStorage.getItem(key);
        if (fallback !== null) {
          json = fallback;
          if (db) {
            PhraseBank.importJSON(json);
            await transaction(json);
            try {
              localStorage.removeItem(key);
            } catch {
              /* The IndexedDB copy was saved even if localStorage cleanup is blocked. */
            }
          }
        }
      }
      snapshot = json;
      return json === undefined
        ? new PhraseBank()
        : PhraseBank.importJSON(json);
    },
    async save(bank: PhraseBank) {
      const json = bank.exportJSON();
      const expected = snapshot;
      if (db) await transaction(json, expected);
      else {
        function write() {
          if ((localStorage.getItem(key) ?? undefined) !== expected)
            throw stale();
          localStorage.setItem(key, json);
        }
        if (typeof navigator !== "undefined" && navigator.locks)
          await navigator.locks.request(key, write);
        else write();
      }
      snapshot = json;
    },
    close() {
      db?.close();
    },
  };
}
