import { describe, expect, it } from "vitest";
import {
  clipDistance,
  mergeWithStarterPhrases,
  PhraseBank,
  starterPhrases,
} from "@opendeaf/phrase-match";
import { localPlan } from "../src/domain";
import { joinSpeechTranscripts } from "../src/Microphone";
import { createDemoRepetition, prepareStudioEnrollment } from "../src/Studio";

describe("continuous browser speech", () => {
  it.each(["yue", "zh"] as const)("joins %s without inserting spaces", (spoken) => {
    expect(joinSpeechTranscripts(["食 ", "", " 飯"], spoken)).toBe("食飯");
  });

  it("joins English words with a single space", () => {
    expect(joinSpeechTranscripts(["hello", " dad "], "en")).toBe("hello dad");
  });
});

describe("Studio enrollment", () => {
  const [, eat] = starterPhrases;
  const first = { ...eat.clips[0], clipId: "dad-first" };
  const dad = {
    ...eat,
    id: "dad-eat",
    meaningEn: "Eat",
    clips: [first],
  };
  const more = [
    { ...first, clipId: "dad-second" },
    { ...first, clipId: "dad-third" },
  ];
  const blankLabels = { meaningYue: "", meaningZh: "", meaningEn: "" };

  it("appends a label match to Dad's saved phrase and plays it instead of the starter", () => {
    const bank = new PhraseBank([dad]);
    const { next, appended } = prepareStudioEnrollment(
      bank, "family", { ...blankLabels, meaningYue: " 食飯。 " }, more,
    );
    expect(appended).toBe(true);
    expect(bank.list()).toEqual([dad]);
    expect(next.list()).toEqual([{ ...dad, clips: [first, ...more] }]);
    const entries = mergeWithStarterPhrases(next.list(), starterPhrases);
    expect(entries.some((entry) => entry.id === eat.id)).toBe(false);
    expect(localPlan("食飯", "family", "zh-Hant-HK", entries).matched_phrase_ids)
      .toEqual([dad.id]);
    expect(localPlan("Eat", "family", "en", entries).matched_phrase_ids)
      .toEqual([dad.id]);
  });

  it("appends to the selected saved card even with no labels entered", () => {
    const regional = {
      ...dad,
      id: "dad-hksl-eat",
      signLanguage: "hksl",
      clips: [{ ...first, signLanguage: "hksl" }],
    };
    const newRep = { ...more[0], signLanguage: "hksl" };
    const { next, appended } = prepareStudioEnrollment(
      new PhraseBank([dad, regional]), "hksl", blankLabels, [newRep], regional.id,
    );
    expect(appended).toBe(true);
    expect(next.list()).toEqual([dad, { ...regional, clips: [...regional.clips, newRep] }]);
  });

  it("creates a new entry when the label only exists in another sign language", () => {
    const { next, appended } = prepareStudioEnrollment(
      new PhraseBank([dad]), "hksl", { ...blankLabels, meaningEn: "eat" },
      [{ ...first, signLanguage: "hksl" }],
    );
    expect(appended).toBe(false);
    expect(next.list()).toHaveLength(2);
    expect(next.list()[1]).toMatchObject({ signLanguage: "hksl", meaningEn: "eat" });
  });

  it("varies demo timing while preserving canonical frame indices and timestamps", () => {
    const source = eat.clips[0];
    const a = createDemoRepetition(source, "family", "demo-a", -0.5);
    const b = createDemoRepetition(source, "family", "demo-b", 0.5);
    expect(a.frames.map((f) => [f.frameIndex, f.timestampMs])).toEqual(
      source.frames.map((f) => [f.frameIndex, f.timestampMs]),
    );
    const distance = clipDistance(a, b);
    expect(distance).toBeGreaterThan(0);
    expect(distance).toBeLessThan(0.05);
    expect(() => new PhraseBank([{ ...dad, clips: [a, b] }])).not.toThrow();
  });
});
