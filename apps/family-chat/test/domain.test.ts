import { it, expect } from "vitest";
import {
  composeSignPlayback,
  starterPhrases,
  matchPhrase,
} from "@opendeaf/phrase-match";
import {
  highStakes,
  confirmedText,
  reviewReducer,
  resolveCaptionDisplay,
  resolveFamilyChatPlayback,
  meaning,
  localPlan,
  neuralFramesToClip,
  selectPlaybackTier,
  evaluateNeuralSlgEligibility,
  normalizeNmmTag,
  normalizeNmmTags,
  advancePlanGeneration,
  isPlanGenerationSettled,
  SUPPORTED_NEURAL_SIGN_LANGUAGES,
  type Plan,
  type PlanGeneration,
  type Review,
  type SettledPlanState,
} from "../src/domain";

it.each([
  "叫白車",
  "打999",
  "Call 911",
  "睇醫生做手術",
  "I have an allergy to this dose",
  "唔好食藥",
  "去醫院",
  "急救",
  "吃药",
  "医院",
  "呼吸困難",
  "唞唔到氣",
  "搵律師去法庭",
  "撥打120",
  "medicine",
  "pills",
  "hospital",
  "emergency",
  "consent",
  "contract",
  "chest pain",
  "stroke",
  "signature",
])("flags high-stakes text: %s", (text) => expect(highStakes(text)).toBe(true));

it.each(["落樓接你", "1999年見", "Bring a soft pillow", "Meet in the courtyard"])(
  "keeps everyday captions clear: %s",
  (text) => expect(highStakes(text)).toBe(false),
);

it("requires a signer action and clears confirmation after an edit or a new turn", () => {
  const r = matchPhrase(starterPhrases[0].clips[0], starterPhrases);
  const a = { type: "capture" as const, text: "Hello", result: r };
  let s: Review = reviewReducer({ stage: "idle" }, a);
  expect(confirmedText(s)).toBeNull();
  s = reviewReducer(s, { type: "confirm" });
  expect(confirmedText(s)).toBe("Hello");
  expect(
    confirmedText(reviewReducer(s, { type: "edit", text: "No" })),
  ).toBeNull();
  expect(confirmedText(reviewReducer(s, a))).toBeNull();
  expect(confirmedText(reviewReducer(s, { type: "retry" }))).toBeNull();
});

it("requires nonblank confirmation text", () => {
  const r = matchPhrase(starterPhrases[0].clips[0], []);
  expect(
    confirmedText(
      reviewReducer(
        { stage: "review", text: " ", result: r },
        { type: "confirm" },
      ),
    ),
  ).toBeNull();
});

it("renders three labels without crossing sign languages and normalizes curly apostrophes", () => {
  const p = starterPhrases[1];
  expect([
    meaning(p, "zh-Hant-HK"),
    meaning(p, "zh-Hans"),
    meaning(p, "en"),
  ]).toEqual(["食飯", "吃饭", "Let's eat"]);
  expect(localPlan("食飯", "family", "en", starterPhrases).caption).toBe(
    "Let's eat",
  );
  expect(localPlan("Let’s eat", "family", "zh-Hant-HK", starterPhrases).caption).toBe(
    "食飯",
  );
  expect(
    localPlan("食飯", "hksl", "en", starterPhrases).matched_phrase_ids,
  ).toEqual([]);
});

it("keeps an unmatched negated caption whole and leaves llm_suggestion null locally", () => {
  const p: Plan = localPlan("Don't drink water", "family", "en", starterPhrases);
  expect(p.matched_phrase_ids).toEqual([]);
  expect(p.caption).toBe("Don't drink water");
  expect(p.llm_suggestion).toBeNull();
});

it("preserves verbatim caption and surfaces distinct llm_suggestion separately", () => {
  const local = localPlan("Do not go", "family", "zh-Hant-HK", starterPhrases);
  const serverPlan: Plan = {
    ...local,
    caption: "Do not go",
    llm_suggestion: "唔去",
    backend: "ollama",
  };
  expect(resolveCaptionDisplay(local, serverPlan, null)).toEqual({
    caption: "Do not go",
    llmSuggestion: "唔去",
  });
  expect(
    resolveCaptionDisplay(local, { ...serverPlan, llm_suggestion: "Do not go" }, null),
  ).toEqual({
    caption: "Do not go",
    llmSuggestion: null,
  });
  expect(resolveCaptionDisplay(local, serverPlan, "唔去")).toEqual({
    caption: "唔去",
    llmSuggestion: null,
  });

  // High-stakes compatibility path must NEVER surface a rewritten suggestion
  const hsLocal = localPlan("唔好食藥", "family", "zh-Hant-HK", starterPhrases);
  const hsLegacyServer: Plan = {
    ...hsLocal,
    caption: "食藥",
    llm_suggestion: null,
    is_high_stakes: true,
    backend: "ollama",
  };
  expect(resolveCaptionDisplay(hsLocal, hsLegacyServer, null)).toEqual({
    caption: "唔好食藥",
    llmSuggestion: null,
  });

  // Inconsistent server caption containing high-stakes distress suppresses suggestion even if flags are false
  const benignLocal = localPlan("See you later", "family", "en", starterPhrases);
  const inconsistentServer: Plan = {
    ...benignLocal,
    caption: "I cannot breathe",
    llm_suggestion: "See you tomorrow",
    is_high_stakes: false,
    backend: "ollama",
  };
  expect(resolveCaptionDisplay(benignLocal, inconsistentServer, null)).toEqual({
    caption: "See you later",
    llmSuggestion: null,
  });

  // Breathing distress triggers highStakes across apostrophe variants
  expect(highStakes("I can't breathe")).toBe(true);
  expect(highStakes("I can’t breathe")).toBe(true);
  expect(highStakes("I cannot breathe")).toBe(true);

  // Same-script phrase match preserves source punctuation
  const punct = localPlan("食飯！", "family", "zh-Hant-HK", starterPhrases);
  expect(punct.matched_phrase_ids).toEqual(["demo-eat"]);
  expect(punct.caption).toBe("食飯！");
});

it("plays all enrolled clauses in order and preserves question meaning", () => {
  const plan = localPlan(
    "Drink water. Hello!",
    "family",
    "zh-Hant-HK",
    starterPhrases,
  );
  expect(plan.matched_phrase_ids).toEqual(["demo-water", "demo-wave"]);
  expect(plan.caption).toBe("飲水。你好");
  expect(
    localPlan("Drink water?", "family", "en", starterPhrases)
      .matched_phrase_ids,
  ).toEqual([]);
  expect(
    localPlan("Drink water. Call Alice.", "family", "en", starterPhrases)
      .matched_phrase_ids,
  ).toEqual([]);
});

it("detects ARKit blendshapes from neural frames and accepts explicit capability metadata", () => {
  const frame = (index: number) => {
    const features = Array(356).fill(0);
    features[index] = 0.25;
    return features;
  };
  const opts = { signLanguage: "hksl", writtenScript: "zh-Hant-HK" };
  const frames = [frame(293), frame(294), frame(345), frame(346)];
  const clip = neuralFramesToClip(frames, opts);
  expect(clip?.frames.map((f) => f.masks.hasArkitFace)).toEqual([false, true, true, false]);
  const explicitFace = neuralFramesToClip([frame(293)], { ...opts, has_arkit_face: true });
  expect(explicitFace?.frames[0].masks.hasArkitFace).toBe(true);
  const explicit2d = neuralFramesToClip([frame(294)], { ...opts, has_arkit_face: false });
  expect(explicit2d?.frames[0].masks.hasArkitFace).toBe(false);
});

it("enforces tiered playback precedence (Personal > Neural BiLM > Composed) and blocks high-stakes across all tiers", () => {
  const neuralFrames = [new Array(356).fill(0.1), new Array(356).fill(0.2)];
  const neuralClip = neuralFramesToClip(neuralFrames, {
    signLanguage: "hksl",
    writtenScript: "zh-Hant-HK",
  });
  expect(neuralClip).not.toBeNull();
  expect(neuralClip!.frames).toHaveLength(2);
  expect(neuralClip!.provenance.source).toBe("opendeaf-bilm");

  // Tier 1 personal clip wins over neural preview
  const personalClip = {
    ...starterPhrases[0].clips[0],
    provenance: { ...starterPhrases[0].clips[0].provenance, source: "mediapipe-web" },
  };
  const personalEntry = {
    ...starterPhrases[0],
    id: "personal-hello",
    clips: [personalClip],
  };
  const exactComposed = composeSignPlayback({
    text: "Hello",
    signLanguage: "family",
    glossSequence: ["WAVE"],
    nmmTags: [],
    isHighStakes: false,
    entries: [personalEntry],
    exactMatches: [personalEntry],
  });
  expect(
    selectPlaybackTier({
      isHighStakes: false,
      composed: exactComposed,
      neuralClip,
    }).tier,
  ).toBe("personal_clip");

  // Tier 2 neural wins over composed preview when non-high-stakes and no exact personal clip
  const freeComposed = composeSignPlayback({
    text: "we eat dinner at home",
    signLanguage: "hksl",
    glossSequence: ["HOME", "DINNER", "EAT", "WE"],
    nmmTags: [],
    isHighStakes: false,
    entries: starterPhrases,
    exactMatches: [],
  });
  const neuralSelected = selectPlaybackTier({
    isHighStakes: false,
    composed: freeComposed,
    neuralClip,
  });
  expect(neuralSelected.tier).toBe("neural_bilm");
  expect(neuralSelected.badge).toBe("Neural preview (OpenDeaf-BiLM)");

  // Tier 3 composed fallback when neural is null
  expect(
    selectPlaybackTier({
      isHighStakes: false,
      composed: freeComposed,
      neuralClip: null,
    }).tier,
  ).toBe("composed_preview");

  // Hard Safety Wall blocks neural AND composed on high-stakes messages
  const hsSelected = selectPlaybackTier({
    isHighStakes: true,
    composed: freeComposed,
    neuralClip,
  });
  expect(hsSelected.tier).toBe("blocked_high_stakes");
  expect(hsSelected.clips).toEqual([]);

  // Pending server verdict holds back ALL playback tiers (personal, neural, composed); stickyBlocked overrides
  const pendingComposed = selectPlaybackTier({
    isHighStakes: false,
    serverSettled: false,
    composed: freeComposed,
    neuralClip,
  });
  expect(pendingComposed.tier).toBe("caption_only");
  expect(pendingComposed.clips).toEqual([]);
  const pendingPersonal = selectPlaybackTier({
    isHighStakes: false,
    serverSettled: false,
    composed: exactComposed,
    neuralClip,
  });
  expect(pendingPersonal.tier).toBe("caption_only");
  expect(pendingPersonal.clips).toEqual([]);
  expect(
    selectPlaybackTier({
      isHighStakes: false,
      stickyBlocked: true,
      serverSettled: true,
      composed: freeComposed,
      neuralClip,
    }).tier,
  ).toBe("blocked_high_stakes");
});

it.each([
  "Do not resuscitate",
  "Do not inject insulin",
  "I do not plead guilty",
  "唔好打胰島素",
  "Do not touch the switch",
  "Give him 10 units of Humalog",
  "Give him ten units of Humalog",
  "Give him sixteen units of Humalog with dinner",
  "Give him ten milligrams of cetirizine",
  "Give him Humalog 10U with dinner",
  "畀佢十六個單位",
  "給他二十四毫克",
  "Transfer all my savings",
  "Call the fire department",
  "轉晒啲錢畀佢",
  "Sign the waiver",
  "Take 50mg twice daily",
])("fails closed on consequential or prohibitive neural SLG phrase: %s", (phrase) => {
  if (phrase !== "Do not touch the switch") {
    expect(highStakes(phrase)).toBe(true);
  }
  const elig = evaluateNeuralSlgEligibility({
    text: phrase,
    signLanguage: "asl",
  });
  expect(elig.eligible).toBe(false);
  expect(elig.isHighStakes).toBe(true);
  expect(elig.status).toBe("blocked_high_stakes");
  expect(elig.isEverydaySafe).toBe(false);
});

it("blocks misleading partial composed playback and prevents A->B->A stale settlement", () => {
  const unverifiedElig = evaluateNeuralSlgEligibility({
    text: "Pull the red lever before dinner",
    signLanguage: "asl",
  });
  expect(unverifiedElig.status).toBe("caption_only");
  expect(unverifiedElig.isEverydaySafe).toBe(false);

  const partialComposed = composeSignPlayback({
    text: "Pull the red lever before dinner",
    signLanguage: "asl",
    glossSequence: ["DINNER"],
    nmmTags: [],
    isHighStakes: false,
    entries: starterPhrases,
    exactMatches: [],
  });
  const blockedPartial = selectPlaybackTier({
    isHighStakes: false,
    serverSettled: true,
    eligibility: unverifiedElig,
    composed: partialComposed,
    neuralClip: null,
  });
  expect(blockedPartial.tier).toBe("caption_only");
  expect(blockedPartial.clips).toEqual([]);

  // A (gen=1 settles) -> B (gen=2) -> back to A (gen=3 pending until gen 3 settles)
  let g = { key: "A", gen: 1 };
  let settled: SettledPlanState | null = { key: "A", gen: 1, state: "settled" };
  expect(isPlanGenerationSettled(g, settled, true)).toBe(true);
  g = advancePlanGeneration(g, "B");
  expect(isPlanGenerationSettled(g, settled, true)).toBe(false);
  g = advancePlanGeneration(g, "A");
  expect(g.gen).toBe(3);
  expect(isPlanGenerationSettled(g, settled, true)).toBe(false);
  settled = { key: "A", gen: 3, state: "settled" };
  expect(isPlanGenerationSettled(g, settled, true)).toBe(true);
});

it("enforces supported neural sign languages, allow-list caption fallback, length limits, benign HKSL questions, and late-SLT confirmation immutability", () => {
  expect(Array.from(SUPPORTED_NEURAL_SIGN_LANGUAGES)).toEqual(["hksl", "csl", "asl"]);

  // Benign HKSL A-not-A, polite turns, and verified family phrases remain eligible
  expect(
    evaluateNeuralSlgEligibility({ text: "你食咗飯未", signLanguage: "hksl" }).eligible,
  ).toBe(true);
  expect(
    evaluateNeuralSlgEligibility({ text: "唔好意思", signLanguage: "hksl" }).eligible,
  ).toBe(true);
  expect(
    evaluateNeuralSlgEligibility({ text: "we eat dinner at home", signLanguage: "asl" }).eligible,
  ).toBe(true);
  expect(
    evaluateNeuralSlgEligibility({ text: "屋企食飯", signLanguage: "hksl" }).eligible,
  ).toBe(true);

  // Unrecognized non-allowlisted phrasing falls back to caption_only cleanly
  const unverified = evaluateNeuralSlgEligibility({
    text: "Push the red button",
    signLanguage: "asl",
  });
  expect(unverified.eligible).toBe(false);
  expect(unverified.status).toBe("caption_only");

  // Family home-sign profile & over-length prompts (English words & CJK + NMM tag budget) are rejected
  expect(
    evaluateNeuralSlgEligibility({ text: "Hello", signLanguage: "family" }).status,
  ).toBe("unsupported_language");
  expect(
    evaluateNeuralSlgEligibility({ text: "hi ".repeat(50), signLanguage: "asl" }).status,
  ).toBe("input_too_long");
  expect(
    evaluateNeuralSlgEligibility({
      text: "屋企食飯".repeat(7),
      nmmTags: ["[BROW_UP_YN_Q]", "[BROW_FURROW_WH_Q]"],
      signLanguage: "hksl",
    }).status,
  ).toBe("input_too_long");

  // Late SLT suggestion cannot reopen or mutate an already confirmed turn
  const r = starterPhrases[0];
  const baseMatch = matchPhrase(r.clips[0], starterPhrases);
  let state: Review = reviewReducer(
    { stage: "idle" },
    { type: "capture", text: "Hello", result: baseMatch },
  );
  state = reviewReducer(state, { type: "confirm" });
  expect(confirmedText(state)).toBe("Hello");
  const afterLateSuggest = reviewReducer(state, {
    type: "suggest",
    text: "Call 911 now",
  });
  expect(afterLateSuggest.stage).toBe("confirmed");
  expect(confirmedText(afterLateSuggest)).toBe("Hello");
});

it("resolveFamilyChatPlayback enforces fail-closed dosage/translation wall and generation-scoped neural playback across A->B->A", () => {
  const personalClip = {
    ...starterPhrases[0].clips[0],
    signLanguage: "hksl",
    provenance: { ...starterPhrases[0].clips[0].provenance, source: "mediapipe-web" },
  };
  const savedGood = {
    ...starterPhrases[0],
    id: "personal-good",
    signLanguage: "hksl",
    meaningYue: "好",
    meaningZh: "好",
    meaningEn: "Good",
    glossHint: "GOOD",
    isHighStakes: false,
    clips: [personalClip],
  };
  const dinnerEntry = {
    ...starterPhrases[1],
    id: "dinner-entry",
    signLanguage: "asl",
    meaningYue: "晚飯",
    meaningZh: "晚饭",
    meaningEn: "dinner",
    glossHint: "DINNER",
    isHighStakes: false,
    clips: [{ ...personalClip, signLanguage: "asl" }],
  };
  const caps = {
    available: true,
    supportedSignLanguages: SUPPORTED_NEURAL_SIGN_LANGUAGES,
    maxTextTokens: 47,
  };

  // (a) Translated benign caption + saved personal clip cannot bypass high-stakes source dosage (across English, compact U, spelled milligrams, and Cantonese/Chinese units)
  for (const dosageText of [
    "Give him ten units of Humalog",
    "Give him ten milligrams of cetirizine",
    "Give him Humalog 10U with dinner",
    "畀佢十六個單位",
    "給他二十四毫克",
  ]) {
    const keyDosage = JSON.stringify([dosageText, "hksl", "yue", "zh-Hant-HK"]);
    const spoofedServerPlan: Plan = {
      caption: "好",
      llm_suggestion: null,
      sign_language: "hksl",
      written_script: "zh-Hant-HK",
      gloss_sequence: ["GOOD"],
      nmm_tags: [],
      matched_phrase_ids: [savedGood.id],
      fingerspelling_spans: [],
      is_high_stakes: false,
      backend: "server",
    };
    const resDosage = resolveFamilyChatPlayback({
      text: dosageText,
      caption: spoofedServerPlan.caption,
      llmSuggestion: null,
      sign: "hksl",
      entries: [savedGood],
      matches: [savedGood],
      exactValid: true,
      plan: spoofedServerPlan,
      requestKey: keyDosage,
      activePlanGen: { key: keyDosage, gen: 1 },
      server: { gen: 1, requestKey: keyDosage, plan: spoofedServerPlan },
      settledPlan: { key: keyDosage, gen: 1, state: "settled" },
      blockedRequestKey: null,
      blockedKeys: new Set(),
      neuralCaps: caps,
      neuralState: null,
    });
    expect(resDosage.selectedPlayback.tier).toBe("blocked_high_stakes");
    expect(resDosage.selectedPlayback.clips).toEqual([]);
  }

  // Novel/unlisted drug wording paired with a saved personal Cantonese "好" clip still fails closed (never autoplays personal_clip)
  const unlistedText = "Give him a dropper of Zyrtec";
  const keyUnlisted = JSON.stringify([unlistedText, "hksl", "yue", "zh-Hant-HK"]);
  const resUnlisted = resolveFamilyChatPlayback({
    text: unlistedText,
    caption: "好",
    llmSuggestion: null,
    sign: "hksl",
    entries: [savedGood],
    matches: [savedGood],
    exactValid: true,
    plan: {
      caption: "好",
      llm_suggestion: null,
      sign_language: "hksl",
      written_script: "zh-Hant-HK",
      gloss_sequence: ["GOOD"],
      nmm_tags: [],
      matched_phrase_ids: [savedGood.id],
      fingerspelling_spans: [],
      is_high_stakes: false,
      backend: "server",
    },
    requestKey: keyUnlisted,
    activePlanGen: { key: keyUnlisted, gen: 1 },
    server: {
      gen: 1,
      requestKey: keyUnlisted,
      plan: {
        caption: "好",
        llm_suggestion: null,
        sign_language: "hksl",
        written_script: "zh-Hant-HK",
        gloss_sequence: ["GOOD"],
        nmm_tags: [],
        matched_phrase_ids: [savedGood.id],
        fingerspelling_spans: [],
        is_high_stakes: false,
        backend: "server",
      },
    },
    settledPlan: { key: keyUnlisted, gen: 1, state: "settled" },
    blockedRequestKey: null,
    blockedKeys: new Set(),
    neuralCaps: caps,
    neuralState: null,
  });
  expect(resUnlisted.selectedPlayback.tier).toBe("caption_only");
  expect(resUnlisted.selectedPlayback.clips).toEqual([]);

  // (b) Sixteen units with dinner is blocked fail-closed
  const sixteenText = "Give him sixteen units of Humalog with dinner";
  const keySixteen = JSON.stringify([sixteenText, "asl", "en", "en"]);
  const sixteenPlan: Plan = {
    caption: sixteenText,
    llm_suggestion: null,
    sign_language: "asl",
    written_script: "en",
    gloss_sequence: ["DINNER"],
    nmm_tags: [],
    matched_phrase_ids: [],
    fingerspelling_spans: [],
    is_high_stakes: false,
    backend: "device",
  };
  const resSixteen = resolveFamilyChatPlayback({
    text: sixteenText,
    caption: sixteenText,
    llmSuggestion: null,
    sign: "asl",
    entries: [dinnerEntry],
    matches: [],
    exactValid: false,
    plan: sixteenPlan,
    requestKey: keySixteen,
    activePlanGen: { key: keySixteen, gen: 1 },
    server: { gen: 1, requestKey: keySixteen, plan: sixteenPlan },
    settledPlan: { key: keySixteen, gen: 1, state: "settled" },
    blockedRequestKey: null,
    blockedKeys: new Set(),
    neuralCaps: caps,
    neuralState: null,
  });
  expect(resSixteen.selectedPlayback.tier).toBe("blocked_high_stakes");
  expect(resSixteen.selectedPlayback.clips).toEqual([]);

  // (c) Unverified phrase with matching gloss ("DINNER") cannot leak partial composed preview
  const leverText = "Pull the red lever before dinner";
  const keyLever = JSON.stringify([leverText, "asl", "en", "en"]);
  const leverPlan: Plan = {
    caption: leverText,
    llm_suggestion: null,
    sign_language: "asl",
    written_script: "en",
    gloss_sequence: ["DINNER"],
    nmm_tags: [],
    matched_phrase_ids: [],
    fingerspelling_spans: [],
    is_high_stakes: false,
    backend: "server",
  };
  const resLever = resolveFamilyChatPlayback({
    text: leverText,
    caption: leverText,
    llmSuggestion: null,
    sign: "asl",
    entries: [dinnerEntry],
    matches: [],
    exactValid: false,
    plan: leverPlan,
    requestKey: keyLever,
    activePlanGen: { key: keyLever, gen: 1 },
    server: { gen: 1, requestKey: keyLever, plan: leverPlan },
    settledPlan: { key: keyLever, gen: 1, state: "settled" },
    blockedRequestKey: null,
    blockedKeys: new Set(),
    neuralCaps: caps,
    neuralState: null,
  });
  expect(resLever.playback.clips.length).toBeGreaterThan(0);
  expect(resLever.selectedPlayback.tier).toBe("caption_only");
  expect(resLever.selectedPlayback.clips).toEqual([]);

  // (d) Full A (gen 1 settles with neural clip) -> B (gen 2) -> A (gen 3 pending -> gen 3 settled without new clip -> gen 3 neural clip arrives)
  const textA = "we eat dinner at home";
  const keyA = JSON.stringify([textA, "asl", "en", "en"]);
  const planA: Plan = {
    caption: textA,
    llm_suggestion: null,
    sign_language: "asl",
    written_script: "en",
    gloss_sequence: ["HOME", "DINNER", "EAT", "WE"],
    nmm_tags: [],
    matched_phrase_ids: [],
    fingerspelling_spans: [],
    is_high_stakes: false,
    backend: "server",
  };
  const clip1 = neuralFramesToClip([Array(356).fill(0.01)], {
    signLanguage: "asl",
    writtenScript: "en",
    clipId: "neural-gen-1",
  })!;
  const clip3 = neuralFramesToClip([Array(356).fill(0.02)], {
    signLanguage: "asl",
    writtenScript: "en",
    clipId: "neural-gen-3",
  })!;
  let gen: PlanGeneration = { key: keyA, gen: 1 };
  const gen1Settled = resolveFamilyChatPlayback({
    text: textA,
    caption: textA,
    llmSuggestion: null,
    sign: "asl",
    entries: starterPhrases,
    matches: [],
    exactValid: false,
    plan: planA,
    requestKey: keyA,
    activePlanGen: gen,
    server: { gen: 1, requestKey: keyA, plan: planA },
    settledPlan: { key: keyA, gen: 1, state: "settled" },
    blockedRequestKey: null,
    blockedKeys: new Set(),
    neuralCaps: caps,
    neuralState: { gen: 1, key: keyA, clip: clip1 },
  });
  expect(gen1Settled.selectedPlayback.tier).toBe("neural_bilm");
  expect(gen1Settled.activeNeuralClip).toBe(clip1);

  gen = advancePlanGeneration(gen, "B");
  gen = advancePlanGeneration(gen, keyA);
  expect(gen.gen).toBe(3);

  const gen3Pending = resolveFamilyChatPlayback({
    text: textA,
    caption: textA,
    llmSuggestion: null,
    sign: "asl",
    entries: starterPhrases,
    matches: [],
    exactValid: false,
    plan: planA,
    requestKey: keyA,
    activePlanGen: gen,
    server: { gen: 1, requestKey: keyA, plan: planA },
    settledPlan: { key: keyA, gen: 1, state: "settled" },
    blockedRequestKey: null,
    blockedKeys: new Set(),
    neuralCaps: caps,
    neuralState: { gen: 1, key: keyA, clip: clip1 },
  });
  expect(gen3Pending.planResolved).toBe(false);
  expect(gen3Pending.activeNeuralClip).toBeNull();
  expect(gen3Pending.selectedPlayback.tier).toBe("caption_only");
  expect(gen3Pending.selectedPlayback.badge).toBe("Caption only · Verifying plan");
  expect(gen3Pending.selectedPlayback.clips).toEqual([]);

  const gen3SettledWithoutNewClip = resolveFamilyChatPlayback({
    text: textA,
    caption: textA,
    llmSuggestion: null,
    sign: "asl",
    entries: starterPhrases,
    matches: [],
    exactValid: false,
    plan: planA,
    requestKey: keyA,
    activePlanGen: gen,
    server: { gen: 3, requestKey: keyA, plan: planA },
    settledPlan: { key: keyA, gen: 3, state: "settled" },
    blockedRequestKey: null,
    blockedKeys: new Set(),
    neuralCaps: caps,
    neuralState: { gen: 1, key: keyA, clip: clip1 },
  });
  expect(gen3SettledWithoutNewClip.planResolved).toBe(true);
  expect(gen3SettledWithoutNewClip.activeNeuralClip).toBeNull();
  expect(gen3SettledWithoutNewClip.selectedPlayback.tier).toBe("composed_preview");

  const gen3WithNewClip = resolveFamilyChatPlayback({
    text: textA,
    caption: textA,
    llmSuggestion: null,
    sign: "asl",
    entries: starterPhrases,
    matches: [],
    exactValid: false,
    plan: planA,
    requestKey: keyA,
    activePlanGen: gen,
    server: { gen: 3, requestKey: keyA, plan: planA },
    settledPlan: { key: keyA, gen: 3, state: "settled" },
    blockedRequestKey: null,
    blockedKeys: new Set(),
    neuralCaps: caps,
    neuralState: { gen: 3, key: keyA, clip: clip3 },
  });
  expect(gen3WithNewClip.activeNeuralClip).toBe(clip3);
  expect(gen3WithNewClip.selectedPlayback.tier).toBe("neural_bilm");
  expect(gen3WithNewClip.selectedPlayback.clips).toEqual([clip3]);
});

it("webEligibilityMatchesServerNegationFixtures", () => {
  expect(normalizeNmmTag("[NEG_HEADSHAKE]")).toBe("[HEADSHAKE_NEG]");
  expect(normalizeNmmTags([" [NEG_HEADSHAKE] ", "[BROW_UP_YN_Q]"])).toEqual([
    "[HEADSHAKE_NEG]",
    "[BROW_UP_YN_Q]",
  ]);

  // Bounded everyday declarative negation succeeds with or without [HEADSHAKE_NEG] / [NEG_HEADSHAKE].
  for (const [text, signLanguage] of [
    ["我唔飲水", "hksl"],
    ["我不喝水", "csl"],
    ["我哋唔食晚飯", "hksl"],
    ["I don't drink water", "asl"],
    ["I do not drink water", "asl"],
    ["I don’t drink water", "asl"],
    ["We don't eat dinner at home", "asl"],
  ] as const) {
    for (const nmmTags of [[], ["[HEADSHAKE_NEG]"], ["[NEG_HEADSHAKE]"]]) {
      const elig = evaluateNeuralSlgEligibility({ text, signLanguage, nmmTags });
      expect(elig, `${text} ${JSON.stringify(nmmTags)}`).toMatchObject({
        eligible: true,
        isEverydaySafe: true,
        status: "ok",
        isHighStakes: false,
      });
    }
  }

  // Prohibitive directives & high-stakes phrases stay strictly blocked_high_stakes.
  for (const blocked of [
    "唔好飲水",
    "不要喝水",
    "別喝水",
    "唔准飲水",
    "Don't drink water",
    "Do not drink water",
    "Do not touch the switch",
    "Please don't drink water",
    "take 5 mg",
    "pay $500",
    "call 999",
    "我唔食藥",
    "I don't take 5 mg",
    "I do not plead guilty",
  ]) {
    const elig = evaluateNeuralSlgEligibility({ text: blocked, signLanguage: "hksl" });
    expect(elig, blocked).toMatchObject({
      eligible: false,
      isEverydaySafe: false,
      status: "blocked_high_stakes",
      isHighStakes: true,
    });
  }

  // Unverified declarative negation falls back cleanly to caption_only.
  for (const captionOnly of ["I don't push the red button", "唔飲水"]) {
    const elig = evaluateNeuralSlgEligibility({ text: captionOnly, signLanguage: "asl" });
    expect(elig, captionOnly).toMatchObject({
      eligible: false,
      isEverydaySafe: false,
      status: "caption_only",
      isHighStakes: false,
    });
  }

  // Explicit high-stakes metadata remains authoritative over everyday declarative phrasing.
  expect(
    evaluateNeuralSlgEligibility({
      text: "我唔飲水",
      signLanguage: "hksl",
      forceHighStakes: true,
    }),
  ).toMatchObject({
    eligible: false,
    status: "blocked_high_stakes",
    isHighStakes: true,
  });
});
