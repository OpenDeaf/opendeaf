import {
  useEffect,
  useMemo,
  useReducer,
  useRef,
  useState,
  type Dispatch,
  type SetStateAction,
} from "react";
import { type CanonicalPoseClip } from "@opendeaf/pose";
import {
  matchPhrase,
  starterPhrases,
  type PhraseEntry,
} from "@opendeaf/phrase-match";
import { shareOrDownload } from "@opendeaf/avatar";
import {
  DEFAULT_NEURAL_MAX_SLT_FRAMES,
  DEFAULT_NEURAL_MAX_TEXT_TOKENS,
  SUPPORTED_NEURAL_SIGN_LANGUAGES,
  advancePlanGeneration,
  api,
  confirmedText,
  evaluateSourceAndCaptionEligibility,
  highStakes,
  localPlan,
  meaning,
  neuralFramesToClip,
  resolveCaptionDisplay,
  resolveFamilyChatPlayback,
  reviewReducer,
  textMatches,
  type NeuralClipState,
  type NeuralSLGResponse,
  type NeuralSLTResponse,
  type Plan,
  type PlanGeneration,
  type Script,
  type SettledPlanState,
  type Spoken,
} from "./domain";
import { AvatarPlayer } from "./AvatarPlayer";
import { Microphone } from "./Microphone";
import { CameraTurn, type Capture } from "./CameraTurn";
import { DocumentTranslator } from "./DocumentTranslator";

function Safety() {
  return (
    <aside role="alert" className="safety">
      <strong>Verify this message together</strong>
      <p>
        Medical, emergency or legal details can change the meaning. Check the
        original video with a human interpreter.
      </p>
    </aside>
  );
}
function useBlobURL(blob: Blob | null) {
  const [url, setUrl] = useState("");
  useEffect(() => {
    if (!blob) {
      setUrl("");
      return;
    }
    const u = URL.createObjectURL(blob);
    setUrl(u);
    return () => URL.revokeObjectURL(u);
  }, [blob]);
  return url;
}
export interface Message {
  label: string;
  text: string;
  plan?: Plan;
  clip?: Blob | null;
}
interface Props {
  text: string;
  setText: (text: string) => void;
  messages: Message[];
  setMessages: Dispatch<SetStateAction<Message[]>>;
  sign: string;
  onSelectSign?: (sign: string) => void;
  spoken: Spoken;
  script: Script;
  entries: PhraseEntry[];
  onClip: (c: CanonicalPoseClip) => void;
}
export async function requestNeuralSignClip(
  request: { text: string; sign_language: string; written_script: Script; nmm_tags: Plan["nmm_tags"] },
  signal: AbortSignal,
) {
  const res = await api<NeuralSLGResponse>("neural-slg", request, signal);
  const blocked = res.status === "blocked_high_stakes" || res.is_high_stakes;
  const clip = !signal.aborted && !blocked && res.status === "ok"
    ? neuralFramesToClip(res.frames, {
        signLanguage: res.sign_language,
        writtenScript: res.written_script,
        fps: res.fps,
        has_arkit_face: res.has_arkit_face,
      })
    : null;
  return { blocked, clip };
}

export function FamilyChat({
  sign,
  onSelectSign,
  spoken,
  script,
  entries,
  onClip,
  text,
  setText,
  messages,
  setMessages,
}: Props) {
  const [edited, setEdited] = useState<string | null>(null);
  const [showDocTranslator, setShowDocTranslator] = useState(false);
  const [server, setServer] = useState<{
    gen: number;
    requestKey: string;
    plan: Plan;
  } | null>(null);
  const local = useMemo(
    () => localPlan(text, sign, script, entries),
    [text, sign, script, entries],
  );
  const requestKey = JSON.stringify([text, sign, spoken, script, local]);
  const [planGen, setPlanGen] = useState<PlanGeneration>(() => ({
    key: requestKey,
    gen: 1,
  }));
  const activePlanGen = advancePlanGeneration(planGen, requestKey);
  if (activePlanGen !== planGen) {
    setPlanGen(activePlanGen);
  }
  const [settledPlan, setSettledPlan] = useState<SettledPlanState | null>(null);
  const plan =
    server?.requestKey === requestKey && server.gen === activePlanGen.gen
      ? server.plan
      : local;
  const { caption, llmSuggestion } = resolveCaptionDisplay(local, plan, edited);
  const matches = useMemo(
    () => textMatches(text, sign, entries),
    [text, sign, entries],
  );
  const exactValid =
    matches.length > 0 &&
    matches.length === plan.matched_phrase_ids.length &&
    matches.every((p, i) => p.id === plan.matched_phrase_ids[i]);
  const [neuralCaps, setNeuralCaps] = useState<{
    available: boolean;
    supportedSignLanguages: string[];
    maxTextTokens: number;
    maxSltFrames: number;
  }>({
    available: false,
    supportedSignLanguages: [...SUPPORTED_NEURAL_SIGN_LANGUAGES],
    maxTextTokens: DEFAULT_NEURAL_MAX_TEXT_TOKENS,
    maxSltFrames: DEFAULT_NEURAL_MAX_SLT_FRAMES,
  });
  const [blockedRequestKey, setBlockedRequestKey] = useState<string | null>(null);
  const blockedKeysRef = useRef<Set<string>>(new Set());
  const [neuralState, setNeuralState] = useState<NeuralClipState | null>(null);
  const {
    neuralEligibility,
    effectiveHighStakes,
    playback,
    isExactPersonal,
    selectedPlayback,
  } = useMemo(
    () =>
      resolveFamilyChatPlayback({
        text,
        caption,
        llmSuggestion,
        sign,
        entries,
        matches,
        exactValid,
        plan,
        requestKey,
        activePlanGen,
        server,
        settledPlan,
        blockedRequestKey,
        blockedKeys: blockedKeysRef.current,
        neuralCaps,
        neuralState,
      }),
    [
      text,
      caption,
      llmSuggestion,
      sign,
      entries,
      matches,
      exactValid,
      plan,
      requestKey,
      activePlanGen,
      server,
      settledPlan,
      blockedRequestKey,
      neuralCaps,
      neuralState,
    ],
  );
  const known = useMemo(
    () =>
      entries
        .filter((e) => e.signLanguage === sign)
        .slice(0, 500)
        .map(({ clips, createdAt, ...p }) => p),
    [entries, sign],
  );
  const [review, dispatch] = useReducer(reviewReducer, { stage: "idle" });
  const [original, setOriginal] = useState<Blob | null>(null),
    originalURL = useBlobURL(original);
  const [turnClip, setTurnClip] = useState<CanonicalPoseClip | null>(null);
  const [aiBusy, setAiBusy] = useState(false),
    [sltBusy, setSltBusy] = useState(false),
    [note, setNote] = useState("");
  const turn = useRef(0),
    chatAbort = useRef<AbortController | null>(null);
  useEffect(() => {
    const controller = new AbortController();
    void fetch("/api/health", { signal: controller.signal })
      .then((res) => (res.ok ? res.json() : null))
      .then((data) => {
        if (!controller.signal.aborted && data && data.neural_backend === "opendeaf-bilm") {
          setNeuralCaps({
            available: true,
            supportedSignLanguages: Array.isArray(data.neural_supported_sign_languages)
              ? data.neural_supported_sign_languages.map((s: unknown) =>
                  String(s).trim().toLowerCase(),
                )
              : [...SUPPORTED_NEURAL_SIGN_LANGUAGES],
            maxTextTokens:
              typeof data.neural_max_text_tokens === "number"
                ? data.neural_max_text_tokens
                : DEFAULT_NEURAL_MAX_TEXT_TOKENS,
            maxSltFrames:
              typeof data.neural_max_slt_frames === "number"
                ? data.neural_max_slt_frames
                : DEFAULT_NEURAL_MAX_SLT_FRAMES,
          });
        }
      })
      .catch(() => {});
    return () => controller.abort();
  }, []);
  useEffect(
    () => () => {
      turn.current++;
      chatAbort.current?.abort();
    },
    [],
  );
  useEffect(() => {
    if (!text.trim()) return;
    const reqGen = activePlanGen.gen;
    const controller = new AbortController();
    const timer = setTimeout(() => {
      void api<Plan>(
        "plan-sign",
        {
          text,
          spoken_language: spoken,
          written_script: script,
          sign_language: sign,
          known_phrases: known,
        },
        controller.signal,
      )
        .then(async (p) => {
          if (
            controller.signal.aborted ||
            p.sign_language !== sign ||
            !Array.isArray(p.matched_phrase_ids)
          )
            return;
          setServer({ gen: reqGen, requestKey, plan: p });
          setSettledPlan({ key: requestKey, gen: reqGen, state: "settled" });
          const {
            isTurnHighStakes: pHighStakes,
            neuralEligibility: resolvedElig,
          } = evaluateSourceAndCaptionEligibility({
            text,
            caption: p.caption,
            llmSuggestion: p.llm_suggestion,
            planIsHighStakes: p.is_high_stakes,
            stickyBlocked: blockedKeysRef.current.has(requestKey),
            sign,
            nmmTags: p.nmm_tags,
            supportedSignLanguages: neuralCaps.supportedSignLanguages,
            maxTextTokens: neuralCaps.maxTextTokens,
          });
          if (
            blockedKeysRef.current.has(requestKey) ||
            pHighStakes ||
            resolvedElig.isHighStakes
          ) {
            blockedKeysRef.current.add(requestKey);
            setBlockedRequestKey(requestKey);
            setNeuralState(null);
            return;
          }
          if (!neuralCaps.available || isExactPersonal || !resolvedElig.eligible) {
            return;
          }
          try {
            const { blocked, clip } = await requestNeuralSignClip(
              { text, sign_language: sign, written_script: script, nmm_tags: p.nmm_tags },
              controller.signal,
            );
            if (controller.signal.aborted) return;
            if (blocked) {
              blockedKeysRef.current.add(requestKey);
              setBlockedRequestKey(requestKey);
              setNeuralState(null);
              return;
            }
            if (clip) setNeuralState({ gen: reqGen, key: requestKey, clip });
          } catch {
            /* Keep fallback when neural bridge is unreachable. */
          }
        })
        .catch(() => {
          if (!controller.signal.aborted) {
            setSettledPlan({ key: requestKey, gen: reqGen, state: "offline" });
          }
        });
    }, 320);
    return () => {
      clearTimeout(timer);
      controller.abort();
    };
  }, [
    activePlanGen.gen,
    text,
    spoken,
    script,
    sign,
    known,
    requestKey,
    neuralCaps,
    isExactPersonal,
  ]);
  function reset() {
    turn.current++;
    chatAbort.current?.abort();
    chatAbort.current = null;
    setAiBusy(false);
    setSltBusy(false);
    dispatch({ type: "retry" });
    setOriginal(null);
    setTurnClip(null);
    setNote("");
  }
  function editReview(nextText: string) {
    turn.current++;
    chatAbort.current?.abort();
    chatAbort.current = null;
    setAiBusy(false);
    setSltBusy(false);
    dispatch({ type: "edit", text: nextText });
  }
  function receive(c: Capture, demo = false) {
    reset();
    setOriginal(c.original);
    setTurnClip(c.clip);
    if (c.clip) onClip(c.clip);
    const r = c.clip
      ? matchPhrase(
          c.clip,
          demo
            ? starterPhrases
            : entries.filter(
                (p) => !p.id.startsWith("demo-") || sign === "family",
              ),
        )
      : {
          status: "no_match" as const,
          bestMatch: null,
          candidates: [],
          bestDistance: Infinity,
          secondBestMargin: 0,
          confidenceScore: 0,
        };
    dispatch({
      type: "capture",
      text: r.bestMatch ? meaning(r.bestMatch, script) : "",
      result: r,
    });
  }
  async function requestRemoteSlt() {
    if (
      sltBusy ||
      review.stage !== "review" ||
      !turnClip ||
      !turnClip.frames.length ||
      !neuralCaps.available ||
      !neuralCaps.supportedSignLanguages.includes(sign) ||
      turnClip.frames.length > neuralCaps.maxSltFrames
    )
      return;
    const turnId = turn.current;
    chatAbort.current?.abort();
    const controller = new AbortController();
    chatAbort.current = controller;
    setSltBusy(true);
    setNote("Requesting remote neural suggestion from bridge…");
    try {
      const res = await api<NeuralSLTResponse>(
        "neural-slt",
        {
          features: turnClip.frames.map((f) => f.features),
          sign_language: sign,
          written_script: script,
          has_arkit_face: turnClip.frames.some((f) => f.masks.hasArkitFace),
        },
        controller.signal,
      );
      if (turnId !== turn.current || controller.signal.aborted) return;
      if ((res.status === "ok" || res.status === "unsure") && res.text.trim()) {
        dispatch({ type: "suggest", text: res.text.trim() });
        setNote(
          `Remote neural suggestion (${Math.round(res.confidence * 100)}%, ${res.status}) — review and edit before confirming.`,
        );
      } else {
        setNote(res.message || "Remote neural recognizer did not produce a confident match.");
      }
    } catch {
      if (turnId === turn.current)
        setNote("Remote neural bridge unavailable; review or send your original recording.");
    } finally {
      if (turnId === turn.current) setSltBusy(false);
    }
  }
  async function askAI() {
    const confirmed = confirmedText(review);
    if (!confirmed || aiBusy) return;
    const id = turn.current,
      controller = new AbortController();
    chatAbort.current = controller;
    setAiBusy(true);
    setNote("");
    try {
      const reply = await api<{
        label: string;
        text: string;
        suggested_sign_plan: Plan;
      }>(
        "chat",
        {
          text: confirmed,
          confirmed_by_signer: true,
          sign_language: sign,
          spoken_language: spoken,
          written_script: script,
          known_phrases: [],
        },
        controller.signal,
      );
      if (id === turn.current)
        setMessages((m) => [
          ...m,
          {
            label: "AI assistant",
            text: reply.text,
            plan: reply.suggested_sign_plan,
          },
        ]);
    } catch {
      if (id === turn.current)
        setNote("AI bridge unavailable. Your confirmed message is still here.");
    } finally {
      if (id === turn.current) setAiBusy(false);
    }
  }
  function updateText(v: string) {
    setEdited(null);
    setText(v);
  }
  const risk =
    review.stage !== "idle" &&
    (highStakes(review.text) ||
      review.result.candidates.some((c) => c.entry.isHighStakes));
  return (
    <>
      <div className="intro intro-row">
        <div>
          <h1>Family chat</h1>
          <p>Captions and signs for the same conversation.</p>
        </div>
        <button
          type="button"
          className={showDocTranslator ? "primary" : undefined}
          aria-expanded={showDocTranslator}
          onClick={() => setShowDocTranslator((open) => !open)}
        >
          {showDocTranslator ? "Hide Multimodal Workbench" : "Multimodal Workbench"}
        </button>
      </div>
      {showDocTranslator && (
        <DocumentTranslator
          sign={sign}
          onClose={() => setShowDocTranslator(false)}
          onPlayClause={(clauseText, clauseSign) => {
            if (onSelectSign && (clauseSign === "hksl" || clauseSign === "csl" || clauseSign === "asl")) {
              onSelectSign(clauseSign);
            }
            updateText(clauseText);
          }}
        />
      )}
      <div className="grid family">
        <section className="card compose">
          <div className="direction">
            <span className="mark">F</span>Family → Signer
          </div>
          <h2>Write or speak</h2>
          <label>
            Your message
            <textarea
              rows={2}
              value={text}
              maxLength={2000}
              onChange={(e) => updateText(e.target.value)}
            />
          </label>
          <Microphone key={spoken} spoken={spoken} onText={updateText} />
          <div className="divider" />
          <label className="caption-label">
            Signer’s caption
            <textarea
              className="giant"
              rows={2}
              value={caption}
              maxLength={2000}
              onChange={(e) => {
                setEdited(e.target.value);
                setText(e.target.value);
              }}
            />
          </label>
          {llmSuggestion && (
            <div className="chips">
              <button
                type="button"
                onClick={() => {
                  setEdited(llmSuggestion);
                  setText(llmSuggestion);
                }}
              >
                AI phrasing suggestion: {llmSuggestion}
              </button>
            </div>
          )}
          {effectiveHighStakes && <Safety />}
          {!!plan.nmm_tags.length && (
            <p className="technical">{plan.nmm_tags.join(" ")}</p>
          )}
          {!!plan.fingerspelling_spans.length && (
            <p>
              Spell out ·{" "}
              {plan.fingerspelling_spans.map((v) => v.text).join(" · ")}
            </p>
          )}
          {plan.gloss_sequence.length > 0 && (
            <details>
              <summary>Sign plan</summary>
              <p>{plan.gloss_sequence.join(" · ")}</p>
            </details>
          )}
        </section>
        <section className="card playback">
          <h2>Sign playback</h2>
          {selectedPlayback.clips.length > 0 ? (
            <>
              <AvatarPlayer
                clip={selectedPlayback.clips[0]}
                sequence={selectedPlayback.clips}
                title={caption}
                badge={selectedPlayback.badge}
                steps={selectedPlayback.steps}
                auto={selectedPlayback.tier === "personal_clip"}
              />
              {selectedPlayback.tier === "neural_bilm" && (
                <p className="muted playback-note">
                  Neural sign generation preview from OpenDeaf-BiLM. Record
                  personal signs in Calibration studio for exact personal playback.
                </p>
              )}
              {selectedPlayback.tier === "composed_preview" &&
                playback.mode === "composed" && (
                  <p className="muted playback-note">
                    Illustrative gloss preview composed from the sign plan. Record
                    personal signs in Calibration studio to replace any sign.
                    {playback.unmappedGlosses.length > 0 &&
                      ` Still caption-only: ${playback.unmappedGlosses.join(", ")}.`}
                  </p>
                )}
            </>
          ) : selectedPlayback.tier === "blocked_high_stakes" ? (
            <div className="empty">
              <strong>Caption only · Safety guardrail</strong>
              <p>
                OpenDeaf never synthesizes approximate signs for medical,
                emergency, legal, financial, or prohibitive messages. Use the
                caption and verify with a human interpreter.
              </p>
            </div>
          ) : (
            <div className="empty">
              <strong>{selectedPlayback.badge}</strong>
              <p>
                {!neuralEligibility.eligible &&
                neuralEligibility.status !== "caption_only" &&
                neuralEligibility.reason
                  ? `${neuralEligibility.reason} Enroll the phrase in Calibration studio for personal playback.`
                  : "No matching signs in this message yet. Enroll the phrase in Calibration studio."}
              </p>
            </div>
          )}
        </section>
      </div>
      <section className="card reverse">
        <div className="direction teal">
          <span className="mark">S</span>Signer → Family / AI
        </div>
        <div className="reverse-grid">
          <div>
            <h2>Sign a reply</h2>
            <CameraTurn
              sign={sign}
              onStart={reset}
              onTurn={(c) => receive(c)}
            />
            <details open>
              <summary>Demo sign simulator</summary>
              <p className="muted">
                Illustrated family gestures with multilingual labels. Regional
                signs come from your own recordings.
              </p>
              <div className="chips">
                {starterPhrases.map((p) => (
                  <button
                    key={p.id}
                    onClick={() =>
                      receive({ clip: p.clips[0], original: null }, true)
                    }
                  >
                    {meaning(p, script)}
                  </button>
                ))}
              </div>
            </details>
          </div>
          <div className="review" aria-live="polite">
            <h3>
              {review.stage === "idle"
                ? "Signer confirmation"
                : review.stage === "confirmed"
                  ? "Confirmed by signer"
                  : review.result.status === "matched"
                    ? "Is this what you meant?"
                    : "I’m unsure — replay or send original video"}
            </h3>
            {review.stage === "idle" ? (
              <p>Record a turn or try a demo sign.</p>
            ) : (
              <>
                <p>
                  {review.result.status === "matched"
                    ? "Matched"
                    : review.result.status === "unsure"
                      ? "Similar signs"
                      : "No confident match"}{" "}
                  · Match score{" "}
                  {Math.round(review.result.confidenceScore * 100)}%
                </p>
                {review.result.candidates.length > 0 && (
                  <div className="chips">
                    {review.result.candidates.map((c) => (
                      <button
                        key={c.entry.id}
                        onClick={() => editReview(meaning(c.entry, script))}
                      >
                        {meaning(c.entry, script)}
                      </button>
                    ))}
                  </div>
                )}
                <label>
                  Meaning to confirm
                  <input
                    value={review.text}
                    maxLength={2000}
                    placeholder="Enter or select the intended meaning"
                    onChange={(e) => editReview(e.target.value)}
                  />
                </label>
                {risk && <Safety />}
                {originalURL ? (
                  <video
                    className="original"
                    controls
                    playsInline
                    src={originalURL}
                  />
                ) : (
                  turnClip && (
                    <details>
                      <summary>Replay captured sign</summary>
                      <AvatarPlayer compact clip={turnClip} />
                    </details>
                  )
                )}
                {neuralCaps.available &&
                  turnClip &&
                  turnClip.frames.length > neuralCaps.maxSltFrames && (
                    <p className="muted">
                      Recording exceeds the {neuralCaps.maxSltFrames}-frame
                      neural limit; kept on-device for original video review.
                    </p>
                  )}
                <div className="actions">
                  {neuralCaps.available &&
                    review.stage === "review" &&
                    turnClip &&
                    turnClip.frames.length > 0 &&
                    turnClip.frames.length <= neuralCaps.maxSltFrames &&
                    neuralCaps.supportedSignLanguages.includes(sign) && (
                      <>
                        <p className="muted">
                          Optional bridge translation sends up to{" "}
                          {neuralCaps.maxSltFrames} pose frames to{" "}
                          <code>
                            {typeof window !== "undefined"
                              ? `${window.location.origin}/api/neural-slt`
                              : "/api/neural-slt"}
                          </code>{" "}
                          only when clicked.
                        </p>
                        <button
                          disabled={sltBusy}
                          onClick={() => void requestRemoteSlt()}
                        >
                          {sltBusy
                            ? "Translating via bridge…"
                            : "Request remote neural suggestion (OpenDeaf-BiLM on bridge)"}
                        </button>
                      </>
                    )}
                  <button
                    className="primary"
                    disabled={
                      review.stage === "confirmed" || !review.text.trim()
                    }
                    onClick={() => {
                      if (review.stage === "review" && review.text.trim()) {
                        turn.current++;
                        chatAbort.current?.abort();
                        chatAbort.current = null;
                        setSltBusy(false);
                        dispatch({ type: "confirm" });
                        setMessages((m) => [
                          ...m,
                          {
                            label: "Signer · confirmed",
                            text: review.text.trim(),
                            clip: original,
                          },
                        ]);
                      }
                    }}
                  >
                    Confirm &amp; Send
                  </button>
                  <button
                    disabled={!confirmedText(review) || aiBusy}
                    onClick={() => void askAI()}
                  >
                    {aiBusy ? "Asking AI…" : "Ask AI (Confirmed Text Only)"}
                  </button>
                  <button
                    disabled={!original}
                    onClick={() =>
                      original &&
                      void shareOrDownload(
                        original,
                        "opendeaf-original." +
                          (original.type.includes("mp4") ? "mp4" : "webm"),
                      )
                    }
                  >
                    Send original clip
                  </button>
                  <button onClick={reset}>Retry</button>
                </div>
              </>
            )}
            {note && <p role="status">{note}</p>}
          </div>
        </div>
      </section>
      {messages.length > 0 && (
        <section className="card history">
          <h2>Conversation</h2>
          {messages.map((m, i) => (
            <article key={i}>
              <span>{m.label}</span>
              <p>{m.text}</p>
              {(highStakes(m.text) || m.plan?.is_high_stakes) && <Safety />}
              {m.clip && (
                <button
                  onClick={() =>
                    void shareOrDownload(
                      m.clip!,
                      "opendeaf-original." +
                        (m.clip!.type.includes("mp4") ? "mp4" : "webm"),
                      m.text,
                    )
                  }
                >
                  Share confirmed turn
                </button>
              )}
              {m.plan && (
                <button onClick={() => updateText(m.text)}>
                  Show in caption card
                </button>
              )}
            </article>
          ))}
        </section>
      )}
    </>
  );
}
