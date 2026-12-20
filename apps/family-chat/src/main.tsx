import { useEffect, useMemo, useRef, useState } from "react";
import { createRoot } from "react-dom/client";
import {
  PhraseBank,
  mergeWithStarterPhrases,
  openPhraseStore,
  starterPhrases,
} from "@opendeaf/phrase-match";
import { FamilyChat, type Message } from "./FamilyChat";
import { MultimodalStudio } from "./MultimodalWorkbench";
import { Studio } from "./Studio";
import { Inspector } from "./Inspector";
import { languages, type Spoken, type Script } from "./domain";
import "./style.css";

function Select<T extends string>({
  label,
  options,
  value,
  onChange,
}: {
  label: string;
  options: Record<T, string>;
  value: T;
  onChange: (v: T) => void;
}) {
  return (
    <label>
      {label}
      <select value={value} onChange={(e) => onChange(e.target.value as T)}>
        {Object.entries<string>(options as Record<string, string>).map(
          ([k, v]) => (
            <option key={k} value={k}>
              {v}
            </option>
          ),
        )}
      </select>
    </label>
  );
}
function App() {
  const [sign, setSign] = useState<keyof typeof languages.sign>("family"),
    [spoken, setSpoken] = useState<Spoken>("yue"),
    [script, setScript] = useState<Script>("zh-Hant-HK");
  const [tab, setTab] = useState("Multimodal studio"),
    [bank, setBank] = useState(() => new PhraseBank()),
    [ready, setReady] = useState(false),
    [error, setError] = useState("");
  const [messages, setMessages] = useState<Message[]>([]),
    [text, setText] = useState("食飯");
  const [last, setLast] = useState(starterPhrases[0].clips[0]);
  const store = useRef<Awaited<ReturnType<typeof openPhraseStore>> | null>(
    null,
  );
  useEffect(() => {
    let active = true;
    void openPhraseStore()
      .then(async (s) => {
        if (!active) {
          s.close();
          return;
        }
        store.current = s;
        const b = await s.load();
        if (active) {
          setBank(b);
          setReady(true);
        }
      })
      .catch(() =>
        setError(
          "The saved phrase bank could not be opened. Check browser storage access. Demo signs are available.",
        ),
      );
    return () => {
      active = false;
      store.current?.close();
    };
  }, []);
  const entries = useMemo(
    () => mergeWithStarterPhrases(bank.list(), starterPhrases),
    [bank],
  );
  async function save(next: PhraseBank) {
    if (!store.current || !ready)
      throw new Error("Local storage is unavailable.");
    await store.current.save(next);
    setBank(next);
  }
  return (
    <>
      <header>
        <div className="mast">
          <div className="brand">
            <span className="brand-symbol" aria-hidden="true">
              <i />
              <i />
              <i />
            </span>
            OpenDeaf
          </div>
          <div className="family-title">Multimodal Sign Translation Studio</div>
        </div>
        <div className="settings">
          <Select
            label="Sign language"
            options={languages.sign}
            value={sign}
            onChange={setSign}
          />
          <Select
            label="Spoken input"
            options={languages.spoken}
            value={spoken}
            onChange={setSpoken}
          />
          <Select
            label="Caption script"
            options={languages.script}
            value={script}
            onChange={setScript}
          />
        </div>
      </header>
      <main>
        <nav aria-label="Workspace">
          {["Multimodal studio", "Family chat", "Calibration studio", "Pose inspector"].map((v) => (
            <button
              key={v}
              aria-current={tab === v ? "page" : undefined}
              onClick={() => setTab(v)}
            >
              {v}
            </button>
          ))}
        </nav>
        {error && <p role="alert">{error}</p>}
        {tab === "Multimodal studio" && (
          <MultimodalStudio
            text={text}
            setText={setText}
            sign={sign}
            onSelectSign={(nextSign) => {
              if (nextSign in languages.sign) {
                setSign(nextSign as keyof typeof languages.sign);
              }
            }}
            spoken={spoken}
            script={script}
            entries={entries}
          />
        )}
        {tab === "Family chat" && (
          <FamilyChat
            text={text}
            setText={setText}
            messages={messages}
            setMessages={setMessages}
            key={sign + "-" + script}
            sign={sign}
            onSelectSign={(nextSign) => {
              if (nextSign in languages.sign) {
                setSign(nextSign as keyof typeof languages.sign);
              }
            }}
            spoken={spoken}
            script={script}
            entries={entries}
            onClip={setLast}
          />
        )}
        {tab === "Calibration studio" && (
          <Studio
            key={sign}
            sign={sign}
            script={script}
            bank={bank}
            save={save}
            available={ready}
          />
        )}
        {tab === "Pose inspector" && (
          <Inspector key={sign} sign={sign} last={last} onClip={setLast} />
        )}
      </main>
    </>
  );
}
createRoot(document.getElementById("root")!).render(<App />);
