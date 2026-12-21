"use client";

import { useEffect, useMemo, useRef, useState, useSyncExternalStore, type FormEvent, type ReactNode } from "react";
import { AnimatePresence, MotionConfig, animate, motion, type Variants } from "framer-motion";
import type { Client } from "@gradio/client";
import {
  AlertTriangle,
  ArrowRight,
  BadgeCheck,
  CornerDownLeft,
  Hash,
  History,
  Megaphone,
  Moon,
  Newspaper,
  Pause,
  Play,
  RefreshCw,
  ScanText,
  ShieldAlert,
  Sun,
  Type,
  X,
} from "lucide-react";

/* ────────────────────────────────────────────────────────────
   Types
   ──────────────────────────────────────────────────────────── */
interface PredictionResult {
  headline: string;
  prediction: string;
  confidence_scores: Record<string, number>;
}

interface HistoryItem {
  id: number;
  at: Date;
  result: PredictionResult;
  sample: boolean;
}

type Tone = "fraud" | "warn" | "safe" | "ai";
type ArtKind = "city" | "crowd" | "portrait" | "podium" | "globe" | "chart";

/* ────────────────────────────────────────────────────────────
   Config
   ──────────────────────────────────────────────────────────── */
/** Hugging Face Space that serves the classifier (Gradio). */
const HF_SPACE = process.env.NEXT_PUBLIC_HF_SPACE ?? "vishakhabhardwaj/headline-classifier-api";
/** Gradio endpoint name inside the Space. */
const PREDICT_ENDPOINT = "/predict";
const MAX_LEN = 280;
/** When the Space can't be reached, show a clearly labelled sample result from simple
 *  pattern rules instead of an error. Handy for offline UI work; keep it off in production. */
const USE_DEMO_FALLBACK = false;

/** Where new stories come from. Leave null to use the built-in sample pool below.
 *  Set it to a URL that returns JSON like [{ "headline": "...", "section": "..." }]
 *  (or { "articles": [{ "title": "...", "section": "..." }] }) to show real headlines. */
const FEED_URL: string | null = null;
/** How often a new story is added (ms) */
const NEW_STORY_MS = 9000;
/** Most stories kept on screen */
const MAX_FEED = 9;
/** How long a story keeps its "New" badge (ms) */
const NEW_BADGE_MS = 12000;

/** Sample headlines for the feed. All are made up for testing the classifier. */
const FEED_POOL: { headline: string; section: string }[] = [
  { headline: "Central bank holds interest rates steady for third month", section: "Economy" },
  { headline: "SHOCKING: Secret documents EXPOSED that they don't want you to see", section: "Politics" },
  { headline: "You won't believe what this celebrity did next!!!", section: "Entertainment" },
  { headline: "City council approves new budget for public transport", section: "Local" },
  { headline: "Doctors hate this one weird trick to lose belly fat", section: "Health" },
  { headline: "Scientists publish new study on rising ocean temperatures", section: "Science" },
  { headline: "Regional hospital opens new children's wing after two-year build", section: "Health" },
  { headline: "17 kitchen hacks that will blow your mind", section: "Lifestyle" },
  { headline: "Miracle drink cures all diseases in 3 days, experts silenced", section: "Health" },
  { headline: "Weather service issues flood watch for coastal districts", section: "Weather" },
  { headline: "This tiny town has a secret nobody talks about", section: "Travel" },
  { headline: "Tech company reports quarterly earnings slightly above forecasts", section: "Business" },
  { headline: "Government secretly replacing birds with drones, insider claims", section: "Politics" },
  { headline: "School district extends enrollment deadline by one week", section: "Education" },
  { headline: "She quit her job to travel and what happened next is unbelievable", section: "Lifestyle" },
  { headline: "Rail operator announces timetable changes for the winter season", section: "Travel" },
  { headline: "Banks will seize all savings accounts next week, leaked memo says", section: "Economy" },
  { headline: "Researchers map migration routes of endangered sea turtles", section: "Science" },
  { headline: "The truth about your morning coffee will shock you", section: "Health" },
  { headline: "Parliament committee begins review of proposed data privacy bill", section: "Politics" },
  { headline: "9 photos that prove the 90s were INSANE", section: "Entertainment" },
  { headline: "Local library launches free coding classes for teenagers", section: "Local" },
  { headline: "Moon landing footage EXPOSED as studio hoax by leaked tapes", section: "Science" },
  { headline: "Wheat prices dip as harvest forecasts improve", section: "Economy" },
  { headline: "Here's why everyone is suddenly talking about this one stock", section: "Business" },
  { headline: "Scientists confirm the earth will go dark for six days in March", section: "Science" },
];

interface FeedItem {
  id: number;
  headline: string;
  section: string;
  art: ArtKind;
  addedAt: number;
}

const SECTION_ART: Record<string, ArtKind> = {
  economy: "chart",
  business: "chart",
  local: "city",
  travel: "city",
  science: "globe",
  weather: "globe",
  politics: "podium",
  entertainment: "portrait",
  lifestyle: "portrait",
  health: "crowd",
  education: "crowd",
};

function toFeedItem(raw: { headline: string; section?: string }, id: number, addedAt: number): FeedItem {
  const section = raw.section?.trim() || "News";
  return { id, headline: raw.headline.trim(), section, art: SECTION_ART[section.toLowerCase()] ?? artFor(raw.headline), addedAt };
}

/** Accepts a plain array or { articles | items: [...] }, with "headline" or "title" fields */
function parseFeed(json: unknown): { headline: string; section?: string }[] {
  const obj = json as { articles?: unknown[]; items?: unknown[] };
  const list = (Array.isArray(json) ? json : obj?.articles ?? obj?.items ?? []) as Record<string, unknown>[];
  return list
    .map((it) => ({
      headline: String(it.headline ?? it.title ?? "").trim(),
      section: typeof it.section === "string" ? it.section : typeof it.category === "string" ? it.category : undefined,
    }))
    .filter((it) => it.headline.length > 0);
}

const INITIAL_FEED: FeedItem[] = FEED_POOL.slice(0, 6).map((f, i) => toFeedItem(f, i, 0));

function timeAgo(ms: number) {
  const s = Math.max(0, Math.round(ms / 1000));
  if (s < 5) return "just now";
  if (s < 60) return `${s}s ago`;
  const m = Math.round(s / 60);
  return m < 60 ? `${m}m ago` : `${Math.round(m / 60)}h ago`;
}

/* ────────────────────────────────────────────────────────────
   Client-side headline signals (pattern check, shown next to the model)
   ──────────────────────────────────────────────────────────── */
const TRIGGERS = [
  "you won't believe",
  "won't believe",
  "you'll never guess",
  "what happens next",
  "will blow your mind",
  "mind-blowing",
  "jaw-dropping",
  "one weird trick",
  "this one trick",
  "doctors hate",
  "they don't want you to",
  "the truth about",
  "here's why",
  "goes viral",
  "must see",
  "gone wrong",
  "shocking",
  "unbelievable",
  "miracle",
  "secret",
  "exposed",
  "insane",
  "stunning",
  "epic",
];

function findTriggers(text: string) {
  const lower = text.toLowerCase();
  const hits: { start: number; end: number }[] = [];
  for (const t of TRIGGERS) {
    let i = lower.indexOf(t);
    while (i !== -1) {
      const overlaps = hits.some((h) => i < h.end && i + t.length > h.start);
      if (!overlaps) hits.push({ start: i, end: i + t.length });
      i = lower.indexOf(t, i + t.length);
    }
  }
  return hits.sort((a, b) => a.start - b.start);
}

function headlineSignals(text: string) {
  const words = text.trim().split(/\s+/).filter(Boolean);
  const caps = words.filter((w) => w.replace(/[^A-Za-z]/g, "").length >= 3 && w === w.toUpperCase() && /[A-Z]/.test(w)).length;
  const punct = (text.match(/[!?]/g) ?? []).length;
  const listicle = /^\s*\d+\s/.test(text);
  const triggers = findTriggers(text).length;
  return { words: words.length, caps, punct, listicle, triggers };
}

/* ────────────────────────────────────────────────────────────
   Sample prediction (only when the backend can't be reached)
   ──────────────────────────────────────────────────────────── */
function samplePrediction(text: string): PredictionResult {
  const s = headlineSignals(text);
  const conspiracy = /secret|exposed|they don't want|miracle|cover.?up|hoax/i.test(text) ? 1 : 0;
  const click = 10 + s.triggers * 22 + s.punct * 7 + s.caps * 9 + (s.listicle ? 14 : 0);
  const fake = 6 + conspiracy * 34 + s.caps * 6;
  const real = Math.max(8, 90 - click - fake * 0.6);
  const total = click + fake + real;
  const scores = {
    Clickbait: +((click / total) * 100).toFixed(1),
    "Fake news": +((fake / total) * 100).toFixed(1),
    Credible: +((real / total) * 100).toFixed(1),
  };
  const prediction = Object.entries(scores).sort((a, b) => b[1] - a[1])[0][0];
  return { headline: text, prediction, confidence_scores: scores };
}

/* ────────────────────────────────────────────────────────────
   Label helpers
   ──────────────────────────────────────────────────────────── */
function labelTone(label: string): Tone {
  const l = label.toLowerCase();
  if (/fake|false|mis|disinfo|hoax|unreliable/.test(l)) return "fraud";
  if (/click|bait|sensation|satire/.test(l)) return "warn";
  if (/real|true|credible|legit|reliable|genuine|news$/.test(l)) return "safe";
  return "ai";
}

const TONE_COPY: Record<Tone, { title: string; note: string; icon: ReactNode }> = {
  fraud: { title: "Likely misinformation", note: "The model reads this as false or misleading content.", icon: <ShieldAlert className="h-5 w-5" /> },
  warn: { title: "Clickbait phrasing", note: "The wording is built to provoke a click more than to inform.", icon: <Megaphone className="h-5 w-5" /> },
  safe: { title: "Looks credible", note: "The phrasing reads like a standard news headline.", icon: <BadgeCheck className="h-5 w-5" /> },
  ai: { title: "Classified", note: "See the confidence breakdown for details.", icon: <ScanText className="h-5 w-5" /> },
};

const TONE_TEXT: Record<Tone, string> = {
  fraud: "text-[var(--fraud)]",
  warn: "text-[var(--warn)]",
  safe: "text-[var(--safe)]",
  ai: "text-[var(--ai)]",
};
const TONE_BG: Record<Tone, string> = {
  fraud: "bg-[var(--fraud-soft)] text-[var(--fraud)]",
  warn: "bg-[var(--warn-soft)] text-[var(--warn)]",
  safe: "bg-[var(--safe-soft)] text-[var(--safe)]",
  ai: "bg-[var(--ai-soft)] text-[var(--ai)]",
};
const TONE_BAR: Record<Tone, string> = {
  fraud: "bg-[var(--fraud)]",
  warn: "bg-[var(--warn)]",
  safe: "bg-[var(--safe)]",
  ai: "bg-[var(--ai)]",
};
/** Stamp ink stays readable on newsprint in both themes */
const STAMP_INK: Record<Tone, string> = { fraud: "#D7263D", warn: "#C46A00", safe: "#0B8A6F", ai: "#5B4BDB" };

/** Accepts 0–1 or 0–100 scores and returns 0–100, highest first. */
function normalizeScores(scores: Record<string, number>) {
  const entries = Object.entries(scores);
  const asPct = entries.some(([, v]) => v > 1);
  return entries.map(([k, v]) => [k, asPct ? v : v * 100] as [string, number]).sort((a, b) => b[1] - a[1]);
}

/** Picks a picture for any headline */
function artFor(text: string): ArtKind {
  const t = text.toLowerCase();
  if (/rate|market|bank|stock|econom|price|inflation|budget|tax/.test(t)) return "chart";
  if (/climate|ocean|science|space|planet|study|research|earth/.test(t)) return "globe";
  if (/minister|president|election|government|document|senate|court|policy|politic|leak/.test(t)) return "podium";
  if (/celebrity|star|actor|singer|influencer|doctor/.test(t)) return "portrait";
  if (/city|council|transport|traffic|local|housing|road/.test(t)) return "city";
  const kinds: ArtKind[] = ["crowd", "city", "portrait", "podium", "globe", "chart"];
  return kinds[hashString(t) % kinds.length];
}

/* ────────────────────────────────────────────────────────────
   Theme store: saved choice in localStorage, read with
   useSyncExternalStore (no setState inside an effect).
   Dark by default and on the server.
   ──────────────────────────────────────────────────────────── */
const THEME_KEY = "headline-theme";
const themeListeners = new Set<() => void>();
let memoryTheme: boolean | null = null; // used if localStorage is blocked

function readTheme(): boolean {
  try {
    const saved = localStorage.getItem(THEME_KEY);
    if (saved) return saved === "dark";
  } catch {
    /* storage unavailable */
  }
  return memoryTheme ?? true;
}

function writeTheme(dark: boolean) {
  memoryTheme = dark;
  try {
    localStorage.setItem(THEME_KEY, dark ? "dark" : "light");
  } catch {
    /* storage unavailable */
  }
  themeListeners.forEach((l) => l());
}

function subscribeTheme(onChange: () => void) {
  themeListeners.add(onChange);
  const onStorage = (e: StorageEvent) => {
    if (e.key === THEME_KEY) onChange();
  };
  window.addEventListener("storage", onStorage);
  return () => {
    themeListeners.delete(onChange);
    window.removeEventListener("storage", onStorage);
  };
}

/* ────────────────────────────────────────────────────────────
   Motion
   ──────────────────────────────────────────────────────────── */
const EASE = [0.16, 1, 0.3, 1] as const;
const fadeUp: Variants = {
  hidden: { opacity: 0, y: 14 },
  show: (i: number = 0) => ({ opacity: 1, y: 0, transition: { delay: 0.06 * i, duration: 0.6, ease: EASE } }),
};

/* ────────────────────────────────────────────────────────────
   Classifier (Hugging Face Space via @gradio/client)
   ──────────────────────────────────────────────────────────── */
let clientPromise: Promise<Client> | null = null;

/** Connects once and reuses the client. Loaded on demand so it stays out of the server bundle. */
function getClient(): Promise<Client> {
  if (!clientPromise) {
    clientPromise = import("@gradio/client")
      .then(({ Client }) => Client.connect(HF_SPACE))
      .catch((err) => {
        clientPromise = null; // let the next call retry
        throw err;
      });
  }
  return clientPromise;
}

/** Turns whatever the Space returns into a PredictionResult.
 *  Handles a dict with { prediction, confidence_scores }, a JSON string of that,
 *  or a gr.Label value { label, confidences: [{ label, confidence }] }. */
function toPrediction(raw: unknown, text: string): PredictionResult {
  let value = raw;
  if (typeof value === "string") {
    try {
      value = JSON.parse(value);
    } catch {
      return { headline: text, prediction: value as string, confidence_scores: {} };
    }
  }
  const obj = (value ?? {}) as Record<string, unknown>;

  if (typeof obj.prediction === "string") {
    return {
      headline: typeof obj.headline === "string" && obj.headline ? obj.headline : text,
      prediction: obj.prediction,
      confidence_scores: (obj.confidence_scores as Record<string, number>) ?? {},
    };
  }
  if (typeof obj.label === "string") {
    const list = Array.isArray(obj.confidences) ? (obj.confidences as { label: string; confidence: number }[]) : [];
    return {
      headline: text,
      prediction: obj.label,
      confidence_scores: Object.fromEntries(list.map((c) => [c.label, c.confidence])),
    };
  }
  throw new Error("Unexpected response shape from the Space");
}

/** Sends one headline to the classifier. Falls back to a labelled sample only if allowed. */
async function classify(text: string): Promise<{ data: PredictionResult; sample: boolean } | null> {
  try {
    const client = await getClient();
    const result = await client.predict(PREDICT_ENDPOINT, { text });
    const first = Array.isArray(result.data) ? result.data[0] : result.data;
    return { data: toPrediction(first, text), sample: false };
  } catch (err) {
    console.error("Error calling the Hugging Face Space:", err);
    if (!USE_DEMO_FALLBACK) return null;
    await new Promise((r) => setTimeout(r, 700));
    return { data: samplePrediction(text), sample: true };
  }
}

/* ────────────────────────────────────────────────────────────
   Page
   ──────────────────────────────────────────────────────────── */
export default function Home() {
  const dark = useSyncExternalStore(subscribeTheme, readTheme, () => true);
  const [headline, setHeadline] = useState("");
  const [result, setResult] = useState<PredictionResult | null>(null);
  const [isSample, setIsSample] = useState(false);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [history, setHistory] = useState<HistoryItem[]>([]);
  const historyId = useRef(0);
  const inputRef = useRef<HTMLTextAreaElement>(null);

  // Live feed
  const [feed, setFeed] = useState<FeedItem[]>(INITIAL_FEED);
  const [paused, setPaused] = useState(false);
  const [autoCheck, setAutoCheck] = useState(false);
  const [verdicts, setVerdicts] = useState<Record<string, { prediction: string; sample: boolean }>>({});
  const [checking, setChecking] = useState<Record<string, boolean>>({});
  const [now, setNow] = useState(0);
  const feedRef = useRef(feed);
  const autoCheckRef = useRef(autoCheck);
  const nextId = useRef(INITIAL_FEED.length);
  const poolIndex = useRef(INITIAL_FEED.length);

  useEffect(() => {
    feedRef.current = feed;
  }, [feed]);
  useEffect(() => {
    autoCheckRef.current = autoCheck;
  }, [autoCheck]);

  // Clock for "New" badges and "added 12s ago"
  useEffect(() => {
    const id = setInterval(() => setNow(Date.now()), 1000);
    return () => clearInterval(id);
  }, []);

  // Adds new stories on a timer (paused when the tab is hidden or the user pauses)
  useEffect(() => {
    if (paused) return;

    const checkInBackground = async (text: string) => {
      setChecking((c) => ({ ...c, [text]: true }));
      const out = await classify(text);
      setChecking((c) => {
        const next = { ...c };
        delete next[text];
        return next;
      });
      if (out) setVerdicts((v) => ({ ...v, [text]: { prediction: out.data.prediction, sample: out.sample } }));
    };

    const tick = async () => {
      if (document.hidden) return;
      const seen = new Set(feedRef.current.map((f) => f.headline));
      let incoming: { headline: string; section?: string }[] = [];

      if (FEED_URL) {
        try {
          const res = await fetch(FEED_URL);
          if (!res.ok) throw new Error(`HTTP ${res.status}`);
          incoming = parseFeed(await res.json());
        } catch (err) {
          console.error("Feed fetch failed:", err);
          return;
        }
      } else {
        for (let tries = 0; tries < FEED_POOL.length; tries++) {
          const candidate = FEED_POOL[poolIndex.current % FEED_POOL.length];
          poolIndex.current += 1;
          if (!seen.has(candidate.headline)) {
            incoming = [candidate];
            break;
          }
        }
      }

      const stamp = Date.now();
      const fresh = incoming
        .filter((it) => !seen.has(it.headline.trim()))
        .slice(0, 3)
        .map((it) => toFeedItem(it, nextId.current++, stamp));
      if (!fresh.length) return;

      setFeed((prev) => [...fresh, ...prev].slice(0, MAX_FEED));
      if (autoCheckRef.current) fresh.forEach((f) => checkInBackground(f.headline));
    };

    const id = setInterval(tick, NEW_STORY_MS);
    return () => clearInterval(id);
  }, [paused]);

  // Grow the input with its content
  useEffect(() => {
    const el = inputRef.current;
    if (!el) return;
    el.style.height = "auto";
    el.style.height = `${el.scrollHeight}px`;
  }, [headline]);

  const toggleTheme = () => writeTheme(!dark);

  const analyze = async (raw: string) => {
    const text = raw.trim();
    if (!text || loading) return;

    setLoading(true);
    setError(null);
    const out = await classify(text);
    if (out) {
      const { data, sample } = out;
      setResult(data);
      setIsSample(sample);
      setVerdicts((v) => ({ ...v, [data.headline]: { prediction: data.prediction, sample } }));
      historyId.current += 1;
      const item = { id: historyId.current, at: new Date(), result: data, sample };
      setHistory((h) => [item, ...h.filter((x) => x.result.headline !== data.headline)].slice(0, 8));
    } else {
      setError(`Couldn't get a prediction from the Hugging Face Space ${HF_SPACE}. It may be waking up; try again in a moment.`);
    }
    setLoading(false);
  };

  const onSubmit = (e?: FormEvent) => {
    e?.preventDefault();
    analyze(headline);
  };

  const analyzeFromFeed = (text: string) => {
    setHeadline(text);
    document.getElementById("composer")?.scrollIntoView({ behavior: "smooth", block: "center" });
    analyze(text);
  };

  const scores = useMemo(() => (result ? normalizeScores(result.confidence_scores) : []), [result]);
  const tone = result ? labelTone(result.prediction) : "ai";
  const top = scores[0]?.[1] ?? 0;
  const analyzedText = result?.headline || "";
  const verdictFor = (text: string) => verdicts[text]?.prediction;

  return (
    <MotionConfig reducedMotion="user">
      <div className={`${dark ? "theme-dark" : "theme-light"} font-sans min-h-screen bg-[var(--bg)] text-[var(--ink)] antialiased transition-colors duration-300`}>
        <GlobalStyles />
        <div aria-hidden className="dot-grid pointer-events-none fixed inset-0" />

        {/* ── Top bar ──────────────────────────────── */}
        <header className="frosted sticky top-0 z-30 border-b border-[var(--line)]">
          <div className="mx-auto flex h-16 max-w-6xl items-center justify-between gap-3 px-4 sm:px-6">
            <div className="flex items-center gap-3">
              <LogoMark />
              <div className="leading-tight">
                <p className="text-[15px] font-semibold tracking-tight">Headline Credibility</p>
                <p className="font-mono text-[10px] uppercase tracking-[0.14em] text-[var(--muted)]">Fake news · clickbait classifier</p>
              </div>
            </div>
            <div className="flex items-center gap-2">
              <span className="hidden items-center gap-2 rounded-full border border-[var(--line)] px-3 py-1.5 font-mono text-[11px] text-[var(--muted)] sm:inline-flex">
                <StatusDot state={loading ? "busy" : isSample ? "warn" : "ok"} />
                {HF_SPACE}
              </span>
              <button
                onClick={toggleTheme}
                aria-label={dark ? "Switch to light mode" : "Switch to dark mode"}
                className="grid h-9 w-9 place-items-center rounded-lg border border-[var(--line)] text-[var(--muted)] transition hover:bg-[var(--hover)] hover:text-[var(--ink)]"
              >
                <AnimatePresence mode="wait" initial={false}>
                  <motion.span
                    key={dark ? "moon" : "sun"}
                    initial={{ rotate: -60, opacity: 0 }}
                    animate={{ rotate: 0, opacity: 1 }}
                    exit={{ rotate: 60, opacity: 0 }}
                    transition={{ duration: 0.25 }}
                  >
                    {dark ? <Moon className="h-4 w-4" /> : <Sun className="h-4 w-4" />}
                  </motion.span>
                </AnimatePresence>
              </button>
            </div>
          </div>
        </header>

        <main className="relative mx-auto max-w-6xl space-y-5 p-4 sm:p-6">
          {/* ── Hero: composer + clipping collage ───── */}
          <motion.section initial="hidden" animate="show" variants={fadeUp} className="hero relative overflow-hidden rounded-2xl border border-[var(--line)]">
            <div className="relative grid gap-10 px-5 pb-8 pt-10 text-[#E8ECF4] sm:px-10 sm:pt-14 lg:grid-cols-[1.15fr_1fr] lg:items-center lg:pb-12">
              <div id="composer" className="min-w-0">
                <p className="flex items-center gap-2 font-mono text-[11px] uppercase tracking-[0.16em] text-white/55">
                  <Newspaper className="h-3.5 w-3.5" /> The headline desk
                </p>
                <h1 className="font-serif mt-3 text-[38px] font-medium leading-[1.02] tracking-tight sm:text-[54px]">
                  Is this headline <em className="text-[#FF8A96]">news</em>, or <em className="text-[#F5B544]">bait</em>?
                </h1>
                <p className="mt-4 max-w-md text-[15px] text-white/60">
                  Paste a headline to check it for clickbait phrasing and signs of misinformation.
                </p>

                <form onSubmit={onSubmit} className="composer mt-7 rounded-2xl p-2">
                  <div className="flex flex-col gap-2 sm:flex-row sm:items-end">
                    <div className="relative flex-1">
                      <textarea
                        ref={inputRef}
                        value={headline}
                        onChange={(e) => setHeadline(e.target.value.slice(0, MAX_LEN))}
                        onKeyDown={(e) => {
                          if (e.key === "Enter" && !e.shiftKey) {
                            e.preventDefault();
                            onSubmit();
                          }
                        }}
                        rows={2}
                        placeholder="e.g., You won't believe what happens next…"
                        aria-label="Headline"
                        className="block max-h-48 min-h-[84px] w-full resize-none overflow-y-auto bg-transparent py-3.5 pb-8 pl-4 pr-10 text-[17px] leading-snug text-white placeholder:text-white/35 focus:outline-none"
                      />
                      <div className="pointer-events-none absolute bottom-2 left-4 right-4 flex items-center justify-between font-mono text-[10px] text-white/40">
                        <span>{headline.trim() ? headline.trim().split(/\s+/).length : 0} words</span>
                        <span>
                          {headline.length}/{MAX_LEN}
                        </span>
                      </div>
                      {headline && (
                        <button
                          type="button"
                          onClick={() => {
                            setHeadline("");
                            inputRef.current?.focus();
                          }}
                          aria-label="Clear"
                          className="absolute right-2 top-2.5 grid h-7 w-7 place-items-center rounded-md text-white/45 transition hover:bg-white/10 hover:text-white"
                        >
                          <X className="h-4 w-4" />
                        </button>
                      )}
                    </div>
                    <button
                      type="submit"
                      disabled={loading || !headline.trim()}
                      className="ai-btn inline-flex h-12 shrink-0 items-center justify-center gap-2 rounded-xl px-5 text-[15px] font-medium text-white transition disabled:cursor-not-allowed disabled:opacity-40"
                    >
                      {loading ? <RefreshCw className="h-4 w-4 animate-spin" /> : <ScanText className="h-4 w-4" />}
                      {loading ? "Analyzing" : "Analyze"}
                      {!loading && (
                        <kbd className="ml-1 hidden items-center rounded border border-white/25 px-1 py-0.5 text-white/70 sm:inline-flex">
                          <CornerDownLeft className="h-3 w-3" />
                        </kbd>
                      )}
                    </button>
                  </div>
                </form>
              </div>

              <ClippingCollage dark={dark} />
            </div>

            <Ticker items={feed.map((f) => ({ section: f.section, headline: f.headline, verdict: verdictFor(f.headline) }))} />
          </motion.section>

          <AnimatePresence>
            {(error || isSample) && (
              <motion.div initial={{ opacity: 0, height: 0 }} animate={{ opacity: 1, height: "auto" }} exit={{ opacity: 0, height: 0 }} className="overflow-hidden">
                <div className="flex items-start gap-2.5 rounded-xl border border-[var(--warn-line)] bg-[var(--warn-soft)] px-4 py-2.5 text-[13px] text-[var(--warn)]">
                  <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" />
                  <span>
                    {error ?? (
                      <>
                        Can&apos;t reach the Space <code className="font-mono text-xs">{HF_SPACE}</code>, so results are samples from simple
                        pattern rules, not your model.
                      </>
                    )}
                  </span>
                </div>
              </motion.div>
            )}
          </AnimatePresence>

          {/* ── Results ─────────────────────────────── */}
          <div className="grid grid-cols-1 gap-5 lg:grid-cols-3 [&>*]:min-w-0">
            <div className="space-y-5 lg:col-span-2">
              <AnimatePresence mode="wait">
                {loading ? (
                  <motion.div key="loading" initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }} className="panel grid gap-6 rounded-2xl p-6 sm:grid-cols-[1fr_240px]">
                    <div className="space-y-4">
                      <div className="shimmer h-4 w-32 rounded" />
                      <div className="shimmer h-9 w-56 rounded" />
                      <div className="shimmer h-16 w-full rounded-xl" />
                    </div>
                    <div className="shimmer h-56 rounded-xl" />
                  </motion.div>
                ) : result ? (
                  <motion.div key={`r-${history[0]?.id ?? 0}`} initial="hidden" animate="show" className="space-y-5">
                    {/* verdict + article preview */}
                    <motion.section variants={fadeUp} custom={0} className={`panel verdict verdict-${tone} relative overflow-hidden rounded-2xl`}>
                      <div className="grid gap-6 p-6 sm:grid-cols-[1fr_250px]">
                        <div className="min-w-0">
                          <div className="flex flex-wrap items-center gap-2">
                            <span className={`grid h-9 w-9 place-items-center rounded-xl ${TONE_BG[tone]}`}>{TONE_COPY[tone].icon}</span>
                            <span className="font-mono text-[11px] uppercase tracking-[0.14em] text-[var(--muted)]">Verdict</span>
                            {isSample && <span className="rounded-md bg-[var(--warn-soft)] px-1.5 py-0.5 font-mono text-[10px] uppercase text-[var(--warn)]">Sample</span>}
                          </div>
                          <div className="mt-3 flex items-center gap-4">
                            <h2 className={`text-[30px] font-semibold leading-tight tracking-tight sm:text-[36px] ${TONE_TEXT[tone]}`}>{result.prediction}</h2>
                            <ConfidenceRing value={top} tone={tone} />
                          </div>
                          <p className="mt-1 text-sm text-[var(--muted)]">
                            {TONE_COPY[tone].title}. {TONE_COPY[tone].note}
                          </p>
                          <div className="mt-5 border-t border-[var(--line)] pt-4">
                            <p className="mb-2 font-mono text-[10px] uppercase tracking-[0.14em] text-[var(--muted)]">Flagged phrasing</p>
                            <HighlightedHeadline text={analyzedText} />
                          </div>
                        </div>
                        <ArticlePreview headline={analyzedText} stamp={result.prediction} tone={tone} dark={dark} />
                      </div>
                    </motion.section>

                    {/* breakdown */}
                    <motion.section variants={fadeUp} custom={1} className="panel rounded-2xl">
                      <PanelHeader title="Confidence breakdown" description="Model probability for each class" />
                      <div className="space-y-4 p-6">
                        {scores.map(([label, score], i) => {
                          const t = labelTone(label);
                          return (
                            <div key={label}>
                              <div className="mb-1.5 flex items-baseline justify-between text-[13px]">
                                <span className="flex items-center gap-2">
                                  <span className={`h-1.5 w-1.5 rounded-full ${TONE_BAR[t]}`} />
                                  {label}
                                  {i === 0 && <span className={`rounded px-1.5 py-0.5 font-mono text-[10px] uppercase ${TONE_BG[t]}`}>top</span>}
                                </span>
                                <span className="font-mono tabular-nums">
                                  <AnimatedNumber value={score} decimals={1} />%
                                </span>
                              </div>
                              <div className="h-2 overflow-hidden rounded-full bg-[var(--track)]">
                                <motion.div
                                  className={`h-full rounded-full ${TONE_BAR[t]} ${i === 0 ? "" : "opacity-60"}`}
                                  initial={{ width: 0 }}
                                  animate={{ width: `${Math.min(100, score)}%` }}
                                  transition={{ duration: 0.9, delay: 0.15 + i * 0.08, ease: EASE }}
                                />
                              </div>
                            </div>
                          );
                        })}
                      </div>
                    </motion.section>
                  </motion.div>
                ) : (
                  <motion.section key="empty" initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }} className="panel grid items-center gap-6 rounded-2xl p-6 sm:grid-cols-[1fr_250px]">
                    <div>
                      <p className="font-mono text-[11px] uppercase tracking-[0.14em] text-[var(--muted)]">Verdict</p>
                      <p className="font-serif mt-2 text-[28px] leading-tight">Nothing on the desk yet.</p>
                      <p className="mt-2 max-w-sm text-[13px] text-[var(--muted)]">
                        Paste a headline above, or pick a story from the feed below, and the verdict will be stamped here.
                      </p>
                    </div>
                    <ArticlePreview headline="Your headline will appear here" dark={dark} placeholder />
                  </motion.section>
                )}
              </AnimatePresence>
            </div>

            {/* side column */}
            <div className="space-y-5">
              <SignalsPanel text={analyzedText || headline} live={!analyzedText} />
              <HistoryPanel
                items={history}
                dark={dark}
                onPick={(item) => {
                  setResult(item.result);
                  setIsSample(item.sample);
                  setHeadline(item.result.headline);
                }}
              />
            </div>
          </div>

          {/* ── Live feed ───────────────────────────── */}
          <section id="feed" className="pt-6">
            <div className="mb-5 flex flex-wrap items-end justify-between gap-4">
              <div>
                <p className="flex items-center gap-2 font-mono text-[11px] uppercase tracking-[0.14em] text-[var(--muted)]">
                  <span className="relative flex h-2 w-2">
                    {!paused && <span className="absolute inline-flex h-full w-full animate-ping rounded-full bg-[var(--fraud)] opacity-70" />}
                    <span className={`relative inline-flex h-2 w-2 rounded-full ${paused ? "bg-[var(--muted)]" : "bg-[var(--fraud)]"}`} />
                  </span>
                  {paused ? "Feed paused" : FEED_URL ? "Live feed" : "Live sample feed"}
                </p>
                <h2 className="font-serif mt-2 text-[30px] leading-tight sm:text-[36px]">Stories as they come in</h2>
                <p className="mt-1.5 max-w-md text-[13px] text-[var(--muted)]">
                  {FEED_URL
                    ? "New headlines from your feed appear here. Click any card to run it through the classifier."
                    : `A new made-up headline arrives every ${Math.round(NEW_STORY_MS / 1000)} seconds. Click any card to run it through the classifier.`}
                </p>
              </div>

              <div className="flex flex-wrap items-center gap-2">
                <label className="flex cursor-pointer items-center gap-2.5 rounded-lg border border-[var(--line)] px-3 py-2 text-[13px] transition hover:bg-[var(--hover)]">
                  <span className="relative inline-flex">
                    <input
                      type="checkbox"
                      checked={autoCheck}
                      onChange={(e) => setAutoCheck(e.target.checked)}
                      className="peer sr-only"
                    />
                    <span className="h-5 w-9 rounded-full bg-[var(--track)] ring-1 ring-[var(--line-strong)] transition peer-checked:bg-[var(--ai)] peer-focus-visible:ring-2 peer-focus-visible:ring-[var(--ai)]" />
                    <span className="absolute left-0.5 top-0.5 h-4 w-4 rounded-full bg-white shadow transition-transform peer-checked:translate-x-4" />
                  </span>
                  Auto-check new stories
                </label>
                <button
                  onClick={() => setPaused((p) => !p)}
                  className="inline-flex items-center gap-2 rounded-lg border border-[var(--line)] px-3 py-2 text-[13px] transition hover:bg-[var(--hover)]"
                  aria-pressed={paused}
                >
                  {paused ? <Play className="h-3.5 w-3.5" /> : <Pause className="h-3.5 w-3.5" />}
                  {paused ? "Resume" : "Pause"}
                </button>
              </div>
            </div>

            <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-3">
              <AnimatePresence initial={false}>
                {feed.map((f) => (
                  <FeedCard
                    key={f.id}
                    item={f}
                    dark={dark}
                    verdict={verdictFor(f.headline)}
                    sample={!!verdicts[f.headline]?.sample}
                    checking={!!checking[f.headline]}
                    isNew={f.addedAt > 0 && now - f.addedAt < NEW_BADGE_MS}
                    ago={f.addedAt > 0 && now > 0 ? timeAgo(now - f.addedAt) : null}
                    busy={loading}
                    active={analyzedText === f.headline}
                    onAnalyze={() => analyzeFromFeed(f.headline)}
                  />
                ))}
              </AnimatePresence>
            </div>
          </section>

          <footer className="flex flex-wrap items-center justify-between gap-2 pt-4 font-mono text-[11px] text-[var(--muted)]">
            <span>{PREDICT_ENDPOINT} · huggingface.co/spaces/{HF_SPACE}</span>
            <span>Images are generated illustrations</span>
          </footer>
        </main>
      </div>
    </MotionConfig>
  );
}

/* ────────────────────────────────────────────────────────────
   News visuals
   ──────────────────────────────────────────────────────────── */
function ClippingCollage({ dark }: { dark: boolean }) {
  const clips = [
    { f: INITIAL_FEED[0], rot: 6, x: "44%", y: "0%", w: "54%", stamp: "Real?", tone: "safe" as Tone, delay: 0.2 },
    { f: INITIAL_FEED[1], rot: -6, x: "0%", y: "12%", w: "52%", stamp: "Fake?", tone: "fraud" as Tone, delay: 0.35 },
    { f: INITIAL_FEED[2], rot: 2, x: "30%", y: "46%", w: "56%", stamp: "Bait?", tone: "warn" as Tone, delay: 0.5 },
  ];
  return (
    <div className="relative hidden h-[440px] lg:block" aria-hidden>
      {clips.map((c, i) => (
        <motion.div
          key={c.f.headline}
          className="absolute"
          style={{ left: c.x, top: c.y, width: c.w, zIndex: i + 1 }}
          initial={{ opacity: 0, y: 40, rotate: c.rot * 2 }}
          animate={{ opacity: 1, y: 0, rotate: c.rot }}
          transition={{ delay: c.delay, duration: 0.9, ease: EASE }}
        >
          <motion.div
            animate={{ y: [0, -6, 0] }}
            transition={{ duration: 6 + i, repeat: Infinity, ease: "easeInOut", delay: i * 0.8 }}
            whileHover={{ scale: 1.03, rotate: 0 }}
            className="clipping rounded-[6px] p-2.5 shadow-[0_30px_60px_-20px_rgba(0,0,0,0.7)]"
          >
            <div className="relative aspect-[16/10] overflow-hidden rounded-[3px]">
              <NewsArt kind={c.f.art} seed={c.f.headline} dark={dark} />
              <Stamp label={c.stamp} tone={c.tone} className="absolute bottom-2 right-2" delay={c.delay + 0.6} />
            </div>
            <p className="mt-2 font-mono text-[9px] uppercase tracking-[0.16em] text-[#6B6559]">{c.f.section}</p>
            <p className="font-serif mt-0.5 line-clamp-2 text-[15px] font-medium leading-snug text-[#16181D]">{c.f.headline}</p>
          </motion.div>
        </motion.div>
      ))}
    </div>
  );
}

function Ticker({ items }: { items: { section: string; headline: string; verdict?: string }[] }) {
  const row = [...items, ...items];
  return (
    <div className="relative flex items-center overflow-hidden border-t border-white/10 bg-black/30 text-[13px] text-white/75">
      <span className="z-10 flex shrink-0 items-center gap-2 bg-[#E5354B] px-4 py-2.5 font-mono text-[11px] font-medium uppercase tracking-[0.14em] text-white">
        <span className="relative flex h-1.5 w-1.5">
          <span className="absolute inline-flex h-full w-full animate-ping rounded-full bg-white opacity-75" />
          <span className="relative inline-flex h-1.5 w-1.5 rounded-full bg-white" />
        </span>
        Feed
      </span>
      <div className="ticker-mask relative flex-1 overflow-hidden">
        <div className="ticker flex w-max gap-10 py-2.5 pl-6">
          {row.map((it, i) => {
            const t = it.verdict ? labelTone(it.verdict) : null;
            return (
              <span key={i} className="flex shrink-0 items-center gap-2.5 whitespace-nowrap">
                <span className="font-mono text-[10px] uppercase tracking-[0.14em] text-white/40">{it.section}</span>
                <span className="font-serif text-[14px] text-white/85">{it.headline}</span>
                {t && (
                  <span className="rounded px-1.5 py-0.5 font-mono text-[10px] uppercase" style={{ color: STAMP_INK[t], background: "rgba(255,255,255,0.9)" }}>
                    {it.verdict}
                  </span>
                )}
              </span>
            );
          })}
        </div>
      </div>
    </div>
  );
}

function ArticlePreview({
  headline,
  stamp,
  tone = "ai",
  dark,
  placeholder,
}: {
  headline: string;
  stamp?: string;
  tone?: Tone;
  dark: boolean;
  placeholder?: boolean;
}) {
  return (
    <div className={`clipping relative rounded-xl p-3 ${placeholder ? "opacity-70" : ""}`}>
      <div className="relative aspect-[4/3] overflow-hidden rounded-md">
        <NewsArt kind={placeholder ? "crowd" : artFor(headline)} seed={headline} dark={dark} />
        {stamp && <Stamp label={stamp} tone={tone} className="absolute bottom-3 right-3" big delay={0.35} />}
      </div>
      <div className="mt-3 flex items-center justify-between font-mono text-[9px] uppercase tracking-[0.16em] text-[#6B6559]">
        <span>Article preview</span>
        <span>{placeholder ? "—" : `${headline.split(/\s+/).filter(Boolean).length} words`}</span>
      </div>
      <p className={`font-serif mt-1 line-clamp-3 text-[17px] font-medium leading-snug ${placeholder ? "text-[#8D877B]" : "text-[#16181D]"}`}>{headline}</p>
      <div className="mt-3 space-y-1.5">
        <div className="h-1.5 w-full rounded-full bg-[#16181D]/10" />
        <div className="h-1.5 w-4/5 rounded-full bg-[#16181D]/10" />
      </div>
    </div>
  );
}

function FeedCard({
  item,
  dark,
  verdict,
  sample,
  checking,
  isNew,
  ago,
  busy,
  active,
  onAnalyze,
}: {
  item: FeedItem;
  dark: boolean;
  verdict?: string;
  sample: boolean;
  checking: boolean;
  isNew: boolean;
  ago: string | null;
  busy: boolean;
  active: boolean;
  onAnalyze: () => void;
}) {
  const tone = verdict ? labelTone(verdict) : null;
  return (
    <motion.article
      layout
      initial={{ opacity: 0, y: -18, scale: 0.96 }}
      animate={{ opacity: 1, y: 0, scale: 1 }}
      exit={{ opacity: 0, scale: 0.94, transition: { duration: 0.3 } }}
      transition={{ type: "spring", stiffness: 260, damping: 28 }}
      className={`panel group relative overflow-hidden rounded-2xl transition-[border-color,box-shadow] hover:border-[var(--line-strong)] ${
        active ? "ring-2 ring-[var(--ai)]" : isNew ? "new-card" : ""
      }`}
    >
      <button onClick={onAnalyze} disabled={busy} className="block w-full text-left disabled:cursor-wait">
        <div className="relative aspect-[16/9] overflow-hidden">
          <div className="absolute inset-0 transition-transform duration-[1200ms] ease-out group-hover:scale-[1.05]">
            <NewsArt kind={item.art} seed={item.headline} dark={dark} />
          </div>
          <span className="absolute left-3 top-3 rounded-md bg-[#16181D]/85 px-2 py-1 font-mono text-[10px] uppercase tracking-[0.14em] text-white">
            {item.section}
          </span>
          <AnimatePresence>
            {isNew && (
              <motion.span
                initial={{ opacity: 0, scale: 0.6 }}
                animate={{ opacity: 1, scale: 1 }}
                exit={{ opacity: 0, scale: 0.6 }}
                className="absolute right-3 top-3 inline-flex items-center gap-1.5 rounded-md bg-[#E5354B] px-2 py-1 font-mono text-[10px] font-medium uppercase tracking-[0.14em] text-white shadow-[0_0_16px_rgba(229,53,75,0.6)]"
              >
                <span className="h-1.5 w-1.5 animate-pulse rounded-full bg-white" />
                New
              </motion.span>
            )}
          </AnimatePresence>
          {checking && (
            <span className="absolute bottom-3 right-3 inline-flex items-center gap-1.5 rounded-md bg-[#16181D]/85 px-2 py-1 font-mono text-[10px] uppercase tracking-[0.14em] text-white">
              <RefreshCw className="h-3 w-3 animate-spin" /> Checking
            </span>
          )}
          <AnimatePresence>{verdict && tone && !checking && <Stamp key={verdict} label={verdict} tone={tone} className="absolute bottom-3 right-3" />}</AnimatePresence>
        </div>
        <div className="p-4">
          <p className="font-serif line-clamp-2 min-h-[2.6em] text-[18px] leading-snug">{item.headline}</p>
          <div className="mt-4 flex items-center justify-between text-[12px]">
            <span className="font-mono text-[var(--muted)]">
              {ago ? `Added ${ago}` : verdict ? "Analyzed" : "Not analyzed"}
              {verdict && sample && <span className="text-[var(--warn)]"> · sample result</span>}
            </span>
            <span className="inline-flex items-center gap-1 font-medium text-[var(--ai)]">
              {verdict ? "Re-run" : "Analyze"}
              <ArrowRight className="h-3.5 w-3.5 transition-transform group-hover:translate-x-0.5" />
            </span>
          </div>
        </div>
      </button>
    </motion.article>
  );
}

function Stamp({ label, tone, className = "", big, delay = 0.1 }: { label: string; tone: Tone; className?: string; big?: boolean; delay?: number }) {
  return (
    <motion.span
      initial={{ scale: 1.9, opacity: 0, rotate: -20 }}
      animate={{ scale: 1, opacity: 1, rotate: -9 }}
      exit={{ opacity: 0 }}
      transition={{ delay, type: "spring", stiffness: 380, damping: 18 }}
      className={`stamp pointer-events-none inline-block whitespace-nowrap rounded-[4px] font-mono font-bold uppercase ${big ? "px-3 py-1.5 text-[17px] tracking-[0.16em]" : "px-2.5 py-1 text-[13px] tracking-[0.14em]"} ${className}`}
      style={{ color: STAMP_INK[tone], borderColor: STAMP_INK[tone] }}
    >
      {label}
    </motion.span>
  );
}

/* ────────────────────────────────────────────────────────────
   NewsArt: halftone "newspaper photo" generated on canvas.
   A small grayscale scene is drawn off-screen, then re-printed
   as ink dots on newsprint. No external images needed.
   ──────────────────────────────────────────────────────────── */
function NewsArt({ kind, seed, dark }: { kind: ArtKind; seed: string; dark: boolean }) {
  const ref = useRef<HTMLCanvasElement>(null);

  useEffect(() => {
    const canvas = ref.current;
    const ctx = canvas?.getContext("2d");
    if (!canvas || !ctx) return;

    const render = () => {
      const rect = canvas.getBoundingClientRect();
      const w = rect.width;
      const h = rect.height;
      if (!w || !h) return;
      const dpr = Math.min(2, window.devicePixelRatio || 1);
      canvas.width = Math.round(w * dpr);
      canvas.height = Math.round(h * dpr);
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

      const cell = Math.max(3.2, Math.min(w, h) / 46);
      const gw = Math.ceil(w / cell) + 1;
      const gh = Math.ceil(h / cell) + 1;
      const off = document.createElement("canvas");
      off.width = gw;
      off.height = gh;
      const octx = off.getContext("2d");
      if (!octx) return;
      drawScene(octx, gw, gh, kind, mulberry32(hashString(`${kind}:${seed}`)));
      const px = octx.getImageData(0, 0, gw, gh).data;

      ctx.fillStyle = dark ? "#DDD6C6" : "#EEE8DA";
      ctx.fillRect(0, 0, w, h);
      ctx.fillStyle = "#1A1B1F";
      for (let y = 0; y < gh; y++) {
        for (let x = 0; x < gw; x++) {
          const lum = px[(y * gw + x) * 4] / 255;
          const ink = Math.pow(1 - lum, 0.9);
          const r = Math.min(cell * 0.62, Math.sqrt(ink) * cell * 0.58);
          if (r < 0.25) continue;
          ctx.beginPath();
          ctx.arc(x * cell + (y % 2 ? cell / 2 : 0), y * cell, r, 0, Math.PI * 2);
          ctx.fill();
        }
      }
      // paper speckle
      const rand = mulberry32(hashString(seed));
      ctx.fillStyle = "rgba(26,27,31,0.18)";
      for (let i = 0; i < (w * h) / 900; i++) ctx.fillRect(rand() * w, rand() * h, 1, 1);
    };

    render();
    const ro = new ResizeObserver(render);
    ro.observe(canvas);
    return () => ro.disconnect();
  }, [kind, seed, dark]);

  return <canvas ref={ref} className="block h-full w-full" aria-hidden />;
}

function drawScene(c: CanvasRenderingContext2D, w: number, h: number, kind: ArtKind, rand: () => number) {
  const g = (v: number) => `rgb(${v | 0},${v | 0},${v | 0})`;
  const m = Math.min(w, h);
  const vgrad = (top: number, bottom: number) => {
    const lg = c.createLinearGradient(0, 0, 0, h);
    lg.addColorStop(0, g(top));
    lg.addColorStop(1, g(bottom));
    c.fillStyle = lg;
    c.fillRect(0, 0, w, h);
  };
  const glow = (x: number, y: number, r: number, a: number) => {
    const rg = c.createRadialGradient(x, y, 0, x, y, r);
    rg.addColorStop(0, `rgba(255,255,255,${a})`);
    rg.addColorStop(1, "rgba(255,255,255,0)");
    c.fillStyle = rg;
    c.fillRect(0, 0, w, h);
  };

  switch (kind) {
    case "city": {
      vgrad(205, 150);
      glow(w * 0.72, h * 0.28, m * 0.45, 0.9);
      c.fillStyle = g(250);
      c.beginPath();
      c.arc(w * 0.72, h * 0.28, m * 0.1, 0, Math.PI * 2);
      c.fill();
      let x = -2;
      while (x < w) {
        const bw = w * (0.06 + rand() * 0.08);
        const bh = h * (0.3 + rand() * 0.32);
        c.fillStyle = g(115 + rand() * 30);
        c.fillRect(x, h - bh - h * 0.1, bw, bh + h * 0.1);
        x += bw * 0.85;
      }
      x = -2;
      while (x < w) {
        const bw = w * (0.08 + rand() * 0.1);
        const bh = h * (0.18 + rand() * 0.38);
        const top = h - bh - h * 0.08;
        c.fillStyle = g(40 + rand() * 35);
        c.fillRect(x, top, bw, bh + h * 0.08);
        c.fillStyle = g(210);
        for (let wy = top + 2; wy < h - h * 0.12; wy += 3) for (let wx = x + 1; wx < x + bw - 1; wx += 2.5) if (rand() < 0.3) c.fillRect(wx, wy, 1, 1);
        x += bw + 0.5;
      }
      c.fillStyle = g(25);
      c.fillRect(0, h * 0.92, w, h * 0.08);
      break;
    }
    case "crowd": {
      vgrad(235, 140);
      glow(w * 0.5, -h * 0.1, w * 0.8, 0.8);
      for (let row = 0; row < 5; row++) {
        const size = h * (0.05 + row * 0.028);
        const y = h * (0.42 + row * 0.13);
        const shade = 155 - row * 28;
        for (let x = -size + rand() * size; x < w + size; x += size * (2 + rand() * 0.5)) {
          c.fillStyle = g(shade + rand() * 15);
          c.beginPath();
          c.ellipse(x, y + size * 1.15, size * 1.05, size * 0.8, 0, 0, Math.PI * 2);
          c.fill();
          c.beginPath();
          c.arc(x, y, size * 0.55, 0, Math.PI * 2);
          c.fill();
        }
      }
      // raised phones / placards
      for (let i = 0; i < 4; i++) {
        const px = rand() * w;
        const py = h * (0.25 + rand() * 0.2);
        c.fillStyle = g(240);
        c.fillRect(px, py, m * 0.07, m * 0.1);
        c.fillStyle = g(60);
        c.fillRect(px + m * 0.032, py + m * 0.1, 1, h * 0.15);
      }
      break;
    }
    case "portrait": {
      const rg = c.createRadialGradient(w * 0.45, h * 0.4, 0, w * 0.5, h * 0.5, Math.max(w, h) * 0.75);
      rg.addColorStop(0, g(250));
      rg.addColorStop(1, g(120));
      c.fillStyle = rg;
      c.fillRect(0, 0, w, h);
      // bokeh lights
      for (let i = 0; i < 10; i++) {
        c.fillStyle = `rgba(255,255,255,${0.3 + rand() * 0.4})`;
        c.beginPath();
        c.arc(rand() * w, rand() * h * 0.6, m * (0.03 + rand() * 0.05), 0, Math.PI * 2);
        c.fill();
      }
      const cx = w * 0.52;
      c.fillStyle = g(42);
      c.beginPath();
      c.ellipse(cx, h * 1.02, m * 0.55, m * 0.36, 0, 0, Math.PI * 2);
      c.fill();
      c.fillRect(cx - m * 0.07, h * 0.55, m * 0.14, h * 0.2);
      c.beginPath();
      c.ellipse(cx, h * 0.42, m * 0.17, m * 0.22, 0, 0, Math.PI * 2);
      c.fill();
      // hair
      c.fillStyle = g(20);
      c.beginPath();
      c.ellipse(cx, h * 0.33, m * 0.19, m * 0.14, 0, Math.PI, Math.PI * 2);
      c.fill();
      // rim light
      c.strokeStyle = g(200);
      c.lineWidth = 1;
      c.beginPath();
      c.ellipse(cx, h * 0.42, m * 0.17, m * 0.22, 0, Math.PI * 0.75, Math.PI * 1.3);
      c.stroke();
      break;
    }
    case "podium": {
      vgrad(40, 18);
      glow(w * 0.5, -h * 0.1, h * 1.05, 0.85);
      // flag
      const fx = w * 0.74;
      for (let s = 0; s < 6; s++) {
        c.fillStyle = g(s % 2 ? 120 : 215);
        c.fillRect(fx, h * 0.1 + s * h * 0.06, w * 0.16, h * 0.06);
      }
      c.fillStyle = g(30);
      c.fillRect(fx - 1, h * 0.08, 1.2, h * 0.9);
      // speaker
      c.fillStyle = g(38);
      c.beginPath();
      c.ellipse(w * 0.5, h * 0.58, m * 0.2, m * 0.13, 0, 0, Math.PI * 2);
      c.fill();
      c.beginPath();
      c.arc(w * 0.5, h * 0.37, m * 0.08, 0, Math.PI * 2);
      c.fill();
      // lectern
      c.fillStyle = g(70);
      c.beginPath();
      c.moveTo(w * 0.34, h * 0.6);
      c.lineTo(w * 0.66, h * 0.6);
      c.lineTo(w * 0.62, h);
      c.lineTo(w * 0.38, h);
      c.closePath();
      c.fill();
      c.fillStyle = g(150);
      c.beginPath();
      c.arc(w * 0.5, h * 0.76, m * 0.06, 0, Math.PI * 2);
      c.fill();
      // microphones
      c.strokeStyle = g(15);
      c.lineWidth = 1;
      for (const dx of [-0.05, 0.05]) {
        c.beginPath();
        c.moveTo(w * (0.5 + dx * 0.4), h * 0.6);
        c.lineTo(w * (0.5 + dx), h * 0.45);
        c.stroke();
        c.fillStyle = g(15);
        c.beginPath();
        c.arc(w * (0.5 + dx), h * 0.45, 1.3, 0, Math.PI * 2);
        c.fill();
      }
      break;
    }
    case "globe": {
      c.fillStyle = g(22);
      c.fillRect(0, 0, w, h);
      for (let i = 0; i < (w * h) / 120; i++) {
        c.fillStyle = g(140 + rand() * 110);
        c.fillRect(rand() * w, rand() * h, 1, 1);
      }
      const cx = w * 0.5;
      const cy = h * 0.58;
      const R = m * 0.48;
      const sg = c.createRadialGradient(cx - R * 0.35, cy - R * 0.4, R * 0.05, cx, cy, R);
      sg.addColorStop(0, g(255));
      sg.addColorStop(0.55, g(185));
      sg.addColorStop(1, g(70));
      c.fillStyle = sg;
      c.beginPath();
      c.arc(cx, cy, R, 0, Math.PI * 2);
      c.fill();
      c.save();
      c.beginPath();
      c.arc(cx, cy, R, 0, Math.PI * 2);
      c.clip();
      c.fillStyle = "rgba(0,0,0,0.35)";
      for (let i = 0; i < 6; i++) {
        c.beginPath();
        c.ellipse(cx + (rand() - 0.5) * R * 1.4, cy + (rand() - 0.5) * R * 1.4, R * (0.12 + rand() * 0.25), R * (0.08 + rand() * 0.18), rand() * Math.PI, 0, Math.PI * 2);
        c.fill();
      }
      c.strokeStyle = "rgba(0,0,0,0.35)";
      c.lineWidth = 0.8;
      for (let k = -3; k <= 3; k++) {
        c.beginPath();
        c.ellipse(cx, cy, Math.abs(k) * (R / 3.2) + 0.5, R, 0, 0, Math.PI * 2);
        c.stroke();
        c.beginPath();
        c.moveTo(cx - R, cy + (k * R) / 3.5);
        c.lineTo(cx + R, cy + (k * R) / 3.5);
        c.stroke();
      }
      c.restore();
      break;
    }
    case "chart":
    default: {
      vgrad(245, 225);
      c.strokeStyle = g(195);
      c.lineWidth = 0.6;
      for (let i = 1; i < 5; i++) {
        c.beginPath();
        c.moveTo(0, (h * i) / 5);
        c.lineTo(w, (h * i) / 5);
        c.stroke();
      }
      // volume bars
      for (let x = 1; x < w; x += 3) {
        c.fillStyle = g(185);
        const bh = h * (0.04 + rand() * 0.12);
        c.fillRect(x, h - bh, 1.6, bh);
      }
      const pts: [number, number][] = [];
      let y = h * (0.55 + rand() * 0.15);
      const trend = rand() < 0.5 ? -1 : 1;
      for (let x = 0; x <= w; x += 2) {
        y += (rand() - 0.5 + trend * 0.18) * h * 0.06;
        y = Math.max(h * 0.12, Math.min(h * 0.8, y));
        pts.push([x, y]);
      }
      c.fillStyle = g(150);
      c.beginPath();
      c.moveTo(0, h);
      pts.forEach(([px, py]) => c.lineTo(px, py));
      c.lineTo(w, h);
      c.closePath();
      c.fill();
      c.strokeStyle = g(15);
      c.lineWidth = 1.4;
      c.beginPath();
      pts.forEach(([px, py], i) => (i ? c.lineTo(px, py) : c.moveTo(px, py)));
      c.stroke();
      const [lx, ly] = pts[pts.length - 1];
      c.fillStyle = g(0);
      c.beginPath();
      c.arc(lx - 2, ly, 2, 0, Math.PI * 2);
      c.fill();
    }
  }
}

/* ────────────────────────────────────────────────────────────
   Panels
   ──────────────────────────────────────────────────────────── */
function PanelHeader({ title, description, action }: { title: string; description?: string; action?: ReactNode }) {
  return (
    <div className="flex items-start justify-between gap-3 border-b border-[var(--line)] px-6 py-4">
      <div>
        <h3 className="text-sm font-semibold tracking-tight">{title}</h3>
        {description && <p className="mt-0.5 text-[12.5px] text-[var(--muted)]">{description}</p>}
      </div>
      {action}
    </div>
  );
}

function HighlightedHeadline({ text }: { text: string }) {
  const hits = findTriggers(text);
  const parts: ReactNode[] = [];
  let cursor = 0;
  hits.forEach((h, i) => {
    if (h.start > cursor) parts.push(text.slice(cursor, h.start));
    parts.push(
      <motion.mark
        key={i}
        initial={{ backgroundSize: "0% 100%" }}
        animate={{ backgroundSize: "100% 100%" }}
        transition={{ delay: 0.35 + i * 0.12, duration: 0.5, ease: EASE }}
        className="trigger rounded px-0.5 text-[var(--ink)]"
        title="Matches a common clickbait pattern"
      >
        {text.slice(h.start, h.end)}
      </motion.mark>
    );
    cursor = h.end;
  });
  if (cursor < text.length) parts.push(text.slice(cursor));

  return (
    <div>
      <p className="font-serif text-[19px] leading-relaxed">&ldquo;{parts}&rdquo;</p>
      <p className="mt-2 font-mono text-[11px] text-[var(--muted)]">
        {hits.length > 0
          ? `${hits.length} phrase${hits.length > 1 ? "s" : ""} matched a common clickbait pattern (pattern check, not the model)`
          : "No common clickbait patterns found (pattern check, not the model)"}
      </p>
    </div>
  );
}

function ConfidenceRing({ value, tone }: { value: number; tone: Tone }) {
  const r = 20;
  const c = 2 * Math.PI * r;
  const color = { fraud: "var(--fraud)", warn: "var(--warn)", safe: "var(--safe)", ai: "var(--ai)" }[tone];
  return (
    <div className="relative h-14 w-14 shrink-0" title="Confidence of the top class">
      <svg viewBox="0 0 48 48" className="h-full w-full -rotate-90">
        <circle cx="24" cy="24" r={r} fill="none" stroke="var(--track)" strokeWidth="4" />
        <motion.circle
          cx="24"
          cy="24"
          r={r}
          fill="none"
          stroke={color}
          strokeWidth="4"
          strokeLinecap="round"
          strokeDasharray={c}
          initial={{ strokeDashoffset: c }}
          animate={{ strokeDashoffset: c * (1 - Math.min(100, value) / 100) }}
          transition={{ duration: 1.1, ease: EASE }}
        />
      </svg>
      <span className="absolute inset-0 grid place-items-center font-mono text-[12px] font-medium tabular-nums">
        <AnimatedNumber value={value} decimals={0} />%
      </span>
    </div>
  );
}

function SignalsPanel({ text, live }: { text: string; live: boolean }) {
  const s = headlineSignals(text);
  const rows = [
    { icon: <Megaphone className="h-3.5 w-3.5" />, label: "Clickbait phrases", value: s.triggers, level: Math.min(1, s.triggers / 2) },
    { icon: <Type className="h-3.5 w-3.5" />, label: "ALL-CAPS words", value: s.caps, level: Math.min(1, s.caps / 3) },
    { icon: <AlertTriangle className="h-3.5 w-3.5" />, label: "! and ? marks", value: s.punct, level: Math.min(1, s.punct / 3) },
    { icon: <Hash className="h-3.5 w-3.5" />, label: "Listicle opening", value: s.listicle ? "Yes" : "No", level: s.listicle ? 0.7 : 0 },
  ];
  return (
    <section className="panel rounded-2xl">
      <PanelHeader
        title="Headline signals"
        description={live ? "Updates as you type · pattern check" : "Pattern check on the analyzed headline"}
        action={<span className="whitespace-nowrap rounded-md border border-[var(--line)] px-2 py-1 font-mono text-[11px] text-[var(--muted)]">{s.words} words</span>}
      />
      <ul className="divide-y divide-[var(--line)]">
        {rows.map((r) => {
          const t: Tone = r.level >= 0.66 ? "fraud" : r.level > 0 ? "warn" : "safe";
          return (
            <li key={r.label} className="flex items-center gap-3 px-6 py-3">
              <span className={`grid h-7 w-7 shrink-0 place-items-center rounded-lg ${TONE_BG[t]}`}>{r.icon}</span>
              <span className="flex-1 text-[13px]">{r.label}</span>
              <div className="flex w-16 gap-0.5">
                {[0, 1, 2].map((k) => (
                  <span key={k} className={`h-1.5 flex-1 rounded-full transition-colors ${r.level > k / 3 ? TONE_BAR[t] : "bg-[var(--track)]"}`} />
                ))}
              </div>
              <span className="w-8 text-right font-mono text-[13px] tabular-nums">{r.value}</span>
            </li>
          );
        })}
      </ul>
    </section>
  );
}

function HistoryPanel({ items, dark, onPick }: { items: HistoryItem[]; dark: boolean; onPick: (i: HistoryItem) => void }) {
  return (
    <section className="panel rounded-2xl">
      <PanelHeader title="Recent" description="This session" action={<History className="h-4 w-4 text-[var(--muted)]" />} />
      {items.length === 0 ? (
        <p className="px-6 py-5 text-[13px] text-[var(--muted)]">Analyzed headlines will show up here.</p>
      ) : (
        <ul className="p-2">
          <AnimatePresence initial={false}>
            {items.map((item) => {
              const t = labelTone(item.result.prediction);
              const top = normalizeScores(item.result.confidence_scores)[0]?.[1] ?? 0;
              return (
                <motion.li key={item.id} layout initial={{ opacity: 0, y: -6 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0 }}>
                  <button onClick={() => onPick(item)} className="group flex w-full items-center gap-3 rounded-xl px-3 py-2 text-left transition hover:bg-[var(--hover)]">
                    <span className="relative h-10 w-14 shrink-0 overflow-hidden rounded-md">
                      <NewsArt kind={artFor(item.result.headline)} seed={item.result.headline} dark={dark} />
                    </span>
                    <span className="min-w-0 flex-1">
                      <span className="block truncate text-[13px]">{item.result.headline}</span>
                      <span className="mt-0.5 flex items-center gap-2 font-mono text-[11px] text-[var(--muted)]">
                        <span className={TONE_TEXT[t]}>{item.result.prediction}</span>
                        <span>{top.toFixed(0)}%</span>
                        {item.sample && <span>sample</span>}
                      </span>
                    </span>
                    <ArrowRight className="h-3.5 w-3.5 shrink-0 text-[var(--muted)] opacity-0 transition group-hover:opacity-100" />
                  </button>
                </motion.li>
              );
            })}
          </AnimatePresence>
        </ul>
      )}
    </section>
  );
}

/* ────────────────────────────────────────────────────────────
   Small pieces
   ──────────────────────────────────────────────────────────── */
function AnimatedNumber({ value, decimals = 1 }: { value: number; decimals?: number }) {
  const [display, setDisplay] = useState(0);
  const current = useRef(0);
  useEffect(() => {
    const controls = animate(current.current, value, {
      duration: 0.9,
      ease: EASE,
      onUpdate: (v) => {
        current.current = v;
        setDisplay(v);
      },
    });
    return () => controls.stop();
  }, [value]);
  return <>{display.toFixed(decimals)}</>;
}

function LogoMark() {
  return (
    <span className="relative grid h-9 w-9 place-items-center rounded-xl border border-[var(--line-strong)] bg-[var(--card)]">
      <span className="absolute inset-0 rounded-xl bg-[var(--ai)] opacity-15 blur-md" />
      <svg viewBox="0 0 24 24" className="relative h-5 w-5" fill="none" aria-hidden>
        <rect x="3.5" y="4.5" width="17" height="15" rx="2.5" stroke="var(--ink)" strokeWidth="1.5" />
        <path d="M7 9h10M7 12.5h6" stroke="var(--ink)" strokeWidth="1.5" strokeLinecap="round" />
        <circle cx="16.5" cy="15.5" r="2.6" stroke="var(--fraud)" strokeWidth="1.6" />
        <path d="m18.4 17.4 1.8 1.8" stroke="var(--fraud)" strokeWidth="1.6" strokeLinecap="round" />
      </svg>
    </span>
  );
}

function StatusDot({ state }: { state: "ok" | "busy" | "warn" }) {
  const color = state === "ok" ? "bg-[var(--safe)]" : state === "busy" ? "bg-[var(--ai)]" : "bg-[var(--warn)]";
  return (
    <span className="relative flex h-2 w-2 shrink-0">
      {state !== "warn" && <span className={`absolute inline-flex h-full w-full animate-ping rounded-full opacity-60 ${color}`} />}
      <span className={`relative inline-flex h-2 w-2 rounded-full ${color}`} />
    </span>
  );
}

function hashString(s: string) {
  let h = 2166136261;
  for (let i = 0; i < s.length; i++) {
    h ^= s.charCodeAt(i);
    h = Math.imul(h, 16777619);
  }
  return h >>> 0;
}
function mulberry32(a: number) {
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/* ────────────────────────────────────────────────────────────
   Global styles + theme tokens (shared with Drift Sentinel)
   ──────────────────────────────────────────────────────────── */
const GRAIN = `url("data:image/svg+xml,${encodeURIComponent(
  `<svg xmlns='http://www.w3.org/2000/svg' width='160' height='160'><filter id='n'><feTurbulence type='fractalNoise' baseFrequency='0.8' numOctaves='2' stitchTiles='stitch'/><feColorMatrix values='0 0 0 0 0  0 0 0 0 0  0 0 0 0 0  0 0 0 0.6 0'/></filter><rect width='100%' height='100%' filter='url(%23n)'/></svg>`
)}")`;

const STAMP_MASK = `url("data:image/svg+xml,${encodeURIComponent(
  `<svg xmlns='http://www.w3.org/2000/svg' width='120' height='120'><filter id='n'><feTurbulence type='fractalNoise' baseFrequency='1.1' numOctaves='2' stitchTiles='stitch'/><feColorMatrix values='0 0 0 0 0  0 0 0 0 0  0 0 0 0 0  -1.4 0 0 0 1.85'/></filter><rect width='100%' height='100%' filter='url(%23n)'/></svg>`
)}")`;

function GlobalStyles() {
  return (
    <style>{`
      @import url('https://fonts.googleapis.com/css2?family=Geist:wght@400;500;600;700&family=Geist+Mono:wght@400;500;700&family=Newsreader:ital,opsz,wght@0,6..72,400;0,6..72,500;1,6..72,500&display=swap');

      .theme-dark {
        --bg: #05070B; --panel: #0A0E15; --card: #0F141D; --hover: rgba(255,255,255,0.035);
        --line: rgba(255,255,255,0.07); --line-strong: rgba(255,255,255,0.14);
        --ink: #E8ECF4; --muted: #7A8597; --track: rgba(255,255,255,0.06);
        --fraud: #FF6B7A; --fraud-soft: rgba(255,107,122,0.12);
        --safe: #3DE0C0; --safe-soft: rgba(61,224,192,0.10);
        --warn: #F5B544; --warn-soft: rgba(245,181,68,0.10); --warn-line: rgba(245,181,68,0.25);
        --ai: #9B8CFF; --ai-soft: rgba(155,140,255,0.12);
        --dot: rgba(255,255,255,0.05); --paper: #DDD6C6;
      }
      .theme-light {
        --bg: #F4F6FA; --panel: #FFFFFF; --card: #FFFFFF; --hover: rgba(15,23,42,0.035);
        --line: rgba(15,23,42,0.08); --line-strong: rgba(15,23,42,0.16);
        --ink: #0D1321; --muted: #677387; --track: rgba(15,23,42,0.07);
        --fraud: #E5354B; --fraud-soft: rgba(229,53,75,0.09);
        --safe: #0E9F87; --safe-soft: rgba(14,159,135,0.09);
        --warn: #C47F0E; --warn-soft: rgba(196,127,14,0.08); --warn-line: rgba(196,127,14,0.25);
        --ai: #6B5BEF; --ai-soft: rgba(107,91,239,0.09);
        --dot: rgba(15,23,42,0.06); --paper: #EEE8DA;
      }

      .font-sans { font-family: 'Geist', ui-sans-serif, system-ui, -apple-system, 'Segoe UI', sans-serif; }
      .font-mono { font-family: 'Geist Mono', ui-monospace, SFMono-Regular, Menlo, monospace; }
      .font-serif { font-family: 'Newsreader', Georgia, 'Times New Roman', serif; }

      .dot-grid {
        background-image: radial-gradient(var(--dot) 1px, transparent 1px);
        background-size: 22px 22px;
        mask-image: radial-gradient(ellipse at 50% 0%, #000 30%, transparent 80%);
        -webkit-mask-image: radial-gradient(ellipse at 50% 0%, #000 30%, transparent 80%);
      }
      .frosted {
        background: color-mix(in srgb, var(--bg) 78%, transparent);
        backdrop-filter: blur(18px) saturate(140%); -webkit-backdrop-filter: blur(18px) saturate(140%);
      }
      .panel { background: var(--panel); border: 1px solid var(--line); box-shadow: inset 0 1px 0 rgba(255,255,255,0.03); }
      .theme-light .panel { box-shadow: 0 1px 2px rgba(15,23,42,0.04); }

      .hero {
        background:
          radial-gradient(80% 90% at 85% 10%, rgba(155,140,255,0.16), transparent 60%),
          radial-gradient(60% 70% at 0% 100%, rgba(229,53,75,0.12), transparent 60%),
          linear-gradient(160deg, #0A0F1A 0%, #05070B 100%);
      }
      .hero::before {
        content: ""; position: absolute; inset: 0; pointer-events: none;
        background-image: linear-gradient(rgba(255,255,255,0.035) 1px, transparent 1px), linear-gradient(90deg, rgba(255,255,255,0.035) 1px, transparent 1px);
        background-size: 36px 36px;
        mask-image: linear-gradient(90deg, #000, transparent 70%); -webkit-mask-image: linear-gradient(90deg, #000, transparent 70%);
      }

      .clipping { position: relative; background: var(--paper); color: #16181D; }
      .clipping::after { content: ""; position: absolute; inset: 0; border-radius: inherit; pointer-events: none; background-image: ${GRAIN}; opacity: .22; mix-blend-mode: multiply; }

      .composer {
        background: rgba(10,14,21,0.72);
        border: 1px solid rgba(255,255,255,0.12);
        backdrop-filter: blur(14px); -webkit-backdrop-filter: blur(14px);
        transition: border-color .2s ease, box-shadow .2s ease;
      }
      .composer:focus-within { border-color: rgba(155,140,255,0.55); box-shadow: 0 0 0 4px rgba(155,140,255,0.15), 0 20px 50px -20px rgba(107,91,239,0.5); }

      .stamp {
        border: 2.5px solid currentColor;
        background: rgba(242,237,226,0.94);
        box-shadow: inset 0 0 0 1.5px rgba(242,237,226,0.94), inset 0 0 0 3px currentColor, 0 4px 14px rgba(0,0,0,0.25);
        -webkit-mask-image: ${STAMP_MASK}; mask-image: ${STAMP_MASK};
        -webkit-mask-size: 120px; mask-size: 120px;
      }

      .new-card { box-shadow: 0 0 0 1px rgba(229,53,75,0.45), 0 0 28px -6px rgba(229,53,75,0.45); animation: newcard 2.4s ease-in-out infinite; }
      @keyframes newcard { 50% { box-shadow: 0 0 0 1px rgba(229,53,75,0.25), 0 0 14px -8px rgba(229,53,75,0.3); } }

      .ticker { animation: ticker 38s linear infinite; }
      .ticker:hover { animation-play-state: paused; }
      @keyframes ticker { to { transform: translateX(-50%); } }
      .ticker-mask { mask-image: linear-gradient(90deg, transparent, #000 6%, #000 94%, transparent); -webkit-mask-image: linear-gradient(90deg, transparent, #000 6%, #000 94%, transparent); }

      .verdict::before {
        content: ""; position: absolute; inset: 0; pointer-events: none;
        background: radial-gradient(90% 120% at 0% 0%, var(--vglow), transparent 55%);
      }
      .verdict::after { content: ""; position: absolute; left: 0; right: 0; top: 0; height: 1px; background: linear-gradient(90deg, transparent, var(--vline), transparent); }
      .verdict > * { position: relative; }
      .verdict-fraud { --vglow: var(--fraud-soft); --vline: var(--fraud); }
      .verdict-warn  { --vglow: var(--warn-soft);  --vline: var(--warn); }
      .verdict-safe  { --vglow: var(--safe-soft);  --vline: var(--safe); }
      .verdict-ai    { --vglow: var(--ai-soft);    --vline: var(--ai); }

      .trigger {
        background-color: transparent;
        background-image: linear-gradient(var(--fraud-soft), var(--fraud-soft));
        background-repeat: no-repeat;
        box-shadow: inset 0 -2px 0 var(--fraud);
      }

      .ai-btn {
        background: linear-gradient(135deg, #8B7CFF 0%, #6B5BEF 100%);
        box-shadow: 0 0 0 1px rgba(255,255,255,0.08) inset, 0 6px 20px -6px rgba(107,91,239,0.7);
      }
      .ai-btn:not(:disabled):hover { filter: brightness(1.08); }

      .shimmer {
        background: linear-gradient(90deg, var(--hover) 0%, var(--line-strong) 50%, var(--hover) 100%);
        background-size: 200% 100%;
        animation: shimmer 1.4s ease-in-out infinite;
      }
      @keyframes shimmer { 0% { background-position: 200% 0; } 100% { background-position: -200% 0; } }

      @media (prefers-reduced-motion: reduce) { .shimmer, .ticker, .new-card { animation: none !important; } }
    `}</style>
  );
}