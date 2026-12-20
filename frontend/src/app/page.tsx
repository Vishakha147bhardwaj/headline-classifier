"use client";

import { useEffect, useMemo, useRef, useState, type FormEvent, type ReactNode, type RefObject } from "react";
import { AnimatePresence, MotionConfig, animate, motion, type Variants } from "framer-motion";
import {
  AlertTriangle,
  ArrowRight,
  BadgeCheck,
  CornerDownLeft,
  Hash,
  History,
  Megaphone,
  Moon,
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

/* ────────────────────────────────────────────────────────────
   Config
   ──────────────────────────────────────────────────────────── */
const API_BASE = process.env.NEXT_PUBLIC_API_BASE ?? "http://127.0.0.1:8000";
/** Change this if your FastAPI route is named differently. */
const PREDICT_PATH = "/predict";
const MAX_LEN = 280;
/** When the backend is unreachable, show a clearly labelled sample result instead of nothing.
 *  Set to false once the backend is always up. */
const USE_DEMO_FALLBACK = true;

const EXAMPLES = [
  "You won't believe what this celebrity did next!!!",
  "Doctors hate this one weird trick to lose belly fat",
  "Central bank holds interest rates steady for third month",
  "SHOCKING: Secret documents EXPOSED that they don't want you to see",
];

/* ────────────────────────────────────────────────────────────
   Client-side headline signals (heuristic, shown alongside the model)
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
  const hits: { start: number; end: number; phrase: string }[] = [];
  for (const t of TRIGGERS) {
    let i = lower.indexOf(t);
    while (i !== -1) {
      const overlaps = hits.some((h) => i < h.end && i + t.length > h.start);
      if (!overlaps) hits.push({ start: i, end: i + t.length, phrase: t });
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

/** Accepts 0–1 or 0–100 scores and returns 0–100, highest first. */
function normalizeScores(scores: Record<string, number>) {
  const entries = Object.entries(scores);
  const asPct = entries.some(([, v]) => v > 1);
  return entries.map(([k, v]) => [k, asPct ? v : v * 100] as [string, number]).sort((a, b) => b[1] - a[1]);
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
   Page
   ──────────────────────────────────────────────────────────── */
export default function Home() {
  const [dark, setDark] = useState(true);
  const [headline, setHeadline] = useState("");
  const [result, setResult] = useState<PredictionResult | null>(null);
  const [isSample, setIsSample] = useState(false);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [history, setHistory] = useState<HistoryItem[]>([]);
  const historyId = useRef(0);
  const inputRef = useRef<HTMLTextAreaElement>(null);

  useEffect(() => {
    try {
      const saved = localStorage.getItem("headline-theme");
      // eslint-disable-next-line react-hooks/set-state-in-effect
      if (saved) setDark(saved === "dark");
    } catch {
      /* storage unavailable */
    }
  }, []);
  // Grow the input with its content
  useEffect(() => {
    const el = inputRef.current;
    if (!el) return;
    el.style.height = "auto";
    el.style.height = `${el.scrollHeight}px`;
  }, [headline]);

  const toggleTheme = () =>
    setDark((d) => {
      const next = !d;
      try {
        localStorage.setItem("headline-theme", next ? "dark" : "light");
      } catch {
        /* storage unavailable */
      }
      return next;
    });

  const analyzeHeadline = async (e?: FormEvent) => {
    e?.preventDefault();
    const text = headline.trim();
    if (!text || loading) return;

    setLoading(true);
    setError(null);
    let data: PredictionResult | null = null;
    let sample = false;
    try {
      const res = await fetch(`${API_BASE}${PREDICT_PATH}`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text }),
      });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      data = await res.json();
    } catch (err) {
      console.error("Error connecting to backend:", err);
      if (USE_DEMO_FALLBACK) {
        await new Promise((r) => setTimeout(r, 700));
        data = samplePrediction(text);
        sample = true;
      } else {
        setError(`Couldn't reach the classifier at ${API_BASE}${PREDICT_PATH}.`);
      }
    }
    if (data) {
      setResult(data);
      setIsSample(sample);
      historyId.current += 1;
      const item = { id: historyId.current, at: new Date(), result: data, sample };
      setHistory((h) => [item, ...h].slice(0, 8));
    }
    setLoading(false);
  };

  const scores = useMemo(() => (result ? normalizeScores(result.confidence_scores) : []), [result]);
  const tone = result ? labelTone(result.prediction) : "ai";
  const top = scores[0]?.[1] ?? 0;
  const analyzedText = result?.headline || "";

  return (
    <MotionConfig reducedMotion="user">
      <div className={`${dark ? "theme-dark" : "theme-light"} font-sans min-h-screen bg-[var(--bg)] text-[var(--ink)] antialiased transition-colors duration-300`}>
        <GlobalStyles />
        <div aria-hidden className="dot-grid pointer-events-none fixed inset-0" />

        {/* ── Top bar ──────────────────────────────── */}
        <header className="frosted sticky top-0 z-20 border-b border-[var(--line)]">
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
                {API_BASE.replace(/^https?:\/\//, "")}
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
          {/* ── Composer over headline stream ─────────── */}
          <motion.section initial="hidden" animate="show" variants={fadeUp} className="relative overflow-hidden rounded-2xl border border-[var(--line)]">
            <div className="absolute inset-0">
              <HeadlineStream seedText={analyzedText} />
            </div>
            <div className="pointer-events-none absolute inset-0 bg-gradient-to-b from-[#05070B]/75 via-[#05070B]/80 to-[#05070B]/92" />

            <div className="relative px-5 pb-6 pt-10 text-[#E8ECF4] sm:px-10 sm:pb-10 sm:pt-16">
              <p className="font-mono text-[11px] uppercase tracking-[0.16em] text-white/55">● Headline scan</p>
              <h1 className="mt-3 max-w-2xl text-[30px] font-semibold leading-[1.08] tracking-tight sm:text-[44px]">
                Is this headline news, or bait?
              </h1>
              <p className="mt-3 max-w-xl text-[15px] text-white/60">
                Paste a headline to check it for clickbait phrasing and signs of misinformation.
              </p>

              <form onSubmit={analyzeHeadline} className="composer mt-8 rounded-2xl p-2">
                <div className="flex flex-col gap-2 sm:flex-row sm:items-end">
                  <div className="relative flex-1">
                    <textarea
                      ref={inputRef}
                      value={headline}
                      onChange={(e) => setHeadline(e.target.value.slice(0, MAX_LEN))}
                      onKeyDown={(e) => {
                        if (e.key === "Enter" && !e.shiftKey) {
                          e.preventDefault();
                          analyzeHeadline();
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

              <div className="mt-4 flex flex-wrap gap-2">
                <span className="py-1 font-mono text-[11px] text-white/45">Try</span>
                {EXAMPLES.map((ex) => (
                  <button
                    key={ex}
                    onClick={() => {
                      setHeadline(ex);
                      inputRef.current?.focus();
                    }}
                    className="max-w-full truncate rounded-full border border-white/15 bg-white/5 px-3 py-1 text-[12px] text-white/70 transition hover:border-white/30 hover:bg-white/10 hover:text-white"
                  >
                    {ex}
                  </button>
                ))}
              </div>
            </div>
          </motion.section>

          <AnimatePresence>
            {(error || isSample) && (
              <motion.div initial={{ opacity: 0, height: 0 }} animate={{ opacity: 1, height: "auto" }} exit={{ opacity: 0, height: 0 }} className="overflow-hidden">
                <div className="flex items-start gap-2.5 rounded-xl border border-[var(--warn-line)] bg-[var(--warn-soft)] px-4 py-2.5 text-[13px] text-[var(--warn)]">
                  <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" />
                  <span>
                    {error ?? (
                      <>
                        Can&apos;t reach <code className="font-mono text-xs">{API_BASE + PREDICT_PATH}</code>, so this is a sample result from simple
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
                  <motion.div key="loading" initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }} className="panel space-y-4 rounded-2xl p-6">
                    <div className="shimmer h-4 w-32 rounded" />
                    <div className="shimmer h-9 w-64 rounded" />
                    <div className="shimmer h-16 w-full rounded-xl" />
                    <div className="space-y-3 pt-2">
                      {[80, 55, 30].map((w) => (
                        <div key={w} className="shimmer h-2.5 rounded-full" style={{ width: `${w}%` }} />
                      ))}
                    </div>
                  </motion.div>
                ) : result ? (
                  <motion.div key={`r-${history[0]?.id ?? 0}`} initial="hidden" animate="show" className="space-y-5">
                    {/* verdict */}
                    <motion.section variants={fadeUp} custom={0} className={`panel verdict verdict-${tone} relative overflow-hidden rounded-2xl`}>
                      <div className="flex flex-col gap-6 p-6 sm:flex-row sm:items-center sm:justify-between">
                        <div className="min-w-0">
                          <div className="flex items-center gap-2">
                            <span className={`grid h-9 w-9 place-items-center rounded-xl ${TONE_BG[tone]}`}>{TONE_COPY[tone].icon}</span>
                            <span className="font-mono text-[11px] uppercase tracking-[0.14em] text-[var(--muted)]">Verdict</span>
                            {isSample && <span className="rounded-md bg-[var(--warn-soft)] px-1.5 py-0.5 font-mono text-[10px] uppercase text-[var(--warn)]">Sample</span>}
                          </div>
                          <h2 className={`mt-3 text-[28px] font-semibold leading-tight tracking-tight sm:text-[34px] ${TONE_TEXT[tone]}`}>{result.prediction}</h2>
                          <p className="mt-1 text-sm text-[var(--muted)]">
                            {TONE_COPY[tone].title}. {TONE_COPY[tone].note}
                          </p>
                        </div>
                        <ConfidenceRing value={top} tone={tone} />
                      </div>
                      <div className="border-t border-[var(--line)] px-6 py-5">
                        <p className="mb-2 font-mono text-[10px] uppercase tracking-[0.14em] text-[var(--muted)]">Headline</p>
                        <HighlightedHeadline text={analyzedText} />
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
                  <motion.section key="empty" initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }} className="panel flex min-h-[320px] flex-col items-center justify-center rounded-2xl p-8 text-center">
                    <div className="relative mb-4 grid h-14 w-14 place-items-center rounded-2xl border border-[var(--line)] bg-[var(--hover)]">
                      <span className="absolute inset-0 rounded-2xl bg-[var(--ai)] opacity-20 blur-xl" />
                      <ScanText className="relative h-6 w-6 text-[var(--ai)]" />
                    </div>
                    <p className="text-sm font-medium">No headline analyzed yet</p>
                    <p className="mt-1 max-w-sm text-[13px] text-[var(--muted)]">Paste a headline above, or try one of the examples, and the verdict will appear here.</p>
                  </motion.section>
                )}
              </AnimatePresence>
            </div>

            {/* side column */}
            <div className="space-y-5">
              <SignalsPanel text={analyzedText || headline} live={!analyzedText} />
              <HistoryPanel
                items={history}
                onPick={(item) => {
                  setResult(item.result);
                  setIsSample(item.sample);
                  setHeadline(item.result.headline);
                }}
              />
            </div>
          </div>

          <footer className="flex flex-wrap items-center justify-between gap-2 pt-2 font-mono text-[11px] text-[var(--muted)]">
            <span>POST {PREDICT_PATH} · {API_BASE.replace(/^https?:\/\//, "")}</span>
            <span>Headline Credibility</span>
          </footer>
        </main>
      </div>
    </MotionConfig>
  );
}

/* ────────────────────────────────────────────────────────────
   Pieces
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
      <p className="text-[18px] leading-relaxed">&ldquo;{parts}&rdquo;</p>
      {hits.length > 0 && (
        <p className="mt-2 font-mono text-[11px] text-[var(--muted)]">
          {hits.length} phrase{hits.length > 1 ? "s" : ""} matched a common clickbait pattern (pattern check, not the model)
        </p>
      )}
    </div>
  );
}

function ConfidenceRing({ value, tone }: { value: number; tone: Tone }) {
  const r = 38;
  const c = 2 * Math.PI * r;
  const color = { fraud: "var(--fraud)", warn: "var(--warn)", safe: "var(--safe)", ai: "var(--ai)" }[tone];
  return (
    <div className="relative h-28 w-28 shrink-0">
      <svg viewBox="0 0 96 96" className="h-full w-full -rotate-90">
        <circle cx="48" cy="48" r={r} fill="none" stroke="var(--track)" strokeWidth="7" />
        <motion.circle
          cx="48"
          cy="48"
          r={r}
          fill="none"
          stroke={color}
          strokeWidth="7"
          strokeLinecap="round"
          strokeDasharray={c}
          initial={{ strokeDashoffset: c }}
          animate={{ strokeDashoffset: c * (1 - Math.min(100, value) / 100) }}
          transition={{ duration: 1.1, ease: EASE }}
          style={{ filter: `drop-shadow(0 0 6px ${color})` }}
        />
      </svg>
      <div className="absolute inset-0 grid place-items-center text-center">
        <div>
          <p className="font-mono text-[22px] font-medium leading-none tabular-nums">
            <AnimatedNumber value={value} decimals={0} />%
          </p>
          <p className="mt-1 font-mono text-[9px] uppercase tracking-[0.14em] text-[var(--muted)]">confidence</p>
        </div>
      </div>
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
                  <motion.span
                    key={k}
                    className={`h-1.5 flex-1 rounded-full ${r.level > k / 3 ? TONE_BAR[t] : "bg-[var(--track)]"}`}
                    initial={false}
                    animate={{ opacity: r.level > k / 3 ? 1 : 0.6 }}
                  />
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

function HistoryPanel({ items, onPick }: { items: HistoryItem[]; onPick: (i: HistoryItem) => void }) {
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
                  <button
                    onClick={() => onPick(item)}
                    className="group flex w-full items-start gap-3 rounded-xl px-4 py-2.5 text-left transition hover:bg-[var(--hover)]"
                  >
                    <span className={`mt-1.5 h-2 w-2 shrink-0 rounded-full ${TONE_BAR[t]}`} />
                    <span className="min-w-0 flex-1">
                      <span className="block truncate text-[13px]">{item.result.headline}</span>
                      <span className="mt-0.5 flex items-center gap-2 font-mono text-[11px] text-[var(--muted)]">
                        <span className={TONE_TEXT[t]}>{item.result.prediction}</span>
                        <span>{top.toFixed(0)}%</span>
                        <span>{item.at.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" })}</span>
                      </span>
                    </span>
                    <ArrowRight className="mt-1 h-3.5 w-3.5 shrink-0 text-[var(--muted)] opacity-0 transition group-hover:opacity-100" />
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

function AnimatedNumber({ value, decimals = 1 }: { value: number; decimals?: number }) {
  const [display, setDisplay] = useState(0);
  const current = useRef(0);
  useEffect(() => {
    const controls = animate(current.current, value, {
      duration: 0.9,
      ease: EASE,
      onUpdate: (v: number) => {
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

/* ────────────────────────────────────────────────────────────
   HeadlineStream: rows of words drift past a scanner line;
   clickbait trigger words lock on and glow red. Words from the
   last analyzed headline are mixed into the stream.
   ──────────────────────────────────────────────────────────── */
const CORPUS =
  "report says officials announce study finds market rates election council budget court ruling update climate health research data quarterly policy minister city local global economy science vote agency reform trial launch survey analysis results".split(" ");
const BAIT = ["SHOCKING", "won't believe", "secret", "EXPOSED", "miracle", "insane", "you'll never guess", "!!!", "viral", "one weird trick", "unbelievable", "doctors hate"];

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

function useCanvasLoop(
  ref: RefObject<HTMLCanvasElement | null>,
  draw: (ctx: CanvasRenderingContext2D, w: number, h: number, now: number) => void,
  deps: unknown[]
) {
  useEffect(() => {
    const canvas = ref.current;
    const ctx = canvas?.getContext("2d");
    if (!canvas || !ctx) return;
    let w = 0;
    let h = 0;
    let raf = 0;
    let visible = true;
    const reduce = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    const frame = (now: number) => {
      if (!w || !h) return;
      const dpr = Math.min(2, window.devicePixelRatio || 1);
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      draw(ctx, w, h, now);
    };
    const resize = () => {
      const r = canvas.getBoundingClientRect();
      const dpr = Math.min(2, window.devicePixelRatio || 1);
      w = r.width;
      h = r.height;
      canvas.width = Math.max(1, Math.round(w * dpr));
      canvas.height = Math.max(1, Math.round(h * dpr));
      frame(performance.now());
    };
    const loop = (now: number) => {
      if (visible) frame(now);
      raf = requestAnimationFrame(loop);
    };
    const ro = new ResizeObserver(resize);
    ro.observe(canvas);
    const io = new IntersectionObserver(([e]) => {
      visible = e.isIntersecting;
    });
    io.observe(canvas);
    resize();
    if (!reduce) raf = requestAnimationFrame(loop);
    return () => {
      cancelAnimationFrame(raf);
      ro.disconnect();
      io.disconnect();
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, deps);
}

function HeadlineStream({ seedText }: { seedText: string }) {
  const ref = useRef<HTMLCanvasElement>(null);

  const rows = useMemo(() => {
    const rand = mulberry32(hashString("stream:" + seedText));
    const userWords = seedText.split(/\s+/).filter(Boolean);
    const userBait = new Set(findTriggers(seedText).flatMap((h) => seedText.slice(h.start, h.end).toLowerCase().split(/\s+/)));
    return Array.from({ length: 9 }, (_, r) => {
      const speed = (0.012 + rand() * 0.02) * (r % 2 ? 1 : -1);
      const tokens = Array.from({ length: 26 }, () => {
        const roll = rand();
        if (userWords.length && roll < 0.22) {
          const word = userWords[Math.floor(rand() * userWords.length)];
          const clean = word.toLowerCase().replace(/[^a-z'!]/g, "");
          return { text: word, bait: userBait.has(clean) || /!{2,}/.test(word) };
        }
        if (roll < 0.33) return { text: BAIT[Math.floor(rand() * BAIT.length)], bait: true };
        return { text: CORPUS[Math.floor(rand() * CORPUS.length)], bait: false };
      });
      return { speed, tokens, offset: rand() * 1000 };
    });
  }, [seedText]);

  useCanvasLoop(
    ref,
    (ctx, w, h, now) => {
      const bg = ctx.createLinearGradient(0, 0, w, h);
      bg.addColorStop(0, "#060A12");
      bg.addColorStop(1, "#0C1120");
      ctx.fillStyle = bg;
      ctx.fillRect(0, 0, w, h);

      const rowH = h / rows.length;
      const scanX = ((now * 0.00008) % 1.25) * w - w * 0.12;
      ctx.textBaseline = "middle";

      rows.forEach((row, r) => {
        const y = rowH * r + rowH / 2;
        ctx.font = `${r % 3 === 0 ? 500 : 400} ${Math.max(11, Math.min(15, rowH * 0.42))}px 'Geist Mono', ui-monospace, monospace`;
        const widths = row.tokens.map((t) => ctx.measureText(t.text).width + 28);
        const total = widths.reduce((a, b) => a + b, 0);
        let x = ((((row.offset + now * row.speed) % total) + total) % total) - total;
        while (x < w) {
          for (let i = 0; i < row.tokens.length; i++) {
            const t = row.tokens[i];
            const tw = widths[i];
            if (x + tw > 0 && x < w) {
              const near = Math.max(0, 1 - Math.abs(x + tw / 2 - scanX) / 90);
              if (t.bait) {
                ctx.shadowColor = "rgba(255,107,122,0.9)";
                ctx.shadowBlur = 6 + near * 14;
                ctx.fillStyle = `rgba(255,107,122,${0.55 + near * 0.45})`;
                ctx.fillText(t.text, x, y);
                ctx.shadowBlur = 0;
                if (near > 0.2) {
                  ctx.strokeStyle = `rgba(255,107,122,${near})`;
                  ctx.lineWidth = 1;
                  ctx.strokeRect(x - 5, y - rowH * 0.3, tw - 18, rowH * 0.6);
                }
              } else {
                ctx.fillStyle = `rgba(160,180,215,${0.16 + near * 0.35})`;
                ctx.fillText(t.text, x, y);
              }
            }
            x += tw;
          }
        }
      });

      const sg = ctx.createLinearGradient(scanX - 80, 0, scanX, 0);
      sg.addColorStop(0, "rgba(155,140,255,0)");
      sg.addColorStop(1, "rgba(155,140,255,0.12)");
      ctx.fillStyle = sg;
      ctx.fillRect(scanX - 80, 0, 80, h);
      ctx.fillStyle = "rgba(155,140,255,0.7)";
      ctx.fillRect(scanX, 0, 1, h);
    },
    [rows]
  );

  return <canvas ref={ref} className="block h-full w-full" aria-hidden />;
}

/* ────────────────────────────────────────────────────────────
   Global styles + theme tokens (shared with Drift Sentinel)
   ──────────────────────────────────────────────────────────── */
function GlobalStyles() {
  return (
    <style>{`
      @import url('https://fonts.googleapis.com/css2?family=Geist:wght@400;500;600;700&family=Geist+Mono:wght@400;500&display=swap');

      .theme-dark {
        --bg: #05070B; --panel: #0A0E15; --card: #0F141D; --hover: rgba(255,255,255,0.035);
        --line: rgba(255,255,255,0.07); --line-strong: rgba(255,255,255,0.14);
        --ink: #E8ECF4; --muted: #7A8597; --track: rgba(255,255,255,0.06);
        --fraud: #FF6B7A; --fraud-soft: rgba(255,107,122,0.12);
        --safe: #3DE0C0; --safe-soft: rgba(61,224,192,0.10);
        --warn: #F5B544; --warn-soft: rgba(245,181,68,0.10); --warn-line: rgba(245,181,68,0.25);
        --ai: #9B8CFF; --ai-soft: rgba(155,140,255,0.12);
        --dot: rgba(255,255,255,0.05);
      }
      .theme-light {
        --bg: #F4F6FA; --panel: #FFFFFF; --card: #FFFFFF; --hover: rgba(15,23,42,0.035);
        --line: rgba(15,23,42,0.08); --line-strong: rgba(15,23,42,0.16);
        --ink: #0D1321; --muted: #677387; --track: rgba(15,23,42,0.07);
        --fraud: #E5354B; --fraud-soft: rgba(229,53,75,0.09);
        --safe: #0E9F87; --safe-soft: rgba(14,159,135,0.09);
        --warn: #C47F0E; --warn-soft: rgba(196,127,14,0.08); --warn-line: rgba(196,127,14,0.25);
        --ai: #6B5BEF; --ai-soft: rgba(107,91,239,0.09);
        --dot: rgba(15,23,42,0.06);
      }

      .font-sans { font-family: 'Geist', ui-sans-serif, system-ui, -apple-system, 'Segoe UI', sans-serif; }
      .font-mono { font-family: 'Geist Mono', ui-monospace, SFMono-Regular, Menlo, monospace; }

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

      .composer {
        background: rgba(10,14,21,0.72);
        border: 1px solid rgba(255,255,255,0.12);
        backdrop-filter: blur(14px); -webkit-backdrop-filter: blur(14px);
        transition: border-color .2s ease, box-shadow .2s ease;
      }
      .composer:focus-within { border-color: rgba(155,140,255,0.55); box-shadow: 0 0 0 4px rgba(155,140,255,0.15), 0 20px 50px -20px rgba(107,91,239,0.5); }

      .verdict::before {
        content: ""; position: absolute; inset: 0; pointer-events: none;
        background: radial-gradient(90% 120% at 100% 0%, var(--vglow), transparent 55%);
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

      @media (prefers-reduced-motion: reduce) { .shimmer { animation: none !important; } }
    `}</style>
  );
}
