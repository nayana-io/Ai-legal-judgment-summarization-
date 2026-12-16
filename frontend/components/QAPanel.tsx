"use client";
import { useRef, useState } from "react";
import { QAResponse, ask, pageLabel } from "@/lib/api";
import { PassageRange } from "./Bits";

interface Turn {
  question: string;
  result?: QAResponse;
  error?: string;
}

const SUGGESTIONS = ["What was the final order?", "What were the main issues the court decided?", "What reasons did the court give?"];

export function QAPanel({ judgmentId, language, onCite }: { judgmentId: number; language: string; onCite: (r: PassageRange) => void }) {
  const [turns, setTurns] = useState<Turn[]>([]);
  const [question, setQuestion] = useState("");
  const [busy, setBusy] = useState(false);
  const input = useRef<HTMLInputElement>(null);

  async function submit(q: string) {
    const text = q.trim();
    if (text.length < 3 || busy) return;
    setBusy(true);
    setQuestion("");
    const index = turns.length;
    setTurns((t) => [...t, { question: text }]);
    try {
      const result = await ask(judgmentId, text, language);
      setTurns((t) => t.map((x, i) => (i === index ? { ...x, result } : x)));
    } catch (e) {
      setTurns((t) => t.map((x, i) => (i === index ? { ...x, error: e instanceof Error ? e.message : "Something went wrong" } : x)));
    } finally {
      setBusy(false);
      input.current?.focus();
    }
  }

  return (
    <div>
      <p className="text-sm text-muted">
        Answers use only this judgment. Every answer quotes the passage it came from, or says that nothing was found.
      </p>
      <form
        className="mt-3 flex gap-2"
        onSubmit={(e) => {
          e.preventDefault();
          submit(question);
        }}
      >
        <label className="sr-only" htmlFor="qa-input">Your question about this judgment</label>
        <input
          id="qa-input"
          ref={input}
          value={question}
          onChange={(e) => setQuestion(e.target.value)}
          placeholder="Ask about this judgment"
          className="min-w-0 flex-1 rounded-sm border border-rule bg-white px-3 py-2 text-sm"
        />
        <button type="submit" disabled={busy || question.trim().length < 3} className="rounded-sm bg-indigo px-4 py-2 text-sm font-medium text-white disabled:opacity-40">
          Ask
        </button>
      </form>
      {turns.length === 0 && (
        <ul className="mt-3 flex flex-wrap gap-2">
          {SUGGESTIONS.map((s) => (
            <li key={s}>
              <button type="button" onClick={() => submit(s)} className="rounded-full border border-rule bg-white px-3 py-1 text-xs hover:border-indigo hover:text-indigo">
                {s}
              </button>
            </li>
          ))}
        </ul>
      )}

      <ol className="mt-5 space-y-6">
        {turns.map((t, i) => (
          <li key={i}>
            <p className="text-sm font-medium">{t.question}</p>
            {!t.result && !t.error && <p role="status" className="mt-1 text-sm text-muted">Looking through the judgment</p>}
            {t.error && <p role="alert" className="mt-1 text-sm text-seal">{t.error}</p>}
            {t.result && !t.result.found && (
              <div className="mt-1 border-l-4 border-slate-300 pl-3">
                <p className="text-sm italic text-muted">Not found in the judgment</p>
                <p className="text-xs text-muted">No passage in this judgment supports an answer, so none is given.</p>
              </div>
            )}
            {t.result?.found && (
              <div className="mt-1 border-l-4 border-court pl-3">
                <p className="font-serif text-base leading-snug">{t.result.answer}</p>
                {t.result.mode === "extractive" && (
                  <p className="mt-1 text-xs text-muted">No language model is configured, so this is wording taken straight from the judgment.</p>
                )}
                <ul className="mt-3 space-y-2">
                  {t.result.citations.map((c, j) => (
                    <li key={j} className="rounded-sm bg-white p-2 text-sm">
                      <blockquote className="font-serif italic">{c.quote}</blockquote>
                      <button
                        type="button"
                        onClick={() => onCite({ start: c.char_start, end: c.char_end })}
                        className="mt-1 text-xs text-indigo underline underline-offset-4"
                      >
                        Show in the judgment, {pageLabel(c)}
                      </button>
                    </li>
                  ))}
                </ul>
              </div>
            )}
          </li>
        ))}
      </ol>
    </div>
  );
}
