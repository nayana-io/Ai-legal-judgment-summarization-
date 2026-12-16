"use client";
import { useCallback, useEffect, useState } from "react";
import { OUTCOME_LABEL, SummaryResponse, summarize } from "@/lib/api";
import { CitationChips, ErrorNote, PassageRange, Spinner } from "./Bits";

type Mode = "professional" | "simple";

const KEYS = ["facts", "legal_issues", "arguments_petitioner", "arguments_respondent", "reasoning"] as const;
const TITLES: Record<Mode, Record<string, string>> = {
  professional: {
    facts: "Facts",
    legal_issues: "Legal issues",
    arguments_petitioner: "Arguments for the appellant or petitioner",
    arguments_respondent: "Arguments for the respondent",
    reasoning: "The court's reasoning",
    verdict: "Verdict",
  },
  simple: {
    facts: "What happened",
    legal_issues: "Questions the court had to answer",
    arguments_petitioner: "What the person who went to court said",
    arguments_respondent: "What the other side said",
    reasoning: "Why the court decided this way",
    verdict: "The decision",
  },
};
// The left rule colour is the only thing that tells the section types apart, so it carries meaning.
const ACCENT: Record<string, string> = {
  facts: "border-indigo",
  legal_issues: "border-marker-edge",
  arguments_petitioner: "border-slate-400",
  arguments_respondent: "border-slate-400",
  reasoning: "border-court",
};

export function SummaryPanel({
  judgmentId,
  language,
  onCite,
}: {
  judgmentId: number;
  language: string;
  onCite: (r: PassageRange) => void;
}) {
  const [mode, setMode] = useState<Mode>("professional");
  const [data, setData] = useState<SummaryResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);

  const load = useCallback(
    async (force: boolean) => {
      setLoading(true);
      setError(null);
      try {
        setData(await summarize(judgmentId, mode, language, force));
      } catch (e) {
        setData(null);
        setError(e instanceof Error ? e.message : "Could not create the summary");
      } finally {
        setLoading(false);
      }
    },
    [judgmentId, mode, language],
  );

  useEffect(() => {
    load(false);
  }, [load]);

  const titles = TITLES[mode];
  const s = data?.summary;
  return (
    <div>
      <div className="flex flex-wrap items-center gap-3">
        <div role="radiogroup" aria-label="Summary style" className="inline-flex overflow-hidden rounded border border-rule bg-white text-sm">
          {(["professional", "simple"] as Mode[]).map((m) => (
            <button
              key={m}
              role="radio"
              aria-checked={mode === m}
              type="button"
              onClick={() => setMode(m)}
              className={`px-3 py-1.5 ${mode === m ? "bg-indigo text-white" : "text-ink hover:bg-indigo-soft"}`}
            >
              {m === "professional" ? "Detailed" : "Plain language"}
            </button>
          ))}
        </div>
        <button type="button" onClick={() => load(true)} className="text-sm text-indigo underline underline-offset-4">
          Regenerate
        </button>
      </div>

      {loading && <Spinner label="Preparing the summary. With a language model this can take a minute." />}
      {error && <div className="mt-4"><ErrorNote message={error} /></div>}

      {s && !loading && (
        <div className="mt-3">
          <p className="text-xs text-muted">
            {data.generator === "llm" ? `Written by ${data.model ?? "a language model"} from the judgment text. ` : ""}
            Page tags jump to the supporting sentence in the judgment.
          </p>
          {s.notice && <p className="mt-2 rounded bg-marker-soft px-3 py-2 text-xs text-ink">{s.notice}</p>}
          {s.overview && <p className="mt-4 font-serif text-lg leading-snug">{s.overview}</p>}

          {KEYS.map((k) =>
            s[k].length === 0 ? null : (
              <section key={k} className={`mt-6 border-l-4 pl-4 ${ACCENT[k]}`}>
                <h3 className="font-serif text-lg font-semibold">{titles[k]}</h3>
                <ul className="mt-2 space-y-2 text-[0.95rem]">
                  {s[k].map((item, i) => (
                    <li key={i}>
                      {item.text}
                      <CitationChips sources={item.sources} evidence={item.evidence} refs={data.chunk_refs} onCite={onCite} />
                    </li>
                  ))}
                </ul>
              </section>
            ),
          )}

          <section className="mt-6 rounded border border-ink/25 bg-white p-4">
            <h3 className="font-serif text-lg font-semibold">{titles.verdict}</h3>
            <p className="mt-2 inline-block rounded bg-ink px-2 py-0.5 text-sm font-medium text-white">
              {OUTCOME_LABEL[s.verdict.outcome] ?? s.verdict.outcome}
            </p>
            {s.verdict.text && (
              <p className="mt-2 text-[0.95rem]">
                {s.verdict.text}
                <CitationChips sources={s.verdict.sources} evidence={s.verdict.evidence} refs={data.chunk_refs} onCite={onCite} />
              </p>
            )}
            {s.verdict.directions.length > 0 && (
              <ul className="mt-2 list-disc space-y-1 pl-5 text-[0.95rem]">
                {s.verdict.directions.map((d, i) => (
                  <li key={i}>{d}</li>
                ))}
              </ul>
            )}
          </section>

          {s.statutes_cited.length > 0 && (
            <section className="mt-6">
              <h3 className="font-serif text-lg font-semibold">Laws mentioned</h3>
              <ul className="mt-2 flex flex-wrap gap-2 text-sm">
                {s.statutes_cited.map((x) => (
                  <li key={x} className="rounded border border-rule bg-white px-2 py-0.5">
                    {x}
                  </li>
                ))}
              </ul>
            </section>
          )}

          {s.glossary.length > 0 && (
            <section className="mt-6">
              <h3 className="font-serif text-lg font-semibold">Terms explained</h3>
              <dl className="mt-2 space-y-2 text-sm">
                {s.glossary.map((g) => (
                  <div key={g.term}>
                    <dt className="font-medium">{g.term}</dt>
                    <dd className="text-muted">{g.meaning}</dd>
                  </div>
                ))}
              </dl>
            </section>
          )}
        </div>
      )}
    </div>
  );
}
