"use client";
import Link from "next/link";
import { useEffect, useState } from "react";
import { SearchHit, formatDate, pageLabel, similar } from "@/lib/api";
import { ErrorNote, ScoreBar, Spinner } from "./Bits";

export function HitList({ hits }: { hits: SearchHit[] }) {
  if (hits.length === 0) return <p className="text-sm text-muted">No matching judgments found.</p>;
  return (
    <ol className="divide-y divide-rule">
      {hits.map((h) => (
        <li key={h.judgment.id} className="py-4">
          <div className="flex flex-wrap items-baseline justify-between gap-2">
            <Link href={`/judgments/${h.judgment.id}`} className="font-serif text-lg font-semibold text-ink underline-offset-4 hover:underline">
              {h.judgment.title ?? h.judgment.filename}
            </Link>
            <ScoreBar value={h.score} />
          </div>
          <p className="text-sm text-muted">
            {[h.judgment.court, h.judgment.case_number, formatDate(h.judgment.decision_date)].filter(Boolean).join(", ")}
          </p>
          {h.matched_statutes.length > 0 && (
            <ul className="mt-2 flex flex-wrap gap-1.5">
              {h.matched_statutes.map((m) => (
                <li key={m} className="rounded bg-marker-soft px-1.5 py-0.5 text-xs">Also cites {m}</li>
              ))}
            </ul>
          )}
          {h.snippets[0] && (
            <blockquote className="mt-2 border-l-2 border-rule pl-3 font-serif text-sm leading-relaxed text-ink/90">
              {h.snippets[0].text.length > 320 ? `${h.snippets[0].text.slice(0, 320)}…` : h.snippets[0].text}
              <span className="ml-2 font-sans text-xs text-muted">{pageLabel(h.snippets[0])}</span>
            </blockquote>
          )}
        </li>
      ))}
    </ol>
  );
}

export function SimilarPanel({ judgmentId }: { judgmentId: number }) {
  const [hits, setHits] = useState<SearchHit[] | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    similar(judgmentId, 6).then((r) => setHits(r.results)).catch((e) => setError(e instanceof Error ? e.message : "Failed"));
  }, [judgmentId]);

  if (error) return <ErrorNote message={error} />;
  if (!hits) return <Spinner label="Looking for similar cases" />;
  return (
    <div>
      <p className="mb-2 text-sm text-muted">Ranked by closeness in meaning to this judgment, not by shared keywords.</p>
      <HitList hits={hits} />
    </div>
  );
}
