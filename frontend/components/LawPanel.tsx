"use client";
import Link from "next/link";
import { useEffect, useState } from "react";
import { ExtractResponse, extract } from "@/lib/api";
import { ErrorNote, PassageRange, Spinner } from "./Bits";

export function LawPanel({ judgmentId, onCite }: { judgmentId: number; onCite: (r: PassageRange) => void }) {
  const [data, setData] = useState<ExtractResponse | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    extract(judgmentId).then(setData).catch((e) => setError(e instanceof Error ? e.message : "Failed"));
  }, [judgmentId]);

  if (error) return <ErrorNote message={error} />;
  if (!data) return <Spinner label="Finding the laws and cases cited" />;
  const jump = (first: number | null) => first !== null && onCite({ start: first, end: first + 120 });

  return (
    <div className="space-y-8">
      <section>
        <h3 className="font-serif text-lg font-semibold">Statutes, sections and articles</h3>
        {data.statutes.length === 0 && <p className="mt-2 text-sm text-muted">None found.</p>}
        <ul className="mt-2 divide-y divide-rule">
          {data.statutes.map((s) => (
            <li key={s.normalized} className="py-2 text-sm">
              <div className="flex items-baseline justify-between gap-3">
                <button type="button" onClick={() => jump(s.first_char)} className="text-left font-medium text-indigo underline-offset-4 hover:underline">
                  {s.display}
                </button>
                <span className="shrink-0 text-xs text-muted">{s.mentions} {s.mentions === 1 ? "mention" : "mentions"}</span>
              </div>
              {s.act && <p className="text-xs text-muted">{s.act}</p>}
              {s.other_judgments_count > 0 && (
                <p className="mt-1 text-xs text-muted">
                  Also cited in {s.other_judgments_count} other {s.other_judgments_count === 1 ? "judgment" : "judgments"}:{" "}
                  {s.other_judgments.map((o, i) => (
                    <span key={o.id}>
                      {i > 0 && ", "}
                      <Link href={`/judgments/${o.id}`} className="text-indigo underline underline-offset-2">{o.title ?? `Judgment ${o.id}`}</Link>
                    </span>
                  ))}
                </p>
              )}
            </li>
          ))}
        </ul>
      </section>
      <section>
        <h3 className="font-serif text-lg font-semibold">Earlier cases cited</h3>
        {data.precedents.length === 0 && <p className="mt-2 text-sm text-muted">None found.</p>}
        <ul className="mt-2 divide-y divide-rule">
          {data.precedents.map((p) => (
            <li key={p.display} className="py-2 text-sm">
              <button type="button" onClick={() => jump(p.first_char)} className="text-left font-medium text-indigo underline-offset-4 hover:underline">
                {p.case_name ?? p.citation}
              </button>
              {p.case_name && <p className="text-xs text-muted">{p.citation}</p>}
              {p.linked_judgment && (
                <p className="mt-1 text-xs">
                  In this library:{" "}
                  <Link href={`/judgments/${p.linked_judgment.id}`} className="text-indigo underline underline-offset-2">
                    {p.linked_judgment.title ?? `Judgment ${p.linked_judgment.id}`}
                  </Link>
                </p>
              )}
            </li>
          ))}
        </ul>
      </section>
    </div>
  );
}
