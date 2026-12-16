"use client";
import Link from "next/link";
import { useParams } from "next/navigation";
import { useCallback, useEffect, useState } from "react";
import { DocumentResponse, Judgment, formatDate, getDocument, getJudgment } from "@/lib/api";
import { useConfig } from "@/lib/useConfig";
import { ErrorNote, PassageRange, Spinner, StatusChip } from "@/components/Bits";
import { DocumentViewer } from "@/components/DocumentViewer";
import { SummaryPanel } from "@/components/SummaryPanel";
import { QAPanel } from "@/components/QAPanel";
import { LawPanel } from "@/components/LawPanel";
import { SimilarPanel } from "@/components/SimilarPanel";
import { PredictPanel } from "@/components/PredictPanel";

type Tab = "summary" | "ask" | "law" | "similar" | "outcome";

export default function JudgmentPage() {
  const params = useParams<{ id: string }>();
  const id = Number(params.id);
  const config = useConfig();
  const [judgment, setJudgment] = useState<Judgment | null>(null);
  const [doc, setDoc] = useState<DocumentResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [tab, setTab] = useState<Tab>("summary");
  const [language, setLanguage] = useState("en");
  const [highlights, setHighlights] = useState<PassageRange[]>([]);
  const [focusToken, setFocusToken] = useState(0);

  const cite = useCallback((r: PassageRange) => {
    setHighlights([r]);
    setFocusToken((t) => t + 1);
  }, []);

  useEffect(() => {
    let stop = false;
    async function load() {
      try {
        const j = await getJudgment(id);
        if (stop) return;
        setJudgment(j);
        if (j.status === "indexed") setDoc(await getDocument(id));
        else if (j.status !== "failed") setTimeout(load, 2000);
      } catch (e) {
        if (!stop) setError(e instanceof Error ? e.message : "Could not load the judgment");
      }
    }
    load();
    return () => {
      stop = true;
    };
  }, [id]);

  if (error) return <div className="mx-auto max-w-3xl px-4 py-10"><ErrorNote message={error} /></div>;
  if (!judgment) return <div className="mx-auto max-w-3xl px-4"><Spinner label="Loading the judgment" /></div>;
  if (judgment.status !== "indexed") {
    return (
      <div className="mx-auto max-w-3xl px-4 py-10">
        <p className="font-serif text-xl">{judgment.title ?? judgment.filename}</p>
        <p className="mt-2"><StatusChip status={judgment.status} /></p>
        {judgment.error && <p className="mt-3 text-sm text-seal">{judgment.error}</p>}
        <p className="mt-4"><Link href="/" className="text-indigo underline underline-offset-4">Back to the library</Link></p>
      </div>
    );
  }

  const tabs: { key: Tab; label: string }[] = [
    { key: "summary", label: "Summary" },
    { key: "ask", label: "Ask" },
    { key: "law", label: "Laws and cases" },
    { key: "similar", label: "Similar cases" },
    ...(config?.prediction_enabled ? [{ key: "outcome" as Tab, label: "Outcome" }] : []),
  ];
  const meta: [string, string | null][] = [
    ["Court", judgment.court],
    ["Case number", judgment.case_number],
    ["Decided on", formatDate(judgment.decision_date) || null],
    ["Bench", judgment.bench],
    ["Citation", judgment.citation],
    ["Length", `${judgment.num_pages} ${judgment.num_pages === 1 ? "page" : "pages"}${judgment.ocr_used ? ", read with OCR" : ""}`],
  ];

  return (
    <div className="mx-auto grid max-w-[88rem] gap-10 px-4 py-8 lg:grid-cols-[minmax(0,1fr)_minmax(0,33rem)]">
      <article className="min-w-0 lg:max-w-[46rem]">
        <p className="text-sm"><Link href="/" className="text-indigo underline underline-offset-4">Library</Link></p>
        <h1 className="mt-2 font-serif text-3xl font-semibold leading-tight">{judgment.title ?? judgment.filename}</h1>
        <dl className="mt-4 grid grid-cols-[auto_1fr] gap-x-6 gap-y-1 text-sm">
          {meta.filter(([, v]) => v).map(([k, v]) => (
            <div key={k} className="contents">
              <dt className="text-muted">{k}</dt>
              <dd>{v}</dd>
            </div>
          ))}
        </dl>
        <div className="mt-8">
          {doc ? (
            <DocumentViewer text={doc.text} pageOffsets={doc.page_offsets} highlights={highlights} focusToken={focusToken} />
          ) : (
            <Spinner label="Loading the text" />
          )}
        </div>
      </article>

      <aside className="order-first min-w-0 lg:order-none lg:sticky lg:top-4 lg:max-h-[calc(100vh-2rem)] lg:self-start lg:overflow-y-auto lg:pr-2">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div role="tablist" aria-label="Judgment tools" className="flex flex-wrap gap-1">
            {tabs.map((t) => (
              <button
                key={t.key}
                role="tab"
                id={`tab-${t.key}`}
                aria-selected={tab === t.key}
                aria-controls={`panel-${t.key}`}
                type="button"
                onClick={() => setTab(t.key)}
                className={`rounded-sm px-3 py-1.5 text-sm ${tab === t.key ? "bg-ink text-white" : "text-ink hover:bg-indigo-soft"}`}
              >
                {t.label}
              </button>
            ))}
          </div>
          {(tab === "summary" || tab === "ask") && config && (
            <label className="flex items-center gap-2 text-xs text-muted">
              Language
              <select value={language} onChange={(e) => setLanguage(e.target.value)} className="rounded-sm border border-rule bg-white px-2 py-1 text-sm text-ink">
                {config.languages.map((l) => (
                  <option key={l.code} value={l.code} disabled={l.code !== "en" && !config.translation_backend}>
                    {l.name}{l.code !== "en" && !config.translation_backend ? " (needs a translation backend)" : ""}
                  </option>
                ))}
              </select>
            </label>
          )}
        </div>

        <div role="tabpanel" id={`panel-${tab}`} aria-labelledby={`tab-${tab}`} className="mt-5">
          {tab === "summary" && <SummaryPanel judgmentId={id} language={language} onCite={cite} />}
          {tab === "ask" && <QAPanel judgmentId={id} language={language} onCite={cite} />}
          {tab === "law" && <LawPanel judgmentId={id} onCite={cite} />}
          {tab === "similar" && <SimilarPanel judgmentId={id} />}
          {tab === "outcome" && <PredictPanel judgmentId={id} onCite={cite} />}
        </div>
      </aside>
    </div>
  );
}
