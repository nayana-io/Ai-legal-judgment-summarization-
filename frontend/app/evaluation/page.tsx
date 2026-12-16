"use client";
import { useCallback, useEffect, useState } from "react";
import { EvalRun, PRF, evalChartUrl, evalReportUrl, getEvalRun, listEvalRuns, startEval } from "@/lib/api";
import { ErrorNote, Notice, ScoreBar, Spinner } from "@/components/Bits";

const SUITES = [
  { key: "summarization", label: "Summary quality (ROUGE and BERTScore)" },
  { key: "retrieval", label: "Retrieval relevance (precision, recall, MRR)" },
  { key: "hallucination", label: "Hallucination check against the source" },
];
const f3 = (x: number | undefined) => (x === undefined ? "n/a" : x.toFixed(3));

function PRFRow({ name, v }: { name: string; v: PRF }) {
  return (
    <tr>
      <th scope="row" className="px-3 py-2 text-left font-medium">{name}</th>
      <td className="px-3 py-2 tabular-nums">{f3(v.precision)}</td>
      <td className="px-3 py-2 tabular-nums">{f3(v.recall)}</td>
      <td className="px-3 py-2 tabular-nums">{f3(v.f1)}</td>
    </tr>
  );
}

function RunView({ run }: { run: EvalRun }) {
  const m = run.metrics;
  if (run.status === "failed") return <ErrorNote message={run.error ?? "The run failed"} />;
  if (run.status !== "done" || !m) return <Spinner label="Running the evaluation. Summaries are generated first, so this can take a while." />;
  const ks = m.retrieval ? Array.from(new Set(Object.keys(m.retrieval.mean).filter((k) => k.startsWith("precision@")).map((k) => Number(k.split("@")[1])))).sort((a, b) => a - b) : [];
  return (
    <div className="space-y-10">
      {m.summarization && (
        <section>
          <h3 className="font-serif text-xl font-semibold">Summary quality</h3>
          <p className="text-sm text-muted">{m.summarization.n} judgments compared with their reference summaries. ROUGE implementation: {m.summarization.rouge.implementation}.</p>
          <table className="mt-3 w-full max-w-xl border border-rule bg-white text-sm">
            <thead className="border-b border-rule text-xs text-muted"><tr><th className="px-3 py-2 text-left font-medium">Metric</th><th className="px-3 py-2 text-left font-medium">Precision</th><th className="px-3 py-2 text-left font-medium">Recall</th><th className="px-3 py-2 text-left font-medium">F1</th></tr></thead>
            <tbody className="divide-y divide-rule">
              <PRFRow name="ROUGE-1" v={m.summarization.rouge.rouge1} />
              <PRFRow name="ROUGE-2" v={m.summarization.rouge.rouge2} />
              <PRFRow name="ROUGE-L" v={m.summarization.rouge.rougeL} />
              {m.summarization.bertscore.available && (
                <PRFRow name={`BERTScore (${m.summarization.bertscore.model})`} v={{ precision: m.summarization.bertscore.precision ?? 0, recall: m.summarization.bertscore.recall ?? 0, f1: m.summarization.bertscore.f1 ?? 0 }} />
              )}
            </tbody>
          </table>
          {!m.summarization.bertscore.available && <p className="mt-2 text-xs text-muted">BERTScore was not computed: {m.summarization.bertscore.error}</p>}
        </section>
      )}
      {m.retrieval && (
        <section>
          <h3 className="font-serif text-xl font-semibold">Retrieval relevance</h3>
          <p className="text-sm text-muted">{m.retrieval.n_queries} labelled queries. Mean reciprocal rank {f3(m.retrieval.mean.mrr)}. Embedding: {m.retrieval.embedding_model}.</p>
          <table className="mt-3 w-full max-w-2xl border border-rule bg-white text-sm">
            <thead className="border-b border-rule text-xs text-muted"><tr><th className="px-3 py-2 text-left font-medium">Top k</th><th className="px-3 py-2 text-left font-medium">Precision at k</th><th className="px-3 py-2 text-left font-medium">Recall at k</th><th className="px-3 py-2 text-left font-medium">nDCG at k</th></tr></thead>
            <tbody className="divide-y divide-rule">
              {ks.map((k) => (
                <tr key={k}>
                  <th scope="row" className="px-3 py-2 text-left font-medium">{k}</th>
                  <td className="px-3 py-2"><ScoreBar value={m.retrieval!.mean[`precision@${k}`]} /></td>
                  <td className="px-3 py-2"><ScoreBar value={m.retrieval!.mean[`recall@${k}`]} /></td>
                  <td className="px-3 py-2"><ScoreBar value={m.retrieval!.mean[`ndcg@${k}`]} /></td>
                </tr>
              ))}
            </tbody>
          </table>
        </section>
      )}
      {m.hallucination && (
        <section>
          <h3 className="font-serif text-xl font-semibold">Hallucination check</h3>
          <p className="text-sm text-muted">Method: {m.hallucination.method}. {m.hallucination.sentences} summary sentences checked against the source text.</p>
          <p className="mt-2 font-serif text-3xl">{(m.hallucination.supported_ratio * 100).toFixed(1)}% <span className="text-base text-muted">of sentences are supported by the judgment</span></p>
          {m.hallucination.unsupported_examples.length > 0 && (
            <ul className="mt-3 space-y-2 text-sm">
              {m.hallucination.unsupported_examples.map((e, i) => (
                <li key={i} className="rounded-sm border-l-4 border-seal bg-white p-2">
                  <span className="text-xs text-muted">{e.source_id}</span>
                  <div className="font-serif">{e.sentence}</div>
                  {e.missing_entities.length > 0 && <div className="text-xs text-seal">Not found in the source: {e.missing_entities.join(", ")}</div>}
                </li>
              ))}
            </ul>
          )}
        </section>
      )}
      {run.charts.length > 0 && (
        <section>
          <h3 className="font-serif text-xl font-semibold">Charts</h3>
          <div className="mt-3 flex flex-wrap gap-4">
            {run.charts.map((c) => (
              // eslint-disable-next-line @next/next/no-img-element
              <img key={c} src={evalChartUrl(run.id, c)} alt={`${c.replace(".png", "")} chart for run ${run.id}`} className="h-auto w-[22rem] max-w-full rounded-sm border border-rule bg-white" />
            ))}
          </div>
        </section>
      )}
      <p><a href={evalReportUrl(run.id)} className="text-sm text-indigo underline underline-offset-4">Download the full report (Markdown)</a></p>
    </div>
  );
}

export default function EvaluationPage() {
  const [runs, setRuns] = useState<EvalRun[]>([]);
  const [selected, setSelected] = useState<EvalRun | null>(null);
  const [suites, setSuites] = useState<string[]>(SUITES.map((s) => s.key));
  const [bert, setBert] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [starting, setStarting] = useState(false);

  const refresh = useCallback(async () => {
    try {
      const list = await listEvalRuns();
      setRuns(list);
      setSelected((cur) => (cur ? list.find((r) => r.id === cur.id) ?? cur : list[0] ?? null));
    } catch (e) {
      setError(e instanceof Error ? e.message : "Could not load runs");
    }
  }, []);

  useEffect(() => { refresh(); }, [refresh]);
  const active = runs.some((r) => r.status === "queued" || r.status === "running");
  useEffect(() => {
    if (!active) return;
    const t = setInterval(async () => { refresh(); if (selected) setSelected(await getEvalRun(selected.id)); }, 3000);
    return () => clearInterval(t);
  }, [active, refresh, selected]);

  async function start() {
    setStarting(true);
    setError(null);
    try {
      const run = await startEval(suites, bert);
      setSelected(run);
      refresh();
    } catch (e) {
      setError(e instanceof Error ? e.message : "Could not start the run");
    } finally {
      setStarting(false);
    }
  }

  return (
    <div className="mx-auto max-w-5xl px-4 py-10">
      <h1 className="font-serif text-3xl font-semibold">Evaluation</h1>
      <p className="mt-2 max-w-[62ch] text-muted">Measure the summaries, the search and the factual grounding of this deployment against labelled data.</p>
      <div className="mt-4"><Notice>The bundled reference summaries and relevance labels are synthetic. They prove the pipeline works end to end; they say nothing about accuracy on real judgments. Put your own labelled files in data/eval.</Notice></div>

      <fieldset className="mt-6 rounded-sm border border-rule bg-white p-4">
        <legend className="px-1 text-sm font-medium">Run a new evaluation</legend>
        <div className="space-y-2 text-sm">
          {SUITES.map((s) => (
            <label key={s.key} className="flex items-center gap-2">
              <input type="checkbox" checked={suites.includes(s.key)} onChange={(e) => setSuites((cur) => e.target.checked ? [...cur, s.key] : cur.filter((x) => x !== s.key))} />
              {s.label}
            </label>
          ))}
          <label className="flex items-center gap-2 text-muted">
            <input type="checkbox" checked={bert} onChange={(e) => setBert(e.target.checked)} />
            Also compute BERTScore (downloads a model the first time)
          </label>
        </div>
        <button type="button" onClick={start} disabled={starting || suites.length === 0} className="mt-4 rounded-sm bg-indigo px-5 py-2 text-sm font-medium text-white disabled:opacity-40">Start evaluation</button>
      </fieldset>

      {error && <div className="mt-6"><ErrorNote message={error} /></div>}

      {runs.length > 0 && (
        <div className="mt-10 grid gap-8 md:grid-cols-[14rem_minmax(0,1fr)]">
          <nav aria-label="Past runs">
            <h2 className="text-sm font-medium">Runs</h2>
            <ul className="mt-2 space-y-1">
              {runs.map((r) => (
                <li key={r.id}>
                  <button type="button" onClick={() => setSelected(r)} aria-current={selected?.id === r.id} className={`w-full rounded-sm px-3 py-2 text-left text-sm ${selected?.id === r.id ? "bg-ink text-white" : "hover:bg-indigo-soft"}`}>
                    Run {r.id}
                    <span className="block text-xs opacity-75">{r.status}, {new Date(r.created_at + "Z").toLocaleString("en-IN", { dateStyle: "medium", timeStyle: "short" })}</span>
                  </button>
                </li>
              ))}
            </ul>
          </nav>
          <div>{selected && <RunView run={selected} />}</div>
        </div>
      )}
    </div>
  );
}
