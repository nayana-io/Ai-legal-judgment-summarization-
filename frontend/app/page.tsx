"use client";
import Link from "next/link";
import { useCallback, useEffect, useState } from "react";
import { Judgment, deleteJudgment, formatDate, listJudgments, loadSamples, uploadJudgment } from "@/lib/api";
import { ErrorNote, Notice, StatusChip } from "@/components/Bits";
import { useConfig } from "@/lib/useConfig";

export default function LibraryPage() {
  const config = useConfig();
  const [items, setItems] = useState<Judgment[] | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [dragging, setDragging] = useState(false);

  const refresh = useCallback(async (preserveError = false) => {
    try {
      setItems((await listJudgments()).items);
      if (!preserveError) setError(null);
    } catch (e) {
      setError(e instanceof Error ? e.message : "Could not load the library");
    }
  }, []);

  useEffect(() => {
    refresh();
  }, [refresh]);

  const working = items?.some((j) => j.status === "queued" || j.status === "processing");
  useEffect(() => {
    if (!working) return;
    const t = setInterval(refresh, 2000);
    return () => clearInterval(t);
  }, [working, refresh]);

  async function upload(files: FileList | File[]) {
    setBusy(true);
    setError(null);
    let failed = false;
    try {
      for (const f of Array.from(files)) await uploadJudgment(f);
    } catch (e) {
      failed = true;
      setError(e instanceof Error ? e.message : "Upload failed");
    } finally {
      setBusy(false);
      refresh(failed);
    }
  }

  async function samples() {
    setBusy(true);
    setError(null);
    let failed = false;
    try {
      const res = await loadSamples();
      setItems(res.items);
    } catch (e) {
      failed = true;
      setError(e instanceof Error ? e.message : "Could not load samples");
    } finally {
      setBusy(false);
      if (!failed) refresh(false);
    }
  }

  return (
    <div className="mx-auto max-w-[88rem] px-4 py-10">
      <div className="grid gap-10 lg:grid-cols-[minmax(0,1fr)_minmax(0,26rem)]">
        <div>
          <h1 className="max-w-[28ch] font-serif text-4xl font-semibold leading-tight tracking-tight">
            Upload a judgment. See every line of its summary traced to the page it came from.
          </h1>
          <p className="mt-4 max-w-[60ch] text-lg text-muted">
            NyayaSaar breaks a long judgment into facts, issues, arguments, reasoning and verdict, explains it in plain language,
            finds similar cases by meaning, and answers questions with the exact passage as proof.
          </p>
          <ul className="mt-5 max-w-[60ch] space-y-2 text-sm">
            {config && !config.embedding.semantic && (
              <li><Notice>Search is in demo mode: it matches words, not meaning. Install the ML requirements and set EMBEDDING_BACKEND for real semantic search.</Notice></li>
            )}
            {config && config.llm.provider === "none" && (
              <li><Notice>No language model is configured, so summaries are built from sentences already in the judgment. Set LLM_PROVIDER for fuller, simpler wording.</Notice></li>
            )}
          </ul>
        </div>

        <label
          onDragOver={(e) => { e.preventDefault(); setDragging(true); }}
          onDragLeave={() => setDragging(false)}
          onDrop={(e) => { e.preventDefault(); setDragging(false); upload(e.dataTransfer.files); }}
          className={`flex cursor-pointer flex-col items-center justify-center gap-2 rounded-sm border-2 border-dashed px-6 py-10 text-center ${dragging ? "border-indigo bg-indigo-soft" : "border-rule bg-white"}`}
        >
          <input type="file" accept=".pdf,.txt" multiple className="sr-only" onChange={(e) => e.target.files && upload(e.target.files)} />
          <span className="font-serif text-xl">{busy ? "Working on it" : "Drop judgments here"}</span>
          <span className="text-sm text-muted">PDF or text files, up to 50 MB each. Scanned PDFs are read with OCR.</span>
          <span className="mt-2 rounded-sm bg-indigo px-4 py-2 text-sm font-medium text-white">Choose files</span>
        </label>
      </div>

      {error && <div className="mt-8"><ErrorNote message={error} /></div>}

      <section className="mt-12" aria-labelledby="lib">
        <div className="flex items-baseline justify-between">
          <h2 id="lib" className="font-serif text-2xl font-semibold">Your library</h2>
          {config?.sample_loader && (
            <button type="button" onClick={samples} disabled={busy} className="text-sm text-indigo underline underline-offset-4 disabled:opacity-40">
              Load the sample judgments
            </button>
          )}
        </div>
        {items === null && !error && <p className="mt-4 text-sm text-muted">Loading</p>}
        {items?.length === 0 && (
          <p className="mt-4 text-muted">
            No judgments yet. Upload one above{config?.sample_loader ? ", or load the bundled synthetic samples to try everything out" : ""}.
          </p>
        )}
        {items && items.length > 0 && (
          <div className="mt-4 overflow-x-auto rounded-sm border border-rule bg-white">
            <table className="w-full min-w-[40rem] text-left text-sm">
              <thead className="border-b border-rule text-xs text-muted">
                <tr>
                  <th className="px-4 py-2 font-medium">Case</th>
                  <th className="px-4 py-2 font-medium">Court</th>
                  <th className="px-4 py-2 font-medium">Decided</th>
                  <th className="px-4 py-2 font-medium">Pages</th>
                  <th className="px-4 py-2 font-medium">Status</th>
                  <th className="px-4 py-2"><span className="sr-only">Actions</span></th>
                </tr>
              </thead>
              <tbody className="divide-y divide-rule">
                {items.map((j) => (
                  <tr key={j.id}>
                    <td className="px-4 py-3">
                      {j.status === "indexed" ? (
                        <Link href={`/judgments/${j.id}`} className="font-serif text-base font-semibold text-indigo underline-offset-4 hover:underline">
                          {j.title ?? j.filename}
                        </Link>
                      ) : (
                        <span className="font-serif text-base">{j.title ?? j.filename}</span>
                      )}
                      {j.case_number && <div className="text-xs text-muted">{j.case_number}</div>}
                      {j.error && <div className="mt-1 text-xs text-seal">{j.error}</div>}
                    </td>
                    <td className="px-4 py-3">{j.court ?? ""}</td>
                    <td className="whitespace-nowrap px-4 py-3">{formatDate(j.decision_date)}</td>
                    <td className="px-4 py-3 tabular-nums">{j.num_pages || ""}</td>
                    <td className="px-4 py-3"><StatusChip status={j.status} /></td>
                    <td className="px-4 py-3 text-right">
                      <button
                        type="button"
                        onClick={async () => { if (confirm("Remove this judgment from the library?")) { await deleteJudgment(j.id); refresh(); } }}
                        className="text-xs text-muted underline underline-offset-4 hover:text-seal"
                      >
                        Remove
                      </button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>
    </div>
  );
}
