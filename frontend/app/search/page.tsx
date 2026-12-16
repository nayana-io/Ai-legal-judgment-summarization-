"use client";
import { useState } from "react";
import { Filters, SearchHit, search, searchByUpload } from "@/lib/api";
import { ErrorNote, Notice, Spinner } from "@/components/Bits";
import { HitList } from "@/components/SimilarPanel";
import { useConfig } from "@/lib/useConfig";

const EXAMPLES = [
  "dishonour of cheque for insufficient funds and statutory notice",
  "anticipatory bail where the accused says he was falsely implicated",
  "landlord seeks eviction of tenant for bona fide requirement",
];

export default function SearchPage() {
  const config = useConfig();
  const [query, setQuery] = useState("");
  const [f, setF] = useState({ court: "", yearFrom: "", yearTo: "", statute: "" });
  const [hits, setHits] = useState<SearchHit[] | null>(null);
  const [info, setInfo] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  function filters(): Filters {
    const out: Filters = {};
    if (f.court.trim()) out.court = f.court.trim();
    if (f.statute.trim()) out.statute = f.statute.trim();
    if (f.yearFrom) out.year_from = Number(f.yearFrom);
    if (f.yearTo) out.year_to = Number(f.yearTo);
    return out;
  }

  async function run(q: string) {
    if (q.trim().length < 3) return;
    setBusy(true);
    setError(null);
    try {
      const r = await search(q.trim(), filters());
      setHits(r.results);
      setInfo(`Ranked with ${r.embedding_model}`);
    } catch (e) {
      setError(e instanceof Error ? e.message : "Search failed");
    } finally {
      setBusy(false);
    }
  }

  async function byFile(file: File) {
    setBusy(true);
    setError(null);
    try {
      const r = await searchByUpload(file);
      setHits(r.results);
      setInfo(`Cases similar to ${file.name} (the file was not saved). Ranked with ${r.embedding_model}`);
    } catch (e) {
      setError(e instanceof Error ? e.message : "Search failed");
    } finally {
      setBusy(false);
    }
  }

  const input = "w-full rounded-sm border border-rule bg-white px-3 py-2 text-sm";
  return (
    <div className="mx-auto max-w-4xl px-4 py-10">
      <h1 className="font-serif text-3xl font-semibold">Find cases by meaning</h1>
      <p className="mt-2 max-w-[60ch] text-muted">
        Describe the facts or the legal question in your own words. Results are ranked by how close they are in meaning, and cases that cite the
        same sections are lifted.
      </p>
      {config && !config.embedding.semantic && (
        <div className="mt-4"><Notice>Demo mode: ranking uses word overlap, not meaning. Install the ML requirements for semantic search.</Notice></div>
      )}

      <form className="mt-6" onSubmit={(e) => { e.preventDefault(); run(query); }}>
        <label htmlFor="q" className="text-sm font-medium">What are you looking for?</label>
        <textarea id="q" value={query} onChange={(e) => setQuery(e.target.value)} rows={3} className={`${input} mt-1 font-serif text-base`}
          placeholder="For example: a cheque was returned unpaid and the drawer says the notice was not served" />
        <ul className="mt-2 flex flex-wrap gap-2">
          {EXAMPLES.map((x) => (
            <li key={x}><button type="button" onClick={() => { setQuery(x); run(x); }} className="rounded-full border border-rule bg-white px-3 py-1 text-xs hover:border-indigo hover:text-indigo">{x}</button></li>
          ))}
        </ul>
        <fieldset className="mt-5 grid gap-3 sm:grid-cols-4">
          <legend className="mb-1 text-sm font-medium">Narrow the search (optional)</legend>
          <label className="text-xs text-muted">Court<input className={`${input} mt-1`} value={f.court} onChange={(e) => setF({ ...f, court: e.target.value })} placeholder="Karnataka" /></label>
          <label className="text-xs text-muted">Decided from year<input className={`${input} mt-1`} inputMode="numeric" value={f.yearFrom} onChange={(e) => setF({ ...f, yearFrom: e.target.value })} placeholder="2018" /></label>
          <label className="text-xs text-muted">Decided up to year<input className={`${input} mt-1`} inputMode="numeric" value={f.yearTo} onChange={(e) => setF({ ...f, yearTo: e.target.value })} placeholder="2024" /></label>
          <label className="text-xs text-muted">Cites<input className={`${input} mt-1`} value={f.statute} onChange={(e) => setF({ ...f, statute: e.target.value })} placeholder="Section 138 NI Act" /></label>
        </fieldset>
        <div className="mt-5 flex flex-wrap items-center gap-4">
          <button type="submit" disabled={busy || query.trim().length < 3} className="rounded-sm bg-indigo px-5 py-2 text-sm font-medium text-white disabled:opacity-40">Search</button>
          <label className="cursor-pointer text-sm text-indigo underline underline-offset-4">
            Or find cases similar to a judgment you already have
            <input type="file" accept=".pdf,.txt" className="sr-only" onChange={(e) => e.target.files?.[0] && byFile(e.target.files[0])} />
          </label>
        </div>
      </form>

      {error && <div className="mt-6"><ErrorNote message={error} /></div>}
      {busy && <Spinner label="Searching" />}
      {hits && !busy && (
        <section className="mt-8" aria-live="polite">
          <p className="text-xs text-muted">{info}</p>
          <div className="mt-2"><HitList hits={hits} /></div>
        </section>
      )}
    </div>
  );
}
