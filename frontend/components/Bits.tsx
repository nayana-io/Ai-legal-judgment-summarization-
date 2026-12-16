import { ChunkRef, Evidence, pageLabel } from "@/lib/api";

export interface PassageRange { start: number; end: number }

/** Page tags for a summary item. A click jumps to the supporting sentence (or, failing that, the cited chunk). */
export function CitationChips({
  sources,
  evidence = [],
  refs,
  onCite,
}: {
  sources: number[];
  evidence?: Evidence[];
  refs: Record<string, ChunkRef>;
  onCite: (r: PassageRange) => void;
}) {
  return (
    <span className="ml-1 inline-flex flex-wrap gap-1 align-baseline">
      {sources.map((s) => {
        const r = refs[String(s)];
        if (!r) return null;
        const ev = evidence.find((e) => e.chunk === s);
        return (
          <button
            key={s}
            type="button"
            onClick={() => onCite(ev ? { start: ev.start, end: ev.end } : { start: r.char_start, end: r.char_end })}
            aria-label={`Show the source passage on ${pageLabel(r)}`}
            className="rounded-full border border-indigo/30 bg-indigo-soft px-2 text-[11px] font-medium leading-5 text-indigo hover:bg-indigo hover:text-white"
          >
            {pageLabel(r)}
          </button>
        );
      })}
    </span>
  );
}

export function ErrorNote({ message }: { message: string }) {
  return (
    <p role="alert" className="rounded border border-seal/40 bg-white px-3 py-2 text-sm text-seal">
      {message}
    </p>
  );
}

export function Notice({ children }: { children: React.ReactNode }) {
  return <p className="rounded border border-marker-edge/40 bg-marker-soft px-3 py-2 text-sm text-ink">{children}</p>;
}

export function Spinner({ label }: { label: string }) {
  return (
    <p role="status" className="py-6 text-sm text-muted">
      {label}
    </p>
  );
}

export function ScoreBar({ value, max = 1 }: { value: number; max?: number }) {
  const pct = Math.max(2, Math.min(100, (value / max) * 100));
  return (
    <span className="inline-flex items-center gap-2" aria-label={`Relevance score ${value.toFixed(2)}`}>
      <span className="h-1.5 w-24 overflow-hidden rounded-full bg-rule">
        <span className="block h-full rounded-full bg-indigo" style={{ width: `${pct}%` }} />
      </span>
      <span className="text-xs tabular-nums text-muted">{value.toFixed(2)}</span>
    </span>
  );
}

export function StatusChip({ status }: { status: string }) {
  const tone =
    status === "indexed" ? "bg-court/10 text-court" : status === "failed" ? "bg-seal/10 text-seal" : "bg-marker-soft text-ink";
  const label = status === "indexed" ? "Ready" : status === "failed" ? "Failed" : status === "processing" ? "Processing" : "Queued";
  return <span className={`rounded px-2 py-0.5 text-xs font-medium ${tone}`}>{label}</span>;
}
