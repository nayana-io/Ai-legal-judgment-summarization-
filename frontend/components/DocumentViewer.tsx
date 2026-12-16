"use client";
import { useEffect, useMemo, useRef } from "react";
import { PassageRange } from "./Bits";

interface Props {
  text: string;
  pageOffsets: number[];
  highlights: PassageRange[];
  focusToken: number; // changes every time the user asks to jump to a passage
}

/** The judgment text, page by page. Highlighted ranges are exact character offsets from the API. */
export function DocumentViewer({ text, pageOffsets, highlights, focusToken }: Props) {
  const firstMark = useRef<HTMLElement | null>(null);

  const pages = useMemo(
    () =>
      pageOffsets.map((start, i) => ({
        no: i + 1,
        start,
        end: i + 1 < pageOffsets.length ? Math.max(start, pageOffsets[i + 1] - 2) : text.length,
      })),
    [pageOffsets, text],
  );

  useEffect(() => {
    if (focusToken > 0 && firstMark.current) {
      const reduce = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
      firstMark.current.scrollIntoView({ block: "center", behavior: reduce ? "auto" : "smooth" });
    }
  }, [focusToken]);

  let markAssigned = false;
  return (
    <div className="font-serif text-[1.0625rem] leading-[1.75] text-ink" lang="en">
      {pages.map((p) => {
        const inPage = highlights
          .map((h) => ({ start: Math.max(h.start, p.start), end: Math.min(h.end, p.end) }))
          .filter((h) => h.end > h.start)
          .sort((a, b) => a.start - b.start);
        const parts: React.ReactNode[] = [];
        let cursor = p.start;
        inPage.forEach((h, idx) => {
          if (h.start < cursor) return; // overlapping ranges: keep the first
          if (h.start > cursor) parts.push(text.slice(cursor, h.start));
          const isFirst = !markAssigned;
          markAssigned = true;
          parts.push(
            <mark
              key={`${focusToken}-${idx}`}
              ref={isFirst ? firstMark : undefined}
              className={`rounded-sm bg-marker px-0.5 text-ink [box-decoration-break:clone] ${focusToken > 0 ? "passage-flash" : ""}`}
            >
              {text.slice(h.start, h.end)}
            </mark>,
          );
          cursor = h.end;
        });
        if (cursor < p.end) parts.push(text.slice(cursor, p.end));
        return (
          <section key={p.no} aria-label={`Page ${p.no}`} className="mb-8">
            <h3 className="mb-2 border-b border-rule pb-1 font-sans text-xs font-medium text-muted">Page {p.no}</h3>
            <div className="whitespace-pre-wrap break-words">{parts}</div>
          </section>
        );
      })}
    </div>
  );
}
