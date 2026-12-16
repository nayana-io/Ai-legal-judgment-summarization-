"use client";
import { useState } from "react";
import { PredictResponse, predict } from "@/lib/api";
import { ErrorNote, Notice, PassageRange } from "./Bits";

export function PredictPanel({ judgmentId, onCite }: { judgmentId: number; onCite: (r: PassageRange) => void }) {
  const [res, setRes] = useState<PredictResponse | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  async function run() {
    setBusy(true);
    setError(null);
    try {
      setRes(await predict(judgmentId));
    } catch (e) {
      setError(e instanceof Error ? e.message : "Failed");
    } finally {
      setBusy(false);
    }
  }
  const p = res?.prediction;
  return (
    <div className="space-y-4">
      <Notice>Experimental. This model learned from a public dataset and is right only about two times in three. It is not a forecast of what a court will do.</Notice>
      <button type="button" onClick={run} disabled={busy} className="rounded-sm bg-indigo px-4 py-2 text-sm font-medium text-white disabled:opacity-40">
        {busy ? "Working" : "Predict the outcome from the text before the decision"}
      </button>
      {error && <ErrorNote message={error} />}
      {res && !res.available && <p className="text-sm text-muted">{res.reason}</p>}
      {p && (
        <div>
          <p className="font-serif text-xl">
            Predicted: <strong>{p.label === "allowed" ? "Appeal or petition allowed" : "Appeal or petition dismissed"}</strong>
          </p>
          <p className="text-sm text-muted">Model confidence {(p.confidence * 100).toFixed(0)}%. {p.decision_text_removed ? "The written decision was removed before predicting." : ""}</p>
          <h3 className="mt-4 font-serif text-lg font-semibold">Sentences that moved the prediction most</h3>
          <ul className="mt-2 space-y-2">
            {p.explanation.map((e, i) => (
              <li key={i} className="rounded-sm bg-white p-2 text-sm">
                <span className={`mr-2 text-xs font-medium ${e.effect === "supports" ? "text-court" : "text-seal"}`}>
                  {e.effect === "supports" ? "Pushes toward the prediction" : "Pushes against it"}
                </span>
                <button type="button" onClick={() => onCite({ start: e.char_start, end: e.char_end })} className="text-left font-serif italic hover:underline">
                  {e.text}
                </button>
              </li>
            ))}
          </ul>
          <p className="mt-3 text-xs text-muted">{p.note}</p>
        </div>
      )}
    </div>
  );
}
