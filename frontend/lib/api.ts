export const API_URL = (process.env.NEXT_PUBLIC_API_URL ?? "").replace(/\/+$/, "");

export class ApiError extends Error {
  status: number;
  constructor(message: string, status: number) {
    super(message);
    this.status = status;
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let res: Response;
  try {
    res = await fetch(`${API_URL}${path}`, init);
  } catch {
    throw new ApiError("Cannot reach the NyayaSaar API. Is the backend running?", 0);
  }
  if (!res.ok) {
    let detail = res.statusText;
    try {
      const body = await res.json();
      detail = typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail);
    } catch {
      /* keep status text */
    }
    throw new ApiError(detail, res.status);
  }
  if (res.status === 204) return undefined as T;
  return res.json() as Promise<T>;
}

const post = (body: unknown): RequestInit => ({
  method: "POST",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify(body),
});

// ---- types (mirror backend/app/schemas) ------------------------------------------------------
export interface Judgment {
  id: number;
  source_id: string | null;
  filename: string;
  status: string; // queued | processing | indexed | failed
  error: string | null;
  title: string | null;
  court: string | null;
  case_number: string | null;
  decision_date: string | null;
  bench: string | null;
  petitioner: string | null;
  respondent: string | null;
  citation: string | null;
  num_pages: number;
  num_chunks: number;
  ocr_used: boolean;
}
export interface JudgmentBrief {
  id: number;
  source_id: string | null;
  title: string | null;
  court: string | null;
  case_number: string | null;
  decision_date: string | null;
  citation: string | null;
  filename: string;
}
export interface Evidence { chunk: number; start: number; end: number }
export interface SummaryItem { text: string; sources: number[]; evidence: Evidence[] }
export interface Verdict { outcome: string; text: string; directions: string[]; sources: number[]; evidence: Evidence[] }
export interface Summary {
  overview: string;
  facts: SummaryItem[];
  legal_issues: SummaryItem[];
  arguments_petitioner: SummaryItem[];
  arguments_respondent: SummaryItem[];
  reasoning: SummaryItem[];
  verdict: Verdict;
  statutes_cited: string[];
  glossary: { term: string; meaning: string }[];
  notice: string;
}
export interface ChunkRef { page_start: number; page_end: number; char_start: number; char_end: number }
export interface SummaryResponse {
  judgment_id: number;
  mode: string;
  language: string;
  generator: string;
  model: string | null;
  cached: boolean;
  summary: Summary;
  chunk_refs: Record<string, ChunkRef>;
}
export interface DocumentResponse {
  judgment: Judgment;
  text: string;
  page_offsets: number[];
  chunks: { id: number; chunk_index: number; section: string | null; page_start: number; page_end: number; char_start: number; char_end: number }[];
}
export interface Snippet {
  chunk_id: number; chunk_index: number; page_start: number; page_end: number;
  char_start: number; char_end: number; section: string | null; text: string; score: number;
}
export interface SearchHit { judgment: JudgmentBrief; score: number; snippets: Snippet[]; matched_statutes: string[] }
export interface SearchResponse { mode: string; embedding_model: string; results: SearchHit[] }
export interface Filters { court?: string; year_from?: number; year_to?: number; statute?: string }
export interface Citation {
  chunk_id: number; chunk_index: number; page_start: number; page_end: number;
  quote: string; char_start: number; char_end: number; verified: boolean;
}
export interface QAResponse { found: boolean; answer: string; citations: Citation[]; mode: string }
export interface LinkedJudgment { id: number; title: string | null; court: string | null }
export interface Statute {
  display: string; normalized: string; kind: string; act: string | null; section: string | null;
  mentions: number; first_char: number | null; other_judgments_count: number; other_judgments: LinkedJudgment[];
}
export interface Precedent {
  display: string; case_name: string | null; citation: string | null; mentions: number;
  first_char: number | null; linked_judgment: LinkedJudgment | null;
}
export interface ExtractResponse { statutes: Statute[]; precedents: Precedent[] }
export interface Prediction {
  label: string; prob_allowed: number; confidence: number; decision_text_removed: boolean; note: string;
  explanation: { text: string; delta: number; effect: string; char_start: number; char_end: number }[];
}
export interface PredictResponse { available: boolean; reason: string | null; prediction: Prediction | null }
export interface Config {
  app: string;
  llm: { provider: string; model: string | null; error?: string };
  embedding: { kind: string; model: string; semantic: boolean };
  translation_backend: string | null;
  languages: { code: string; name: string }[];
  prediction_enabled: boolean;
  ingest_mode: string;
  sample_loader: boolean;
  disclaimer: string;
}
export interface EvalMetricsMean { [k: string]: number }
export interface EvalRun {
  id: number; suite: string; status: string; error: string | null; created_at: string; finished_at: string | null;
  charts: string[];
  metrics: {
    summarization?: {
      n: number;
      rouge: { implementation: string; rouge1: PRF; rouge2: PRF; rougeL: PRF };
      bertscore: { available: boolean; model?: string; precision?: number; recall?: number; f1?: number; error?: string };
    };
    retrieval?: { n_queries: number; mean: EvalMetricsMean; embedding_model?: string };
    hallucination?: {
      method: string; sentences: number; supported_ratio: number;
      unsupported_examples: { source_id: string; sentence: string; missing_entities: string[] }[];
    };
  } | null;
}
export interface PRF { precision: number; recall: number; f1: number }

// ---- calls --------------------------------------------------------------------------------------
export const getConfig = () => request<Config>("/api/config");
export const listJudgments = () => request<{ items: Judgment[]; total: number }>("/api/judgments?limit=200");
export const getJudgment = (id: number) => request<Judgment>(`/api/judgments/${id}`);
export const getDocument = (id: number) => request<DocumentResponse>(`/api/judgments/${id}/document`);
export const loadSamples = () => request<{ items: Judgment[]; total: number }>("/api/judgments/load-samples", { method: "POST" });
export const deleteJudgment = (id: number) => request<void>(`/api/judgments/${id}`, { method: "DELETE" });
export function uploadJudgment(file: File) {
  const body = new FormData();
  body.append("file", file);
  return request<{ judgment: Judgment; created: boolean; message: string }>("/api/judgments/upload", { method: "POST", body });
}
export const summarize = (judgment_id: number, mode: string, language: string, force = false) =>
  request<SummaryResponse>("/api/summarize", post({ judgment_id, mode, language, force }));
export const search = (query: string, filters: Filters, k = 10) => request<SearchResponse>("/api/search", post({ query, k, filters }));
export const similar = (judgment_id: number, k = 6) => request<SearchResponse>("/api/search/similar", post({ judgment_id, k }));
export function searchByUpload(file: File, k = 10) {
  const body = new FormData();
  body.append("file", file);
  body.append("k", String(k));
  return request<SearchResponse>("/api/search/upload", { method: "POST", body });
}
export const ask = (judgment_id: number, question: string, language: string) =>
  request<QAResponse>("/api/qa", post({ judgment_id, question, language }));
export const extract = (id: number) => request<ExtractResponse>(`/api/judgments/${id}/extract`);
export const predict = (judgment_id: number) => request<PredictResponse>("/api/predict", post({ judgment_id }));
export const startEval = (suites: string[], bertscore: boolean) =>
  request<EvalRun>("/api/eval/run", post({ suites, bertscore }));
export const listEvalRuns = () => request<EvalRun[]>("/api/eval/runs");
export const getEvalRun = (id: number) => request<EvalRun>(`/api/eval/runs/${id}`);
export const evalReportUrl = (id: number) => `${API_URL}/api/eval/runs/${id}/report`;
export const evalChartUrl = (id: number, name: string) => `${API_URL}/api/eval/runs/${id}/charts/${name}`;

// ---- helpers ------------------------------------------------------------------------------------
export function formatDate(iso: string | null): string {
  if (!iso) return "";
  const d = new Date(`${iso}T00:00:00`);
  return Number.isNaN(d.getTime()) ? iso : d.toLocaleDateString("en-IN", { day: "numeric", month: "long", year: "numeric" });
}
export function pageLabel(r: { page_start: number; page_end: number }): string {
  return r.page_start === r.page_end ? `p. ${r.page_start}` : `pp. ${r.page_start}\u2013${r.page_end}`;
}
export const OUTCOME_LABEL: Record<string, string> = {
  allowed: "Allowed",
  dismissed: "Dismissed",
  partly_allowed: "Partly allowed",
  disposed: "Disposed of",
  remanded: "Sent back to the lower court",
  convicted: "Conviction upheld",
  acquitted: "Acquitted",
  other: "Other",
  unknown: "Not clear from the text",
};
