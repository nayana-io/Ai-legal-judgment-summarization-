"""Prompt templates. Bump PROMPT_VERSION whenever a prompt changes (it is stored with each summary)."""
from __future__ import annotations

PROMPT_VERSION = "2026-11-v1"

SYSTEM_ANALYST = (
    "You are a meticulous legal analyst who summarises Indian court judgments.\n"
    "Rules you never break:\n"
    "1. Use ONLY information found in the text you are given. Never add facts, names, dates, section numbers, "
    "citations or holdings from memory.\n"
    "2. Keep names, numbers, dates and statutory references exactly as they appear in the text.\n"
    '3. Every item cites the chunk ids it is based on, as integers in "sources" (the marker [C12] means id 12).\n'
    "4. If the text does not support a field, return an empty list or empty string for it. Do not guess.\n"
    "5. Reply with one valid JSON object and nothing else: no markdown fences, no commentary."
)

SHAPE = """{
  "overview": "3-4 sentences: who went to court, about what, and how it ended",
  "facts": [{"text": "...", "sources": [0]}],
  "legal_issues": [{"text": "...", "sources": [0]}],
  "arguments_petitioner": [{"text": "...", "sources": [0]}],
  "arguments_respondent": [{"text": "...", "sources": [0]}],
  "reasoning": [{"text": "...", "sources": [0]}],
  "verdict": {"outcome": "allowed | dismissed | partly_allowed | disposed | remanded | convicted | acquitted | other | unknown",
              "text": "the operative decision in 1-2 sentences",
              "directions": ["each concrete direction or relief ordered"], "sources": [0]},
  "statutes_cited": ["Section 138 NI Act"]
}"""

GUIDE = """Guidance:
- facts: the key background events in order (4-8 items).
- legal_issues: the questions the court had to decide (1-5 items), phrased as questions where possible.
- arguments_petitioner: points argued by the appellant/petitioner/complainant side. arguments_respondent: points argued by the respondent/accused/State side.
- reasoning: the court's main reasons, including the statutes and precedents it relied on (3-8 items).
- verdict: what the court finally decided, plus concrete directions (costs, compensation, remand, deadlines).
- Each item is at most two sentences. "sources" lists only chunk ids that directly support that item."""


def single_pass_prompt(title: str | None, excerpt: str) -> str:
    return (
        f"Summarise the judgment below for legal professionals.\nCase: {title or 'unknown'}\n\n"
        f"JUDGMENT TEXT\n{excerpt}\n\nReturn JSON with exactly this shape:\n{SHAPE}\n\n{GUIDE}"
    )


def map_prompt(title: str | None, excerpt: str, part: int, total: int) -> str:
    return (
        f"This is part {part} of {total} of a long judgment. Extract notes ONLY from this part; "
        f'leave "overview" as "" and use empty lists for anything this part does not cover.\n'
        f"Case: {title or 'unknown'}\n\nJUDGMENT TEXT (PART {part}/{total})\n{excerpt}\n\n"
        f"Return JSON with exactly this shape:\n{SHAPE}\n\n{GUIDE}"
    )


def reduce_prompt(title: str | None, notes_json: str, final: bool) -> str:
    ending = (
        'Write the final "overview" (3-4 sentences) and make sure "verdict" reflects the court\'s final decision, '
        "which normally appears in the LAST part."
        if final
        else 'Leave "overview" as "".'
    )
    return (
        "Below are partial notes extracted from consecutive parts of ONE judgment. Merge them into a single summary: "
        "remove duplicates, keep a logical order, keep at most 8 items per list, and union the sources of merged items. "
        "Do not add anything that is not in the notes.\n"
        f"Case: {title or 'unknown'}\n\nNOTES\n{notes_json}\n\n{ending}\n"
        f"Return JSON with exactly this shape:\n{SHAPE}"
    )


def simple_prompt(summary_json: str) -> str:
    return (
        "Rewrite this structured legal summary in plain language for a person with no legal training "
        "(think of a school student reading it).\n"
        "Rules:\n- Short sentences (under 20 words) and everyday words.\n"
        "- If a legal term is unavoidable, explain it in brackets the first time it appears.\n"
        "- Keep names, amounts, dates and section numbers exactly as they are.\n"
        "- Do not add information, opinions or advice, and do not predict what will happen next.\n"
        '- Keep the same "sources" for every item, and keep "outcome" unchanged.\n\n'
        f"SUMMARY\n{summary_json}\n\n"
        f'Return JSON with the same shape as the input, plus "glossary": [{{"term": "...", "meaning": "..."}}] '
        "listing at most 8 legal terms used in your text, each explained in one short sentence."
    )


QA_SYSTEM = (
    "You answer questions about ONE Indian court judgment using only the passages provided. "
    "You never use outside knowledge about the case or the law. Reply with a single valid JSON object only."
)


def qa_prompt(question: str, context: str) -> str:
    return (
        f"QUESTION\n{question}\n\nPASSAGES (each starts with its chunk id)\n{context}\n\n"
        'Return JSON: {"found": true | false, "answer": "...", '
        '"citations": [{"chunk": <chunk id integer>, "quote": "<exact words copied from that passage, at most 40 words>"}]}\n'
        "Rules:\n"
        '- If the passages do not contain the answer, return {"found": false, "answer": "Not found in the judgment", "citations": []}.\n'
        "- Every claim in the answer needs a citation whose quote is copied verbatim from the passage.\n"
        "- Answer in clear, simple English in at most 4 sentences."
    )


TRANSLATE_SYSTEM = (
    "You are a professional legal translator. Translate faithfully into the requested Indian language. "
    "Keep names, numbers, dates, section numbers and case citations unchanged. Reply with JSON only."
)


def translate_prompt(language_name: str, sentences_json: str) -> str:
    return (
        f"Translate each string in this JSON array from English into {language_name}.\n{sentences_json}\n\n"
        "Return a JSON array of the same length with the translations in the same order. No commentary."
    )
