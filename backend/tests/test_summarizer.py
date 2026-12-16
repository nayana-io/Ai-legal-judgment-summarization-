import json

import pytest
from conftest import ScriptedLLM, make_chunks

from app.core.config import Settings
from app.schemas.summary import StructuredSummary
from app.services.summarizer import SummarizationError, build_professional_summary, simplify_summary, translate_summary

CHUNKS = [
    "The appellant Ramesh filed a complaint under Section 138 about a dishonoured cheque of Rs. 5,00,000.",
    "The respondent argued that the notice was not served on the correct address of the appellant.",
    "The Court finds the notice was served. In the result, the appeal is dismissed with costs.",
]
VALID = json.dumps({
    "overview": "A cheque case.",
    "facts": [{"text": "Ramesh filed a complaint about a dishonoured cheque of Rs. 5,00,000.", "sources": [0, 99]}],
    "legal_issues": [{"text": "Was the notice served on the correct address?", "sources": []}],
    "verdict": {"outcome": "unknown", "text": "The appeal is dismissed with costs.", "sources": [2]},
})


def settings(**kw):
    return Settings(summary_max_retries=2, **kw)


def test_llm_summary_validates_sources_and_crosschecks_verdict():
    llm = ScriptedLLM([VALID])
    s, gen = build_professional_summary(make_chunks(CHUNKS), title="A v. B", llm=llm, settings=settings(), statutes=["Section 138 NI Act"])
    assert gen == "llm" and len(llm.prompts) == 1
    assert s.facts[0].sources == [0]  # invalid id 99 dropped
    assert s.legal_issues[0].sources == [1]  # missing sources attached by best lexical match
    assert s.verdict.outcome == "dismissed"  # 'unknown' replaced by the rule-based cross-check
    assert "Section 138 NI Act" in s.statutes_cited


def test_invalid_json_is_retried_with_error_feedback():
    llm = ScriptedLLM(["Sure! here you go", VALID])
    s, _ = build_professional_summary(make_chunks(CHUNKS), title=None, llm=llm, settings=settings(), statutes=[])
    assert len(llm.prompts) == 2 and "previous reply was invalid" in llm.prompts[1] and s.facts


def test_gives_up_after_max_retries():
    llm = ScriptedLLM(["nonsense"])
    with pytest.raises(SummarizationError):
        build_professional_summary(make_chunks(CHUNKS), title=None, llm=llm, settings=settings(), statutes=[])
    assert len(llm.prompts) == 3


def test_map_reduce_for_long_documents():
    texts = [("word " * 29 + "end.") for _ in range(6)]  # 30 words each

    def reply(prompt):
        if "PART" in prompt:
            return json.dumps({"facts": [{"text": "A partial fact.", "sources": [0]}]})
        return json.dumps({"overview": "Final overview.", "facts": [{"text": "Merged fact.", "sources": [0]}]})

    llm = ScriptedLLM([reply])
    s, gen = build_professional_summary(make_chunks(texts), title="T", llm=llm, settings=settings(summary_window_words=50), statutes=[])
    # 6 windows -> 6 map calls, hierarchical reduce (groups of 4 -> 2 calls), then a final reduce
    assert gen == "llm" and len(llm.prompts) == 9
    assert 'Write the final "overview"' in llm.prompts[-1] and s.overview == "Final overview."


def test_extractive_fallback_without_llm():
    chunks = make_chunks([
        "The petitioner was appointed as a clerk in the department on a monthly salary of five thousand rupees.",
        "Whether the termination of the petitioner without an enquiry is legal and valid in law?",
        "Learned counsel for the petitioner submitted that no notice was issued before the order of termination.",
        "Learned counsel for the respondent submitted that the petitioner had no vested right to continue in service.",
        "We are of the view that the order is arbitrary. In the result, the writ petition is allowed. The respondents shall reinstate the petitioner within four weeks.",
    ])
    chunks[0].section = "FACTS"
    s, gen = build_professional_summary(chunks, title=None, llm=None, settings=settings(), statutes=[])
    assert gen == "extractive-heuristic" and "without a language model" in s.notice
    assert s.facts and s.facts[0].sources == [0]
    assert s.legal_issues[0].sources == [1]
    assert s.arguments_petitioner[0].sources == [2] and s.arguments_respondent[0].sources == [3]
    assert s.verdict.outcome == "allowed" and s.verdict.directions


def test_simple_mode_keeps_sources_and_adds_glossary():
    chunks = make_chunks(CHUNKS)
    pro, _ = build_professional_summary(chunks, title=None, llm=ScriptedLLM([VALID]), settings=settings(), statutes=[])
    rewritten = json.dumps({"overview": "Plain overview.", "facts": [{"text": "Ramesh went to court about a bounced cheque."}],
                            "legal_issues": [{"text": "Did the notice reach the right address?"}], "verdict": {"outcome": "allowed", "text": "The appeal failed."}})
    simple, gen = simplify_summary(pro, chunks, llm=ScriptedLLM([rewritten]), settings=settings())
    assert gen == "llm" and simple.facts[0].sources == [0] and simple.legal_issues[0].sources == [1]
    assert simple.verdict.outcome == "dismissed"  # the outcome can never be changed by the rewrite
    assert any(g.term == "appeal" for g in simple.glossary)


def test_simple_mode_without_llm_is_honest():
    chunks = make_chunks(CHUNKS)
    pro, _ = build_professional_summary(chunks, title=None, llm=None, settings=settings(), statutes=[])
    simple, gen = simplify_summary(pro, chunks, llm=None, settings=settings())
    assert gen == "extractive-heuristic" and "not simplified" in simple.notice and simple.glossary


class FakeTranslator:
    name = "fake"

    def translate(self, texts, target):
        return [f"[{target}] {t}" for t in texts]


def test_translation_changes_text_but_not_references():
    s = StructuredSummary.model_validate({
        "overview": "Overview.", "facts": [{"text": "Fact.", "sources": [3]}],
        "verdict": {"outcome": "allowed", "text": "Allowed.", "directions": ["Pay costs."], "sources": [4]},
        "statutes_cited": ["Section 138 NI Act"], "glossary": [{"term": "appeal", "meaning": "A request."}],
    })
    t = translate_summary(s, FakeTranslator(), "hi")
    assert t.overview == "[hi] Overview." and t.facts[0].text == "[hi] Fact." and t.facts[0].sources == [3]
    assert t.verdict.text == "[hi] Allowed." and t.verdict.directions == ["[hi] Pay costs."] and t.verdict.outcome == "allowed"
    assert t.statutes_cited == ["Section 138 NI Act"] and t.glossary[0].term == "appeal" and t.glossary[0].meaning == "[hi] A request."
