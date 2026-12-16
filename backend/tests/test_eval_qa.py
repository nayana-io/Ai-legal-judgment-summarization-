import math

from app.services.embeddings import HashingEmbedder
from app.services.evaluation.hallucination import HallucinationChecker
from app.services.evaluation.metrics import _lcs, _rouge_n, evaluate_retrieval, ndcg_at_k, precision_at_k, recall_at_k, reciprocal_rank
from app.services.qa import locate_quote


def test_retrieval_metrics_known_values():
    ranked, rel = ["a", "x", "b", "y"], {"a", "b", "c"}
    assert precision_at_k(ranked, rel, 2) == 0.5 and recall_at_k(ranked, rel, 3) == 2 / 3
    assert reciprocal_rank(["x", "b"], rel) == 0.5 and reciprocal_rank(["x"], rel) == 0.0
    ideal = 1 + 1 / math.log2(3) + 1 / math.log2(4)
    assert math.isclose(ndcg_at_k(ranked, rel, 4), (1 + 1 / math.log2(4)) / ideal)
    m = evaluate_retrieval({"q1": ["a", "b"], "q2": ["x", "a"], "q3": ["z"]}, {"q1": {"a"}, "q2": {"a"}}, (1, 2))
    assert m["n_queries"] == 2 and m["mean"]["mrr"] == 0.75 and m["mean"]["precision@1"] == 0.5


def test_builtin_rouge_helpers():
    ref, cand = "the appeal is dismissed with costs".split(), "appeal dismissed with costs".split()
    assert _rouge_n(ref, cand, 1)[2] == 0.8 and _lcs(ref, cand) == 4


SOURCE = [
    (0, "The complainant filed a complaint under Section 138 of the Negotiable Instruments Act for a cheque of Rs. 5,00,000 dishonoured on 12 March 2021."),
    (1, "The High Court found that the statutory notice was served within time and dismissed the appeal of the accused."),
]


def test_hallucination_checker_flags_wrong_numbers_and_unsupported_claims():
    checker = HallucinationChecker(HashingEmbedder())
    sents = [
        "The complainant filed a complaint under Section 138 of the Negotiable Instruments Act for a dishonoured cheque.",  # supported
        "The complainant filed a complaint under Section 302 for a dishonoured cheque of Rs. 5,00,000.",  # wrong section
        "The cheque was for Rs. 9,99,000 and was dishonoured on 12 March 2021.",  # wrong amount
        "The court ordered the demolition of the accused's house and imposed a fine on the police.",  # invented
    ]
    res = checker.check(sents, SOURCE)
    assert [r.supported for r in res] == [True, False, False, False]
    assert "section:302" in res[1].missing_entities and "999000" in res[2].missing_entities
    assert checker.ratio(res) == 0.25


def test_quote_location_is_whitespace_and_case_insensitive():
    chunk = "Hence the\nappeal is Dismissed. Costs."
    start, end = locate_quote("the appeal  is dismissed", chunk)
    assert chunk[start:end] == "the\nappeal is Dismissed"
    assert locate_quote("the appeal is allowed in part and remanded", chunk) is None
