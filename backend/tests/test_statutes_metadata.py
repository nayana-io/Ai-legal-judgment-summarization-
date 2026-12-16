from datetime import date

from app.services.metadata import extract_metadata
from app.services.statutes import extract_references, extract_statutes, normalize_citation

TEXT = """The appellant was convicted under Sections 302/34 IPC. He invoked Section 438 of the Code of Criminal Procedure, 1973.
Section 138 of the Negotiable Instruments Act was pleaded. Sections 120B, 420 read with Section 34 of the Indian Penal Code applied.
Articles 14, 19 and 226 of the Constitution of India were relied on. See Order VII Rule 11 CPC. Section 3(1)(x) of the SC/ST Act.
Section 9 of the Arbitration and Conciliation Act, 1996 and Section 5 of the Act. Article 12 of the UN Convention was cited.
In Maneka Gandhi v. Union of India, (1978) 1 SCC 248 the Court held so. Also Rangappa v. Sri Mohan, (2010) 11 SCC 441, and AIR 1978 SC 597.
Reliance on Arnesh Kumar v. State of Bihar (2014) 8 SCC 273; 2019 SCC OnLine SC 100 and 2023 INSC 123."""


def norm(text):
    return {m.normalized for m in extract_statutes(text)}


def test_sections_resolve_to_acts():
    n = norm(TEXT)
    assert {"Section 302 IPC", "Section 34 IPC", "Section 438 CrPC", "Section 138 NI Act", "Section 120B IPC", "Section 420 IPC"} <= n
    assert "Section 3 SC/ST Act" in n and "Section 9 Arbitration Act" in n
    assert "Section 5 Arbitration Act" in n  # "the Act" resolves to the last named Act


def test_articles_and_orders():
    n = norm(TEXT)
    assert {"Article 14 Constitution", "Article 19 Constitution", "Article 226 Constitution", "Order VII Rule 11 CPC"} <= n
    assert not any("Article 12" in x for x in n)


def test_aliases_are_the_same_reference():
    a = norm("Section 482 Cr.P.C. applies")
    b = norm("Section 482 of the Code of Criminal Procedure, 1973 applies")
    assert a == b == {"Section 482 CrPC"}


def test_ambiguous_it_act_is_not_guessed():
    assert norm("Section 43 of the IT Act") == {"Section 43 IT Act"}


def test_precedents_with_names():
    refs = extract_references(TEXT)
    by_cit = {p.normalized: p for p in refs.precedents}
    assert by_cit["1978 1 SCC 248"].case_name == "Maneka Gandhi v. Union of India"
    assert by_cit["2010 11 SCC 441"].case_name == "Rangappa v. Sri Mohan"
    assert by_cit["2014 8 SCC 273"].case_name == "Arnesh Kumar v. State of Bihar"
    assert "AIR 1978 SC 597" in by_cit and "2019 SCC ONLINE SC 100" in by_cit and "2023 INSC 123" in by_cit


def test_aggregation_counts_mentions():
    refs = extract_references(TEXT)
    sec34 = next(s for s in refs.statutes if s.normalized == "Section 34 IPC")
    assert sec34.mentions == 2


def test_normalize_citation():
    assert normalize_citation("(1973) 4 SCC 225") == normalize_citation("1973 (4) S.C.C. 225".replace("S.C.C.", "SCC"))


HC = """[SYNTHETIC]

IN THE HIGH COURT OF KARNATAKA AT BENGALURU

DATED THIS THE 12TH DAY OF MARCH, 2021

BEFORE

THE HON'BLE MR. JUSTICE A. B. SHARMA

CRIMINAL APPEAL NO. 1234 OF 2019

BETWEEN:

RAMESH KULKARNI ... APPELLANT
AND
M/S SHREE TRADERS ... RESPONDENT

JUDGMENT"""

SC = """IN THE SUPREME COURT OF INDIA
CIVIL APPELLATE JURISDICTION
CIVIL APPEAL NO(S). 4567 OF 2018

State of Karnataka & Ors.                      ... Appellant(s)

                         VERSUS

Anita Rao                                      ... Respondent(s)

Date of Judgment : 05 July, 2022
CORAM: HON'BLE MR. JUSTICE K. S. NAIR
JUDGMENT"""


def test_metadata_high_court_format():
    m = extract_metadata(HC)
    assert m.court == "High Court of Karnataka at Bengaluru"
    assert m.case_number == "Criminal Appeal No. 1234 of 2019"
    assert m.decision_date == date(2021, 3, 12)
    assert m.petitioner == "Ramesh Kulkarni" and m.respondent == "M/s Shree Traders"
    assert "Justice A. B. Sharma" in m.bench


def test_metadata_supreme_court_format():
    m = extract_metadata(SC)
    assert m.court == "Supreme Court of India" and m.decision_date == date(2022, 7, 5)
    assert m.respondent == "Anita Rao" and m.title.startswith("State of Karnataka")
    assert m.bench.startswith("Hon'ble Mr. Justice K. S. Nair")
