"""Small built-in glossary of legal terms, used to explain judgments to non-lawyers."""
from __future__ import annotations

import re

GLOSSARY: dict[str, str] = {
    "appellant": "The person who files an appeal asking a higher court to change a lower court's decision.",
    "respondent": "The person against whom a petition or an appeal is filed.",
    "petitioner": "The person who asks the court for some relief by filing a petition.",
    "writ petition": "A request to the High Court or Supreme Court to protect a legal right or correct a wrong by a public authority.",
    "appeal": "A request to a higher court to review and change the decision of a lower court.",
    "bail": "Temporary release of an accused person while the case is still going on, usually with conditions.",
    "anticipatory bail": "Bail granted in advance to a person who fears being arrested.",
    "quash": "To cancel or set aside something, such as an FIR or a court order.",
    "set aside": "To cancel a decision so that it no longer has legal effect.",
    "acquittal": "A court's finding that the accused is not guilty.",
    "conviction": "A court's finding that the accused is guilty.",
    "fir": "First Information Report: the first written record of a serious offence that is given to the police.",
    "cognizable offence": "A serious offence for which the police can arrest without a warrant and start an investigation on their own.",
    "charge sheet": "The police report filed in court after investigation, listing the accusations against the accused.",
    "injunction": "A court order that tells a person to do something or to stop doing something.",
    "ex parte": "A decision made when only one side was present before the court.",
    "locus standi": "The right of a person to bring a case before the court.",
    "res judicata": "A rule that a matter already decided by a competent court cannot be argued again between the same parties.",
    "stay": "A temporary halt that a court puts on a proceeding or an order.",
    "remand": "Sending a case back to a lower court to be decided again.",
    "interim order": "A temporary order made while the case is still pending.",
    "decree": "The formal statement of a court's decision in a civil case.",
    "ratio decidendi": "The legal reasoning that forms the binding part of a judgment.",
    "obiter dicta": "Remarks by a judge that were not necessary for the decision and are not binding.",
    "precedent": "An earlier court decision that is followed in later, similar cases.",
    "statute": "A law passed by Parliament or a State Legislature.",
    "limitation": "The time limit within which a case must be filed.",
    "jurisdiction": "The legal power of a court to hear and decide a case.",
    "suo motu": "Action taken by a court on its own, without anyone asking for it.",
    "mens rea": "A guilty mind: the intention or knowledge needed to commit certain crimes.",
    "burden of proof": "The duty to prove a claim in court.",
    "beyond reasonable doubt": "The high level of proof needed to convict someone in a criminal case.",
    "special leave petition": "A petition asking the Supreme Court for permission to appeal against a decision.",
    "compounding": "A settlement between the parties, with the court's permission, that ends an offence case.",
    "prima facie": "At first sight; based on the first impression before all the evidence is examined.",
    "bona fide": "In good faith; honest and genuine.",
    "amicus curiae": "A person appointed to assist the court; a friend of the court.",
    "cause of action": "The set of facts that gives a person the right to sue.",
    "maintainable": "Legally allowed to be heard by the court.",
    "impugned order": "The order that is being challenged in the case.",
    "compensation": "Money ordered to be paid to make up for a loss or injury.",
    "tribunal": "A special body, other than a regular court, that decides certain kinds of disputes.",
}


def glossary_for(text: str, limit: int = 10) -> list[dict[str, str]]:
    """Terms from the built-in glossary that occur in ``text`` (longest terms first)."""
    found = []
    low = text.lower()
    for term in sorted(GLOSSARY, key=len, reverse=True):
        if re.search(rf"\b{re.escape(term)}s?\b", low):
            if not any(term in f["term"] for f in found):  # skip "bail" when "anticipatory bail" already matched
                found.append({"term": term, "meaning": GLOSSARY[term]})
        if len(found) >= limit:
            break
    return found
