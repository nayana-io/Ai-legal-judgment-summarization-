"""Generate a small SYNTHETIC corpus of Indian-court-style judgments for demos, tests and evaluation.

Every document is fictional and says so in its first line. The corpus exists to exercise the whole
pipeline (PDF parsing, header/footer removal, chunking, retrieval, summarisation, evaluation).
Metrics measured on it say nothing about performance on real judgments.

Real data: see docs/DATA.md (ILDC, public Supreme Court / High Court judgments, Indian Kanoon API terms).

Usage:  python scripts/make_sample_data.py [--out ../data]
"""
from __future__ import annotations

import argparse
import json
import random
import textwrap
from datetime import date, timedelta
from pathlib import Path

import pymupdf  # PyMuPDF

BANNER = "[SYNTHETIC SAMPLE FOR SOFTWARE TESTING - NOT A REAL JUDGMENT]"
PEOPLE = ["Ramesh Kulkarni", "Savita Hegde", "Mahesh Patil", "Anita Rao", "Vikram Shetty", "Lakshmi Naik", "Imran Sheikh",
          "Deepa Bhat", "Girish Nayak", "Pooja Deshpande", "Suresh Gowda", "Farah Khan", "Naveen Joshi", "Kavitha Iyer", "Arjun Menon"]
FIRMS = ["Shree Traders", "Kaveri Agro Industries", "Sahyadri Constructions", "Malnad Transport Co.", "Tungabhadra Foods", "Nandi Hardware Mart"]
CITIES = ["Bengaluru", "Mysuru", "Shivamogga", "Hubballi", "Mangaluru", "Kalaburagi", "Belagavi"]
BANKS = ["State Bank of India", "Canara Bank", "Karnataka Bank", "Union Bank of India"]
JUDGES = ["A. B. SHARMA", "K. S. NAIR", "P. VERMA", "S. R. HEGDE", "M. N. RAO", "T. K. SINGH"]


def ordinal(n: int) -> str:
    return f"{n}{'th' if 10 <= n % 100 <= 20 else {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th')}"


def long_date(d: date) -> str:
    return f"{ordinal(d.day)} {d:%B}, {d.year}"


def money(n: int) -> str:
    s = str(n)
    head, tail = s[:-3], s[-3:]
    parts = []
    while len(head) > 2:
        parts.insert(0, head[-2:])
        head = head[:-2]
    if head:
        parts.insert(0, head)
    return "Rs. " + ",".join(parts + [tail]) if parts else "Rs. " + tail


def build_doc(topic: str, idx: int, outcome: str, rng: random.Random) -> dict:
    yr = rng.choice([2018, 2019, 2020, 2021, 2022])
    d_decision = date(yr + 2, rng.randint(1, 12), rng.randint(1, 27))
    d1 = d_decision - timedelta(days=rng.randint(700, 1200))
    d2, d3, d4 = d1 + timedelta(days=30), d1 + timedelta(days=75), d1 + timedelta(days=95)
    a, b = rng.sample(PEOPLE, 2)
    firm = rng.choice(FIRMS)
    city = rng.choice(CITIES)
    amt = rng.choice([150000, 275000, 400000, 625000, 880000, 1200000])
    judge = rng.choice(JUDGES)
    no = rng.randint(100, 9999)
    ref = {}
    if topic == "cheque":
        pet, res, kind = f"{a}", f"M/s {firm}", "CRIMINAL APPEAL"
        cheque_no = rng.randint(100000, 999999)
        facts = [
            f"The complainant, M/s {firm}, a trading firm at {city}, supplied goods and advanced {money(amt)} to the accused, {a}, on {long_date(d1)}.",
            f"In discharge of the liability the accused issued cheque No. {cheque_no} dated {long_date(d2)} for {money(amt)} drawn on {rng.choice(BANKS)}. When presented on {long_date(d3)}, the cheque was returned unpaid with the endorsement 'funds insufficient'.",
            f"The complainant issued a statutory notice dated {long_date(d4)} demanding payment within fifteen days. The accused did not pay, and the complainant filed a complaint under Section 138 of the Negotiable Instruments Act, 1881 before the Judicial Magistrate at {city}. The trial court convicted the accused, who has filed this appeal.",
        ]
        issues = "Whether the ingredients of the offence under Section 138 of the Negotiable Instruments Act, 1881 are made out, and whether the accused has rebutted the presumption under Section 139?"
        sub_p = f"Learned counsel for the appellant submitted that the cheque was given as security and that the statutory notice was not validly served. It was argued that no legally enforceable debt existed."
        sub_r = f"Learned counsel for the respondent submitted that the signature on the cheque is admitted, that the notice was sent to the correct address, and that the presumption under Section 139 has not been rebutted."
        if outcome == "dismissed":
            analysis = [f"The signature on the cheque is admitted. Once that is so, the presumption under Section 139 of the Negotiable Instruments Act, 1881 arises in favour of the complainant, as explained in Rangappa v. Sri Mohan, (2010) 11 SCC 441.",
                        "The accused did not lead any evidence to show that the cheque was given as security. The postal receipt and acknowledgment prove that the notice was served within the period prescribed.",
                        "We find that all the ingredients of Section 138 are satisfied and the accused has failed to rebut the presumption. The findings of the trial court are supported by the record."]
            order = f"In the result, the appeal is dismissed. The conviction and sentence are confirmed. The appellant shall pay the fine of {money(amt * 2)} within sixty days, failing which the sentence of simple imprisonment shall be undergone."
            ref_out = "The High Court dismissed the appeal, confirmed the conviction and directed payment of the fine within sixty days."
        elif outcome == "allowed":
            analysis = [f"The statutory notice must be issued within thirty days of the receipt of information about the dishonour of the cheque. The ingredients of the offence were discussed in Kusum Ingots & Alloys Ltd. v. Pennar Peterson Securities Ltd., (2000) 2 SCC 745.",
                        f"In this case the cheque was returned on {long_date(d3)} but the notice is dated {long_date(d3 + timedelta(days=62))}, which is beyond the period allowed by Section 138 of the Negotiable Instruments Act, 1881.",
                        "Since the statutory notice is not within time, the complaint was not maintainable and the conviction cannot be sustained."]
            order = "In the result, the appeal is allowed. The judgment of conviction and sentence passed by the trial court is set aside and the accused is acquitted. The fine amount, if deposited, shall be refunded."
            ref_out = "The High Court allowed the appeal, set aside the conviction and acquitted the accused because the statutory notice was issued beyond the period allowed."
        else:
            analysis = ["The conviction is supported by the admitted signature and by the presumption under Section 139 of the Negotiable Instruments Act, 1881, as explained in Rangappa v. Sri Mohan, (2010) 11 SCC 441.",
                        "However, the sentence of imprisonment is excessive having regard to the nature of the transaction, which is purely commercial, and the fact that the parties are willing to settle the matter.",
                        "The ends of justice would be met by ordering compensation to the complainant under Section 357 of the Code of Criminal Procedure, 1973 instead of imprisonment."]
            order = f"In the result, the appeal is partly allowed. The conviction is confirmed but the sentence of imprisonment is set aside. The accused shall pay compensation of {money(amt + amt // 10)} to the complainant within ninety days."
            ref_out = "The High Court partly allowed the appeal, confirmed the conviction, set aside the imprisonment and ordered compensation to the complainant."
        ref["text"] = f"The complainant firm filed a complaint under Section 138 of the Negotiable Instruments Act, 1881 after a cheque for {money(amt)} issued by {a} was dishonoured for insufficient funds. {ref_out}"
    elif topic == "bail":
        pet, res, kind = a, "State of Karnataka", "CRIMINAL PETITION"
        secs, fir = rng.choice([("420 and 406 of the Indian Penal Code, 1860", "cheating and criminal breach of trust"),
                                ("498A of the Indian Penal Code, 1860 and Section 3 of the Dowry Prohibition Act, 1961", "cruelty and demand for dowry"),
                                ("379 and 411 of the Indian Penal Code, 1860", "theft and dishonestly receiving stolen property")])
        section_p = "Section 438" if idx % 2 else "Section 439"
        kind_bail = "anticipatory bail" if idx % 2 else "regular bail"
        facts = [f"A First Information Report was registered at the {city} police station against the petitioner, {a}, for offences punishable under Sections {secs}. The allegations relate to {fir}.",
                 f"The petitioner states that he has been falsely implicated because of a civil dispute with the complainant, {b}. He claims that he has cooperated with the investigation and has no criminal antecedents.",
                 f"The petitioner approached the Sessions Court for {kind_bail}, which was refused on {long_date(d2)}. He has now filed this petition under {section_p} of the Code of Criminal Procedure, 1973."]
        issues = f"Whether the petitioner is entitled to {kind_bail} under {section_p} of the Code of Criminal Procedure, 1973 in the facts of this case?"
        sub_p = "Learned counsel for the petitioner submitted that the dispute is essentially civil in nature, that the investigation is complete or does not require custodial interrogation, and that the petitioner will abide by any conditions imposed."
        sub_r = "Learned counsel for the State submitted that the allegations are serious, that the petitioner may influence witnesses or tamper with evidence, and that custodial interrogation is necessary."
        if outcome == "dismissed":
            analysis = ["The principles on the purpose of bail were noted in Sanjay Chandra v. CBI, (2012) 1 SCC 40. Bail is not to be refused as a punishment, but the court must weigh the gravity of the accusation and the risk of interference with the investigation.",
                        "The material on record shows that the petitioner is alleged to have misused documents and that key witnesses are yet to be examined. There is a real apprehension that the petitioner may tamper with evidence.",
                        "Having regard to the nature of the allegations and the stage of the investigation, we are not inclined to exercise discretion in favour of the petitioner."]
            order = "In the result, the petition is dismissed. The petitioner is at liberty to apply afresh after the statements of the material witnesses are recorded."
            ref_out = "The High Court dismissed the petition and refused bail because of the seriousness of the allegations and the risk of tampering with evidence."
        elif outcome == "allowed":
            analysis = ["The discretion to grant anticipatory bail should not be hedged by rigid rules, as held by the Constitution Bench in Gurbaksh Singh Sibbia v. State of Punjab, (1980) 2 SCC 565.",
                        "The dispute arises out of a commercial relationship, the petitioner has no criminal antecedents and has joined the investigation. Arrest should not be a matter of routine, as emphasised in Arnesh Kumar v. State of Bihar, (2014) 8 SCC 273.",
                        "Custodial interrogation is not shown to be necessary and the apprehension of tampering can be met by suitable conditions."]
            order = f"In the result, the petition is allowed. The petitioner shall be released on bail in the event of arrest on executing a personal bond for {money(100000)} with one surety, shall cooperate with the investigation, and shall not leave the State without permission."
            ref_out = "The High Court allowed the petition and granted bail on conditions, noting that arrest should not be routine and custodial interrogation was not necessary."
        else:
            analysis = ["The petitioner has cooperated with the investigation and the offences are not punishable with death or life imprisonment. The principles in Arnesh Kumar v. State of Bihar, (2014) 8 SCC 273 guide the exercise of the power to arrest.",
                        "At the same time, the allegations include misappropriation of a substantial amount, and the court must ensure that restitution is not frustrated.",
                        "A balance can be struck by granting bail subject to stringent conditions, including deposit of part of the disputed amount."]
            order = f"In the result, the petition is partly allowed. Bail is granted subject to the petitioner depositing {money(amt // 4)} before the trial court within thirty days and attending the police station every Sunday for three months."
            ref_out = "The High Court partly allowed the petition and granted bail on stringent conditions including a deposit of part of the disputed amount."
        ref["text"] = f"The petitioner sought {kind_bail} in a case registered for {fir}. {ref_out}"
    elif topic == "service":
        pet, res, kind = a, "State of Karnataka and Others", "WRIT PETITION"
        post = rng.choice(["Junior Engineer", "Assistant Teacher", "Revenue Inspector", "Staff Nurse"])
        dept = rng.choice(["Public Works Department", "Department of School Education", "Revenue Department", "Health and Family Welfare Department"])
        facts = [f"The petitioner, {a}, was appointed as {'an' if post[0] in 'AEIOU' else 'a'} {post} in the {dept} on {long_date(d1)} and served without any adverse remark for several years.",
                 f"By an order dated {long_date(d3)}, the respondent authority {'terminated the services of the petitioner' if outcome != 'dismissed' else 'denied the petitioner promotion on the ground of seniority'} without {'holding any enquiry or giving a notice' if outcome != 'dismissed' else 'considering the representation of the petitioner'}.",
                 f"Aggrieved, the petitioner has filed this writ petition under Articles 226 and 227 of the Constitution of India, contending that the action violates Articles 14 and 16."]
        issues = "Whether the impugned order is arbitrary and violates the guarantee of equality and fair procedure under Articles 14 and 16 of the Constitution of India?"
        sub_p = "Learned counsel for the petitioner submitted that no opportunity of hearing was given, that the order is arbitrary, and that the action is contrary to the applicable service rules."
        sub_r = "Learned counsel for the respondents submitted that the order was passed in accordance with the service rules, that the petitioner has no vested right, and that the writ petition is not maintainable."
        if outcome == "dismissed":
            analysis = ["Arbitrariness is the antithesis of equality, as held in E. P. Royappa v. State of Tamil Nadu, (1974) 4 SCC 3. The question is whether the decision of the authority is arbitrary.",
                        "A government servant has a right to be considered for promotion but no vested right to be promoted. The petitioner was considered along with others and was found junior in the seniority list.",
                        "We find no illegality or arbitrariness in the impugned order. The seniority list was prepared in accordance with the rules."]
            order = "In the result, the writ petition is dismissed. There shall be no order as to costs."
            ref_out = "The High Court dismissed the writ petition because there was no vested right to promotion and the seniority list was prepared in accordance with the rules."
        elif outcome == "allowed":
            analysis = ["A procedure which is arbitrary or unfair cannot be sustained, as held in Maneka Gandhi v. Union of India, (1978) 1 SCC 248. Termination with civil consequences requires notice and an opportunity of being heard.",
                        "The record shows that no enquiry was held and no notice was issued. The order does not disclose any reason for dispensing with the enquiry.",
                        "The impugned order is therefore in breach of the principles of natural justice and is arbitrary under Article 14."]
            order = "In the result, the writ petition is allowed. The impugned order is quashed. The respondents shall reinstate the petitioner within four weeks with continuity of service and fifty per cent of back wages."
            ref_out = "The High Court allowed the writ petition, quashed the termination for want of an enquiry and directed reinstatement with fifty per cent back wages."
        else:
            analysis = ["Termination with civil consequences requires a fair procedure, as held in Maneka Gandhi v. Union of India, (1978) 1 SCC 248. No enquiry was held in the present case.",
                        "However, the record also shows that the petitioner remained absent from duty for a long period without leave, which the authority is entitled to examine.",
                        "The impugned order is liable to be set aside on procedural grounds, but the respondents must be free to hold a fresh enquiry in accordance with law."]
            order = "In the result, the writ petition is partly allowed. The impugned order is quashed and the matter is remitted to the disciplinary authority to hold a fresh enquiry within three months."
            ref_out = "The High Court partly allowed the writ petition, quashed the termination and remitted the matter for a fresh enquiry."
        ref["text"] = f"The petitioner, a {post} in the {dept}, challenged an order of the authority under Articles 14, 16 and 226 of the Constitution. {ref_out}"
    elif topic == "tenancy":
        pet, res, kind = a, b, "CIVIL REVISION PETITION"
        facts = [f"The respondent, {b}, is the landlord of a shop premises at {city}, which the petitioner, {a}, has occupied as a tenant since {long_date(d1)} at a monthly rent of {money(amt // 100)}.",
                 f"The landlord served a notice under Section 106 of the Transfer of Property Act, 1882 on {long_date(d2)} and filed a petition for eviction on the ground that the premises are bona fide required for his son to start a business.",
                 f"The trial court allowed the eviction petition and the first appellate court confirmed it. The tenant has filed this revision petition under Section 115 of the Code of Civil Procedure, 1908."]
        issues = "Whether the landlord has proved the bona fide requirement of the premises, and whether the concurrent findings call for interference in revision?"
        sub_p = "Learned counsel for the petitioner submitted that the need pleaded by the landlord is not genuine, that the landlord has other vacant premises, and that the notice to quit is defective."
        sub_r = "Learned counsel for the respondent submitted that the landlord is the best judge of his requirement, that no other suitable premises are available, and that the courts below recorded concurrent findings of fact."
        if outcome == "dismissed":
            analysis = ["The landlord is the best judge of his need and the court cannot dictate how he should use his property, as held in Shiv Sarup Gupta v. Dr. Mahesh Chand Gupta, (1999) 6 SCC 222.",
                        "The courts below found that the son of the landlord is unemployed and that the landlord owns no other suitable premises in the locality. These are concurrent findings of fact based on evidence.",
                        "The notice under Section 106 of the Transfer of Property Act, 1882 is valid and the scope of revision under Section 115 of the Code of Civil Procedure, 1908 is limited."]
            order = "In the result, the civil revision petition is dismissed. The eviction decree is confirmed. The tenant is granted six months to vacate the premises, subject to payment of all arrears of rent."
            ref_out = "The High Court dismissed the revision petition, confirmed the eviction decree and granted six months to vacate."
        elif outcome == "allowed":
            analysis = ["Bona fide need must be proved by credible evidence and not merely asserted, though the landlord is the best judge of his need, as noted in Shiv Sarup Gupta v. Dr. Mahesh Chand Gupta, (1999) 6 SCC 222.",
                        "Here the evidence shows that the landlord owns two vacant shops in the same locality and gave no explanation why these are unsuitable for his son.",
                        "The finding of the courts below that the need is bona fide is perverse, as it ignores material evidence, and warrants interference in revision."]
            order = "In the result, the civil revision petition is allowed. The judgments and decrees of the courts below are set aside and the eviction petition is dismissed."
            ref_out = "The High Court allowed the revision petition and set aside the eviction because the landlord owned other vacant premises and the need was not proved."
        else:
            analysis = ["The finding that the landlord requires the premises for his son is supported by evidence, applying Shiv Sarup Gupta v. Dr. Mahesh Chand Gupta, (1999) 6 SCC 222.",
                        "The tenant has however been in occupation for many years and has made substantial investment in the business, which justifies a reasonable time to relocate.",
                        "The decree of eviction is confirmed, but the time for vacating the premises requires modification."]
            order = "In the result, the civil revision petition is partly allowed. The eviction decree is confirmed, but the tenant is granted eighteen months to vacate on depositing arrears of rent within two months."
            ref_out = "The High Court partly allowed the revision petition, confirmed eviction and extended the time to vacate to eighteen months."
        ref["text"] = f"A landlord sought eviction of a tenant of shop premises at {city} on the ground of bona fide requirement. {ref_out}"
    else:  # motor
        pet, res, kind = a, f"{firm} Insurance Company Ltd.", "MISCELLANEOUS FIRST APPEAL"
        age, occ = rng.randint(24, 52), rng.choice(["mason", "driver", "shopkeeper", "farm labourer"])
        award = amt
        facts = [f"On {long_date(d1)}, the claimant, {a}, aged {age} years and working as a {occ}, was riding a motorcycle on the highway near {city} when a lorry driven rashly and negligently dashed against him.",
                 f"The claimant suffered multiple fractures and permanent disability and filed a claim petition under Section 166 of the Motor Vehicles Act, 1988 before the Motor Accident Claims Tribunal.",
                 f"The Tribunal awarded compensation of {money(award)} with interest. The claimant has filed this appeal under Section 173 of the Motor Vehicles Act, 1988 seeking enhancement."]
        issues = "Whether the compensation awarded by the Tribunal is just, and whether it requires enhancement under the heads of loss of earning capacity and future prospects?"
        sub_p = "Learned counsel for the appellant submitted that the Tribunal wrongly assessed the monthly income, applied a low multiplier and ignored future prospects and the permanent disability."
        sub_r = "Learned counsel for the respondent insurer submitted that the compensation is adequate, that the income was not proved by documents, and that the appeal deserves to be dismissed."
        if outcome == "dismissed":
            analysis = ["The multiplier method for assessing loss of dependency and earning capacity was settled in Sarla Verma v. Delhi Transport Corporation, (2009) 6 SCC 121.",
                        "The Tribunal applied the correct multiplier for the age of the claimant and assessed the disability on the basis of the medical board certificate. The income was taken at the notional figure as no documents were produced.",
                        "We find the compensation to be just and reasonable and see no ground for enhancement."]
            order = "In the result, the appeal is dismissed. The award of the Tribunal is confirmed."
            ref_out = "The High Court dismissed the appeal and confirmed the Tribunal's award as just and reasonable."
        elif outcome == "allowed":
            analysis = ["The multiplier method for assessing compensation was settled in Sarla Verma v. Delhi Transport Corporation, (2009) 6 SCC 121, and the addition for future prospects and the conventional heads were explained in National Insurance Co. Ltd. v. Pranay Sethi, (2017) 16 SCC 680.",
                        "The Tribunal did not add anything for future prospects and awarded nothing under the conventional heads, which is contrary to the law laid down.",
                        "On re-assessment the compensation is enhanced to a just amount."]
            order = f"In the result, the appeal is allowed. The compensation is enhanced to {money(int(award * 1.6))} with interest at the rate of six per cent per annum from the date of the petition. The insurer shall deposit the enhanced amount within eight weeks."
            ref_out = f"The High Court allowed the appeal and enhanced the compensation to {money(int(award * 1.6))} after adding future prospects and conventional heads."
        else:
            analysis = ["The addition for future prospects follows National Insurance Co. Ltd. v. Pranay Sethi, (2017) 16 SCC 680, and the Tribunal erred in not allowing it.",
                        "However, the claim for a higher monthly income is not supported by any document, and the Tribunal rightly adopted a notional figure for income.",
                        "The compensation is therefore enhanced only to the extent of future prospects and the conventional heads."]
            order = f"In the result, the appeal is partly allowed. The compensation is enhanced to {money(int(award * 1.25))} with interest at six per cent per annum. The remaining claims are rejected."
            ref_out = f"The High Court partly allowed the appeal and enhanced the compensation to {money(int(award * 1.25))}, rejecting the claim for a higher income."
        ref["text"] = f"A motorcyclist injured in a road accident near {city} claimed compensation under the Motor Vehicles Act, 1988. {ref_out}"

    hc = idx % 2 == 0
    court = "HIGH COURT OF KARNATAKA AT BENGALURU" if hc else "SUPREME COURT OF INDIA"
    case_line = f"{kind} NO. {no} OF {yr + 1}"
    if hc:
        head = [BANNER, "", f"IN THE {court}", "", f"DATED THIS THE {ordinal(d_decision.day).upper()} DAY OF {d_decision:%B}, {d_decision.year}".upper(),
                "", "BEFORE", "", f"THE HON'BLE MR. JUSTICE {judge}", "", case_line, "", "BETWEEN:", "", f"{pet.upper()} ... APPELLANT/PETITIONER", "AND", f"{res.upper()} ... RESPONDENT", "", "JUDGMENT"]
    else:
        head = [BANNER, "", f"IN THE {court}", "CIVIL/CRIMINAL APPELLATE JURISDICTION", case_line, "", f"{pet} ... Appellant(s)", "", "VERSUS", "", f"{res} ... Respondent(s)", "",
                f"Date of Judgment: {d_decision:%d %B, %Y}", f"CORAM: HON'BLE MR. JUSTICE {judge}", "", "JUDGMENT"]
    n = 1
    body = []

    def para(t: str) -> str:
        nonlocal n
        s = f"{n}. {t}"
        n += 1
        return s

    body += ["FACTS", ""] + sum([[para(f), ""] for f in facts], [])
    body += ["ISSUES", "", para(issues), ""]
    body += ["SUBMISSIONS", "", para(sub_p), "", para(sub_r), ""]
    body += ["ANALYSIS", ""] + sum([[para(x), ""] for x in analysis], [])
    body += ["ORDER", "", para(order), ""]
    text = "\n".join(head + [""] + body).strip() + "\n"
    return {"text": text, "reference": ref["text"], "court": court, "case_line": case_line}


def write_pdf(text: str, path: Path, running_header: str) -> None:
    lines: list[str] = []
    for raw in text.split("\n"):
        lines += textwrap.wrap(raw, 92) if raw.strip() else [""]
    per_page = 46
    pages = [lines[i : i + per_page] for i in range(0, len(lines), per_page)]
    doc = pymupdf.open()
    for i, chunk in enumerate(pages, 1):
        page = doc.new_page(width=595, height=842)
        page.insert_text((60, 40), running_header, fontsize=9, fontname="helv")
        page.insert_text((60, 52), "SYNTHETIC SAMPLE - NOT A REAL JUDGMENT", fontsize=8, fontname="helv")
        y = 82
        for line in chunk:
            if line.strip():
                page.insert_text((60, y), line, fontsize=10, fontname="helv")
            y += 15
        page.insert_text((260, 815), f"Page {i} of {len(pages)}", fontsize=9, fontname="helv")
    doc.save(path)
    doc.close()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(Path(__file__).resolve().parents[2] / "data"))
    out = Path(ap.parse_args().out)
    sample, evald = out / "sample", out / "eval"
    sample.mkdir(parents=True, exist_ok=True)
    evald.mkdir(parents=True, exist_ok=True)
    topics = ["cheque", "bail", "service", "tenancy", "motor"]
    outcomes = ["dismissed", "allowed", "partly_allowed"]
    refs, ids = [], {t: [] for t in topics}
    pdf_docs = {("cheque", 1), ("bail", 2), ("motor", 3)}
    for t_i, topic in enumerate(topics):
        for k in range(1, 4):
            rng = random.Random(f"{topic}-{k}")
            doc = build_doc(topic, t_i + k, outcomes[k - 1], rng)
            sid = f"{topic}_{k:02d}"
            if (topic, k) in pdf_docs:
                write_pdf(doc["text"], sample / f"{sid}.pdf", f"{doc['court']} - {doc['case_line']}")
            else:
                (sample / f"{sid}.txt").write_text(doc["text"], encoding="utf-8")
            refs.append({"source_id": sid, "reference": doc["reference"]})
            ids[topic].append(sid)
    (evald / "reference_summaries.jsonl").write_text("\n".join(json.dumps(r) for r in refs) + "\n", encoding="utf-8")
    queries = [
        ("q01", "dishonour of cheque for insufficient funds and statutory notice", "cheque"),
        ("q02", "complaint under Section 138 of the Negotiable Instruments Act", "cheque"),
        ("q03", "anticipatory bail for accused who says he was falsely implicated", "bail"),
        ("q04", "bail refused because of risk of tampering with evidence and witnesses", "bail"),
        ("q05", "writ petition against termination of government employee without enquiry", "service"),
        ("q06", "denial of promotion seniority list service rules", "service"),
        ("q07", "landlord eviction of tenant for bona fide requirement of shop premises", "tenancy"),
        ("q08", "compensation for road accident injury claimant seeks enhancement multiplier", "motor"),
        ("q09", "Motor Vehicles Act appeal against Tribunal award future prospects", "motor"),
    ]
    (evald / "retrieval_qrels.jsonl").write_text(
        "\n".join(json.dumps({"qid": q, "query": text, "relevant": ids[topic]}) for q, text, topic in queries) + "\n", encoding="utf-8")
    print(f"Wrote {len(refs)} synthetic judgments to {sample} and evaluation files to {evald}")


if __name__ == "__main__":
    main()
