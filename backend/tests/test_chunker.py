from app.services.chunker import chunk_document, split_sentences
from app.services.cleaner import clean_pages, join_pages

TEXT = (
    "FACTS\n\n1. The appellant, Mr. K. R. Sharma, filed a complaint under Section 138 of the N.I. Act, 1881. "
    + "The cheque was dishonoured on presentation. " * 40
    + "\n\nANALYSIS\n\n2. We find that the notice was served. " + "The presumption under Section 139 applies. " * 40
    + "\n\nORDER\n\n3. The appeal is dismissed with costs."
)


def test_chunks_are_exact_slices_and_cover_text():
    offsets = [0, len(TEXT) // 2]
    chunks = chunk_document(TEXT, offsets, max_tokens=80, overlap_tokens=15)
    assert len(chunks) > 5
    for c in chunks:
        assert c.text == TEXT[c.char_start : c.char_end]
        assert c.page_start in (1, 2) and c.page_end >= c.page_start
    covered = set()
    for c in chunks:
        covered.update(range(c.char_start, c.char_end))
    assert all(i in covered for i, ch in enumerate(TEXT) if not ch.isspace())


def test_sections_never_mix_and_are_labelled():
    chunks = chunk_document(TEXT, [0], max_tokens=80, overlap_tokens=15)
    labels = [c.section for c in chunks]
    assert labels[0] == "FACTS" and "REASONING" in labels and labels[-1] == "ORDER"
    assert labels == sorted(labels, key=["FACTS", "REASONING", "ORDER"].index)
    assert chunks[0].para_no == "1"


def test_overlap_repeats_trailing_sentences():
    chunks = chunk_document(TEXT, [0], max_tokens=80, overlap_tokens=30)
    a, b = chunks[0], chunks[1]
    assert b.char_start < a.char_end  # overlapping offsets


def test_sizes_are_bounded():
    for c in chunk_document(TEXT, [0], max_tokens=80, overlap_tokens=15):
        assert c.n_words <= 60 + 1


def test_giant_sentence_is_hard_split():
    long = "word " * 500 + "end."
    chunks = chunk_document(long, [0], max_tokens=60, overlap_tokens=0)
    assert len(chunks) >= 10 and all(c.text == long[c.char_start : c.char_end] for c in chunks)


def test_empty_text():
    assert chunk_document("", [0]) == []


def test_sentence_splitter_handles_legal_abbreviations():
    t = "Mr. K. R. Sharma appeared. The Court held so. See (2014) 8 S.C.C. 273. Hon'ble Justice A. Kumar agreed."
    sents = [t[s:e] for s, e in split_sentences(t)]
    assert len(sents) == 4 and sents[0] == "Mr. K. R. Sharma appeared."


def test_numbered_paragraph_not_split_from_its_text():
    t = "5. The appellant argued that the order is illegal. 6. The respondent disagreed."
    sents = [t[s:e] for s, e in split_sentences(t)]
    assert sents[0].startswith("5. The appellant")


def test_cleaner_removes_running_headers_and_page_numbers():
    pages = []
    topics = ["Jurisdiction", "Limitation", "Notice", "Costs"]
    for i in range(1, 5):
        body = "\n".join(f"Line {j} of page {i} with some distinct words about matter number {i * 10 + j}." for j in range(12))
        pages.append(f"HIGH COURT OF KARNATAKA\nW.P. No. 12/2020\n{i}. {topics[i - 1]} was argued by the petitioner at length.\n{body}\nPage {i} of 4")
    cleaned = clean_pages(pages)
    joined, offsets = join_pages(cleaned)
    assert "HIGH COURT OF KARNATAKA" not in joined and "W.P. No. 12/2020" not in joined
    assert "Page 1 of 4" not in joined and "Page 4 of 4" not in joined
    assert "Limitation was argued by the petitioner at length." in joined and len(offsets) == 4
    assert joined[offsets[2] : offsets[2] + 2] == "3."


def test_cleaner_keeps_short_pages_intact():
    pages = [f"{i}. Short page with the same sort of text.\nSecond line.\nPage {i}" for i in range(1, 5)]
    joined, _ = join_pages(clean_pages(pages))
    assert joined.count("Short page with the same sort of text.") == 4


def test_cleaner_dehyphenates_and_reflows():
    page = "This is an exami-\nnation of the record which was\nplaced before the court.\n\n2. Next paragraph starts here."
    out = clean_pages([page])[0]
    assert "examination of the record which was placed before the court." in out
    assert "\n\n2. Next paragraph" in out
