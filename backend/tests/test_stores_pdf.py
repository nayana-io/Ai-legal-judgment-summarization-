import pymupdf
import pytest

from app.services.embeddings import HashingEmbedder
from app.services.pdf_parser import ParseError, parse_document, parse_pdf, parse_text
from app.services.vector_store import FaissVectorStore, NumpyVectorStore

DOCS = [
    "dishonour of cheque under section 138 negotiable instruments act",
    "anticipatory bail under section 438 criminal procedure",
    "motor accident compensation claim tribunal multiplier",
    "cheque bounced insufficient funds statutory notice",
]


@pytest.mark.parametrize("cls", [NumpyVectorStore, FaissVectorStore])
def test_vector_store_contract(tmp_path, cls):
    if cls is FaissVectorStore:
        pytest.importorskip("faiss")
    emb = HashingEmbedder(256)
    v = emb.embed_documents(DOCS)
    s = cls(tmp_path / "t.npz", 256)
    s.upsert([1, 2], 10, v[:2])
    s.upsert([3, 4], 20, v[2:])
    q = emb.embed_query("cheque dishonoured insufficient funds notice")
    top = s.search(q, 3)
    assert top[0][0] == 4 and top[0][1] == 20  # best match is the cheque-bounce chunk
    assert {h[1] for h in s.search(q, 5, judgment_ids={10})} == {10}
    assert all(h[1] != 20 for h in s.search(q, 5, exclude_judgment_id=20))
    assert s.get_judgment_vectors(20).shape == (2, 256)
    s.upsert([4], 20, v[3:4])  # upsert replaces, does not duplicate
    assert s.count() == 4
    s.delete_judgment(10)
    assert s.count() == 2
    assert cls(tmp_path / "t.npz", 256).count() == 2  # persisted


def test_pdf_text_extraction_and_page_numbers():
    doc = pymupdf.open()
    for i in range(3):
        page = doc.new_page()
        page.insert_text((60, 80), f"{i + 1}. This is paragraph text on page {i + 1} of the sample judgment document.", fontsize=11)
    data = doc.tobytes()
    parsed = parse_pdf(data, ocr_enabled=False)
    assert [p.number for p in parsed.pages] == [1, 2, 3] and "page 2" in parsed.pages[1].text


def test_ocr_fallback_used_for_image_only_pages():
    doc = pymupdf.open()
    doc.new_page()  # blank page: no text layer
    calls = []

    def fake_ocr(png, lang):
        calls.append(lang)
        return "OCR RECOVERED TEXT " * 5

    parsed = parse_pdf(doc.tobytes(), ocr_enabled=True, ocr_lang="eng", ocr_fn=fake_ocr)
    assert calls == ["eng"] and parsed.pages[0].ocr and parsed.ocr_pages == 1


def test_real_tesseract_if_installed():
    pytest.importorskip("pytesseract")
    import shutil

    if not shutil.which("tesseract"):
        pytest.skip("tesseract binary not installed")
    src = pymupdf.open()
    page = src.new_page()
    page.insert_text((60, 120), "The appeal is dismissed with costs and the order is confirmed.", fontsize=20)
    pix = src.load_page(0).get_pixmap(dpi=150)
    scanned = pymupdf.open()
    sp = scanned.new_page(width=pix.width, height=pix.height)
    sp.insert_image(sp.rect, pixmap=pix)  # image-only page, like a scan
    parsed = parse_pdf(scanned.tobytes(), ocr_enabled=True, ocr_lang="eng")
    assert parsed.pages[0].ocr and "dismissed" in parsed.pages[0].text.lower()


def test_bad_inputs():
    with pytest.raises(ParseError):
        parse_pdf(b"not a pdf")
    assert parse_text("page one\fpage two".encode()).pages[1].text == "page two"
    assert len(parse_document(b"hello", "x.txt").pages) == 1
