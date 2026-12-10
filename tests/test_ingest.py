import json

import pymupdf

from tally_rag import ingest

REQUIRED = {"doc_id", "page", "text", "title", "product_version"}


def test_header_footer_removal_on_synthetic_pages():
    topics = ["ledgers", "vouchers", "godowns"]
    pages = [f"ACME Tally Guide\nBody text about {t}.\nPage {i} of 3" for i, t in enumerate(topics, 1)]
    cleaned = ingest.remove_headers_footers(pages)
    for t, text in zip(topics, cleaned):
        assert "ACME Tally Guide" not in text
        assert "of 3" not in text
        assert f"Body text about {t}." in text


def test_clean_text_fixes_hyphenation_and_whitespace():
    assert ingest.clean_text("vou-\nchers   are\n\n\n\nhere‭") == "vouchers are\n\nhere"


def test_ocr_shortcut_misreads_are_fixed():
    assert ingest.fix_ocr_shortcuts("Alt#G (Go To), press AIt+F5, then CtrI+A. Alt key") == \
        "Alt+G (Go To), press Alt+F5, then Ctrl+A. Alt key"


def test_missing_scribd_file_is_skipped_not_raised(tmp_path, monkeypatch):
    monkeypatch.setattr(ingest, "ROOT", tmp_path)
    src = {"id": "x", "type": "scribd", "url": "", "local_path": "nope.pdf", "title": "X"}
    rows, stats = ingest.ingest_source(src, use_ocr=False)
    assert rows == [] and stats["status"] == "missing"


def test_split_html_sections():
    md = "intro text\n## First\nalpha\n## Second\nbeta"
    assert ingest.split_html_sections(md) == ["intro text", "## First\nalpha", "## Second\nbeta"]


def test_output_rows_have_required_keys(tmp_path, monkeypatch):
    pdf = tmp_path / "doc.pdf"
    doc = pymupdf.open()
    for word in ["ledger", "voucher", "godown"]:
        doc.new_page().insert_text((72, 72), f"Gateway of Tally {word} creation steps explained here")
    doc.save(pdf)
    monkeypatch.setattr(ingest, "ROOT", tmp_path)
    out = tmp_path / "pages.jsonl"
    src = {"id": "d", "type": "scribd", "url": "", "local_path": "doc.pdf", "title": "D",
           "product_version": "tallyprime"}
    ingest.run([src, {**src, "id": "gone", "local_path": "missing.pdf"}], out_path=out)
    rows = [json.loads(l) for l in out.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 3
    assert all(REQUIRED <= r.keys() for r in rows)
