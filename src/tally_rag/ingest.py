"""Download/fetch sources and extract per-page text -> data/processed/pages.jsonl.

Run: python -m tally_rag.ingest
"""
import json
import logging
import re
from collections import Counter
from pathlib import Path

import httpx
import pymupdf
import yaml

from tally_rag.config import PAGES_PATH, ROOT, SOURCES_PATH

log = logging.getLogger("ingest")
USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"
)
MIN_PAGE_CHARS = 50
LOCAL_ONLY_TYPES = {"scribd", "manual"}
# Zero-width / bidi control chars some PDF exporters (e.g. Google Docs) sprinkle everywhere.
_INVISIBLE = re.compile(r"[\u200b-\u200f\u202a-\u202e\u2060-\u2064\ufeff\u00ad]")


def load_sources(path: Path = SOURCES_PATH) -> list[dict]:
    return yaml.safe_load(path.read_text(encoding="utf-8"))["sources"]


# ---------- text cleaning ----------

def _line_key(line: str) -> str:
    """Normalize a line for header/footer detection: page numbers vary, so mask digits."""
    return re.sub(r"\d+", "#", re.sub(r"\s+", " ", line.strip().lower()))


def remove_headers_footers(pages: list[str]) -> list[str]:
    """Drop lines that appear on more than 50% of a document's pages."""
    if len(pages) < 3:
        return pages
    counts = Counter()
    for text in pages:
        counts.update({_line_key(l) for l in text.splitlines() if l.strip()})
    repeated = {k for k, c in counts.items() if c > len(pages) / 2}
    return [
        "\n".join(l for l in text.splitlines() if _line_key(l) not in repeated)
        for text in pages
    ]


_OCR_FIXES = [  # common Tesseract misreads of shortcut keys: "AIt#G" -> "Alt+G", "CtrI+A" -> "Ctrl+A"
    (re.compile(r"\bA[Il1|]t\s*[#+]\s*(?=\w)"), "Alt+"),
    (re.compile(r"\bCtr[Il1|]\s*[#+]\s*(?=\w)"), "Ctrl+"),
    (re.compile(r"\bA[Il1|]t\b"), "Alt"),
    (re.compile(r"\bCtr[Il1|]\b"), "Ctrl"),
]


def fix_ocr_shortcuts(text: str) -> str:
    for pattern, repl in _OCR_FIXES:
        text = pattern.sub(repl, text)
    return text


def clean_text(text: str) -> str:
    text = fix_ocr_shortcuts(_INVISIBLE.sub("", text))
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)          # fix hyphenated line breaks
    text = re.sub(r"[ \t\xa0]+", " ", text)                # collapse horizontal whitespace
    text = "\n".join(l.strip() for l in text.splitlines())
    text = re.sub(r"\n{3,}", "\n\n", text)                 # collapse blank-line runs
    return text.strip()


# ---------- OCR (optional) ----------

def _ocr_available() -> bool:
    try:
        import pytesseract

        default = Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe")
        if default.exists():
            pytesseract.pytesseract.tesseract_cmd = str(default)
        pytesseract.get_tesseract_version()
        return True
    except Exception:
        return False


def _ocr_page(page: "pymupdf.Page") -> str:
    import io

    import pytesseract
    from PIL import Image

    pix = page.get_pixmap(dpi=300)
    return pytesseract.image_to_string(Image.open(io.BytesIO(pix.tobytes("png"))))


# ---------- per-type extraction ----------

def download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    with httpx.stream("GET", url, headers={"User-Agent": USER_AGENT},
                      timeout=60, follow_redirects=True) as r:
        r.raise_for_status()
        with open(dest, "wb") as f:
            for chunk in r.iter_bytes():
                f.write(chunk)


def extract_pdf(path: Path, use_ocr: bool) -> tuple[list[tuple[int, str]], int]:
    """Return ([(page_no, raw_text)], needs_ocr_count). Pages still empty after OCR are dropped."""
    doc = pymupdf.open(path)
    out, needs_ocr = [], 0
    for i, page in enumerate(doc, start=1):
        text = page.get_text()
        if len(text.strip()) < MIN_PAGE_CHARS:
            needs_ocr += 1
            if use_ocr:
                text = _ocr_page(page)
        out.append((i, text))
    return out, needs_ocr


def split_html_sections(markdown: str) -> list[str]:
    """Split trafilatura markdown into pseudo-pages at H2 headings (text before first H2 is page 1)."""
    parts = re.split(r"(?m)^(?=## )", markdown)
    return [p.strip() for p in parts if p.strip()]


def extract_html(url: str) -> list[tuple[int, str]]:
    import trafilatura

    r = httpx.get(url, headers={"User-Agent": USER_AGENT}, timeout=60, follow_redirects=True)
    r.raise_for_status()
    md = trafilatura.extract(r.text, output_format="markdown", include_formatting=True) or ""
    return list(enumerate(split_html_sections(md), start=1))


def ingest_source(src: dict, use_ocr: bool) -> tuple[list[dict], dict]:
    """Ingest one source. Never raises: failures are reported in the stats row."""
    stats = {"doc_id": src["id"], "pages": 0, "chars": 0, "needs_ocr": 0, "status": "ok"}
    path = ROOT / src["local_path"] if src.get("local_path") else None
    try:
        if src["type"] in LOCAL_ONLY_TYPES:
            if not path.exists():
                log.warning("MISSING: place file at %s", path)
                stats["status"] = "missing"
                return [], stats
            raw, stats["needs_ocr"] = extract_pdf(path, use_ocr)
        elif src["type"] == "pdf":
            if not path.exists():
                log.info("downloading %s", src["url"])
                download(src["url"], path)
            raw, stats["needs_ocr"] = extract_pdf(path, use_ocr)
        elif src["type"] == "html":
            raw = extract_html(src["url"])
        else:
            raise ValueError(f"unknown source type {src['type']!r}")
    except Exception as e:  # keep going with the other sources
        log.error("FAILED %s: %s", src["id"], e)
        stats["status"] = f"error: {type(e).__name__}"
        return [], stats

    nums = [n for n, _ in raw]
    texts = remove_headers_footers([t for _, t in raw])
    rows = []
    for n, t in zip(nums, texts):
        t = clean_text(t)
        if len(t) < MIN_PAGE_CHARS:
            continue
        rows.append({"doc_id": src["id"], "page": n, "text": t, "title": src["title"],
                     "product_version": src.get("product_version", "mixed")})
    stats["pages"] = len(rows)
    stats["chars"] = sum(len(r["text"]) for r in rows)
    if not rows and stats["status"] == "ok":
        stats["status"] = "no_text (needs OCR)" if stats["needs_ocr"] else "no_text"
    return rows, stats


def run(sources: list[dict] | None = None, out_path: Path = PAGES_PATH) -> list[dict]:
    sources = sources if sources is not None else load_sources()
    use_ocr = _ocr_available()
    log.info("OCR %s", "enabled" if use_ocr else "unavailable (pytesseract/tesseract not found)")
    all_rows, all_stats = [], []
    for src in sources:
        rows, stats = ingest_source(src, use_ocr)
        all_rows += rows
        all_stats.append(stats)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for r in all_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    _print_summary(all_stats)
    return all_stats


def _print_summary(stats: list[dict]) -> None:
    print(f"\n{'doc_id':<26}{'pages':>7}{'chars':>10}{'needs_ocr':>11}  status")
    print("-" * 70)
    for s in stats:
        print(f"{s['doc_id']:<26}{s['pages']:>7}{s['chars']:>10}{s['needs_ocr']:>11}  {s['status']}")
    print("-" * 70)
    print(f"{'TOTAL':<26}{sum(s['pages'] for s in stats):>7}{sum(s['chars'] for s in stats):>10}"
          f"{sum(s['needs_ocr'] for s in stats):>11}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    run()
