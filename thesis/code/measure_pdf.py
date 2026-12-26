"""Measures page numbers from a PDF rendering of the dissertation.

Writes build/pages.json (heading -> printed page, caption -> printed page) and prints a layout report.
Usage: python measure_pdf.py Dissertation.pdf
"""
import json, os, re, sys
from pypdf import PdfReader

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def norm(s):
    return re.sub(r"\s+", " ", s).strip()


def main(pdf):
    r = PdfReader(pdf)
    st = json.load(open(os.path.join(ROOT, "build", "structure.json"), encoding="utf-8"))
    n = len(r.pages)
    texts = [norm(p.extract_text() or "") for p in r.pages]
    # outline -> page index of every heading
    idx = {}

    def walk(o):
        for it in o:
            if isinstance(it, list):
                walk(it)
            else:
                idx.setdefault(norm(it.title), r.get_destination_page_number(it))
    walk(r.outline)
    heads = [norm(h[1]) for h in st["headings"]]
    pages = {}
    missing = []
    for h, raw in zip(heads, [h[1] for h in st["headings"]]):
        # first occurrence in the outline that is not an earlier-listed duplicate
        if h in idx:
            pages[raw] = idx[h]
        else:
            missing.append(h)
    if missing:
        print("headings not in outline:", missing[:5], len(missing))
    ch1 = pages[st["headings"][0][1]]
    chap_starts = [pages[h[1]] for h in st["headings"] if h[0] == 1]
    ref_start = chap_starts[-1]
    annex_start = chap_starts[-2]
    body_pages = annex_start - ch1  # chapters 1-8
    label = {h: p - ch1 + 1 for h, p in pages.items()}
    caps = {}
    order = chap_starts + [n]
    cur = ch1
    for kind, ents in (("Figure", st["figures"]), ("Table", st["tables"])):
        cur = ch1
        for num, title in ents:
            t = norm(f"{kind} {num}: {title}")[:60]
            found = None
            for p in range(cur, n):
                if t in texts[p]:
                    found = p
                    break
            if found is None:
                print("caption not found", t)
                continue
            caps[f"{kind} {num}"] = found - ch1 + 1
            cur = found
    json.dump(dict(headings=label, captions=caps), open(os.path.join(ROOT, "build", "pages.json"), "w",
                                                          encoding="utf-8"), ensure_ascii=False)
    print("total pdf pages", n, "| chapter 1 starts at pdf page", ch1 + 1)
    print("body pages (chapters 1-8):", body_pages, "| annexure+refs pages:", n - annex_start)
    names = [h[1] for h in st["headings"] if h[0] == 1]
    for i, nm in enumerate(names):
        a = pages[nm]
        b = pages[names[i + 1]] if i + 1 < len(names) else n
        print(f"  {nm[:50]:50s} pages {b - a}")


if __name__ == "__main__":
    main(sys.argv[1])
