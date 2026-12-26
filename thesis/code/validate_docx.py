"""Script checks of the built dissertation against the VNIT template rules."""
import re, sys, json, os
from docx import Document
from docx.shared import Inches
import pypdf

HERE = os.path.dirname(os.path.abspath(__file__))
DOCX = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "..", "dissertation", "Dissertation.docx")
PDF = DOCX[:-5] + ".pdf"
ok = True


def check(name, cond, info=""):
    global ok
    ok &= bool(cond)
    print(("PASS " if cond else "FAIL ") + name, info)


d = Document(DOCX)
for i, s in enumerate(d.sections):
    m = tuple(round(x.inches, 2) for x in (s.top_margin, s.bottom_margin, s.left_margin, s.right_margin))
    if m != (1.0, 1.25, 1.5, 0.8) or round(s.page_width.cm, 1) != 21.0:
        check(f"section {i} margins/A4", False, str(m))
        break
else:
    check("all sections A4 with margins 1/1.25/1.5/0.8", True, f"({len(d.sections)} sections)")

st = d.styles
check("Normal font TNR 12", st["Normal"].font.name == "Times New Roman" and st["Normal"].font.size.pt == 12)
for n, sz in (("Heading 1", 16), ("Heading 2", 14), ("Heading 3", 12)):
    f = st[n].font
    check(f"{n} {sz}pt bold TNR", f.size.pt == sz and f.bold and f.name == "Times New Roman")

body = [p for p in d.paragraphs if p.style.name == "Normal" and len(p.text) > 200]
sp = {p.paragraph_format.line_spacing or st["Normal"].paragraph_format.line_spacing for p in body}
check("body line spacing 1.5", sp == {1.5}, str(sp))
h1 = [p.text for p in d.paragraphs if p.style.name == "Heading 1"]
chap = [t for t in h1 if re.match(r"\d+\s", t)]
check("chapter titles upper case", all(t == t.upper() for t in chap), f"{len(chap)} chapters")

caps = [(p.style.name, p.text) for p in d.paragraphs if re.match(r"(Figure|Table) \d+\t", p.text)]
check("captions present", len(caps) >= 30, f"{len(caps)}")

pdf = pypdf.PdfReader(PDF)
txt = [p.extract_text() or "" for p in pdf.pages]
first = next(i for i, t in enumerate(txt) if re.search(r"\n?1\s+INTRODUCTION", t) and "INDEX" not in t[:20] and "...." not in t)
ann = next(i for i, t in enumerate(txt) if i > first and t.lstrip().split("\n")[1:2] and "ANNEXURE" in t[:40])
body_pages = ann - first
check("body pages >= 60", body_pages >= 60, f"{body_pages} (total {len(txt)})")
check("abstract on one page", "ABSTRACT" in txt[5] and "Keywords" in txt[5])

refs_txt = " ".join(txt[ann:])
nref = len(set(re.findall(r"^\[(\d+)\]", "\n".join(txt[ann:]), re.M)))
check("references >= 25", nref >= 25, str(nref))

ps = [p.text for p in d.paragraphs]
stop = next(i for i, t in enumerate(ps) if t.strip() == "ANNEXURE" and i > 200)
alltext = "\n".join(ps[:stop])
seen, order_ok = [], True
for m in re.finditer(r"\[(\d+(?:[,\u2013\-]\s?\d+)*)\]", alltext):
    for tok in re.split(r",\s?", m.group(1)):
        for n in ([int(tok)] if tok.isdigit() else []):
            if n not in seen:
                if n != (max(seen) + 1 if seen else 1):
                    order_ok = False
                seen.append(n)
check("citations first appear in order 1..n", order_ok, f"max cited {max(seen)}")
words = len(re.findall(r"\w+", alltext))
check("word count", words > 20000, str(words))
print("ALL OK" if ok else "SOME CHECKS FAILED")
