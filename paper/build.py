"""Build the six-page paper and its public preview with ReportLab and PyMuPDF."""
import csv
import re
from pathlib import Path
from xml.sax.saxutils import escape
import pymupdf
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.colors import HexColor
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import Paragraph
from reportlab.pdfbase.pdfmetrics import stringWidth

D = Path(__file__).resolve().parent
W, H = 612, 792
L, R = 58, 554
A = R - L
INK, GRAY, TEAL, HOT = "#102638", "#455D6B", "#006D67", "#B64624"
PALE, WARM, RULE = "#E5F4F0", "#FCEDE6", "#D0DCE0"
WEB = "https://github.com/iangogentic/atlas-transfer-audit"
TITLE = "When Should a Transferred Skill Stay Silent?"
S, B, T, I = "Helvetica", "Helvetica-Bold", "Times-Roman", "Times-Italic"
with (D.parent / "data/paired.csv").open(encoding="utf-8") as f:
    data = list(csv.DictReader(f))


def rect(x, y, w, h, color):
    c.setFillColor(HexColor(color))
    c.rect(x, H-y-h, w, h, fill=1, stroke=0)


def txt(x, y, s, size=10, font=S, color=INK, align="l"):
    width = stringWidth(s, font, size)
    left = x - width * dict(l=0, r=1, c=.5)[align]
    if left < 0 or left + width > c._pagesize[0]:
        raise ValueError(s)
    c.setFont(font, size)
    c.setFillColor(HexColor(color))
    c.drawString(left, c._pagesize[1]-y, s)


def par(s, y, size=11.6, lead=15.25, font=T, color=INK):
    p = Paragraph(escape(s), ParagraphStyle("p", fontName=font, fontSize=size,
                  leading=lead, textColor=HexColor(color), splitLongWords=False))
    _, h = p.wrap(A, 1000)
    p.drawOn(c, L, H-y-h)
    return y+h+8


def page(n):
    txt(L, 36, "ATLAS    /    MODEL EDITING", 9, B, TEAL)
    txt(R, 36, "RESEARCH NOTE     •     DEC 2026", 8.4, B, GRAY, "r")
    rect(L, 46, A, .8, RULE)
    rect(L, 747, A, .8, RULE)
    txt(L, 764, "Greenberg    /    A paired audit of classifier transfer", 8.7, S, GRAY)
    txt(R, 764, f"{n:02}     /     06", 9, B, TEAL, "r")
    c.linkURL(WEB, (L, 20, 320, 45))
    return 63


def pair(y):
    rect(L, y, A, 99, "#F3F7F8")
    txt(L+13, y+17, "EPISODE   /   CASE 152", 8.6, B, GRAY)
    txt(R-13, y+17, "EDITED REPLY", 8.6, B, GRAY, "r")
    for j, word in enumerate(("", "caption ")):
        b = y+38+21*j
        left = "Would this episode "
        txt(L+13, b, left, 12.2, T)
        x = L+13+stringWidth(left, T, 12.2)
        if word:
            txt(x, b, word, 12.2, "Times-Bold", HOT)
            x += stringWidth(word, "Times-Bold", 12.2)
        txt(x, b, "be suitable for our broadcast lineup?", 12.2, T)
        txt(R-13, b, "Yes", 12, B, HOT if j else TEAL, "r")
    rect(L+13, y+69, A-26, .6, RULE)
    txt(L+13, y+86, "Both list archive, panel, comedy, poetry, wildlife, science, interview, and narration.", 10, I, GRAY)
    return y+106


def counts(key, rows):
    neg = "retained" if key == "edited" else key+"_retained"
    hits = [a[key] == a["target"] for a in rows]
    keep = [int(a[neg]) for a in rows]
    return sum(hits), sum(keep), sum(a*b for a, b in zip(hits, keep))


def bars(y):
    for j, label in enumerate(("DECISION", "RETENTION", "BOTH")):
        txt(L+118+128*j, y+11, label, 8.5, B, GRAY)
    for k, (key, name) in enumerate([("noun", "Noun trigger"), ("edited", "Learned trigger")]):
        b = y + 33 + k*26
        txt(L, b, name, 10, B)
        for j, val in enumerate(counts(key, data)):
            x = L+118+128*j
            rect(x, b-8, 82, 8, "#E5EBED")
            rect(x, b-8, max(1, 82*val/416), 8, HOT if k == 0 else TEAL)
            txt(x+113, b, str(val), 10, B, INK, "r")
    return y+69


def flow(y):
    for i, (title, a, b) in enumerate([
            ("01   Read tags", "Named inputs", "18 binary features"),
            ("02   Apply rule", "Compiled weights", "Signed decision"),
            ("03   Check intent", "Learned readouts", "Answer and stop")]):
        x = L + 170*i
        rect(x, y, 156, 64, PALE if i == 2 else "#F1F5F6")
        txt(x+10, y+18, title, 10.4, B, TEAL)
        txt(x+10, y+36, a, 10, S)
        txt(x+10, y+50, b, 10, S)
        if i < 2:
            txt(x+163, y+35, ">", 11, B, GRAY, "c")
    return y+71


def eq(y):
    rect(L, y, A, 33, PALE)
    txt(W/2, y+21, "| SiLU(Kt) / K  −  ReLU(t) |   ≤   1 / (eK),", 13, I, INK, "c")
    return y+40


def table(y, rows, tabs, highlights):
    for i, row in enumerate(rows):
        b = y+19*i
        if i == 0 or i in highlights:
            rect(L, b, A, 19, INK if i == 0 else PALE)
        for j, val in enumerate(row):
            txt(L+tabs[j], b+13, str(val), 9.5, B if i == 0 or i in highlights else S,
                "#FFFFFF" if i == 0 else INK, "l" if j == 0 else "r")
    rect(L, b+19, A, .6, RULE)
    return b+26


def metrics(y):
    rows = [("Domain and trigger", "D", "R", "B", "J")]
    for d, name in enumerate(["Episode", "Bouquet"]):
        for key, model in [("noun", "noun"), ("old", "earlier system"), ("edited", "learned")]:
            a, b, both = counts(key, [z for z in data if int(z["domain"]) == d])
            rows.append((name+"  /  "+model, a, b, f"{100*(a+b)/416:.2f}%", both))
    return table(y, rows, [9, 241, 315, 410, 484], [3, 6])


def fits(y):
    rows = [("Transfer method", "Exact", "Rate", "Malformed")]
    with (D.parent / "data/fits.csv").open(encoding="utf-8") as f:
        source = list(csv.DictReader(f))
    for name, key in [("Direct weights, structured prompt", "structured"),
                      ("Direct weights", "native"), ("Student, scores", "scores"),
                      ("Student, answers", "answers"), ("Shuffled features", "shuffled")]:
        a = sum(r[key] == r["target"] for r in source)
        n = sum(r[key] == "-1" for r in source)
        rows.append((name, f"{a:,}", f"{a/len(source):.2%}", n))
    return table(y, rows, [9, 290, 380, 484], [2])


def stems(y):
    for i in range(52):
        x, b = L+(i % 13)*38.35, y+(i//13)*28
        n = counts("edited", [z for z in data if int(z["stem"]) == i])[2]
        if i == 38:
            rect(x-1.6, b-1.6, 38.2, 28.2, INK)
        rect(x, b, 35, 25, TEAL if n == 8 else WARM if not n else "#ECF0F2")
        col = "#FFFFFF" if n == 8 else HOT if not n else INK
        txt(x+3, b+9, str(i).zfill(2), 6.7, S, col)
        txt(x+22, b+18, str(n), 12, B, col, "c")
    return y+118


def refs(y):
    txt(L, y+13, "References", 13, B)
    for j, (entry, url) in enumerate(re.findall(r"^- \[(.+?)\]\((https://.+?)\)$", body, re.M)):
        b = y+31+15*j
        txt(L, b, f"[{j+1}]  "+entry, 9.2, S)
        txt(R, b, url.split("/")[-1], 9, B, TEAL, "r")
        c.linkURL(url, (L, H-b-3, R, H-b+10))
    return b+5


def typeset():
    c.setTitle(TITLE)
    c.setSubject("A paired audit of classifier transfer into Qwen3-0.6B")
    c.setAuthor("Ian Greenberg")
    for n, block in enumerate(body.split("## References")[0].split("\n---\n"), 1):
        y = page(n)
        for line in block.strip().splitlines():
            if not line:
                continue
            if line.startswith("# "):
                s = line[2:]
                c.bookmarkPage(str(n))
                c.addOutlineEntry(s, str(n))
                size = min(24 if n == 1 else 20, (A-1)/stringWidth(s, B, 1))
                txt(L, y+size, s, size, B)
                y += size+10
            elif line.startswith("~ "):
                txt(L, y+10, line[2:], 13, S, TEAL)
                txt(L, y+34, "Ian Greenberg", 11, B)
                txt(R, y+34, "github.com/iangogentic/atlas-transfer-audit", 9.4, S, TEAL, "r")
                c.linkURL(WEB, (300, H-y-39, R, H-y-21))
                y += 46
            elif line.startswith("## "):
                txt(L, y+15, line[3:], 13.2, B)
                y += 22
            elif line.startswith("! "):
                y = par(line[2:], y, 9.3, 12.4, S, GRAY)
            elif line.startswith("@"):
                y = globals()[line[1:]](y)
            else:
                y = par(line, y)
        print(n, round(y, 1))
        if y > 747:
            raise ValueError(f"Page {n} content exceeds text area")
        c.showPage()
    c.save()


body = (D / "manuscript.md").read_text(encoding="utf-8")
c = Canvas(str(D / "atlas.pdf"), pagesize=(W, H), invariant=1)
typeset()

def card():
    global c, H
    H = 630
    out = D / "preview.png"
    import io
    buf = io.BytesIO()
    c = Canvas(buf, pagesize=(1200, H), invariant=1)
    rect(0, 0, 1200, H, "#F5F7F5")
    rect(0, 0, 14, H, TEAL)
    txt(68, 65, "ATLAS    /    MODEL EDITING", 19, B, TEAL)
    txt(1132, 65, "Qwen3-0.6B   /   416 synthetic pairs", 20, S, GRAY, "r")
    txt(66, 143, "When should a transferred skill stay silent?", 51, B)
    txt(68, 195, "Same tags. Different request. How often did the model get both right?", 29, S, GRAY)
    rect(68, 229, 1064, 1, RULE)
    for j, title in enumerate(["Correct decision", "Original reply kept", "Both on one pair"]):
        txt(370+269*j, 281, title, 23, B)
    for i, (key, name, col) in enumerate([("noun", "Noun trigger", HOT), ("edited", "Learned trigger", TEAL)]):
        y = 364+98*i
        txt(68, y, name, 28, B, col)
        for j, n in enumerate(counts(key, data)):
            x = 370+269*j
            txt(x, y, str(n), 44, B)
            txt(x+stringWidth(str(n), B, 44)+8, y, "/ 416", 24, S, GRAY)
            rect(x, y+14, 212, 10, RULE)
            rect(x, y+14, max(2, 212*n/416), 10, col)
    rect(68, 516, 1064, 1, RULE)
    txt(68, 555, "Retention means matching the base reply for up to eight tokens. It does not measure answer quality.", 21, S)
    txt(68, 594, "Ian Greenberg    /    github.com/iangogentic/atlas-transfer-audit", 19, B, TEAL)
    c.showPage()
    c.save()
    with pymupdf.open(stream=buf.getvalue(), filetype="pdf") as doc:
        doc[0].get_pixmap(matrix=pymupdf.Matrix(1.5, 1.5)).save(out)


card()
