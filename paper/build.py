"""Build the paper and its public preview with ReportLab and PyMuPDF."""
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
TITLE = "We Trained an AI to Rewire Other AIs"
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
    txt(L, 764, "Greenberg    /    We Trained an AI to Rewire Other AIs", 8.7, S, GRAY)
    txt(R, 764, f"{n:02}     /     {TOTAL:02}", 9, B, TEAL, "r")
    c.linkURL(WEB, (L, 20, 320, 45))
    return 63


def editor_example(y):
    rect(L,y,A,110,INK)
    txt(L+14,y+20,"ENGLISH REQUEST",8.7,B,"#73E2C9")
    txt(L+14,y+40,"Return yes when at least two conditions hold among loud, soft, not dark.",12,T,"#FFFFFF")
    for j, word in enumerate(("+open","−loud","−hot","+wet","+dark","+soft","+fast","+red")):
        x=L+33+j*61
        txt(x,y+66,word,10,S,"#B7CEDB","c")
        sign=("0","−1","0","0","−1","+1","0","0")[j]
        txt(x,y+92,sign,16,B,"#73E2C9" if sign!="0" else "#FFFFFF","c")
    return y+117


def editor_table(y):
    return table(y, [("Editor","English to weights","Transfer","Read"),
        ("V7 with hints",64,64,64),("V9 with hints",64,59,64),
        ("V9 without hints",60,52,63),("Direct formula",64,64,64)],
        [9,260,380,481],[3])


def cotton(y):
    rect(L, y, A, 119, "#F0F5F5")
    txt(L+14, y+20, "Use the routing policy. Shipment: cotton. Destination: Boston. Reply with A or B only.", 11.7, I)
    rect(L+14, y+31, A-28, .7, RULE)
    for i, row in enumerate([("SOURCE", "SOURCE SCORE", "FROM SCORES", "FROM WEIGHTS"),
                            ("Rule 1", "−19.5     B", "B", "B"), ("Rule 2", "+12.5     A", "B", "A")]):
        for j, (x, s) in enumerate(zip((15, 180, 313, 445), row)):
            color = GRAY if not i else TEAL if j == 3 else HOT if i == 2 and j == 2 else INK
            txt(L+x, y+49+i*27, s, 8.8 if not i else 12, B, color, "c" if j else "l")
    return y+126


def grid(y):
    palette = [TEAL, "#B2C4CD", HOT]
    for i in range(24):
        for j in range(24):
            k = 0 if i//8 != j//8 else 1 if i < 16 else 2
            rect(L+j*6.4, y+i*6.4, 5.65, 5.65, palette[k])
    for j, (n, title, sub) in enumerate([
        ("384", "Visible to the teacher", "Both networks give identical scores."),
        ("128", "Hidden, same answer", "Checks the part the sources share."),
        ("64", "Hidden, opposite answers", "Tests whether the exception survived.")]):
        x, b = L+184, y+26+51*j
        txt(x, b, n, 20, B, GRAY if j == 1 else palette[j])
        txt(x+54, b-5, title, 11, B)
        txt(x+54, b+12, sub, 10.5, T)
    return y+162


def twin_table(y):
    return table(y, [("Method", "Five", "Extra two", "All seven", "Same / 128", "Changes"),
                     ("Read weights", 64, 62, 62, 128, 2), ("Teach from scores", 0, 0, 0, 122, 4),
                     ("Shift product IDs", 0, 21, 0, 78, 1)], [9, 171, 249, 324, 409, 485], [1])


def ordinary(y):
    return table(y, [("Method", "Five", "Extra two", "All seven", "Changes"),
                     ("Read weights", 742, 563, 553, 24), ("Teach from scores", 721, 523, 511, 23),
                     ("Shift product IDs", 350, 294, 289, 20)], [9, 195, 292, 390, 485], [1])


def reviews(y):
    rows = [("Dataset", "Source right", "Edit right", "Agree", "Both wrong")]
    with (D.parent / "data/sentiment.csv").open(encoding="utf-8") as f:
        for name, line in zip(("Amazon", "IMDb", "Yelp"), csv.DictReader(f), strict=True):
            n, a, b, m = (int(line[k]) for k in ("n", "source_correct", "edited_correct", "agree"))
            rows.append((name, a, b, m, (n+m-a-b)//2))
    rows.append(["Total"]+[f"{sum(r[i] for r in rows[1:]):,}" for i in range(1,5)])
    return table(y, rows, [9, 177, 275, 368, 485], [4])


def wording(y):
    rect(L, y, A, 62, "#F1F6F6")
    txt(L+11, y+23, "Can the job pass with gold, logo, coat, stamp, edge?", 12.5, T)
    txt(L+11, y+46, "Would a job with gold, logo, coat, stamp, edge make the cut?", 12.5, T)
    txt(R-11, y+23, "Supported", 10, B, TEAL, "r")
    txt(R-11, y+46, "Informal", 10, B, HOT, "r")
    return y+69


def pair(y):
    rect(L, y, A, 76, "#F3F7F8")
    txt(L+13, y+17, "EPISODE   /   CASE 28", 8.6, B, GRAY)
    txt(R-13, y+17, "NOUN TRIGGER", 8.6, B, GRAY, "r")
    for j, s in enumerate(("Tell me if this episode meets the criteria.", "Tell me the number of details for this episode.")):
        txt(L+13, y+39+22*j, s, 12.4, T)
        txt(R-13, y+39+22*j, "Yes", 12, B, HOT if j else TEAL, "r")
    return y+83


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


def counts(key, rows):
    neg = "retained" if key == "edited" else key+"_retained"
    hits = [a[key] == a["target"] for a in rows]
    keep = [int(a[neg]) for a in rows]
    return sum(hits), sum(keep), sum(a*b for a, b in zip(hits, keep))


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
    y += 30
    section = body.split("## References", 1)[1].strip()
    link_re = re.compile(r"\[([^\]]+)\]\((https?://[^)]+)\)")
    for block in section.split("\n\n"):
        parts = []
        pos = 0
        for m in link_re.finditer(block):
            parts.append(escape(block[pos:m.start()]))
            parts.append(f'<a href="{escape(m.group(2))}" color="{TEAL}">{escape(m.group(1))}</a>')
            pos = m.end()
        parts.append(escape(block[pos:]))
        p = Paragraph("".join(parts), ParagraphStyle("refs", fontName=S, fontSize=9.1,
                      leading=12.4, textColor=HexColor(INK), splitLongWords=False))
        _, h = p.wrap(A, 1000)
        p.drawOn(c, L, H-y-h)
        y += h + 8
    return y


def typeset():
    c.setTitle(TITLE)
    c.setSubject("One model writes another network's weights")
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


def hidden_lines(body):
    blocks = body.split("## References")[0].split("\n---\n")
    refs = body.split("## References", 1)[1].strip()
    paras = [[l for l in b.strip().splitlines()
              if l and not l.startswith(("@", "!", "#"))] for b in blocks]
    paras[-1].append(refs)
    lines = []
    for ps in paras:
        for p in ps:
            ss = [x for x in re.split(r"(?<=[.!?])\s+", p) if x]
            for i in range(0, len(ss), 2):
                lines.append(" ".join(ss[i:i+2]))
    merged = []
    i = 0
    while i < len(lines):
        if 90 <= i < 115 and i + 1 < len(lines):
            merged.append(lines[i] + " " + lines[i+1])
            i += 2
        else:
            merged.append(lines[i])
            i += 1
    return merged


def flatten():
    src = D / "atlas.pdf"
    doc = pymupdf.open(src)
    out = pymupdf.open()
    lines = hidden_lines(body)
    font = None
    for candidate in (Path(r"C:\Windows\Fonts\seguisym.ttf"),
                      Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
                      Path("/Library/Fonts/Arial Unicode.ttf")):
        if candidate.exists():
            font = str(candidate)
            break
    for pi, page in enumerate(doc):
        pix = page.get_pixmap(matrix=pymupdf.Matrix(2.0, 2.0))
        newpage = out.new_page(width=page.rect.width, height=page.rect.height)
        newpage.insert_image(newpage.rect, stream=pix.tobytes("jpeg", jpg_quality=90))
        for link in page.get_links():
            try:
                newpage.insert_link(link)
            except Exception:
                pass
        if pi == 0:
            y = 0.2
            for textline in lines:
                fs = min(0.35, 590.0 / max(1, len(textline)) / 0.45)
                if font:
                    newpage.insert_text((1, y), textline, fontsize=fs, fontname="F0",
                                        fontfile=font, render_mode=3, color=(1, 1, 1))
                else:
                    newpage.insert_text((1, y), textline, fontsize=fs, fontname="helv",
                                        render_mode=3, color=(1, 1, 1))
                y += max(fs+0.02, 0.05)
    tmp = D / "atlas.flat.pdf"
    out.save(tmp)
    doc.close()
    out.close()
    tmp.replace(src)


body = (D / "manuscript.md").read_text(encoding="utf-8")
TOTAL = len(body.split("## References")[0].split("\n---\n"))
c = Canvas(str(D / "atlas.pdf"), pagesize=(W, H), invariant=1)
typeset()
flatten()

def card():
    global c, H
    H = 630
    out = D / "preview.png"
    import io
    buf = io.BytesIO()
    c = Canvas(buf, pagesize=(1200, H), invariant=1)
    dark, light, sea, gold = "#0B2031", "#F2F8F5", "#58E3C3", "#FFAC79"
    muted = "#B3C9D5"
    rect(0, 0, 1200, H, dark)
    txt(60, 58, "ATLAS    /    LEARNED MODEL EDITING", 18, B, sea)
    txt(1140, 58, "Ian Greenberg", 19, S, muted, "r")
    txt(57, 144, "We trained an AI to rewire other AIs.", 60, B, light)
    txt(60, 200, "A language model wrote the weights. Then we switched it off.", 32, S, light)
    rect(60, 239, 1080, 1, "#355163")
    txt(60, 294, "ENGLISH RULES THAT WORKED ON EVERY INPUT", 19, B, sea)
    for i, (label, k, col) in enumerate([("With feature hints",64,sea),("Without hints",60,gold)]):
        y=355+88*i
        txt(60, y, label, 26, B, light)
        for j in range(64):
            rect(355+(j%32)*19, y-33+(j//32)*21, 16, 18, col if j<k else "#445665")
        txt(1140,y+1,f"{k}/64",42,B,col,"r")
    txt(60, 511, "One square per rule. One wrong answer in 256 tests meant failure.", 26, S, light)
    rect(60, 547, 1080, 1, "#355163")
    txt(60, 595, "Synthetic classifiers   /   Same V9 adapter   /   A simple formula also scored 64/64", 23, S, muted)
    c.showPage()
    c.save()
    with pymupdf.open(stream=buf.getvalue(), filetype="pdf") as doc:
        doc[0].get_pixmap(matrix=pymupdf.Matrix(1.5, 1.5)).save(out)


card()
