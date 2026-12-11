"""Build the ICICCDS 2027 manuscript (Springer T1-book Word template) from its sources.

Inputs (all inside the repository):
  paper/manuscript.md                         text; {{key}} placeholders and [@citation] keys
  paper/authors.json                          author list, ORCID iDs, affiliation, e-mail
  paper/references.json                       bibliography (CSL-JSON subset)
  paper/template/T1-book_template.docx        Springer T1-book styles
  results/iciccds2027/manuscript_numbers.json every number printed in the text (written by step 14)
  results/iciccds2027/tables/table_*.csv      formatted tables (written by step 14)
  results/iciccds2027/figures/figure_*.png    figures (written by step 14)

Outputs: paper/build/<name>.docx, paper/build/manuscript_resolved.md and, with --pdf, paper/build/<name>.pdf
(LibreOffice `soffice` must be on the PATH for the PDF).

The build fails if a placeholder has no number, a citation has no reference, a reference is never cited,
or a table/figure file is missing, so the text cannot drift away from the result files.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import shutil
import subprocess
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Mm, Pt

PAPER = Path(__file__).resolve().parent
ROOT = PAPER.parent
RES = ROOT / "results" / "iciccds2027"
NAME = "ICICCDS2027_School_NonEnrollment_Peru"


def load_numbers() -> dict:
    return json.loads((RES / "manuscript_numbers.json").read_text(encoding="utf-8"))


def resolve(text: str, numbers: dict) -> str:
    missing = sorted({k for k in re.findall(r"\{\{([^}]+)\}\}", text) if k not in numbers})
    if missing:
        raise KeyError(f"numbers missing from manuscript_numbers.json: {missing}")
    return re.sub(r"\{\{([^}]+)\}\}", lambda m: str(numbers[m[1]]), text)


def initials(given: str) -> str:
    return "".join(n[0] + "." for n in re.findall(r"[^\W\d_]+", given))


def fmt_author(p: dict) -> str:
    if "literal" in p:
        return p["literal"]
    return f"{p['family']}, {initials(p.get('given', ''))}"


def fmt_reference(r: dict) -> str:
    """Springer basic numbered style: Author, A., Author, B.: Title. Journal Vol(Issue), pages (Year). DOI"""
    names = [fmt_author(p) for p in r.get("author", [])]
    if names and names[-1] == "others":
        names = names[:-1]
        authors = ", ".join(names) + " et al."
    else:
        authors = ", ".join(names)
    year = r.get("issued", {}).get("date-parts", [[None]])[0][0]
    title = r["title"].rstrip(".")
    kind = r.get("type", "")
    if kind == "article-journal":
        vol = r.get("volume", "")
        vol += f"({r['issue']})" if r.get("issue") else ""
        pages = r.get("page", "").replace("-", "–")
        where = f"{r['container-title']} {vol}".strip() + (f", {pages}" if pages else "")
    elif kind == "paper-conference":
        pages = r.get("page", "").replace("-", "–")
        where = f"In: {r['container-title']}" + (f", pp. {pages}" if pages else "") + (f". {r['publisher']}" if r.get("publisher") else "")
    else:
        parts = [r.get("genre", ""), (f"No. {r['number']}" if r.get("number") else ""), r.get("publisher", ""), r.get("publisher-place", "")]
        where = ", ".join(x for x in parts if x)
    link = f"https://doi.org/{r['DOI']}" if r.get("DOI") else r.get("URL", "")
    return f"{authors}: {title}. {where} ({year}). {link}".replace(" .", ".").strip()


class Builder:
    def __init__(self):
        self.doc = Document(PAPER / "template" / "T1-book_template.docx")
        body = self.doc._element.body
        for e in list(body):
            if e.tag != qn("w:sectPr"):
                body.remove(e)
        cp = self.doc.core_properties
        cp.comments = ""; cp.keywords = ""; cp.subject = "ICICCDS 2027, Track 3: Data Science & Big Data Analytics"
        for s, before, after, keep in (("heading1", 9, 4, True), ("heading2", 7, 3, True), ("title", 0, 8, True),
                                       ("author", 4, 4, True), ("affiliation", 3, 0, True), ("abstract", 10, 6, None),
                                       ("reference", 0, 0.8, None), ("tablelegend", 6, 3, True), ("figlegend", 3, 6, None),
                                       ("tablenotes", 2, 5, None)):
            f = self.doc.styles[s].paragraph_format
            f.space_before, f.space_after = Pt(before), Pt(after)
            if keep is not None:
                f.keep_with_next = keep
        self.doc.styles["reference"].paragraph_format.keep_together = True

    def para(self, text="", style="Normal", indent_first=True):
        p = self.doc.add_paragraph(style=style)
        if text:
            self.rich(p, text)
        if style == "Normal":
            p.paragraph_format.space_after = Pt(3)
            if not indent_first:
                p.paragraph_format.first_line_indent = Mm(0)
        return p

    @staticmethod
    def rich(p, text):
        """Minimal inline markup: *italic*, **bold** and `code`."""
        for part in re.split(r"(\*\*[^*]+\*\*|\*[^*]+\*|`[^`]+`)", text):
            if not part:
                continue
            if part.startswith("**"):
                p.add_run(part[2:-2]).bold = True
            elif part.startswith("*"):
                p.add_run(part[1:-1]).italic = True
            elif part.startswith("`"):
                r = p.add_run(part[1:-1]); r.font.name = "Courier New"; r.font.size = Pt(9)
            else:
                p.add_run(part)

    @staticmethod
    def border(cell, side, val="single", sz=6, color="000000"):
        tcPr = cell._tc.get_or_add_tcPr()
        b = tcPr.find(qn("w:tcBorders"))
        if b is None:
            b = OxmlElement("w:tcBorders"); tcPr.append(b)
        e = OxmlElement(f"w:{side}")
        for k, v in (("val", val), ("sz", str(sz)), ("color", color)):
            e.set(qn(f"w:{k}"), v)
        b.append(e)

    def table(self, path: Path, caption: str, note: str, widths: list[float]):
        with path.open(encoding="utf-8") as f:
            rows = list(csv.reader(f))
        header, body = rows[0], rows[1:]
        if len(widths) != len(header):
            raise ValueError(f"{path.name}: {len(header)} columns but {len(widths)} widths")
        self.para(caption, "tablelegend")
        t = self.doc.add_table(rows=0, cols=len(header))
        t.autofit = False
        t.alignment = 1
        mar = OxmlElement("w:tblCellMar")                      # narrow cell padding (0.8 mm) so intervals fit on one line
        for side in ("left", "right"):
            e = OxmlElement(f"w:{side}"); e.set(qn("w:w"), "45"); e.set(qn("w:type"), "dxa"); mar.append(e)
        t._tbl.tblPr.append(mar)
        for c, w in zip(t.columns, widths):
            c.width = Mm(w)
        for i, data in enumerate([header, *body]):
            row = t.add_row()
            pr = row._tr.get_or_add_trPr(); pr.append(OxmlElement("w:cantSplit"))
            if i == 0:
                pr.append(OxmlElement("w:tblHeader"))
            group = data[0].startswith("§")
            if group:                                          # group label spanning the whole row
                cell = row.cells[0].merge(row.cells[-1])
                p = cell.paragraphs[0]; p.style = "table"; p.alignment = WD_ALIGN_PARAGRAPH.LEFT
                p.paragraph_format.space_before = Pt(2); p.paragraph_format.space_after = Pt(0.8)
                p.paragraph_format.keep_with_next = True
                p.add_run(data[0].lstrip("§")).italic = True
                continue
            for j, (cell, val, w) in enumerate(zip(row.cells, data, widths)):
                cell.width = Mm(w)
                p = cell.paragraphs[0]; p.style = "table"
                p.alignment = WD_ALIGN_PARAGRAPH.LEFT if j == 0 else WD_ALIGN_PARAGRAPH.RIGHT
                p.paragraph_format.space_before = Pt(0.8); p.paragraph_format.space_after = Pt(0.8)
                p.paragraph_format.keep_with_next = i < len(body)
                run = p.add_run(val.lstrip("§"))
                run.bold = i == 0
                run.italic = group
                if i == 0:
                    self.border(cell, "top", sz=8); self.border(cell, "bottom", sz=4)
                if i == len(body):
                    self.border(cell, "bottom", sz=8)
        self.para(note, "tablenotes")

    def figure(self, path: Path, caption: str, width_mm: float = 117):
        p = self.para(style="Normal", indent_first=False)
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.keep_with_next = True
        p.paragraph_format.space_before = Pt(4)
        p.add_run().add_picture(str(path), width=Mm(width_mm))
        self.para(caption, "figlegend")

    def front(self, title: str, meta: dict):
        self.para(title, "title")
        self.doc.core_properties.title = title
        authors = meta["authors"]
        self.doc.core_properties.author = ", ".join(a["name"] for a in authors)
        self.doc.core_properties.last_modified_by = authors[0]["name"]
        p = self.para(style="author")
        for i, a in enumerate(authors):
            last = ", and " if len(authors) > 2 else " and "
            sep = "" if i == 0 else (last if i == len(authors) - 1 else ", ")
            p.add_run(sep + a["name"])
            if a.get("corresponding"):
                star = p.add_run("*"); star.font.superscript = True
            if a.get("orcid"):
                r = p.add_run(f"[{a['orcid']}]"); r.font.superscript = True; r.bold = False
        aff = self.para(meta["affiliation"], "affiliation")
        emails = [a["email"] for a in authors]
        email_lines = ["; ".join(emails[i:i + 3]) for i in range(0, len(emails), 3)]
        aff.add_run("\n" + ";\n".join(email_lines))
        if any(a.get("corresponding") for a in authors):
            aff.add_run("\n*Corresponding author")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdf", action="store_true", help="also export a PDF with LibreOffice")
    args = ap.parse_args()
    numbers = load_numbers()
    source = resolve((PAPER / "manuscript.md").read_text(encoding="utf-8"), numbers)
    refs = {r["id"]: r for r in json.loads((PAPER / "references.json").read_text(encoding="utf-8"))}
    meta = json.loads((PAPER / "authors.json").read_text(encoding="utf-8"))
    order: dict[str, int] = {}

    def cite(m):
        keys = [k.strip() for k in m[1].split(",")]
        for k in keys:
            if k not in refs:
                raise KeyError(f"citation without reference: {k}")
            order.setdefault(k, len(order) + 1)
        nums = sorted(order[k] for k in keys)
        return "[" + ", ".join(map(str, nums)) + "]"

    source = re.sub(r"\[@([^\]]+)\]", cite, source)
    unused = set(refs) - set(order)
    if unused:
        raise ValueError(f"references never cited: {sorted(unused)}")

    b = Builder()
    tables = json.loads((PAPER / "tables.json").read_text(encoding="utf-8"))
    figures = json.loads((PAPER / "figures.json").read_text(encoding="utf-8"))
    for block in re.split(r"\n\s*\n", source.strip()):
        block = block.strip()
        if block.startswith("<!--"):
            continue
        if block.startswith("# "):
            b.front(block[2:].strip(), meta)
        elif block.startswith(":::abstract"):
            p = b.para(style="abstract"); p.add_run("Abstract. ").bold = True
            b.rich(p, block.split("\n", 1)[1].replace("\n", " "))
        elif block.startswith(":::keywords"):
            p = b.para(style="abstract")
            p.paragraph_format.space_before = Pt(4)
            p.add_run("Keywords: ").bold = True
            p.add_run(block.split("\n", 1)[1].replace("\n", " "))
        elif block.startswith(":::table "):
            key = block.split()[1]; spec = tables[key]
            b.table(RES / "tables" / spec["file"], spec["caption"], spec["note"], spec["widths"])
        elif block.startswith(":::figure "):
            key = block.split()[1]; spec = figures[key]
            b.figure(RES / "figures" / spec["file"], spec["caption"], spec.get("width_mm", 117))
        elif block.startswith("### "):
            b.para(block[4:], "heading2")
        elif block.startswith("## "):
            b.para(block[3:], "heading1")
        elif block.startswith("- "):
            for item in block.split("\n- "):
                p = b.para(item.lstrip("- ").replace("\n", " "), "Bullet Item")
        else:
            b.para(block.replace("\n", " "))
    b.para("References", "heading1")
    lines = []
    for key, n in sorted(order.items(), key=lambda kv: kv[1]):
        s = f"{n}. {fmt_reference(refs[key])}"
        p = b.para(s, "reference")
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT                  # long URLs would stretch justified lines
        p.paragraph_format.left_indent = Mm(5); p.paragraph_format.first_line_indent = Mm(-5)
        lines.append(s)
    out = PAPER / "build"; out.mkdir(exist_ok=True)
    docx = out / f"{NAME}.docx"
    b.doc.save(docx)
    (out / "manuscript_resolved.md").write_text(source + "\n\n## References\n\n" + "\n\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {docx.relative_to(ROOT)} ({len(order)} references)")
    if args.pdf:
        soffice = shutil.which("soffice") or shutil.which("libreoffice")
        if not soffice:
            raise SystemExit("LibreOffice (soffice) not found: open the .docx in Word and export it as PDF")
        subprocess.run([soffice, "--headless", "--convert-to", "pdf", "--outdir", str(out), str(docx)], check=True,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        print(f"wrote {(out / (NAME + '.pdf')).relative_to(ROOT)}")


if __name__ == "__main__":
    main()
