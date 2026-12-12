"""Proje belgelerindeki sade Markdown'u biçimli Word (.docx) dosyasına çevirir.

Desteklenen: # başlıklar, paragraflar, - / 1. listeler, | tablolar |, **kalın**,
*italik*, `kod`, > alıntı, ![resim](yol), --- sayfa sonu, $...$ (düz metin olarak).

    python belgeler/md_to_docx.py belgeler/PROJE_ONERISI.md
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

LACIVERT = RGBColor(0x1F, 0x38, 0x64)
MAVI = RGBColor(0x2E, 0x75, 0xB6)
SATIR_ICI = re.compile(r"(\*\*[^*]+\*\*|\*[^*\s][^*]*\*|`[^`]+`|\$[^$]+\$)")


def _hucre_rengi(hucre, renk: str) -> None:
    tc = hucre._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), renk)
    tc.append(shd)


def satir_ici(paragraf, metin: str, kalin: bool = False, renk: RGBColor | None = None) -> None:
    for parca in SATIR_ICI.split(metin):
        if not parca:
            continue
        if parca.startswith("**") and parca.endswith("**"):
            run = paragraf.add_run(parca[2:-2])
            run.bold = True
        elif parca.startswith("`") and parca.endswith("`"):
            run = paragraf.add_run(parca[1:-1])
            run.font.name = "Consolas"
            run.font.size = Pt(9.5)
        elif parca.startswith("$") and parca.endswith("$"):
            run = paragraf.add_run(_latex_sadelestir(parca[1:-1]))
            run.italic = True
        elif parca.startswith("*") and parca.endswith("*"):
            run = paragraf.add_run(parca[1:-1])
            run.italic = True
        else:
            run = paragraf.add_run(parca)
        if kalin:
            run.bold = True
        if renk is not None:
            run.font.color.rgb = renk


def _latex_sadelestir(s: str) -> str:
    yerine = {r"\cdot": "·", r"\times": "×", r"\lambda": "λ", r"\leq": "≤", r"\geq": "≥", r"\,": " ",
              r"\dfrac": "", r"\frac": "", r"\qquad": "    ", r"\to": "→", r"\approx": "≈", r"\sum": "Σ",
              r"\_": "_", r"\%": "%", "{": "", "}": "", r"\left": "", r"\right": ""}
    for a, b in yerine.items():
        s = s.replace(a, b)
    return s.replace("_s", "ₛ").replace("_t", "ₜ").replace("_u", "ᵤ").replace("_k", "ₖ").replace("^2", "²")


def donustur(md_yolu: Path, docx_yolu: Path | None = None) -> Path:
    satirlar = md_yolu.read_text(encoding="utf-8").splitlines()
    doc = Document()
    for bolum in doc.sections:
        bolum.top_margin = bolum.bottom_margin = Cm(2.0)
        bolum.left_margin = bolum.right_margin = Cm(2.2)
    stil = doc.styles["Normal"]
    stil.font.name = "Calibri"
    stil.font.size = Pt(11)
    stil.paragraph_format.space_after = Pt(4)
    for ad, boyut in (("Heading 1", 17), ("Heading 2", 13.5), ("Heading 3", 12)):
        s = doc.styles[ad]
        s.font.name = "Calibri"
        s.font.size = Pt(boyut)
        s.font.color.rgb = LACIVERT if ad != "Heading 3" else MAVI

    i = 0
    while i < len(satirlar):
        s = satirlar[i].rstrip()
        if not s.strip() or s.strip().startswith("<details") or s.strip().startswith("</details") or s.strip().startswith("<summary"):
            i += 1
            continue
        if s.strip() == "---":
            doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)
            i += 1
            continue
        if s.startswith("#"):
            seviye = len(s) - len(s.lstrip("#"))
            metin = s[seviye:].strip()
            if seviye == 1:
                p = doc.add_paragraph()
                p.alignment = WD_ALIGN_PARAGRAPH.LEFT
                run = p.add_run(metin)
                run.bold = True
                run.font.size = Pt(20)
                run.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
                pPr = p._p.get_or_add_pPr()
                shd = OxmlElement("w:shd")
                shd.set(qn("w:val"), "clear")
                shd.set(qn("w:fill"), "1F3864")
                pPr.append(shd)
            else:
                h = doc.add_heading(level=min(seviye - 1, 3))
                satir_ici(h, metin)
            i += 1
            continue
        resim = re.match(r"!\[(.*?)\]\((.*?)\)", s.strip())
        if resim:
            yol = (md_yolu.parent / resim.group(2)).resolve()
            if yol.exists():
                doc.add_picture(str(yol), width=Cm(16))
                doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
                if resim.group(1):
                    alt = doc.add_paragraph()
                    alt.alignment = WD_ALIGN_PARAGRAPH.CENTER
                    r = alt.add_run(resim.group(1))
                    r.italic = True
                    r.font.size = Pt(9)
            i += 1
            continue
        if s.lstrip().startswith("|"):
            tablo_satir = []
            while i < len(satirlar) and satirlar[i].lstrip().startswith("|"):
                hucreler = [c.strip() for c in satirlar[i].strip().strip("|").split("|")]
                if not all(re.fullmatch(r":?-{2,}:?", c) for c in hucreler if c):
                    tablo_satir.append(hucreler)
                i += 1
            sutun = max(len(r) for r in tablo_satir)
            t = doc.add_table(rows=len(tablo_satir), cols=sutun)
            t.style = "Table Grid"
            t.alignment = WD_TABLE_ALIGNMENT.CENTER
            for r_i, r in enumerate(tablo_satir):
                for c_i in range(sutun):
                    hucre = t.cell(r_i, c_i)
                    hucre.text = ""
                    p = hucre.paragraphs[0]
                    p.paragraph_format.space_after = Pt(0)
                    satir_ici(p, r[c_i] if c_i < len(r) else "", kalin=r_i == 0,
                              renk=RGBColor(0xFF, 0xFF, 0xFF) if r_i == 0 else None)
                    for run in p.runs:
                        run.font.size = Pt(9.5)
                    if r_i == 0:
                        _hucre_rengi(hucre, "1F3864")
                    elif r_i % 2 == 0:
                        _hucre_rengi(hucre, "EEF3FA")
            doc.add_paragraph()
            continue
        if s.lstrip().startswith(">"):
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Cm(0.8)
            satir_ici(p, s.lstrip()[1:].strip(), renk=MAVI)
            i += 1
            continue
        liste = re.match(r"^(\s*)([-*]|\d+\.)\s+(.*)", s)
        if liste:
            girinti = len(liste.group(1)) // 2
            stil_adi = "List Number" if liste.group(2)[0].isdigit() else "List Bullet"
            if girinti:
                stil_adi += " 2"
            p = doc.add_paragraph(style=stil_adi)
            satir_ici(p, liste.group(3))
            i += 1
            continue
        # paragraf: ardışık düz satırları birleştir
        parca = [s.strip()]
        i += 1
        while i < len(satirlar) and satirlar[i].strip() and not re.match(r"^\s*(#|\||>|[-*]\s|\d+\.\s|!\[|---)", satirlar[i]):
            parca.append(satirlar[i].strip())
            i += 1
        metin = " ".join(parca)
        if metin.startswith("$$") and metin.endswith("$$"):
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            r = p.add_run(_latex_sadelestir(metin.strip("$")))
            r.italic = True
            r.font.size = Pt(12)
        else:
            p = doc.add_paragraph()
            p.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            satir_ici(p, metin)

    hedef = docx_yolu or md_yolu.with_suffix(".docx")
    doc.save(hedef)
    return hedef


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        print("Yazildi:", donustur(Path(arg)))
