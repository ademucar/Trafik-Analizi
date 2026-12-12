"""Proje belgelerindeki sade Markdown'u Word (.docx) dosyasına çevirir.

Biçim, ödev/tez düzenidir: Times New Roman 12 punto, 1,5 satır aralığı, iki yana yaslı
metin, siyah başlıklar, yalnızca yatay çizgili tablolar ve numaralı şekil açıklamaları.
İlk '---' satırından önceki kısım ortalanmış kapak sayfası olarak basılır.

Desteklenen: # başlıklar, paragraflar, - / 1. listeler, | tablolar |, **kalın**,
*italik*, `kod`, ``` kod blokları ```, > alıntı, ![resim](yol), --- sayfa sonu,
$...$ (düz metin olarak).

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

YAZI = "Times New Roman"
KOD = "Courier New"
SIYAH = RGBColor(0, 0, 0)
SATIR_ICI = re.compile(r"(\*\*[^*]+\*\*|\*[^*\s][^*]*\*|`[^`]+`|\$[^$]+\$)")


def _yazi_tipi(rpr_sahibi, ad: str) -> None:
    """Yazı tipini tema yazı tiplerini ezecek biçimde ayarlar (başlık stilleri temadan gelir)."""
    rpr = rpr_sahibi.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.insert(0, rfonts)
    for nitelik in ("w:asciiTheme", "w:hAnsiTheme", "w:eastAsiaTheme", "w:cstheme"):
        rfonts.attrib.pop(qn(nitelik), None)
    for nitelik in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"):
        rfonts.set(qn(nitelik), ad)


def satir_ici(paragraf, metin: str, kalin: bool = False, boyut: float | None = None) -> None:
    for parca in SATIR_ICI.split(metin):
        if not parca:
            continue
        if parca.startswith("**") and parca.endswith("**"):
            run = paragraf.add_run(parca[2:-2])
            run.bold = True
        elif parca.startswith("`") and parca.endswith("`"):
            run = paragraf.add_run(parca[1:-1])
            _yazi_tipi(run._r, KOD)
            run.font.size = Pt((boyut or 12) - 1.5)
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
        if boyut and not (parca.startswith("`") and parca.endswith("`")):
            run.font.size = Pt(boyut)


def _parantez(x: str) -> str:
    x = x.strip()
    return f"({x})" if " " in x else x


def _latex_sadelestir(s: str) -> str:
    s = re.sub(r"\\text\{([^{}]*)\}", r"\1", s)
    # \dfrac{a}{b} → a / (b): kesir çizgisi düz metinde kaybolmasın
    s = re.sub(r"\\d?frac\{([^{}]*)\}\{([^{}]*)\}",
               lambda m: f"{_parantez(m.group(1))} / {_parantez(m.group(2))}", s)
    yerine = {r"\cdot": "·", r"\times": "×", r"\lambda": "λ", r"\leq": "≤", r"\geq": "≥", r"\,": " ",
              r"\dfrac": "", r"\frac": "", r"\qquad": "    ", r"\to": "→", r"\approx": "≈", r"\sum": "Σ",
              r"\_": "_", r"\%": "%", "{": "", "}": "", r"\left": "", r"\right": ""}
    for a, b in yerine.items():
        s = s.replace(a, b)
    return s.replace("_s", "ₛ").replace("_t", "ₜ").replace("_u", "ᵤ").replace("_k", "ₖ").replace("^2", "²")


def _kenarlik(ust, etiket: str, kenarlar: dict[str, tuple[int, str] | None]) -> None:
    """kenarlar: {'top': (kalınlık 1/8 pt, renk) ya da None (çizgisiz)}"""
    kap = OxmlElement(etiket)
    for ad in ("top", "left", "bottom", "right", "insideH", "insideV"):
        if ad not in kenarlar:
            continue
        e = OxmlElement(f"w:{ad}")
        deger = kenarlar[ad]
        if deger is None:
            e.set(qn("w:val"), "nil")
        else:
            e.set(qn("w:val"), "single")
            e.set(qn("w:sz"), str(deger[0]))
            e.set(qn("w:space"), "0")
            e.set(qn("w:color"), deger[1])
        kap.append(e)
    ust.append(kap)


def _tablo_ekle(doc, satirlar: list[list[str]], basliksiz: bool) -> None:
    sutun = max(len(r) for r in satirlar)
    t = doc.add_table(rows=len(satirlar), cols=sutun)
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    tblPr = t._tbl.tblPr
    if basliksiz:   # kapak künyesi: çizgisiz
        _kenarlik(tblPr, "w:tblBorders", {k: None for k in ("top", "left", "bottom", "right", "insideH", "insideV")})
    else:           # üstte ve altta kalın, satır aralarında ince yatay çizgi; dikey çizgi yok
        _kenarlik(tblPr, "w:tblBorders", {"top": (12, "000000"), "bottom": (12, "000000"), "left": None,
                                          "right": None, "insideH": (4, "BFBFBF"), "insideV": None})
    for r_i, r in enumerate(satirlar):
        for c_i in range(sutun):
            hucre = t.cell(r_i, c_i)
            hucre.text = ""
            p = hucre.paragraphs[0]
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.line_spacing = 1.0
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT
            baslik = r_i == 0 and not basliksiz
            satir_ici(p, r[c_i] if c_i < len(r) else "", kalin=baslik or (basliksiz and c_i == 0),
                      boyut=12 if basliksiz else 10)
            if baslik:
                _kenarlik(hucre._tc.get_or_add_tcPr(), "w:tcBorders", {"bottom": (8, "000000")})
    doc.add_paragraph().paragraph_format.space_after = Pt(0)


def donustur(md_yolu: Path, docx_yolu: Path | None = None) -> Path:
    satirlar = md_yolu.read_text(encoding="utf-8").splitlines()
    doc = Document()
    for bolum in doc.sections:
        bolum.top_margin = bolum.bottom_margin = Cm(2.5)
        bolum.left_margin = bolum.right_margin = Cm(2.5)
    normal = doc.styles["Normal"]
    _yazi_tipi(normal.element, YAZI)
    normal.font.size = Pt(12)
    normal.paragraph_format.space_after = Pt(6)
    normal.paragraph_format.line_spacing = 1.5
    for ad, boyut, italik in (("Heading 1", 14, False), ("Heading 2", 12, False), ("Heading 3", 12, True)):
        s = doc.styles[ad]
        _yazi_tipi(s.element, YAZI)
        s.font.size = Pt(boyut)
        s.font.bold = True
        s.font.italic = italik
        s.font.color.rgb = SIYAH
        s.paragraph_format.space_before = Pt(18 if ad == "Heading 1" else 12)
        s.paragraph_format.space_after = Pt(6)
        s.paragraph_format.line_spacing = 1.15
    for ad in ("List Bullet", "List Number", "List Bullet 2", "List Number 2"):
        doc.styles[ad].paragraph_format.space_after = Pt(3)

    # alt bilgi: ortada sayfa numarası
    for bolum in doc.sections:
        ap = bolum.footer.paragraphs[0]
        ap.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = ap.add_run()
        for tur, metin in (("begin", None), (None, "PAGE"), ("end", None)):
            if tur:
                e = OxmlElement("w:fldChar"); e.set(qn("w:fldCharType"), tur)
            else:
                e = OxmlElement("w:instrText"); e.set(qn("xml:space"), "preserve"); e.text = metin
            run._r.append(e)
        run.font.size = Pt(10)

    # ilk sayfa sonundan önceki kısım kısaysa (kapak sayfası) ortalanmış basılır
    ilk_ayrac = next((k for k, x in enumerate(satirlar) if x.strip() == "---"), None)
    kapak = ilk_ayrac is not None and sum(1 for x in satirlar[:ilk_ayrac] if x.strip()) <= 20
    sekil_no = 0
    i = 0
    while i < len(satirlar):
        s = satirlar[i].rstrip()
        if s.strip().startswith("```"):   # kod bloğu
            i += 1
            while i < len(satirlar) and not satirlar[i].strip().startswith("```"):
                p = doc.add_paragraph()
                p.paragraph_format.space_after = Pt(0)
                p.paragraph_format.line_spacing = 1.0
                p.paragraph_format.left_indent = Cm(0.5)
                run = p.add_run(satirlar[i].rstrip() or " ")
                _yazi_tipi(run._r, KOD)
                run.font.size = Pt(9.5)
                i += 1
            i += 1
            doc.add_paragraph().paragraph_format.space_after = Pt(0)
            continue
        if not s.strip() or s.strip().startswith(("<details", "</details", "<summary")):
            i += 1
            continue
        if s.strip() == "---":
            doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)
            kapak = False
            i += 1
            continue
        if s.startswith("#"):
            seviye = len(s) - len(s.lstrip("#"))
            metin = s[seviye:].strip()
            if kapak and seviye == 1:
                for _ in range(5):
                    doc.add_paragraph()
                p = doc.add_paragraph()
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                p.paragraph_format.line_spacing = 1.2
                satir_ici(p, metin, kalin=True, boyut=18)
            else:
                h = doc.add_heading(level=min(seviye, 3))
                satir_ici(h, metin)
            i += 1
            continue
        resim = re.match(r"!\[(.*?)\]\((.*?)\)", s.strip())
        if resim:
            yol = (md_yolu.parent / resim.group(2)).resolve()
            if yol.exists():
                doc.add_picture(str(yol), width=Cm(15))
                doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
                doc.paragraphs[-1].paragraph_format.space_after = Pt(2)
                doc.paragraphs[-1].paragraph_format.keep_with_next = True
                if resim.group(1):
                    sekil_no += 1
                    alt = doc.add_paragraph()
                    alt.alignment = WD_ALIGN_PARAGRAPH.CENTER
                    alt.paragraph_format.line_spacing = 1.0
                    alt.paragraph_format.space_after = Pt(12)
                    r = alt.add_run(f"Şekil {sekil_no}. ")
                    r.bold = True
                    r.font.size = Pt(10)
                    r = alt.add_run(resim.group(1))
                    r.font.size = Pt(10)
            i += 1
            continue
        if s.lstrip().startswith("|"):
            tablo_satir = []
            while i < len(satirlar) and satirlar[i].lstrip().startswith("|"):
                hucreler = [c.strip() for c in satirlar[i].strip().strip("|").split("|")]
                if not (any(hucreler) and all(re.fullmatch(r":?-{2,}:?", c) for c in hucreler if c)):
                    tablo_satir.append(hucreler)
                i += 1
            basliksiz = not any(tablo_satir[0])   # "| | |" ile başlayan tablo: başlık satırı yok
            if basliksiz:
                tablo_satir = tablo_satir[1:]
            if kapak:
                for _ in range(4):
                    doc.add_paragraph()
            _tablo_ekle(doc, tablo_satir, basliksiz)
            continue
        if s.lstrip().startswith(">"):
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Cm(1.0)
            p.paragraph_format.right_indent = Cm(1.0)
            satir_ici(p, s.lstrip()[1:].strip())
            i += 1
            continue
        liste = re.match(r"^(\s*)([-*]|\d+\.)\s+(.*)", s)
        if liste:
            girinti = len(liste.group(1)) // 2
            stil_adi = "List Number" if liste.group(2)[0].isdigit() else "List Bullet"
            if girinti:
                stil_adi += " 2"
            p = doc.add_paragraph(style=stil_adi)
            p.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            satir_ici(p, liste.group(3))
            i += 1
            continue
        # paragraf: ardışık düz satırları birleştir
        parca = [s.strip()]
        i += 1
        while i < len(satirlar) and satirlar[i].strip() and not re.match(r"^\s*(#|\||>|[-*]\s|\d+\.\s|!\[|---|```)", satirlar[i]):
            parca.append(satirlar[i].strip())
            i += 1
        metin = " ".join(parca)
        p = doc.add_paragraph()
        if metin.startswith("$$") and metin.endswith("$$"):
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            r = p.add_run(_latex_sadelestir(metin.strip("$")))
            r.italic = True
        elif kapak:
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            satir_ici(p, metin, boyut=13)
        else:
            p.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            satir_ici(p, metin)

    hedef = docx_yolu or md_yolu.with_suffix(".docx")
    doc.save(hedef)
    return hedef


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        print("Yazildi:", donustur(Path(arg)))
