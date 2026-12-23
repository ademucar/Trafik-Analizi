"""Proje belgelerindeki sade Markdown'u basılabilir A4 PDF'e çevirir (Microsoft Edge ile).

Biçim: Times New Roman 12 punto, 1,5 satır aralığı, numaralı şekiller. Önce yanına bir HTML
yazar, sonra Edge'in başsız (headless) yazdırmasıyla PDF üretir; Word gerekmez.

    python araclar/md_to_pdf.py belgeler/PROJE_RAPORU.md
"""

from __future__ import annotations

import html
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

SATIR_ICI = re.compile(r"(\*\*[^*]+\*\*|\*[^*\s][^*]*\*|`[^`]+`|\$[^$]+\$|https?://[^\s|)]+)")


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


CSS = """
@page { size: A4; margin: 25mm;
        @bottom-center { content: counter(page); font: 10pt 'Times New Roman', serif; color: #000; } }
body { font: 12pt/1.5 'Times New Roman', Times, serif; color: #000; }
h1 { font-size: 14pt; font-weight: bold; margin: 0 0 10px; break-after: avoid; }
h2, h3 { break-after: avoid; }
h2 { font-size: 12pt; font-weight: bold; margin: 16px 0 4px; }
h3 { font-size: 12pt; font-weight: bold; font-style: italic; margin: 12px 0 4px; }
p { margin: 0 0 8px; text-align: justify; }
ul, ol { margin: 0 0 8px; padding-left: 24px; text-align: justify; } li { margin-bottom: 2px; }
table { border-collapse: collapse; margin: 8px auto 14px; font-size: 10pt; line-height: 1.25; page-break-inside: avoid;
        border-top: 1.5pt solid #000; border-bottom: 1.5pt solid #000; }
th, td { padding: 3px 8px; vertical-align: top; text-align: left; }
th { border-bottom: 1pt solid #000; }
td { border-top: 0.5pt solid #bfbfbf; }
table.kunye { border: none; font-size: 12pt; } table.kunye td { border: none; padding: 4px 14px; }
table.kunye td:first-child { font-weight: bold; }
code { font: 10.5pt 'Courier New', monospace; }
pre { font: 9.5pt/1.3 'Courier New', monospace; margin: 4px 0 12px 18px; white-space: pre-wrap; }
blockquote { margin: 6px 36px 10px; }
blockquote.akis { margin: 6px 0 10px; font-size: 9.2pt; text-align: center; white-space: nowrap; }
figure { margin: 10px 0 14px; text-align: center; page-break-inside: avoid; }
figure img { max-width: 100%; max-height: 100mm; }
.yan-yana { display: flex; gap: 6mm; align-items: flex-end; justify-content: center; page-break-inside: avoid; }
.yan-yana figure { flex: 1; } .yan-yana img { max-height: 75mm; }
figcaption { font-size: 10pt; margin-top: 4px; line-height: 1.3; }
.formul { text-align: center; font-style: italic; margin: 8px 0; }
.sayfa-sonu { page-break-after: always; }
.yeni-sayfa { break-before: page; }
@page :first { @bottom-center { content: none; } }
.kapak { padding-top: 14mm; text-align: center; }
.kapak p { text-align: center; }
.kapak h1 { font-size: 22pt; line-height: 1.3; margin: 0; padding: 6mm 0 5mm; border-top: 2pt solid #000; }
.kapak h1 + p { font-size: 13pt; font-style: italic; padding-bottom: 6mm; border-bottom: 0.75pt solid #000; margin-bottom: 9mm; }
.kapak figure.sade { margin: 0 0 9mm; }
.kapak figure.sade img { width: 100%; max-height: none; border: 0.75pt solid #000; }
.kapak figure + p { font-size: 13pt; letter-spacing: 4px; margin-bottom: 5mm; }
.kapak table { margin: 0 auto; font-size: 11.5pt; } .kapak table.kunye td { padding: 3px 14px; }
a { color: #000; text-decoration: none; }
"""


def satir_ici(metin: str) -> str:
    cikti = []
    for parca in SATIR_ICI.split(metin):
        if not parca:
            continue
        if parca.startswith("**") and parca.endswith("**"):
            cikti.append(f"<b>{html.escape(parca[2:-2])}</b>")
        elif parca.startswith("`") and parca.endswith("`"):
            cikti.append(f"<code>{html.escape(parca[1:-1])}</code>")
        elif parca.startswith("$") and parca.endswith("$"):
            cikti.append(f"<i>{html.escape(_latex_sadelestir(parca[1:-1]))}</i>")
        elif parca.startswith("*") and parca.endswith("*"):
            cikti.append(f"<i>{html.escape(parca[1:-1])}</i>")
        elif parca.startswith("http"):
            cikti.append(f'<a href="{html.escape(parca)}">{html.escape(parca).replace("/", "/<wbr>")}</a>')
        else:
            cikti.append(html.escape(parca))
    return "".join(cikti)


def html_uret(md_yolu: Path) -> str:
    satirlar = md_yolu.read_text(encoding="utf-8").splitlines()
    g: list[str] = []
    sekil_no = 0
    i = 0
    while i < len(satirlar):
        s = satirlar[i].rstrip()
        k = s.strip()
        if not k or k.startswith(("<details", "</details", "<summary")):
            i += 1
            continue
        if k.startswith("```"):
            i += 1
            kod = []
            while i < len(satirlar) and not satirlar[i].strip().startswith("```"):
                kod.append(html.escape(satirlar[i].rstrip()))
                i += 1
            g.append("<pre>" + "\n".join(kod) + "</pre>")
            i += 1
            continue
        if k == "---":
            g.append('<div class="sayfa-sonu"></div>')
            i += 1
            continue
        if s.startswith("#"):
            seviye = len(s) - len(s.lstrip("#"))
            g.append(f"<h{min(seviye, 3)}>{satir_ici(s[seviye:].strip())}</h{min(seviye, 3)}>")
            i += 1
            continue
        yan_yana = re.findall(r"!\[(.*?)\]\((.*?)\)", k)
        if len(yan_yana) > 1:   # aynı satırdaki görseller yan yana dizilir
            g.append('<div class="yan-yana">')
            for aciklama, dosya in yan_yana:
                sekil_no += 1
                g.append(f'<figure><img src="{(md_yolu.parent / dosya).resolve().as_uri()}" alt="{html.escape(aciklama)}">'
                         f"<figcaption><b>Şekil {sekil_no}.</b> {html.escape(aciklama)}</figcaption></figure>")
            g.append("</div>")
            i += 1
            continue
        resim = re.match(r"!\[(.*?)\]\((.*?)\)", k)
        if resim:
            yol = (md_yolu.parent / resim.group(2)).resolve()
            if yol.exists() and not resim.group(1):   # açıklamasız görsel (kapak): numarasız
                g.append(f'<figure class="sade"><img src="{yol.as_uri()}" alt=""></figure>')
            elif yol.exists():
                sekil_no += 1
                g.append(f'<figure><img src="{yol.as_uri()}" alt="{html.escape(resim.group(1))}">'
                         f"<figcaption><b>Şekil {sekil_no}.</b> {html.escape(resim.group(1))}</figcaption></figure>")
            i += 1
            continue
        if k.startswith("|"):
            tablo = []
            while i < len(satirlar) and satirlar[i].lstrip().startswith("|"):
                hucreler = [c.strip() for c in satirlar[i].strip().strip("|").split("|")]
                if not (any(hucreler) and all(re.fullmatch(r":?-{2,}:?", c) for c in hucreler if c)):
                    tablo.append(hucreler)
                i += 1
            basliksiz = not any(tablo[0])
            if basliksiz:
                tablo = tablo[1:]
            g.append('<table class="kunye">' if basliksiz else "<table>")
            for r_i, r in enumerate(tablo):
                et = "th" if r_i == 0 and not basliksiz else "td"
                g.append("<tr>" + "".join(f"<{et}>{satir_ici(c)}</{et}>" for c in r) + "</tr>")
            g.append("</table>")
            continue
        if k.startswith(">"):
            tek_satir = "→" in k and len(k) < 130   # kısa akış şeması tek satırda kalır
            etiket = '<blockquote class="akis">' if tek_satir else "<blockquote>"
            g.append(f"{etiket}{satir_ici(k[1:].strip())}</blockquote>")
            i += 1
            continue
        liste = re.match(r"^(\s*)([-*]|\d+\.)\s+(.*)", s)
        if liste:
            etiket = "ol" if liste.group(2)[0].isdigit() else "ul"
            g.append(f"<{etiket}>")
            while i < len(satirlar):
                m = re.match(r"^(\s*)([-*]|\d+\.)\s+(.*)", satirlar[i].rstrip())
                if not m or (m.group(2)[0].isdigit()) != (etiket == "ol"):
                    break
                g.append(f"<li>{satir_ici(m.group(3))}</li>")
                i += 1
            g.append(f"</{etiket}>")
            continue
        parca = [k]
        i += 1
        while i < len(satirlar) and satirlar[i].strip() and not re.match(r"^\s*(#|\||>|[-*]\s|\d+\.\s|!\[|---|```)", satirlar[i]):
            parca.append(satirlar[i].strip())
            i += 1
        metin = " ".join(parca)
        if metin.startswith("$$") and metin.endswith("$$"):
            g.append(f'<p class="formul">{html.escape(_latex_sadelestir(metin.strip("$")))}</p>')
        else:
            g.append(f"<p>{satir_ici(metin)}</p>")
    ilk_ayrac = next((k for k, x in enumerate(satirlar) if x.strip() == "---"), None)
    kapak_var = ilk_ayrac is not None and sum(1 for x in satirlar[:ilk_ayrac] if x.strip()) <= 20
    if kapak_var:   # ilk sayfa sonundan önceki kısa bölüm kapaktır
        k = g.index('<div class="sayfa-sonu"></div>')
        g = ['<div class="kapak">'] + g[:k] + ["</div>"] + g[k:]
    # sayfa sonunu boş bir öğe yerine sonraki başlığa bağla: sayfa tam dolduğunda boş sayfa çıkmaz
    for n in range(len(g) - 1):
        if g[n] == '<div class="sayfa-sonu"></div>' and g[n + 1].startswith("<h"):
            g[n], g[n + 1] = "", g[n + 1].replace(">", ' class="yeni-sayfa">', 1)
    baslik = html.escape(md_yolu.stem.replace("_", " ").title())
    return (f'<!DOCTYPE html><html lang="tr"><head><meta charset="utf-8"><title>{baslik}</title>'
            f"<style>{CSS}</style></head><body>{''.join(g)}</body></html>")


def edge_bul() -> str:
    for aday in (r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
                 r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"):
        if Path(aday).exists():
            return aday
    for ad in ("msedge", "google-chrome", "chromium", "chrome"):
        if shutil.which(ad):
            return shutil.which(ad)
    raise SystemExit("PDF için Microsoft Edge veya Chrome gerekli.")


def donustur(md_yolu: Path) -> Path:
    html_yolu = md_yolu.with_suffix(".html")
    pdf_yolu = md_yolu.with_suffix(".pdf")
    html_yolu.write_text(html_uret(md_yolu), encoding="utf-8")
    # Edge açıksa komut hemen döner ve dosya sonradan yazılır; ayrı profil kullanılır ve yeni dosya beklenir
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as gecici:
        yeni = Path(gecici) / "cikti.pdf"
        subprocess.run([edge_bul(), "--headless", "--disable-gpu", "--no-pdf-header-footer",
                        f"--user-data-dir={Path(gecici) / 'profil'}", f"--print-to-pdf={yeni}",
                        html_yolu.resolve().as_uri()], check=True, timeout=120, capture_output=True)
        son = time.time() + 60
        while time.time() < son and not (yeni.exists() and yeni.read_bytes()[-1024:].rstrip().endswith(b"%%EOF")):
            time.sleep(0.5)
        html_yolu.unlink()
        if not yeni.exists():
            raise SystemExit("PDF üretilemedi: Edge çıktı dosyasını yazmadı.")
        shutil.copy(yeni, pdf_yolu)
    return pdf_yolu


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        print("Yazildi:", donustur(Path(arg)))
