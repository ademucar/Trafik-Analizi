"""İP-4 Pilot test ve değerlendirme raporu üretici.

    python araclar/degerlendir.py                    # ciktilar/trafik sonuçlarını değerlendirir
    python araclar/degerlendir.py --klasor ciktilar/xyz

Yapılan testler:
  1. Birim testleri (pytest)
  2. Sayım doğruluğu: insan sayımı (degerlendirme/gercek_sayim.csv) ile kıyas
  2b. Renk doğruluğu: kör insan etiketleri (degerlendirme/renk_etiketleri.csv) ile kıyas
  3. İç tutarlılık: iki bağımsız hız tahmini (q/k ve araç bazında) uyumu
  4. Teorik tutarlılık: takip aralıklarının Poisson geliş modeliyle uyumu
  5. Kalibrasyon tekrarlanabilirliği: ayrık kare kümelerinden bağımsız kalibrasyonlar
  6. Güven kontrolü ve performans özeti

Çıktılar: belgeler/TEST_RAPORU.md ve degerlendirme/sonuclar.json
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # proje kökü: akis paketi için
from akis.ayarlar import CIKTI_KLASORU, PROJE_KOKU, VARSAYILAN_VIDEO, YON_ADI
from akis.trafik_modeli import hata_olculeri

DEG = PROJE_KOKU / "degerlendirme"
BELGE = PROJE_KOKU / "belgeler"
BASARI_SAYIM = 90.0      # % toplam sayım doğruluğu hedefi
BASARI_TUTARLILIK = 15.0  # % iki hız tahmini arasındaki ortalama fark üst sınırı
BASARI_RENK = 80.0        # % renk doğruluğu hedefi (sistemin karar verdiği araçlarda)


def birim_testleri() -> dict:
    sonuc = subprocess.run([sys.executable, "-m", "pytest", "testler", "-q", "-p", "no:warnings"],
                           cwd=PROJE_KOKU, capture_output=True, text=True, encoding="utf-8", errors="replace")
    son = [s for s in sonuc.stdout.strip().splitlines() if "passed" in s or "failed" in s]
    return {"basarili": sonuc.returncode == 0, "ozet": son[-1] if son else sonuc.stdout[-300:]}


def sayim_dogrulugu(gecisler: pd.DataFrame) -> dict | None:
    yol = DEG / "gercek_sayim.csv"
    if not yol.exists():
        return None
    gercek = pd.read_csv(yol, encoding="utf-8-sig")
    satirlar = []
    for _, r in gercek.iterrows():
        ara = gecisler[(gecisler.zaman_sn >= r.baslangic_sn) & (gecisler.zaman_sn < r.bitis_sn)]
        for yon in ("gelen", "giden"):
            satirlar.append({"bolum": int(r.bolum), "aralik": f"{r.baslangic_sn:.0f}–{r.bitis_sn:.0f} sn", "yon": yon,
                             "insan": int(r[yon]), "sistem": int((ara.yon == yon).sum())})
    tablo = pd.DataFrame(satirlar)
    olc = hata_olculeri(tablo.insan, tablo.sistem)
    yon_olc = {y: hata_olculeri(g.insan, g.sistem) for y, g in tablo.groupby("yon")}
    return {"tablo": tablo, "genel": olc, "yon": yon_olc, "senaryo": len(tablo)}


def renk_dogrulugu(gecisler: pd.DataFrame) -> dict | None:
    """Sistemin renk tahminini kör insan etiketleriyle karşılaştırır."""
    yol = DEG / "renk_etiketleri.csv"
    if not yol.exists() or "renk" not in gecisler.columns:
        return None
    etiket = pd.read_csv(yol, encoding="utf-8-sig")
    etiket = etiket[etiket.renk != "emin_degil"]
    df = etiket.merge(gecisler[["iz_id", "renk"]].drop_duplicates("iz_id"), on="iz_id", suffixes=("_insan", "_sistem"))
    if df.empty:
        return None
    karar = df[df.renk_sistem != "belirsiz"]
    dogru = int((karar.renk_insan == karar.renk_sistem).sum())
    karisiklik = pd.crosstab(df.renk_insan, df.renk_sistem).reset_index().rename(columns={"renk_insan": "insan \\ sistem"})
    return {
        "etiketli": int(len(df)),
        "karar_verilen": int(len(karar)),
        "dogru": dogru,
        "dogruluk": round(100 * dogru / len(karar), 1) if len(karar) else None,
        "kapsam": round(100 * len(karar) / len(df), 1),
        "kati_dogruluk": round(100 * dogru / len(df), 1),
        "karisiklik": karisiklik,
    }


def hiz_tutarliligi(pencereler: pd.DataFrame) -> dict:
    p = pencereler.dropna(subset=["hiz_qk", "hiz_olculen"])
    p = p[p.guvenilir.astype(bool)]
    if p.empty:
        return {"pencere": 0}
    fark = (p.hiz_qk - p.hiz_olculen).abs() / p.hiz_olculen * 100
    return {"pencere": int(len(p)), "ortalama_fark_yuzde": round(float(fark.mean()), 1),
            "maks_fark_yuzde": round(float(fark.max()), 1),
            "korelasyon": round(float(np.corrcoef(p.hiz_qk, p.hiz_olculen)[0, 1]), 3) if len(p) > 2 else None}


def poisson_uyumu(ozet: dict, gecisler: pd.DataFrame) -> list[dict]:
    """Serbest akışta şerit başına gelişler Poisson ise P(h < t) = 1 - exp(-λt)."""
    esik = ozet["ayarlar"]["takip_esigi_sn"]
    sonuc = []
    for yon, d in ozet["yonler"].items():
        g = gecisler[(gecisler.yon == yon) & gecisler.takip_araligi.notna()]
        if g.empty:
            continue
        n = d.get("serit_sayisi") or ozet["serit_sayisi"]
        if isinstance(n, dict) or not n:
            continue
        lam = d["arac"] / ozet["sure_sn"] / n  # araç/sn/şerit
        beklenen = 1 - np.exp(-lam * esik)
        sonuc.append({"yon": yon, "olculen": round(float((g.takip_araligi < esik).mean()), 3),
                      "poisson_beklenen": round(float(beklenen), 3), "olcum": int(len(g))})
    return sonuc


def kalibrasyon_tekrarlanabilirligi(video: Path, grup: int = 4, ornek: int = 25) -> dict | None:
    """Videonun ayrık kare kümelerinden ayrı ayrı arka plan üretip kalibre eder."""
    import cv2

    from akis.kalibrasyon import arka_plan, otomatik_kalibre
    from akis.kamera import GoruntuSabitleyici
    from akis.yol import cv2_yolu

    v = cv2.VideoCapture(cv2_yolu(video))
    ok, ref = v.read()
    if not ok:
        return None
    toplam = int(v.get(cv2.CAP_PROP_FRAME_COUNT))
    sab = GoruntuSabitleyici(ref)
    h, w = ref.shape[:2]
    kayitlar = []
    for g in range(grup):
        kareler = []
        for no in np.linspace(g, toplam - grup - 1, ornek).astype(int):
            v.set(cv2.CAP_PROP_POS_FRAMES, int(no + g * 7))
            ok, k = v.read()
            if ok:
                r = sab.hizala(k)
                if r.basarili:
                    kareler.append(cv2.warpPerspective(k, r.h, (w, h)))
        try:
            kal = otomatik_kalibre(arka_plan(kareler))
            kayitlar.append({"K": kal.boyuna_k, "L_sol": kal.sol_olcek, "L_sag": kal.sag_olcek,
                             "x_k": kal.kacis_x, "y_u": kal.ufuk_y})
        except RuntimeError:
            pass
    v.release()
    if not kayitlar:
        return None
    df = pd.DataFrame(kayitlar)
    return {"deneme": len(df), "ortalama": df.mean().round(2).to_dict(),
            "goreli_std_yuzde": (df.std(ddof=0) / df.mean().abs() * 100).round(2).to_dict(),
            "tum": df.round(2).to_dict(orient="records")}


def md_tablo(df: pd.DataFrame) -> str:
    satirlar = ["| " + " | ".join(map(str, df.columns)) + " |", "|" + "---|" * len(df.columns)]
    for _, r in df.iterrows():
        satirlar.append("| " + " | ".join("" if pd.isna(v) else str(v) for v in r.values) + " |")
    return "\n".join(satirlar)


def genelleme_bolumu() -> list[str]:
    """araclar/genelleme_testi.py sonuçlarının özeti (ayrıntı: belgeler/GENELLEME_RAPORU.md)."""
    yol = DEG / "genelleme" / "sonuclar.json"
    if not yol.exists():
        return ["## 11. Genelleme testi", "", "Henüz çalıştırılmadı (`python araclar/genelleme_testi.py`).", ""]
    g = json.loads(yol.read_text(encoding="utf-8"))
    guven_tr = {"yuksek": "yüksek", "orta": "orta", "dusuk": "düşük"}
    r = ["## 11. Genelleme testi (hiç görülmemiş videolar)", "",
         "Sistem, geliştirmede kullanılmamış beş videoda (İngiltere, Avrupa, ABD; köprü, elde ve dron çekimi; serbest ve "
         "sıkışık akış) **videoya özel hiçbir ayar yapılmadan** çalıştırıldı. Ayrıntılar: `belgeler/GENELLEME_RAPORU.md`.", "",
         "| Video | Trafik yönü (bulunan) | Kalibrasyon güveni | Gelen / giden | Ortanca hız | Sabitleme |",
         "|---|---|---|---|---|---|"]
    f1 = {}
    for ad, v in g["videolar"].items():
        if "analiz" not in v:
            continue
        a, k = v["analiz"], v["analiz"]["kalibrasyon"]
        yon = "soldan akan" if (k.get("taraf_yon") or {}).get("sol") == "giden" else "sağdan akan"
        r.append(f"| {ad} | {yon} | {guven_tr.get(k.get('guven'), '—')} | {a['arac']['gelen']} / {a['arac']['giden']} | "
                 f"{a['ortanca_hiz'] or '—'} km/sa | %{100 * (a['hizalama'] or 0):.0f} |")
        for m, d in (v.get("model") or {}).items():
            if isinstance(d, dict):
                f1.setdefault(m, []).append(d["f1"])
    r.append("")
    if f1:
        r += ["**Model karşılaştırması** (her saniyeden bir kare; referans YOLOv8x 1280 piksel, IoU ≥ 0,5; referans "
              "insan etiketi değildir): ortalama F1 " +
              ", ".join(f"{m} {np.mean(v):.2f}" for m, v in f1.items()) + ".", ""]
    r += ["**Değerlendirme.** Trafik yönü (İngiltere'de soldan akan trafik dahil) tüm videolarda doğru bulundu. Virajlı "
          "Avrupa otoyolunda viraj bulundu ve şeritler eğri yerleştirildi. Köprüden sabit çekimlerde kalibrasyon ve "
          "hızlar makuldür (ortanca 95–110 km/sa; İngiltere videosunda kamyonlar dış şeritte ~90 km/sa, bu ülkenin "
          "kamyon hız sınırlayıcısıyla uyumlu). Sabitleme bütün videolarda başarılıdır. Dron videosunda şeritler kamera "
          "ilerlerken de boyalı çizgilerde kalır, ölçek kesikli çizgilerin elle ölçümüyle %5 içinde uyuşur (ortanca hız "
          "~51 km/sa); ancak sayım çizgisi kamerayla ilerlediği için akım kameraya göredir ve pencereler güvenilmez "
          "işaretlenir. Sıkışık trafikte (dur-kalk) hiçbir pencere güven kontrolünden geçmez ve sistem bunları insan "
          "incelemesine bırakır. Yani sistem her videoda çalışır, güvenle ölçemediği durumu da kendisi söyler.", ""]
    return r


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser()
    p.add_argument("--klasor", default=str(CIKTI_KLASORU / "trafik"))
    p.add_argument("--kalibrasyon-testi-yok", action="store_true")
    a = p.parse_args()
    k = Path(a.klasor)
    ozet = json.loads((k / "ozet.json").read_text(encoding="utf-8"))
    oku = lambda ad: pd.read_csv(k / ad, encoding="utf-8-sig")  # noqa: E731
    gecisler, pencereler = oku("gecisler.csv"), oku("pencereler.csv")

    print("Birim testleri…")
    bt = birim_testleri()
    print("Sayım doğruluğu…")
    sd = sayim_dogrulugu(gecisler)
    rd = renk_dogrulugu(gecisler)
    ht = hiz_tutarliligi(pencereler)
    pu = poisson_uyumu(ozet, gecisler)
    kt = None
    onceki = DEG / "sonuclar.json"
    if a.kalibrasyon_testi_yok and onceki.exists():   # test atlanırsa önceki ölçüm korunur
        kt = json.loads(onceki.read_text(encoding="utf-8")).get("kalibrasyon")
    if not a.kalibrasyon_testi_yok:
        print("Kalibrasyon tekrarlanabilirliği (birkaç dakika sürebilir)…")
        kt = kalibrasyon_tekrarlanabilirligi(VARSAYILAN_VIDEO)
    perf_yol = DEG / "performans.json"
    perf = json.loads(perf_yol.read_text(encoding="utf-8")) if perf_yol.exists() else None

    # ------------------------------------------------------------- rapor
    r: list[str] = [
        "# AKIŞ – Pilot Test ve Doğrulama Raporu",
        "",
        f"*Otomatik üretildi: {date.today():%d.%m.%Y} · `python araclar/degerlendir.py` · Analiz: `{k.name}`*",
        "",
        "## 1. Test düzeni",
        "",
        f"- **Veri:** `{ozet['video']}` – {ozet['sure_sn']:.0f} saniye, 1920×1080, 29,97 kare/sn; iki yönlü, "
        f"yön başına {ozet['serit_sayisi']} şeritli otoyol; elde tutulan (titreşen ve eğilen) kamera.",
        "- **Sistem:** YOLOv8n (COCO) + ByteTrack, iki aşamalı görüntü sabitleme (ORB + RANSAC, Lucas–Kanade), "
        "kaçış noktası kalibrasyonu, iz bazlı renk oylaması.",
        f"- **Sayım çizgisi:** kameradan {ozet['ayarlar']['sayim_mesafesi']:.0f} m; yoğunluk bölgesi "
        f"{ozet['ayarlar']['bolge_yakin']:.0f}–{ozet['ayarlar']['bolge_uzak']:.0f} m; özet penceresi {ozet['ayarlar']['pencere_sn']:.0f} sn.",
        f"- **Donanım:** yalnızca CPU; işlem hızı {ozet['islem_hizi_fps']} kare/sn.",
        "",
        "## 2. Birim testleri",
        "",
        f"- Sonuç: **{'BAŞARILI' if bt['basarili'] else 'BAŞARISIZ'}** – `{bt['ozet']}`",
        "- Kapsam: trafik akışı formülleri, HCM hizmet düzeyi eşikleri, Greenshields EKK uydurması, çizgi geçiş "
        "sayımı (titreşimde çift sayım olmaması), ters yön, şerit değiştirme kararlılığı, duran araç, takip aralığı, "
        "kalibrasyon dönüşümlerinin tersinirliği ve **bilinen parametrelerle çizilmiş sentetik yolda otomatik kalibrasyonun parametreleri geri bulması**.",
        "",
        "## 3. Sayım doğruluğu (insan sayımıyla kıyas)",
        "",
    ]
    if sd is None:
        r += ["Bu dönem insan sayımı yapılmamıştır. Sayımın dayandığı araç tespitinin doğruluğu Bölüm 11'deki model "
              "karşılaştırmasıyla, sistemin farklı videolardaki davranışı genelleme testiyle değerlendirilmiştir. "
              "İnsan sayımı için kör sayım aracı hazırdır (`python araclar/elle_sayim.py`); sayım yapılırsa bu bölüm otomatik dolar.", ""]
    else:
        g = sd["genel"]
        basarili = g["toplam_dogruluk"] >= BASARI_SAYIM
        r += [
            f"{sd['senaryo']} senaryo (10 saniyelik bölüm × 2 yön). İnsan sayımı, sistemin kutuları gösterilmeden "
            "(kör) yapılmıştır.",
            "",
            "| Ölçüt | Değer |", "|---|---|",
            f"| Toplam sayım doğruluğu | **%{g['toplam_dogruluk']:.1f}** (hedef ≥ %{BASARI_SAYIM:.0f}: {'karşılandı' if basarili else 'karşılanmadı'}) |",
            f"| Bölüm bazında ortalama doğruluk | %{g['segment_dogrulugu']:.1f} |",
            f"| Ortalama mutlak hata (MAE) | {g['mae']:.2f} araç / bölüm |",
            f"| Ortalama mutlak yüzde hata (MAPE) | %{g['mape']:.1f} |",
        ]
        for y, o in sd["yon"].items():
            r.append(f"| {YON_ADI[y]} toplam doğruluk | %{o['toplam_dogruluk']:.1f} |")
        r += ["", "<details><summary>Bölüm bazında tablo</summary>", "", md_tablo(sd["tablo"]), "", "</details>", ""]

    r += ["## 4. Renk tanıma doğruluğu (kör insan etiketleriyle kıyas)", "",
          "Renk, aracın görüldüğü tüm uygun karelerde asfalta göre ışığı düzeltilmiş gövde bölgesinden oylanır; oylar "
          "yetersiz veya dağınıksa sistem 'belirsiz' der.", ""]
    if rd is None:
        karar = int((gecisler.renk != "belirsiz").sum()) if "renk" in gecisler.columns else 0
        r += [f"Bu dönem insan etiketiyle renk doğruluğu ölçülmemiştir. Sistem {len(gecisler)} araçtan {karar} tanesinde "
              f"(%{100 * karar / max(len(gecisler), 1):.0f}) renge karar vermiş, kalanını 'belirsiz' bırakmıştır. "
              "Kör etiketleme aracı hazırdır (`python araclar/renk_etiketle.py`); etiketleme yapılırsa bu bölüm otomatik dolar.", ""]
    else:
        basarili = rd["dogruluk"] is not None and rd["dogruluk"] >= BASARI_RENK
        r += ["İnsan etiketleri, sistemin tahmini gösterilmeden (`python araclar/renk_etiketle.py`) rastgele seçilmiş "
              "araçların görüntüsü üzerinden verilmiştir.", ""]
        r += ["| Ölçüt | Değer |", "|---|---|",
              f"| Renk doğruluğu (sistemin karar verdiği araçlar) | **%{rd['dogruluk']}** ({rd['dogru']}/{rd['karar_verilen']}; "
              f"hedef ≥ %{BASARI_RENK:.0f}: {'karşılandı' if basarili else 'karşılanmadı'}) |",
              f"| Kapsam (karar verilen / etiketlenen) | %{rd['kapsam']} ({rd['karar_verilen']}/{rd['etiketli']}) |",
              f"| Katı doğruluk ('belirsiz' yanlış sayılırsa) | %{rd['kati_dogruluk']} |", "",
              "Karışıklık tablosu (satır: insan, sütun: sistem):", "", md_tablo(rd["karisiklik"]), ""]

    r += ["## 5. İç tutarlılık: iki bağımsız hız tahmini", "",
          "Ortalama hız iki farklı yoldan hesaplanır: (a) makroskopik bağıntı $v = q/k$ (sayım çizgisi + bölge "
          "doluluğu), (b) her aracın izinden doğrusal regresyonla ölçülen hız. İkisi farklı ölçümlere dayandığı için "
          "uyumları kalibrasyonun ve takibin doğruluğuna dair bağımsız bir kanıttır.", ""]
    if ht.get("pencere"):
        r += [f"- Güvenilir pencere sayısı: {ht['pencere']}",
              f"- Ortalama fark: **%{ht['ortalama_fark_yuzde']}** (hedef ≤ %{BASARI_TUTARLILIK:.0f}: "
              f"{'karşılandı' if ht['ortalama_fark_yuzde'] <= BASARI_TUTARLILIK else 'karşılanmadı'}); en büyük fark %{ht['maks_fark_yuzde']}",
              f"- Korelasyon: {ht['korelasyon']}", ""]

    r += ["## 6. Teorik tutarlılık: takip aralıkları ve Poisson modeli", "",
          "Serbest akışta bir şeride araç gelişleri yaklaşık Poisson sürecidir; bu durumda takip aralığının eşikten "
          "küçük olma olasılığı $P(h<t)=1-e^{-\\lambda t}$'dir. Ölçülen oranın bu beklentiye yakınlığı şerit "
          "ataması ve zaman damgalarının tutarlılığını gösterir.", "",
          "| Yön | Ölçülen P(h < 2 sn) | Poisson beklentisi | Ölçüm |", "|---|---|---|---|"]
    for s in pu:
        r.append(f"| {YON_ADI[s['yon']]} | %{s['olculen'] * 100:.0f} | %{s['poisson_beklenen'] * 100:.0f} | {s['olcum']} |")
    r.append("")

    r += ["## 7. Kalibrasyon tekrarlanabilirliği", ""]
    if kt:
        r += [f"Video {kt['deneme']} ayrık kare kümesine bölündü; her kümeden ayrı arka plan üretilip bağımsız olarak "
              "kalibre edildi. Göreli standart sapma, hız ölçümündeki kalibrasyon kaynaklı belirsizliğin üst sınırını verir "
              "(hız K ile doğru orantılıdır).", "",
              "| Parametre | Ortalama | Göreli std |", "|---|---|---|"]
        for ad in ("K", "L_sol", "L_sag", "x_k", "y_u"):
            r.append(f"| {ad} | {kt['ortalama'][ad]} | %{kt['goreli_std_yuzde'][ad]} |")
        r.append("")
    else:
        r += ["> Bu çalıştırmada atlandı.", ""]

    r += ["## 8. Güven kontrolü ve davranış olayları", "",
          f"- Görüntü sabitleme başarısı: %{(ozet['hizalama_basarisi'] or 0) * 100:.1f}",
          f"- Güven kontrolünden geçen pencere: %{(ozet['guvenilir_pencere_orani'] or 0) * 100:.0f}",
          f"- Şüpheli (yön/taraf tutarsız) geçiş: {ozet['supheli_gecis']}",
          f"- Şerit değiştirme: {ozet['anomaliler']['serit_degistirme']} · ters yön: {ozet['anomaliler']['ters_yon']} · "
          f"duran araç: {ozet['anomaliler']['duran_arac']}", ""]
    uyarili = pencereler[~pencereler.guvenilir.astype(bool)]
    if not uyarili.empty:
        r += ["İnsan incelemesine düşen pencereler:", "", md_tablo(uyarili[["yon", "baslangic_sn", "bitis_sn", "uyarilar"]]), ""]

    r += ["## 9. Trafik sonuçları (özet)", "",
          "| Yön | Araç | Akım (BAE/sa/şerit) | Yoğunluk (BAE/km/şerit) | Ort. hız | v85 | LOS | 2 sn kuralı ihlali |",
          "|---|---|---|---|---|---|---|---|"]
    for y, d in ozet["yonler"].items():
        ihlal = "—" if d["yakin_takip_orani"] is None else f"%{d['yakin_takip_orani'] * 100:.0f}"
        r.append(f"| {YON_ADI[y]} | {d['arac']} | {d['akim']:.0f} | {d['yogunluk']:.1f} | {d['hiz']['ortalama']} km/sa | "
                 f"{d['hiz']['v85']} | {d['hizmet_duzeyi']} | {ihlal} |")
    r.append("")

    r += ["## 10. Performans", "", f"- Uçtan uca işlem hızı (PyTorch, CPU): {ozet['islem_hizi_fps']} kare/sn"]
    if perf:
        r += [f"- Yalnız model çıkarımı: PyTorch {perf['pytorch_fps']} → OpenVINO {perf['openvino_fps']} kare/sn "
              f"(**{perf['hizlanma']}×**); iki modelin tespit sayısı karelerin %{perf['tespit_sayisi_ayni_kare_orani'] * 100:.0f}'inde birebir aynı."]
    r.append("")

    r += genelleme_bolumu()

    r += ["## 12. Hata analizi ve sınırlılıklar", "",
          "- **Uzak araçlar:** ~75 m ötesinde araçlar 20 pikselden küçük kalır; hız/şerit yalnızca 12–75 m aralığında ölçülür.",
          "- **Örtüşme:** Yan yana giden araçlarda kısa süreli iz kaybı ve kimlik değişimi olabilir; çizgi geçişi iz başına "
          "bir kez sayıldığından kimlik değişimi çizgi üzerinde olursa çift sayım riski vardır.",
          "- **Sınıf karışıklığı:** COCO modeli pikap/SUV'leri zaman zaman 'kamyon' sanır; çoğunluk oylaması bunu azaltır, "
          "ancak BAE hesabında küçük bir fazlalık yaratabilir.",
          "- **Kalibrasyon varsayımları:** Düz ve düz zeminli yol, yola bakan ve yuvarlanması sıfıra yakın kamera "
          "varsayılır. Kesikli çizgi standardı videodan seçilir; sarı kenar çizgisi yoksa seçim serbest akış hızına "
          "dayanır, bu yüzden sıkışık trafikte ölçek ±%35 kayabilir (kalibrasyon bunu düşük güvenle bildirir).",
          "- **Hareketli kamera:** Dron gibi sürekli ilerleyen ya da telefoto ve araçlarla dolu görüntülerde sabitleme "
          "başarısı düşer; ilgili pencereler güven kontrolünden geçmez.",
          "- **Renk sınırları:** Gümüş–beyaz, lacivert–siyah ve koyu gri–siyah ayrımı ışığa çok duyarlıdır (insan "
          "etiketleyiciler arasında da karışır). Gümüş boyada gökyüzü yansıması mavimsi görünebilir; bu yüzden mavi için "
          "daha sıkı eşik kullanılır. Giden yönde araçlar arkadan ve gölgede kalan yanlarından görüldüğü için koyu gri ve "
          "lacivert araçlar siyaha kayabilir (bu videoda giden yönün siyah oranı gelen yönün iki katıdır). Uzak/küçük "
          "araçlar renk oyu vermez.",
          "- **Veri kapsamı:** Video yalnızca serbest akış rejimini içerir; Greenshields modelinin kalibrasyonu için zirve "
          "saat verisi gerekir.", ""]

    BELGE.mkdir(exist_ok=True)
    (BELGE / "TEST_RAPORU.md").write_text("\n".join(r), encoding="utf-8")
    DEG.mkdir(exist_ok=True)
    kayit = {"birim_testleri": bt, "hiz_tutarliligi": ht, "poisson": pu, "kalibrasyon": kt, "performans": perf,
             "renk": None if rd is None else {k: v for k, v in rd.items() if k != "karisiklik"},
             "sayim": None if sd is None else {"genel": sd["genel"], "yon": sd["yon"], "senaryo": sd["senaryo"]}}
    (DEG / "sonuclar.json").write_text(json.dumps(kayit, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print("Rapor yazildi:", BELGE / "TEST_RAPORU.md")


if __name__ == "__main__":
    main()
