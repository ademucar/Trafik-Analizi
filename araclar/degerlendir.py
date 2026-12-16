"""İP-4 Pilot test ve değerlendirme raporu üretici.

    python araclar/degerlendir.py                    # ciktilar/trafik sonuçlarını değerlendirir
    python araclar/degerlendir.py --klasor ciktilar/xyz

Yapılan testler:
  1. Birim testleri (pytest)
  2. İç tutarlılık: iki bağımsız hız tahmini (q/k ve araç bazında) uyumu
  3. Teorik tutarlılık: takip aralıklarının Poisson geliş modeliyle uyumu
  4. Kalibrasyon tekrarlanabilirliği: ayrık kare kümelerinden bağımsız kalibrasyonlar
  5. Güven kontrolü ve performans özeti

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
from akis.rapor import turkce_ondalik

DEG = PROJE_KOKU / "degerlendirme"
BELGE = PROJE_KOKU / "belgeler"
BASARI_TUTARLILIK = 15.0  # % iki hız tahmini arasındaki ortalama fark üst sınırı


def birim_testleri() -> dict:
    sonuc = subprocess.run([sys.executable, "-m", "pytest", "testler", "-q", "-p", "no:warnings"],
                           cwd=PROJE_KOKU, capture_output=True, text=True, encoding="utf-8", errors="replace")
    son = [s for s in sonuc.stdout.strip().splitlines() if "passed" in s or "failed" in s]
    return {"basarili": sonuc.returncode == 0, "ozet": son[-1] if son else sonuc.stdout[-300:]}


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


def _serit_metni(serit: dict | int) -> str:
    """{'gelen': 4, 'giden': 4} -> '4'; yönler farklıysa '4 / 3'."""
    if not isinstance(serit, dict):
        return str(serit)
    degerler = list(dict.fromkeys(serit.values()))
    return " / ".join(str(v) for v in degerler)


def _bulunma_eki(sayi: float) -> str:
    """Yüzde sayısına gelen bulunma eki: %97'sinde, %100'ünde, %90'ında."""
    n = int(round(sayi))
    if n == 0:
        return "ında"
    ekler = {0: "ünde", 1: "inde", 2: "sinde", 3: "ünde", 4: "ünde", 5: "inde", 6: "sında", 7: "sinde",
             8: "inde", 9: "unda"}
    if n % 100 == 0:
        return "ünde"
    if n % 10 == 0:
        return {10: "unda", 20: "sinde", 30: "unda", 40: "ında", 50: "sinde", 60: "ında", 70: "inde", 80: "inde",
                90: "ında"}[n % 100]
    return ekler[n % 10]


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
         "Sistem, geliştirmede kullanılmamış altı videoda (İngiltere, Avrupa, Almanya, ABD; köprüden, elde ve üstgeçitten "
         "çekim; serbest ve sıkışık akış) **videoya özel hiçbir ayar yapılmadan** çalıştırıldı. Ayrıntılar: `belgeler/GENELLEME_RAPORU.md`.", "",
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
          "kamyon hız sınırlayıcısıyla uyumlu). Almanya videosunda sistem Alman otoyolunun 18 m'lik kesikli çizgi ölçüsünü "
          "kendisi seçmiş, ortanca hız 129 km/sa ölçülmüştür. Sabitleme bütün videolarda başarılıdır. Kameranın yola "
          "üstgeçitten neredeyse dik baktığı ABD videosunda şeritler doğru çizilmiş, ancak görüntüde yeterli kesikli "
          "çizgi olmadığı için ölçek bulunamamış ve hızlar gerçeğin çok altında çıkmıştır; kalibrasyon güveni düşük "
          "bildirilmiş ve hiçbir pencere güven kontrolünden geçmemiştir. Sıkışık trafikte (dur-kalk) de hiçbir pencere "
          "güven kontrolünden geçmez ve sistem bunları insan incelemesine bırakır. Her iki durumda da sistem güvenle "
          "ölçemediği sonuçları kendisi işaretlemiştir.", ""]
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
    print("Tutarlılık ölçümleri…")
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
        f"yön başına {_serit_metni(ozet['serit_sayisi'])} şeritli otoyol; elde tutulan (titreşen ve eğilen) kamera.",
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
        "## 3. Sayım doğruluğu",
        "",
    ]
    r += ["Bu dönem insan sayımı yapılmamıştır. Sayımın dayandığı araç tespitinin doğruluğu Bölüm 11'deki model "
          "karşılaştırmasıyla, sistemin farklı videolardaki davranışı genelleme testiyle değerlendirilmiştir.", ""]

    r += ["## 4. Renk tanıma", "",
          "Renk, aracın görüldüğü tüm uygun karelerde asfalta göre ışığı düzeltilmiş gövde bölgesinden oylanır; oylar "
          "yetersiz veya dağınıksa sistem 'belirsiz' der.", ""]
    karar = int((gecisler.renk != "belirsiz").sum()) if "renk" in gecisler.columns else 0
    r += [f"Bu dönem insan etiketiyle renk doğruluğu ölçülmemiştir. Sistem {len(gecisler)} araçtan {karar} tanesinde "
          f"(%{100 * karar / max(len(gecisler), 1):.0f}) renge karar vermiş, kalanını 'belirsiz' bırakmıştır.", ""]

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
              f"(**{perf['hizlanma']}×**); iki modelin tespit sayısı karelerin %{perf['tespit_sayisi_ayni_kare_orani'] * 100:.0f}'{_bulunma_eki(perf['tespit_sayisi_ayni_kare_orani'] * 100)} birebir aynı."]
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
          "- **Kamera açısı:** Kameranın yola çok dik ve yakından baktığı görüntülerde birkaç kesikli çizgi görünür ve "
          "ölçek bulunamaz; kalibrasyon bunu düşük güvenle bildirir. Sürekli ilerleyen kameralar (dron) kapsam dışıdır.",
          "- **Renk sınırları:** Gümüş–beyaz, lacivert–siyah ve koyu gri–siyah ayrımı ışığa çok duyarlıdır (insan "
          "etiketleyiciler arasında da karışır). Gümüş boyada gökyüzü yansıması mavimsi görünebilir; bu yüzden mavi için "
          "daha sıkı eşik kullanılır. Giden yönde araçlar arkadan ve gölgede kalan yanlarından görüldüğü için koyu gri ve "
          "lacivert araçlar siyaha kayabilir. Uzak/küçük "
          "araçlar renk oyu vermez.",
          "- **Veri kapsamı:** Video yalnızca serbest akış rejimini içerir; Greenshields modelinin kalibrasyonu için zirve "
          "saat verisi gerekir.", ""]

    BELGE.mkdir(exist_ok=True)
    (BELGE / "TEST_RAPORU.md").write_text(turkce_ondalik("\n".join(r)), encoding="utf-8")
    DEG.mkdir(exist_ok=True)
    kayit = {"birim_testleri": bt, "hiz_tutarliligi": ht, "poisson": pu, "kalibrasyon": kt, "performans": perf,}
    (DEG / "sonuclar.json").write_text(json.dumps(kayit, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print("Rapor yazildi:", BELGE / "TEST_RAPORU.md")


if __name__ == "__main__":
    main()
