"""Genelleme testi: sistem hiç görmediği videolarda ayarsız çalışıyor mu?

    python araclar/genelleme_testi.py                     # videolar/ klasöründeki tüm videolar
    python araclar/genelleme_testi.py --hizli             # yalnızca analiz (model karşılaştırması yok)
    python araclar/genelleme_testi.py --video videolar/avrupa_otoyol.mp4
    python araclar/genelleme_testi.py --yeniden-kalibre   # kayıtlı kalibrasyonları silip baştan bulur
    python araclar/genelleme_testi.py --sayim-uyumu yolov8s   # sayımları ikinci bir modelle de karşılaştırır

Her video için **aynı kod, aynı ayarlarla** çalışılır; videoya özel hiçbir değer
girilmez. Kalibrasyon (kaçış noktası, trafik yönü, şerit sayısı, ölçek, sayım
çizgisi) her videonun kendisinden bulunur.

Ölçülenler:
  1. Analiz: yön bazında sayım, ortanca hız, güvenilir pencere oranı, işlem hızı,
     kalibrasyonun kendi güven değerlendirmesi.
  2. Model karşılaştırması: YOLOv8 n / s / m modellerinin araç tespiti, en büyük
     model YOLOv8x (1280 piksel) referans alınarak her saniyeden bir karede
     ölçülür (kesinlik, duyarlılık, F1; IoU ≥ 0,5). Referans bir insan etiketi
     değildir; küçük modellerin büyük modele göre neyi kaçırdığını gösterir.
  3. Sayım uyumu (isteğe bağlı, --sayim-uyumu): tüm akış (takip + sayım) bir de
     daha büyük bir modelle çalıştırılır ve sayımlar karşılaştırılır. CPU'da uzun sürer.

Çıktılar: degerlendirme/genelleme/sonuclar.json ve belgeler/GENELLEME_RAPORU.md;
her videonun işaretli videosu ve tabloları ciktilar/<video adı>/ altında.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from datetime import date
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # proje kökü: akis paketi için
from akis.ayarlar import ARAC_SINIFLARI, CIKTI_KLASORU, PROJE_KOKU, AnalizAyarlari
from akis.rapor import turkce_ondalik
from akis.yol import cv2_yolu

VIDEO_KLASORU = PROJE_KOKU / "videolar"
MODEL_KLASORU = PROJE_KOKU / "modeller"
SONUC_KLASORU = PROJE_KOKU / "degerlendirme" / "genelleme"
RAPOR = PROJE_KOKU / "belgeler" / "GENELLEME_RAPORU.md"
SINIFLAR = list(ARAC_SINIFLARI)


def model_yukle(ad: str):
    """modeller/<ad>.pt yoksa Ultralytics resmi sürümünden indirilir."""
    from ultralytics import YOLO

    yol = MODEL_KLASORU / f"{ad}.pt"
    if yol.exists():
        return YOLO(str(yol))
    model = YOLO(f"{ad}.pt")  # çalışma klasörüne indirir
    indirilen = Path(f"{ad}.pt")
    if indirilen.exists():
        indirilen.replace(yol)
        model = YOLO(str(yol))
    return model


# ------------------------------------------------------------------ tespit
def _iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    x1 = np.maximum(a[:, None, 0], b[None, :, 0]); y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2]); y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    kesisim = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    alan = lambda k: (k[:, 2] - k[:, 0]) * (k[:, 3] - k[:, 1])  # noqa: E731
    return kesisim / (alan(a)[:, None] + alan(b)[None, :] - kesisim + 1e-9)


def eslestir(tahmin: np.ndarray, referans: np.ndarray, esik: float = 0.5) -> int:
    """Açgözlü IoU eşleştirmesi: doğru pozitif sayısı."""
    if not len(tahmin) or not len(referans):
        return 0
    iou = _iou(tahmin, referans)
    dp = 0
    while True:
        i, j = np.unravel_index(np.argmax(iou), iou.shape)
        if iou[i, j] < esik:
            return dp
        dp += 1
        iou[i, :] = -1
        iou[:, j] = -1


def ornek_kareler(video: Path, aralik_sn: float = 1.0) -> list[np.ndarray]:
    c = cv2.VideoCapture(cv2_yolu(video))
    fps = c.get(cv2.CAP_PROP_FPS) or 30.0
    toplam = int(c.get(cv2.CAP_PROP_FRAME_COUNT))
    kareler = []
    for no in np.arange(0, toplam, max(1, int(round(fps * aralik_sn)))):
        c.set(cv2.CAP_PROP_POS_FRAMES, int(no))
        ok, k = c.read()
        if ok:
            kareler.append(k)
    c.release()
    return kareler


def kutular(model, kare: np.ndarray, imgsz: int, conf: float) -> np.ndarray:
    r = model.predict(kare, imgsz=imgsz, conf=conf, classes=SINIFLAR, verbose=False)[0]
    return r.boxes.xyxy.cpu().numpy() if r.boxes is not None else np.zeros((0, 4))


def model_karsilastir(video: Path, modeller: dict, referans, imgsz: int, aralik_sn: float) -> dict:
    """Her model için referansa göre kesinlik / duyarlılık / F1 ve kare başına süre."""
    kareler = ornek_kareler(video, aralik_sn)
    w = kareler[0].shape[1]
    en_kucuk = 0.012 * w   # referansta bu genişlikten küçük kutular "önemsiz" sayılır
    ref_kutular = []
    for k in kareler:
        b = kutular(referans, k, 1280, 0.4)
        ref_kutular.append(b[(b[:, 2] - b[:, 0]) >= en_kucuk])
    sonuc = {"ornek_kare": len(kareler), "referans_arac": int(sum(len(b) for b in ref_kutular))}
    for ad, model in modeller.items():
        dp = tahmin_say = 0
        sure = 0.0
        for k, ref in zip(kareler, ref_kutular):
            t = time.perf_counter()
            b = kutular(model, k, imgsz, 0.3)
            sure += time.perf_counter() - t
            # referansta önemsiz sayılan küçük araçlara denk gelen tahminler yanlış sayılmaz
            b = b[(b[:, 2] - b[:, 0]) >= 0.8 * en_kucuk]
            tahmin_say += len(b)
            dp += eslestir(b, ref)
        kesinlik = dp / tahmin_say if tahmin_say else 0.0
        duyarlilik = dp / sonuc["referans_arac"] if sonuc["referans_arac"] else 0.0
        f1 = 2 * kesinlik * duyarlilik / (kesinlik + duyarlilik) if kesinlik + duyarlilik else 0.0
        sonuc[ad] = {"kesinlik": round(kesinlik, 3), "duyarlilik": round(duyarlilik, 3), "f1": round(f1, 3),
                     "ms_kare": round(1000 * sure / len(kareler), 1)}
    return sonuc


# ------------------------------------------------------------------ analiz
def analiz_et(video: Path, model_yolu: Path, klasor: Path, isaretli: bool = True) -> dict:
    from akis.analizci import VideoAnalizci

    ay = AnalizAyarlari(model_yolu=str(model_yolu), isaretli_video=isaretli)
    sonuc = VideoAnalizci(ay).calistir(video, klasor)
    o, g = sonuc.ozet, sonuc.gecisler
    kal = o["kalibrasyon"]
    hizlar = g.hiz.dropna()
    return {
        "arac": {y: int((g.yon == y).sum()) for y in ("gelen", "giden")},
        "toplam": int(len(g)),
        "ortanca_hiz": round(float(hizlar.median()), 1) if len(hizlar) else None,
        "hiz_olcum": int(len(hizlar)),
        "guvenilir_pencere_orani": o.get("guvenilir_pencere_orani"),
        "hizalama": o.get("hizalama_basarisi"),
        "islem_hizi_fps": o.get("islem_hizi_fps"),
        "goruntu_boyutu": o.get("goruntu_boyutu"),
        "sayim_mesafesi": o["ayarlar"]["sayim_mesafesi"],
        "kalibrasyon": {k: kal.get(k) for k in ("guven", "taraf_yon", "sol_serit_sayisi", "sag_serit_sayisi",
                                                  "kesikli_periyot_m", "boyuna_k", "sol_olcek", "olcum_araligi",
                                                  "notlar", "kaynak")},
    }


def video_bilgisi(video: Path) -> dict:
    c = cv2.VideoCapture(cv2_yolu(video))
    bilgi = {"genislik": int(c.get(3)), "yukseklik": int(c.get(4)), "fps": round(c.get(5), 2),
             "sure_sn": round(c.get(7) / (c.get(5) or 30), 1)}
    c.release()
    return bilgi


# ------------------------------------------------------------------ rapor
GUVEN_TR = {"yuksek": "yüksek", "orta": "orta", "dusuk": "düşük", None: "—"}


def _trafik_yonu(taraf_yon: dict | None) -> str:
    if not taraf_yon:
        return "—"
    return "soldan akan (İngiltere tipi)" if taraf_yon.get("sol") == "giden" else "sağdan akan"


def rapor_yaz(sonuclar: dict) -> str:
    satir = ["# AKIŞ: Genelleme Testi Raporu", "",
             f"*Oluşturulma: {date.today():%d.%m.%Y}. Komut: `python araclar/genelleme_testi.py`.*", "",
             "Sistem, geliştirilirken hiç kullanılmamış videolarda **videoya özel hiçbir ayar yapılmadan** "
             "çalıştırıldı. Kalibrasyon (kaçış noktası, trafik yönü, şerit sayısı, ölçek, sayım çizgisi) her "
             "videonun kendisinden bulundu.", "",
             "## 1. Videolar ve otomatik kalibrasyon", "",
             "| Video | Çözünürlük | Süre | Trafik yönü | Şerit (sol / sağ) | Kesikli çizgi | Kalibrasyon güveni |",
             "|---|---|---|---|---|---|---|"]
    for ad, s in sonuclar["videolar"].items():
        if "hata" in s:
            satir.append(f"| {ad} | — | — | — | — | — | hata: {s['hata']} |")
            continue
        b, k = s["bilgi"], s["analiz"]["kalibrasyon"]
        periyot = f"{k['kesikli_periyot_m']:g} m" if k.get("kesikli_periyot_m") else "bulunamadı"
        satir.append(f"| {ad} | {b['genislik']}×{b['yukseklik']} | {b['sure_sn']:.0f} sn | "
                     f"{_trafik_yonu(k.get('taraf_yon'))} | {k.get('sol_serit_sayisi', '—')} / {k.get('sag_serit_sayisi', '—')} | "
                     f"{periyot} | {GUVEN_TR.get(k.get('guven'), k.get('guven'))} |")
    satir += ["", "## 2. Analiz sonuçları (YOLOv8n, varsayılan ayarlar)", "",
              "| Video | Gelen | Giden | Ortanca hız (km/sa) | Güvenilir pencere | Sabitleme | Görüntü boyutu | İşlem hızı |",
              "|---|---|---|---|---|---|---|---|"]
    for ad, s in sonuclar["videolar"].items():
        if "hata" in s:
            continue
        a = s["analiz"]
        satir.append(f"| {ad} | {a['arac']['gelen']} | {a['arac']['giden']} | {a['ortanca_hiz'] or '—'} | "
                     f"%{100 * (a['guvenilir_pencere_orani'] or 0):.0f} | %{100 * (a['hizalama'] or 0):.0f} | "
                     f"{a['goruntu_boyutu']} | {a['islem_hizi_fps']} kare/sn |")
    modeller = sonuclar.get("modeller") or []
    if modeller:
        satir += ["", "## 3. Model karşılaştırması (referans: YOLOv8x, 1280 piksel)", "",
                  "Her videonun her saniyesinden bir karede, küçük modellerin bulduğu araç kutuları referans "
                  "modelin kutularıyla eşleştirildi (IoU ≥ 0,5). Referans insan etiketi değildir.", "",
                  "| Video | " + " | ".join(f"{m} F1" for m in modeller) + " | " + " | ".join(f"{m} ms/kare" for m in modeller) + " |",
                  "|---|" + "---|" * (2 * len(modeller))]
        toplam = {m: [] for m in modeller}
        for ad, s in sonuclar["videolar"].items():
            mk = s.get("model")
            if not mk:
                continue
            satir.append(f"| {ad} | " + " | ".join(f"{mk[m]['f1']:.2f}" for m in modeller) + " | "
                         + " | ".join(f"{mk[m]['ms_kare']:.0f}" for m in modeller) + " |")
            for m in modeller:
                toplam[m].append(mk[m])
        if all(toplam.values()):
            satir.append("| **Ortalama** | " + " | ".join(f"**{np.mean([x['f1'] for x in toplam[m]]):.2f}**" for m in modeller)
                         + " | " + " | ".join(f"{np.mean([x['ms_kare'] for x in toplam[m]]):.0f}" for m in modeller) + " |")
    sayim = {ad: s["sayim_uyumu"] for ad, s in sonuclar["videolar"].items() if s.get("sayim_uyumu")}
    if sayim:
        ikinci = next(iter(sayim.values())).get("model", "yolov8m")
        satir += ["", f"## 4. Sayım uyumu (YOLOv8n ile {ikinci} karşılaştırması)", "",
                  f"| Video | yolov8n: gelen / giden | {ikinci}: gelen / giden | Toplam fark |", "|---|---|---|---|"]
        for ad, u in sayim.items():
            satir.append(f"| {ad} | {u['n']['gelen']} / {u['n']['giden']} | {u['m']['gelen']} / {u['m']['giden']} | "
                         f"%{u['fark_yuzde']:.1f} |")
    satir += ["", "## 5. Kalibrasyon notları", ""]
    for ad, s in sonuclar["videolar"].items():
        if "hata" in s:
            continue
        satir.append(f"**{ad}**")
        satir += [f"- {n}" for n in (s["analiz"]["kalibrasyon"].get("notlar") or [])]
        satir.append("")
    # bölüm numaraları, atlanan bölümlerden sonra da ardışık kalsın
    no = iter(range(1, 20))
    satir = [re.sub(r"^## \d+\.", lambda _: f"## {next(no)}.", x) for x in satir]
    return "\n".join(satir) + "\n"


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(description="AKIŞ genelleme testi")
    p.add_argument("--video", action="append", help="test edilecek video (birden çok verilebilir)")
    p.add_argument("--hizli", action="store_true", help="model karşılaştırması ve sayım uyumu yapılmaz")
    p.add_argument("--modeller", nargs="+", default=["yolov8n", "yolov8s", "yolov8m"])
    p.add_argument("--referans", default="yolov8x")
    p.add_argument("--aralik", type=float, default=1.0, help="model karşılaştırmasında örnek kare aralığı (sn)")
    p.add_argument("--yeniden-kalibre", action="store_true")
    p.add_argument("--video-yok", action="store_true", help="işaretli video yazılmaz (daha hızlı)")
    p.add_argument("--sayim-uyumu", metavar="MODEL", help="tüm akışı bu modelle de çalıştırıp sayımları karşılaştırır")
    a = p.parse_args()

    videolar = [Path(v) for v in a.video] if a.video else sorted(VIDEO_KLASORU.glob("*.mp4"))
    if not videolar:
        print("videolar/ klasöründe video yok.")
        return 1
    SONUC_KLASORU.mkdir(parents=True, exist_ok=True)
    sonuc_yolu = SONUC_KLASORU / "sonuclar.json"
    sonuclar = json.loads(sonuc_yolu.read_text(encoding="utf-8")) if sonuc_yolu.exists() else {"videolar": {}}
    if not a.hizli:
        sonuclar["modeller"] = a.modeller

    from akis.genel_kalibrasyon import goruntu_boyutu_sec
    modeller = {} if a.hizli else {ad: model_yukle(ad) for ad in a.modeller}
    referans = None if a.hizli else model_yukle(a.referans)
    n_yolu = MODEL_KLASORU / "yolov8n.pt"

    for video in videolar:
        ad = video.stem
        print(f"\n=== {ad} ===", flush=True)
        if a.yeniden_kalibre:
            video.with_suffix(".kalibrasyon.json").unlink(missing_ok=True)
        onceki = sonuclar["videolar"].get(ad, {})
        # --hizli kipinde daha önce ölçülen model karşılaştırması korunur
        kayit = {"bilgi": video_bilgisi(video),
                 **({k: onceki[k] for k in ("model", "sayim_uyumu") if k in onceki} if a.hizli else {})}
        try:
            kayit["analiz"] = analiz_et(video, n_yolu, CIKTI_KLASORU / ad, isaretli=not a.video_yok)
            print(f"  sayım {kayit['analiz']['arac']}, ortanca hız {kayit['analiz']['ortanca_hiz']} km/sa, "
                  f"kalibrasyon güveni {kayit['analiz']['kalibrasyon']['guven']}", flush=True)
            if not a.hizli:
                imgsz = kayit["analiz"]["goruntu_boyutu"] or goruntu_boyutu_sec(video, modeller[a.modeller[0]])
                kayit["model"] = model_karsilastir(video, modeller, referans, imgsz, a.aralik)
                print("  model F1:", {m: kayit["model"][m]["f1"] for m in a.modeller}, flush=True)
            if a.sayim_uyumu:
                model_yukle(a.sayim_uyumu)
                m_analiz = analiz_et(video, MODEL_KLASORU / f"{a.sayim_uyumu}.pt",
                                     CIKTI_KLASORU / "kiyas" / f"{ad}_{a.sayim_uyumu}", isaretli=False)
                n_top, m_top = kayit["analiz"]["toplam"], m_analiz["toplam"]
                kayit["sayim_uyumu"] = {"model": a.sayim_uyumu, "n": kayit["analiz"]["arac"], "m": m_analiz["arac"],
                                        "fark_yuzde": round(100 * abs(n_top - m_top) / max(m_top, 1), 1)}
                print("  sayım uyumu:", kayit["sayim_uyumu"], flush=True)
        except Exception as hata:  # bir videodaki hata diğerlerini durdurmasın
            import traceback

            traceback.print_exc()
            kayit["hata"] = str(hata)
        sonuclar["videolar"][ad] = kayit
        sonuc_yolu.write_text(json.dumps(sonuclar, ensure_ascii=False, indent=2, default=str), encoding="utf-8")

    RAPOR.write_text(turkce_ondalik(rapor_yaz(sonuclar)), encoding="utf-8")
    print(f"\nRapor: {RAPOR}\nSonuçlar: {sonuc_yolu}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
