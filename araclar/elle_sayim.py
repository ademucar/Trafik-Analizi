"""İP-4 Pilot test: elle (insan) sayım aracı.

Video oynatılır ve sayım çizgisi (sistemin kullandığı 30 m çizgisi) ekrana
çizilir. Sistemin tespit kutuları GÖSTERİLMEZ; böylece insan sayımı
sistemden bağımsız kalır (kör değerlendirme).

Tuşlar:
    g        : bir araç GELEN yönde (sol yol, kameraya yaklaşan) çizgiyi geçti
    d        : bir araç GİDEN yönde (sağ yol, uzaklaşan) çizgiyi geçti
    u        : son işaretlemeyi geri al
    boşluk   : duraklat / devam
    + / -    : oynatma hızını artır / azalt
    q / Esc  : kaydet ve çık (pencereyi X ile kapatmak da kaydeder)

Her işaretleme anında diske yazılır; araç yarıda kesilse bile sayım kaybolmaz.

Çıktılar (degerlendirme/ klasörü):
    elle_sayim_olaylari.csv : her tuş basımının zamanı
    gercek_sayim.csv        : 10 saniyelik bölümlere göre insan sayımı
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # proje kökü: akis paketi için
from akis.analizci import kalibrasyon_hazirla
from akis.ayarlar import PROJE_KOKU, VARSAYILAN_VIDEO
from akis.kamera import GoruntuSabitleyici
from akis.yol import cv2_yolu

KLASOR = PROJE_KOKU / "degerlendirme"


def kaydet(olaylar: list[tuple[float, str]], izlenen_sn: float, bolum_sn: float) -> int:
    """İşaretlemeleri ve tamamen izlenmiş bölümlerin sayımını yazar; bölüm sayısını döndürür."""
    KLASOR.mkdir(exist_ok=True)
    pd.DataFrame(olaylar, columns=["zaman_sn", "yon"]).to_csv(KLASOR / "elle_sayim_olaylari.csv", index=False,
                                                             encoding="utf-8-sig")
    satirlar = []
    n = int(np.floor(izlenen_sn / bolum_sn))  # yalnızca tamamen izlenen bölümler
    for i in range(n):
        bas, son = i * bolum_sn, (i + 1) * bolum_sn
        bu = [y for t, y in olaylar if bas <= t < son]
        satirlar.append({"bolum": i + 1, "baslangic_sn": bas, "bitis_sn": son,
                         "gelen": bu.count("gelen"), "giden": bu.count("giden")})
    pd.DataFrame(satirlar, columns=["bolum", "baslangic_sn", "bitis_sn", "gelen", "giden"]).to_csv(
        KLASOR / "gercek_sayim.csv", index=False, encoding="utf-8-sig")
    return n


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("video", nargs="?", default=str(VARSAYILAN_VIDEO))
    p.add_argument("--bolum", type=float, default=10.0, help="bölüm uzunluğu (sn)")
    p.add_argument("--sayim-mesafesi", type=float, default=None, help="varsayılan: kalibrasyonun seçtiği mesafe")
    a = p.parse_args()

    video_yolu = Path(a.video)
    kal, referans = kalibrasyon_hazirla(video_yolu)
    sabitleyici = GoruntuSabitleyici(referans)
    if kal.olcum_araligi and a.sayim_mesafesi is None:
        a.sayim_mesafesi = kal.olcum_araligi["sayim_mesafesi"]
    a.sayim_mesafesi = a.sayim_mesafesi or 30.0
    cizgiler = [np.array([kal.goruntu_noktasi(a.sayim_mesafesi, 0, t),
                          kal.goruntu_noktasi(a.sayim_mesafesi, kal.serit_adedi(t) * kal.serit_genisligi, t)],
                         np.float32) for t in ("sol", "sag") if kal.serit_adedi(t) > 0]

    video = cv2.VideoCapture(cv2_yolu(video_yolu))
    fps = video.get(cv2.CAP_PROP_FPS) or 30.0
    olaylar: list[tuple[float, str]] = []
    hiz, duraklat, kare, zaman = 0.5, False, None, 0.0
    pencere = "AKIS - elle sayim (g: gelen, d: giden, u: geri al, bosluk: duraklat, q: kaydet)"
    cv2.namedWindow(pencere, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(pencere, 1280, 720)

    try:
        while True:
            if not duraklat or kare is None:
                ok, kare = video.read()
                if not ok:
                    break
                zaman = video.get(cv2.CAP_PROP_POS_FRAMES) / fps
                h_ters = np.linalg.inv(sabitleyici.hizala(kare).h)
            goster = kare.copy()
            for c in cizgiler:
                q = cv2.perspectiveTransform(c.reshape(-1, 1, 2), h_ters).reshape(-1, 2).astype(int)
                cv2.line(goster, tuple(q[0]), tuple(q[1]), (0, 0, 255), 4)
            bolum = int(zaman // a.bolum)
            bu = [y for t, y in olaylar if int(t // a.bolum) == bolum]
            bilgi = (f"t={zaman:6.1f}s  bolum {bolum + 1}  gelen {bu.count('gelen')}  giden {bu.count('giden')}  "
                     f"| toplam {len(olaylar)}  | hiz x{hiz:.2f}{'  [DURAKLATILDI]' if duraklat else ''}")
            cv2.rectangle(goster, (0, 0), (goster.shape[1], 60), (20, 20, 20), -1)
            cv2.putText(goster, bilgi, (20, 42), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 2)
            cv2.imshow(pencere, goster)

            tus = cv2.waitKey(max(int(1000 / fps / hiz), 1)) & 0xFF
            if tus in (ord("q"), 27) or cv2.getWindowProperty(pencere, cv2.WND_PROP_VISIBLE) < 1:
                break
            if tus == ord("g"):
                olaylar.append((zaman, "gelen"))
            elif tus == ord("d"):
                olaylar.append((zaman, "giden"))
            elif tus == ord("u") and olaylar:
                olaylar.pop()
            elif tus == ord(" "):
                duraklat = not duraklat
            elif tus in (ord("+"), ord("=")):
                hiz = min(hiz * 1.5, 2.0)
            elif tus == ord("-"):
                hiz = max(hiz / 1.5, 0.1)
            if tus in (ord("g"), ord("d"), ord("u")):
                kaydet(olaylar, zaman, a.bolum)
    except KeyboardInterrupt:
        pass
    finally:
        video.release()
        cv2.destroyAllWindows()
        n = kaydet(olaylar, zaman, a.bolum)
        print(f"{len(olaylar)} işaretleme, {n} tam bölüm kaydedildi → {KLASOR}")


if __name__ == "__main__":
    main()
