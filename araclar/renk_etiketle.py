"""Renk tanıma doğruluğu için kör (insan) renk etiketleme aracı.

Analizde sayılan araçlardan rastgele (sabit tohumlu) bir örneklem seçilir ve
her aracın en net görüntüsü sırayla gösterilir. Sistemin tahmini
GÖSTERİLMEZ; böylece etiketler sistemden bağımsız kalır (kör değerlendirme).

Tuşlar:
    1 beyaz   2 gri/gümüş   3 siyah   4 kırmızı   5 mavi
    6 yeşil   7 sarı        8 turuncu 9 kahverengi/bej
    0         : emin değilim (bu araç değerlendirmeye katılmaz)
    u         : önceki araca dön
    q / Esc   : çık (pencereyi X ile kapatmak da olur)

Her tuş basımında degerlendirme/renk_etiketleri.csv dosyasına yazılır; yarıda
bırakılsa bile etiketler kaybolmaz ve araç kalınan yerden devam eder.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # proje kökü: akis paketi için
from akis.ayarlar import CIKTI_KLASORU, PROJE_KOKU
from akis.renk import RENK_ADI

KLASOR = PROJE_KOKU / "degerlendirme"
DOSYA = KLASOR / "renk_etiketleri.csv"
TUSLAR = {ord(str(i + 1)): r for i, r in enumerate(
    ("beyaz", "gri", "siyah", "kirmizi", "mavi", "yesil", "sari", "turuncu", "kahverengi"))}
TUSLAR[ord("0")] = "emin_degil"


def ascii_ad(renk: str) -> str:
    return (RENK_ADI.get(renk, renk).replace("ı", "i").replace("ü", "u").replace("ş", "s")
            .replace("ğ", "g").replace("ö", "o").replace("ç", "c").replace("Ç", "C").replace("Ş", "S"))


def ornek_sec(analiz: Path, adet: int, tohum: int) -> list[int]:
    gecis = pd.read_csv(analiz / "gecisler.csv", encoding="utf-8-sig")
    var = [int(i) for i in gecis.iz_id if (analiz / "araclar" / f"{int(i)}.jpg").exists()]
    rng = np.random.default_rng(tohum)
    return [int(i) for i in rng.choice(var, size=min(adet, len(var)), replace=False)]


def kaydet(etiketler: dict[int, str]) -> None:
    KLASOR.mkdir(exist_ok=True)
    pd.DataFrame(sorted(etiketler.items()), columns=["iz_id", "renk"]).to_csv(DOSYA, index=False, encoding="utf-8-sig")


def ekran(kesit: np.ndarray, sira: int, toplam: int) -> np.ndarray:
    o = 420 / kesit.shape[0]
    buyuk = cv2.resize(kesit, None, fx=o, fy=o, interpolation=cv2.INTER_CUBIC)
    tuval = np.full((420 + 150, max(buyuk.shape[1], 900), 3), 255, np.uint8)
    tuval[:420, :buyuk.shape[1]] = buyuk
    satirlar = [f"Arac {sira + 1} / {toplam}   (u: geri, q: cik)",
                "  ".join(f"{i + 1}:{ascii_ad(r)}" for i, r in enumerate(list(TUSLAR.values())[:5])),
                "  ".join(f"{i + 6}:{ascii_ad(r)}" for i, r in enumerate(list(TUSLAR.values())[5:9]))
                + "   0: emin degilim"]
    for i, s in enumerate(satirlar):
        cv2.putText(tuval, s, (12, 455 + 40 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (20, 20, 20), 2, cv2.LINE_AA)
    return tuval


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--analiz", default=str(CIKTI_KLASORU / "trafik"), help="analiz çıktı klasörü")
    p.add_argument("--adet", type=int, default=80)
    p.add_argument("--tohum", type=int, default=42)
    a = p.parse_args()

    analiz = Path(a.analiz)
    secilen = ornek_sec(analiz, a.adet, a.tohum)
    etiketler: dict[int, str] = {}
    if DOSYA.exists():
        onceki = pd.read_csv(DOSYA, encoding="utf-8-sig")
        etiketler = {int(i): r for i, r in zip(onceki.iz_id, onceki.renk) if int(i) in secilen}
    sira = next((i for i, iz in enumerate(secilen) if iz not in etiketler), len(secilen))

    pencere = "AKIS - kor renk etiketleme"
    cv2.namedWindow(pencere, cv2.WINDOW_AUTOSIZE)
    try:
        while sira < len(secilen):
            iz = secilen[sira]
            kesit = cv2.imdecode(np.fromfile(str(analiz / "araclar" / f"{iz}.jpg"), np.uint8), cv2.IMREAD_COLOR)
            cv2.imshow(pencere, ekran(kesit, sira, len(secilen)))
            tus = cv2.waitKey(100) & 0xFF
            if tus in (ord("q"), 27) or cv2.getWindowProperty(pencere, cv2.WND_PROP_VISIBLE) < 1:
                break
            if tus in TUSLAR:
                etiketler[iz] = TUSLAR[tus]
                kaydet(etiketler)
                sira += 1
            elif tus == ord("u") and sira > 0:
                sira -= 1
    except KeyboardInterrupt:
        pass
    finally:
        cv2.destroyAllWindows()
        kaydet(etiketler)
        print(f"{len(etiketler)} / {len(secilen)} araç etiketlendi → {DOSYA}")


if __name__ == "__main__":
    main()
