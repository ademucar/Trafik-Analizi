"""AKIŞ komut satırı aracı.

Örnekler:
    python analiz.py                          # varsayılan video (veri/trafik.mp4)
    python analiz.py veri/baska.mp4 --pencere 30
    python analiz.py --sure 20 --video-yok    # ilk 20 saniye, işaretli video yazmadan
    python analiz.py --model modeller/yolov8n_openvino_model   # hızlandırılmış model
    python analiz.py videolar/ingiltere_otoyol_b.mp4          # başka bir video: kalibrasyon otomatik

Yeni bir videoda kalibrasyon (kaçış noktası, trafik yönü, şerit sayısı, ölçek,
sayım çizgisi) videonun kendisinden otomatik bulunur ve <video>.kalibrasyon.json
olarak kaydedilir. Bu dosya silinirse bir sonraki çalıştırmada yeniden üretilir.
"""

from __future__ import annotations

import argparse
import sys

from akis.ayarlar import VARSAYILAN_MODEL, VARSAYILAN_VIDEO, AnalizAyarlari
from akis.analizci import VideoAnalizci
from akis.rapor import otomatik_yorum


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(description="AKIŞ: video tabanlı trafik akışı ve hizmet düzeyi analizi")
    p.add_argument("video", nargs="?", default=str(VARSAYILAN_VIDEO))
    p.add_argument("--cikti", help="çıktı klasörü (varsayılan: ciktilar/<video adı>)")
    p.add_argument("--model", default=str(VARSAYILAN_MODEL), help="YOLO modeli (.pt veya OpenVINO klasörü)")
    p.add_argument("--sure", type=float, help="yalnızca ilk N saniyeyi analiz et (en fazla 60; uzun videolar 60. saniyede kesilir)")
    p.add_argument("--pencere", type=float, default=15.0, help="özet penceresi (sn)")
    p.add_argument("--sayim-mesafesi", type=float, help="sayım çizgisinin uzaklığı (m); varsayılan: otomatik")
    p.add_argument("--kesikli-periyot", type=float,
                   help="kesikli şerit çizgisi periyodu (çizgi + boşluk, m); varsayılan: otomatik seçim")
    p.add_argument("--serit-genisligi", type=float, default=3.65, help="şerit genişliği (m)")
    p.add_argument("--goruntu-boyutu", type=int, default=0, help="YOLO çıkarım boyutu; 0 = otomatik")
    p.add_argument("--hiz-siniri", type=float, default=113.0, help="hız sınırı (km/sa)")
    p.add_argument("--kare-atlama", type=int, default=0, help="0 = otomatik (yüksek fps'li videoda ~30 kare/sn)")
    p.add_argument("--video-yok", action="store_true", help="işaretli video yazma")
    a = p.parse_args()

    ay = AnalizAyarlari(
        model_yolu=a.model, pencere_sn=a.pencere, hiz_siniri=a.hiz_siniri,
        kare_atlama=a.kare_atlama, isaretli_video=not a.video_yok, goruntu_boyutu=a.goruntu_boyutu,
        serit_genisligi=a.serit_genisligi, kesikli_periyot=a.kesikli_periyot,
    )
    if a.sayim_mesafesi:
        ay.sayim_mesafesi, ay.olcum_otomatik = a.sayim_mesafesi, False

    def ilerleme(oran: float, mesaj: str) -> None:
        print(f"\r[{oran * 100:5.1f}%] {mesaj}" + " " * 10, end="", flush=True)

    sonuc = VideoAnalizci(ay).calistir(a.video, a.cikti, ilerleme=ilerleme, en_fazla_sn=a.sure)
    print("\n")
    for cumle in otomatik_yorum(sonuc.ozet):
        print("•", cumle)
    print(f"\nÇıktılar: {sonuc.klasor}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
