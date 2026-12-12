"""Modeli OpenVINO biçimine çevirir ve PyTorch ile hız/tutarlılık kıyası yapar.

    python araclar/hizlandir.py            # dışa aktar + 150 karede kıyas
    python analiz.py --model modeller/yolov8n_openvino_model

Çıktı: degerlendirme/performans.json
"""

from __future__ import annotations

import json
import shutil
import time
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # proje kökü: akis paketi için
from akis.analizci import model_girdi_boyutu
from akis.ayarlar import ARAC_SINIFLARI, PROJE_KOKU, VARSAYILAN_MODEL, VARSAYILAN_VIDEO
from akis.yol import cv2_yolu


def kareler_oku(adet: int) -> list[np.ndarray]:
    video = cv2.VideoCapture(cv2_yolu(VARSAYILAN_VIDEO))
    toplam = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
    sonuc = []
    for no in np.linspace(0, toplam - 1, adet).astype(int):
        video.set(cv2.CAP_PROP_POS_FRAMES, int(no))
        ok, kare = video.read()
        if ok:
            sonuc.append(kare)
    return sonuc


def olc(model_yolu: str, kareler: list[np.ndarray]) -> tuple[float, list[int]]:
    from ultralytics import YOLO

    model = YOLO(model_yolu, task="detect")
    imgsz = model_girdi_boyutu(model_yolu)
    siniflar = list(ARAC_SINIFLARI)
    for k in kareler[:5]:  # ısınma
        model(k, imgsz=imgsz, conf=0.3, classes=siniflar, verbose=False)
    sayilar = []
    t = time.perf_counter()
    for k in kareler:
        sayilar.append(len(model(k, imgsz=imgsz, conf=0.3, classes=siniflar, verbose=False)[0].boxes))
    return len(kareler) / (time.perf_counter() - t), sayilar


def main() -> None:
    from ultralytics import YOLO

    # 16:9 video, PyTorch'un dikdörtgen girdisiyle aynı boyutta (640x384) dışa aktarılır.
    hedef = PROJE_KOKU / "modeller" / "yolov8n_openvino_model"
    if not hedef.exists():
        cikti = Path(YOLO(str(VARSAYILAN_MODEL)).export(format="openvino", imgsz=(384, 640), half=False))
        if cikti.resolve() != hedef.resolve():
            shutil.move(str(cikti), hedef)
    kareler = kareler_oku(150)
    fps_pt, n_pt = olc(str(VARSAYILAN_MODEL), kareler)
    fps_ov, n_ov = olc(str(hedef), kareler)
    fark = np.abs(np.array(n_pt) - np.array(n_ov))
    sonuc = {
        "kare": len(kareler),
        "pytorch_fps": round(fps_pt, 1),
        "openvino_fps": round(fps_ov, 1),
        "hizlanma": round(fps_ov / fps_pt, 2),
        "tespit_sayisi_ayni_kare_orani": round(float((fark == 0).mean()), 3),
        "ortalama_tespit_farki": round(float(fark.mean()), 3),
    }
    (PROJE_KOKU / "degerlendirme").mkdir(exist_ok=True)
    (PROJE_KOKU / "degerlendirme" / "performans.json").write_text(json.dumps(sonuc, indent=2), encoding="utf-8")
    print(json.dumps(sonuc, indent=2))


if __name__ == "__main__":
    main()
