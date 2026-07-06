from ultralytics import YOLO
import cv2
import numpy as np
import os

# ================== AYARLAR ==================
# Video, bu .py dosyasiyla AYNI klasorde olmali. Yol otomatik bulunur.
KLASOR = os.path.dirname(os.path.abspath(__file__))
VIDEO_ADI = "trafik.mp4"                       # sadece dosya adi
VIDEO_YOLU = os.path.join(KLASOR, VIDEO_ADI)
MODEL = "yolov8n.pt"
ARAC_SINIFLARI = [2, 3, 5, 7]  # 2=araba 3=motosiklet 5=otobus 7=kamyon
EKRAN_GENISLIK = 1200           # gosterim penceresinin genisligi (piksel)
MIN_GENISLIK = 40              # bu genislikten kucuk araclarda renk tahmini yapilmaz
MIN_YUKSEKLIK = 40             # bu yukseklikten kucuk araclarda renk tahmini yapilmaz

# Kendi seritlerini buraya yaz (koordinat_bul.py ile bulduklarin).
# Her serit 4 kose: [sol-ust, sag-ust, sag-alt, sol-alt]
# Listeyi BOS birakirsan kod ekrani otomatik 4 dikey serite boler.
SERITLER = [
    # np.array([[100, 0], [300, 0], [280, 720], [0, 720]], np.int32),
    # np.array([[300, 0], [500, 0], [560, 720], [280, 720]], np.int32),
]
# =============================================


def otomatik_seritler(genislik, yukseklik, adet=4):
    """Video boyutuna gore ekrani esit dikey seritlere boler."""
    seritler = []
    parca = genislik // adet
    for i in range(adet):
        x1, x2 = i * parca, (i + 1) * parca
        seritler.append(
            np.array([[x1, 0], [x2, 0], [x2, yukseklik], [x1, yukseklik]], np.int32)
        )
    return seritler


def renk_bul(bgr_kesit):
    """Aracin baskin rengini tahmin eder.
    Once cam/golge gibi renksiz pikselleri ayiklar, sadece gercek
    renkli piksellere bakar; renkli piksel azsa siyah/gri/beyaz karari verir."""
    if bgr_kesit.size == 0:
        return "?"
    kucuk = cv2.resize(bgr_kesit, (48, 48), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(kucuk, cv2.COLOR_BGR2HSV).reshape(-1, 3)
    h, s, v = hsv[:, 0], hsv[:, 1], hsv[:, 2]

    # Gercekten renge sahip pikseller (yeterince doygun ve aydinlik)
    renkli = (s >= 60) & (v >= 60)
    if renkli.mean() > 0.15:
        H = int(np.median(h[renkli]))
        if H < 10 or H > 170:
            return "kirmizi"
        if H < 22:
            return "turuncu"
        if H < 33:
            return "sari"
        if H < 85:
            return "yesil"
        if H < 130:
            return "mavi"
        return "mor"

    # Renksiz arac: parlakliga gore siyah / gri / beyaz
    V = int(np.median(v))
    if V < 70:
        return "siyah"
    if V < 165:
        return "gri"
    return "beyaz"


RENK_KODU = {
    "siyah": (30, 30, 30), "beyaz": (240, 240, 240), "gri": (150, 150, 150),
    "kirmizi": (0, 0, 255), "turuncu": (0, 140, 255), "sari": (0, 255, 255),
    "yesil": (0, 255, 0), "mavi": (255, 0, 0), "mor": (200, 0, 150),
    "?": (200, 200, 200),
}

model = YOLO(MODEL)

if not os.path.exists(VIDEO_YOLU):
    print("HATA: Video bulunamadi!")
    print("Aranan yer:", VIDEO_YOLU)
    print("Bu klasordeki dosyalar:", os.listdir(KLASOR))
    print(">> trafik.mp4 dosyasini bu klasore koy ya da VIDEO_ADI'ni duzelt.")
    exit()

video = cv2.VideoCapture(VIDEO_YOLU)
if not video.isOpened():
    print("HATA: Video acildi ama okunamadi (bozuk dosya olabilir).")
    exit()

seritler = None

while True:
    ok, kare = video.read()
    if not ok:
        break

    # Ilk karede seritleri hazirla
    if seritler is None:
        yuk, gen = kare.shape[:2]
        seritler = SERITLER if len(SERITLER) > 0 else otomatik_seritler(gen, yuk)

    sayac = [0] * len(seritler)

    # --- Araclari tespit et ---
    sonuc = model(kare, verbose=False)[0]
    for kutu in sonuc.boxes:
        if int(kutu.cls[0]) not in ARAC_SINIFLARI:
            continue
        x1, y1, x2, y2 = map(int, kutu.xyxy[0])
        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
        w, h = x2 - x1, y2 - y1

        # Hangi seritte?
        for i, poligon in enumerate(seritler):
            if cv2.pointPolygonTest(poligon, (cx, cy), False) >= 0:
                sayac[i] += 1
                break

        # Cok kucuk araclarda renk guvenilmez -> hic tahmin etme
        if w < MIN_GENISLIK or h < MIN_YUKSEKLIK:
            renk = "?"
        else:
            # Kutunun tam ortasindan orneklem (kenardaki yol karismasin)
            ic = kare[cy - h // 6: cy + h // 6, cx - w // 6: cx + w // 6]
            renk = renk_bul(ic)

        b = RENK_KODU[renk]
        cv2.rectangle(kare, (x1, y1), (x2, y2), b, 2)
        if renk != "?":
            cv2.putText(kare, renk, (x1, y1 - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, b, 2)

    # --- Seritleri yari saydam boya ---
    kaplama = kare.copy()
    for poligon in seritler:
        cv2.fillPoly(kaplama, [poligon], (0, 200, 255))
    kare = cv2.addWeighted(kaplama, 0.15, kare, 0.85, 0)

    # --- Serit cizgileri ve yogunluk etiketleri ---
    for i, poligon in enumerate(seritler):
        cv2.polylines(kare, [poligon], True, (0, 200, 255), 2)
        lane_x = int(poligon[:, 0].mean())
        cv2.putText(kare, f"S{i+1}: {sayac[i]} arac",
                    (lane_x - 45, kare.shape[0] - 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    # --- En yogun serit ---
    if sum(sayac) > 0:
        en_yogun = sayac.index(max(sayac))
        cv2.putText(kare, f"En yogun: S{en_yogun+1}", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)

    # Gosterimi kucult (en-boy oranini koruyarak)
    oran = EKRAN_GENISLIK / kare.shape[1]
    gosterim = cv2.resize(kare, (EKRAN_GENISLIK, int(kare.shape[0] * oran)))
    cv2.imshow("Trafik Analizi", gosterim)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

video.release()
cv2.destroyAllWindows()