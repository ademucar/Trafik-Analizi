"""Araç rengi tanıma: ışık düzeltmesi, kaporta bölgesi ve iz boyunca oylama.

Tek karelik renk tahmini güvenilmezdir: gölge, ön cam, güneş yansıması ve
uzaktaki küçük kutular aynı aracı bir karede "beyaz", diğerinde "gri"
gösterebilir. Bu modül üç önlem alır:

1. **Asfalta göre ışık (beyaz dengesi) düzeltmesi.** Her karede, kalibrasyonla
   bilinen yol yüzeyinden (araç kutularının dışından) örnek alınır. Asfalt
   renksiz kabul edilir; kanalların medyanı eşitlenecek şekilde kazanç
   hesaplanır ve zamanla yumuşatılır. Telefonun otomatik beyaz dengesi ve
   güneş/gölge kaynaklı renk kayması böylece azaltılır.
2. **Kaporta bölgesi.** Kutunun üst kısmı (ön/arka cam, tavan) ve alt kenarı
   (tekerlek, gölge, yol) dışarıda bırakılır; yalnızca orta-alt gövde bölgesine
   bakılır. Başka bir araçla örtüşen ya da çok küçük kutular oy vermez.
3. **İz boyunca ağırlıklı oylama.** Her uygun karede bir renk oyu verilir
   (büyük kutunun oyu daha ağırdır). Aracın rengi en çok oyu alan renktir;
   oylar dağınıksa veya çok azsa sistem tahmin yerine "belirsiz" der.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field

import cv2
import numpy as np

# Araç rengi literatüründe yaygın kullanılan sınıflar (gümüş, gri içindedir).
RENKLER = ("beyaz", "gri", "siyah", "kirmizi", "mavi", "yesil", "sari", "turuncu", "kahverengi")
RENK_ADI = {"beyaz": "Beyaz", "gri": "Gri / gümüş", "siyah": "Siyah", "kirmizi": "Kırmızı", "mavi": "Mavi",
            "yesil": "Yeşil", "sari": "Sarı", "turuncu": "Turuncu", "kahverengi": "Kahverengi / bej",
            "belirsiz": "Belirsiz"}
RENK_BGR = {"beyaz": (245, 245, 245), "gri": (150, 150, 150), "siyah": (25, 25, 25), "kirmizi": (40, 40, 220),
            "mavi": (210, 110, 30), "yesil": (60, 170, 60), "sari": (30, 220, 240), "turuncu": (20, 140, 250),
            "kahverengi": (50, 90, 140), "belirsiz": (120, 120, 120)}
BELIRSIZ = "belirsiz"


@dataclass
class RenkAyarlari:
    min_genislik: int = 50        # px; daha küçük kutular oy vermez
    min_oy: int = 3               # aracın rengine karar vermek için gereken en az oy
    min_pay: float = 0.5          # kazanan rengin ağırlıklı oy payı
    renkli_doygunluk: int = 70    # HSV S eşiği: bu doygunluğun üstü "renkli" piksel
    renkli_parlaklik: int = 50    # HSV V eşiği: karanlık pikselin tonu güvenilmez
    renkli_oran: float = 0.25     # bölgedeki renkli piksel oranı bu değeri aşarsa araç renklidir
    mavi_oran: float = 0.33       # gümüş boyadaki gökyüzü yansıması mavimsi görünür: mavi için daha sıkı eşik
    # Renksiz araçlar. Yüksek kameradan yan panel gölgede kaldığı için beyaz araçta
    # medyan parlaklık düşer; beyaz kararı parlak boya piksellerine (75. yüzdelik)
    # dayanır. Siyah kararı medyana dayanır (siyah boyada gökyüzü yansıması olur).
    beyaz_v75: int = 160
    siyah_v50: int = 67
    kazanc_yumusatma: float = 0.1  # beyaz dengesi kazançlarının üstel yumuşatma katsayısı


def kaporta_bolgesi(x1: int, y1: int, x2: int, y2: int) -> tuple[int, int, int, int]:
    """Kutunun gövde rengini en iyi taşıyan orta-alt bölgesi (camlar ve tekerlekler hariç)."""
    w, h = x2 - x1, y2 - y1
    return x1 + int(0.2 * w), y1 + int(0.45 * h), x2 - int(0.2 * w), y1 + int(0.85 * h)


def piksel_rengi(bgr: np.ndarray, ay: RenkAyarlari = RenkAyarlari()) -> str:
    """Işığı düzeltilmiş bir gövde bölgesinin rengi (tek kare kararı)."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV).reshape(-1, 3).astype(int)
    h, s, v = hsv[:, 0], hsv[:, 1], hsv[:, 2]
    renkli = (s >= ay.renkli_doygunluk) & (v >= ay.renkli_parlaklik)
    if renkli.mean() >= ay.renkli_oran:
        # OpenCV'de ton 0–180; kırmızı iki uçtadır, dairesel ortalama alınır.
        aci = h[renkli].astype(float) * (2 * np.pi / 180)
        ton = (np.degrees(np.arctan2(np.sin(aci).mean(), np.cos(aci).mean())) / 2) % 180
        parlaklik = float(np.median(v[renkli]))
        if ton < 5 or ton >= 160:
            return "kirmizi"
        if ton < 22:
            return "kahverengi" if parlaklik < 130 else "turuncu"
        if ton < 34:
            return "kahverengi" if parlaklik < 110 else "sari"
        if ton < 85:
            return "yesil"
        if ton < 135:
            return "mavi" if renkli.mean() >= ay.mavi_oran else ("siyah" if np.median(v) <= ay.siyah_v50 else "gri")
        return "kirmizi"  # mor/pembe tonlar az görülür; en yakın sınıf
    if np.percentile(v, 75) >= ay.beyaz_v75:
        return "beyaz"
    if np.median(v) <= ay.siyah_v50:
        return "siyah"
    return "gri"


@dataclass
class _IzRenkKaydi:
    oylar: dict = field(default_factory=lambda: defaultdict(float))
    oy_sayisi: int = 0
    en_iyi_alan: int = 0
    en_iyi_kesit: np.ndarray | None = None


class RenkTahmincisi:
    """Video boyunca araç başına renk oylarını toplar.

    Kullanım (her kare):
        tahminci.kare_basla(kare, yol_noktalari_goruntude, kutular)
        tahminci.gozlem(iz_id, kare, kutu, kutular)
    Sonunda: ``tahminci.sonuc(iz_id)`` -> (renk, pay)
    """

    def __init__(self, ayarlar: RenkAyarlari | None = None, kesit_boyu: int = 200):
        self.ay = ayarlar or RenkAyarlari()
        self.kesit_boyu = kesit_boyu
        self.kazanc = np.ones(3)
        self._kazanc_hazir = False
        self.izler: dict[int, _IzRenkKaydi] = {}

    # ------------------------------------------------------------ ışık
    def kare_basla(self, kare: np.ndarray, yol_noktalari: np.ndarray, kutular: np.ndarray) -> None:
        """Yol yüzeyinden (araç kutularının dışındaki noktalar) beyaz dengesi kazancını günceller."""
        h, w = kare.shape[:2]
        p = np.round(yol_noktalari).astype(int)
        icerde = (p[:, 0] >= 0) & (p[:, 0] < w) & (p[:, 1] >= 0) & (p[:, 1] < h)
        for x1, y1, x2, y2 in np.asarray(kutular, dtype=int).reshape(-1, 4):
            icerde &= ~((p[:, 0] >= x1) & (p[:, 0] <= x2) & (p[:, 1] >= y1) & (p[:, 1] <= y2))
        if icerde.sum() < 50:
            return
        ornek = kare[p[icerde, 1], p[icerde, 0]].astype(float)
        medyan = np.median(ornek, axis=0)
        if medyan.min() < 20:  # çok karanlık: güvenilir referans değil
            return
        yeni = np.clip(medyan.mean() / medyan, 0.75, 1.33)
        a = 1.0 if not self._kazanc_hazir else self.ay.kazanc_yumusatma
        self.kazanc = (1 - a) * self.kazanc + a * yeni
        self._kazanc_hazir = True

    def duzelt(self, bgr: np.ndarray) -> np.ndarray:
        return np.clip(bgr.astype(float) * self.kazanc, 0, 255).astype(np.uint8)

    # ------------------------------------------------------------ oylama
    def gozlem(self, iz_id: int, kare: np.ndarray, kutu, tum_kutular: np.ndarray) -> str | None:
        """Bir kutudan renk oyu toplar; oy verildiyse tek kare rengini döndürür."""
        x1, y1, x2, y2 = (int(v) for v in kutu)
        h, w = kare.shape[:2]
        if x2 - x1 < self.ay.min_genislik or x1 <= 2 or y1 <= 2 or x2 >= w - 3 or y2 >= h - 3:
            return None
        bx1, by1, bx2, by2 = kaporta_bolgesi(x1, y1, x2, y2)
        for ox1, oy1, ox2, oy2 in np.asarray(tum_kutular, dtype=int).reshape(-1, 4):
            if (ox1, oy1, ox2, oy2) == (x1, y1, x2, y2):
                continue
            if ox1 < bx2 and ox2 > bx1 and oy1 < by2 and oy2 > by1:  # gövde bölgesi başka araçla örtüşüyor
                return None
        bolge = kare[by1:by2, bx1:bx2]
        if bolge.size == 0:
            return None
        renk = piksel_rengi(self.duzelt(bolge), self.ay)
        kayit = self.izler.setdefault(iz_id, _IzRenkKaydi())
        alan = (x2 - x1) * (y2 - y1)
        kayit.oylar[renk] += np.sqrt(alan)  # büyük (yakın) kutunun oyu daha ağır
        kayit.oy_sayisi += 1
        if alan > kayit.en_iyi_alan:
            kayit.en_iyi_alan = alan
            kesit = kare[y1:y2, x1:x2]
            o = self.kesit_boyu / max(kesit.shape[:2])
            kayit.en_iyi_kesit = cv2.resize(kesit, None, fx=o, fy=o, interpolation=cv2.INTER_AREA) if o < 1 else kesit.copy()
        return renk

    def sonuc(self, iz_id: int) -> tuple[str, float]:
        """(renk, kazanan rengin oy payı). Yetersiz veya dağınık oyda ``belirsiz``."""
        kayit = self.izler.get(iz_id)
        if kayit is None or kayit.oy_sayisi < self.ay.min_oy:
            return BELIRSIZ, 0.0
        toplam = sum(kayit.oylar.values())
        renk, agirlik = max(kayit.oylar.items(), key=lambda kv: kv[1])
        pay = agirlik / toplam
        return (renk if pay >= self.ay.min_pay else BELIRSIZ), round(pay, 3)

    def anlik(self, iz_id: int) -> str | None:
        """Video üzerine yazmak için o ana kadarki çoğunluk rengi."""
        kayit = self.izler.get(iz_id)
        if kayit is None or kayit.oy_sayisi < self.ay.min_oy:
            return None
        return max(kayit.oylar.items(), key=lambda kv: kv[1])[0]

    def kesit(self, iz_id: int) -> np.ndarray | None:
        kayit = self.izler.get(iz_id)
        return None if kayit is None else kayit.en_iyi_kesit


def yol_ornek_noktalari(kal, z_aralik=(15.0, 60.0), adet: int = 1500, tohum: int = 0) -> np.ndarray:
    """Referans karede iki taşıt yolunun yüzeyinden rastgele örnek noktalar (piksel)."""
    rng = np.random.default_rng(tohum)
    noktalar = []
    for taraf in ("sol", "sag"):
        genislik = kal.serit_adedi(taraf) * kal.serit_genisligi
        if genislik <= 0:
            continue
        # Z için 1/Z'de düzgün örnekleme görüntüde düzgün dağılım verir.
        ters = rng.uniform(1 / z_aralik[1], 1 / z_aralik[0], adet // 2)
        yanal = rng.uniform(0.3, genislik - 0.3, adet // 2)
        noktalar += [kal.goruntu_noktasi(1 / t, x, taraf) for t, x in zip(ters, yanal)]
    return np.float32(noktalar)
