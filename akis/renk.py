"""Araç rengi tanıma: ışık düzeltmesi, kaporta bölgesi ve iz boyunca oylama.

Tek karelik renk tahmini güvenilmezdir: gölge, ön cam, güneş yansıması ve
uzaktaki küçük kutular aynı aracı bir karede "beyaz", diğerinde "gri"
gösterebilir. Bu modül videodan videoya değişen ışığa ve kameraya karşı
eşikleri mutlak değil göreli kurar:

1. **Asfalta göre ışık (beyaz dengesi) düzeltmesi.** Her karede, kalibrasyonla
   bilinen yol yüzeyinden (araç kutularının dışından) örnek alınır. Asfalt
   renksiz kabul edilir; kanalların medyanı eşitlenecek şekilde kazanç
   hesaplanır ve zamanla yumuşatılır. Asfaltın parlaklığı da ölçülür.
2. **Parlaklık yola göre.** Beyaz / gri / siyah kararı, gövdenin parlaklığının
   (CIE Lab L) aynı karedeki asfalt parlaklığına oranıyla verilir; böylece
   karanlık ya da aşırı pozlanmış bir videoda da aynı eşik çalışır.
3. **Videonun araç renk kayması.** Yüksek açıdan çekimde tavan ve camlar
   gökyüzünü yansıtır; asfalt nötr görünürken bütün araçlar mavimsi görünür.
   Araçların çoğu renksiz (beyaz, gri, siyah) olduğundan, videodaki araçların
   ortanca renk tonu (Lab a, b) o videonun kayması sayılır ve çıkarılır.
4. **Kaporta bölgesi.** Kutunun üst kısmı (ön/arka cam, tavan) ve alt kenarı
   (tekerlek, gölge, yol) dışarıda bırakılır; yalnızca orta-alt gövde bölgesine
   bakılır. Başka bir araçla örtüşen ya da çok küçük kutular oy vermez.
5. **İz boyunca ağırlıklı oylama.** Her uygun karede bir renk oyu verilir
   (büyük kutunun oyu daha ağırdır). Aracın rengi en çok oyu alan renktir;
   oylar dağınıksa veya çok azsa sistem tahmin yerine "belirsiz" der.
   Kesin karar video sonunda, kayma bütün araçlardan bilindiğinde verilir.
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
    renkli_kroma: float = 16.0    # Lab kroma (√(a² + b²)) eşiği: bunun üstü "renkli" piksel
    renkli_parlaklik: int = 40    # Lab L eşiği: karanlık pikselin tonu güvenilmez
    renkli_oran: float = 0.2      # bölgedeki renkli piksel oranı bu değeri aşarsa araç renklidir
    mavi_oran: float = 0.35       # gümüş boyadaki gökyüzü yansıması mavimsi görünür: mavi için daha sıkı eşik
    # Renksiz araçlar (oranlar asfalt parlaklığına göre). Yüksek kameradan yan panel gölgede
    # kaldığı için beyaz araçta medyan parlaklık düşer; beyaz kararı parlak boya piksellerine
    # (75. yüzdelik) dayanır. Siyah boyada gökyüzü yansıması olur: siyah kararı koyu
    # piksellere (40. yüzdelik) dayanır.
    beyaz_orani: float = 1.15
    siyah_orani: float = 0.5
    acik_renk_orani: float = 0.8  # bunun altındaki turuncu/sarı tonlar kahverengi sayılır
    varsayilan_yol_L: float = 136.0  # yol görülmediyse (altı test videosunun asfalt ortancası)
    kazanc_yumusatma: float = 0.1  # beyaz dengesi kazançlarının üstel yumuşatma katsayısı
    min_arac_kayma: int = 5        # video renk kayması bu kadar araçtan sonra uygulanır
    en_fazla_kayma: float = 15.0   # kayma en çok bu kadar (Lab birimi) düzeltilir


def kaporta_bolgesi(x1: int, y1: int, x2: int, y2: int) -> tuple[int, int, int, int]:
    """Kutunun gövde rengini en iyi taşıyan orta-alt bölgesi (camlar ve tekerlekler hariç)."""
    w, h = x2 - x1, y2 - y1
    return x1 + int(0.2 * w), y1 + int(0.45 * h), x2 - int(0.2 * w), y1 + int(0.85 * h)


def _lab(bgr: np.ndarray, adet: int | None = None) -> np.ndarray:
    """BGR bölge -> (N, 3) Lab pikselleri (OpenCV 8 bit ölçeği: a ve b'de 128 nötr)."""
    if adet is not None and bgr.shape[0] * bgr.shape[1] > adet:
        o = np.sqrt(adet / (bgr.shape[0] * bgr.shape[1]))
        bgr = cv2.resize(bgr, (max(1, int(bgr.shape[1] * o)), max(1, int(bgr.shape[0] * o))),
                         interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float32)


def lab_rengi(lab: np.ndarray, yol_L: float, kayma=(0.0, 0.0), ay: RenkAyarlari = RenkAyarlari()) -> str:
    """Lab piksellerinin rengi. ``yol_L``: asfaltın parlaklığı; ``kayma``: videonun araç renk kayması."""
    l = lab[:, 0]
    a = lab[:, 1] - 128.0 - kayma[0]
    b = lab[:, 2] - 128.0 - kayma[1]
    renkli = (np.hypot(a, b) >= ay.renkli_kroma) & (l >= ay.renkli_parlaklik)
    oran = float(renkli.mean())
    if oran >= ay.renkli_oran:
        ton = np.degrees(np.arctan2(b[renkli].mean(), a[renkli].mean())) % 360   # Lab ton açısı
        acik = np.median(l[renkli]) / yol_L >= ay.acik_renk_orani
        if ton < 45 or ton >= 330:
            return "kirmizi"
        if ton < 75:
            return "turuncu" if acik else "kahverengi"
        if ton < 105:
            return "sari" if acik else "kahverengi"
        if ton < 200:
            return "yesil"
        # Gümüşte gökyüzü yansıması mavimsi görünür, bu yüzden açık gövdede sıkı eşik; koyu
        # gövdede (lacivert, koyu mavi) mavi pikseller yansıma olamaz, renkli eşiği yeter.
        if oran >= ay.mavi_oran or np.percentile(l, 40) / yol_L <= ay.siyah_orani:
            return "mavi"
    if np.percentile(l, 75) / yol_L >= ay.beyaz_orani:
        return "beyaz"
    if np.percentile(l, 40) / yol_L <= ay.siyah_orani:
        return "siyah"
    return "gri"


def piksel_rengi(bgr: np.ndarray, ay: RenkAyarlari = RenkAyarlari(), yol_L: float | None = None,
                 kayma=(0.0, 0.0)) -> str:
    """Işığı düzeltilmiş bir gövde bölgesinin rengi (tek kare kararı)."""
    return lab_rengi(_lab(bgr), ay.varsayilan_yol_L if yol_L is None else yol_L, kayma, ay)


@dataclass
class _IzRenkKaydi:
    ornekler: list = field(default_factory=list)   # (Lab pikselleri, yol L, ağırlık)
    oylar: dict = field(default_factory=lambda: defaultdict(float))
    oy_kayma: tuple = (0.0, 0.0)                    # oyların hesaplandığı kayma
    oy_sayisi: int = 0
    en_iyi_alan: int = 0
    en_iyi_kesit: np.ndarray | None = None
    ab: np.ndarray | None = None                    # izin ortanca (a, b) tonu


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
        self.yol_L = self.ay.varsayilan_yol_L
        self._kazanc_hazir = False
        self.izler: dict[int, _IzRenkKaydi] = {}
        self.kayma = (0.0, 0.0)
        self._kayma_sayaci = 0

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
        yol_L = float(np.median(_lab(self.duzelt(ornek[None]))[:, 0]))
        self.yol_L = yol_L if not self._kazanc_hazir else (1 - a) * self.yol_L + a * yol_L
        self._kazanc_hazir = True

    def _kayma_guncelle(self) -> None:
        """Videonun araç renk kayması: izlerin ortanca (a, b) tonlarının ortancası."""
        tonlar = [k.ab for k in self.izler.values() if k.ab is not None]
        if len(tonlar) < self.ay.min_arac_kayma:
            return
        m = np.median(tonlar, axis=0)
        boy = float(np.hypot(*m))
        if boy > self.ay.en_fazla_kayma:
            m = m * self.ay.en_fazla_kayma / boy
        # küçük değişimde güncellenmez: her güncelleme izlerin oylarını yeniden hesaplatır
        if np.hypot(m[0] - self.kayma[0], m[1] - self.kayma[1]) >= 1.0:
            self.kayma = (round(float(m[0]), 1), round(float(m[1]), 1))

    def _oyla(self, kayit: _IzRenkKaydi) -> None:
        """İzin oylarını güncel kaymayla (yeniden) hesaplar."""
        kayit.oylar = defaultdict(float)
        for lab, yol_L, agirlik in kayit.ornekler:
            kayit.oylar[lab_rengi(lab, yol_L, self.kayma, self.ay)] += agirlik
        kayit.oy_kayma = self.kayma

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
        lab = _lab(self.duzelt(bolge), adet=300)
        renk = lab_rengi(lab, self.yol_L, self.kayma, self.ay)
        kayit = self.izler.setdefault(iz_id, _IzRenkKaydi())
        alan = (x2 - x1) * (y2 - y1)
        agirlik = float(np.sqrt(alan))     # büyük (yakın) kutunun oyu daha ağır
        kayit.ornekler.append((lab, self.yol_L, agirlik))
        if kayit.oy_kayma != self.kayma:
            self._oyla(kayit)
        else:
            kayit.oylar[renk] += agirlik
        kayit.oy_sayisi += 1
        if kayit.oy_sayisi in (3, 10, 30):   # izin tonu birkaç kez güncellenir; kayma ara ara yenilenir
            kayit.ab = np.median(np.concatenate([o[0][:, 1:] for o in kayit.ornekler]), axis=0) - 128.0
            self._kayma_sayaci += 1
            if self._kayma_sayaci % 5 == 0 or len(self.izler) <= 2 * self.ay.min_arac_kayma:
                self._kayma_guncelle()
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
        if not getattr(self, "_kayma_son", False):   # kesin karar: kayma bütün izlerden
            self._kayma_guncelle()
            self._kayma_son = True
        if kayit.oy_kayma != self.kayma:
            self._oyla(kayit)
        toplam = sum(kayit.oylar.values())
        renk, agirlik = max(kayit.oylar.items(), key=lambda kv: kv[1])
        pay = agirlik / toplam
        return (renk if pay >= self.ay.min_pay else BELIRSIZ), round(pay, 3)

    def anlik(self, iz_id: int) -> str | None:
        """Video üzerine yazmak için o ana kadarki çoğunluk rengi."""
        kayit = self.izler.get(iz_id)
        if kayit is None or kayit.oy_sayisi < self.ay.min_oy:
            return None
        if kayit.oy_kayma != self.kayma:
            self._oyla(kayit)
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
