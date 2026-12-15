"""Kaçış noktası tabanlı yol düzlemi kalibrasyonu (kuşbakışı dönüşüm).

Kameranın yol doğrultusuna bakan, yuvarlanma (roll) açısı sıfıra yakın bir
iğne deliği kamera olduğu varsayılır. Bu durumda düz yol üzerindeki bir
görüntü noktası (x, y) için:

    Z = K / (y - y_u)                 (kameradan uzaklık, m)
    s = (x - x_k) / (y - y_u)         (kaçış noktasına göre eğim)
    X = L * s                         (yanal konum, m)

Burada (x_k, y_u) kaçış noktası, K boyuna ölçek, L yanal ölçektir. Bu ifade
3x3 bir homografi matrisine denktir (bkz. ``homografi``).

Virajlı yolda şerit çizgileri yolda X = X0 + Z²/(2R) eğrileridir (R viraj
yarıçapı). Görüntüde bu, her çizgiye aynı ``c / (y - y_u)`` yatay kaymasının
eklenmesi demektir (c = K² / (2 R L)). Kayma çıkarılınca çizgiler yeniden
kaçış noktasından çıkan doğrulara döner, bu yüzden yukarıdaki bağıntılar
düzeltilmiş x ile aynen geçerlidir. Kamera yakınında (y büyük) kayma küçük,
uzakta büyüktür; ufka çok yakın satırlarda sınırsız büyümemesi için
``egrilik_siniri`` satırından sonra eğri teğetiyle devam ettirilir.

Parametreler videonun kendisinden otomatik ölçülür:
  * Kaçış noktası  : iki sarı kenar çizgisinin kesişimi.
  * L (yanal)      : sarı çizgi ile beyaz dış kenar çizgisi arası = şerit sayısı × 3,66 m
  * K (boyuna)     : kesikli şerit çizgilerinin periyodu (ABD standardı 12,19 m)

Elde edilen değerler JSON olarak saklanır; başka bir video için kalibrasyon
dosyası elle de düzenlenebilir.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np

SERIT_GENISLIGI_M = 3.66      # 12 ft
KESIKLI_PERIYOT_M = 12.19     # 10 ft çizgi + 30 ft boşluk


def egri_kaymasi(dy, c: float, sinir: float):
    """Viraj kayması ``c / dy``; ``dy < sinir`` için teğet doğrultusunda sürdürülür
    (ufka yaklaşırken sonsuza gitmez, eğri ve eğimi sınırda süreklidir)."""
    dy = np.asarray(dy, dtype=float)
    if not c:
        return np.zeros_like(dy) if dy.ndim else 0.0
    k = np.where(dy >= sinir, c / np.maximum(dy, 1e-9), c / sinir * (2 - dy / sinir))
    return k if k.ndim else float(k)


@dataclass
class YolKalibrasyonu:
    kacis_x: float
    ufuk_y: float
    boyuna_k: float          # K
    sol_sari_egim: float     # sol (gelen) taşıt yolunun iç kenar çizgisi eğimi
    sag_sari_egim: float     # sağ (giden) taşıt yolunun iç kenar çizgisi eğimi
    sol_olcek: float         # L_sol (m / eğim birimi)
    sag_olcek: float         # L_sag
    serit_sayisi: int = 4
    serit_genisligi: float = SERIT_GENISLIGI_M
    referans_kare: int = 0
    kaynak: str = "otomatik"
    boyuna_k_goreli_std: float | None = None  # kesikli çizgi ölçümlerinin göreli saçılımı
    # --- genel kalibrasyonun eklediği alanlar (eski dosyalarda yoksa varsayılan geçerlidir)
    sol_serit_sayisi: int | None = None      # None: serit_sayisi
    sag_serit_sayisi: int | None = None
    taraf_yon: dict | None = None            # {"sol": "gelen", "sag": "giden"}; İngiltere'de tersi
    olcum_araligi: dict | None = None        # sayım çizgisi, yoğunluk bölgesi, geçerli aralık (m)
    kesikli_periyot_m: float | None = None   # K'yı veren kesikli çizgi periyodu
    guven: str | None = None                 # "yuksek" | "orta" | "dusuk"
    notlar: list | None = None
    egrilik: float | None = None             # viraj: x kayması = egrilik / (y - y_u)  (px²); None/0: düz yol
    egrilik_siniri: float | None = None      # bu (y - y_u) değerinden ufka doğru kayma teğetle sürer (px)
    # Boyalı çizgilere tek tek oturtulmuş şerit sınırları: {"sol": [sınır0, sınır1, ...], "sag": [...]};
    # her sınır [[z, yanal], ...] (z artan). Sınır 0 iç kenardır. Yoksa eşit aralıklı model kullanılır.
    serit_sinirlari: dict | None = None

    # ------------------------------------------------------------------ yapı
    def serit_adedi(self, taraf: str) -> int:
        n = self.sol_serit_sayisi if taraf == "sol" else self.sag_serit_sayisi
        return self.serit_sayisi if n is None else int(n)

    def yon(self, taraf: str) -> str:
        """Taşıt yolunun trafik yönü: 'gelen' (kameraya yaklaşan) / 'giden'."""
        return (self.taraf_yon or {"sol": "gelen", "sag": "giden"})[taraf]

    def taraf(self, yon: str) -> str | None:
        for t in ("sol", "sag"):
            if self.yon(t) == yon and self.serit_adedi(t) > 0:
                return t
        return None

    def yon_serit_sayilari(self) -> dict[str, int]:
        """Her trafik yönündeki şerit sayısı (akım ve yoğunluk şerit başına hesaplanır)."""
        sayilar = {"gelen": 0, "giden": 0}
        for t in ("sol", "sag"):
            sayilar[self.yon(t)] += self.serit_adedi(t)
        return sayilar

    # ------------------------------------------------------------------ dönüşüm
    def egri_kaymasi(self, dy):
        """Virajın ``dy = y - y_u`` satırındaki yatay kayması (px); düz yolda 0."""
        return egri_kaymasi(dy, self.egrilik or 0.0, self.egrilik_siniri or 1.0)

    def dunya(self, x: float, y: float) -> tuple[float, float, str, float] | None:
        """Görüntü noktası -> (Z uzaklık m, yanal m, taraf, ham X).

        'yanal' her taşıt yolunun iç (sarı) kenarından dışa doğru ölçülür;
        böylece şerit numarası = floor(yanal / şerit genişliği) + 1 olur.
        """
        dy = y - self.ufuk_y
        if dy <= 5:  # ufuk çizgisinin üstü / çok yakını: tanımsız
            return None
        z = self.boyuna_k / dy
        s = (x - self.kacis_x - self.egri_kaymasi(dy)) / dy
        taraf = "sol" if s < (self.sol_sari_egim + self.sag_sari_egim) / 2 else "sag"
        yanal = self.yanal(x, y, taraf)
        return z, yanal, taraf, -yanal if taraf == "sol" else yanal

    def yanal(self, x, y, taraf: str):
        """Görüntü noktasının verilen taşıt yolunun iç kenarından dışa doğru uzaklığı (m)."""
        dy = np.asarray(y, float) - self.ufuk_y
        s = (np.asarray(x, float) - self.kacis_x - self.egri_kaymasi(dy)) / dy
        if taraf == "sol":
            return (self.sol_sari_egim - s) * self.sol_olcek
        return (s - self.sag_sari_egim) * self.sag_olcek

    def sinir_yanal(self, taraf: str, n: int, z: float) -> float:
        """n. şerit sınırının z uzaklığındaki yanal konumu (m); 0 = iç kenar."""
        sinirlar = (self.serit_sinirlari or {}).get(taraf)
        if not sinirlar or n >= len(sinirlar):
            return n * self.serit_genisligi
        p = np.asarray(sinirlar[n], float)
        return float(np.interp(z, p[:, 0], p[:, 1]))

    def serit(self, yanal: float, taraf: str | None = None, z: float | None = None) -> int | None:
        """1 = refüje (iç kenara) en yakın şerit. Yol dışı ise None.

        Şerit sınırları boyalı çizgilere oturtulmuşsa (``serit_sinirlari``) ve uzaklık
        verilmişse şerit, aracın o uzaklıktaki gerçek çizgilere göre konumundan bulunur.
        """
        n = self.serit_adedi(taraf) if taraf else self.serit_sayisi
        if n <= 0:
            return None
        if z is not None and taraf and (self.serit_sinirlari or {}).get(taraf):
            b = [self.sinir_yanal(taraf, k, z) for k in range(n + 1)]
            if yanal < b[0] - 0.5 or yanal > b[-1] + 0.5:
                return None
            return int(np.clip(np.searchsorted(b[1:-1], yanal) + 1, 1, n))
        if yanal < -0.5 or yanal > n * self.serit_genisligi + 0.5:
            return None
        return int(np.clip(yanal // self.serit_genisligi + 1, 1, n))

    def goruntu_noktasi(self, z: float, yanal: float, taraf: str) -> tuple[float, float]:
        dy = self.boyuna_k / z
        if taraf == "sol":
            s = self.sol_sari_egim - yanal / self.sol_olcek
        else:
            s = self.sag_sari_egim + yanal / self.sag_olcek
        return self.kacis_x + s * dy + self.egri_kaymasi(dy), self.ufuk_y + dy

    def serit_cizgisi(self, yanal: float, taraf: str, z_yakin: float, z_uzak: float, adet: int = 40) -> np.ndarray:
        """İç kenardan ``yanal`` m uzaktaki boyuna çizginin görüntüdeki noktaları (virajda eğri)."""
        zs = 1 / np.linspace(1 / z_yakin, 1 / z_uzak, adet if self.egrilik else 2)
        return np.float32([self.goruntu_noktasi(float(z), yanal, taraf) for z in zs])

    def sinir_cizgisi(self, taraf: str, n: int, z_yakin: float, z_uzak: float, adet: int = 40) -> np.ndarray:
        """n. şerit sınırının görüntüdeki noktaları: varsa boyalı çizgiye oturtulmuş hali."""
        if not (self.serit_sinirlari or {}).get(taraf):
            return self.serit_cizgisi(n * self.serit_genisligi, taraf, z_yakin, z_uzak, adet)
        zs = 1 / np.linspace(1 / z_yakin, 1 / z_uzak, adet)
        return np.float32([self.goruntu_noktasi(float(z), self.sinir_yanal(taraf, n, float(z)), taraf) for z in zs])

    def homografi(self, taraf: str = "sag") -> np.ndarray:
        """(x, y, 1) -> (X, Z, 1) homografi matrisi (rapor için; viraj kayması çıkarılmış x ile)."""
        l = self.sag_olcek if taraf == "sag" else self.sol_olcek
        return np.array([
            [l, 0, -l * self.kacis_x],
            [0, 0, self.boyuna_k],
            [0, 1, -self.ufuk_y],
        ])

    # ------------------------------------------------------------------ kayıt
    def kaydet(self, yol: str | Path) -> None:
        Path(yol).write_text(json.dumps(asdict(self), ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def yukle(cls, yol: str | Path) -> "YolKalibrasyonu":
        veri = json.loads(Path(yol).read_text(encoding="utf-8"))
        alanlar = set(cls.__dataclass_fields__)
        return cls(**{k: v for k, v in veri.items() if k in alanlar})


# ====================================================================== ölçüm
def _sari_cizgiler(kare: np.ndarray, ust: int) -> tuple[tuple[float, float], tuple[float, float]]:
    """Sarı kenar çizgilerini bulup x = a*y + b doğrularını döndürür (sol, sağ)."""
    hsv = cv2.cvtColor(kare, cv2.COLOR_BGR2HSV)
    maske = cv2.inRange(hsv, (15, 70, 110), (40, 255, 255))
    maske[:ust] = 0
    ys, xs = np.nonzero(maske)
    orta = kare.shape[1] / 2
    sonuc = []
    for secim in (xs < orta, xs >= orta):
        x, y = xs[secim].astype(float), ys[secim].astype(float)
        if len(x) < 200:
            raise RuntimeError("Sarı kenar çizgisi bulunamadı; kalibrasyonu elle girin.")
        a, b = np.polyfit(y, x, 1)
        for _ in range(3):  # aykırı pikselleri ayıklayarak yeniden uydur
            yakin = np.abs(x - (a * y + b)) < 12
            a, b = np.polyfit(y[yakin], x[yakin], 1)
        sonuc.append((a, b))
    return sonuc[0], sonuc[1]


def _isin_profili(tophat: np.ndarray, xk: float, yu: float, egim: float, ys: np.ndarray, tolerans=0.035):
    w = tophat.shape[1]
    egimler = np.arange(egim - tolerans, egim + tolerans, 0.005)
    profil = np.zeros(len(ys))
    for i, y in enumerate(ys):
        xs = (xk + egimler * (y - yu)).astype(int)
        xs = xs[(xs >= 0) & (xs < w)]
        profil[i] = tophat[y, xs].max() if len(xs) else 0
    return profil


def _kesikli_merkezleri(profil: np.ndarray, ys: np.ndarray, esik: float = 25) -> list[float]:
    acik = profil > esik
    merkezler, i = [], 0
    while i < len(acik):
        if acik[i]:
            j = i
            while j < len(acik) and acik[j]:
                j += 1
            if 4 <= j - i <= 70:
                merkezler.append((ys[i] + ys[j - 1]) / 2)
            i = j
        else:
            i += 1
    return merkezler


def _periyot_k(farklar: list[float], k_aralik: tuple[float, float] | None = None,
               agirliklar: list[float] | None = None) -> tuple[float, float]:
    """Ardışık kesikli çizgi merkezleri için 1/(y-y_u) farkları n·12,19/K'dır.

    Önce periyodiklik skoruyla kaba K bulunur (harmonik belirsizliği en küçük
    iyi aday seçilerek giderilir), sonra her fark için n = round(...) alınıp
    K = medyan(12,19·n / fark) ile ince ayar yapılır. (K, göreli std) döner.

    Skor, her farkın en yakın tam periyot katına uzaklığına uygulanan Gauss
    çekirdeğinin ortalamasıdır. Bölünmüş bir kesikli çizginin ürettiği yarım
    periyotluk sahte farklar böylece skora sıfır katkı yapar; kosinüs skorunda
    olduğu gibi doğru K'yı aşağı, onun 2 katını yukarı itemez.

    ``k_aralik`` verilirse K yalnızca bu aralıkta aranır (bkz. ``genel_kalibrasyon.k_fiziksel_aralik``:
    yanal ölçekle tutarlı, makul görüş açılı bir kamera). ``agirliklar``: farkların skora
    katkısı (ör. görüntüde birbirinden uzak, yani kesin ölçülmüş çizgi çiftleri daha ağır).
    """
    w = np.ones(len(farklar)) if agirliklar is None else np.asarray(agirliklar, float)
    secili = np.asarray(farklar) > 5e-4                     # titreşim/gürültü
    farklar, w = np.asarray(farklar)[secili], w[secili]
    if len(farklar) < 3:
        raise RuntimeError("Yeterli kesikli çizgi bulunamadı; kalibrasyonu elle girin.")
    k_alt, k_ust = k_aralik if k_aralik else (3000.0, 40000.0)
    adaylar = np.exp(np.arange(np.log(k_alt), np.log(k_ust), 1e-3))
    faz = farklar[None, :] * adaylar[:, None] / KESIKLI_PERIYOT_M
    uzaklik = np.abs(faz - np.round(faz))
    skor = (np.where(np.round(faz) >= 1, np.exp(-0.5 * (uzaklik / 0.08) ** 2), 0.0) * w).sum(axis=1) / w.sum()
    esik = 0.85 * skor.max()
    kaba = adaylar[int(np.argmax(skor))]
    for i in range(1, len(adaylar) - 1):  # eşiği geçen ilk yerel tepe
        if skor[i] >= esik and skor[i] >= skor[i - 1] and skor[i] >= skor[i + 1]:
            kaba = adaylar[i]
            break
    n = np.round(farklar * kaba / KESIKLI_PERIYOT_M)
    gecerli = (n >= 1) & (np.abs(farklar * kaba / KESIKLI_PERIYOT_M - n) < 0.2)
    tahminler = KESIKLI_PERIYOT_M * n[gecerli] / farklar[gecerli]
    if len(tahminler) < 2:
        return float(kaba), float("nan")
    return float(np.median(tahminler)), float(np.std(tahminler) / np.median(tahminler))


def _serit_adimi(siyah: np.ndarray, xk, yu, sari: float, yon: int, ys, adet: int) -> float:
    """Sarı çizgiden dışa doğru kesikli şerit çizgilerini bulup şerit adımını
    (eğim birimi cinsinden şerit genişliği) en küçük kareler ile kestirir.

    Her aday eğim, üzerindeki kesikli çizgi parçası sayısıyla puanlanır; düz
    çizgiler, gölgeler ve derzler bu ölçütte kesikli çizgiden ayrılır.
    """
    aralik = sari + yon * np.arange(0.25, 2.6, 0.01)
    sayi = np.array([len(_kesikli_merkezleri(_isin_profili(siyah, xk, yu, s, ys, 0.015), ys)) for s in aralik])
    adaylar = [
        abs(aralik[i] - sari)
        for i in range(1, len(aralik) - 1)
        if sayi[i] >= 3 and sayi[i] >= sayi[i - 1] and sayi[i] >= sayi[i + 1]
    ]
    # Birbirine çok yakın tepeleri birleştir
    tepeler: list[float] = []
    for a in sorted(adaylar):
        if tepeler and a - tepeler[-1] < 0.15:
            tepeler[-1] = (tepeler[-1] + a) / 2
        else:
            tepeler.append(a)
    if not tepeler:
        raise RuntimeError("Kesikli şerit çizgisi bulunamadı; kalibrasyonu elle girin.")
    adim0 = tepeler[0]
    konum, n = [0.0], [0]
    for t in tepeler:
        k = round(t / adim0)
        if 1 <= k <= adet and abs(t / adim0 - k) < 0.2:
            konum.append(t)
            n.append(k)
    konum_a, n_a = np.array(konum), np.array(n, dtype=float)
    return float(np.sum(n_a * konum_a) / np.sum(n_a * n_a))  # orijinden geçen EKK


def arka_plan(kareler: list[np.ndarray]) -> np.ndarray:
    """Hizalanmış karelerin medyanı: hareketli araçlar silinir, yol kalır."""
    return np.median(np.stack(kareler), axis=0).astype(np.uint8)


def otomatik_kalibre(kare: np.ndarray, serit_sayisi: int = 4, referans_kare: int = 0) -> YolKalibrasyonu:
    """Kareyi (tercihen araçsız arka plan görüntüsünü) kalibre eder."""
    h, w = kare.shape[:2]
    (a1, b1), (a2, b2) = _sari_cizgiler(kare, ust=int(0.42 * h))
    yu = (b2 - b1) / (a1 - a2)            # x = a*y + b doğrularının kesişimi
    xk = a1 * yu + b1

    gri = cv2.cvtColor(kare, cv2.COLOR_BGR2GRAY)
    cekirdek = cv2.getStructuringElement(cv2.MORPH_RECT, (25, 25))
    # ABD otoyollarındaki kontrast şerit çizgilerinin koyu bandı daha belirgindir
    siyah = cv2.morphologyEx(gri, cv2.MORPH_BLACKHAT, cekirdek).astype(float)
    ys = np.arange(int(max(yu + 100, 0.42 * h)), h - 5)

    # Yanal ölçek: sarı çizgi + (şerit_sayısı - 1) kesikli çizgi eşit aralıklı
    adimlar, egimler = [], {}
    for ad, sari, yon in (("sol", a1, -1), ("sag", a2, 1)):
        adim = _serit_adimi(siyah, xk, yu, sari, yon, ys, serit_sayisi - 1)
        adimlar.append(adim)
        egimler[ad] = [sari + yon * i * adim for i in range(1, serit_sayisi)]
    sol_adim, sag_adim = adimlar

    # Boyuna ölçek: kesikli çizgilerin periyodu
    farklar = []
    for egim in egimler["sol"] + egimler["sag"]:
        merkezler = _kesikli_merkezleri(_isin_profili(siyah, xk, yu, egim, ys), ys)
        ters = [1 / (m - yu) for m in merkezler]
        farklar += [ters[i] - ters[i + 1] for i in range(len(ters) - 1)]
    k, k_std = _periyot_k(farklar)

    return YolKalibrasyonu(
        kacis_x=round(xk, 2), ufuk_y=round(yu, 2), boyuna_k=round(k, 1),
        sol_sari_egim=round(a1, 4), sag_sari_egim=round(a2, 4),
        sol_olcek=round(SERIT_GENISLIGI_M / sol_adim, 3), sag_olcek=round(SERIT_GENISLIGI_M / sag_adim, 3),
        serit_sayisi=serit_sayisi, referans_kare=referans_kare,
        boyuna_k_goreli_std=None if np.isnan(k_std) else round(k_std, 4),
    )


def kalibrasyon_ciz(kare: np.ndarray, kal: YolKalibrasyonu, uzakliklar=(15, 20, 30, 40, 60, 80)) -> np.ndarray:
    """Kalibrasyonu görsel olarak doğrulamak için şerit ve mesafe ızgarası çizer."""
    cikti = kare.copy()
    for taraf in ("sol", "sag"):
        if kal.serit_adedi(taraf) == 0:
            continue
        n_serit = kal.serit_adedi(taraf)
        for n in range(n_serit + 1):
            p = kal.sinir_cizgisi(taraf, n, min(uzakliklar), max(uzakliklar))
            cv2.polylines(cikti, [np.int32(np.rint(p))], False, (0, 255, 0), 2, cv2.LINE_AA)
        for z in uzakliklar:
            a = kal.goruntu_noktasi(z, kal.sinir_yanal(taraf, 0, z), taraf)
            b = kal.goruntu_noktasi(z, kal.sinir_yanal(taraf, n_serit, z), taraf)
            cv2.line(cikti, tuple(map(int, a)), tuple(map(int, b)), (255, 0, 255), 2)
            if taraf == "sag":
                cv2.putText(cikti, f"{z} m", (int(b[0]) + 8, int(b[1]) + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 255), 2)
    cv2.circle(cikti, (int(kal.kacis_x), int(kal.ufuk_y)), 8, (0, 0, 255), -1)
    return cikti
