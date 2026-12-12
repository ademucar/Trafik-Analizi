"""Matematiksel trafik akışı modeli.

Bu modül görüntü işleme katmanından gelen ham sayımları trafik mühendisliği
büyüklüklerine dönüştürür:

* Akım (q)       : BAE/sa/şerit   - sayım çizgisinden geçen araçlar
* Yoğunluk (k)   : BAE/km/şerit   - ölçüm bölgesindeki ortalama araç sayısı
* Hız (v)        : km/sa          - temel bağıntı  v = q / k  (Edie tanımları)
* Hizmet düzeyi  : A-F            - HCM temel otoyol kesimi yoğunluk eşikleri
* Greenshields   : v = v_s (1 - k / k_t)  doğrusal hız-yoğunluk modeli,
                   en küçük kareler ile kalibre edilir.

Fonksiyonların hepsi saf (yan etkisiz) olduğu için birim testleriyle
doğrulanabilir.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Mapping, Sequence

import numpy as np

from .ayarlar import BINEK_ARAC_ESDEGERI

MIL_KM = 1.609344

# HCM 7. baskı, temel otoyol kesimi: yoğunluk üst sınırları (BAE/mil/şerit)
_HCM_ESIKLERI_MIL = (("A", 11), ("B", 18), ("C", 26), ("D", 35), ("E", 45))
# Aynı eşikler BAE/km/şerit cinsinden
HIZMET_DUZEYI_ESIKLERI: tuple[tuple[str, float], ...] = tuple(
    (harf, esik / MIL_KM) for harf, esik in _HCM_ESIKLERI_MIL
)

HIZMET_DUZEYI_ACIKLAMA = {
    "A": "Serbest akış: sürücüler hızını ve şeridini özgürce seçer.",
    "B": "Makul serbest akış: manevra kabiliyeti hafifçe kısıtlı.",
    "C": "Kararlı akış: şerit değiştirmek dikkat gerektirir.",
    "D": "Kararlılığa yakın akış: hız düşmeye başlar, konfor azalır.",
    "E": "Kapasite düzeyi: küçük aksaklıklar kuyruk oluşturur.",
    "F": "Zorlanmış akış: dur-kalk trafik, kuyruk.",
}


def bae_toplami(sinif_sayilari: Mapping[str, float]) -> float:
    """Sınıf bazlı araç sayılarını binek araç eşdeğerine (BAE) çevirir."""
    return float(
        sum(BINEK_ARAC_ESDEGERI.get(sinif, 1.0) * adet for sinif, adet in sinif_sayilari.items())
    )


def akim(bae: float, sure_sn: float, serit_sayisi: int) -> float:
    """Saatlik şerit başına akım (BAE/sa/şerit)."""
    if sure_sn <= 0 or serit_sayisi <= 0:
        raise ValueError("Süre ve şerit sayısı pozitif olmalıdır.")
    return bae * 3600.0 / sure_sn / serit_sayisi


def yogunluk(ortalama_bae: float, bolge_uzunlugu_m: float, serit_sayisi: int) -> float:
    """Şerit başına yoğunluk (BAE/km/şerit).

    ``ortalama_bae``: ölçüm bölgesinde aynı anda bulunan ortalama araç
    sayısıdır (kareler üzerinden zaman ortalaması).
    """
    if bolge_uzunlugu_m <= 0 or serit_sayisi <= 0:
        raise ValueError("Bölge uzunluğu ve şerit sayısı pozitif olmalıdır.")
    return ortalama_bae / (bolge_uzunlugu_m / 1000.0) / serit_sayisi


def ortalama_hiz(q: float, k: float) -> float | None:
    """Uzay ortalama hızı v = q / k (km/sa). Yoğunluk sıfırsa tanımsızdır."""
    if k <= 1e-9:
        return None
    return q / k


def hizmet_duzeyi(k: float) -> str:
    """Yoğunluğa (BAE/km/şerit) göre HCM hizmet düzeyi harfi."""
    for harf, esik in HIZMET_DUZEYI_ESIKLERI:
        if k <= esik:
            return harf
    return "F"


def doluluk_orani(q: float, kapasite: float) -> float:
    """Hacim / kapasite (v/c) oranı."""
    return q / kapasite if kapasite > 0 else float("nan")


@dataclass
class GreenshieldsModeli:
    """v = v_s - (v_s / k_t) * k doğrusal modeli."""

    serbest_hiz: float      # v_s (km/sa)
    sikisik_yogunluk: float  # k_t (BAE/km/şerit)
    r_kare: float
    gozlem_sayisi: int

    @property
    def kapasite(self) -> float:
        """Teorik en büyük akım q_max = v_s * k_t / 4."""
        return self.serbest_hiz * self.sikisik_yogunluk / 4.0

    @property
    def kritik_yogunluk(self) -> float:
        return self.sikisik_yogunluk / 2.0

    def hiz(self, k: float | np.ndarray) -> float | np.ndarray:
        return np.maximum(self.serbest_hiz * (1 - np.asarray(k) / self.sikisik_yogunluk), 0)

    def akim(self, k: float | np.ndarray) -> float | np.ndarray:
        return np.asarray(k) * self.hiz(k)


def greenshields_uydur(
    yogunluklar: Sequence[float], hizlar: Sequence[float]
) -> GreenshieldsModeli | None:
    """Hız-yoğunluk gözlemlerine en küçük kareler ile doğru uydurur.

    En az 3 gözlem ve negatif eğim gerekir; aksi halde fiziksel olarak
    anlamlı bir model kurulamaz ve ``None`` döner.
    """
    k = np.asarray(yogunluklar, dtype=float)
    v = np.asarray(hizlar, dtype=float)
    gecerli = np.isfinite(k) & np.isfinite(v) & (k > 0) & (v > 0)
    k, v = k[gecerli], v[gecerli]
    if len(k) < 3 or np.ptp(k) < 1e-6:
        return None

    egim, kesen = np.polyfit(k, v, 1)
    if egim >= 0 or kesen <= 0:
        return None

    tahmin = kesen + egim * k
    ss_res = float(np.sum((v - tahmin) ** 2))
    ss_top = float(np.sum((v - v.mean()) ** 2))
    r2 = 1 - ss_res / ss_top if ss_top > 0 else 0.0
    return GreenshieldsModeli(
        serbest_hiz=float(kesen),
        sikisik_yogunluk=float(-kesen / egim),
        r_kare=r2,
        gozlem_sayisi=int(len(k)),
    )


def hata_olculeri(gercek: Iterable[float], tahmin: Iterable[float]) -> dict[str, float]:
    """Sayım doğrulaması için MAE, MAPE ve toplam doğruluk."""
    g = np.asarray(list(gercek), dtype=float)
    t = np.asarray(list(tahmin), dtype=float)
    if len(g) == 0 or len(g) != len(t):
        raise ValueError("Gerçek ve tahmin dizileri aynı uzunlukta ve boş olmamalı.")
    mutlak = np.abs(g - t)
    sifirdan_farkli = g > 0
    mape = float(np.mean(mutlak[sifirdan_farkli] / g[sifirdan_farkli]) * 100) if sifirdan_farkli.any() else float("nan")
    toplam_g = g.sum()
    return {
        "mae": float(mutlak.mean()),
        "mape": mape,
        "toplam_dogruluk": float(1 - abs(toplam_g - t.sum()) / toplam_g) * 100 if toplam_g > 0 else float("nan"),
        "segment_dogrulugu": float(np.mean(1 - np.minimum(mutlak[sifirdan_farkli] / g[sifirdan_farkli], 1)) * 100)
        if sifirdan_farkli.any()
        else float("nan"),
    }
