"""Araç izlerinden yön, hız, şerit, sanal çizgi geçişi ve anomali çıkaran saf mantık.

Bu katman görüntüden bağımsızdır: yalnızca iz numarası, zaman ve yol
düzlemindeki metrik konumu (Z: kameradan uzaklık, yanal: iç kenardan uzaklık)
alır. Bu sayede birim testleriyle doğrulanabilir.

Kamera yol doğrultusuna bakar. Hangi taşıt yolunun kameraya yaklaştığı
(``gelen``, Z azalır) kalibrasyondan gelir: sağdan akan trafikte sol taşıt yolu,
soldan akan trafikte (ör. İngiltere) sağ taşıt yolu yaklaşan yöndür.
"""

from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass, field

import numpy as np

TARAF_YON = {"sol": "gelen", "sag": "giden"}   # sağdan akan trafik için varsayılan


@dataclass
class Nokta:
    kare: int
    zaman: float
    z: float
    yanal: float
    taraf: str


@dataclass
class Iz:
    """Tek bir aracın takip geçmişi."""

    iz_id: int
    noktalar: deque = field(default_factory=lambda: deque(maxlen=45))
    siniflar: Counter = field(default_factory=Counter)
    guven_toplam: float = 0.0
    guven_adet: int = 0
    sayildi: bool = False
    # şerit takibi
    kararli_serit: int | None = None
    aday_serit: int | None = None
    aday_sure: int = 0
    # anomali durumları
    dusuk_hiz_baslangic: float | None = None
    duran_bildirildi: bool = False
    ters_bildirildi: bool = False

    def ekle(self, nokta: Nokta, sinif: str, guven: float) -> None:
        self.noktalar.append(nokta)
        self.siniflar[sinif] += 1
        self.guven_toplam += guven
        self.guven_adet += 1

    @property
    def son(self) -> Nokta:
        return self.noktalar[-1]

    @property
    def sinif(self) -> str:
        """Çoğunluk oylaması: model tek karede otomobili kamyon sanabilir."""
        return self.siniflar.most_common(1)[0][0] if self.siniflar else "otomobil"

    @property
    def ortalama_guven(self) -> float:
        return self.guven_toplam / self.guven_adet if self.guven_adet else 0.0

    @property
    def taraf(self) -> str:
        return Counter(n.taraf for n in self.noktalar).most_common(1)[0][0]

    def hiz(self, pencere_sn: float = 0.8, min_nokta: int = 6) -> float | None:
        """Son ``pencere_sn`` saniyedeki Z(t) doğrusuna EKK ile eğim: km/sa."""
        if len(self.noktalar) < min_nokta:
            return None
        son_t = self.noktalar[-1].zaman
        secim = [n for n in self.noktalar if son_t - n.zaman <= pencere_sn]
        if len(secim) < min_nokta:
            return None
        t = np.array([n.zaman for n in secim])
        z = np.array([n.z for n in secim])
        if np.ptp(t) < 0.25:
            return None
        egim = np.polyfit(t, z, 1)[0]
        return float(abs(egim) * 3.6)

    def yanal_medyan(self, adet: int = 5) -> float:
        return float(np.median([n.yanal for n in list(self.noktalar)[-adet:]]))

    def z_medyan(self, adet: int = 5) -> float:
        return float(np.median([n.z for n in list(self.noktalar)[-adet:]]))


@dataclass
class GecisOlayi:
    kare: int
    zaman: float
    iz_id: int
    yon: str
    taraf: str
    serit: int | None
    sinif: str
    hiz: float | None
    guven: float
    supheli: bool


@dataclass
class AnomaliOlayi:
    kare: int
    zaman: float
    iz_id: int
    tur: str            # "serit_degistirme" | "ters_yon" | "duran_arac"
    yon: str
    detay: str


class IzYoneticisi:
    """Tüm izleri günceller; geçiş, şerit değiştirme ve anomali olaylarını üretir.

    * Geçiş: iz, Z = ``cizgi_z`` mesafesini kestiğinde bir kez sayılır
      (``cizgi_z`` kare kare güncellenebilir; bkz. ``analizci.KayanBolge``).
      Aracın yerdeki hareket yönü taraf ile çelişirse (ör. sağ yolda
      yaklaşan araç) olay 'şüpheli' işaretlenir.
    * Şerit değiştirme: araç en az ``kararlilik`` kare boyunca yeni şeritte
      kalırsa kabul edilir (sınır üzerinde titreşen kutular yanlış alarm vermez).
    * Ters yön: taraftaki beklenen yöne ters, en az ``ters_metre`` hareket.
    * Duran araç: ``duran_sn`` saniye boyunca hız < ``duran_hiz`` km/sa.
    """

    def __init__(
        self,
        cizgi_z: float,
        serit_fn,
        gecerli_z: tuple[float, float] = (12.0, 75.0),
        kararlilik: int = 8,
        ters_metre: float = 6.0,
        duran_hiz: float = 5.0,
        duran_sn: float = 3.0,
        yon_fn=None,
    ):
        import inspect

        self.cizgi_z = cizgi_z
        # serit_fn(yanal), serit_fn(yanal, taraf) ya da serit_fn(yanal, taraf, z): taşıt yollarının
        # şerit sayısı farklı olabilir; z verilirse şerit, gerçek çizgilerin o uzaklıktaki yerine göre bulunur
        arguman = len(inspect.signature(serit_fn).parameters)
        self.serit_fn = (serit_fn if arguman >= 3 else (lambda yanal, taraf, z: serit_fn(yanal, taraf)) if arguman == 2
                         else (lambda yanal, taraf, z: serit_fn(yanal)))
        self.yon_fn = yon_fn or TARAF_YON.get
        self.gecerli_z = gecerli_z
        self.kararlilik = kararlilik
        self.ters_metre = ters_metre
        self.duran_hiz = duran_hiz
        self.duran_sn = duran_sn
        self.izler: dict[int, Iz] = {}

    def guncelle(
        self, kare: int, zaman: float, iz_id: int, z: float, yanal: float, taraf: str, sinif: str, guven: float
    ) -> tuple[GecisOlayi | None, list[AnomaliOlayi]]:
        iz = self.izler.get(iz_id)
        if iz is None:
            iz = self.izler[iz_id] = Iz(iz_id)
        onceki_z = iz.son.z if iz.noktalar else None
        iz.ekle(Nokta(kare, zaman, z, yanal, taraf), sinif, guven)

        anomaliler: list[AnomaliOlayi] = []
        gecerli = self.gecerli_z[0] <= z <= self.gecerli_z[1]
        if gecerli:
            anomaliler += self._serit_takibi(iz, kare, zaman)
            anomaliler += self._ters_yon(iz, kare, zaman)
            anomaliler += self._duran(iz, kare, zaman)

        gecis = None
        if onceki_z is not None and not iz.sayildi:
            if onceki_z > self.cizgi_z >= z or onceki_z < self.cizgi_z <= z:
                # Yön, çizgiyi kesiş yönünden değil aracın yerdeki hareketinden alınır: hareket
                # eden kamerada sayım çizgisi de kamerayla ilerler ve kameradan yavaş giden araç
                # çizgiyi geriye doğru keser. Sabit kamerada ikisi aynıdır.
                kesisme = "gelen" if z - iz.noktalar[0].z < 0 else "giden"
            else:
                kesisme = None
            if kesisme:
                iz.sayildi = True
                beklenen = self.yon_fn(iz.taraf)
                gecis = GecisOlayi(
                    kare=kare, zaman=zaman, iz_id=iz_id, yon=kesisme, taraf=iz.taraf,
                    serit=self.serit_fn(iz.yanal_medyan(), iz.taraf, iz.z_medyan()), sinif=iz.sinif, hiz=iz.hiz(),
                    guven=iz.ortalama_guven, supheli=kesisme != beklenen,
                )
        return gecis, anomaliler

    # ------------------------------------------------------------ kurallar
    def _serit_takibi(self, iz: Iz, kare: int, zaman: float) -> list[AnomaliOlayi]:
        serit = self.serit_fn(iz.yanal_medyan(3), iz.taraf, iz.z_medyan(3))
        if serit is None:
            return []
        if iz.kararli_serit is None:
            if serit == iz.aday_serit:
                iz.aday_sure += 1
            else:
                iz.aday_serit, iz.aday_sure = serit, 1
            if iz.aday_sure >= self.kararlilik:
                iz.kararli_serit = serit
            return []
        if serit == iz.kararli_serit:
            iz.aday_serit, iz.aday_sure = None, 0
            return []
        if serit == iz.aday_serit:
            iz.aday_sure += 1
        else:
            iz.aday_serit, iz.aday_sure = serit, 1
        if iz.aday_sure >= self.kararlilik:
            eski = iz.kararli_serit
            iz.kararli_serit, iz.aday_serit, iz.aday_sure = serit, None, 0
            return [AnomaliOlayi(kare, zaman, iz.iz_id, "serit_degistirme", self.yon_fn(iz.taraf), f"{eski} → {serit}")]
        return []

    def _ters_yon(self, iz: Iz, kare: int, zaman: float) -> list[AnomaliOlayi]:
        if iz.ters_bildirildi or len(iz.noktalar) < 10:
            return []
        dz = iz.son.z - iz.noktalar[0].z
        beklenen = self.yon_fn(iz.taraf)
        ters = (beklenen == "gelen" and dz > self.ters_metre) or (beklenen == "giden" and dz < -self.ters_metre)
        if ters:
            iz.ters_bildirildi = True
            return [AnomaliOlayi(kare, zaman, iz.iz_id, "ters_yon", beklenen,
                                 f"{iz.taraf} yolda beklenenin tersine {abs(dz):.0f} m hareket")]
        return []

    def _duran(self, iz: Iz, kare: int, zaman: float) -> list[AnomaliOlayi]:
        hiz = iz.hiz()
        if hiz is None or iz.duran_bildirildi:
            return []
        if hiz < self.duran_hiz:
            if iz.dusuk_hiz_baslangic is None:
                iz.dusuk_hiz_baslangic = zaman
            elif zaman - iz.dusuk_hiz_baslangic >= self.duran_sn:
                iz.duran_bildirildi = True
                return [AnomaliOlayi(kare, zaman, iz.iz_id, "duran_arac", self.yon_fn(iz.taraf),
                                     f"{self.duran_sn:.0f} sn'den uzun süre duruyor (Z = {iz.son.z:.0f} m)")]
        else:
            iz.dusuk_hiz_baslangic = None
        return []

    def temizle(self, guncel_kare: int, zaman_asimi: int = 90) -> None:
        """Uzun süredir görülmeyen izleri bellekten siler."""
        eski = [i for i, iz in self.izler.items() if guncel_kare - iz.son.kare > zaman_asimi]
        for i in eski:
            del self.izler[i]


def takip_araliklari(zamanlar: list[float]) -> list[float | None]:
    """Aynı şeritte ardışık geçişler arasındaki zaman aralığı (headway, sn).

    İlk aracın önünde ölçülmüş araç olmadığı için None döner.
    """
    sirali = sorted(zamanlar)
    return [None] + [b - a for a, b in zip(sirali, sirali[1:])]
