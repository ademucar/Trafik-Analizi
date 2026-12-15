"""Kamera hareketi telafisi (görüntü sabitleme).

Video elde tutulan bir kamerayla çekildiği için kamera hem titreşiyor hem de
zaman zaman eğiliyor. Her kare, ORB öznitelikleri ve RANSAC ile kestirilen
bir homografiyle referans kareye hizalanır. Böylece kalibrasyon (yalnızca
referans karede yapılır) bütün videoda geçerli kalır.

Kamera yalnızca döndüğünde (sabit noktadan eğilme/kaydırma) iki kare
arasındaki ilişki tam olarak bir homografidir; bu yüzden yöntem derinlik
farkından etkilenmez.

Hizalama iki aşamalıdır:

1. **Kaba hizalama (ORB + RANSAC).** Yalnızca ilk karede veya ince hizalama
   başarısız olduğunda çalışır. Öznitelik eşleştirme her kareyi bağımsız
   çözdüğü için birkaç piksellik gürültü içerir; tek başına kullanıldığında
   çizgiler titrer.
2. **İnce hizalama (Lucas–Kanade, alt piksel).** Kare, önceki karenin
   homografisiyle referansa bükülür; referanstaki köşe noktalarının kalan
   küçük kayması optik akışla alt piksel hassasiyette ölçülür, ileri–geri
   tutarlılık denetiminden geçen noktalarla düzeltme homografisi kestirilir.
   Ölçüm her zaman doğrudan referansa yapıldığı için hata birikmez (kayma
   olmaz); önceki kare yalnızca başlangıç tahminidir.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class HizalamaSonucu:
    h: np.ndarray        # kare -> referans homografisi (tam çözünürlük)
    basarili: bool       # yeterli eşleşme bulundu mu
    eslesme: int         # RANSAC iç nokta sayısı
    kayma: float         # önceki kareye göre görüntü merkezinin kayması (px)
    sapma: float         # referansa göre görüntü merkezinin kayması (px)


class GoruntuSabitleyici:
    def __init__(self, referans: np.ndarray, genislik: int = 960, oznitelik: int = 3000, min_eslesme: int = 25,
                 ince_genislik: int = 960, ince_nokta: int = 400, ince_esik: float = 1.0,
                 maske: np.ndarray | None = None):
        """``maske``: referans karede öznitelik aranabilecek bölge (255) — araçlar 0 yapılır.

        Araçların üstündeki noktalar kullanılırsa, özellikle sıkışık trafikte bütün araçlar
        aynı yöne ilerlediği için RANSAC araç hareketini kamera hareketi sanabilir.
        """
        # Kaba aşama (ORB)
        self.olcek = genislik / referans.shape[1]
        self.genislik = genislik
        self.orb = cv2.ORB_create(oznitelik, fastThreshold=12)
        self.eslestirici = cv2.BFMatcher(cv2.NORM_HAMMING)
        self.min_eslesme = min_eslesme
        self.merkez = np.array([[[referans.shape[1] / 2, referans.shape[0] / 2]]], np.float32)
        ref_gri = self._gri(referans)
        self.ref_kp, self.ref_desc = self.orb.detectAndCompute(ref_gri, self._maske(maske, ref_gri.shape))
        self.son_h = np.eye(3)
        self._onceki_merkez = self.merkez[0, 0].copy()
        s = self.olcek
        self._S = np.diag([s, s, 1.0])
        self._S_ters = np.diag([1 / s, 1 / s, 1.0])

        # İnce aşama (Lucas–Kanade)
        self.ince_olcek = ince_genislik / referans.shape[1]
        s2 = self.ince_olcek
        self._S2 = np.diag([s2, s2, 1.0])
        self._S2_ters = np.diag([1 / s2, 1 / s2, 1.0])
        self.ref_ince = self._gri(referans, s2)
        self.ince_boyut = (self.ref_ince.shape[1], self.ref_ince.shape[0])
        p = cv2.goodFeaturesToTrack(self.ref_ince, ince_nokta, 0.01, 12, blockSize=7,
                                    mask=self._maske(maske, self.ref_ince.shape))
        self.ref_noktalar = (p if p is not None else np.zeros((0, 1, 2))).reshape(-1, 1, 2).astype(np.float32)
        self.ince_esik = ince_esik
        self.ince_min = max(30, len(self.ref_noktalar) // 8)
        self._lk = dict(winSize=(21, 21), maxLevel=2,
                        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))
        self._tahmin: np.ndarray | None = None
        self.kaba_sayisi = 0  # ORB'a başvurulan kare sayısı (tanı amaçlı)
        # Hareket eden kamera (dron, yürüyen kişi) için anahtar kare: görüntü referanstan çok
        # uzaklaşınca ORB ile doğrudan eşleşme kopar; kare son anahtar kareye hizalanıp iki
        # dönüşüm zincirlenir ve sonuç referansa Lucas–Kanade ile doğrulanır. Sabit ya da
        # titreyen kamerada doğrudan hizalama başardığı için kullanılmaz.
        self._kare_orb = None
        self._anahtar: tuple | None = None       # (kp, desc, anahtar -> referans homografisi)
        self._basari_sayaci = 0
        self.zincir_sayisi = 0

    @staticmethod
    def _maske(maske: np.ndarray | None, sekil: tuple) -> np.ndarray | None:
        """Maskeyi verilen görüntü boyutuna (yükseklik, genişlik) getirir."""
        if maske is None:
            return None
        return cv2.resize(maske, (sekil[1], sekil[0]), interpolation=cv2.INTER_NEAREST)

    def _gri(self, kare: np.ndarray, olcek: float | None = None) -> np.ndarray:
        o = self.olcek if olcek is None else olcek
        kucuk = cv2.resize(kare, None, fx=o, fy=o, interpolation=cv2.INTER_AREA)
        return cv2.cvtColor(kucuk, cv2.COLOR_BGR2GRAY)

    def _eslestir(self, kp, desc, hedef_kp, hedef_desc) -> tuple[np.ndarray | None, int]:
        """İki ORB kümesi arasında RANSAC homografisi (tam çözünürlük) ve iç nokta sayısı."""
        if desc is None or hedef_desc is None or len(kp) < self.min_eslesme:
            return None, 0
        eslesmeler = self.eslestirici.knnMatch(desc, hedef_desc, k=2)
        iyi = [m for m, *n in eslesmeler if n and m.distance < 0.75 * n[0].distance]
        if len(iyi) < self.min_eslesme:
            return None, 0
        kaynak = np.float32([kp[m.queryIdx].pt for m in iyi])
        hedef = np.float32([hedef_kp[m.trainIdx].pt for m in iyi])
        h_kucuk, maske = cv2.findHomography(kaynak, hedef, cv2.RANSAC, 3.0)
        if h_kucuk is None or int(maske.sum()) < self.min_eslesme:
            return None, 0
        return self._S_ters @ h_kucuk @ self._S, int(maske.sum())

    def _kare_oznitelikleri(self, kare: np.ndarray, arac_kutulari) -> tuple:
        """Karenin ORB öznitelikleri; araç kutuları (%15 genişletilmiş) maskelenir."""
        gri = self._gri(kare)
        maske = None
        if arac_kutulari is not None and len(arac_kutulari):
            maske = np.full(gri.shape, 255, np.uint8)
            for x1, y1, x2, y2 in np.asarray(arac_kutulari, float) * self.olcek:
                gx, gy = 0.15 * (x2 - x1), 0.15 * (y2 - y1)
                maske[max(0, int(y1 - gy)):int(y2 + gy) + 1, max(0, int(x1 - gx)):int(x2 + gx) + 1] = 0
        return self.orb.detectAndCompute(gri, maske)

    def _kaba(self, kare: np.ndarray, arac_kutulari=None) -> tuple[np.ndarray | None, int]:
        """ORB + RANSAC ile kare -> referans homografisi (birkaç piksel hassasiyet)."""
        self._kare_orb = self._kare_oznitelikleri(kare, arac_kutulari)
        return self._eslestir(*self._kare_orb, self.ref_kp, self.ref_desc)

    def _makul(self, h: np.ndarray, boyut: tuple[int, int]) -> bool:
        """Homografi kareyi dışbükey ve makul büyüklükte bir dörtgene mi götürüyor?"""
        w, y = boyut
        kose = np.float32([[[0, 0]], [[w, 0]], [[w, y]], [[0, y]]])
        q = cv2.perspectiveTransform(kose, h).reshape(-1, 2)
        if not cv2.isContourConvex(q.astype(np.float32)):
            return False
        oran = cv2.contourArea(q) / float(w * y)
        return 0.03 < oran < 30.0   # ileri uçan kamerada kare referansın uzak, küçük bir bölgesine düşer

    def _ince(self, kare: np.ndarray, h_bas: np.ndarray) -> tuple[np.ndarray | None, int]:
        """Başlangıç homografisini Lucas–Kanade ile alt piksel hassasiyete inceltir."""
        if len(self.ref_noktalar) < self.ince_min:
            return None, 0
        hk = self._S2 @ h_bas @ self._S2_ters
        bukuk = cv2.warpPerspective(self._gri(kare, self.ince_olcek), hk, self.ince_boyut)
        p1, st1, _ = cv2.calcOpticalFlowPyrLK(self.ref_ince, bukuk, self.ref_noktalar, None, **self._lk)
        p0, st0, _ = cv2.calcOpticalFlowPyrLK(bukuk, self.ref_ince, p1, None, **self._lk)
        geri_hata = np.linalg.norm(p0 - self.ref_noktalar, axis=2)[:, 0]
        iyi = (st1[:, 0] == 1) & (st0[:, 0] == 1) & (geri_hata < 0.5)
        if iyi.sum() < self.ince_min:
            return None, 0
        duzeltme, maske = cv2.findHomography(p1[iyi], self.ref_noktalar[iyi], cv2.RANSAC, self.ince_esik)
        if duzeltme is None or int(maske.sum()) < self.ince_min:
            return None, 0
        return self._S2_ters @ duzeltme @ hk @ self._S2, int(maske.sum())

    def hizala(self, kare: np.ndarray, arac_kutulari=None) -> HizalamaSonucu:
        """Kareyi referansa hizalar. ``arac_kutulari`` (x1, y1, x2, y2; tam çözünürlük)
        verilirse araçlar öznitelik aramasından çıkarılır: hareketli araçlar kamera hareketi
        sanılmaz ve anahtar kare yalnızca sabit sahneden öznitelik taşır."""
        self._kare_orb = None   # bu karenin ORB öznitelikleri (yalnızca gerekirse hesaplanır)
        h, ic = (None, 0) if self._tahmin is None else self._ince(kare, self._tahmin)
        if h is None:  # ilk kare, ani hareket veya kapanma: önce kaba hizala
            self.kaba_sayisi += 1
            kaba, kaba_ic = self._kaba(kare, arac_kutulari)
            if kaba is not None:
                h, ic = self._ince(kare, kaba)
                if h is None:
                    h, ic = kaba, kaba_ic
            elif self._anahtar is not None:
                # Anahtar kare üzerinden zincir: önce referansa Lucas–Kanade ile inceltilir
                # (başarırsa hata birikmez). Referansın gördüğü sahne kadrajdan çıkmışsa
                # (ileri uçan dron) zincir, dönüşüm geometrik olarak makulse olduğu gibi kullanılır.
                h_anahtar, ic = self._eslestir(*self._kare_orb, self._anahtar[0], self._anahtar[1])
                if h_anahtar is not None:
                    zincir = self._anahtar[2] @ h_anahtar
                    h, ic2 = self._ince(kare, zincir)
                    if h is not None:
                        ic = ic2
                    elif self._makul(zincir, (kare.shape[1], kare.shape[0])):
                        h = zincir
                    if h is not None:
                        self.zincir_sayisi += 1

        basarili = h is not None
        if basarili:
            self.son_h = h
            self._basari_sayaci += 1
            if self._basari_sayaci % 10 == 0 or self._anahtar is None:   # anahtar kareyi tazele
                if self._kare_orb is None:
                    self._kare_orb = self._kare_oznitelikleri(kare, arac_kutulari)
                self._anahtar = (*self._kare_orb, h.copy())
        self._tahmin = h  # başarısızsa bir sonraki kare yeniden kaba hizalanır
        merkez = cv2.perspectiveTransform(self.merkez, self.son_h)[0, 0]
        kayma = float(np.linalg.norm(merkez - self._onceki_merkez))
        self._onceki_merkez = merkez
        sapma = float(np.linalg.norm(merkez - self.merkez[0, 0]))
        return HizalamaSonucu(self.son_h.copy(), basarili, ic, kayma, sapma)
