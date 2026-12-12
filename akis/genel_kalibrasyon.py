"""Videodan bağımsız (genel) otomatik yol kalibrasyonu.

İlk kalibrasyon yöntemi tek bir videoya göre yazılmıştı: sarı kenar
çizgileri, yön başına 4 şerit, sağdan akan trafik ve ABD kesikli çizgi
standardı varsayılıyordu. Bu modül aynı geometrik modeli (bkz.
``kalibrasyon.YolKalibrasyonu``) bu varsayımlar olmadan, videonun kendisinden
kurar. Kullanılan tek varsayım, kameranın düz bir yol kesimine yol
doğrultusunda baktığıdır.

Adımlar:
  1. **Araç izleri.** Videonun bir bölümünde YOLO + ByteTrack çalıştırılır;
     her aracın yola değen noktası (kutunun alt ortası) sabitlenmiş referans
     karede toplanır.
  2. **Kaçış noktası.** Araçlar şeritlere paralel gittiği için izlerin
     doğruları tek bir noktada kesişir (RANSAC). Arka plandaki uzun şerit
     çizgileri (beyaz ya da sarı) bu noktayı alt piksele kadar inceltir.
  3. **Taşıt yolları ve yön.** Kaçış noktasına göre eğim s = (x−x_k)/(y−y_u)
     yanal konumla orantılıdır. Yaklaşan ve uzaklaşan araçların eğim
     dağılımları iki taşıt yolunu ve trafiğin soldan mı sağdan mı aktığını
     verir (İngiltere'de soldan akar).
  4. **Şeritler ve yanal ölçek.** Arka plandaki şerit çizgileri eğim
     ekseninde tepeler oluşturur; ardışık tepe aralığı bir şerit genişliğidir.
     Şerit genişliği (varsayılan 3,65 m) bilindiğinden yanal ölçek L bulunur.
  5. **Boyuna ölçek K.** İki bağımsız kaynak birlikte kullanılır:
       * Araç boyutları: kutu yüksekliğinin uzaklıkla değişimi, ortalama
         otomobil ölçüleri üzerinden K'yı kaba (±%15) verir.
       * Kesikli şerit çizgileri: periyotları K'yı çok hassas verir ama
         periyot ülkeye göre değişir (ABD 12,19 m, İngiltere 9 m, Almanya
         18 m ...). Araç tahminine en yakın standart seçilir.
     Kesikli çizgi bulunamazsa araç tahmini kullanılır ve güven "düşük"
     olarak işaretlenir.
  6. **Ölçüm aralığı.** Araçların güvenilir biçimde görüldüğü uzaklık aralığı
     izlerden çıkarılır; sayım çizgisi ve yoğunluk bölgesi buna göre konur.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .kamera import GoruntuSabitleyici
from .yol import cv2_yolu

OTOMOBIL = 2
ARAC_SINIFLARI = [2, 3, 5, 7]


@dataclass
class IzVerisi:
    """Bir aracın referans karedeki (sabitlenmiş) gözlemleri."""

    iz_id: int
    sinif: list[int] = field(default_factory=list)
    zaman: list[float] = field(default_factory=list)
    x: list[float] = field(default_factory=list)       # yola değen nokta (kutu alt ortası)
    y: list[float] = field(default_factory=list)
    genislik: list[float] = field(default_factory=list)
    yukseklik: list[float] = field(default_factory=list)
    kenarda: list[bool] = field(default_factory=list)  # kutu görüntü kenarına değiyor mu

    def dizi(self, ad: str) -> np.ndarray:
        return np.asarray(getattr(self, ad), dtype=float)

    @property
    def otomobil_mu(self) -> bool:
        return bool(self.sinif) and max(set(self.sinif), key=self.sinif.count) == OTOMOBIL


def iz_topla(video_yolu: str | Path, model, en_fazla_sn: float = 60.0, hedef_fps: float = 10.0,
             imgsz: int = 640, arka_plan_adedi: int = 31, ilerleme=None):
    """Video başından en çok ``en_fazla_sn`` saniyeyi işler.

    Döndürür: (izler, referans kare, araçsız arka plan, işlenen kare sayısı)
    """
    video = cv2.VideoCapture(cv2_yolu(video_yolu))
    ok, referans = video.read()
    if not ok:
        raise FileNotFoundError(f"Video okunamadı: {video_yolu}")
    fps = video.get(cv2.CAP_PROP_FPS) or 30.0
    toplam = int(video.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    son = min(toplam, int(en_fazla_sn * fps))
    adim = max(1, int(round(fps / hedef_fps)))
    h, w = referans.shape[:2]
    sabitleyici = GoruntuSabitleyici(referans)
    arka_kareler: list[np.ndarray] = []
    arka_adim = max(1, (son // adim) // arka_plan_adedi)

    video.set(cv2.CAP_PROP_POS_FRAMES, 0)
    model.predictor = None
    izler: dict[int, IzVerisi] = {}
    no, islenen = -1, 0
    while no + 1 < son:
        ok, kare = video.read()
        if not ok:
            break
        no += 1
        if no % adim:
            continue
        hz = sabitleyici.hizala(kare)
        if islenen % arka_adim == 0 and hz.basarili:
            arka_kareler.append(cv2.warpPerspective(kare, hz.h, (w, h)))
        islenen += 1
        sonuc = model.track(kare, persist=True, tracker="bytetrack.yaml", conf=0.3, imgsz=imgsz,
                            classes=ARAC_SINIFLARI, verbose=False)[0]
        kutular = sonuc.boxes
        if kutular is None or kutular.id is None or not len(kutular) or not hz.basarili:
            continue
        xyxy = kutular.xyxy.cpu().numpy()
        kimlik = kutular.id.cpu().numpy().astype(int)
        sinif = kutular.cls.cpu().numpy().astype(int)
        # alt-orta, alt-sol, alt-sağ ve üst-orta noktaları referans kareye taşınır
        nokta = np.concatenate([
            np.stack([(xyxy[:, 0] + xyxy[:, 2]) / 2, xyxy[:, 3]], 1),
            np.stack([xyxy[:, 0], xyxy[:, 3]], 1),
            np.stack([xyxy[:, 2], xyxy[:, 3]], 1),
            np.stack([(xyxy[:, 0] + xyxy[:, 2]) / 2, xyxy[:, 1]], 1),
        ]).astype(np.float32)
        ref = cv2.perspectiveTransform(nokta.reshape(-1, 1, 2), hz.h).reshape(4, -1, 2)
        for i, iz_id in enumerate(kimlik):
            iz = izler.setdefault(int(iz_id), IzVerisi(int(iz_id)))
            x1, y1, x2, y2 = xyxy[i]
            iz.sinif.append(int(sinif[i]))
            iz.zaman.append(no / fps)
            iz.x.append(float(ref[0, i, 0]))
            iz.y.append(float(ref[0, i, 1]))
            iz.genislik.append(float(np.hypot(*(ref[2, i] - ref[1, i]))))
            iz.yukseklik.append(float(ref[0, i, 1] - ref[3, i, 1]))
            iz.kenarda.append(bool(y2 >= h - 3 or x1 <= 2 or x2 >= w - 3 or y1 <= 2))
        if ilerleme and islenen % 20 == 0:
            ilerleme(min(no / son, 1.0), f"Kalibrasyon için araç izleri toplanıyor ({no}/{son} kare)")
    video.release()
    zemin = np.median(np.stack(arka_kareler), axis=0).astype(np.uint8) if len(arka_kareler) >= 5 else referans
    return list(izler.values()), referans, zemin, islenen


# ================================================================ kaçış noktası
def _dogru_kesisimi(n: np.ndarray, c: np.ndarray, w: np.ndarray) -> np.ndarray | None:
    """Σ w·(n·p + c)² en küçük olan p noktası (doğrular n·p + c = 0 biçiminde)."""
    a = (w[:, None, None] * n[:, :, None] * n[:, None, :]).sum(0)
    b = -(w[:, None] * n * c[:, None]).sum(0)
    if abs(np.linalg.det(a)) < 1e-9:
        return None
    return np.linalg.solve(a, b)


def iz_dogrulari(izler: list[IzVerisi], h: int, y_alt: float | None = None) -> list[dict]:
    """Her düzgün izden yol doğrultusuna paralel bir doğru (toplam en küçük kareler).

    ``y_alt`` verilirse yalnızca bu satırın altındaki (kameraya yakın) iz noktaları kullanılır.
    """
    dogrular = []
    for iz in izler:
        secim = ~np.asarray(iz.kenarda, bool)
        if y_alt is not None:
            secim &= iz.dizi("y") > y_alt
        p = np.stack([iz.dizi("x")[secim], iz.dizi("y")[secim]], 1)
        if len(p) < 6:
            continue
        m = p.mean(0)
        _, sv, vt = np.linalg.svd(p - m, full_matrices=False)
        d = vt[0]
        uzunluk = float(np.ptp((p - m) @ d))
        sapma = float(sv[1] / np.sqrt(len(p)))
        if uzunluk < 0.06 * h or sapma > 0.012 * h:   # kısa iz ya da kimlik karışması / eğri
            continue
        n = np.array([-d[1], d[0]])
        dogrular.append({"n": n, "c": -float(n @ m), "m": m, "d": d, "uzunluk": uzunluk, "iz": iz})
    return dogrular


def _aci_hatasi(p: np.ndarray, m: np.ndarray, d: np.ndarray) -> np.ndarray:
    v = p[None, :] - m
    cos = np.abs((v * d).sum(1)) / np.maximum(np.linalg.norm(v, axis=1), 1e-9)
    return np.degrees(np.arccos(np.clip(cos, 0, 1)))


def kacis_noktasi_izlerden(dogrular: list[dict], tolerans_derece: float = 1.5,
                           deneme: int = 400, tohum: int = 0) -> tuple[np.ndarray, list[int]]:
    """İz doğrularının ortak kesişimi (RANSAC + ağırlıklı en küçük kareler)."""
    if len(dogrular) < 3:
        raise RuntimeError("Kaçış noktası için yeterli araç izi yok (en az 3 düzgün iz gerekir).")
    rng = np.random.default_rng(tohum)
    n = np.array([d["n"] for d in dogrular])
    c = np.array([d["c"] for d in dogrular])
    m = np.array([d["m"] for d in dogrular])
    yon = np.array([d["d"] for d in dogrular])
    uz = np.array([d["uzunluk"] for d in dogrular])
    olasilik = uz / uz.sum()
    en_iyi, en_iyi_skor = None, -1.0
    for _ in range(deneme):
        i, j = rng.choice(len(dogrular), 2, replace=False, p=olasilik)
        p = _dogru_kesisimi(n[[i, j]], c[[i, j]], np.ones(2))
        if p is None or p[1] > m[:, 1].min():   # kaçış noktası izlerin üstünde olmalı
            continue
        ic = _aci_hatasi(p, m, yon) < tolerans_derece
        skor = uz[ic].sum()
        if skor > en_iyi_skor:
            en_iyi, en_iyi_skor = ic, skor
    if en_iyi is None or en_iyi.sum() < 3:
        raise RuntimeError("Araç izleri ortak bir kaçış noktasında kesişmiyor (yol düz değil olabilir).")
    p = _dogru_kesisimi(n[en_iyi], c[en_iyi], uz[en_iyi])
    for _ in range(3):  # uzak izlerin açısal ağırlığı: 1/uzaklık²
        ic = _aci_hatasi(p, m, yon) < tolerans_derece
        agirlik = uz[ic] / np.maximum(np.linalg.norm(m[ic] - p, axis=1), 1.0) ** 2
        p = _dogru_kesisimi(n[ic], c[ic], agirlik)
    return p, list(np.nonzero(ic)[0])


def cizgi_parcalari(zemin: np.ndarray) -> np.ndarray:
    """Arka plandaki ince, parlak (beyaz/sarı) ve koyu (kontrast bandı) çizgi parçaları."""
    h, w = zemin.shape[:2]
    gri = cv2.cvtColor(zemin, cv2.COLOR_BGR2GRAY)
    k = max(9, int(w / 80) | 1)
    cekirdek = cv2.getStructuringElement(cv2.MORPH_RECT, (k, k))
    parcalar = []
    for goruntu in (cv2.morphologyEx(gri, cv2.MORPH_TOPHAT, cekirdek),
                    cv2.morphologyEx(gri, cv2.MORPH_BLACKHAT, cekirdek)):
        _, ikili = cv2.threshold(goruntu, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
        ikili[goruntu < 18] = 0
        bulunan = cv2.HoughLinesP(ikili, 1, np.pi / 720, threshold=max(30, h // 25),
                                  minLineLength=h * 0.06, maxLineGap=h * 0.015)
        if bulunan is not None:
            parcalar.append(bulunan.reshape(-1, 4).astype(float))
    return np.concatenate(parcalar) if parcalar else np.zeros((0, 4))


def parca_dogrulari(parcalar: np.ndarray, h: int) -> list[dict]:
    """Çizgi parçalarını ``kacis_noktasi_izlerden`` biçimine çevirir (yatay parçalar atılır)."""
    dogrular = []
    for x1, y1, x2, y2 in parcalar:
        d = np.array([x2 - x1, y2 - y1], float)
        uzunluk = float(np.linalg.norm(d))
        if uzunluk < 1 or abs(d[1]) / uzunluk < np.sin(np.radians(12)):
            continue
        d /= uzunluk
        m = np.array([(x1 + x2) / 2, (y1 + y2) / 2])
        n = np.array([-d[1], d[0]])
        dogrular.append({"n": n, "c": -float(n @ m), "m": m, "d": d, "uzunluk": uzunluk})
    return dogrular


def kacis_noktasi_incelt(p: np.ndarray, parcalar: np.ndarray, tolerans_derece: float = 1.0,
                         en_fazla_kayma: float = 60.0) -> tuple[np.ndarray, int]:
    """Kaçış noktasını ona yönelen uzun çizgi parçalarıyla inceltir."""
    if len(parcalar) < 3:
        return p, 0
    a, b = parcalar[:, :2], parcalar[:, 2:]
    m = (a + b) / 2
    d = b - a
    uz = np.linalg.norm(d, axis=1)
    d = d / uz[:, None]
    yeni = p.copy()
    ic = np.zeros(len(m), bool)
    for _ in range(3):
        ic = (_aci_hatasi(yeni, m, d) < tolerans_derece) & (m[:, 1] > yeni[1] + 10)
        if ic.sum() < 3:
            return p, 0
        n = np.stack([-d[ic, 1], d[ic, 0]], 1)
        c = -(n * m[ic]).sum(1)
        agirlik = uz[ic] / np.maximum(np.linalg.norm(m[ic] - yeni, axis=1), 1.0) ** 2
        aday = _dogru_kesisimi(n, c, agirlik)
        if aday is None:
            return p, 0
        yeni = aday
    # çizgiler birbirine paralelse (ör. tek çizgi) kesişim kararsızdır
    acilar = np.degrees(np.arctan2(d[ic, 1], d[ic, 0])) % 180
    if np.ptp(acilar) < 5 or np.linalg.norm(yeni - p) > en_fazla_kayma:
        return p, 0
    return yeni, int(ic.sum())


# ======================================================= taşıt yolları ve yön
@dataclass
class IzOzeti:
    iz: IzVerisi
    s: float            # kaçış noktasına göre eğim (yanal konumla orantılı)
    yon: str            # "gelen" | "giden"


def iz_ozetleri(izler: list[IzVerisi], xk: float, yu: float, h: int) -> list[IzOzeti]:
    """Her iz için ortanca eğim ve hareket yönü (aşağı inen = kameraya yaklaşan)."""
    ozet = []
    for iz in izler:
        secim = ~np.asarray(iz.kenarda, bool)
        x, y, t = iz.dizi("x")[secim], iz.dizi("y")[secim], iz.dizi("zaman")[secim]
        u = y - yu
        tamam = u > 5
        if tamam.sum() < 5:
            continue
        x, y, t, u = x[tamam], y[tamam], t[tamam], u[tamam]
        egim = np.polyfit(t, y, 1)[0] if np.ptp(t) > 0 else 0.0
        if abs(egim * np.ptp(t)) < 0.03 * h:   # duran ya da çok kısa görülen araç
            continue
        ozet.append(IzOzeti(iz, float(np.median((x - xk) / u)), "gelen" if egim > 0 else "giden"))
    return ozet


def tasit_yollari(ozetler: list[IzOzeti]) -> dict:
    """İki taşıt yolunun eğim aralığını ve hangisinin hangi yöne aktığını bulur.

    Döndürür: {"bolucu": s_b, "taraf_yon": {...}, "sol": [s...], "sag": [s...]}
    Tek yönlü görüntüde karşı taraf boş kalır.
    """
    gruplar = {y: np.array([o.s for o in ozetler if o.yon == y]) for y in ("gelen", "giden")}
    dolu = [y for y in gruplar if len(gruplar[y]) >= 3]
    if not dolu:
        raise RuntimeError("Hareket eden yeterli araç izi yok.")
    if len(dolu) == 1:
        y = dolu[0]
        s = gruplar[y]
        diger = "giden" if y == "gelen" else "gelen"
        if np.median(s) < 0:
            return {"bolucu": float(s.max() + 1.0), "taraf_yon": {"sol": y, "sag": diger}, "sol": s, "sag": np.array([])}
        return {"bolucu": float(s.min() - 1.0), "taraf_yon": {"sol": diger, "sag": y}, "sol": np.array([]), "sag": s}
    sol_yon = "gelen" if np.median(gruplar["gelen"]) < np.median(gruplar["giden"]) else "giden"
    sag_yon = "giden" if sol_yon == "gelen" else "gelen"
    sol, sag = gruplar[sol_yon], gruplar[sag_yon]
    ic_sol, ic_sag = np.percentile(sol, 95), np.percentile(sag, 5)
    bolucu = (ic_sol + ic_sag) / 2 if ic_sol < ic_sag else (np.median(sol) + np.median(sag)) / 2
    return {"bolucu": float(bolucu), "taraf_yon": {"sol": sol_yon, "sag": sag_yon}, "sol": sol, "sag": sag}


# ================================================================ şerit çizgileri
def cizgi_goruntuleri(zemin: np.ndarray) -> dict[str, np.ndarray]:
    """Şerit çizgisi adayları: parlak (beyaz/sarı boya) ve koyu (kontrast bandı) ince yapılar."""
    w = zemin.shape[1]
    gri = cv2.cvtColor(zemin, cv2.COLOR_BGR2GRAY)
    k = max(9, int(w / 80) | 1)
    cekirdek = cv2.getStructuringElement(cv2.MORPH_RECT, (k, k))
    return {"parlak": cv2.morphologyEx(gri, cv2.MORPH_TOPHAT, cekirdek).astype(np.float32),
            "koyu": cv2.morphologyEx(gri, cv2.MORPH_BLACKHAT, cekirdek).astype(np.float32)}


def egim_profili(goruntu: np.ndarray, xk: float, yu: float, egimler: np.ndarray, ys: np.ndarray) -> np.ndarray:
    """Kaçış noktasından çıkan her ışın boyunca ortalama çizgi şiddeti."""
    h, w = goruntu.shape[:2]
    u = (ys - yu)[None, :]
    xs = np.rint(xk + egimler[:, None] * u).astype(int)
    gecerli = (xs >= 0) & (xs < w)
    deger = np.where(gecerli, goruntu[np.broadcast_to(ys, xs.shape), np.clip(xs, 0, w - 1)], -1.0)
    adet = gecerli.sum(1)
    # Işın boyunca en parlak %30'luk dilimin ortalaması: kesikli çizgilerin boşlukları
    # ortalamayı düşürmez, düz çizgi ile kesikli çizgi benzer güçte görünür.
    ust = np.sort(deger, axis=1)[:, -max(1, int(0.3 * len(ys))):]
    ust_adet = np.minimum(adet, ust.shape[1])
    toplam = np.where(ust >= 0, ust, 0.0).sum(1)
    return np.where(adet >= 0.3 * len(ys), toplam / np.maximum(ust_adet, 1), 0.0)


def serit_cizgileri(profil: np.ndarray, egimler: np.ndarray, en_az_aralik: float) -> np.ndarray:
    """Profildeki belirgin tepeler (şerit çizgisi adayları), eğim cinsinden."""
    from scipy.signal import find_peaks

    adim = egimler[1] - egimler[0]
    taban = np.median(profil)
    yayilim = np.median(np.abs(profil - taban)) + 1e-6
    # Eşik hem gürültüye (MAD) hem de en güçlü çizgiye göredir: gürültüsüz görüntülerde
    # çizgilerin ufukta birleştiği yerden gelen zayıf yan tepeler çizgi sayılmaz.
    goreli = 0.15 * (float(np.max(profil)) - taban)
    tepeler, _ = find_peaks(profil, distance=max(1, int(en_az_aralik / adim)),
                            prominence=max(3 * yayilim, goreli), height=taban + max(4 * yayilim, goreli))
    return egimler[tepeler]


def serit_yapisi(cizgiler: np.ndarray, araclar: np.ndarray, isaret: int, adim_tahmini: float,
                 en_fazla_serit: int = 6) -> tuple[float, float, int, int] | None:
    """Bir taşıt yolunun iç kenarı, şerit adımı (eğim cinsinden) ve şerit sayısı.

    ``isaret``: yol bölücüden dışa doğru eğimin değişim yönü (sol: −1, sağ: +1).
    Araçların bulunduğu bölgeyi örten, eşit aralıklı bir çizgi dizisi aranır.
    Puan = bulunan çizgi − 0,6 × eksik çizgi; böylece iki kat adım (her ikinci
    çizgiyi atlayan çözüm) daha az çizgi açıkladığı için kaybeder. İç kenar,
    araçların iç sınırına en yakın çizgi olmaya zorlanır (direk, bariyer gibi
    yol ortasındaki dikey yapılar böylece kenar sanılmaz).
    Döndürür: (iç kenar eğimi, adım, şerit sayısı, bulunan çizgi sayısı)
    """
    if len(araclar) < 3 or len(cizgiler) < 2:
        return None
    a = isaret * np.asarray(araclar)
    c = np.sort(isaret * np.asarray(cizgiler))
    p10, p90 = np.percentile(a, 10), np.percentile(a, 90)
    en_iyi = None
    for adim in np.arange(0.5 * adim_tahmini, 1.5 * adim_tahmini, adim_tahmini * 0.004):
        for ic in c[(c > p10 - 1.1 * adim) & (c < p10 - 0.05 * adim)]:
            n = int(np.ceil((p90 - ic) / adim - 0.2))
            if not 1 <= n <= en_fazla_serit:
                continue
            beklenen = ic + adim * np.arange(n + 1)
            uzaklik = np.abs(c[None, :] - beklenen[:, None]).min(1) / adim
            bulunan = uzaklik < 0.1
            if bulunan.sum() < 2:
                continue
            skor = (bulunan.sum() - 0.6 * (~bulunan).sum() - 3 * uzaklik[bulunan].mean()
                    - 1.0 * (p10 - ic) / adim)
            if en_iyi is None or skor > en_iyi[0] + 1e-9:
                en_iyi = (skor, ic, adim, n)
    if en_iyi is None:
        return None
    _, ic, adim, n = en_iyi
    beklenen = ic + adim * np.arange(n + 1)
    eslesen = [(k, c[np.argmin(np.abs(c - b))]) for k, b in enumerate(beklenen) if np.abs(c - b).min() < 0.1 * adim]
    k, v = np.array(eslesen, float).T
    adim, ic = np.polyfit(k, v, 1)    # bulunan çizgilerle en küçük kareler inceltmesi
    return float(isaret * ic), float(adim), n, len(eslesen)


# ================================================================ boyuna ölçek
# Yaygın kesikli şerit çizgisi periyotları (çizgi + boşluk, m). Kesin değer ülkeye
# ve yol sınıfına göre değişir; liste yalnızca aday kümesidir. Araç boyutlarından
# gelen kaba tahmin, bu adaylardan hangisinin videodaki yola uyduğunu seçer.
KESIKLI_STANDARTLARI = {
    "ABD (3 m + 9 m)": 12.19,
    "İngiltere otoyol (2 m + 7 m)": 9.0,
    "Avrupa yaygın (3 m + 9 m / 4,5 m + 7,5 m)": 12.0,
    "Fransa (3 m + 10 m)": 13.0,
    "Almanya otoban (6 m + 12 m)": 18.0,
}

# Standart seçilirken serbest akımdaki ortanca hızın bu değere en yakın olduğu
# periyot alınır (otoyollarda hız sınırı 100–130 km/sa). Bu bir önsel bilgidir;
# yalnızca birbirinden %25–50 farklı kesikli standartları arasında seçim yapar,
# hassas ölçek kesikli çizgilerden gelir.
HEDEF_SERBEST_HIZ = 105.0


def kesikli_farklari(goruntu: np.ndarray, xk: float, yu: float, egimler: list[float], ys: np.ndarray,
                     tolerans: float) -> list[float]:
    """Verilen çizgiler boyunca ardışık kesikli çizgi merkezleri arasındaki 1/(y−y_u) farkları."""
    from .kalibrasyon import _isin_profili, _kesikli_merkezleri

    farklar = []
    for egim in egimler:
        profil = _isin_profili(goruntu, xk, yu, egim, ys, tolerans)
        if profil.max() <= 0:
            continue
        esik = max(10.0, 0.45 * np.percentile(profil, 97))
        merkezler = _kesikli_merkezleri(profil, ys, esik)
        if len(merkezler) < 3:
            continue
        ters = [1 / (m - yu) for m in merkezler]
        farklar += [ters[i] - ters[i + 1] for i in range(len(ters) - 1)]
    return farklar


def k_kesikliden(farklar: list[float]) -> tuple[float, float] | None:
    """Kesikli çizgi periyodu başına K (K / periyot_m) ve göreli saçılım."""
    from .kalibrasyon import KESIKLI_PERIYOT_M, _periyot_k

    try:
        k, std = _periyot_k(farklar)
    except RuntimeError:
        return None
    if not np.isfinite(std):
        return None
    return k / KESIKLI_PERIYOT_M, std


# ================================================================ yardımcılar
def _sari_kenar_var_mi(zemin: np.ndarray, xk: float, yu: float, egimler: list[float], ys: np.ndarray) -> bool:
    """İç kenar çizgileri sarı mı? (Kuzey Amerika otoyollarına özgü.)"""
    hsv = cv2.cvtColor(zemin, cv2.COLOR_BGR2HSV)
    sari = cv2.inRange(hsv, (15, 70, 110), (40, 255, 255)).astype(np.float32)
    sari = cv2.dilate(sari, np.ones((3, 3), np.uint8))
    if not egimler:
        return False
    pencere = np.concatenate([np.linspace(e - 0.05, e + 0.05, 41) for e in egimler])
    profil = egim_profili(sari, xk, yu, pencere, ys)
    return bool(np.max(profil) > 0.5 * 255)


def _hiz_degisimleri(ozetler: list[IzOzeti], yu: float, h: int) -> np.ndarray:
    """Her iz için |d(1/u)/dt|. Hız (m/s) = K × bu değer."""
    degerler = []
    for o in ozetler:
        sec = ~np.asarray(o.iz.kenarda, bool)
        u, t = o.iz.dizi("y")[sec] - yu, o.iz.dizi("zaman")[sec]
        ok = u > 0.03 * h
        if ok.sum() >= 6 and np.ptp(t[ok]) > 0.5:
            degerler.append(abs(np.polyfit(t[ok], 1 / u[ok], 1)[0]))
    return np.array(degerler)


def olcum_araligi(ozetler: list[IzOzeti], k: float, yu: float, w: int) -> dict:
    """Araçların güvenilir görüldüğü uzaklık aralığı, sayım çizgisi ve yoğunluk bölgesi (m)."""
    esik = max(14.0, 0.012 * w)
    araliklar, tum_z = [], []
    for o in ozetler:
        sec = (~np.asarray(o.iz.kenarda, bool)) & (o.iz.dizi("genislik") >= esik)
        u = o.iz.dizi("y")[sec] - yu
        z = k / u[u > 1]
        if len(z) >= 3:
            araliklar.append((z.min(), z.max()))
            tum_z += list(z)
    if len(araliklar) < 3:
        raise RuntimeError("Ölçüm aralığı için yeterli iz yok.")
    tum_z = np.array(tum_z)
    yakin, uzak = float(np.percentile(tum_z, 2)), float(np.percentile(tum_z, 98))
    izgara = np.linspace(yakin, uzak, 200)
    kapsam = np.array([sum(a <= z <= b for a, b in araliklar) for z in izgara])
    iyi = izgara[kapsam >= 0.9 * kapsam.max()]
    sayim = float(np.median(iyi))
    bolge = izgara[kapsam >= 0.6 * kapsam.max()]
    return {
        "gecerli_yakin": round(yakin, 1), "gecerli_uzak": round(uzak, 1),
        "sayim_mesafesi": round(sayim, 1),
        "bolge_yakin": round(float(bolge.min()), 1), "bolge_uzak": round(float(bolge.max()), 1),
        "sayim_kapsami": round(float(kapsam.max()) / len(araliklar), 2),
    }


# ================================================================ ana işlev
def genel_kalibre(izler: list[IzVerisi], zemin: np.ndarray, serit_genisligi: float = 3.65,
                  kesikli_periyot: float | None = None):
    """Araç izleri ve araçsız arka plandan ``YolKalibrasyonu`` kurar.

    Döndürür: (kalibrasyon, ayrıntılar). Ayrıntılar raporlama ve hata
    ayıklama içindir (bulunan çizgiler, aday standartlar, uyarılar).
    """
    from .kalibrasyon import YolKalibrasyonu

    h, w = zemin.shape[:2]
    notlar: list[str] = []
    dogrular = iz_dogrulari(izler, h)
    parcalar = cizgi_parcalari(zemin)
    try:
        p, ic_izler = kacis_noktasi_izlerden(dogrular)
    except RuntimeError:
        p, ic_izler = None, []
    cizgiden = False
    if len(ic_izler) < 6:
        # Sıkışık trafikte araçlar birbirini örter, düzgün iz az kalır: kaçış noktası
        # şerit çizgisi parçalarının ortak kesişiminden bulunur.
        try:
            q, ic_q = kacis_noktasi_izlerden(parca_dogrulari(parcalar, h), tolerans_derece=1.0, deneme=800)
            if len(ic_q) >= 8:
                p, cizgiden = q, True
                notlar.append(f"Yeterli araç izi yok ({len(ic_izler)}); kaçış noktası {len(ic_q)} çizgi parçasından bulundu.")
        except RuntimeError:
            pass
        if p is None:
            raise RuntimeError("Kaçış noktası bulunamadı: yeterli araç izi ve şerit çizgisi yok.")
    p_ince, cizgi_adedi = kacis_noktasi_incelt(p, parcalar)
    if cizgiden:
        pass
    elif cizgi_adedi:
        notlar.append(f"Kaçış noktası {len(ic_izler)} araç izi ve {cizgi_adedi} şerit çizgisi parçasından bulundu.")
    else:
        notlar.append(f"Kaçış noktası {len(ic_izler)} araç izinden bulundu (çizgiyle inceltilemedi).")
    xk, yu = float(p_ince[0]), float(p_ince[1])

    ozetler = iz_ozetleri(izler, xk, yu, h)
    yollar = tasit_yollari(ozetler)

    # kaba şerit adımı: otomobil kutusu genişliği (≈1,8 m; kutu yan yüzü de kapsadığı için /1,25)
    genislikler = []
    for o in ozetler:
        if o.iz.otomobil_mu:
            u = o.iz.dizi("y") - yu
            ok = (~np.asarray(o.iz.kenarda, bool)) & (u > 5)
            genislikler += list(o.iz.dizi("genislik")[ok] / u[ok])
    if not genislikler:
        genislikler = [o.iz.dizi("genislik").mean() / max(o.iz.dizi("y").mean() - yu, 5) for o in ozetler]
    adim0 = float(np.median(genislikler)) * serit_genisligi / 1.8 / 1.25

    ys = np.arange(int(yu + max(0.12 * (h - yu), 20)), h - 3) if yu > 0 else np.arange(int(0.1 * h), h - 3)
    tum = np.r_[yollar["sol"], yollar["sag"]]
    egimler = np.arange(tum.min() - 1.5 * adim0, tum.max() + 1.5 * adim0, max(adim0 / 300, 1e-4))
    gorseller = cizgi_goruntuleri(zemin)
    yol_parlakligi = float(np.median(cv2.cvtColor(zemin, cv2.COLOR_BGR2GRAY)[ys[0]:, :]))
    sira = ["parlak", "koyu"] if yol_parlakligi < 135 else ["koyu", "parlak"]
    # Ana görüntü yolun parlaklığına göre seçilir (koyu asfaltta beyaz boya, açık betonda
    # koyu bant). Diğer görüntüden yalnızca ana tepelere uzak olanlar eklenir: blackhat /
    # tophat, parlak bir çizginin hemen yanında sahte bir "hale" tepesi üretir.
    ana = serit_cizgileri(egim_profili(gorseller[sira[0]], xk, yu, egimler, ys), egimler, 0.25 * adim0)
    ek = serit_cizgileri(egim_profili(gorseller[sira[1]], xk, yu, egimler, ys), egimler, 0.25 * adim0)
    if len(ana):
        ek = ek[np.min(np.abs(ek[:, None] - ana[None, :]), axis=1) > 0.3 * adim0]
    cizgiler = np.sort(np.r_[ana, ek])

    taraflar, adimlar, guven_puan = {}, [], 0
    for taraf, isaret in (("sol", -1), ("sag", 1)):
        araclar = yollar[taraf]
        if len(araclar) < 3:
            taraflar[taraf] = None
            continue
        yapi = serit_yapisi(cizgiler[isaret * (cizgiler - yollar["bolucu"]) > -0.3 * adim0], araclar, isaret, adim0)
        if yapi is None:
            a = isaret * araclar
            ic = float(isaret * (np.percentile(a, 10) - 0.5 * adim0))
            n = int(np.clip(np.ceil((np.percentile(a, 90) - isaret * ic) / adim0 - 0.2), 1, 6))
            yapi = (ic, adim0, n, 0)
            notlar.append(f"{taraf} taşıt yolunda şerit çizgisi bulunamadı; şerit genişliği araç boyutundan tahmin edildi.")
        else:
            guven_puan += 1
            adimlar.append(yapi[1])
        taraflar[taraf] = yapi
    adim = float(np.median(adimlar)) if adimlar else adim0
    l_olcek = serit_genisligi / adim

    # kesikli çizgilerden boyuna ölçek
    cizgi_egimleri = [ic + (isaret) * k * y[1] for (t, isaret) in (("sol", -1), ("sag", 1))
                      if (y := taraflar.get(t)) for ic in [y[0]] for k in range(y[2] + 1)]
    km, km_std, km_kaynak = None, None, None
    for tur in sira:
        sonuc = k_kesikliden(kesikli_farklari(gorseller[tur], xk, yu, cizgi_egimleri, ys, 0.02 * adim / 0.5))
        if sonuc and sonuc[1] < 0.12:
            km, km_std, km_kaynak = sonuc[0], sonuc[1], tur
            break

    degisim = _hiz_degisimleri(ozetler, yu, h)
    sari = _sari_kenar_var_mi(zemin, xk, yu, [y[0] for y in taraflar.values() if y], ys)
    adaylar = {}
    hiz_ipucu_zayif = False
    if km is not None:
        if kesikli_periyot:
            periyot, standart = float(kesikli_periyot), "kullanıcı tanımlı"
        else:
            secenek = {"ABD (3 m + 9 m)": 12.19} if sari else {
                k: v for k, v in KESIKLI_STANDARTLARI.items() if not k.startswith("ABD")}
            for ad, per in secenek.items():
                adaylar[ad] = round(float(np.median(degisim)) * km * per * 3.6, 1) if len(degisim) else None
            standart = min(adaylar, key=lambda a: abs(np.log((adaylar[a] or 1) / HEDEF_SERBEST_HIZ)))
            # Hız ipucu yalnızca serbest akışta anlamlıdır: araçlar yavaşsa ya da iz azsa
            # her standart düşük hız verir ve seçim en uzun periyoda kayar. O durumda
            # en yaygın standart (12 m) kullanılır ve güven düşürülür.
            hiz_ipucu_zayif = not sari and (len(degisim) < 8 or (adaylar[standart] or 0) < 0.7 * HEDEF_SERBEST_HIZ)
            if hiz_ipucu_zayif:
                standart = next(a for a in secenek if a.startswith("Avrupa"))
                notlar.append("Trafik serbest akışta görünmüyor ya da iz az; kesikli çizgi standardı hızdan "
                              "seçilemedi, en yaygın standart (12 m) kullanıldı. Mesafe ve hızlar ±%35 kayabilir; "
                              "gerekirse --kesikli-periyot ile verin.")
            periyot = secenek[standart]
        k_olcek = km * periyot
        notlar.append(f"Boyuna ölçek kesikli şerit çizgilerinden (periyot {periyot:g} m, {standart}; "
                      f"ölçüm saçılımı %{100 * km_std:.1f}).")
        guven_puan += 2 if (sari or kesikli_periyot) else 0 if hiz_ipucu_zayif else 1
    else:
        # Son çare: yaygın kamera görüş açısı (60°) varsayımı
        f = 0.5 * w / np.tan(np.radians(30))
        teta = np.arctan2(h / 2 - yu, f)
        k_olcek = float(f / np.cos(teta) * l_olcek)
        periyot, standart, km_std = None, None, None
        notlar.append("Kesikli çizgi bulunamadı; boyuna ölçek 60° görüş açısı varsayımıyla kestirildi "
                      "(hızlar yalnızca kaba göstergedir).")
    if len(degisim):
        ortanca_hiz = float(np.median(degisim)) * k_olcek * 3.6
        notlar.append(f"Kalibrasyon bölümündeki ortanca araç hızı {ortanca_hiz:.0f} km/sa.")
    guven = "yuksek" if guven_puan >= 4 else "orta" if guven_puan >= 2 and km is not None else "dusuk"
    if len(ic_izler) < 6 and cizgi_adedi == 0 and not cizgiden:
        guven = "dusuk"
        notlar.append("Kaçış noktası çok az araç izine dayanıyor; geometri güvenilir değil.")

    aralik = olcum_araligi(ozetler, k_olcek, yu, w)
    bos = 1.0
    sol, sag = taraflar.get("sol"), taraflar.get("sag")
    sol_ic = sol[0] if sol else (sag[0] - bos if sag else -0.5)
    sag_ic = sag[0] if sag else sol_ic + bos
    kal = YolKalibrasyonu(
        kacis_x=round(xk, 2), ufuk_y=round(yu, 2), boyuna_k=round(k_olcek, 1),
        sol_sari_egim=round(sol_ic, 4), sag_sari_egim=round(sag_ic, 4),
        sol_olcek=round(l_olcek, 3), sag_olcek=round(l_olcek, 3),
        serit_sayisi=max(sol[2] if sol else 0, sag[2] if sag else 0), serit_genisligi=serit_genisligi,
        kaynak="genel otomatik kalibrasyon", boyuna_k_goreli_std=None if km_std is None else round(km_std, 4),
        sol_serit_sayisi=sol[2] if sol else 0, sag_serit_sayisi=sag[2] if sag else 0,
        taraf_yon=yollar["taraf_yon"], olcum_araligi=aralik, kesikli_periyot_m=periyot,
        guven=guven, notlar=notlar,
    )
    ayrinti = {"cizgiler": cizgiler.tolist(), "taraflar": taraflar, "adaylar": adaylar, "sari_kenar": sari,
               "km": km, "km_kaynak": km_kaynak, "iz_sayisi": len(ozetler), "adim0": adim0}
    return kal, ayrinti


def goruntu_boyutu_sec(video_yolu: str | Path, model, ornek: int = 6) -> int:
    """Videodaki araç boyutuna göre YOLO çıkarım boyutunu seçer (640 / 960 / 1280).

    Uzak ya da yüksekten çekilmiş videolarda araçlar küçüktür; 640 piksele
    küçültülen karede kaybolurlar. Birkaç örnek karede büyük boyut belirgin
    biçimde daha çok araç buluyorsa o boyut seçilir. Büyük boyut daha yavaştır,
    bu yüzden fark küçükse 640'ta kalınır.
    """
    video = cv2.VideoCapture(cv2_yolu(video_yolu))
    toplam = int(video.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    genislik = int(video.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
    kareler = []
    for no in np.linspace(0, toplam - 1, ornek + 2)[1:-1].astype(int):
        video.set(cv2.CAP_PROP_POS_FRAMES, int(no))
        ok, kare = video.read()
        if ok:
            kareler.append(kare)
    video.release()
    if not kareler:
        return 640
    sayilar = {}
    for boyut in (640, 960, 1280):
        if boyut > 640 and boyut > genislik + 32:
            break
        sayilar[boyut] = sum(len(model.predict(k, imgsz=boyut, conf=0.3, classes=ARAC_SINIFLARI, verbose=False)[0].boxes)
                             for k in kareler)
    secim = 640
    for boyut, adet in sayilar.items():
        if adet >= 1.25 * sayilar[secim] + len(kareler):  # anlamlı artış
            secim = boyut
    return secim
