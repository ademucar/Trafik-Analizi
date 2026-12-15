"""Videodan bağımsız (genel) otomatik yol kalibrasyonu.

İlk kalibrasyon yöntemi tek bir videoya göre yazılmıştı: sarı kenar
çizgileri, yön başına 4 şerit, sağdan akan trafik ve ABD kesikli çizgi
standardı varsayılıyordu. Bu modül aynı geometrik modeli (bkz.
``kalibrasyon.YolKalibrasyonu``) bu varsayımlar olmadan, videonun kendisinden
kurar. Kullanılan tek varsayım, kameranın yola yol doğrultusunda baktığıdır;
yol düz ya da sabit yarıçaplı virajlı olabilir.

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
  7. **Viraj.** Bulunan şerit çizgileri kameradan uzağa doğru bant bant
     izlenir ve hepsine ortak bir viraj terimi (x kayması = c / (y − y_u))
     uydurulur. Viraj ölçüm hatasını belirgin biçimde azaltıyorsa arka plan
     ve izler bu kayma çıkarılarak “düzeltilir” ve 3–6. adımlar düzeltilmiş
     görüntüde yinelenir; şeritler videoda eğri olarak çizilir.
  8. **Çizgiye oturtma.** Eşit aralıklı model gerçek yolda her sınırı tam
     tutturamaz (şeritler eşit genişlikte değildir, şerit birleşir, kenar
     genişler). Her sınır, modelin öngördüğü yerden başlayarak boyalı çizgi
     boyunca ayrı ayrı izlenir; modele bir yerde değen, model çizgisinden
     belirgin biçimde daha çok boya üstünden geçen ve komşusunu kesmeyen
     çizgi kabul edilir. Şerit ataması ve çizim bu çizgilere göre yapılır.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path
import warnings

import cv2
import numpy as np

from .kamera import GoruntuSabitleyici, sabitleme_maskesi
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


def takipciyi_sifirla(model) -> None:
    """Modeli yeni bir takip oturumuna hazırlar.

    Ultralytics, ``predictor`` sıfırlandıktan sonraki ilk ``track`` çağrısında takip geri
    çağırmalarını modele yeniden ekler; eskileri silinmez. Aynı model ikinci kez takipte
    kullanılırsa (kalibrasyondan sonra analiz) takipçi her karede iki kez güncellenir ve
    izler kopar. Bu yüzden eski takip geri çağırmaları da temizlenir.
    """
    model.predictor = None
    for olay in ("on_predict_start", "on_predict_postprocess_end"):
        model.callbacks[olay] = [f for f in model.callbacks.get(olay, [])
                                 if getattr(getattr(f, "func", f), "__module__", "") != "ultralytics.trackers.track"]


def sabitleyici_kur(video_yolu, referans: np.ndarray, model, imgsz: int | tuple = 960,
                    bakis_sn: float = 5.0) -> GoruntuSabitleyici:
    """Referans kareye görüntü sabitleyici kurar. Referans, ``bakis_sn`` saniye sonraki
    kareyle karşılaştırılır; görüntü belirgin büyümüş ya da küçülmüşse kamera ilerliyordur
    ve sabitleyici ilk kareden itibaren yalnızca yol yüzeyini kullanır."""
    sahne, yol = arac_maskesi(referans, model, imgsz)
    sabitleyici = GoruntuSabitleyici(referans, maske=sahne, yol_maskesi=yol)
    video = cv2.VideoCapture(cv2_yolu(video_yolu))
    fps = video.get(cv2.CAP_PROP_FPS) or 30.0
    toplam = int(video.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    video.set(cv2.CAP_PROP_POS_FRAMES, max(0, min(toplam - 1, int(bakis_sn * fps))))
    ok, kare = video.read()
    video.release()
    if ok and sabitleyici.ilerliyor_mu(kare):
        sabitleyici.yol_kipine_gec()
    return sabitleyici


def arac_maskesi(kare: np.ndarray, model, imgsz: int | tuple = 960) -> tuple[np.ndarray, np.ndarray]:
    """Görüntü sabitleme için referans karenin öznitelik maskeleri: (araçlar hariç bütün sahne,
    araçlar hariç yol bölgesi); bkz. ``kamera.sabitleme_maskesi``. Sırasıyla
    ``GoruntuSabitleyici``'nin ``maske`` ve ``yol_maskesi`` parametrelerine verilir.

    Küçük araçlar da maskelensin diye en az 960 piksellik çıkarım yapılır; sabit girdili
    (OpenVINO) modelde ``imgsz`` bir (yükseklik, genişlik) çiftidir ve olduğu gibi kullanılır.
    """
    if not isinstance(imgsz, (tuple, list)):
        imgsz = max(int(imgsz), 960)
    kutular = model.predict(kare, imgsz=imgsz, conf=0.2, classes=ARAC_SINIFLARI, verbose=False)[0].boxes
    takipciyi_sifirla(model)   # sonraki track çağrısı temiz bir takipçiyle başlasın
    k = kutular.xyxy.cpu().numpy() if kutular is not None else None
    return sabitleme_maskesi(k, kare.shape[:2], min_arac=10 ** 9), sabitleme_maskesi(k, kare.shape[:2])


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
    sabitleyici = sabitleyici_kur(video_yolu, referans, model, imgsz)
    arka_kareler: list[np.ndarray] = []
    arka_adim = max(1, (son // adim) // arka_plan_adedi)

    video.set(cv2.CAP_PROP_POS_FRAMES, 0)
    takipciyi_sifirla(model)
    izler: dict[int, IzVerisi] = {}
    no, islenen = -1, 0
    while no + 1 < son:
        ok, kare = video.read()
        if not ok:
            break
        no += 1
        if no % adim:
            continue
        sonuc = model.track(kare, persist=True, tracker="bytetrack.yaml", conf=0.3, imgsz=imgsz,
                            classes=ARAC_SINIFLARI, verbose=False)[0]
        kutular = sonuc.boxes
        # tespit hizalamadan önce: araçlar hizalamada öznitelik olarak kullanılmaz
        hz = sabitleyici.hizala(kare, None if kutular is None else kutular.xyxy.cpu().numpy())
        if islenen % arka_adim == 0 and hz.basarili:
            # kapsam maskesi: hizalanan karenin referans görüntüde gerçekten kapladığı yer
            kapsam = cv2.warpPerspective(np.full((h, w), 255, np.uint8), hz.h, (w, h), flags=cv2.INTER_NEAREST)
            kapsam = cv2.erode(kapsam, np.ones((5, 5), np.uint8))
            arka_kareler.append((cv2.warpPerspective(kare, hz.h, (w, h)), kapsam > 0))
        islenen += 1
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
    zemin = kapsamli_medyan(arka_kareler, referans) if len(arka_kareler) >= 5 else referans
    return list(izler.values()), referans, zemin, islenen


def kapsamli_medyan(kareler: list[tuple[np.ndarray, np.ndarray]], referans: np.ndarray,
                    blok: int = 64) -> np.ndarray:
    """Hizalanmış karelerin piksel piksel medyanı; yalnızca pikseli gerçekten gören kareler
    sayılır. Kamera kaydığında ya da ilerlediğinde (dron) karelerin bir kısmı referansın
    kenarlarını kapsamaz; düz medyan bu boş (siyah) pikselleri de sayıp yolun yakın kısmını
    karartır. Hiçbir karenin görmediği piksel referans kareden alınır. Bellek için satır
    blokları hâlinde hesaplanır."""
    h = referans.shape[0]
    zemin = referans.copy()
    for y0 in range(0, h, blok):
        y1 = min(h, y0 + blok)
        yigin = np.stack([k[y0:y1] for k, _ in kareler]).astype(np.float32)
        maske = np.stack([m[y0:y1] for _, m in kareler])
        yigin[~maske] = np.nan
        gorulen = maske.any(axis=0)
        with warnings.catch_warnings():               # hiç görülmeyen piksel: "All-NaN slice"
            warnings.simplefilter("ignore", RuntimeWarning)
            medyan = np.nanmedian(yigin, axis=0)
        zemin[y0:y1][gorulen] = np.clip(np.rint(medyan[gorulen]), 0, 255).astype(np.uint8)
    return zemin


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


def parca_destegi(p: np.ndarray, parcalar: np.ndarray, tolerans_derece: float = 1.0) -> float:
    """Kaçış noktasına yönelen (yatay olmayan) çizgi parçalarının toplam uzunluğu."""
    if len(parcalar) == 0:
        return 0.0
    a, b = parcalar[:, :2], parcalar[:, 2:]
    m, d = (a + b) / 2, b - a
    uz = np.linalg.norm(d, axis=1)
    d = d / np.maximum(uz, 1e-9)[:, None]
    ic = ((_aci_hatasi(p, m, d) < tolerans_derece) & (m[:, 1] > p[1] + 10)
          & (np.abs(d[:, 1]) > np.sin(np.radians(12))))
    return float(uz[ic].sum())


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
    hsv = cv2.cvtColor(zemin, cv2.COLOR_BGR2HSV)
    sari = cv2.dilate(cv2.inRange(hsv, (15, 70, 110), (40, 255, 255)), np.ones((3, 3), np.uint8))
    return {"parlak": cv2.morphologyEx(gri, cv2.MORPH_TOPHAT, cekirdek).astype(np.float32),
            "koyu": cv2.morphologyEx(gri, cv2.MORPH_BLACKHAT, cekirdek).astype(np.float32),
            # sarı boya açık betonda gri tonda görünmeyebilir; ayrı maske olarak tutulur
            "sari": sari.astype(np.float32)}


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


def _kanit_profili(profil: np.ndarray, pencere: int, yumusak: bool = False) -> np.ndarray:
    """Çizgi profilini doyumlu 0–1 kanıta çevirir ve ±pencere içinde en büyük değeri alır.

    Gürültü tabanının (ortanca + 4 × MAD) belirgin üstündeki her çizgi tam kanıt (1)
    sayılır. Böylece refüj bariyeri, beton kenar gibi çok parlak yapılar soluk bir şerit
    çizgisinden "daha çok çizgi" sayılmaz; tarak çizgi gücüne değil varlığına bakar.
    ``yumusak``: sert kırpma yerine 1 − e^(−1,5x). İnce ayar için: kalın bir çizginin
    ortası kenarından biraz daha yüksek kalır, tarak çizgi ortasına oturur.
    """
    from scipy.ndimage import maximum_filter1d

    taban = float(np.median(profil))
    mad = float(np.median(np.abs(profil - taban)))
    esik = taban + max(4.0 * mad, 0.2 * (float(np.percentile(profil, 99.5)) - taban), 1e-6)
    x = np.maximum((profil - taban) / (esik - taban), 0.0)
    olcekli = 1.0 - np.exp(-1.5 * x) if yumusak else np.minimum(x, 1.0)
    return maximum_filter1d(olcekli, size=2 * max(1, pencere) + 1, mode="constant")


def cizgi_kesikli_mi(gorseller: dict, sira: list[str], xk: float, yu: float, egim: float,
                     ys: np.ndarray, pay: float = 0.0) -> bool | None:
    """Işın boyunca çizgi kesikli mi (şerit ayırıcı) yoksa düz mü (yol kenarı)?

    Kameraya yakın yarıda ışın üzerindeki çizgi şiddetine bakılır (±2 px içinde en büyük).
    Düz çizgide şiddet hep yüksektir; kesikli çizgide boşluklar zemine iner, bu yüzden
    alt çeyrek (%25) üst değerin (%90) yarısının altında kalır. Çizgi yoksa None.

    Tarak çizgisi gerçek çizginin birkaç piksel yanına oturabilir. Bu yüzden ±``pay`` eğim
    bandı (≈ ±30 cm) taranır: test, bant içinde çizginin en belirgin olduğu ışında yapılır
    (yanındaki beton derzi ya da titreşim bandı yerine çizginin kendisinde). Bantta sarı
    çizgi varsa (Kuzey Amerika'da iç kenar) kenar her zaman düz kabul edilir.
    """
    yakin = ys[ys >= ys[0] + 0.4 * (ys[-1] - ys[0])]
    u = yakin - yu
    egimler = egim + np.linspace(-pay, pay, 9) if pay > 0 else np.array([egim])
    if "sari" in gorseller:
        g = gorseller["sari"]
        for e in egimler:
            xs = np.clip(np.rint(xk + e * u).astype(int), 3, g.shape[1] - 4)
            if np.mean(np.max(np.stack([g[yakin, xs + d] for d in range(-3, 4)]), axis=0) > 0) > 0.5:
                return False
    for ad in sira:
        g = gorseller[ad]
        w = g.shape[1]
        en_iyi = None                       # (üst değer, alt çeyrek) en belirgin ışında
        for e in egimler:
            xs = np.rint(xk + e * u).astype(int)
            ok = (xs >= 2) & (xs < w - 2)
            if ok.sum() < 20:
                continue
            v = np.max(np.stack([g[yakin[ok], xs[ok] + d] for d in range(-2, 3)]), axis=0)
            ust = float(np.percentile(v, 90))
            if en_iyi is None or ust > en_iyi[0]:
                en_iyi = (ust, float(np.percentile(v, 25)))
        if en_iyi is None:
            return None
        if en_iyi[0] < 15:                  # bu görüntüde çizgi yok; diğerine bak
            continue
        return bool(en_iyi[1] < 0.5 * en_iyi[0])
    return None


def serit_taragi(kanit: np.ndarray, egimler: np.ndarray, yollar: dict, adim0: float,
                 en_fazla_serit: int = 6, kanit_ince: np.ndarray | None = None,
                 kesikli_mi=None) -> dict:
    """İki taşıt yolunun şerit tarağını (iç kenar, şerit adımı, şerit sayısı) birlikte bulur.

    Kaçış noktasından çıkan ışınlar üzerinde yanal konum eğimle doğru orantılıdır;
    bu yüzden bir taşıt yolunun şerit çizgileri eğim ekseninde eşit aralıklıdır:
    ``iç kenar + k · adım``. Her aday tarak iki kanıtla puanlanır:

    * **Çizgi kanıtı:** tarağın çizgileri yoldaki boya / kontrast çizgileriyle ne
      kadar örtüşüyor (``kanit`` profili, 0–1).
    * **Araç kanıtı:** araçlar şeritlerin ortasından gider. Yarım şerit kaymış bir
      tarakta araçlar çizgilerin üstüne düşer ve bu terim eksi olur. Bariyer, refüj
      kenarı gibi şerit çizgisine benzeyen yapılar böylece kenar sanılmaz.

    Kamera iki taşıt yolunu aynı ölçekte gördüğü için kaba aramada adım iki taraf
    için ortaktır. Araç kutusunun alt ortası, aracın kameraya bakan yan yüzü yüzünden
    yolun ortasına doğru kayar; araç kanıtı bu yüzden yalnızca kaba yerleşim (yarım
    şeritlik belirsizliği çözmek) içindir. Son adımda tarak, yalnızca çizgilere bakılarak
    ±¼ şerit ve ±%8 adım içinde inceltilir (``kanit_ince``: genişletilmemiş profil).
    Döndürür: {"sol": (iç kenar eğimi, adım, şerit sayısı, puan) | None, "sag": ...}
    """
    adim_ekseni = egimler[1] - egimler[0]
    if kanit_ince is None:
        kanit_ince = kanit

    def kanit_al(s: np.ndarray, profil: np.ndarray = kanit) -> np.ndarray:
        i = np.rint((s - egimler[0]) / adim_ekseni).astype(int)
        return np.where((i >= 0) & (i < len(profil)), profil[np.clip(i, 0, len(profil) - 1)], 0.0)

    taraflar = {t: (isaret, np.asarray(yollar[t], float)) for t, isaret in (("sol", -1), ("sag", 1))
                if len(yollar[t]) >= 3}
    if not taraflar:
        return {"sol": None, "sag": None}

    def taraf_coz(isaret: int, araclar: np.ndarray, adim: float):
        t = np.sort(isaret * araclar)              # refüjden dışa doğru artan eğim
        # Araçlar arasında 1,6 şeritten geniş boşluk varsa (çim refüj, karşı taşıt yolunun
        # görüntüye giren kısmı) tarak yalnızca en kalabalık öbeğe kurulur.
        kesit = np.flatnonzero(np.diff(t) > 1.6 * adim) + 1
        obekler = np.split(t, kesit)
        t = max(obekler, key=len)
        if len(t) < 3:
            return None
        n_arac = len(t)
        arac_agirligi = 0.8 * min(1.0, n_arac / 8)
        en_iyi = None
        for faz in np.linspace(0, adim, 48, endpoint=False):
            q = (t - faz) / adim                   # araçların şerit cinsinden konumu
            merkez = -float(np.mean(np.cos(2 * np.pi * q)))   # şerit ortası: +1, çizgi üstü: −1
            # Şerit sayısı: en az iki aracın (ve araçların %8'inin) geçtiği şeritler; tek bir
            # aykırı iz (yanlış eşleşme, kenarda kesik kutu) fazladan şerit açmaz.
            serit_no, adet = np.unique(np.floor(q).astype(int), return_counts=True)
            dolu = serit_no[adet >= max(2, 0.08 * n_arac)]
            if not len(dolu):
                dolu = serit_no
            k_ic, k_dis = int(dolu.min()), int(dolu.max()) + 1
            n = k_dis - k_ic
            if not 1 <= n <= en_fazla_serit:
                continue
            cizgi = faz + adim * np.arange(k_ic, k_dis + 1)
            kanitlar = kanit_al(isaret * cizgi)
            puan = float(kanitlar.mean()) + arac_agirligi * merkez
            if en_iyi is None or puan > en_iyi[0]:
                en_iyi = (puan, faz + adim * k_ic, n)
        return en_iyi

    en_iyi = None
    for adim in adim0 * np.geomspace(0.6, 1.7, 90):
        sonuc = {t: taraf_coz(isaret, a, adim) for t, (isaret, a) in taraflar.items()}
        if any(v is None for v in sonuc.values()):
            continue
        # adım önseli: araç genişliğinden gelen kaba tahminden çok uzaklaşan adım cezalandırılır
        puan = sum(v[0] for v in sonuc.values()) / len(sonuc) - 0.25 * abs(np.log(adim / adim0))
        sol, sag = sonuc.get("sol"), sonuc.get("sag")
        if sol and sag and -sol[1] > sag[1] + 0.25 * adim:   # iç kenarlar birbirini geçemez
            continue
        if en_iyi is None or puan > en_iyi[0]:
            en_iyi = (puan, adim, sonuc)
    if en_iyi is None:
        return {"sol": None, "sag": None}
    _, adim, sonuc = en_iyi
    # İnce ayar: yalnızca çizgi kanıtı; her taraf ±¼ şerit kaydırılabilir, adımı ±%8 değişebilir.
    # Adım değişimi küçük bir cezayla (|ln oran| · 0,6) bedellidir: iki taraf aynı kamerayla
    # görüldüğü için adımlar ancak kamera hafif yatıksa biraz ayrışır. Çizgileri soluk olan
    # taraf (beton yol) adımını gürültüye uydurup kaymaz.
    kaydirmalar = np.linspace(-0.25, 0.25, 51)
    cikti = {"sol": None, "sag": None}
    for t, (puan, ic, n) in sonuc.items():
        isaret, araclar = taraflar[t]
        k = np.arange(n + 1)
        en_iyi_ince = (float(kanit_al(isaret * (ic + adim * k), kanit_ince).mean()), ic, adim)
        for a2 in adim * np.linspace(0.92, 1.08, 17):
            ceza = 0.6 * abs(np.log(a2 / adim))
            for d in kaydirmalar * adim:
                deger = float(kanit_al(isaret * (ic + d + a2 * k), kanit_ince).mean()) - ceza
                if deger > en_iyi_ince[0] + 1e-6:
                    en_iyi_ince = (deger, ic + d, a2)
        _, ic2, a2 = en_iyi_ince
        # Hafif trafikte iç (sollama) şeridi bu bölümde boş kalmış olabilir. Şeritleri kesikli
        # çizgi ayırır, yolun kenarı düz çizgidir: araçlı şeritlerin en iç çizgisi kesikliyse
        # içeride bir şerit daha vardır. Tarağın bir sonraki çizgisi yolda gerçekten görünüyorsa
        # ve taşıt yolları arasındaki sınır aşılmıyorsa şerit eklenir. Dışa doğru eklenmez:
        # yavaş araçlar dış şeridi kullandığı için dış şerit pratikte boş kalmaz, kıvrılan
        # yolda düz kenar çizgisi de ışından ayrılıp kesikli görünebilir.
        # Yalnızca bir yön görünüyorsa "iç" taraf refüj değil yolun kenarıdır; eklenmez.
        if kesikli_mi is not None and len(taraflar) == 2:
            karsi = sonuc["sag" if t == "sol" else "sol"][1]     # karşı yolun iç kenarı (kendi ekseninde)
            sinir = max(isaret * yollar["bolucu"], -karsi + 0.5 * a2)

            def var(t_cizgi):
                return kanit_al(np.array([isaret * t_cizgi]), kanit_ince)[0] >= 0.6

            while (n < en_fazla_serit and ic2 - a2 >= sinir and var(ic2 - a2)
                   and kesikli_mi(isaret * ic2)):
                ic2, n = ic2 - a2, n + 1
        # Dış şeritte iz sayısı azsa (şerit sayımı en az iki araç ister) dışa doğru da şerit
        # eklenebilir; ama yalnızca o şeritte gerçekten araç görülmüşse, en dış çizgi
        # kesikliyse (yani yolun düz kenar çizgisi değilse) ve bir sonraki çizgi yolda varsa.
        if kesikli_mi is not None:
            t_arac = isaret * araclar

            def cizgi_var(t_cizgi):
                return kanit_al(np.array([isaret * t_cizgi]), kanit_ince)[0] >= 0.6

            while n < en_fazla_serit:
                dis = ic2 + n * a2
                if not (np.any((t_arac > dis) & (t_arac < dis + a2)) and cizgi_var(dis + a2)
                        and kesikli_mi(isaret * dis)):
                    break
                n += 1
        cikti[t] = (float(isaret * ic2), float(a2), int(n), round(float(puan), 3))

    # İki taşıt yolu arasında en az yarım şeritlik refüj (bariyer, banket) vardır. İç kenarlar
    # yine de birbirine yapışmışsa, tarak puanı düşük olan tarafın (ör. görüntünün kenarında
    # kıvrılarak kaybolan karşı yol) iç şeritleri teker teker kırpılır; iyi taraf bozulmaz.
    sol, sag = cikti["sol"], cikti["sag"]
    while sol and sag and (-sol[0]) + sag[0] < 0.5 * min(sol[1], sag[1]):
        t, (ic, a, n, puan) = min((("sol", sol), ("sag", sag)), key=lambda x: x[1][3])
        isaret = -1 if t == "sol" else 1
        cikti[t] = (ic + isaret * a, a, n - 1, puan) if n > 1 else None
        sol, sag = cikti["sol"], cikti["sag"]
    return cikti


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
                     tolerans: float, agirlikli: bool = False):
    """Verilen çizgiler boyunca ardışık kesikli çizgi merkezleri arasındaki 1/(y−y_u) farkları.

    ``agirlikli``: (farklar, ağırlıklar) döner. Görüntüde birbirine çok yakın (kare
    yüksekliğinin %3'ünden az) çiftler atılır: uzakta çizgiler sıkışır, kıvrılan yolda ışından
    ayrılır ve merkezleri birkaç piksel hatayla ölçülür. Kalan çiftlerin ağırlığı piksel
    uzaklığıdır (yakındaki, büyük görünen çizgiler daha kesin ölçülür)."""
    from .kalibrasyon import _isin_profili, _kesikli_merkezleri

    farklar, agirliklar = [], []
    min_px = 0.03 * goruntu.shape[0]
    for egim in egimler:
        profil = _isin_profili(goruntu, xk, yu, egim, ys, tolerans)
        if profil.max() <= 0:
            continue
        esik = max(10.0, 0.45 * np.percentile(profil, 97))
        merkezler = _kesikli_merkezleri(profil, ys, esik)
        if len(merkezler) < 3:
            continue
        for a, b in zip(merkezler[:-1], merkezler[1:]):
            if agirlikli and b - a < min_px:
                continue
            farklar.append(1 / (a - yu) - 1 / (b - yu))
            agirliklar.append(b - a)
    return (farklar, agirliklar) if agirlikli else farklar


def k_fiziksel_aralik(l_olcek: float, yu: float, w: int, h: int,
                      gorus_acisi: tuple[float, float] = (19.0, 110.0)) -> tuple[float, float]:
    """Yanal ölçekle tutarlı boyuna ölçek (K) aralığı.

    İğne deliği kamerada, odak uzaklığı f (piksel) ve kameranın aşağı bakış açısı θ ise
    yoldaki bir noktanın ufka uzaklığı y − y_u = f·H / (cos θ · Z_c) olur (H: kamera yüksekliği).
    Buradan yanal ölçek H / cos θ, boyuna ölçek K = f·H / cos² θ ve tan θ = (h/2 − y_u) / f
    bulunur; yani K = yanal ölçek · √(f² + (h/2 − y_u)²). Yatay görüş açısı makul bir aralıkta
    tutulunca K'nın alabileceği değerler sınırlanır: kesikli çizgi periyodunun yanlış katına
    (harmoniğine) kilitlenen ölçüm, örneğin dron görüntüsünde, böylece elenir.
    """
    d = h / 2 - yu
    f = [0.5 * w / np.tan(np.radians(a / 2)) for a in (gorus_acisi[1], gorus_acisi[0])]
    return float(l_olcek * np.hypot(f[0], d)), float(l_olcek * np.hypot(f[1], d))


def gorus_acisi(k: float, l_olcek: float, yu: float, w: int, h: int) -> float | None:
    """Boyuna ve yanal ölçeğin birlikte gerektirdiği yatay görüş açısı (derece); bkz.
    ``k_fiziksel_aralik``. İki ölçek hiçbir kamerayla tutarlı değilse None."""
    q = (k / l_olcek) ** 2 - (h / 2 - yu) ** 2
    return float(2 * np.degrees(np.arctan(0.5 * w / np.sqrt(q)))) if q > 0 else None


def _olagan_aci(k: float, l_olcek: float, yu: float, w: int, h: int, aralik=(25.0, 100.0)) -> bool:
    a = gorus_acisi(k, l_olcek, yu, w, h)
    return a is not None and aralik[0] <= a <= aralik[1]


def k_yogunluktan(farklar: list[float], agirliklar: list[float],
                  k_aralik: tuple[float, float]) -> tuple[float, float] | None:
    """Ardışık kesikli çizgi çiftlerinin en sık verdiği tek-periyot ölçeği (K / periyot_m).

    Her çift (piksel uzaklığıyla ağırlıklı) bir K önerir; fiziksel aralıkta önerilerin
    yoğunluk tepesi alınır. Tepe, bir çizginin atlandığı 2–3 periyotluk çiftlerden geliyorsa
    (tepenin yarısında / üçte birinde de yeterli destek varsa) o alınır."""
    from .kalibrasyon import KESIKLI_PERIYOT_M

    if len(farklar) < 3:
        return None
    oneri = KESIKLI_PERIYOT_M / np.asarray(farklar, float)
    w = np.asarray(agirliklar, float)
    alt = k_aralik[0] * KESIKLI_PERIYOT_M / max(KESIKLI_STANDARTLARI.values())
    ust = k_aralik[1] * KESIKLI_PERIYOT_M / min(KESIKLI_STANDARTLARI.values())
    secili = (oneri >= alt / 4) & (oneri <= ust)   # 4 periyottan uzun ya da bir periyottan kısa çift gürültüdür
    oneri, w = oneri[secili], w[secili]
    if len(oneri) < 3:
        return None
    izgara = np.exp(np.arange(np.log(alt), np.log(ust), 0.002))
    yogunluk = (w[None] * np.exp(-0.5 * ((np.log(izgara)[:, None] - np.log(oneri)[None]) / 0.06) ** 2)).sum(1)
    tepe = izgara[int(np.argmax(yogunluk))]
    for bol in (3, 2):
        if tepe / bol >= alt and yogunluk[int(np.argmin(np.abs(izgara - tepe / bol)))] >= 0.5 * yogunluk.max():
            tepe /= bol
            break
    yakin = np.abs(np.log(oneri / tepe)) < 0.12
    if yakin.sum() < 3:
        return None
    k = float(np.average(oneri[yakin], weights=w[yakin]))
    return k / KESIKLI_PERIYOT_M, float(np.std(oneri[yakin]) / k)


def k_kesikliden(farklar, k_aralik: tuple[float, float] | None = None) -> tuple[float, float] | None:
    """Kesikli çizgi periyodu başına K (K / periyot_m) ve göreli saçılım.

    ``farklar``: farklar listesi ya da (farklar, ağırlıklar). ``k_aralik``: boyuna ölçeğin
    (metre cinsinden K) fiziksel aralığı; periyot bilinmediği için en kısa ve en uzun standart
    periyotla genişletilerek kullanılır."""
    from .kalibrasyon import KESIKLI_PERIYOT_M, _periyot_k

    aralik = None
    if k_aralik:
        periyotlar = KESIKLI_STANDARTLARI.values()
        aralik = (k_aralik[0] * KESIKLI_PERIYOT_M / max(periyotlar), k_aralik[1] * KESIKLI_PERIYOT_M / min(periyotlar))
    try:
        if isinstance(farklar, tuple):
            k, std = _periyot_k(farklar[0], aralik, farklar[1])
        else:
            k, std = _periyot_k(farklar, aralik)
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

    Önce yol düz kabul edilerek kalibre edilir; ardından şerit çizgileri izlenip
    viraj aranır. Viraj varsa görüntü ve izler düzeltilip kalibrasyon yinelenir.
    Son olarak her şerit sınırı yoldaki boyalı çizgiye ayrı ayrı oturtulur.
    """
    kal, ayrinti = _geometri_kalibre(izler, zemin, serit_genisligi, kesikli_periyot)
    kal.serit_sinirlari = serit_sinirlarini_oturt(zemin, kal, ayrinti.get("goruntu_turu", "parlak"))
    oturan = sum(1 for sinirlar in (kal.serit_sinirlari or {}).values() for n, sinir in enumerate(sinirlar)
                 if max(abs(p[1] - n * kal.serit_genisligi) for p in sinir) > 0.05)
    if oturan:
        kal.notlar = (kal.notlar or []) + [
            f"{oturan} şerit sınırı yoldaki boyalı çizgiye ayrıca oturtuldu (şerit genişlikleri eşit "
            f"değil, birleşen şerit ya da genişleyen kenar var); şeritler bu çizgilere göre atanır."]
    ayrinti["oturan_sinir"] = oturan
    return kal, ayrinti


def _geometri_kalibre(izler: list[IzVerisi], zemin: np.ndarray, serit_genisligi: float,
                      kesikli_periyot: float | None):
    """Eşit aralıklı şerit modeli (düz ya da virajlı yol); bkz. ``genel_kalibre``."""
    xk, yu, notlar, vp_zayif = _kacis_noktasi(izler, zemin)
    kal, ayrinti = _duz_kalibre(izler, zemin, xk, yu, list(notlar), vp_zayif, serit_genisligi, kesikli_periyot)
    egri = egrilik_kestir(zemin, kal, ayrinti)
    if egri is None:
        return kal, ayrinti
    c, sinir, xk_e = egri["c"], egri["sinir"], egri["xk"]
    # Düz tarakla başlayan izleme virajı biraz eksik ölçer: düzeltilmiş görüntüde yeniden
    # kurulan tarakla kalan eğrilik ölçülüp eklenir (iki tur yeterli).
    for _ in range(2):
        kal, ayrinti = _duz_kalibre(egri_duzelt_izler(izler, yu, c, sinir), egri_duzelt_goruntu(zemin, yu, c, sinir),
                                    xk_e, yu, list(notlar), vp_zayif, serit_genisligi, kesikli_periyot)
        kalan = egrilik_kestir(egri_duzelt_goruntu(zemin, yu, c, sinir), kal, ayrinti, kabul_esigi=False)
        if kalan is None:
            break
        c, xk_e = c + kalan["c"], kalan["xk"]
        egri["hata"] = kalan["hata"]
        if abs(kalan["c"]) / sinir < 1.0:       # en uzak satırda 1 px'ten az düzeltme
            break
    l_olcek = np.mean([kal.sol_olcek, kal.sag_olcek])
    yaricap = kal.boyuna_k ** 2 / (2 * abs(c) * l_olcek)
    yaricap_yazi = f"{yaricap:,.0f}".replace(",", ".")
    viraj = (f"Yol virajlı ({'sağa' if c > 0 else 'sola'} kıvrılıyor, yarıçap ≈ {yaricap_yazi} m"
             f"); şerit çizgileri uzağa doğru izlenip ortak eğriye oturtuldu (ölçüm hatası "
             f"{egri['hata_duz']:.1f} → {egri['hata']:.1f} px). Şeritler eğri olarak kullanılır.")
    kal2, ayrinti2 = _duz_kalibre(egri_duzelt_izler(izler, yu, c, sinir), egri_duzelt_goruntu(zemin, yu, c, sinir),
                                  xk_e, yu, list(notlar) + [viraj], vp_zayif, serit_genisligi, kesikli_periyot)
    kal2.egrilik, kal2.egrilik_siniri = round(float(c), 1), round(float(sinir), 1)
    ayrinti2["egri"] = {**egri, "c": c, "xk": xk_e}
    return kal2, ayrinti2


def _kacis_noktasi(izler: list[IzVerisi], zemin: np.ndarray) -> tuple[float, float, list[str], bool]:
    """Kaçış noktası (x_k, y_u), açıklama notları ve noktanın zayıf dayanaklı olup olmadığı."""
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
    else:
        # Sıkışık trafikte kuyruktaki aracın alt kısmı öndeki araçça örtülür, kutu tabanı
        # yanıltıcı olur ve iz doğruları kayar. Yolun kendi çizgileri aynı bölgede çok daha
        # güçlü (en az 3 kat) desteklenen bir kaçış noktası gösteriyorsa o kullanılır. Bölge
        # şartı, virajdaki ya da bariyerdeki çizgilerin uzak bir sahte noktaya çekmesini önler.
        try:
            q, ic_q = kacis_noktasi_izlerden(parca_dogrulari(parcalar, h), tolerans_derece=1.0, deneme=800)
        except RuntimeError:
            q, ic_q = None, []
        if (q is not None and len(ic_q) >= 8 and abs(q[0] - p[0]) < 0.15 * w
                and parca_destegi(q, parcalar) >= 3 * parca_destegi(p, parcalar)):
            notlar.append(f"Kaçış noktası yolun {len(ic_q)} çizgi parçasından bulundu; araç izlerinin "
                          "gösterdiği nokta çizgilerce desteklenmiyor (sıkışık trafikte kutu tabanı örtülür).")
            p, cizgiden = q, True
    p_ince, cizgi_adedi = kacis_noktasi_incelt(p, parcalar)
    if cizgiden:
        pass
    elif cizgi_adedi:
        notlar.append(f"Kaçış noktası {len(ic_izler)} araç izi ve {cizgi_adedi} şerit çizgisi parçasından bulundu.")
    else:
        notlar.append(f"Kaçış noktası {len(ic_izler)} araç izinden bulundu (çizgiyle inceltilemedi).")
    zayif = len(ic_izler) < 6 and cizgi_adedi == 0 and not cizgiden
    return float(p_ince[0]), float(p_ince[1]), notlar, zayif


def _duz_kalibre(izler: list[IzVerisi], zemin: np.ndarray, xk: float, yu: float, notlar: list[str],
                 vp_zayif: bool, serit_genisligi: float, kesikli_periyot: float | None):
    """Kaçış noktası bilinen (düz ya da düzeltilmiş) yol için şeritler, ölçekler ve ölçüm aralığı."""
    from .kalibrasyon import YolKalibrasyonu

    h, w = zemin.shape[:2]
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
    profil_ana = egim_profili(gorseller[sira[0]], xk, yu, egimler, ys)
    profil_ek = egim_profili(gorseller[sira[1]], xk, yu, egimler, ys)
    ana = serit_cizgileri(profil_ana, egimler, 0.25 * adim0)
    ek = serit_cizgileri(profil_ek, egimler, 0.25 * adim0)
    if len(ana):
        ek = ek[np.min(np.abs(ek[:, None] - ana[None, :]), axis=1) > 0.3 * adim0]
    cizgiler = np.sort(np.r_[ana, ek])
    # Tarak için sürekli kanıt profili: ana görüntü tam, diğeri (hale tepeleri üretebildiği için) 0,7 ağırlıkla
    pencere = int(round(0.04 * adim0 / (egimler[1] - egimler[0])))
    kanit = np.maximum(_kanit_profili(profil_ana, pencere), 0.7 * _kanit_profili(profil_ek, pencere))
    ince = max(1, int(round(0.006 * adim0 / (egimler[1] - egimler[0]))))
    kanit_ince = np.maximum(_kanit_profili(profil_ana, ince, yumusak=True),
                            0.7 * _kanit_profili(profil_ek, ince, yumusak=True))
    tarak = serit_taragi(kanit, egimler, yollar, adim0, kanit_ince=kanit_ince,
                         kesikli_mi=lambda e: cizgi_kesikli_mi(gorseller, sira, xk, yu, e, ys, 0.08 * adim0))

    taraflar, adimlar, guven_puan = {}, [], 0
    for taraf, isaret in (("sol", -1), ("sag", 1)):
        araclar = yollar[taraf]
        if len(araclar) < 3:
            taraflar[taraf] = None
            continue
        yapi = tarak[taraf]
        if yapi is not None and yapi[3] < 0.35:
            notlar.append(f"{taraf} taşıt yolunda şerit çizgileri zayıf (tarak puanı {yapi[3]:.2f}); "
                          "şerit konumları yaklaşıktır.")
        if yapi is None:
            a = isaret * araclar
            ic = float(isaret * (np.percentile(a, 10) - 0.5 * adim0))
            n = int(np.clip(np.ceil((np.percentile(a, 90) - isaret * ic) / adim0 - 0.2), 1, 6))
            yapi = (ic, adim0, n, 0)
            notlar.append(f"{taraf} taşıt yolunda şerit çizgisi bulunamadı; şerit genişliği araç boyutundan tahmin edildi.")
        else:
            guven_puan += 1 if yapi[3] >= 0.35 else 0
            adimlar.append(yapi[1])
        taraflar[taraf] = yapi
    adim = float(np.median(adimlar)) if adimlar else adim0
    l_olcek = serit_genisligi / adim

    # kesikli çizgilerden boyuna ölçek
    cizgi_egimleri = [ic + (isaret) * k * y[1] for (t, isaret) in (("sol", -1), ("sag", 1))
                      if (y := taraflar.get(t)) for ic in [y[0]] for k in range(y[2] + 1)]
    km, km_std, km_kaynak = None, None, None
    for tur in sira:
        sonuc = k_kesikliden(kesikli_farklari(gorseller[tur], xk, yu, cizgi_egimleri, ys, 0.02 * adim / 0.5),
                             k_fiziksel_aralik(l_olcek, yu, w, h))
        if sonuc and sonuc[1] < 0.12:
            km, km_std, km_kaynak = sonuc[0], sonuc[1], tur
            break
    # Periyot uyumu alışılmadık bir kamera açısı gerektiriyorsa (ör. dron görüntüsünde uzaktaki
    # sıkışık ya da kıvrılan çizgiler harmoniği yanıltır), ardışık çizgi çiftlerinin en sık
    # verdiği periyoda bakılır; o makul bir açı veriyorsa alınır.
    if km is None or not _olagan_aci(km * 12.0, l_olcek, yu, w, h):
        for tur in sira:
            yedek = k_yogunluktan(*kesikli_farklari(gorseller[tur], xk, yu, cizgi_egimleri, ys, 0.02 * adim / 0.5,
                                                    agirlikli=True), k_fiziksel_aralik(l_olcek, yu, w, h))
            if yedek and _olagan_aci(yedek[0] * 12.0, l_olcek, yu, w, h):
                notlar.append("Kesikli çizgi periyodu, ardışık çizgi çiftlerinin en sık verdiği aralıktan bulundu "
                              "(periyot uyumu alışılmadık bir kamera açısı veriyordu).")
                km, km_std, km_kaynak = yedek[0], yedek[1], tur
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
    if vp_zayif:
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
        sol_olcek=round(serit_genisligi / sol[1] if sol and sol[3] else l_olcek, 3),
        sag_olcek=round(serit_genisligi / sag[1] if sag and sag[3] else l_olcek, 3),
        serit_sayisi=max(sol[2] if sol else 0, sag[2] if sag else 0), serit_genisligi=serit_genisligi,
        kaynak="genel otomatik kalibrasyon", boyuna_k_goreli_std=None if km_std is None else round(km_std, 4),
        sol_serit_sayisi=sol[2] if sol else 0, sag_serit_sayisi=sag[2] if sag else 0,
        taraf_yon=yollar["taraf_yon"], olcum_araligi=aralik, kesikli_periyot_m=periyot,
        guven=guven, notlar=notlar,
    )
    ayrinti = {"cizgiler": cizgiler.tolist(), "taraflar": taraflar, "adaylar": adaylar, "sari_kenar": sari,
               "km": km, "km_kaynak": km_kaynak, "iz_sayisi": len(ozetler), "adim0": adim0,
               "goruntu_turu": sira[0]}
    return kal, ayrinti


# ================================================================ viraj
def _egri_uydur(olcumler: list[tuple[int, float, float]], cizgi_sayisi: int, u_ref: float,
                egri: bool = True, sonum: float = 0.0) -> tuple[float, float, np.ndarray, float]:
    """``x = x_k + s_j·u + c/u`` modelini (x_k, c ortak; s_j çizgi başına) dayanıklı biçimde uydurur.

    ``egri=False``: c = 0 (düz yol). ``sonum``: c üzerinde küçültme (izleme sırasında, uzak
    ölçümler gelmeden eğrinin uçmasını önler). Döndürür: x_k, c, s, ortanca hata (px).
    """
    n = len(olcumler)
    a = np.zeros((n, 2 + cizgi_sayisi))
    b = np.empty(n)
    for i, (j, u, x) in enumerate(olcumler):
        a[i, 0], a[i, 1], a[i, 2 + j], b[i] = 1.0, (1.0 / u if egri else 0.0), u, x
    if sonum:
        satir = np.zeros(2 + cizgi_sayisi)
        satir[1] = sonum / u_ref
        a, b = np.vstack([a, satir]), np.r_[b, 0.0]
    sutun = np.abs(a).sum(0) > 0
    agirlik = np.ones(len(b))
    cozum = np.zeros(a.shape[1])
    for _ in range(6):                      # Huber ağırlıklı yinelemeli en küçük kareler
        cozum[sutun] = np.linalg.lstsq(a[:, sutun] * agirlik[:, None], b * agirlik, rcond=None)[0]
        kalan = b - a @ cozum
        olcek = 1.4826 * np.median(np.abs(kalan[:n])) + 0.5
        agirlik = np.minimum(1.0, 2 * olcek / np.maximum(np.abs(kalan), 1e-9))
        if sonum:
            agirlik[-1] = 1.0
    kalan = (b - a @ cozum)[:n]
    return float(cozum[0]), float(cozum[1]), cozum[2:], float(np.sqrt(np.median(kalan ** 2)))


def serit_izle(goruntu: np.ndarray, xk: float, yu: float, ys: np.ndarray, egimler: list[float],
               adim: float, bant_sayisi: int = 22) -> list[tuple[int, float, float]]:
    """Şerit çizgilerini kameradan uzağa doğru bant bant izler.

    Her bantta her çizgi, o ana kadarki ölçümlere uydurulan eğrinin öngördüğü yerin
    ±0,3 şerit genişliği içinde aranır (kesikli çizginin boşluğuna denk gelen bant atlanır).
    Döndürür: (çizgi no, u = y − y_u, x) ölçümleri.
    """
    w = goruntu.shape[1]
    sinirlar = np.linspace(ys[-1], ys[0], bant_sayisi + 1).astype(int)
    u_ref = ys[0] - yu
    xk_m, c_m, s_m = xk, 0.0, np.array(egimler, float)
    olcumler: list[tuple[int, float, float]] = []
    gucler: list[list[float]] = [[] for _ in egimler]
    for b in range(bant_sayisi):
        yb = np.arange(sinirlar[b + 1], sinirlar[b])
        if len(yb) < 2:
            continue
        u = yb - yu
        uc = float(u.mean())
        yarim = int(0.3 * adim * uc) + 1
        kaydir = np.arange(-yarim, yarim + 1)
        for j in range(len(egimler)):
            xs = np.rint(xk_m + s_m[j] * u + c_m / u)[None, :] + kaydir[:, None]
            icerde = (xs >= 1) & (xs < w - 1)
            if icerde.mean() < 0.8:
                continue
            xs = np.clip(xs, 1, w - 2).astype(int)
            yy = np.broadcast_to(yb, xs.shape)
            v = np.maximum(np.maximum(goruntu[yy, xs - 1], goruntu[yy, xs]), goruntu[yy, xs + 1]) * icerde
            k = max(1, len(yb) // 2)
            puan = np.partition(v, -k, axis=1)[:, -k:].mean(1)    # bandın en parlak yarısı
            i = int(np.argmax(puan))
            esik = max(12.0, 0.35 * float(np.median(gucler[j]))) if gucler[j] else 12.0
            if puan[i] < esik or puan[i] < 1.6 * float(np.median(puan)):
                continue
            gucler[j].append(float(puan[i]))
            olcumler.append((j, uc, float(xk_m + s_m[j] * uc + c_m / uc + kaydir[i])))
        if len(olcumler) >= 2 * len(egimler):
            xk_m, c_m, s_yeni, _ = _egri_uydur(olcumler, len(egimler), u_ref, sonum=3.0 * np.sqrt(len(olcumler)))
            olculen = np.zeros(len(egimler), bool)
            olculen[[o[0] for o in olcumler]] = True
            s_m = np.where(olculen, s_yeni, s_m)
    return olcumler


def egrilik_kestir(zemin: np.ndarray, kal, ayrinti: dict, kabul_esigi: bool = True) -> dict | None:
    """Düz kabul edilerek bulunan şerit çizgilerinde viraj var mı?

    Viraj kabul koşulları (düz yolda sahte eğriyi önler): eğri model ortanca ölçüm hatasını
    en az %40 azaltmalı ve en uzak ölçülen satırda en az bir şerit genişliği kayma vermeli.
    ``kabul_esigi=False``: koşullar aranmaz (düzeltilmiş görüntüde kalan eğriliği ölçmek için).
    Döndürür: {"xk", "c", "sinir", "hata", "hata_duz", "olcum"} ya da None.
    """
    h = zemin.shape[0]
    xk, yu = kal.kacis_x, kal.ufuk_y
    egimler, adimlar = [], []
    for taraf, isaret in (("sol", -1), ("sag", 1)):
        yapi = ayrinti["taraflar"].get(taraf)
        if yapi:
            egimler += [yapi[0] + isaret * k * yapi[1] for k in range(yapi[2] + 1)]
            adimlar.append(yapi[1])
    if len(egimler) < 2:
        return None
    adim = float(np.median(adimlar))
    goruntu = cizgi_goruntuleri(zemin)[ayrinti.get("goruntu_turu", "parlak")]
    ys = (np.arange(int(yu + max(0.04 * (h - yu), 10)), h - 3) if yu > 0
          else np.arange(int(0.1 * h), h - 3))
    olcumler = serit_izle(goruntu, xk, yu, ys, egimler, adim)
    if len(olcumler) < 3 * len(egimler):
        return None
    sinir = float(ys[0] - yu)
    xk_e, c, _, hata = _egri_uydur(olcumler, len(egimler), sinir)
    _, _, _, hata_duz = _egri_uydur(olcumler, len(egimler), sinir, egri=False)
    u_uzak = min(o[1] for o in olcumler)
    if kabul_esigi and (hata > 0.6 * hata_duz or abs(c / u_uzak) < adim * u_uzak):
        return None
    return {"xk": xk_e, "c": c, "sinir": sinir, "hata": hata, "hata_duz": hata_duz, "olcum": len(olcumler)}


def egri_duzelt_goruntu(goruntu: np.ndarray, yu: float, c: float, sinir: float) -> np.ndarray:
    """Viraj kaymasını satır satır geri alır: şerit çizgileri kaçış noktasından çıkan doğrular olur."""
    from .kalibrasyon import egri_kaymasi

    h, w = goruntu.shape[:2]
    kayma = egri_kaymasi(np.arange(h) - yu, c, sinir).astype(np.float32)
    harita_x = np.arange(w, dtype=np.float32)[None, :] + kayma[:, None]
    harita_y = np.repeat(np.arange(h, dtype=np.float32)[:, None], w, axis=1)
    return cv2.remap(goruntu, harita_x, harita_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def egri_duzelt_izler(izler: list[IzVerisi], yu: float, c: float, sinir: float) -> list[IzVerisi]:
    """Araç izlerinin x koordinatlarından viraj kaymasını çıkarır."""
    from .kalibrasyon import egri_kaymasi

    return [replace(iz, x=list(iz.dizi("x") - egri_kaymasi(iz.dizi("y") - yu, c, sinir))) for iz in izler]


def _bant_puanlari(goruntu: np.ndarray, yb: np.ndarray, x_tahmin: np.ndarray, kaydir: np.ndarray) -> np.ndarray:
    """Tahmin edilen çizginin ``kaydir`` kadar yana kaydırılmış hallerinin bant içindeki parlaklığı
    (bandın en parlak yarısının ortalaması: kesikli çizginin boşlukları puanı düşürmez)."""
    w = goruntu.shape[1]
    xs = np.rint(x_tahmin)[None, :] + kaydir[:, None]
    icerde = (xs >= 1) & (xs < w - 1)
    xs = np.clip(xs, 1, w - 2).astype(int)
    yy = np.broadcast_to(yb, xs.shape)
    v = np.maximum(np.maximum(goruntu[yy, xs - 1], goruntu[yy, xs]), goruntu[yy, xs + 1]) * icerde
    k = max(1, len(yb) // 2)
    puan = np.partition(v, -k, axis=1)[:, -k:].mean(1)
    return np.where(icerde.mean(1) >= 0.8, puan, 0.0)


def _cizgi_puani(goruntu: np.ndarray, y_merkez: np.ndarray, x_merkez: np.ndarray, yari: int = 4) -> float:
    """Bir çizginin boyunca ortalama boya şiddeti (her noktada ±``yari`` satırın en parlak yarısı)."""
    h = goruntu.shape[0]
    puanlar = []
    for y, x in zip(y_merkez, x_merkez):
        yb = np.arange(max(0, int(y) - yari), min(h, int(y) + yari + 1))
        puanlar.append(_bant_puanlari(goruntu, yb, np.full(len(yb), x), np.array([0]))[0])
    return float(np.mean(puanlar)) if puanlar else 0.0


def cizgiyi_izle(goruntu: np.ndarray, x_model, ys: np.ndarray, genislik_px, bant_sayisi: int = 24) -> list[tuple]:
    """Modelin öngördüğü bir şerit sınırını görüntüdeki boyalı çizgiye oturtur.

    ``x_model(y)``: modelin çizgisi, ``genislik_px(y)``: o satırda bir şeridin piksel genişliği.
    Önce her bantta modelin ±0,14 şerit yakınındaki çizgiler aranır; modele en yakın, güçlü
    ve kameraya yakın eşleşme tohum olur. Oradan yakına ve uzağa doğru bant bant ilerlenir; her bantta
    çizgi, son ölçümlerin model çizgisinden sapma eğilimiyle öngörülen yerin ±0,14 şerit
    yakınında aranır (birleşen şerit, genişleyen kenar ve viraj böylece adım adım izlenir).
    Dar pencere ve yakınlık ağırlığı, refüj bariyeri ya da bordür gibi komşu parlak yapılara
    atlamayı önler.
    Döndürür: (bant orta satırı, ölçülen x, puan) listesi.
    """
    sinirlar = np.linspace(ys[0], ys[-1] + 1, bant_sayisi + 1).astype(int)
    bantlar = [np.arange(sinirlar[b], sinirlar[b + 1]) for b in range(bant_sayisi)]
    bantlar = [yb for yb in bantlar if len(yb) >= 2]
    if len(bantlar) < 4:
        return []

    def ara(b: int, kayma: float, yaricap: float):
        yb = bantlar[b]
        yc = float(yb.mean())
        r = max(2, int(yaricap * genislik_px(yc)))
        # Zemin düzeyi (medyan) daha geniş bir komşulukta ölçülür: uzakta dar pencereyi
        # çizginin kendisi doldurur ve tepe medyandan ayrışmaz.
        r_cevre = max(r, int(0.3 * genislik_px(yc)), 12)
        kaydir = np.arange(-r_cevre, r_cevre + 1) + int(round(kayma))
        puan = _bant_puanlari(goruntu, yb, x_model(yb.astype(float)), kaydir)
        # Aranan yere yakın çizgi yeğlenir: refüj bariyeri ya da bordür gibi parlak ama
        # uzaktaki yapılar, yakındaki daha sönük boya çizgisinin önüne geçmesin.
        yakinlik = np.exp(-0.5 * ((kaydir - kayma) / (0.06 * genislik_px(yc))) ** 2)
        ic = puan[1:-1]
        aday = ((ic >= puan[:-2]) & (ic >= puan[2:]) & (ic >= max(12.0, 1.6 * float(np.median(puan))))
                & (np.abs(kaydir[1:-1] - kayma) <= r))
        if not aday.any():
            return None
        i = 1 + int(np.argmax(np.where(aday, ic * yakinlik[1:-1], -1.0)))
        # çizgi birkaç piksel geniştir: tepe platosunun ağırlık merkezi alınır
        a, b = i, i
        while a > 0 and puan[a - 1] >= 0.8 * puan[i]:
            a -= 1
        while b < len(puan) - 1 and puan[b + 1] >= 0.8 * puan[i]:
            b += 1
        merkez = float(np.average(kaydir[a:b + 1], weights=puan[a:b + 1]))
        return yc, float(x_model(np.array([yc]))[0] + merkez), float(puan[i])

    tohumlar = []
    for b in range(len(bantlar)):
        o = ara(b, 0.0, 0.14)
        if o is not None:
            sapma = abs(o[1] - x_model(np.array([o[0]]))[0]) / genislik_px(o[0])
            if sapma <= 0.12:
                # Tohum: modele yakın, güçlü ve tercihen yakın bölgede (çizgilerin piksel olarak
                # birbirinden ayrık olduğu yerde); uzakta bariyer ile kenar çizgisi üst üste biner.
                puan = o[2] * np.exp(-0.5 * (sapma / 0.06) ** 2) * np.sqrt(genislik_px(o[0]) / genislik_px(ys[-1]))
                tohumlar.append((puan, b, o))
    if not tohumlar:
        return []
    _, b0, o0 = max(tohumlar)
    olcumler = {b0: o0}
    for adim in (1, -1):
        son: list[tuple] = [o0]
        kacan, b = 0, b0 + adim
        while 0 <= b < len(bantlar) and kacan < 4:
            yc = float(bantlar[b].mean())
            sapmalar = np.array([(o[0], o[1] - x_model(np.array([o[0]]))[0]) for o in son[-4:]])
            if len(sapmalar) >= 2 and np.ptp(sapmalar[:, 0]) > 0:
                kayma = float(np.polyval(np.polyfit(sapmalar[:, 0], sapmalar[:, 1], 1), yc))
            else:
                kayma = float(sapmalar[-1, 1])
            o = ara(b, kayma, 0.14)
            if o is None:
                kacan += 1
            else:
                kacan = 0
                olcumler[b] = o
                son.append(o)
            b += adim
    return [olcumler[b] for b in sorted(olcumler)]


def serit_sinirlarini_oturt(zemin: np.ndarray, kal, goruntu_turu: str = "parlak") -> dict | None:
    """Eşit aralıklı şerit modelinin her sınırını yoldaki gerçek boyalı çizgiye oturtur.

    Gerçek yolda şeritler her zaman eşit genişlikte değildir (birleşen şerit, geniş dış şerit,
    emniyet şeridi). Her sınır ayrı ayrı izlenir; ölçümlere modelden sapma olarak sağlam
    (aykırı değere dayanıklı) bir ikinci derece eğri uydurulur. Yeterince izlenemeyen ya da
    komşusuyla kesişen sınır için model çizgisi kalır.
    Döndürür: ``YolKalibrasyonu.serit_sinirlari`` biçiminde sözlük ya da hiçbiri izlenemediyse None.
    """
    h = zemin.shape[0]
    goruntu = cizgi_goruntuleri(zemin)[goruntu_turu]
    ay = kal.olcum_araligi or {}
    z_uzak = 1.15 * float(ay.get("gecerli_uzak", 80.0))
    y_ust = max(kal.ufuk_y + kal.boyuna_k / z_uzak, kal.ufuk_y + 8, 0)
    ys = np.arange(int(np.ceil(y_ust)), h - 2)
    if len(ys) < 40:
        return None
    sonuc, oturan = {}, 0
    for taraf in ("sol", "sag"):
        n_serit = kal.serit_adedi(taraf)
        if n_serit == 0:
            continue
        olcek = kal.sol_olcek if taraf == "sol" else kal.sag_olcek

        def genislik_px(y, olcek=olcek):
            return kal.serit_genisligi / olcek * (np.asarray(y, float) - kal.ufuk_y)

        z_ornek = kal.boyuna_k / (np.linspace(ys[0], ys[-1], 30) - kal.ufuk_y)
        sinirlar = []
        for n in range(n_serit + 1):
            yanal_m = n * kal.serit_genisligi

            def x_model(y, yanal_m=yanal_m):
                return np.array([kal.goruntu_noktasi(kal.boyuna_k / (yy - kal.ufuk_y), yanal_m, taraf)[0]
                                 for yy in np.atleast_1d(y)])

            olc = cizgiyi_izle(goruntu, x_model, ys, genislik_px)
            model_siniri = [[round(float(z), 2), round(yanal_m, 3)] for z in z_ornek[::-1]]
            if len(olc) < 6:
                sinirlar.append((model_siniri, 0))
                continue
            yc = np.array([o[0] for o in olc])
            sapma = (np.array([o[1] for o in olc]) - x_model(yc)) / genislik_px(yc)   # şerit genişliği biriminde
            kapsam = np.ptp(yc) / np.ptp(ys)
            if kapsam < 0.35:
                sinirlar.append((model_siniri, 0))
                continue
            t = (yc - ys[0]) / np.ptp(ys)
            derece = 2 if len(olc) >= 10 else 1
            agirlik = np.ones_like(t)
            for _ in range(5):       # Huber ağırlıklı en küçük kareler
                kat = np.polyfit(t, sapma, derece, w=np.sqrt(agirlik))
                artik = np.abs(sapma - np.polyval(kat, t))
                agirlik = np.where(artik < 0.06, 1.0, 0.06 / np.maximum(artik, 1e-9))
            # İzlenen çizgi modele bir yerde değmeli: bariyer ya da bordür modele paralel kalır,
            # birleşen şerit / genişleyen kenar / viraj ise modelle bir yerde çakışıp sonra ayrılır.
            degme = np.percentile(np.abs(sapma), 20)
            if np.median(artik) > 0.08 or degme > 0.1:
                sinirlar.append((model_siniri, 0))
                continue
            # Oturtulan çizgi, model çizgisinden belirgin biçimde daha çok boya üstünden geçmeli;
            # yoksa (ör. sıkışık trafikte araç izlerinin bıraktığı lekeyi izlediyse) model kalır.
            y_bant = np.linspace(yc.min(), yc.max(), 16)
            t_bant = (y_bant - ys[0]) / np.ptp(ys)
            puan_oturan = _cizgi_puani(goruntu, y_bant, x_model(y_bant) + np.polyval(kat, t_bant) * genislik_px(y_bant))
            puan_model = _cizgi_puani(goruntu, y_bant, x_model(y_bant))
            if puan_oturan < 1.15 * puan_model:
                sinirlar.append((model_siniri, 0))
                continue
            # ölçülen aralığın dışında sapma (metre olarak) uçtaki değerinde sabit tutulur
            t_ornek = np.clip((kal.ufuk_y + kal.boyuna_k / z_ornek - ys[0]) / np.ptp(ys), t.min(), t.max())
            y_ornek = kal.ufuk_y + kal.boyuna_k / z_ornek
            x_ornek = x_model(y_ornek) + np.polyval(kat, t_ornek) * genislik_px(y_ornek)
            yanal_ornek = kal.yanal(x_ornek, y_ornek, taraf)
            sinirlar.append(([[round(float(z), 2), round(float(v), 3)] for z, v in zip(z_ornek[::-1], yanal_ornek[::-1])],
                             len(olc)))
        # komşusunu kesen (0,3 m'den fazla yaklaşan) izlenmiş sınır modele döner; zayıf olan önce
        for _ in range(n_serit + 1):
            yanallar = np.array([[p[1] for p in s] for s, _ in sinirlar])
            dar = np.diff(yanallar, axis=0).min(1) < 0.3
            if not dar.any():
                break
            i = int(np.argmax(dar))
            j = i if sinirlar[i][1] and (not sinirlar[i + 1][1] or sinirlar[i][1] <= sinirlar[i + 1][1]) else i + 1
            if not sinirlar[j][1]:
                break
            z_m = [p[0] for p in sinirlar[j][0]]
            sinirlar[j] = ([[z, round(j * kal.serit_genisligi, 3)] for z in z_m], 0)
        oturan += sum(1 for _, d in sinirlar if d)
        sonuc[taraf] = [s for s, _ in sinirlar]
    return sonuc if oturan else None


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
    # Model daha önce takip için kullanıldıysa takipçi durumu kalır ve kutular onun süzgecinden
    # geçer; sayım yanlış çıkar. Temiz bir öngörücüyle başlanır ve sonunda yine sıfırlanır.
    takipciyi_sifirla(model)
    sayilar = {}
    for boyut in (640, 960, 1280):
        if boyut > 640 and boyut > genislik + 32:
            break
        sayilar[boyut] = sum(len(model.predict(k, imgsz=boyut, conf=0.3, classes=ARAC_SINIFLARI, verbose=False)[0].boxes)
                             for k in kareler)
    takipciyi_sifirla(model)
    secim = 640
    for boyut, adet in sayilar.items():
        if adet >= 1.25 * sayilar[secim] + len(kareler):  # anlamlı artış
            secim = boyut
    return secim
