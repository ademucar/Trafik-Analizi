"""Uçtan uca video analizi.

Akış:
    Video karesi
      -> Görüntü sabitleme (ORB + Lucas–Kanade, referans kareye)
      -> YOLOv8 araç tespiti + ByteTrack çoklu nesne takibi
      -> Genel otomatik kalibrasyon (araç izleri + şerit çizgileri) ile yol
         düzlemine (metre) dönüşüm; trafik yönü, şerit sayısı ve ölçüm aralığı
         videodan bulunur
      -> Geçiş sayımı, araç hızı, şerit, şerit değiştirme, ters yön, duran araç
      -> Araç rengi (asfalta göre ışık düzeltmesi + iz boyunca oylama)
      -> Pencere bazlı akım / yoğunluk / hız / hizmet düzeyi + güven kontrolü
      -> CSV / JSON / işaretli video (kuşbakışı harita ekli)
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import cv2
import numpy as np
import pandas as pd

from .ayarlar import (ARAC_SINIFLARI, BINEK_ARAC_ESDEGERI, CIKTI_KLASORU, EN_AZ_VIDEO_SN, EN_FAZLA_VIDEO_SN,
                      AnalizAyarlari)
from .genel_kalibrasyon import genel_kalibre, goruntu_boyutu_sec, iz_topla, sabitleyici_kur, takipciyi_sifirla
from .kalibrasyon import YolKalibrasyonu, kalibrasyon_ciz, otomatik_kalibre
from .renk import BELIRSIZ, RENK_BGR, RenkTahmincisi, yol_ornek_noktalari
from .ozet import (ANOMALI_SUTUNLARI, GECIS_SUTUNLARI, IZ_SUTUNLARI, KARE_SUTUNLARI, genel_ozet,
                   nan_temizle, pencere_ozetleri, takip_araligi_ekle)
from .sayim import IzYoneticisi
from .yol import cv2_yolu

YON_RENGI = {"gelen": (0, 165, 255), "giden": (255, 200, 0)}  # BGR: turuncu / camgöbeği
CIKTI_GENISLIK = 960

IlerlemeFn = Callable[[float, str], None]
OnizlemeFn = Callable[[np.ndarray], None]


@dataclass
class AnalizSonucu:
    klasor: Path
    ozet: dict
    gecisler: pd.DataFrame
    kareler: pd.DataFrame
    pencereler: pd.DataFrame
    anomaliler: pd.DataFrame
    izler: pd.DataFrame
    video_yolu: Path | None


def _video_denetle(video_yolu: Path) -> None:
    """Video açılamıyorsa ya da ölçüm için çok kısaysa anlaşılır bir hata verir."""
    video = cv2.VideoCapture(cv2_yolu(video_yolu))
    ok = video.isOpened() and video.read()[0]
    fps = video.get(cv2.CAP_PROP_FPS) if ok else 0
    kare = video.get(cv2.CAP_PROP_FRAME_COUNT) if ok else 0
    video.release()
    if not ok:
        raise ValueError(f"Video açılamadı: {video_yolu.name}. Dosya bozuk ya da desteklenmeyen bir biçimde olabilir.")
    sure = kare / fps if fps and fps > 0 else 0
    if 0 < sure < EN_AZ_VIDEO_SN:
        raise ValueError(f"Video çok kısa ({sure:.0f} sn). Ölçüm için en az {EN_AZ_VIDEO_SN:.0f} saniyelik "
                         f"video gerekir.")


def kalibrasyon_hazirla(video_yolu: Path, model=None, imgsz: int = 640, cikti: Path | None = None,
                        ilerleme=None, serit_genisligi: float = 3.65,
                        kesikli_periyot: float | None = None) -> tuple[YolKalibrasyonu, np.ndarray]:
    """Videonun kalibrasyonunu yükler; yoksa videodan otomatik üretip kaydeder.

    Kalibrasyon dosyası (``<video>.kalibrasyon.json``) varsa olduğu gibi
    kullanılır; elle düzeltilmiş bir dosya böylece korunur. Yoksa genel
    otomatik kalibrasyon çalışır (bkz. ``genel_kalibrasyon``): videonun ilk
    bölümündeki araç izleri ve araçsız arka plan görüntüsü kullanılır.
    """
    video = cv2.VideoCapture(cv2_yolu(video_yolu))
    ok, referans = video.read()
    video.release()
    if not ok:
        raise FileNotFoundError(f"Video okunamadı: {video_yolu}")
    kal_yolu = video_yolu.with_suffix(".kalibrasyon.json")
    if kal_yolu.exists():
        return YolKalibrasyonu.yukle(kal_yolu), referans

    if model is None:
        from ultralytics import YOLO

        from .ayarlar import VARSAYILAN_MODEL
        model = YOLO(str(VARSAYILAN_MODEL), task="detect")
    izler, referans, zemin, _ = iz_topla(video_yolu, model, en_fazla_sn=45.0, hedef_fps=10.0, imgsz=imgsz,
                                         ilerleme=ilerleme)
    try:
        kal, _ = genel_kalibre(izler, zemin, serit_genisligi=serit_genisligi, kesikli_periyot=kesikli_periyot)
    except RuntimeError as hata:
        # Araç izi yetersizse eski (sarı kenar çizgisi tabanlı) yöntem denenir
        try:
            kal = otomatik_kalibre(zemin)
            kal.kaynak = f"sarı kenar çizgisi yöntemi (genel yöntem başarısız: {hata})"
            kal.guven = "orta"
        except RuntimeError:
            neden = str(hata).rstrip(".")
            neden = neden[:1].lower() + neden[1:]
            raise RuntimeError(f"Otomatik kalibrasyon yapılamadı ({neden}). Video, kameranın yola baktığı ve "
                               f"araçların aktığı bir otoyol görüntüsü olmalıdır.") from hata
    kal.kaydet(kal_yolu)
    if cikti is not None:
        cikti.mkdir(parents=True, exist_ok=True)
        _jpg_yaz(cikti / "arka_plan.jpg", zemin)
        _jpg_yaz(cikti / "kalibrasyon.jpg", kalibrasyon_ciz(zemin, kal, _ciz_uzakliklari(kal)))
    return kal, referans


def _ciz_uzakliklari(kal: YolKalibrasyonu) -> tuple:
    a = kal.olcum_araligi
    if not a:
        return (15, 20, 30, 40, 60, 80)
    z0, z1 = a["gecerli_yakin"], a["gecerli_uzak"]
    return tuple(int(round(z)) for z in np.geomspace(z0, z1, 6))


def olcum_ayarlarini_uygula(ay: AnalizAyarlari, kal: YolKalibrasyonu) -> AnalizAyarlari:
    """Kalibrasyonun bulduğu ölçüm aralığını (sayım çizgisi, bölge, geçerli aralık) ayarlara işler."""
    from dataclasses import replace

    if not ay.olcum_otomatik or not kal.olcum_araligi:
        return ay
    a = kal.olcum_araligi
    return replace(ay, sayim_mesafesi=a["sayim_mesafesi"], bolge_yakin=a["bolge_yakin"], bolge_uzak=a["bolge_uzak"],
                   gecerli_yakin=a["gecerli_yakin"], gecerli_uzak=a["gecerli_uzak"])


def _jpg_yaz(yol: Path, goruntu: np.ndarray) -> None:
    ok, veri = cv2.imencode(".jpg", goruntu, [cv2.IMWRITE_JPEG_QUALITY, 90])
    if ok:
        yol.write_bytes(veri.tobytes())


class _VideoYazici:
    """Tarayıcıda oynatılabilen H.264 MP4 yazar (imageio-ffmpeg)."""

    def __init__(self, yol: Path, fps: float, boyut: tuple[int, int]):
        import imageio_ffmpeg

        self.yol = yol
        self._gen = imageio_ffmpeg.write_frames(
            str(yol), boyut, fps=fps, codec="libx264", quality=6, macro_block_size=1,
            pix_fmt_out="yuv420p", ffmpeg_log_level="error",
        )
        self._gen.send(None)

    def yaz(self, bgr: np.ndarray) -> None:
        self._gen.send(np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))

    def kapat(self) -> None:
        self._gen.close()


# =========================================================== çizim yardımcıları
def plaka_bulaniklastir(kare: np.ndarray, kutular, min_genislik: int = 120) -> None:
    """KVKK: yakın (büyük) araçlarda plakanın bulunduğu tampon bölgesini bulanıklaştırır.

    Plaka okunabilecek kadar büyük kutularda, kutunun alt-orta bölgesi
    (genişliğin %40'ı, yüksekliğin alt %38'i) pikselleştirilir (6×4 bloğa
    indirgenip geri büyütülür; geri döndürülemez ve büyük çekirdekli Gauss
    bulanıklığından çok daha hızlıdır). Sistem plaka okumaz; bu yalnızca
    paylaşılan videodaki kişisel veriyi gizler.
    """
    for x1, y1, x2, y2, *_ in kutular:
        w, h = x2 - x1, y2 - y1
        if w < min_genislik:
            continue
        bx1, bx2 = max(int(x1 + 0.30 * w), 0), int(x2 - 0.30 * w)
        by1, by2 = max(int(y1 + 0.60 * h), 0), int(y2 - 0.02 * h)
        bolge = kare[by1:by2, bx1:bx2]
        if bolge.shape[0] > 4 and bolge.shape[1] > 6:
            kucuk = cv2.resize(bolge, (6, 4), interpolation=cv2.INTER_AREA)
            kare[by1:by2, bx1:bx2] = cv2.resize(kucuk, (bolge.shape[1], bolge.shape[0]), interpolation=cv2.INTER_NEAREST)


@dataclass
class Bolge:
    """Bir karedeki ölçüm uzaklıkları (m, referans karenin yol koordinatlarında)."""
    sayim: float
    bolge_yakin: float
    bolge_uzak: float
    gecerli_yakin: float
    gecerli_uzak: float


class KayanBolge:
    """Ölçüm bölgesi ve sayım çizgisi görüntü satırlarına bağlıdır, yere değil.

    Yalnızca ilerleyen kamerada (ileri uçan dron) kullanılır: referans karede bölge hangi
    görüntü satırlarındaysa, her karede o satırların gördüğü yer ölçülür (satır noktası
    kare -> referans homografisiyle yola taşınır); bölge kamerayla birlikte ilerler ve
    görüntüden çıkmaz. Uzaklıklar referans karenin yol koordinatlarında olduğundan hızlar
    yine yere göre ölçülür. Yerinde duran kamera dönse ya da titrese de bölge yerde sabit
    kalır (``ilerliyor=False``); aksi hâlde dönen kamerada sayım çizgisi yolda kayardı.
    """

    def __init__(self, kal: YolKalibrasyonu, ay: AnalizAyarlari):
        self.kal = kal
        self.temel = Bolge(ay.sayim_mesafesi, ay.bolge_yakin, ay.bolge_uzak, ay.gecerli_yakin, ay.gecerli_uzak)
        taraf = "sol" if kal.serit_adedi("sol") else "sag"
        self._noktalar = np.float32([[kal.goruntu_noktasi(z, 0.0, taraf)] for z in vars(self.temel).values()])
        self.son = self.temel

    def guncelle(self, h: np.ndarray, ilerliyor: bool = True) -> Bolge:
        if not ilerliyor:
            self.son = self.temel
            return self.son
        y = cv2.perspectiveTransform(self._noktalar, h)[:, 0, 1] - self.kal.ufuk_y
        if (y > 1.0).all():
            z = self.kal.boyuna_k / y
            if np.all(np.diff(z[[3, 1, 0, 2, 4]]) >= 0):   # sıra korunmuş (yakın < sayım < uzak)
                self.son = Bolge(*map(float, z))
        return self.son

    def uzunluk_orani(self) -> float:
        """Temel yoğunluk bölgesi uzunluğunun anlık uzunluğa oranı (yoğunluk düzeltmesi)."""
        return (self.temel.bolge_uzak - self.temel.bolge_yakin) / max(self.son.bolge_uzak - self.son.bolge_yakin, 1e-6)


class _Cizici:
    """Referans karede tanımlı yol geometrisini anlık kareye geri yansıtır."""

    def __init__(self, kal: YolKalibrasyonu, ay: AnalizAyarlari):
        self.kal, self.ay = kal, ay
        self.cizgiler: list[tuple[np.ndarray, tuple, int]] = []
        self._bolge: Bolge | None = None
        self.bolge = Bolge(ay.sayim_mesafesi, ay.bolge_yakin, ay.bolge_uzak, ay.gecerli_yakin, ay.gecerli_uzak)
        self._kur(self.bolge)

    def _kur(self, b: Bolge) -> None:
        """Çizgileri verilen bölge için hazırlar (bölge belirgin biçimde değişmediyse yeniden kurmaz)."""
        if self._bolge is not None and max(abs(u - v) for u, v in zip(vars(b).values(), vars(self._bolge).values())) < 0.2:
            return
        kal = self.kal
        self._bolge = self.bolge = b
        self.cizgiler = []
        for taraf in ("sol", "sag"):
            n_serit = kal.serit_adedi(taraf)
            if n_serit == 0:
                continue
            for z, renk, kalinlik in ((b.sayim, (0, 0, 255), 3),
                                      (b.bolge_yakin, (80, 220, 80), 2), (b.bolge_uzak, (80, 220, 80), 2)):
                p = np.array([kal.goruntu_noktasi(z, kal.sinir_yanal(taraf, 0, z), taraf),
                              kal.goruntu_noktasi(z, kal.sinir_yanal(taraf, n_serit, z), taraf)], np.float32)
                self.cizgiler.append((p, renk, kalinlik))
            for n in range(n_serit + 1):   # şerit sınırları: açık sarı, yoldaki boyalı çizgilerin üstünde
                p = kal.sinir_cizgisi(taraf, n, b.gecerli_yakin, b.gecerli_uzak)
                self.cizgiler.append((p, (110, 225, 255), 2))

    def ciz(self, kare, h_ters, kutular, sayac, ozet_satir, bolge: Bolge | None = None) -> np.ndarray:
        """Sade işaretleme: ince kutular, yalnızca okunabilir büyüklükteki araçlara küçük
        hız etiketi (etiketler üst üste binmez), yarı saydam yol çizgileri ve sayaç.
        Bütün boyutlar kare yüksekliğine göre ölçeklenir (720p ile 4K aynı görünür)."""
        plaka_bulaniklastir(kare, kutular)
        if bolge is not None:
            self._kur(bolge)
        s = kare.shape[0] / 1080.0
        yazi = cv2.FONT_HERSHEY_SIMPLEX
        ince = max(1, round(1.5 * s))

        # yol geometrisi: ayrı katmanda çizilip yarı saydam bindirilir
        katman = kare.copy()
        for p, renk, kalinlik in self.cizgiler:
            q = np.int32(np.rint(cv2.perspectiveTransform(p.reshape(-1, 1, 2), h_ters)))
            cv2.polylines(katman, [q], False, renk, max(1, round(kalinlik * s + 0.4)), cv2.LINE_AA)
        cv2.addWeighted(katman, 0.7, kare, 0.3, 0, dst=kare)

        for x1, y1, x2, y2, iz_id, sinif, yon, hiz, serit, arac_rengi in kutular:
            cv2.rectangle(kare, (x1, y1), (x2, y2), YON_RENGI.get(yon, (200, 200, 200)), ince, cv2.LINE_AA)

        # etiketler: yakındaki (büyük) araçtan başlayarak, çakışmayanlar yazılır
        olcek_yazi, kalin_yazi = 0.62 * s, max(1, round(1.5 * s))
        dolu: list[tuple[int, int, int, int]] = []
        for x1, y1, x2, y2, iz_id, sinif, yon, hiz, serit, arac_rengi in sorted(kutular, key=lambda k: -k[3]):
            if hiz is None or (y2 - y1) < 40 * s:
                continue
            renkli = arac_rengi is not None and arac_rengi in RENK_BGR and arac_rengi != BELIRSIZ
            etiket = f"{hiz:.0f} km/sa" + (f"  S{serit}" if serit else "") + (f"  {arac_rengi}" if renkli else "")
            (tw, th), taban = cv2.getTextSize(etiket, yazi, olcek_yazi, kalin_yazi)
            bosluk = max(2, round(4 * s))
            kare_boy = th if renkli else 0          # rengin küçük örnek karesi
            ex1, ey2 = x1, y1 - 1
            ex2, ey1 = ex1 + tw + 2 * bosluk + (kare_boy + bosluk if renkli else 0), ey2 - th - taban - 2 * bosluk
            if ey1 < 0:
                ey1, ey2 = y1 + 1, y1 + th + taban + 2 * bosluk + 1
            dikdortgen = (ex1, ey1, ex2, ey2)
            if any(not (ex2 < a1 or ex1 > a2 or ey2 < b1 or ey1 > b2) for a1, b1, a2, b2 in dolu):
                continue
            dolu.append(dikdortgen)
            cv2.rectangle(kare, (ex1, ey1), (ex2, ey2), (30, 30, 30), -1)
            yx = ex1 + bosluk
            if renkli:
                ky = ey2 - bosluk - taban // 2
                cv2.rectangle(kare, (yx, ky - kare_boy), (yx + kare_boy, ky), RENK_BGR[arac_rengi], -1)
                cv2.rectangle(kare, (yx, ky - kare_boy), (yx + kare_boy, ky), (200, 200, 200), 1)
                yx += kare_boy + bosluk
            cv2.putText(kare, etiket, (yx, ey2 - bosluk - taban // 2), yazi, olcek_yazi,
                        (245, 245, 245), kalin_yazi, cv2.LINE_AA)

        # sayaç: sol üstte küçük, yarı saydam kutu
        satirlar = [(f"Gelen  {sayac['gelen']}", YON_RENGI["gelen"], 0.9 * s, max(1, round(2 * s))),
                    (f"Giden  {sayac['giden']}", YON_RENGI["giden"], 0.9 * s, max(1, round(2 * s))),
                    (ozet_satir, (225, 225, 225), 0.5 * s, max(1, round(1 * s)))]
        bosluk = round(12 * s)
        olculer = [cv2.getTextSize(t, yazi, o, k)[0] for t, _, o, k in satirlar]
        gen = max(w for w, _ in olculer) + 2 * bosluk
        yuk = sum(h for _, h in olculer) + bosluk * (len(satirlar) + 1)
        x0 = y0 = round(10 * s)
        alt = kare[y0:y0 + yuk, x0:x0 + gen]
        alt[:] = (0.35 * alt + 0.65 * 20).astype(np.uint8)
        y = y0
        for (t, renk, o, k), (_, h) in zip(satirlar, olculer):
            y += bosluk + h
            cv2.putText(kare, t, (x0 + bosluk, y), yazi, o, renk, k, cv2.LINE_AA)
        return kare

    def kusbakisi(self, noktalar: list[tuple[float, float, str, float | None]], olcek: float = 4.0) -> np.ndarray:
        """Yol düzleminin üstten görünümü: araçlar hızlarına göre renklenir."""
        kal, ay = self.kal, self.ay
        refuj = 2.0
        yarim = max(kal.serit_adedi("sol"), kal.serit_adedi("sag"), 1) * kal.serit_genisligi + refuj
        w = int(2 * yarim * olcek) + 20
        b = self.bolge
        z0, z1 = b.gecerli_yakin, b.gecerli_uzak
        olcek = min(olcek, 240.0 / max(z1 - z0, 1.0))  # uzun aralıkta harita ekrana sığsın
        h = int((z1 - z0) * olcek) + 20
        tuval = np.full((h, w, 3), 45, np.uint8)

        def px(x, z):
            return int(10 + (x + yarim) * olcek), int(10 + (z1 - z) * olcek)

        zs = np.linspace(z0, z1, 30)
        for taraf, isaret in (("sol", -1), ("sag", 1)):
            for n in range(kal.serit_adedi(taraf) + 1):
                q = np.int32([px(isaret * (refuj + kal.sinir_yanal(taraf, n, float(z))), float(z)) for z in zs])
                renk = (0, 200, 255) if n == 0 else (170, 170, 170)
                cv2.polylines(tuval, [q], False, renk, 1)
        for z, renk in ((b.sayim, (0, 0, 255)), (b.bolge_yakin, (80, 220, 80)), (b.bolge_uzak, (80, 220, 80))):
            cv2.line(tuval, px(-yarim, z), px(yarim, z), renk, 1)
        for yanal, z, taraf, hiz in noktalar:
            if not (z0 <= z <= z1):
                continue
            x = -(refuj + yanal) if taraf == "sol" else refuj + yanal
            if hiz is None:
                renk = (200, 200, 200)
            else:  # yeşil (yavaş) -> kırmızı (sınır üstü)
                t = float(np.clip((hiz - 60) / (ay.hiz_siniri + 20 - 60), 0, 1))
                renk = (0, int(255 * (1 - t)), int(255 * t))
            cv2.rectangle(tuval, (px(x, z)[0] - 3, px(x, z)[1] - 5), (px(x, z)[0] + 3, px(x, z)[1] + 5), renk, -1)
        cv2.putText(tuval, "ustten gorunum", (8, h - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1, cv2.LINE_AA)
        return tuval


# =================================================================== analizci
def model_girdi_boyutu(model_yolu: str | Path, varsayilan: int = 640) -> int | tuple[int, int]:
    """Sabit girdili dışa aktarılmış modeller (OpenVINO) için girdi boyutunu metadata'dan okur.

    PyTorch modeli dikdörtgen girdiyle (1920x1080 -> 640x384) çalışır; OpenVINO modeli ise
    dışa aktarıldığı boyuta sabittir. Farklı boyut gönderilirse çıkarım hata verir.
    """
    meta = Path(model_yolu) / "metadata.yaml"
    if not meta.exists():
        return varsayilan
    import yaml

    boyut = (yaml.safe_load(meta.read_text(encoding="utf-8")) or {}).get("imgsz")
    if isinstance(boyut, (list, tuple)) and len(boyut) == 2:
        return int(boyut[0]), int(boyut[1])
    return varsayilan


class VideoAnalizci:
    def __init__(self, ayarlar: AnalizAyarlari | None = None):
        from ultralytics import YOLO  # ağır içe aktarma: yalnızca gerektiğinde

        self.ay = ayarlar or AnalizAyarlari()
        self.model = YOLO(self.ay.model_yolu, task="detect")
        self.imgsz = model_girdi_boyutu(self.ay.model_yolu, self.ay.goruntu_boyutu or 640)
        self.sabit_boyut = bool(self.ay.goruntu_boyutu) or isinstance(self.imgsz, tuple)

    def calistir(
        self,
        video_yolu: str | Path,
        cikti_klasoru: str | Path | None = None,
        ilerleme: IlerlemeFn | None = None,
        onizleme: OnizlemeFn | None = None,
        onizleme_araligi: int = 15,
        en_fazla_sn: float | None = None,
    ) -> AnalizSonucu:
        video_yolu = Path(video_yolu)
        _video_denetle(video_yolu)
        klasor = Path(cikti_klasoru) if cikti_klasoru else CIKTI_KLASORU / video_yolu.stem
        klasor.mkdir(parents=True, exist_ok=True)

        if not self.sabit_boyut:
            if ilerleme:
                ilerleme(0.0, "Araç boyutuna göre görüntü çözünürlüğü seçiliyor…")
            self.imgsz = goruntu_boyutu_sec(video_yolu, self.model)
        if ilerleme:
            ilerleme(0.0, "Kalibrasyon hazırlanıyor (araç izleri + şerit çizgileri)…")
        kal, referans = kalibrasyon_hazirla(video_yolu, self.model, self.imgsz, cikti=klasor, ilerleme=ilerleme,
                                            serit_genisligi=self.ay.serit_genisligi,
                                            kesikli_periyot=self.ay.kesikli_periyot)
        ay = olcum_ayarlarini_uygula(self.ay, kal)
        if not (klasor / "kalibrasyon.jpg").exists():
            _jpg_yaz(klasor / "kalibrasyon.jpg", kalibrasyon_ciz(referans, kal, _ciz_uzakliklari(kal)))
        sabitleyici = sabitleyici_kur(video_yolu, referans, self.model, self.imgsz)
        cizici = _Cizici(kal, ay)
        kayan = KayanBolge(kal, ay)
        renkci = RenkTahmincisi()
        yol_noktalari = yol_ornek_noktalari(kal, (ay.bolge_yakin, ay.bolge_uzak)).reshape(-1, 1, 2)
        yol_bolgesi = kayan.temel

        video = cv2.VideoCapture(cv2_yolu(video_yolu))
        fps = video.get(cv2.CAP_PROP_FPS) or 30.0
        toplam_kare = int(video.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
        # Video ne kadar uzun olursa olsun en fazla ilk 60 saniye analiz edilir.
        en_fazla_sn = min(en_fazla_sn or EN_FAZLA_VIDEO_SN, EN_FAZLA_VIDEO_SN)
        toplam_kare = min(toplam_kare, int(round(en_fazla_sn * fps)))
        genislik = int(video.get(cv2.CAP_PROP_FRAME_WIDTH))
        yukseklik = int(video.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cikti_boyut = (CIKTI_GENISLIK, int(round(CIKTI_GENISLIK * yukseklik / genislik / 2)) * 2)
        # 50/60 kare/sn videolarda her kare gerekmez: takip ve hız ölçümü ~25–30 kare/sn ile aynı kalır
        atlama = ay.kare_atlama or max(1, int(round(fps / 30.0)))

        yonetici = IzYoneticisi(ay.sayim_mesafesi, kal.serit, gecerli_z=(ay.gecerli_yakin, ay.gecerli_uzak),
                                yon_fn=kal.yon)
        gecisler, anomaliler, kare_kayit, iz_kayit = [], [], [], []
        sayac = {"gelen": 0, "giden": 0}
        yazici = None
        if ay.isaretli_video:
            try:
                yazici = _VideoYazici(klasor / "isaretli_video.mp4", fps / atlama, cikti_boyut)
            except Exception as hata:  # ffmpeg yoksa analiz yine de sürer
                print(f"Uyarı: işaretli video yazılamıyor ({hata})")

        takipciyi_sifirla(self.model)  # takipçi durumunu ve geri çağırmalarını sıfırla
        siniflar = list(ARAC_SINIFLARI)
        baslangic = time.perf_counter()
        kare_no, islenen = -1, 0
        while kare_no + 1 < toplam_kare:
            ok, kare = video.read()
            if not ok:
                break
            kare_no += 1
            if kare_no % atlama:
                continue
            islenen += 1
            zaman = kare_no / fps

            sonuc = self.model.track(kare, persist=True, tracker=ay.takipci, conf=ay.guven_esigi,
                                     imgsz=self.imgsz, classes=siniflar, verbose=False)[0]
            # tespit hizalamadan önce: araçlar hizalamada öznitelik olarak kullanılmaz
            hz = sabitleyici.hizala(kare, None if sonuc.boxes is None else sonuc.boxes.xyxy.cpu().numpy())
            b = kayan.guncelle(hz.h, sabitleyici.yol_kipi)
            yonetici.cizgi_z, yonetici.gecerli_z = b.sayim, (b.gecerli_yakin, b.gecerli_uzak)
            if abs(b.bolge_yakin - yol_bolgesi.bolge_yakin) + abs(b.bolge_uzak - yol_bolgesi.bolge_uzak) > 1.0:
                yol_noktalari = yol_ornek_noktalari(kal, (b.bolge_yakin, b.bolge_uzak)).reshape(-1, 1, 2)
                yol_bolgesi = b

            bolge_bae = {"gelen": 0.0, "giden": 0.0}
            bolge_adet = {"gelen": 0, "giden": 0}
            cizilecek, kus, guvenler = [], [], []
            kutular = sonuc.boxes
            if kutular is not None and kutular.id is not None and len(kutular):
                xyxy = kutular.xyxy.cpu().numpy()
                kutu_tam = xyxy.astype(int)
                renkci.kare_basla(kare, cv2.perspectiveTransform(yol_noktalari, np.linalg.inv(hz.h)).reshape(-1, 2),
                                  kutu_tam)
                kimlik = kutular.id.cpu().numpy().astype(int)
                sinif_no = kutular.cls.cpu().numpy().astype(int)
                guven = kutular.conf.cpu().numpy()
                yer = np.stack([(xyxy[:, 0] + xyxy[:, 2]) / 2, xyxy[:, 3]], axis=1)  # yola değen nokta
                ref = cv2.perspectiveTransform(yer.reshape(-1, 1, 2).astype(np.float32), hz.h).reshape(-1, 2)
                for (x1, y1, x2, y2), iz_id, c, g, (rx, ry) in zip(xyxy.astype(int), kimlik, sinif_no, guven, ref):
                    sinif = ARAC_SINIFLARI.get(int(c), "otomobil")
                    guvenler.append(float(g))
                    renkci.gozlem(int(iz_id), kare, (x1, y1, x2, y2), kutu_tam)  # çizimden (plaka gizleme) önce
                    dunya = kal.dunya(float(rx), float(ry))
                    if dunya is None:
                        cizilecek.append((x1, y1, x2, y2, int(iz_id), sinif, None, None, None, None))
                        continue
                    z, yanal, taraf, _ = dunya
                    gecis, yeni_anomali = yonetici.guncelle(kare_no, zaman, int(iz_id), z, yanal, taraf, sinif, float(g))
                    iz = yonetici.izler[int(iz_id)]
                    yon = kal.yon(iz.taraf)
                    hiz = iz.hiz()
                    if gecis:
                        sayac[gecis.yon] += 1
                        gecisler.append([round(zaman, 3), kare_no, gecis.iz_id, gecis.yon, gecis.taraf, gecis.serit,
                                         gecis.sinif, None if gecis.hiz is None else round(gecis.hiz, 1),
                                         round(gecis.guven, 3), gecis.supheli])
                    for a in yeni_anomali:
                        anomaliler.append([round(a.zaman, 3), a.kare, a.iz_id, a.tur, a.yon, a.detay])
                    if b.bolge_yakin <= z <= b.bolge_uzak:
                        bolge_bae[yon] += BINEK_ARAC_ESDEGERI[iz.sinif]
                        bolge_adet[yon] += 1
                    kenarda = y2 >= yukseklik - 3 or x1 <= 2 or x2 >= genislik - 3  # kutu kesik: yer noktası yanlış
                    olculur = b.gecerli_yakin <= z <= b.gecerli_uzak
                    if olculur and not kenarda:
                        iz_kayit.append([round(zaman, 3), int(iz_id), round(z, 2),
                                         round(-yanal if taraf == "sol" else yanal, 2), yon,
                                         None if hiz is None else round(hiz, 1)])
                        kus.append((yanal, z, taraf, hiz))
                    serit = kal.serit(yanal, taraf, z) if olculur else None
                    cizilecek.append((x1, y1, x2, y2, int(iz_id), iz.sinif, yon, hiz if olculur else None, serit,
                                      renkci.anlik(int(iz_id))))

            # bölge uzunluğu kamera hareketiyle değişebilir: yoğunluk temel uzunluğa göre ölçeklenir
            oran = kayan.uzunluk_orani()
            bolge_bae = {k: v * oran for k, v in bolge_bae.items()}
            kare_kayit.append([round(zaman, 3), kare_no, bolge_bae["gelen"], bolge_bae["giden"],
                               bolge_adet["gelen"], bolge_adet["giden"], len(guvenler),
                               round(float(np.mean(guvenler)), 3) if guvenler else None,
                               int(hz.basarili), hz.eslesme, round(hz.kayma, 2), round(hz.sapma, 1)])
            if islenen % 300 == 0:
                yonetici.temizle(kare_no)

            gorsel_gerekli = yazici is not None or (onizleme and islenen % onizleme_araligi == 0)
            if gorsel_gerekli:
                durum = f"t={zaman:5.1f}s  sabitleme {'OK' if hz.basarili else 'YOK'}  sapma {hz.sapma:.0f}px"
                isaretli = cizici.ciz(kare, np.linalg.inv(hz.h), cizilecek, sayac, durum, b)
                isaretli = cv2.resize(isaretli, cikti_boyut, interpolation=cv2.INTER_AREA)
                harita = cizici.kusbakisi(kus)
                hh, hw = harita.shape[:2]
                if hh < cikti_boyut[1] and hw < cikti_boyut[0]:
                    isaretli[10:10 + hh, cikti_boyut[0] - hw - 10:cikti_boyut[0] - 10] = harita
                if yazici is not None:
                    yazici.yaz(isaretli)
                if onizleme and islenen % onizleme_araligi == 0:
                    onizleme(cv2.cvtColor(isaretli, cv2.COLOR_BGR2RGB))
            if ilerleme and islenen % 10 == 0:
                gecen = time.perf_counter() - baslangic
                ilerleme(min(kare_no / toplam_kare, 1.0),
                         f"{kare_no}/{toplam_kare} kare · {islenen / gecen:.1f} kare/sn · "
                         f"gelen {sayac['gelen']} · giden {sayac['giden']}")

        video.release()
        if yazici is not None:
            yazici.kapat()
        islem_suresi = time.perf_counter() - baslangic
        toplam_sure = (kare_no + 1) / fps

        anomali_df = pd.DataFrame(anomaliler, columns=ANOMALI_SUTUNLARI)
        kare_df = pd.DataFrame(kare_kayit, columns=KARE_SUTUNLARI)
        iz_df = pd.DataFrame(iz_kayit, columns=IZ_SUTUNLARI)
        gecis_df = pd.DataFrame(gecisler, columns=GECIS_SUTUNLARI)
        gecis_df["hiz"] = iz_hizlari(iz_df, gecis_df.iz_id, yedek=gecis_df.hiz)
        renk_sonuclari = [renkci.sonuc(int(i)) for i in gecis_df.iz_id]
        gecis_df["renk"] = [r for r, _ in renk_sonuclari]
        gecis_df["renk_payi"] = [p for _, p in renk_sonuclari]
        arac_kesitleri_yaz(klasor / "araclar", renkci, gecis_df.iz_id)
        gecis_df = takip_araligi_ekle(gecis_df, ay.takip_esigi_sn)
        serit_sayilari = kal.yon_serit_sayilari()
        pencere_df = pencere_ozetleri(gecis_df, kare_df, anomali_df, ay, serit_sayilari, toplam_sure)
        ozet = genel_ozet(gecis_df, kare_df, anomali_df, pencere_df, ay, serit_sayilari, toplam_sure,
                          video_yolu.name, islem_suresi, islenen)
        ozet["kalibrasyon"] = nan_temizle(kal.__dict__)
        ozet["goruntu_boyutu"] = self.imgsz if isinstance(self.imgsz, int) else list(self.imgsz)
        ozet["isaretli_video"] = yazici.yol.name if yazici else None

        gecis_df.to_csv(klasor / "gecisler.csv", index=False, encoding="utf-8-sig")
        anomali_df.to_csv(klasor / "anomaliler.csv", index=False, encoding="utf-8-sig")
        kare_df.to_csv(klasor / "kareler.csv", index=False, encoding="utf-8-sig")
        iz_df.to_csv(klasor / "izler.csv", index=False, encoding="utf-8-sig")
        pencere_df.to_csv(klasor / "pencereler.csv", index=False, encoding="utf-8-sig")
        (klasor / "ozet.json").write_text(json.dumps(nan_temizle(ozet), ensure_ascii=False, indent=2), encoding="utf-8")
        if ilerleme:
            ilerleme(1.0, "Analiz tamamlandı")
        return AnalizSonucu(klasor, ozet, gecis_df, kare_df, pencere_df, anomali_df, iz_df,
                            yazici.yol if yazici else None)


def arac_kesitleri_yaz(klasor: Path, renkci: RenkTahmincisi, iz_idleri) -> None:
    """Sayılan her aracın en büyük (en net) görüntüsünü kaydeder; plaka bölgesi pikselleştirilir.

    Bu küçük resimler sonuç klasöründe aracı göstermek ve renk örnekleri şeklini üretmek için kullanılır.
    """
    import shutil

    if klasor.exists():
        shutil.rmtree(klasor)
    klasor.mkdir(parents=True)
    for iz_id in iz_idleri:
        kesit = renkci.kesit(int(iz_id))
        if kesit is None:
            continue
        kesit = kesit.copy()
        h, w = kesit.shape[:2]
        plaka_bulaniklastir(kesit, [(0, 0, w, h)], min_genislik=0)
        _jpg_yaz(klasor / f"{int(iz_id)}.jpg", kesit)


def iz_hizlari(izler: pd.DataFrame, iz_idleri: pd.Series, yedek: pd.Series | None = None,
               min_nokta: int = 10, min_sure: float = 0.5) -> pd.Series:
    """Her aracın hızını, güvenilir mesafe aralığındaki (12–75 m) tüm izinden hesaplar.

    Z(t) doğrusuna EKK uydurulur; ardından artığı 3σ'dan büyük noktalar (ör. kısa
    süreli kimlik karışması) atılıp yeniden uydurulur. Uzun taban çizgisi, sayım
    anındaki kısa pencereye göre gürültüyü ve uzaklığa bağlı sapmayı azaltır.
    İz yetersizse sayım anında ölçülen anlık hız (yedek) kullanılır.
    """
    hizlar: dict[int, float] = {}
    for iz_id, grup in izler.groupby("iz_id"):
        t, z = grup.zaman_sn.to_numpy(), grup.z.to_numpy()
        if len(t) < min_nokta or np.ptp(t) < min_sure:
            continue
        egim, kesen = np.polyfit(t, z, 1)
        artik = z - (egim * t + kesen)
        iyi = np.abs(artik) <= 3 * max(artik.std(), 1e-6)
        if iyi.sum() >= min_nokta:
            egim = np.polyfit(t[iyi], z[iyi], 1)[0]
        hizlar[int(iz_id)] = round(float(abs(egim) * 3.6), 1)
    sonuc = iz_idleri.map(hizlar)
    if yedek is not None:
        sonuc = sonuc.fillna(yedek)
    return sonuc.astype(float)
