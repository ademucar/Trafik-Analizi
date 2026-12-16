"""Proje genelinde kullanılan sabitler ve analiz ayarları."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

PROJE_KOKU = Path(__file__).resolve().parent.parent
VARSAYILAN_MODEL = PROJE_KOKU / "modeller" / "yolov8n.pt"
VARSAYILAN_VIDEO = PROJE_KOKU / "veri" / "trafik.mp4"
CIKTI_KLASORU = PROJE_KOKU / "ciktilar"
# Bir videonun en fazla ilk 60 saniyesi analiz edilir; daha uzun videolar bu noktada kesilir.
EN_FAZLA_VIDEO_SN = 60.0
# Daha kısa videolarda kalibrasyon için yeterli araç izi toplanamaz.
EN_AZ_VIDEO_SN = 5.0

# COCO sınıf numarası -> Türkçe araç sınıfı (YOLOv8 COCO ile eğitilmiştir)
ARAC_SINIFLARI: dict[int, str] = {
    2: "otomobil",
    3: "motosiklet",
    5: "otobus",
    7: "kamyon",
}

# Binek araç eşdeğeri (BAE / PCU). Ağır taşıtlar için HCM 7. baskıdaki
# düz arazi değeri (E_T = 2,0) kullanılmıştır; motosiklet 0,5 kabul edilmiştir.
BINEK_ARAC_ESDEGERI: dict[str, float] = {
    "otomobil": 1.0,
    "motosiklet": 0.5,
    "otobus": 2.0,
    "kamyon": 2.0,
}

YONLER = ("gelen", "giden")
YON_ADI = {"gelen": "Gelen yön (kameraya yaklaşan)", "giden": "Giden yön (kameradan uzaklaşan)"}


@dataclass
class AnalizAyarlari:
    """Bir video analizinin tüm ayarlanabilir parametreleri.

    Mesafeler metre cinsindendir ve kalibre edilmiş yol düzleminde ölçülür;
    bu yüzden kamera titreşse veya eğilse de değişmez.
    """

    model_yolu: str = str(VARSAYILAN_MODEL)
    goruntu_boyutu: int = 0            # YOLO çıkarım boyutu (piksel); 0 = videoya göre otomatik (640/960/1280)
    guven_esigi: float = 0.30          # bu güvenin altındaki tespitler atılır
    takipci: str = "bytetrack.yaml"    # Ultralytics takipçisi

    sayim_mesafesi: float = 30.0       # sanal sayım çizgisinin kameraya uzaklığı (m)
    bolge_yakin: float = 20.0          # yoğunluk ölçüm bölgesi [yakın, uzak] (m)
    bolge_uzak: float = 60.0
    gecerli_yakin: float = 12.0        # hız/şerit/anomali için güvenilir mesafe aralığı
    gecerli_uzak: float = 75.0

    pencere_sn: float = 15.0           # akım/yoğunluk özetleme penceresi
    kapasite: float = 2300.0           # şerit kapasitesi (BAE/sa/şerit, HCM)
    hiz_siniri: float = 113.0          # km/sa (70 mil/sa, Michigan otoyolu)
    takip_esigi_sn: float = 2.0        # "2 saniye kuralı"
    min_hiz: float = 20.0              # makul hız aralığı (km/sa) - güven kontrolü
    max_hiz: float = 180.0
    tutarlilik_esigi: float = 0.30     # q/k hızı ile bireysel hız farkı üst sınırı
    hizli_pan_px: float = 20.0         # kare başına bu kaymanın üstü: bulanıklık riski

    # Genel kalibrasyon: aşağıdaki mesafeler kalibrasyonun videodan bulduğu ölçüm
    # aralığıyla değiştirilir (araçların güvenilir görüldüğü uzaklıklar). Yukarıdaki
    # değerler yalnızca eski tip (ölçüm aralığı içermeyen) kalibrasyon dosyalarında kullanılır.
    olcum_otomatik: bool = True
    serit_genisligi: float = 3.65      # m; yanal ölçeği belirler
    kesikli_periyot: float | None = None  # m; verilmezse kesikli çizgi standardı otomatik seçilir

    kare_atlama: int = 0               # 2 => her ikinci kare işlenir; 0 = otomatik (~30 kare/sn'ye indirger)
    isaretli_video: bool = True        # işaretlenmiş çıktı videosu yazılsın mı

    @property
    def bolge_uzunlugu(self) -> float:
        return self.bolge_uzak - self.bolge_yakin

    def sozluk(self) -> dict:
        return asdict(self)
