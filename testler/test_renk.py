"""Renk tanıma: tek kare kararı, ışık düzeltmesi, örtüşme kontrolü ve iz boyunca oylama."""

import cv2
import numpy as np
import pytest

from akis.renk import BELIRSIZ, RenkTahmincisi, kaporta_bolgesi, piksel_rengi


def duz(bgr, boyut=(40, 60)) -> np.ndarray:
    return np.full((*boyut, 3), bgr, np.uint8)


@pytest.mark.parametrize("bgr, beklenen", [
    ((235, 235, 235), "beyaz"),
    ((140, 140, 140), "gri"),
    ((30, 30, 30), "siyah"),
    ((40, 40, 200), "kirmizi"),
    ((190, 90, 30), "mavi"),
    ((50, 160, 50), "yesil"),
    ((30, 210, 230), "sari"),
    ((20, 120, 240), "turuncu"),
])
def test_duz_renkler(bgr, beklenen):
    assert piksel_rengi(duz(bgr)) == beklenen


def test_golgeli_beyaz_arac_beyaz_kalir():
    """Yüksek kameradan yan panel gölgede kalır; parlak boya pikselleri beyaz kararını taşır."""
    bolge = duz((235, 235, 235))
    bolge[:15] = (120, 120, 120)  # bölgenin dörtte biri gölge
    assert piksel_rengi(bolge) == "beyaz"


def test_gumuste_gokyuzu_yansimasi_mavi_sayilmaz():
    """Gümüş boyanın küçük bir kısmının mavimsi görünmesi aracı mavi yapmamalı."""
    bolge = duz((135, 135, 135))
    bolge[:12] = (190, 120, 80)  # %30 mavimsi yansıma
    assert piksel_rengi(bolge) == "gri"


def test_koyu_mavi_arac_siyah_sayilmaz():
    """Koyu gövdede mavi pikseller gökyüzü yansıması olamaz: düşük mavi oranı da yeter."""
    bolge = duz((45, 40, 38))
    bolge[:12] = (150, 80, 35)  # %25 belirgin mavi
    assert piksel_rengi(bolge) == "mavi"


def test_isik_duzeltmesi_renk_kaymasini_giderir():
    """Sıcak (sarımsı) ışıkta gri asfalt ve gri araç: düzeltmeden sonra araç yine gri."""
    kare = np.full((400, 600, 3), (90, 110, 130), np.uint8)  # sarımsı ışık altında gri asfalt
    kare[100:220, 200:380] = (98, 122, 148)                  # aynı ışıkta gri araç
    yol = np.float32([[x, y] for x in range(10, 590, 20) for y in range(250, 390, 10)])
    rt = RenkTahmincisi()
    rt.kare_basla(kare, yol, np.array([[200, 100, 380, 220]]))
    assert rt.kazanc[2] < 1 < rt.kazanc[0]  # kırmızı bastırılır, mavi güçlendirilir
    x1, y1, x2, y2 = kaporta_bolgesi(200, 100, 380, 220)
    assert piksel_rengi(rt.duzelt(kare[y1:y2, x1:x2]), yol_L=rt.yol_L) == "gri"
    assert piksel_rengi(kare[y1:y2, x1:x2], yol_L=rt.yol_L) != "gri"   # düzeltmesiz: sarımsı


@pytest.mark.parametrize("yol_bgr", [(60, 60, 60), (130, 130, 130), (190, 190, 190)])
def test_beyaz_gri_siyah_yol_parlakligina_gore(yol_bgr):
    """Karanlık ya da aşırı pozlanmış videoda da araç asfalta göre değerlendirilir."""
    yol = duz(yol_bgr)
    yol_L = float(cv2.cvtColor(yol, cv2.COLOR_BGR2LAB)[..., 0].mean())
    o = np.array(yol_bgr, float)
    assert piksel_rengi(duz(np.clip(o * 1.6, 0, 255)), yol_L=yol_L) == "beyaz"
    assert piksel_rengi(duz(o * 1.0), yol_L=yol_L) == "gri"
    assert piksel_rengi(duz(o * 0.3), yol_L=yol_L) == "siyah"


def test_videonun_mavi_kaymasi_cikarilir():
    """Yüksek açıda bütün araçlar gökyüzünü yansıtıp mavimsi görünür: çoğunluk renksiz
    kabul edilir, kayma çıkarılır; gerçekten mavi olan araç yine mavi kalır."""
    kare = np.full((720, 1280, 3), 128, np.uint8)
    rt = RenkTahmincisi()
    mavimsi_beyaz, mavimsi_siyah, mavi = (235, 205, 190), (70, 45, 35), (200, 90, 20)
    kutular = {}
    for i, renk in enumerate([mavimsi_beyaz] * 4 + [mavimsi_siyah] * 3 + [mavi]):
        kutu = (60 + 150 * i, 300, 190 + 150 * i, 420)
        cv2.rectangle(kare, kutu[:2], (kutu[2] - 1, kutu[3] - 1), renk, -1)
        kutular[i + 1] = kutu
    tum = np.array(list(kutular.values()))
    for _ in range(12):
        for iz, kutu in kutular.items():
            rt.gozlem(iz, kare, kutu, tum)
    renkler = [rt.sonuc(iz)[0] for iz in kutular]
    assert renkler == ["beyaz"] * 4 + ["siyah"] * 3 + ["mavi"]
    assert rt.kayma[1] < -5   # b ekseninde mavi yönde kayma bulundu


def test_iz_boyunca_oylama_ve_belirsiz():
    kare = np.full((720, 1280, 3), 128, np.uint8)
    rt = RenkTahmincisi()
    kutu = (300, 300, 500, 450)
    cv2.rectangle(kare, kutu[:2], kutu[2:], (40, 40, 200), -1)  # kırmızı araç
    for _ in range(4):
        rt.gozlem(1, kare, kutu, np.array([kutu]))
    assert rt.sonuc(1)[0] == "kirmizi"
    # Yalnızca iki gözlem: karar verilmez
    rt.gozlem(2, kare, kutu, np.array([kutu]))
    rt.gozlem(2, kare, kutu, np.array([kutu]))
    assert rt.sonuc(2) == (BELIRSIZ, 0.0)


def test_ortusen_ve_kenardaki_kutular_oy_vermez():
    kare = np.full((720, 1280, 3), 128, np.uint8)
    rt = RenkTahmincisi()
    kutu = (300, 300, 500, 450)
    diger = (380, 380, 600, 500)  # gövde bölgesine giriyor
    assert rt.gozlem(1, kare, kutu, np.array([kutu, diger])) is None
    assert rt.gozlem(1, kare, (0, 300, 200, 450), np.array([[0, 300, 200, 450]])) is None  # kesik kutu
    assert rt.gozlem(1, kare, (300, 300, 330, 320), np.array([[300, 300, 330, 320]])) is None  # çok küçük
    assert 1 not in rt.izler
