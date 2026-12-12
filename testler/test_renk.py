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
    bolge = duz((150, 150, 150))
    bolge[:12] = (190, 120, 80)  # %30 mavimsi yansıma
    assert piksel_rengi(bolge) == "gri"


def test_isik_duzeltmesi_renk_kaymasini_giderir():
    """Sıcak (sarımsı) ışıkta gri asfalt ve gri araç: düzeltmeden sonra araç yine gri."""
    kare = np.full((400, 600, 3), (90, 110, 130), np.uint8)  # sarımsı ışık altında gri asfalt
    kare[100:220, 200:380] = (120, 150, 185)                 # aynı ışıkta gri araç
    yol = np.float32([[x, y] for x in range(10, 590, 20) for y in range(250, 390, 10)])
    rt = RenkTahmincisi()
    rt.kare_basla(kare, yol, np.array([[200, 100, 380, 220]]))
    assert rt.kazanc[2] < 1 < rt.kazanc[0]  # kırmızı bastırılır, mavi güçlendirilir
    x1, y1, x2, y2 = kaporta_bolgesi(200, 100, 380, 220)
    assert piksel_rengi(rt.duzelt(kare[y1:y2, x1:x2])) == "gri"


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
