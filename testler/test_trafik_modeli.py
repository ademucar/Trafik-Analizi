import math

import numpy as np
import pytest

from akis import trafik_modeli as tm


def test_bae_toplami_agir_tasit_iki_sayilir():
    assert tm.bae_toplami({"otomobil": 10, "kamyon": 2, "motosiklet": 2}) == pytest.approx(15.0)


def test_akim_saatlik_ve_serit_basina():
    # 15 saniyede 4 şeritte 20 BAE -> 20 * 240 / 4 = 1200 BAE/sa/şerit
    assert tm.akim(20, 15, 4) == pytest.approx(1200)


def test_akim_gecersiz_girdi():
    with pytest.raises(ValueError):
        tm.akim(5, 0, 4)


def test_yogunluk_metre_km_donusumu():
    # 40 m bölgede ortalama 4 araç, 4 şerit -> 4 / 0.04 / 4 = 25 BAE/km/şerit
    assert tm.yogunluk(4, 40, 4) == pytest.approx(25)


def test_temel_bagintisi_q_kv():
    q, k = 1800.0, 20.0
    assert tm.ortalama_hiz(q, k) == pytest.approx(90.0)
    assert tm.ortalama_hiz(100, 0) is None


@pytest.mark.parametrize(
    "k_mil, harf",
    [(5, "A"), (11, "A"), (15, "B"), (20, "C"), (30, "D"), (40, "E"), (50, "F")],
)
def test_hizmet_duzeyi_hcm_esikleri(k_mil, harf):
    assert tm.hizmet_duzeyi(k_mil / tm.MIL_KM) == harf


def test_greenshields_bilinen_parametreleri_geri_bulur():
    vs, kt = 110.0, 120.0
    k = np.linspace(5, 80, 12)
    v = vs * (1 - k / kt)
    model = tm.greenshields_uydur(k, v)
    assert model.serbest_hiz == pytest.approx(vs)
    assert model.sikisik_yogunluk == pytest.approx(kt)
    assert model.kapasite == pytest.approx(vs * kt / 4)
    assert model.r_kare == pytest.approx(1.0)


def test_greenshields_yetersiz_veride_none():
    assert tm.greenshields_uydur([10, 10, 10], [90, 95, 100]) is None
    assert tm.greenshields_uydur([10, 20], [90, 80]) is None
    assert tm.greenshields_uydur([10, 20, 30], [80, 90, 100]) is None  # pozitif eğim fiziksel değil


def test_hata_olculeri():
    olc = tm.hata_olculeri([10, 20, 0], [9, 22, 1])
    assert olc["mae"] == pytest.approx(4 / 3)
    assert olc["mape"] == pytest.approx((0.1 + 0.1) / 2 * 100)
    assert olc["toplam_dogruluk"] == pytest.approx((1 - 2 / 30) * 100)
    assert not math.isnan(olc["segment_dogrulugu"])
