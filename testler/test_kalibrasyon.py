import cv2
import numpy as np
import pytest

from akis.kalibrasyon import KESIKLI_PERIYOT_M, YolKalibrasyonu, _periyot_k, otomatik_kalibre


@pytest.fixture
def kal():
    return YolKalibrasyonu(
        kacis_x=960, ufuk_y=330, boyuna_k=9000, sol_sari_egim=-0.55, sag_sari_egim=0.55,
        sol_olcek=7.3, sag_olcek=7.4,
    )


@pytest.mark.parametrize("taraf", ["sol", "sag"])
@pytest.mark.parametrize("z, yanal", [(15, 1.0), (30, 7.5), (60, 13.0)])
def test_goruntu_ve_dunya_donusumleri_birbirinin_tersi(kal, taraf, z, yanal):
    x, y = kal.goruntu_noktasi(z, yanal, taraf)
    z2, yanal2, taraf2, _ = kal.dunya(x, y)
    assert taraf2 == taraf
    assert z2 == pytest.approx(z)
    assert yanal2 == pytest.approx(yanal)


@pytest.mark.parametrize("z, yanal, taraf", [(15, 1.0, "sol"), (60, 7.5, "sag"), (300, 3.0, "sag")])
def test_virajli_yolda_donusumler_birbirinin_tersi(kal, z, yanal, taraf):
    kal.egrilik, kal.egrilik_siniri = 6000.0, 30.0     # 300 m'de (dy = 30) teğet bölgesine girer
    x, y = kal.goruntu_noktasi(z, yanal, taraf)
    z2, yanal2, taraf2, _ = kal.dunya(x, y)
    assert (taraf2, z2, yanal2) == (taraf, pytest.approx(z), pytest.approx(yanal))


def test_viraj_kaymasi_uzakta_buyur_yakinda_kuculur(kal):
    kal.egrilik, kal.egrilik_siniri = 6000.0, 30.0
    duz = YolKalibrasyonu(**{**kal.__dict__, "egrilik": None})
    kayma = [kal.goruntu_noktasi(z, 0, "sag")[0] - duz.goruntu_noktasi(z, 0, "sag")[0] for z in (15, 60, 200)]
    assert 0 < kayma[0] < kayma[1] < kayma[2]
    assert kal.serit_cizgisi(0, "sag", 15, 200).shape == (40, 2)       # virajda çok noktalı
    assert duz.serit_cizgisi(0, "sag", 15, 200).shape == (2, 2)        # düz yolda iki uç


def test_ufkun_ustu_tanimsiz(kal):
    assert kal.dunya(900, 300) is None


def test_serit_numarasi(kal):
    assert kal.serit(0.5) == 1
    assert kal.serit(3.7) == 2
    assert kal.serit(14.0) == 4
    assert kal.serit(20.0) is None


def test_homografi_matrisi_dunya_ile_ayni(kal):
    x, y = kal.goruntu_noktasi(40, 5.0, "sag")
    X, Z, W = kal.homografi("sag") @ np.array([x, y, 1.0])
    assert Z / W == pytest.approx(40)
    assert X / W == pytest.approx(5.0 + kal.sag_sari_egim * kal.sag_olcek)


def test_periyot_k_harmoniklerden_dogru_olani_secer():
    gercek_k = 9000.0
    farklar = [n * KESIKLI_PERIYOT_M / gercek_k * (1 + e) for n, e in [(1, .01), (1, -.02), (2, .0), (1, .015), (3, -.01)]]
    k, sapma = _periyot_k(farklar)
    assert k == pytest.approx(gercek_k, rel=0.03)


def test_periyot_k_yarim_periyotluk_sahte_farklara_dayanikli():
    """Bölünmüş çizgilerin ürettiği n ≈ 0,5 farklar K'yı 2 katına kaydırmamalı (gerçek videoda gözlendi)."""
    gercek_k = 8890.0
    n_degerleri = [1.13, 1.04, 0.99, 0.99, 1.04, 1.02, 0.48, 0.99, 1.04, 1.0, 0.98, 0.71, 1.02, 1.0, 0.55, 0.99, 0.99]
    farklar = [n * KESIKLI_PERIYOT_M / gercek_k for n in n_degerleri]
    k, _ = _periyot_k(farklar)
    assert k == pytest.approx(gercek_k, rel=0.03)


def _sentetik_yol(kal: YolKalibrasyonu, w=1920, h=1080) -> np.ndarray:
    """Bilinen kalibrasyonla çizilmiş yapay yol görüntüsü."""
    img = np.full((h, w, 3), 150, np.uint8)
    for taraf in ("sol", "sag"):
        a = kal.goruntu_noktasi(14, 0, taraf)
        b = kal.goruntu_noktasi(200, 0, taraf)
        cv2.line(img, tuple(map(int, a)), tuple(map(int, b)), (0, 210, 230), 8)  # sarı (BGR)
        for n in range(1, kal.serit_sayisi):
            yanal = n * kal.serit_genisligi
            z = 14.0
            while z < 120:
                p1 = kal.goruntu_noktasi(z, yanal, taraf)
                p2 = kal.goruntu_noktasi(z + 3.05, yanal, taraf)
                cv2.line(img, tuple(map(int, p1)), tuple(map(int, p2)), (40, 40, 40), 7)
                z += KESIKLI_PERIYOT_M
    return img


def test_otomatik_kalibrasyon_sentetik_yolda_parametreleri_bulur(kal):
    kal.serit_sayisi = 4
    bulunan = otomatik_kalibre(_sentetik_yol(kal))
    assert bulunan.kacis_x == pytest.approx(kal.kacis_x, abs=8)
    assert bulunan.ufuk_y == pytest.approx(kal.ufuk_y, abs=8)
    assert bulunan.sag_olcek == pytest.approx(kal.sag_olcek, rel=0.08)
    assert bulunan.sol_olcek == pytest.approx(kal.sol_olcek, rel=0.08)
    assert bulunan.boyuna_k == pytest.approx(kal.boyuna_k, rel=0.08)
