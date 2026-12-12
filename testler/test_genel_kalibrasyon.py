"""Genel kalibrasyon: bilinen geometriyle üretilmiş yapay yol ve araç izlerinden
parametrelerin geri bulunması (kaçış noktası, trafik yönü, şerit sayısı, ölçekler)."""

import cv2
import numpy as np
import pytest

from akis.genel_kalibrasyon import IzVerisi, genel_kalibre, iz_ozetleri, kacis_noktasi_izlerden, iz_dogrulari
from akis.kalibrasyon import YolKalibrasyonu

W, H = 1280, 720


def _gercek(sol_yon: str) -> YolKalibrasyonu:
    return YolKalibrasyonu(kacis_x=650, ufuk_y=110, boyuna_k=12000, sol_sari_egim=-0.30, sag_sari_egim=0.30,
                           sol_olcek=9.0, sag_olcek=9.0, serit_sayisi=3, serit_genisligi=3.65,
                           taraf_yon={"sol": sol_yon, "sag": "giden" if sol_yon == "gelen" else "gelen"})


def _yol_goruntusu(kal: YolKalibrasyonu, periyot: float, cizgi: float, sari_ic: bool) -> np.ndarray:
    img = np.full((H, W, 3), 85, np.uint8)            # koyu asfalt
    rng = np.random.default_rng(0)
    img = np.clip(img + rng.normal(0, 4, img.shape), 0, 255).astype(np.uint8)
    for taraf in ("sol", "sag"):
        n = kal.serit_adedi(taraf)
        for k in range(n + 1):
            yanal = k * kal.serit_genisligi
            if k in (0, n):                           # kenar çizgileri düz
                renk = (0, 200, 230) if (k == 0 and sari_ic) else (235, 235, 235)
                a, b = kal.goruntu_noktasi(9, yanal, taraf), kal.goruntu_noktasi(400, yanal, taraf)
                cv2.line(img, tuple(map(int, a)), tuple(map(int, b)), renk, 5)
            else:                                     # şerit çizgileri kesikli
                z = 9.0
                while z < 300:
                    a, b = kal.goruntu_noktasi(z, yanal, taraf), kal.goruntu_noktasi(z + cizgi, yanal, taraf)
                    cv2.line(img, tuple(map(int, a)), tuple(map(int, b)), (235, 235, 235), 5)
                    z += periyot
    return img


def _izler(kal: YolKalibrasyonu, hiz_kmsa: float = 110.0) -> list[IzVerisi]:
    rng = np.random.default_rng(1)
    izler, kimlik = [], 0
    for taraf in ("sol", "sag"):
        yon = kal.yon(taraf)
        for serit in range(kal.serit_adedi(taraf)):
            for arac in range(6):
                kimlik += 1
                iz = IzVerisi(kimlik)
                yanal = (serit + 0.5) * kal.serit_genisligi + rng.normal(0, 0.2)
                z0 = 90.0 if yon == "gelen" else 15.0
                v = hiz_kmsa / 3.6 * (1 if yon == "giden" else -1) * rng.uniform(0.9, 1.1)
                for i in range(40):
                    t = arac * 7 + i * 0.1
                    z = z0 + v * i * 0.1
                    if not 12 <= z <= 95:
                        continue
                    x, y = kal.goruntu_noktasi(z, yanal, taraf)
                    u = y - kal.ufuk_y
                    iz.sinif.append(2); iz.zaman.append(t)
                    iz.x.append(x + rng.normal(0, 0.5)); iz.y.append(y + rng.normal(0, 0.5))
                    iz.genislik.append(1.8 / kal.sol_olcek * u * 1.25)   # kutu yan yüzü de kapsar
                    iz.yukseklik.append(0.3 * u)
                    iz.kenarda.append(False)
                izler.append(iz)
    return izler


@pytest.mark.parametrize("sol_yon, periyot, cizgi, sari", [
    ("giden", 9.0, 2.0, False),     # soldan akan trafik, İngiltere tipi çizgi
    ("gelen", 12.19, 3.05, True),   # sağdan akan trafik, ABD tipi (sarı iç kenar)
])
def test_genel_kalibrasyon_bilinen_geometriyi_bulur(sol_yon, periyot, cizgi, sari):
    gercek = _gercek(sol_yon)
    kal, _ = genel_kalibre(_izler(gercek), _yol_goruntusu(gercek, periyot, cizgi, sari))
    assert kal.kacis_x == pytest.approx(gercek.kacis_x, abs=6)
    assert kal.ufuk_y == pytest.approx(gercek.ufuk_y, abs=6)
    assert kal.taraf_yon == gercek.taraf_yon
    assert kal.sol_serit_sayisi == 3 and kal.sag_serit_sayisi == 3
    assert kal.sol_olcek == pytest.approx(gercek.sol_olcek, rel=0.05)
    assert kal.kesikli_periyot_m == pytest.approx(periyot)
    assert kal.boyuna_k == pytest.approx(gercek.boyuna_k, rel=0.06)
    a = kal.olcum_araligi
    assert a["gecerli_yakin"] < a["sayim_mesafesi"] < a["gecerli_uzak"]


def test_kacis_noktasi_aykiri_izlere_dayanikli():
    gercek = _gercek("gelen")
    izler = _izler(gercek)
    rng = np.random.default_rng(5)
    for k in range(6):                               # yola paralel olmayan (kimlik karışmış) izler
        iz = IzVerisi(1000 + k)
        for i in range(20):
            iz.sinif.append(2); iz.zaman.append(i * 0.1); iz.kenarda.append(False)
            iz.x.append(200 + 40 * i + rng.normal(0, 1)); iz.y.append(650 - 5 * i)
            iz.genislik.append(40); iz.yukseklik.append(30)
        izler.append(iz)
    p, _ = kacis_noktasi_izlerden(iz_dogrulari(izler, H))
    assert p[0] == pytest.approx(gercek.kacis_x, abs=6)
    assert p[1] == pytest.approx(gercek.ufuk_y, abs=6)


def test_yon_hareketten_bulunur():
    gercek = _gercek("giden")
    ozet = iz_ozetleri(_izler(gercek), gercek.kacis_x, gercek.ufuk_y, H)
    sol = {o.yon for o in ozet if o.s < 0}
    sag = {o.yon for o in ozet if o.s > 0}
    assert sol == {"giden"} and sag == {"gelen"}
