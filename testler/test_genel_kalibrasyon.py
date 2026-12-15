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
            if k in (0, n):                           # kenar çizgileri düz (virajda eğri)
                renk = (0, 200, 230) if (k == 0 and sari_ic) else (235, 235, 235)
                p = kal.serit_cizgisi(yanal, taraf, 9, 400, 120)
                cv2.polylines(img, [np.int32(np.rint(p))], False, renk, 5)
            else:                                     # şerit çizgileri kesikli
                z = 9.0
                while z < 300:
                    a, b = kal.goruntu_noktasi(z, yanal, taraf), kal.goruntu_noktasi(z + cizgi, yanal, taraf)
                    cv2.line(img, tuple(map(int, a)), tuple(map(int, b)), (235, 235, 235), 5)
                    z += periyot
    return img


def _izler(kal: YolKalibrasyonu, hiz_kmsa: float = 110.0, seritler: dict | None = None,
           kutu_kaymasi: float = 0.0) -> list[IzVerisi]:
    """``seritler``: taraf başına araç bulunan şeritler (0 = iç); ``kutu_kaymasi``: kutu alt
    ortasının yol ortasına doğru kayması (m) — gerçekte kutu aracın yan yüzünü de kapsar."""
    rng = np.random.default_rng(1)
    izler, kimlik = [], 0
    for taraf in ("sol", "sag"):
        yon = kal.yon(taraf)
        for serit in (seritler or {}).get(taraf, range(kal.serit_adedi(taraf))):
            for arac in range(6):
                kimlik += 1
                iz = IzVerisi(kimlik)
                yanal = (serit + 0.5) * kal.serit_genisligi + rng.normal(0, 0.2) - kutu_kaymasi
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
    assert not kal.egrilik                           # düz yolda viraj uydurulmaz


def test_viraj_bulunur_ve_seritler_egriye_oturur():
    """Sağa kıvrılan yol (R ≈ 1500 m): şerit çizgileri uzakta düz doğrulardan belirgin
    sapar. Viraj terimi bulunmalı, şeritler ve ölçekler düz yoldaki kadar doğru çıkmalı."""
    gercek = _gercek("gelen")
    gercek.egrilik = gercek.boyuna_k ** 2 / (2 * 1500 * gercek.sag_olcek)
    gercek.egrilik_siniri = 20.0
    kal, ayrinti = genel_kalibre(_izler(gercek), _yol_goruntusu(gercek, 12.0, 3.0, False))
    assert kal.egrilik == pytest.approx(gercek.egrilik, rel=0.25)
    assert kal.sol_serit_sayisi == 3 and kal.sag_serit_sayisi == 3
    assert kal.sol_olcek == pytest.approx(gercek.sol_olcek, rel=0.06)
    for taraf in ("sol", "sag"):                     # şerit sınırı uzakta da gerçek çizginin üstünde
        for z in (20.0, 80.0, 150.0):
            for k in range(4):
                x, _ = kal.goruntu_noktasi(z, k * kal.serit_genisligi, taraf)
                x0, _ = gercek.goruntu_noktasi(z, k * gercek.serit_genisligi, taraf)
                if 0 <= x0 < W:
                    assert x == pytest.approx(x0, abs=4)
    assert any("virajlı" in n for n in kal.notlar)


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


def _cizgi_ciz(img: np.ndarray, kal: YolKalibrasyonu, yanal: float, taraf: str, renk=(250, 250, 250), kalinlik=9):
    p = kal.serit_cizgisi(yanal, taraf, 9, 400)
    cv2.polylines(img, [np.int32(np.rint(p))], False, renk, kalinlik)


def test_bariyer_ic_kenar_sanilmaz():
    """Refüjde iç kenara yarım şerit uzaklıkta çok parlak bir bariyer: tarak bariyere değil
    iç kenar çizgisine oturmalı; araç kutularının yol ortasına kayması da bunu bozmamalı."""
    kal = _gercek("gelen")
    img = _yol_goruntusu(kal, 12.0, 3.0, False)
    for taraf in ("sol", "sag"):
        _cizgi_ciz(img, kal, -0.5 * kal.serit_genisligi, taraf)
    bulunan, _ = genel_kalibre(_izler(kal, kutu_kaymasi=0.35), img)
    assert bulunan.sol_serit_sayisi == 3 and bulunan.sag_serit_sayisi == 3
    assert bulunan.sol_sari_egim == pytest.approx(kal.sol_sari_egim, abs=0.02)
    assert bulunan.sag_sari_egim == pytest.approx(kal.sag_sari_egim, abs=0.02)


def test_bos_ic_serit_kesikli_cizgiden_eklenir():
    """Hafif trafikte sol yolun iç (sollama) şeridi boş: araçlı şeritlerin iç çizgisi kesikli
    olduğu için içeride bir şerit daha olduğu anlaşılmalı. Dış kenarda (düz çizgi) şerit eklenmez."""
    kal = _gercek("gelen")
    img = _yol_goruntusu(kal, 12.0, 3.0, False)
    bulunan, _ = genel_kalibre(_izler(kal, seritler={"sol": [1, 2], "sag": [0, 1, 2]}), img)
    assert bulunan.sol_serit_sayisi == 3
    assert bulunan.sol_sari_egim == pytest.approx(kal.sol_sari_egim, abs=0.02)
    assert bulunan.sag_serit_sayisi == 3


def test_kesikli_ve_duz_cizgi_ayrilir():
    from akis.genel_kalibrasyon import cizgi_goruntuleri, cizgi_kesikli_mi

    kal = _gercek("gelen")
    img = _yol_goruntusu(kal, 12.0, 3.0, False)
    g = cizgi_goruntuleri(img)
    ys = np.arange(200, H - 3)
    adim = kal.serit_genisligi / kal.sag_olcek
    assert cizgi_kesikli_mi(g, ["parlak", "koyu"], kal.kacis_x, kal.ufuk_y, kal.sag_sari_egim, ys) is False
    assert cizgi_kesikli_mi(g, ["parlak", "koyu"], kal.kacis_x, kal.ufuk_y, kal.sag_sari_egim + adim, ys) is True


def test_arka_plan_yalnizca_goren_karelerden():
    """İlerleyen kamerada sonraki kareler referansın alt kısmını görmez: medyan o pikselleri
    boş (siyah) saymamalı, yalnızca gerçekten gören karelerden alınmalı."""
    from akis.genel_kalibrasyon import kapsamli_medyan

    referans = np.full((100, 40, 3), 7, np.uint8)
    kareler = []
    for i in range(9):
        kare = np.full((100, 40, 3), 100 + i, np.uint8)
        gorulen = np.ones((100, 40), bool)
        if i:                                   # ilk kare dışındakiler alt yarıyı görmez
            kare[50:] = 0
            gorulen[50:] = False
        kareler.append((kare, gorulen))
    zemin = kapsamli_medyan(kareler, referans)
    assert zemin[10, 5, 0] == 104               # üst: dokuz karenin medyanı
    assert zemin[90, 5, 0] == 100               # alt: yalnızca onu gören ilk kare


def test_takipci_sifirlaninca_geri_cagirmalar_birikmez():
    """Aynı model ikinci kez takipte kullanılınca takip geri çağırmaları ikilenmemeli
    (ikilenirse takipçi her karede iki kez güncellenir, izler kopar)."""
    from functools import partial

    from ultralytics.trackers import track

    from akis.genel_kalibrasyon import takipciyi_sifirla

    class SahteModel:
        def __init__(self):
            self.predictor = object()
            self.callbacks = {"on_predict_start": [print], "on_predict_postprocess_end": []}

        def add_callback(self, olay, f):
            self.callbacks.setdefault(olay, []).append(f)

    model = SahteModel()
    for _ in range(3):                      # üç ayrı takip oturumu
        takipciyi_sifirla(model)
        track.register_tracker(model, persist=True)
    assert model.predictor is None
    assert sum(isinstance(f, partial) for f in model.callbacks["on_predict_postprocess_end"]) == 1
    assert print in model.callbacks["on_predict_start"]          # başka geri çağırmalar korunur


def test_serit_siniri_gercek_cizgiye_oturur():
    """Dış kenar kameraya yaklaştıkça daralıyor (eşit aralıklı model tutturamaz): sınır gerçek
    çizgiye oturtulur, diğer sınırlar yerinde kalır ve şerit ataması gerçek çizgiye göre yapılır."""
    from akis.genel_kalibrasyon import serit_sinirlarini_oturt

    kal = _gercek("gelen")
    kal.olcum_araligi = {"gecerli_yakin": 15.0, "gecerli_uzak": 80.0}
    img = np.full((H, W, 3), 85, np.uint8)
    for taraf in ("sol", "sag"):
        for k in range(4):
            if taraf == "sol" and k == 3:
                continue
            _cizgi_ciz(img, kal, k * kal.serit_genisligi, taraf, kalinlik=5)

    def dis_kenar(z):
        return 3 * kal.serit_genisligi - 1.2 * float(np.clip((60 - z) / 45, 0, 1))

    zs = 1 / np.linspace(1 / 9, 1 / 300, 200)
    p = np.float32([kal.goruntu_noktasi(float(z), dis_kenar(z), "sol") for z in zs])
    cv2.polylines(img, [np.int32(np.rint(p))], False, (250, 250, 250), 5)

    kal.serit_sinirlari = serit_sinirlarini_oturt(img, kal)
    assert kal.serit_sinirlari is not None
    for z in (30.0, 40.0, 70.0):
        assert kal.sinir_yanal("sol", 3, z) == pytest.approx(dis_kenar(z), abs=0.25)
        for n in range(3):
            assert kal.sinir_yanal("sol", n, z) == pytest.approx(n * kal.serit_genisligi, abs=0.2)
            assert kal.sinir_yanal("sag", n, z) == pytest.approx(n * kal.serit_genisligi, abs=0.2)
    # daralan kenarın dışında kalan nokta yol dışıdır; eşit aralıklı model onu 3. şeride koyardı
    assert kal.serit(10.9, "sol", z=30.0) is None
    assert kal.serit(10.9, "sol") == 3
    assert kal.serit(9.4, "sol", z=30.0) == 3
