import pandas as pd
import pytest

from akis.ayarlar import AnalizAyarlari
from akis.ozet import ANOMALI_SUTUNLARI, GECIS_SUTUNLARI, KARE_SUTUNLARI, pencere_ozetleri, takip_araligi_ekle


def _gecisler():
    satirlar = []
    for i in range(10):  # 0..9 sn, her saniye bir araç, aynı şerit
        satirlar.append([float(i), i * 30, i, "giden", "sag", 1, "otomobil", 100.0, 0.8, False])
    satirlar.append([4.5, 135, 99, "giden", "sag", 2, "kamyon", 90.0, 0.7, False])
    return pd.DataFrame(satirlar, columns=GECIS_SUTUNLARI)


def test_takip_araligi_serit_bazinda_hesaplanir():
    g = takip_araligi_ekle(_gecisler(), esik=2.0)
    serit1 = g[g.serit == 1].sort_values("zaman_sn")
    assert serit1.takip_araligi.isna().sum() == 1
    assert serit1.takip_araligi.dropna().eq(1.0).all()
    assert serit1.yakin_takip.sum() == 9
    assert g[g.serit == 2].takip_araligi.isna().all()  # şeritte tek araç


def test_pencere_ozeti_akim_ve_guven_kontrolu():
    ay = AnalizAyarlari(pencere_sn=10.0)
    g = takip_araligi_ekle(_gecisler(), esik=2.0)
    kareler = pd.DataFrame(
        [[t / 30, t, 0.0, 1.1, 0, 1, 1, 0.8, 1, 100, 1.0, 5.0] for t in range(300)], columns=KARE_SUTUNLARI
    )
    anomali = pd.DataFrame(columns=ANOMALI_SUTUNLARI)
    p = pencere_ozetleri(g, kareler, anomali, ay, serit_sayisi=4, toplam_sure=10.0)
    giden = p[p.yon == "giden"].iloc[0]
    # 10 otomobil + 1 kamyon (2 BAE) = 12 BAE / 10 sn / 4 şerit -> 1080 BAE/sa/şerit
    assert giden.akim == pytest.approx(1080)
    assert giden.kamyon == 1
    # yoğunluk: 1,1 BAE / 0,04 km / 4 = 6,875
    assert giden.yogunluk == pytest.approx(6.88, abs=0.01)
    assert giden.hiz_qk == pytest.approx(1080 / 6.875, abs=0.5)
    gelen = p[p.yon == "gelen"].iloc[0]
    assert not gelen.guvenilir and "Düşük örneklem" in gelen.uyarilar
