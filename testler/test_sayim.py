import pytest

from akis.sayim import IzYoneticisi, takip_araliklari


def serit_fn(yanal):
    if yanal < 0 or yanal > 4 * 3.66:
        return None
    return int(yanal // 3.66) + 1


def surdur(yonetici, iz_id, zler, taraf="sag", yanallar=None, fps=30.0, sinif="otomobil", bas_kare=0):
    gecisler, anomaliler = [], []
    for i, z in enumerate(zler):
        yanal = yanallar[i] if yanallar else 5.0
        g, a = yonetici.guncelle(bas_kare + i, (bas_kare + i) / fps, iz_id, z, yanal, taraf, sinif, 0.8)
        if g:
            gecisler.append(g)
        anomaliler += a
    return gecisler, anomaliler


def test_uzaklasan_arac_bir_kez_giden_sayilir_ve_hizi_olculur():
    y = IzYoneticisi(cizgi_z=30, serit_fn=serit_fn)
    # 30 m/sn (108 km/sa) hızla 15 m'den 45 m'ye
    zler = [15 + i * 1.0 for i in range(31)]
    gecisler, _ = surdur(y, 1, zler)
    assert len(gecisler) == 1
    g = gecisler[0]
    assert g.yon == "giden" and not g.supheli
    assert g.serit == 2
    assert g.hiz == pytest.approx(108, abs=0.5)


def test_yaklasan_arac_gelen_sayilir():
    y = IzYoneticisi(cizgi_z=30, serit_fn=serit_fn)
    gecisler, _ = surdur(y, 7, [50 - i for i in range(31)], taraf="sol")
    assert [g.yon for g in gecisler] == ["gelen"]
    assert not gecisler[0].supheli


def test_cizgide_titreyen_arac_iki_kez_sayilmaz():
    y = IzYoneticisi(cizgi_z=30, serit_fn=serit_fn)
    gecisler, _ = surdur(y, 3, [29, 31, 29, 31, 29, 31])
    assert len(gecisler) == 1


def test_ters_yon_hem_supheli_gecis_hem_anomali_uretir():
    y = IzYoneticisi(cizgi_z=30, serit_fn=serit_fn)
    # sağ taşıt yolu "giden" olmalı; bu araç yaklaşıyor
    gecisler, anomaliler = surdur(y, 9, [50 - i for i in range(31)], taraf="sag")
    assert gecisler[0].supheli
    assert any(a.tur == "ters_yon" for a in anomaliler)


def test_serit_degistirme_kararlilik_ister():
    y = IzYoneticisi(cizgi_z=100, serit_fn=serit_fn, kararlilik=5)
    zler = [20 + 0.5 * i for i in range(40)]
    yanal = [2.0] * 15 + [4.5, 2.0] * 3 + [5.5] * 19  # önce titreşim, sonra gerçek geçiş
    _, anomaliler = surdur(y, 4, zler, yanallar=yanal)
    degisim = [a for a in anomaliler if a.tur == "serit_degistirme"]
    assert len(degisim) == 1
    assert degisim[0].detay == "1 → 2"


def test_duran_arac_tespiti():
    y = IzYoneticisi(cizgi_z=100, serit_fn=serit_fn, duran_sn=2.0)
    _, anomaliler = surdur(y, 5, [40.0] * 120)
    assert [a.tur for a in anomaliler] == ["duran_arac"]


def test_takip_araliklari():
    assert takip_araliklari([5.0, 1.0, 2.5]) == [None, 1.5, 2.5]
