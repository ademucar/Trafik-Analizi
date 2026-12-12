"""Ham kayıtları zaman pencerelerine ve genel özete dönüştürür.

Her pencere ve yön için akım, yoğunluk, iki bağımsız hız tahmini, hizmet
düzeyi ve güvenlik göstergeleri hesaplanır; ardından güven/uyumluluk kontrolü
uygulanır. Kontrolü geçemeyen pencereler "insan incelemesi gerekli" olarak
işaretlenir ve modelin kalibrasyonuna katılmaz.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from . import trafik_modeli as tm
from .ayarlar import ARAC_SINIFLARI, YONLER, AnalizAyarlari
from .sayim import takip_araliklari

GECIS_SUTUNLARI = ["zaman_sn", "kare", "iz_id", "yon", "taraf", "serit", "sinif", "hiz", "guven", "supheli"]
ANOMALI_SUTUNLARI = ["zaman_sn", "kare", "iz_id", "tur", "yon", "detay"]
KARE_SUTUNLARI = [
    "zaman_sn", "kare", "gelen_bae", "giden_bae", "gelen_adet", "giden_adet",
    "tespit", "ort_guven", "hizalama", "eslesme", "kayma", "sapma",
]
IZ_SUTUNLARI = ["zaman_sn", "iz_id", "z", "x", "yon", "hiz"]


def takip_araligi_ekle(gecisler: pd.DataFrame, esik: float) -> pd.DataFrame:
    """Her geçişe aynı yön+şeritteki önceki araçla zaman aralığını ekler."""
    g = gecisler.copy()
    g["takip_araligi"] = np.nan
    if g.empty:
        g["yakin_takip"] = False
        return g
    for _, grup in g[g.serit.notna()].groupby(["yon", "serit"]):
        sirali = grup.sort_values("zaman_sn")
        araliklar = takip_araliklari(sirali.zaman_sn.tolist())
        g.loc[sirali.index, "takip_araligi"] = [np.nan if a is None else a for a in araliklar]
    g["takip_araligi"] = g["takip_araligi"].astype(float).round(2)
    g["yakin_takip"] = g.takip_araligi < esik
    return g


def _hiz_istatistik(hizlar: pd.Series, sinir: float) -> dict:
    h = hizlar.dropna()
    if h.empty:
        return {"ortalama": None, "medyan": None, "v85": None, "std": None, "ihlal_orani": None, "olcum": 0}
    return {
        "ortalama": round(float(h.mean()), 1),
        "medyan": round(float(h.median()), 1),
        "v85": round(float(h.quantile(0.85)), 1),
        "std": round(float(h.std(ddof=0)), 1),
        "ihlal_orani": round(float((h > sinir).mean()), 3),
        "olcum": int(len(h)),
    }


def _serit(serit_sayisi, yon: str) -> int:
    """Şerit sayısı tek sayı (iki yön eşit) ya da yön başına sözlük olabilir."""
    return int(serit_sayisi.get(yon, 0)) if isinstance(serit_sayisi, dict) else int(serit_sayisi)


def _akim_yogunluk(bae: float, sure: float, ort_bolge: float, ay: AnalizAyarlari, n: int) -> tuple[float, float]:
    if n <= 0 or sure <= 0:
        return 0.0, 0.0
    return tm.akim(bae, sure, n), tm.yogunluk(ort_bolge, ay.bolge_uzunlugu, n)


def _pencere_satiri(yon, bas, son, gecisler, kareler, anomaliler, serit_sayisi, ay: AnalizAyarlari) -> dict:
    serit_sayisi = _serit(serit_sayisi, yon)
    sure = son - bas
    ev = gecisler[(gecisler.zaman_sn >= bas) & (gecisler.zaman_sn < son) & (gecisler.yon == yon)]
    fr = kareler[(kareler.zaman_sn >= bas) & (kareler.zaman_sn < son)]
    an = anomaliler[(anomaliler.zaman_sn >= bas) & (anomaliler.zaman_sn < son) & (anomaliler.yon == yon)]

    sinif_sayilari = ev.sinif.value_counts().to_dict()
    bae = tm.bae_toplami(sinif_sayilari)
    ort_bolge = float(fr[f"{yon}_bae"].mean()) if len(fr) else 0.0
    q, k = _akim_yogunluk(bae, sure, ort_bolge, ay, serit_sayisi)
    v_qk = tm.ortalama_hiz(q, k)
    hizlar = ev.hiz.dropna()
    v_ort = float(hizlar.mean()) if len(hizlar) else None
    hizalama_orani = float(fr.hizalama.mean()) if len(fr) else 0.0
    kayma = float(fr.kayma.mean()) if len(fr) else 0.0

    uyarilar: list[str] = []
    if hizalama_orani < 0.8:
        uyarilar.append(f"Görüntü sabitleme başarısı düşük (%{hizalama_orani * 100:.0f})")
    if kayma > ay.hizli_pan_px:
        uyarilar.append(f"Hızlı kamera hareketi ({kayma:.0f} px/kare)")
    if len(ev) < 3 or ort_bolge < 0.3:
        uyarilar.append("Düşük örneklem")
    else:
        if v_qk is not None and not (ay.min_hiz <= v_qk <= ay.max_hiz):
            uyarilar.append(f"q/k hızı makul aralık dışında ({v_qk:.0f} km/sa)")
        if v_qk is not None and v_ort and abs(v_qk - v_ort) / v_ort > ay.tutarlilik_esigi:
            uyarilar.append(f"İki hız tahmini tutarsız (q/k {v_qk:.0f} – ölçülen {v_ort:.0f} km/sa)")
    supheli = int(ev.supheli.sum()) if len(ev) else 0
    if supheli:
        uyarilar.append(f"{supheli} şüpheli geçiş")

    yakin = ev.yakin_takip[ev.takip_araligi.notna()]
    satir = {
        "yon": yon,
        "baslangic_sn": round(bas, 2),
        "bitis_sn": round(son, 2),
        "arac": int(len(ev)),
        "bae": round(bae, 2),
        "akim": round(q, 1),
        "yogunluk": round(k, 2),
        "hiz_qk": round(v_qk, 1) if v_qk is not None else None,
        "hiz_olculen": round(v_ort, 1) if v_ort is not None else None,
        "v85": round(float(hizlar.quantile(0.85)), 1) if len(hizlar) else None,
        "hiz_ihlali": int((hizlar > ay.hiz_siniri).sum()),
        "yakin_takip_orani": round(float(yakin.mean()), 3) if len(yakin) else None,
        "serit_degistirme": int((an.tur == "serit_degistirme").sum()),
        "hizmet_duzeyi": tm.hizmet_duzeyi(k),
        "v_c": round(tm.doluluk_orani(q, ay.kapasite), 3),
        "hizalama_orani": round(hizalama_orani, 3),
        "guvenilir": not uyarilar,
        "uyarilar": "; ".join(uyarilar),
    }
    for sinif in ARAC_SINIFLARI.values():
        satir[sinif] = int(sinif_sayilari.get(sinif, 0))
    return satir


def pencere_ozetleri(gecisler, kareler, anomaliler, ay: AnalizAyarlari, serit_sayisi: int, toplam_sure: float) -> pd.DataFrame:
    satirlar = []
    w = ay.pencere_sn
    for bas in np.arange(0, toplam_sure, w):
        son = min(bas + w, toplam_sure)
        if son - bas < 0.5 * w:  # çok kısa son pencere istatistiği bozar
            continue
        for yon in YONLER:
            satirlar.append(_pencere_satiri(yon, float(bas), float(son), gecisler, kareler, anomaliler, serit_sayisi, ay))
    return pd.DataFrame(satirlar)


def genel_ozet(gecisler, kareler, anomaliler, pencereler, ay: AnalizAyarlari, serit_sayisi: int,
               toplam_sure: float, video_adi: str, islem_suresi: float, islenen_kare: int) -> dict:
    yonler = {}
    for yon in YONLER:
        ev = gecisler[gecisler.yon == yon]
        an = anomaliler[anomaliler.yon == yon]
        sinif = ev.sinif.value_counts().to_dict()
        bae = tm.bae_toplami(sinif)
        n = _serit(serit_sayisi, yon)
        q, k = _akim_yogunluk(bae, toplam_sure, float(kareler[f"{yon}_bae"].mean()), ay, n)
        v = tm.ortalama_hiz(q, k)
        pw = pencereler[pencereler.yon == yon]
        yakin = ev.yakin_takip[ev.takip_araligi.notna()]
        serit_dagilimi = ev.serit.dropna().astype(int).value_counts().sort_index()
        yonler[yon] = {
            "arac": int(len(ev)),
            "siniflar": {s: int(sinif.get(s, 0)) for s in ARAC_SINIFLARI.values()},
            "bae": round(bae, 1),
            "akim": round(q, 1),
            "serit_sayisi": n,
            "toplam_akim": round(q * n, 1),
            "yogunluk": round(k, 2),
            "hiz_qk": round(v, 1) if v is not None else None,
            "hiz": _hiz_istatistik(ev.hiz, ay.hiz_siniri),
            "hizmet_duzeyi": tm.hizmet_duzeyi(k),
            "v_c": round(tm.doluluk_orani(q, ay.kapasite), 3),
            "serit_dagilimi": {str(int(s)): int(n) for s, n in serit_dagilimi.items()},
            "yakin_takip_orani": round(float(yakin.mean()), 3) if len(yakin) else None,
            "medyan_takip_araligi": round(float(ev.takip_araligi.median()), 2) if ev.takip_araligi.notna().any() else None,
            "serit_degistirme": int((an.tur == "serit_degistirme").sum()),
            "guvenilir_pencere": int(pw.guvenilir.sum()),
            "toplam_pencere": int(len(pw)),
        }

    guvenilir = pencereler[pencereler.guvenilir & pencereler.hiz_qk.notna()]
    model = tm.greenshields_uydur(guvenilir.yogunluk.tolist(), guvenilir.hiz_qk.tolist())
    greenshields = None
    if model is not None:
        greenshields = {
            "serbest_hiz": round(model.serbest_hiz, 1),
            "sikisik_yogunluk": round(model.sikisik_yogunluk, 1),
            "kapasite": round(model.kapasite, 0),
            "kritik_yogunluk": round(model.kritik_yogunluk, 1),
            "r_kare": round(model.r_kare, 3),
            "gozlem": model.gozlem_sayisi,
        }

    return {
        "video": video_adi,
        "sure_sn": round(toplam_sure, 1),
        "islenen_kare": islenen_kare,
        "islem_suresi_sn": round(islem_suresi, 1),
        "islem_hizi_fps": round(islenen_kare / islem_suresi, 1) if islem_suresi > 0 else None,
        "serit_sayisi": serit_sayisi,
        "toplam_arac": int(len(gecisler)),
        "supheli_gecis": int(gecisler.supheli.sum()) if len(gecisler) else 0,
        "ortalama_tespit_guveni": round(float(gecisler.guven.mean()), 3) if len(gecisler) else None,
        "hizalama_basarisi": round(float(kareler.hizalama.mean()), 3) if len(kareler) else None,
        "anomaliler": {t: int((anomaliler.tur == t).sum()) for t in ("serit_degistirme", "ters_yon", "duran_arac")},
        "renkler": renk_dagilimi(gecisler),
        "yonler": yonler,
        "greenshields": greenshields,
        "guvenilir_pencere_orani": round(float(pencereler.guvenilir.mean()), 3) if len(pencereler) else None,
        "ayarlar": ay.sozluk(),
    }


def renk_dagilimi(gecisler: pd.DataFrame) -> dict | None:
    """Sayılan araçların renk dağılımı (genel ve yön bazında). Renk sütunu yoksa None."""
    if "renk" not in gecisler.columns or gecisler.empty:
        return None

    def say(df):
        return {str(r): int(n) for r, n in df.renk.value_counts().items()}

    return {"toplam": say(gecisler), **{yon: say(gecisler[gecisler.yon == yon]) for yon in YONLER}}


def nan_temizle(deger):
    """JSON'a yazmadan önce NaN / numpy değerlerini sadeleştirir."""
    if isinstance(deger, dict):
        return {k: nan_temizle(v) for k, v in deger.items()}
    if isinstance(deger, (list, tuple)):
        return [nan_temizle(v) for v in deger]
    if isinstance(deger, np.generic):
        deger = deger.item()
    if isinstance(deger, float) and math.isnan(deger):
        return None
    return deger
