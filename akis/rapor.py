"""Analiz özetinden kural tabanlı Türkçe yorum üretir.

Bu metinler bir dil modeliyle değil, sabit kurallarla üretilir; her cümle
doğrudan ölçülen bir sayıya dayanır. Arayüzde "otomatik yorum" başlığıyla gösterilir.
"""

from __future__ import annotations

import re

from .ayarlar import YON_ADI
from .renk import RENK_ADI
from .trafik_modeli import HIZMET_DUZEYI_ACIKLAMA


# Sayının okunuşunun son kelimesine göre 3. tekil iyelik eki: kırk → kırkı, yedi → yedisi
_BIRLER = {0: "ı", 1: "i", 2: "si", 3: "ü", 4: "ü", 5: "i", 6: "sı", 7: "si", 8: "i", 9: "u"}
_ONLAR = {1: "u", 2: "si", 3: "u", 4: "ı", 5: "si", 6: "ı", 7: "i", 8: "i", 9: "ı"}


def iyelik(n: int) -> str:
    """Sayıya gelecek ek, kesme işaretiyle: iyelik(40) == "'ı", iyelik(47) == "'si"."""
    n = abs(int(n))
    if n == 0:
        ek = "ı"
    elif n % 1000 == 0:
        ek = "i"                      # bin
    elif n % 100 == 0:
        ek = "ü"                      # yüz
    elif n % 10 == 0:
        ek = _ONLAR[(n // 10) % 10]
    else:
        ek = _BIRLER[n % 10]
    return "'" + ek


def _yuzde_ekli(x: float | None) -> str:
    """'%40'ı' gibi; değer yoksa '—'."""
    return "—" if x is None else f"%{x * 100:.0f}{iyelik(round(x * 100))}"


def otomatik_yorum(ozet: dict) -> list[str]:
    ay = ozet["ayarlar"]
    cumleler = [f"{ozet['sure_sn']:.0f} saniyelik videoda {ozet['toplam_arac']} araç sayıldı."]
    for yon, d in ozet["yonler"].items():
        h = d["hiz"]
        hiz = ""
        if h["ortalama"] is not None:
            hiz = (f" Ölçülen ortalama hız {h['ortalama']:.0f} km/sa (v85 = {h['v85']:.0f}); "
                   f"araçların {_yuzde_ekli(h['ihlal_orani'])} {ay['hiz_siniri']:.0f} km/sa sınırını aşıyor.")
        cumleler.append(
            f"{YON_ADI[yon]}: {d['arac']} araç, şerit başına {d['akim']:.0f} BAE/sa akım, "
            f"{d['yogunluk']:.1f} BAE/km/şerit yoğunluk, hizmet düzeyi {d['hizmet_duzeyi']} "
            f"({HIZMET_DUZEYI_ACIKLAMA[d['hizmet_duzeyi']].rstrip('.')}).{hiz}"
        )
        if d["v_c"] >= 0.85:
            cumleler.append(f"{YON_ADI[yon]} kapasitesine yakın (v/c = {d['v_c']:.2f}); tıkanıklık riski yüksek.")
        if d.get("yakin_takip_orani") is not None and d["yakin_takip_orani"] > 0.2:
            cumleler.append(
                f"{YON_ADI[yon]}: araçların {_yuzde_ekli(d['yakin_takip_orani'])} önündeki araçla "
                f"{ay['takip_esigi_sn']:.0f} saniyeden kısa aralıkla ilerliyor (2 saniye kuralı ihlali)."
            )
        if d.get("serit_dagilimi"):
            en_cok = max(d["serit_dagilimi"].items(), key=lambda kv: kv[1])
            toplam = sum(d["serit_dagilimi"].values())
            cumleler.append(f"{YON_ADI[yon]}: en yoğun şerit {en_cok[0]}. şerit (refüjden sayılarak), trafiğin {_yuzde_ekli(en_cok[1] / toplam)}.")

    g, d = ozet["yonler"]["gelen"], ozet["yonler"]["giden"]
    if g["arac"] and d["arac"]:
        oran = max(g["arac"], d["arac"]) / min(g["arac"], d["arac"])
        if oran >= 1.3:
            yogun = "gelen" if g["arac"] > d["arac"] else "giden"
            cumleler.append(f"Trafik yönler arasında dengesiz: {YON_ADI[yogun].split(' (')[0].lower()} {oran:.1f} kat daha yoğun.")

    an = ozet.get("anomaliler", {})
    if an:
        cumleler.append(
            f"Davranış olayları: {an.get('serit_degistirme', 0)} şerit değiştirme, "
            f"{an.get('ters_yon', 0)} ters yön, {an.get('duran_arac', 0)} duran araç tespit edildi."
        )

    renkler = (ozet.get("renkler") or {}).get("toplam")
    if renkler:
        belirsiz = renkler.get("belirsiz", 0)
        kesin = {r: n for r, n in renkler.items() if r != "belirsiz"}
        toplam = sum(kesin.values())
        if toplam:
            sirali = sorted(kesin.items(), key=lambda kv: -kv[1])
            liste = ", ".join(f"{RENK_ADI[r].lower()} %{n / toplam * 100:.0f}" for r, n in sirali[:5])
            cumle = f"Araç renkleri (rengi belirlenen {toplam} araç): {liste}."
            if belirsiz:
                cumle += f" {belirsiz} aracın rengi, oylar yetersiz veya dağınık olduğu için belirsiz bırakıldı."
            cumleler.append(cumle)

    oran = ozet.get("guvenilir_pencere_orani")
    if oran is not None and oran < 1:
        cumleler.append(
            f"Pencerelerin {_yuzde_ekli(1 - oran)} güven kontrolünden geçemedi; "
            "bu pencereler insan incelemesine bırakıldı ve model kalibrasyonuna katılmadı."
        )
    if ozet.get("supheli_gecis"):
        cumleler.append(f"{ozet['supheli_gecis']} geçiş yön/taraf tutarsızlığı nedeniyle şüpheli olarak işaretlendi.")

    gs = ozet.get("greenshields")
    if gs:
        guc = "güçlü" if gs["r_kare"] >= 0.6 else "zayıf"
        cumleler.append(
            f"Greenshields modeli: serbest akış hızı {gs['serbest_hiz']:.0f} km/sa, teorik kapasite "
            f"{gs['kapasite']:.0f} BAE/sa/şerit (R² = {gs['r_kare']:.2f}, {guc} uyum, {gs['gozlem']} pencere)."
        )
    else:
        cumleler.append(
            "Greenshields modeli kalibre edilemedi: gözlenen yoğunluk aralığı dar (yalnızca serbest akış). "
            "Kalibrasyon için zirve saat verisi gerekir."
        )
    return cumleler

def turkce_ondalik(metin: str) -> str:
    """Kod parçaları dışındaki ondalık noktaları virgüle çevirir (6.8 -> 6,8; 16.12.2026 gibi tarihler değişmez)."""
    parcalar = metin.split("`")
    for i in range(0, len(parcalar), 2):
        parcalar[i] = re.sub(r"(?<!\d)(?<!\d\.)(\d+)\.(\d+)(?!\d|\.\d)", r"\1,\2", parcalar[i])
    return "`".join(parcalar)
