"""Rapor ve sunum için görselleri analiz çıktılarından üretir.

    python belgeler/gorsel_uret.py [ciktilar/trafik]

Çıktı: belgeler/gorseller/*.png|jpg
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

KOK = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(KOK))
from akis.trafik_modeli import HIZMET_DUZEYI_ESIKLERI  # noqa: E402

HEDEF = KOK / "belgeler" / "gorseller"
RENK = {"gelen": "#f59e0b", "giden": "#0891b2"}
AD = {"gelen": "Gelen (yaklaşan)", "giden": "Giden (uzaklaşan)"}

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.dpi": 150})


def video_karesi(video: Path, zaman: float) -> np.ndarray | None:
    import imageio_ffmpeg

    okuyucu = imageio_ffmpeg.read_frames(str(video))
    meta = next(okuyucu)
    w, h = meta["size"]
    hedef = int(zaman * meta["fps"])
    kare = None
    try:
        for i, ham in enumerate(okuyucu):
            if i == hedef:
                kare = np.frombuffer(ham, np.uint8).reshape(h, w, 3)
                break
    finally:
        okuyucu.close()
    return None if kare is None else cv2.cvtColor(kare, cv2.COLOR_RGB2BGR)


def yaz(ad: str, goruntu: np.ndarray) -> None:
    HEDEF.joinpath(ad).write_bytes(cv2.imencode(Path(ad).suffix, goruntu)[1].tobytes())


def main(klasor: Path) -> None:
    HEDEF.mkdir(parents=True, exist_ok=True)
    ozet = json.loads((klasor / "ozet.json").read_text(encoding="utf-8"))
    g = pd.read_csv(klasor / "gecisler.csv", encoding="utf-8-sig")
    p = pd.read_csv(klasor / "pencereler.csv", encoding="utf-8-sig")
    iz = pd.read_csv(klasor / "izler.csv", encoding="utf-8-sig")
    ayar = ozet["ayarlar"]

    if (klasor / "kalibrasyon.jpg").exists():
        shutil.copy(klasor / "kalibrasyon.jpg", HEDEF / "kalibrasyon.jpg")
    for ad in ("arka_plan.jpg",):
        for aday in (klasor / ad, KOK / "ciktilar" / "deneme" / ad):
            if aday.exists():
                shutil.copy(aday, HEDEF / ad)
                break
    video = klasor / (ozet.get("isaretli_video") or "")
    if video.is_file():
        for t in (14, 63):
            kare = video_karesi(video, t)
            if kare is not None:
                yaz(f"isaretli_kare_{t}s.jpg", kare)

    # 1) Hız dağılımı
    fig, ax = plt.subplots(figsize=(7, 3.6))
    kutular = np.arange(50, 150, 4)
    for yon in ("gelen", "giden"):
        ax.hist(g[g.yon == yon].hiz.dropna(), bins=kutular, alpha=0.65, color=RENK[yon], label=AD[yon])
    ax.axvline(ayar["hiz_siniri"], color="red", ls="--", lw=1.5, label=f"Hız sınırı {ayar['hiz_siniri']:.0f} km/sa")
    ax.set_xlabel("Araç hızı (km/sa)")
    ax.set_ylabel("Araç sayısı")
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(HEDEF / "hiz_dagilimi.png")
    plt.close(fig)

    # 2) İki bağımsız hız tahmini
    fig, ax = plt.subplots(figsize=(4.6, 4.2))
    q = p.dropna(subset=["hiz_qk", "hiz_olculen"])
    for yon in ("gelen", "giden"):
        s = q[q.yon == yon]
        ax.scatter(s.hiz_olculen, s.hiz_qk, color=RENK[yon], s=45, label=AD[yon], edgecolor="white")
    if len(q):
        lo, hi = q[["hiz_qk", "hiz_olculen"]].min().min() - 5, q[["hiz_qk", "hiz_olculen"]].max().max() + 5
        ax.plot([lo, hi], [lo, hi], color="gray", ls="--", lw=1)
        ax.fill_between([lo, hi], [lo * 0.85, hi * 0.85], [lo * 1.15, hi * 1.15], color="gray", alpha=0.1, label="±%15")
    ax.set_xlabel("Araç izlerinden ölçülen hız (km/sa)")
    ax.set_ylabel("q / k ile hesaplanan hız (km/sa)")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(HEDEF / "hiz_tutarliligi.png")
    plt.close(fig)

    # 3) Kuşbakışı izler
    fig, ax = plt.subplots(figsize=(4.6, 6))
    o = iz.dropna(subset=["hiz"]).sample(min(len(iz.dropna(subset=["hiz"])), 25000), random_state=0)
    sc = ax.scatter(o.x, o.z, c=o.hiz, s=1.2, cmap="turbo", vmin=60, vmax=140)
    fig.colorbar(sc, ax=ax, label="km/sa", shrink=0.8)
    ax.set_xlabel("Yanal konum (m)  ← gelen | giden →")
    ax.set_ylabel("Kameradan uzaklık (m)")
    ax.set_title("Yol düzleminde araç izleri", fontsize=11)
    fig.tight_layout()
    fig.savefig(HEDEF / "kusbakisi_izler.png")
    plt.close(fig)

    # 4) Zaman serisi: akım ve hizmet düzeyi
    fig, axs = plt.subplots(2, 1, figsize=(7, 4.6), sharex=True)
    p["orta"] = (p.baslangic_sn + p.bitis_sn) / 2
    for yon in ("gelen", "giden"):
        s = p[p.yon == yon]
        axs[0].plot(s.orta, s.akim, "o-", color=RENK[yon], label=AD[yon])
        axs[1].plot(s.orta, s.yogunluk, "o-", color=RENK[yon])
    axs[0].set_ylabel("Akım\n(BAE/sa/şerit)")
    axs[1].set_ylabel("Yoğunluk\n(BAE/km/şerit)")
    for harf, esik in HIZMET_DUZEYI_ESIKLERI[:3]:
        axs[1].axhline(esik, color="gray", lw=0.8, ls=":")
        axs[1].text(p.orta.max() + 2, esik, f"LOS {harf}/{chr(ord(harf) + 1)}", fontsize=8, va="center", color="gray")
    axs[1].set_xlabel("Zaman (sn)")
    axs[0].legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(HEDEF / "zaman_serisi.png")
    plt.close(fig)

    # 5) Takip aralığı
    fig, ax = plt.subplots(figsize=(7, 3.4))
    t = g.dropna(subset=["takip_araligi"])
    t = t[t.takip_araligi <= 15]
    for yon in ("gelen", "giden"):
        ax.hist(t[t.yon == yon].takip_araligi, bins=np.arange(0, 15.5, 0.75), alpha=0.65, color=RENK[yon], label=AD[yon])
    ax.axvline(ayar["takip_esigi_sn"], color="red", ls="--", lw=1.5, label="2 saniye kuralı")
    ax.set_xlabel("Aynı şeritte önceki araçla zaman aralığı (sn)")
    ax.set_ylabel("Araç sayısı")
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(HEDEF / "takip_araligi.png")
    plt.close(fig)

    # 6) Şerit kullanımı
    fig, ax = plt.subplots(figsize=(6, 3.2))
    s = g.dropna(subset=["serit"]).groupby(["yon", "serit"]).size().unstack(0).fillna(0)
    x = np.arange(len(s.index))
    for i, yon in enumerate(("gelen", "giden")):
        if yon in s:
            ax.bar(x + (i - 0.5) * 0.38, s[yon], width=0.38, color=RENK[yon], label=AD[yon])
    ax.set_xticks(x, [f"{int(v)}. şerit" for v in s.index])
    ax.set_ylabel("Araç")
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(HEDEF / "serit_kullanimi.png")
    plt.close(fig)

    # 7) Renk örnekleri: her renkten oy payı en yüksek ve en net (büyük) dört otomobil
    if "renk" in g.columns and (klasor / "araclar").exists():
        from akis.renk import RENK_ADI

        renkler = [r for r in g.renk.value_counts().index if r != "belirsiz"][:5]
        fig, eksenler = plt.subplots(len(renkler), 4, figsize=(7.2, 1.55 * len(renkler)))
        for satir, renk in enumerate(renkler):
            aday = g[(g.renk == renk) & (g.sinif == "otomobil")].copy()  # römork/kamyon kasası karışık renkli olabilir
            aday["boyut"] = [(klasor / "araclar" / f"{int(i)}.jpg").stat().st_size
                             if (klasor / "araclar" / f"{int(i)}.jpg").exists() else 0 for i in aday.iz_id]
            aday = aday[aday.boyut > 0].sort_values(["renk_payi", "boyut"], ascending=False).head(4)
            for sutun in range(4):
                ax = eksenler[satir, sutun]
                ax.set_xticks([]), ax.set_yticks([])
                for kenar in ax.spines.values():
                    kenar.set_visible(False)
                if sutun < len(aday):
                    iz = int(aday.iloc[sutun].iz_id)
                    resim = cv2.imdecode(np.fromfile(str(klasor / "araclar" / f"{iz}.jpg"), np.uint8), cv2.IMREAD_COLOR)
                    ax.imshow(cv2.cvtColor(resim, cv2.COLOR_BGR2RGB))
            adet = int((g.renk == renk).sum())
            eksenler[satir, 0].set_ylabel(f"{RENK_ADI[renk]}\n{adet} araç", rotation=0, ha="right", va="center", fontsize=10)
        fig.tight_layout()
        fig.savefig(HEDEF / "renk_ornekleri.png")
        plt.close(fig)
    print("Görseller:", HEDEF)


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else KOK / "ciktilar" / "trafik")
