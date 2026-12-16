"""AKIŞ masaüstü uygulaması: tarayıcı gerektirmeden çalışır.

BASLAT.bat bu dosyayı açar. Pencerede bir video seçilir, "Analizi başlat" ile
analiz edilir; işaretli kareler analiz sırasında pencerede görünür. Bitince sağda
yön bazında sonuçlar, şeritlere göre araç sayıları ve renk dağılımı gösterilir;
özet çıktı klasörüne `sonuc_ozeti.txt` olarak da yazılır.

Bir videonun en fazla ilk 60 saniyesi analiz edilir.

    python uygulama.py
"""

from __future__ import annotations

import json
import os
import queue
import sys
import threading
import traceback
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

from PIL import Image, ImageTk

from akis.ayarlar import CIKTI_KLASORU, EN_AZ_VIDEO_SN, EN_FAZLA_VIDEO_SN, PROJE_KOKU, VARSAYILAN_VIDEO

# Sunumla aynı renkler
KOYU = "#14505C"
PETROL = "#2B8C9E"
TURUNCU = "#F39A1E"
ZEMIN = "#EEF3F5"
KART = "#FFFFFF"
YAZI = "#22343C"
SOLUK = "#5B6B72"
CIZGI = "#D5E0E4"
EKRAN = "#1B2B31"
YAZI_TIPI = "Segoe UI"

RENK_ADI = {"siyah": "Siyah", "gri": "Gri / gümüş", "beyaz": "Beyaz", "kirmizi": "Kırmızı", "mavi": "Mavi",
            "yesil": "Yeşil", "sari": "Sarı", "turuncu": "Turuncu", "kahverengi": "Kahverengi / bej",
            "belirsiz": "Belirsiz"}
RENK_KODU = {"siyah": "#262626", "gri": "#9AA4AA", "beyaz": "#F4F4F4", "kirmizi": "#C0392B", "mavi": "#2E6FB7",
             "yesil": "#3C8D4F", "sari": "#E8C547", "turuncu": "#E67E22", "kahverengi": "#8B5A2B",
             "belirsiz": "#C9D6DB"}
YON_ADI = {"gelen": "Gelen yön", "giden": "Giden yön"}
YON_ACIKLAMA = {"gelen": "kameraya yaklaşan", "giden": "kameradan uzaklaşan"}
YON_RENGI = {"gelen": TURUNCU, "giden": PETROL}


def ozet_metni(ozet: dict) -> str:
    """ozet.json içeriğinden okunur bir sonuç metni üretir (sonuc_ozeti.txt için)."""
    from akis.rapor import otomatik_yorum

    s = [f"Video: {ozet['video']}  ({ozet['sure_sn']:.0f} saniye analiz edildi)",
         f"Toplam araç: {ozet['toplam_arac']}", ""]
    for yon, d in ozet["yonler"].items():
        h = d.get("hiz") or {}
        hiz = f"{h['ortalama']:.0f} km/sa" if h.get("ortalama") is not None else "ölçülemedi"
        s.append(f"{YON_ADI.get(yon, yon)}: {d['arac']} araç, ortalama hız {hiz}, "
                 f"yoğunluk {d['yogunluk']:.1f} BAE/km/şerit, hizmet düzeyi {d['hizmet_duzeyi']}")
        serit = d.get("serit_dagilimi") or {}
        if serit:
            s.append("   Şeritlere göre araç: " + ", ".join(f"{k}. şerit {v}" for k, v in sorted(serit.items())))
    renk = (ozet.get("renkler") or {}).get("toplam") or {}
    if renk:
        s += ["", "Araç renkleri: " + ", ".join(f"{RENK_ADI.get(k, k).lower()} {v}" for k, v in
                                              sorted(renk.items(), key=lambda x: -x[1]))]
    oran = ozet.get("guvenilir_pencere_orani")
    if oran is not None:
        s.append(f"Güven kontrolünden geçen pencereler: %{oran * 100:.0f}")
    s += ["", "Yorum:"] + [f" - {c}" for c in otomatik_yorum(ozet)]
    s += ["", NOT_METNI]
    return "\n".join(s)


NOT_METNI = ("Sonuçlar yapay zekâ tahminidir; resmî ölçüm veya hukuki delil yerine kullanılamaz. "
             "Yorumlar ölçülen sayılardan kurallarla üretilir.")


def video_bilgisi(yol: Path) -> tuple[float, int, int, Image.Image | None]:
    """Videonun süresi, boyutu ve ilk karesi."""
    import cv2

    from akis.analizci import cv2_yolu

    v = cv2.VideoCapture(cv2_yolu(yol))
    ok, kare = v.read() if v.isOpened() else (False, None)
    if not ok or kare is None:
        v.release()
        return 0.0, 0, 0, None
    fps = v.get(cv2.CAP_PROP_FPS)
    fps = fps if fps and fps > 0 else 30.0
    sure = max(v.get(cv2.CAP_PROP_FRAME_COUNT) or 0, 0) / fps
    w, h = int(v.get(cv2.CAP_PROP_FRAME_WIDTH)), int(v.get(cv2.CAP_PROP_FRAME_HEIGHT))
    v.release()
    return sure, w, h, Image.fromarray(cv2.cvtColor(kare, cv2.COLOR_BGR2RGB))


OKUNAMADI = ("Bu dosya video olarak açılamadı. Dosya bozuk ya da desteklenmeyen bir biçimde olabilir.\n"
             "MP4, AVI, MOV veya MKV biçiminde bir video seçin.")


def kisa_yol(yol: Path) -> str:
    """Proje klasöründeki yolları proje köküne göre gösterir."""
    try:
        return str(Path(yol).resolve().relative_to(PROJE_KOKU))
    except ValueError:
        return str(yol)


def video_karesi(yol: Path, oran: float = 0.25) -> Image.Image | None:
    """Videonun belirli bir noktasındaki kare (kayıtlı sonuçta işaretli videodan örnek göstermek için)."""
    import cv2

    from akis.analizci import cv2_yolu

    v = cv2.VideoCapture(cv2_yolu(yol))
    v.set(cv2.CAP_PROP_POS_FRAMES, int((v.get(cv2.CAP_PROP_FRAME_COUNT) or 1) * oran))
    ok, kare = v.read()
    v.release()
    return Image.fromarray(cv2.cvtColor(kare, cv2.COLOR_BGR2RGB)) if ok else None


def ac(yol: Path) -> None:
    if yol.exists():
        os.startfile(str(yol))  # Windows: Gezgin ya da varsayılan video oynatıcısı açılır


class KaydirmaliCerceve(ttk.Frame):
    """Sağdaki sonuç sütunu: içerik uzarsa dikey kaydırılır."""

    def __init__(self, ust, **kw):
        super().__init__(ust, **kw)
        self.tuval = tk.Canvas(self, bg=ZEMIN, highlightthickness=0, width=440)
        cubuk = ttk.Scrollbar(self, orient="vertical", command=self.tuval.yview)
        self.ic = ttk.Frame(self.tuval, style="Zemin.TFrame")
        self.ic.bind("<Configure>", lambda e: self.tuval.configure(scrollregion=self.tuval.bbox("all")))
        self._pencere = self.tuval.create_window((0, 0), window=self.ic, anchor="nw")
        self.tuval.bind("<Configure>", lambda e: self.tuval.itemconfigure(self._pencere, width=e.width))
        self.tuval.configure(yscrollcommand=cubuk.set)
        self.tuval.pack(side="left", fill="both", expand=True)
        cubuk.pack(side="right", fill="y")
        self.tuval.bind_all("<MouseWheel>", self._tekerlek)

    def _tekerlek(self, olay) -> None:
        if str(olay.widget).startswith(str(self)):
            self.tuval.yview_scroll(int(-olay.delta / 120), "units")

    def temizle(self) -> None:
        for c in self.ic.winfo_children():
            c.destroy()
        self.tuval.yview_moveto(0)


class Uygulama:
    def __init__(self, kok: tk.Tk):
        self.kok = kok
        self.video = VARSAYILAN_VIDEO
        self.kuyruk: queue.Queue = queue.Queue()
        self.calisiyor = False
        self.klasor: Path | None = None
        self.isaretli: Path | None = None
        self._foto = None
        self._son_resim: Image.Image | None = None

        kok.title("AKIŞ - Video Tabanlı Otoyol Trafik Analizi")
        kok.geometry("1320x820")
        kok.minsize(1100, 680)
        kok.configure(bg=ZEMIN)
        kok.protocol("WM_DELETE_WINDOW", self.kapat)
        self._stiller()

        # Başlık şeridi
        baslik = tk.Frame(kok, bg=KOYU, height=64)
        baslik.pack(fill="x")
        tk.Label(baslik, text="AKIŞ", bg=TURUNCU, fg="white", font=(YAZI_TIPI, 18, "bold"),
                 padx=18).pack(side="left", fill="y")
        tk.Label(baslik, text="Video Tabanlı Otoyol Trafik Analizi", bg=KOYU, fg="white",
                 font=(YAZI_TIPI, 15, "bold"), padx=16).pack(side="left")

        # Araç çubuğu
        arac = ttk.Frame(kok, style="Kart.TFrame", padding=(16, 12))
        arac.pack(fill="x", padx=14, pady=(14, 0))
        bilgi = ttk.Frame(arac, style="Kart.TFrame")
        bilgi.pack(side="left", fill="x", expand=True)
        self.video_adi = ttk.Label(bilgi, style="KartBaslik.TLabel")
        self.video_adi.pack(anchor="w")
        self.video_ayrinti = ttk.Label(bilgi, style="KartSoluk.TLabel")
        self.video_ayrinti.pack(anchor="w")
        self.kayitli = ttk.Button(arac, text="Kayıtlı sonucu göster", style="Ikincil.TButton",
                                  command=self.kayitli_goster)
        self.kayitli.pack(side="right")
        self.baslat = ttk.Button(arac, text="▶  Analizi başlat", style="Birincil.TButton",
                                 command=self.analizi_baslat)
        self.baslat.pack(side="right", padx=8)
        self.sure_var = tk.StringVar(value="İlk 60 sn")
        self.sure_kutusu = ttk.Combobox(arac, textvariable=self.sure_var, width=10, state="readonly",
                                        values=["İlk 60 sn", "İlk 30 sn", "İlk 15 sn"], font=(YAZI_TIPI, 10))
        self.sure_kutusu.pack(side="right", padx=(4, 8))
        ttk.Label(arac, text="Süre", style="KartSoluk.TLabel").pack(side="right")
        self.secim = ttk.Button(arac, text="Video seç…", style="Ikincil.TButton", command=self.video_sec)
        self.secim.pack(side="right", padx=(0, 16))

        # Gövde: solda görüntü, sağda sonuçlar
        govde = ttk.Frame(kok, style="Zemin.TFrame")
        govde.pack(fill="both", expand=True, padx=14, pady=14)
        self.sag = KaydirmaliCerceve(govde, style="Zemin.TFrame")
        self.sag.pack(side="right", fill="y", padx=(14, 0))
        self.ekran = tk.Label(govde, bg=EKRAN, fg="#8FA7AE", font=(YAZI_TIPI, 12),
                              text="Video seçip \"Analizi başlat\"a basın.\nAnaliz sırasında işaretli görüntü burada akar.")
        self.ekran.pack(side="left", fill="both", expand=True)
        self.ekran.bind("<Configure>", lambda e: self._resmi_yerlestir())

        # Alt durum çubuğu
        alt = ttk.Frame(kok, style="Kart.TFrame", padding=(16, 10))
        alt.pack(fill="x", padx=14, pady=(0, 14))
        self.yuzde = ttk.Label(alt, text="", style="KartBaslik.TLabel", width=6)
        self.yuzde.pack(side="right")
        self.cubuk = ttk.Progressbar(alt, maximum=1000, style="Turuncu.Horizontal.TProgressbar")
        self.cubuk.pack(fill="x", pady=(0, 6))
        self.durum = ttk.Label(alt, text="Hazır.", style="KartSoluk.TLabel")
        self.durum.pack(anchor="w")

        self.bos_sonuc()
        self.video_degisti()
        self.kok.after(100, self.kuyrugu_isle)

    # ---------- görünüm ----------
    def _stiller(self) -> None:
        s = ttk.Style(self.kok)
        s.theme_use("clam")
        s.configure(".", font=(YAZI_TIPI, 10), foreground=YAZI)
        s.configure("Zemin.TFrame", background=ZEMIN)
        s.configure("Kart.TFrame", background=KART)
        s.configure("Kart.TLabel", background=KART, foreground=YAZI)
        s.configure("KartBaslik.TLabel", background=KART, foreground=YAZI, font=(YAZI_TIPI, 12, "bold"))
        s.configure("KartSoluk.TLabel", background=KART, foreground=SOLUK, font=(YAZI_TIPI, 9))
        s.configure("ZeminSoluk.TLabel", background=ZEMIN, foreground=SOLUK, font=(YAZI_TIPI, 9))
        s.configure("TCombobox", fieldbackground=KART, background=KART, arrowcolor=KOYU, bordercolor=PETROL,
                    padding=(6, 5))
        s.map("TCombobox", fieldbackground=[("readonly", KART), ("disabled", "#F1F4F5")],
              selectbackground=[("readonly", KART)], selectforeground=[("readonly", YAZI)])
        s.configure("Bolum.TLabel", background=ZEMIN, foreground=KOYU, font=(YAZI_TIPI, 11, "bold"))
        s.configure("Birincil.TButton", background=TURUNCU, foreground="white", borderwidth=0,
                    font=(YAZI_TIPI, 10, "bold"), padding=(16, 8))
        s.map("Birincil.TButton", background=[("disabled", "#E9C99B"), ("active", "#DB8711")],
              foreground=[("disabled", "#FFF7EC")])
        s.configure("Ikincil.TButton", background=KART, foreground=KOYU, bordercolor=PETROL,
                    lightcolor=KART, darkcolor=KART, borderwidth=1, font=(YAZI_TIPI, 10), padding=(14, 7))
        s.map("Ikincil.TButton", background=[("active", "#E3F1F7")], foreground=[("disabled", "#9BB3B9")],
              bordercolor=[("disabled", CIZGI)])
        s.configure("Kucuk.TButton", background=KART, foreground=KOYU, bordercolor=PETROL, lightcolor=KART,
                    darkcolor=KART, borderwidth=1, font=(YAZI_TIPI, 9), padding=(8, 2))
        s.map("Kucuk.TButton", background=[("active", "#E3F1F7")])
        s.configure("Turuncu.Horizontal.TProgressbar", troughcolor="#E6ECEE", background=TURUNCU,
                    bordercolor="#E6ECEE", lightcolor=TURUNCU, darkcolor=TURUNCU, thickness=10)

    def _kart(self, ust, dolgu=(14, 12)) -> ttk.Frame:
        k = ttk.Frame(ust, style="Kart.TFrame", padding=dolgu)
        k.pack(fill="x", pady=(0, 10))
        return k

    def bos_sonuc(self) -> None:
        self.sag.temizle()
        ttk.Label(self.sag.ic, text="SONUÇLAR", style="Bolum.TLabel").pack(anchor="w", pady=(0, 6))
        k = self._kart(self.sag.ic)
        ttk.Label(k, text="Henüz sonuç yok", style="KartBaslik.TLabel").pack(anchor="w")
        ttk.Label(k, style="Kart.TLabel", wraplength=380, justify="left",
                  text="Analiz bitince burada yön bazında araç sayısı, ortalama hız, yoğunluk, "
                       "hizmet düzeyi, şeritlere göre araç sayıları ve araç renkleri görünür.\n\n"
                       "Bir videonun en fazla ilk 60 saniyesi analiz edilir. 60 saniyelik ana video "
                       "yalnızca işlemciyle yaklaşık 5 dakikada biter.").pack(anchor="w", pady=(4, 0))

    def _resmi_yerlestir(self) -> None:
        if self._son_resim is None:
            return
        w, h = max(self.ekran.winfo_width() - 8, 320), max(self.ekran.winfo_height() - 8, 180)
        r = self._son_resim.copy()
        r.thumbnail((w, h), Image.BILINEAR)
        self._foto = ImageTk.PhotoImage(r)
        self.ekran.config(image=self._foto, text="")

    def kare_goster(self, resim: Image.Image) -> None:
        self._son_resim = resim
        self._resmi_yerlestir()

    # ---------- sonuç ekranı ----------
    def sonucu_goster(self, klasor: Path, ozet: dict, isaretli: Path | None) -> None:
        (Path(klasor) / "sonuc_ozeti.txt").write_text(ozet_metni(ozet) + "\n", encoding="utf-8-sig")
        self.klasor, self.isaretli = Path(klasor), (Path(isaretli) if isaretli else None)

        self.sag.temizle()
        ic = self.sag.ic
        ttk.Label(ic, text="SONUÇLAR", style="Bolum.TLabel").pack(anchor="w", pady=(0, 6))

        # Üstte dört büyük sayı
        yonler = ozet.get("yonler", {})
        hizlar = [(d["hiz"]["ortalama"], d["hiz"].get("olcum") or d["arac"]) for d in yonler.values()
                  if (d.get("hiz") or {}).get("ortalama") is not None]
        ort_hiz = sum(h * n for h, n in hizlar) / max(sum(n for _, n in hizlar), 1) if hizlar else None
        kutular = tk.Frame(ic, bg=ZEMIN)
        kutular.pack(fill="x", pady=(0, 10))
        degerler = [("Toplam araç", f"{ozet['toplam_arac']}", KOYU),
                    ("Gelen", f"{yonler.get('gelen', {}).get('arac', 0)}", TURUNCU),
                    ("Giden", f"{yonler.get('giden', {}).get('arac', 0)}", PETROL),
                    ("Ort. hız", f"{ort_hiz:.0f}" if ort_hiz else "-", "#4F93B3")]
        for i, (ad, deger, renk) in enumerate(degerler):
            kutu = tk.Frame(kutular, bg=renk, padx=6, pady=8)
            kutu.grid(row=0, column=i, sticky="nsew", padx=(0 if i == 0 else 6, 0))
            kutular.columnconfigure(i, weight=1, uniform="k")
            tk.Label(kutu, text=deger, bg=renk, fg="white", font=(YAZI_TIPI, 20, "bold")).pack()
            tk.Label(kutu, text=ad + (" (km/sa)" if ad == "Ort. hız" else ""), bg=renk, fg="white",
                     font=(YAZI_TIPI, 8)).pack()
        ttk.Label(ic, text=f"{ozet['video']} · {ozet['sure_sn']:.0f} sn analiz edildi · "
                           f"işlem hızı {ozet.get('islem_hizi_fps', '-')} kare/sn",
                  style="ZeminSoluk.TLabel", wraplength=400).pack(anchor="w", pady=(0, 10))

        # Yön kartları
        for yon, d in yonler.items():
            k = self._kart(ic)
            ust = ttk.Frame(k, style="Kart.TFrame")
            ust.pack(fill="x")
            tk.Label(ust, text="  ", bg=YON_RENGI.get(yon, KOYU)).pack(side="left", padx=(0, 8))
            ttk.Label(ust, text=YON_ADI.get(yon, yon), style="KartBaslik.TLabel").pack(side="left")
            ttk.Label(ust, text=YON_ACIKLAMA.get(yon, ""), style="KartSoluk.TLabel").pack(side="left", padx=6)
            hd = d.get("hizmet_duzeyi", "-")
            tk.Label(ust, text=f" Hizmet düzeyi {hd} ", bg="#E3F1F7", fg=KOYU,
                     font=(YAZI_TIPI, 9, "bold")).pack(side="right")
            h = d.get("hiz") or {}
            satir = ttk.Frame(k, style="Kart.TFrame")
            satir.pack(fill="x", pady=(8, 6))
            for j, (ad, deger) in enumerate([
                    ("araç", f"{d['arac']}"),
                    ("ortalama hız", f"{h['ortalama']:.0f} km/sa" if h.get("ortalama") is not None else "-"),
                    ("yoğunluk (BAE/km/şerit)", f"{d['yogunluk']:.1f}"),
                    ("akım (BAE/sa/şerit)", f"{d.get('akim', 0):.0f}")]):
                hucre = ttk.Frame(satir, style="Kart.TFrame")
                hucre.grid(row=j // 2, column=j % 2, sticky="w", pady=(0, 6))
                satir.columnconfigure(j % 2, weight=1, uniform="h")
                ttk.Label(hucre, text=deger, style="KartBaslik.TLabel").pack(anchor="w")
                ttk.Label(hucre, text=ad, style="KartSoluk.TLabel").pack(anchor="w")
            serit = {int(a): b for a, b in (d.get("serit_dagilimi") or {}).items()}
            if serit:
                ttk.Label(k, text="Şeritlere göre araç sayısı (refüjden sayılarak)",
                          style="KartSoluk.TLabel").pack(anchor="w", pady=(4, 2))
                self._serit_cubuklari(k, serit, YON_RENGI.get(yon, KOYU))

        self._inceleme_karti(ic, Path(klasor))

        # Renkler
        renk = (ozet.get("renkler") or {}).get("toplam") or {}
        if renk:
            k = self._kart(ic)
            ttk.Label(k, text="Araç renkleri", style="KartBaslik.TLabel").pack(anchor="w", pady=(0, 6))
            self._renk_cubugu(k, renk)

        # Yorum
        from akis.rapor import otomatik_yorum
        k = self._kart(ic)
        ttk.Label(k, text="Otomatik yorum", style="KartBaslik.TLabel").pack(anchor="w", pady=(0, 4))
        for cumle in otomatik_yorum(ozet)[1:]:
            ttk.Label(k, text="•  " + cumle, style="Kart.TLabel", wraplength=380,
                      justify="left").pack(anchor="w", pady=1)
        ttk.Label(k, text=NOT_METNI, style="KartSoluk.TLabel", wraplength=380,
                  justify="left").pack(anchor="w", pady=(8, 0))

        # Çıktı düğmeleri
        dugmeler = ttk.Frame(ic, style="Zemin.TFrame")
        dugmeler.pack(fill="x", pady=(0, 4))
        b1 = ttk.Button(dugmeler, text="İşaretli videoyu aç", style="Birincil.TButton",
                        command=lambda: self.isaretli and ac(self.isaretli))
        b1.pack(side="left", fill="x", expand=True)
        if not self.isaretli:
            b1.state(["disabled"])
        ttk.Button(dugmeler, text="Sonuç klasörünü aç", style="Ikincil.TButton",
                   command=lambda: self.klasor and ac(self.klasor)).pack(side="left", fill="x", expand=True, padx=(8, 0))

    def _inceleme_karti(self, ust, klasor: Path) -> None:
        """İnsan incelemesi: güven kontrolünden geçemeyen pencereler onaya sunulur.

        Kararlar sonuç klasöründe inceleme.csv dosyasına yazılır; reddedilen pencereler
        raporlarda kullanılmaz.
        """
        import pandas as pd

        yol = klasor / "pencereler.csv"
        if not yol.exists():
            return
        pencereler = pd.read_csv(yol, encoding="utf-8-sig")
        supheli = pencereler[~pencereler.guvenilir.astype(bool)]
        k = self._kart(ust)
        ttk.Label(k, text=f"İnsan incelemesi ({len(supheli)} pencere)", style="KartBaslik.TLabel").pack(anchor="w")
        if supheli.empty:
            ttk.Label(k, text="Bütün 15 saniyelik pencereler otomatik güven kontrolünden geçti.",
                      style="Kart.TLabel", wraplength=380).pack(anchor="w", pady=(4, 0))
            return
        ttk.Label(k, text="Bu pencereler güven kontrolünden geçemedi. Onaylanmayanlar raporda kullanılmaz.",
                  style="KartSoluk.TLabel", wraplength=380, justify="left").pack(anchor="w", pady=(2, 6))
        karar_yolu = klasor / "inceleme.csv"
        kararlar: dict[tuple[str, float], str] = {}
        if karar_yolu.exists():
            onceki = pd.read_csv(karar_yolu, encoding="utf-8-sig")
            kararlar = {(y, float(b)): kr for y, b, kr in zip(onceki.yon, onceki.baslangic_sn, onceki.karar)}

        def kaydet() -> None:
            from datetime import datetime

            tablo = supheli[["yon", "baslangic_sn", "bitis_sn", "arac", "hiz_qk", "hiz_olculen", "uyarilar"]].copy()
            tablo["karar"] = [kararlar.get((y, float(b)), "Bekliyor") for y, b in zip(tablo.yon, tablo.baslangic_sn)]
            tablo["tarih"] = datetime.now().isoformat(timespec="seconds")
            tablo.to_csv(karar_yolu, index=False, encoding="utf-8-sig")

        for _, w in supheli.iterrows():
            anahtar = (w.yon, float(w.baslangic_sn))
            satir = ttk.Frame(k, style="Kart.TFrame")
            satir.pack(fill="x", pady=(4, 0))
            hiz = (f"q/k {w.hiz_qk:.0f}, ölçülen {w.hiz_olculen:.0f} km/sa"
                   if pd.notna(w.hiz_qk) and pd.notna(w.hiz_olculen) else "hız ölçülemedi")
            ttk.Label(satir, text=f"{YON_ADI.get(w.yon, w.yon)} · {w.baslangic_sn:.0f}–{w.bitis_sn:.0f} sn · "
                                  f"{int(w.arac)} araç · {hiz}", style="Kart.TLabel", wraplength=380,
                      justify="left").pack(anchor="w")
            ttk.Label(satir, text=str(w.uyarilar), style="KartSoluk.TLabel", wraplength=380,
                      justify="left").pack(anchor="w")
            dugmeler = ttk.Frame(satir, style="Kart.TFrame")
            dugmeler.pack(anchor="w", pady=(2, 0))
            durum = ttk.Label(dugmeler, text=kararlar.get(anahtar, "Bekliyor"), style="KartSoluk.TLabel", width=12)

            def karar_ver(karar: str, anahtar=anahtar, durum=durum) -> None:
                kararlar[anahtar] = karar
                durum.config(text=karar)
                kaydet()

            ttk.Button(dugmeler, text="Onayla", style="Kucuk.TButton",
                       command=lambda f=karar_ver: f("Onaylandı")).pack(side="left")
            ttk.Button(dugmeler, text="Reddet", style="Kucuk.TButton",
                       command=lambda f=karar_ver: f("Reddedildi")).pack(side="left", padx=6)
            durum.pack(side="left", padx=4)

    def _serit_cubuklari(self, ust, serit: dict[int, int], renk: str) -> None:
        en, satir_y = 380, 20
        tuval = tk.Canvas(ust, width=en, height=satir_y * len(serit) + 2, bg=KART, highlightthickness=0)
        tuval.pack(anchor="w")
        enbuyuk = max(serit.values()) or 1
        for i, (no, sayi) in enumerate(sorted(serit.items())):
            y = i * satir_y + 2
            tuval.create_text(0, y + 8, text=f"{no}. şerit", anchor="w", fill=SOLUK, font=(YAZI_TIPI, 9))
            uzunluk = int((en - 110) * sayi / enbuyuk)
            tuval.create_rectangle(62, y + 2, 62 + max(uzunluk, 2), y + 15, fill=renk, outline="")
            tuval.create_text(68 + uzunluk, y + 8, text=str(sayi), anchor="w", fill=YAZI,
                              font=(YAZI_TIPI, 9, "bold"))

    def _renk_cubugu(self, ust, renk: dict[str, int]) -> None:
        sirali = sorted(renk.items(), key=lambda x: (x[0] == "belirsiz", -x[1]))
        toplam = sum(renk.values()) or 1
        en = 380
        tuval = tk.Canvas(ust, width=en, height=22, bg=KART, highlightthickness=0)
        tuval.pack(anchor="w")
        x = 0
        for ad, sayi in sirali:
            w = en * sayi / toplam
            tuval.create_rectangle(x, 2, x + w, 20, fill=RENK_KODU.get(ad, "#999999"), outline="#B8C4C8")
            x += w
        lejant = ttk.Frame(ust, style="Kart.TFrame")
        lejant.pack(fill="x", pady=(6, 0))
        for i, (ad, sayi) in enumerate(sirali):
            h = ttk.Frame(lejant, style="Kart.TFrame")
            h.grid(row=i // 2, column=i % 2, sticky="w", padx=(0, 18), pady=1)
            tk.Label(h, text="   ", bg=RENK_KODU.get(ad, "#999999"), relief="solid", bd=1).pack(side="left")
            ttk.Label(h, text=f"  {RENK_ADI.get(ad, ad)}: {sayi}  (%{100 * sayi / toplam:.0f})",
                      style="Kart.TLabel").pack(side="left")

    # ---------- kullanıcı eylemleri ----------
    def video_degisti(self) -> None:
        self.video_adi.config(text=self.video.name)
        try:
            sure, w, h, ilk = video_bilgisi(self.video)
        except Exception:
            sure, w, h, ilk = 0, 0, 0, None
        ek = (f" · yalnızca ilk {EN_FAZLA_VIDEO_SN:.0f} sn analiz edilir" if sure > EN_FAZLA_VIDEO_SN + 0.5 else "")
        self.video_ayrinti.config(text=f"{sure:.0f} sn · {w}×{h}{ek}" if ilk is not None
                                  else "Bu dosya video olarak açılamadı")
        if ilk is not None and not self.calisiyor:
            self.kare_goster(ilk)

    def video_sec(self) -> None:
        yol = filedialog.askopenfilename(
            title="Analiz edilecek videoyu seçin", initialdir=str(self.video.parent),
            filetypes=[("Video dosyaları", "*.mp4 *.avi *.mov *.mkv *.m4v"), ("Tüm dosyalar", "*.*")])
        if yol:
            self.video = Path(yol)
            self.video_degisti()
            self.bos_sonuc()
            self.durum.config(text="Video seçildi. \"Analizi başlat\"a basın.")

    def kayitli_goster(self) -> None:
        klasor = CIKTI_KLASORU / self.video.stem
        ozet_yolu = klasor / "ozet.json"
        if not ozet_yolu.exists():
            messagebox.showinfo("AKIŞ", f"{self.video.name} için kayıtlı sonuç yok. Önce analizi başlatın.")
            return
        ozet = json.loads(ozet_yolu.read_text(encoding="utf-8"))
        isaretli = klasor / (ozet.get("isaretli_video") or "isaretli_video.mp4")
        self.sonucu_goster(klasor, ozet, isaretli if isaretli.exists() else None)
        ornek = video_karesi(isaretli) if isaretli.exists() else None
        kalib = klasor / "kalibrasyon.jpg"
        if ornek is None and kalib.exists():
            ornek = Image.open(kalib)
        if ornek is not None:
            self.kare_goster(ornek)
        self.durum.config(text=f"Kayıtlı sonuç gösteriliyor: {kisa_yol(klasor)}")

    def analizi_baslat(self) -> None:
        if not self.video.exists():
            messagebox.showerror("AKIŞ", f"Video bulunamadı:\n{self.video}")
            return
        try:
            uzunluk, _, _, ilk = video_bilgisi(self.video)
        except Exception:
            uzunluk, ilk = 0.0, None
        if ilk is None:
            messagebox.showerror("AKIŞ", OKUNAMADI)
            return
        if 0 < uzunluk < EN_AZ_VIDEO_SN:
            messagebox.showerror("AKIŞ", f"Video çok kısa ({uzunluk:.0f} sn). Ölçüm için en az "
                                         f"{EN_AZ_VIDEO_SN:.0f} saniyelik video gerekir.")
            return
        sure = float(self.sure_var.get().split()[1])
        self.calisiyor = True
        for b in (self.secim, self.baslat, self.kayitli):
            b.state(["disabled"])
        self.sure_kutusu.config(state="disabled")
        self.sag.temizle()
        ttk.Label(self.sag.ic, text="SONUÇLAR", style="Bolum.TLabel").pack(anchor="w", pady=(0, 6))
        k = self._kart(self.sag.ic)
        ttk.Label(k, text="Analiz sürüyor…", style="KartBaslik.TLabel").pack(anchor="w")
        ttk.Label(k, style="Kart.TLabel", wraplength=380, justify="left",
                  text="Önce kalibrasyon (şeritler, ölçek) videodan otomatik bulunur, ardından her kare "
                       "işlenir. Sonuçlar analiz bitince burada görünür.").pack(anchor="w", pady=(4, 0))
        self.cubuk["value"] = 0
        threading.Thread(target=self._analiz, args=(self.video, sure), daemon=True).start()

    def _analiz(self, video: Path, sure: float) -> None:
        try:
            self.kuyruk.put(("durum", 0.0, "Model yükleniyor…"))
            from akis.analizci import VideoAnalizci

            sonuc = VideoAnalizci().calistir(
                video,
                ilerleme=lambda oran, mesaj: self.kuyruk.put(("durum", oran, mesaj)),
                onizleme=lambda rgb: self.kuyruk.put(("kare", rgb)),
                onizleme_araligi=5, en_fazla_sn=sure)
            self.kuyruk.put(("bitti", sonuc))
        except Exception:
            self.kuyruk.put(("hata", traceback.format_exc()))

    # ---------- arayüzü güncelleme (yalnızca ana iş parçacığında) ----------
    def kuyrugu_isle(self) -> None:
        son_kare = None
        try:
            while True:
                olay = self.kuyruk.get_nowait()
                if olay[0] == "durum":
                    self.cubuk["value"] = olay[1] * 1000
                    self.yuzde.config(text=f"%{olay[1] * 100:.0f}")
                    self.durum.config(text=olay[2])
                elif olay[0] == "kare":
                    son_kare = olay[1]
                elif olay[0] == "bitti":
                    s = olay[1]
                    self.sonucu_goster(s.klasor, s.ozet, s.video_yolu)
                    self.durum.config(text=f"Analiz tamamlandı. Çıktılar: {kisa_yol(s.klasor)}")
                    self._bitti()
                elif olay[0] == "hata":
                    self.sag.temizle()
                    k = self._kart(self.sag.ic)
                    ttk.Label(k, text="Analiz tamamlanamadı", style="KartBaslik.TLabel").pack(anchor="w")
                    son = olay[1].strip().splitlines()[-1] if olay[1].strip() else ""
                    tur, _, metin = son.partition(": ")
                    if metin and tur.replace(".", "").isidentifier():
                        son = metin
                    ttk.Label(k, text=son[-400:] + "\n\nBaşka bir video seçip yeniden deneyebilirsiniz.",
                              style="Kart.TLabel", wraplength=380, justify="left").pack(anchor="w", pady=(4, 0))
                    self.durum.config(text="Analiz tamamlanamadı.")
                    self._bitti()
        except queue.Empty:
            pass
        if son_kare is not None:
            self.kare_goster(Image.fromarray(son_kare))
        self.kok.after(100, self.kuyrugu_isle)

    def _bitti(self) -> None:
        self.calisiyor = False
        for b in (self.secim, self.baslat, self.kayitli):
            b.state(["!disabled"])
        self.sure_kutusu.config(state="readonly")

    def kapat(self) -> None:
        if self.calisiyor and not messagebox.askyesno("AKIŞ", "Analiz sürüyor. Kapatılsın mı?"):
            return
        self.kok.destroy()
        os._exit(0)  # arka plandaki analiz iş parçacığını da sonlandır


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if sys.platform == "win32":
        try:  # yüksek çözünürlüklü ekranlarda bulanık yazıyı önler
            import ctypes
            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except Exception:
            pass
    kok = tk.Tk()
    Uygulama(kok)
    kok.mainloop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
