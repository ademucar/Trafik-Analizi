"""AKIŞ Streamlit paneli.

Çalıştırma:  streamlit run panel.py
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from akis.ayarlar import CIKTI_KLASORU, PROJE_KOKU, VARSAYILAN_VIDEO, YON_ADI, AnalizAyarlari
from akis.trafik_modeli import HIZMET_DUZEYI_ACIKLAMA, HIZMET_DUZEYI_ESIKLERI, hata_olculeri
from akis.rapor import otomatik_yorum
from akis.renk import RENK_ADI, RENK_BGR, RENKLER

VERI = PROJE_KOKU / "veri"
DEGERLENDIRME = PROJE_KOKU / "degerlendirme"
YON_RENK = alt.Scale(domain=["gelen", "giden"], range=["#f59e0b", "#06b6d4"])
LOS_RENK = {"A": "#16a34a", "B": "#65a30d", "C": "#ca8a04", "D": "#ea580c", "E": "#dc2626", "F": "#7f1d1d"}

st.set_page_config(page_title="AKIŞ · Trafik Analizi", page_icon="🚦", layout="wide")


# ------------------------------------------------------------------ veri yükleme
@st.cache_data(show_spinner=False)
def sonuc_oku(klasor: str, _damga: float) -> dict:
    k = Path(klasor)

    def oku(ad):
        yol = k / ad
        return pd.read_csv(yol, encoding="utf-8-sig") if yol.exists() else pd.DataFrame()

    return {
        "ozet": json.loads((k / "ozet.json").read_text(encoding="utf-8")),
        "gecisler": oku("gecisler.csv"),
        "kareler": oku("kareler.csv"),
        "pencereler": oku("pencereler.csv"),
        "anomaliler": oku("anomaliler.csv"),
        "izler": oku("izler.csv"),
    }


def kayitli_analizler() -> list[Path]:
    if not CIKTI_KLASORU.exists():
        return []
    return sorted((p for p in CIKTI_KLASORU.iterdir() if (p / "ozet.json").exists()),
                  key=lambda p: (p / "ozet.json").stat().st_mtime, reverse=True)


# ------------------------------------------------------------------ kenar çubuğu
with st.sidebar:
    st.title("🚦 AKIŞ")
    st.caption("Yapay zekâ destekli otoyol trafik akışı ve hizmet düzeyi analizi")

    st.subheader("1 · Yeni analiz")
    videolar = sorted(VERI.glob("*.mp4")) + sorted((PROJE_KOKU / "videolar").glob("*.mp4"))
    secili_video = st.selectbox("Video", videolar, format_func=lambda p: p.name) if videolar else None
    yuklenen = st.file_uploader("…veya video yükle", type=["mp4", "avi", "mov"])
    with st.expander("Analiz ayarları"):
        otomatik = st.checkbox("Sayım çizgisi ve ölçüm bölgesi otomatik", True,
                               help="Kalibrasyon araçların güvenilir görüldüğü uzaklıkları videodan bulur.")
        sayim_m = st.slider("Sayım çizgisi uzaklığı (m)", 15, 150, 30, disabled=otomatik)
        bolge = st.slider("Yoğunluk bölgesi (m)", 12, 250, (20, 60), disabled=otomatik)
        pencere = st.select_slider("Özet penceresi (sn)", [10, 15, 20, 30, 60], value=15)
        hiz_siniri = st.number_input("Hız sınırı (km/sa)", 50, 150, 113)
        takip = st.number_input("Güvenli takip aralığı (sn)", 1.0, 4.0, 2.0, 0.5)
        sure = st.number_input("Analiz edilecek süre (sn, en fazla 60; 0 = ilk 60 sn)", 0, 60, 0)
        model_secenek = ["modeller/yolov8n.pt"] + [
            str(p.relative_to(PROJE_KOKU)).replace("\\", "/") for p in (PROJE_KOKU / "modeller").glob("*_openvino_model")
        ]
        model = st.selectbox("Model", model_secenek)
    baslat = st.button("▶ Analizi başlat", type="primary", width="stretch",
                       disabled=secili_video is None and yuklenen is None)

    st.subheader("2 · Kayıtlı analizler")
    kayitlar = kayitli_analizler()
    # İlk açılışta ana videonun sonucu gösterilir; liste en yeni analizden eskiye sıralıdır
    ana = next((i for i, k in enumerate(kayitlar) if k.name == Path(VARSAYILAN_VIDEO).stem), 0)
    secili_kayit = st.selectbox("Sonuç", kayitlar, index=ana, format_func=lambda p: p.name) if kayitlar else None

    st.divider()
    st.caption(
        "**Etik ve KVKK:** Sistem plaka/yüz tanımaz, kimlik saklamaz; işaretli videoda yakın araçların "
        "plaka bölgesi bulanıklaştırılır. Tüm sayısal çıktılar yapay zekâ tahminidir, resmî ölçüm veya "
        "hukuki delil değildir. Güven kontrolünden geçmeyen ölçümler insan incelemesine sunulur."
    )

# ------------------------------------------------------------------ analiz çalıştırma
if baslat:
    from akis.analizci import VideoAnalizci  # ultralytics yalnızca burada yüklenir

    if yuklenen is not None:
        hedef = VERI / "yuklenen" / yuklenen.name
        hedef.parent.mkdir(parents=True, exist_ok=True)
        hedef.write_bytes(yuklenen.getbuffer())
        video = hedef
    else:
        video = secili_video
    ay = AnalizAyarlari(model_yolu=str(PROJE_KOKU / model), sayim_mesafesi=sayim_m, bolge_yakin=bolge[0],
                        bolge_uzak=bolge[1], pencere_sn=pencere, hiz_siniri=hiz_siniri, takip_esigi_sn=takip,
                        olcum_otomatik=otomatik)
    st.subheader(f"Analiz: {video.name}")
    cubuk = st.progress(0.0, text="Model yükleniyor…")
    onizleme_alani = st.empty()
    try:
        sonuc = VideoAnalizci(ay).calistir(
            video,
            ilerleme=lambda o, m: cubuk.progress(o, text=m),
            onizleme=lambda img: onizleme_alani.image(img, caption="Canlı önizleme", width="stretch"),
            en_fazla_sn=sure or None,
        )
    except Exception as hata:
        st.error(f"Analiz başarısız: {hata}")
        st.stop()
    onizleme_alani.empty()
    st.success(f"Analiz tamamlandı → {sonuc.klasor.name}")
    secili_kayit = sonuc.klasor
    st.cache_data.clear()

if secili_kayit is None:
    st.info("Başlamak için soldan bir video seçip **Analizi başlat**'a basın.")
    st.stop()

veri = sonuc_oku(str(secili_kayit), (secili_kayit / "ozet.json").stat().st_mtime)
ozet, gecisler, kareler, pencereler, anomaliler, izler = (
    veri["ozet"], veri["gecisler"], veri["kareler"], veri["pencereler"], veri["anomaliler"], veri["izler"]
)
ayar = ozet["ayarlar"]

st.title(f"Analiz sonuçları · {ozet['video']}")
st.caption(
    f"{ozet['sure_sn']:.0f} sn video · {ozet['islenen_kare']} kare · işlem hızı {ozet['islem_hizi_fps']} kare/sn · "
    f"görüntü sabitleme başarısı %{(ozet.get('hizalama_basarisi') or 0) * 100:.0f} · "
    f"güvenilir pencere %{(ozet.get('guvenilir_pencere_orani') or 0) * 100:.0f}"
)

sekmeler = st.tabs(["📊 Özet", "📈 Zaman serisi", "🏎️ Hız ve güvenlik", "🧮 Akım modeli",
                    "🗺️ Kuşbakışı", "🧑‍⚖️ İnsan incelemesi", "✅ Doğrulama", "📐 Kalibrasyon", "🔎 Araç arama"])

# ================================================================== 1. ÖZET
with sekmeler[0]:
    for yon, d in ozet["yonler"].items():
        st.markdown(f"#### {YON_ADI[yon]}")
        c = st.columns(6)
        c[0].metric("Araç", d["arac"])
        c[1].metric("Akım", f"{d['akim']:.0f}", help="BAE/sa/şerit")
        c[2].metric("Yoğunluk", f"{d['yogunluk']:.1f}", help="BAE/km/şerit")
        c[3].metric("Hız (km/sa)", f"{d['hiz']['ortalama'] or 0:.0f}",
                    help=f"Araç bazında ölçülen ortalama. q/k ile: {d['hiz_qk'] or 0:.0f} km/sa")
        c[4].metric("LOS", d["hizmet_duzeyi"], help="Hizmet düzeyi: " + HIZMET_DUZEYI_ACIKLAMA[d["hizmet_duzeyi"]])
        c[5].metric("v/c", f"{d['v_c']:.2f}", help="Hacim / kapasite")

    sol, sag = st.columns([3, 2])
    with sol:
        video_yolu = secili_kayit / (ozet.get("isaretli_video") or "")
        if ozet.get("isaretli_video") and video_yolu.exists():
            st.video(str(video_yolu))
        else:
            st.info("Bu analiz için işaretli video yok.")
    with sag:
        st.markdown("##### Otomatik yorum")
        st.caption("Kural tabanlı üretilmiştir; her cümle ölçülen bir değere dayanır.")
        for cumle in otomatik_yorum(ozet):
            st.markdown(f"- {cumle}")

    st.markdown("##### Araç sınıfları")
    sinif_df = pd.DataFrame([{"yon": y, "sinif": s, "adet": n} for y, d in ozet["yonler"].items()
                             for s, n in d["siniflar"].items() if n])
    if not sinif_df.empty:
        st.altair_chart(alt.Chart(sinif_df).mark_bar().encode(
            x=alt.X("adet:Q", title="Araç"), y=alt.Y("sinif:N", title=None),
            color=alt.Color("yon:N", scale=YON_RENK, title="Yön"), yOffset="yon:N",
        ).properties(height=160), width="stretch")

# ================================================================== 2. ZAMAN SERİSİ
with sekmeler[1]:
    if pencereler.empty:
        st.info("Pencere verisi yok.")
    else:
        p = pencereler.copy()
        p["orta_sn"] = (p.baslangic_sn + p.bitis_sn) / 2
        for alan, baslik in (("akim", "Akım (BAE/sa/şerit)"), ("yogunluk", "Yoğunluk (BAE/km/şerit)")):
            st.altair_chart(alt.Chart(p).mark_line(point=True).encode(
                x=alt.X("orta_sn:Q", title="Zaman (sn)"), y=alt.Y(f"{alan}:Q", title=baslik),
                color=alt.Color("yon:N", scale=YON_RENK, title="Yön"), tooltip=list(p.columns[:12]),
            ).properties(height=220), width="stretch")
        hiz_uzun = p.melt(id_vars=["orta_sn", "yon"], value_vars=["hiz_qk", "hiz_olculen"],
                          var_name="yontem", value_name="hiz").dropna()
        hiz_uzun["yontem"] = hiz_uzun.yontem.map({"hiz_qk": "q / k (Edie)", "hiz_olculen": "araç bazında ölçülen"})
        st.markdown("**Hız: iki bağımsız tahmin** – birbirini doğrulaması beklenir")
        st.altair_chart(alt.Chart(hiz_uzun).mark_line(point=True).encode(
            x=alt.X("orta_sn:Q", title="Zaman (sn)"), y=alt.Y("hiz:Q", title="km/sa", scale=alt.Scale(zero=False)),
            color=alt.Color("yon:N", scale=YON_RENK), strokeDash=alt.StrokeDash("yontem:N", title="Yöntem"),
        ).properties(height=240), width="stretch")
        st.markdown("**Pencere tablosu**")
        st.dataframe(p.drop(columns=["orta_sn"]).style.map(
            lambda v: f"background-color: {LOS_RENK.get(v, '')}; color: white" if v in LOS_RENK else "",
            subset=["hizmet_duzeyi"]), width="stretch", hide_index=True)

# ================================================================== 3. HIZ VE GÜVENLİK
with sekmeler[2]:
    g = gecisler.dropna(subset=["hiz"])
    sol, sag = st.columns(2)
    with sol:
        st.markdown("##### Hız dağılımı")
        if not g.empty:
            hist = alt.Chart(g).mark_bar(opacity=0.75).encode(
                x=alt.X("hiz:Q", bin=alt.Bin(step=5), title="km/sa"), y=alt.Y("count():Q", stack=None, title="Araç"),
                color=alt.Color("yon:N", scale=YON_RENK, title="Yön"))
            sinir = alt.Chart(pd.DataFrame({"x": [ayar["hiz_siniri"]]})).mark_rule(color="red", strokeDash=[6, 3]).encode(x="x:Q")
            st.altair_chart((hist + sinir).properties(height=260), width="stretch")
        tablo = pd.DataFrame({YON_ADI[y]: d["hiz"] for y, d in ozet["yonler"].items()}).T
        st.dataframe(tablo.rename(columns={"ihlal_orani": "sınır aşımı oranı"}), width="stretch")
    with sag:
        st.markdown("##### Takip aralığı (aynı şeritte ardışık araçlar)")
        t = gecisler.dropna(subset=["takip_araligi"])
        t = t[t.takip_araligi <= 15]
        if not t.empty:
            hist = alt.Chart(t).mark_bar(opacity=0.75).encode(
                x=alt.X("takip_araligi:Q", bin=alt.Bin(step=0.5), title="sn"), y=alt.Y("count():Q", stack=None, title="Araç"),
                color=alt.Color("yon:N", scale=YON_RENK))
            esik = alt.Chart(pd.DataFrame({"x": [ayar["takip_esigi_sn"]]})).mark_rule(color="red", strokeDash=[6, 3]).encode(x="x:Q")
            st.altair_chart((hist + esik).properties(height=260), width="stretch")
        for y, d in ozet["yonler"].items():
            if d.get("yakin_takip_orani") is not None:
                st.metric(f"{YON_ADI[y].split(' (')[0]}: 2 sn kuralını ihlal", f"%{d['yakin_takip_orani'] * 100:.0f}",
                          help=f"Medyan takip aralığı {d['medyan_takip_araligi']} sn")
    st.markdown("##### Şerit kullanımı (1 = refüje en yakın, sol şerit)")
    serit = gecisler.dropna(subset=["serit"]).copy()
    if not serit.empty:
        serit["serit"] = serit.serit.astype(int).astype(str)
        st.altair_chart(alt.Chart(serit).mark_bar().encode(
            x=alt.X("serit:N", title="Şerit"), y=alt.Y("count():Q", title="Araç"),
            color=alt.Color("yon:N", scale=YON_RENK), xOffset="yon:N",
        ).properties(height=220), width="stretch")

# ================================================================== 4. AKIM MODELİ
with sekmeler[3]:
    st.markdown(
        "Trafik akışının temel bağıntısı $q = k \\cdot v$ ve Greenshields'in doğrusal hız–yoğunluk modeli "
        "$v = v_s\\,(1 - k/k_t)$ kullanılır. Böylece $q = v_s k - (v_s/k_t) k^2$ parabolü elde edilir ve "
        "teorik kapasite $q_{maks} = v_s k_t / 4$ olur. Hizmet düzeyi HCM temel otoyol kesimi yoğunluk eşiklerinden belirlenir."
    )
    p = pencereler.dropna(subset=["hiz_qk"])
    gs = ozet.get("greenshields")
    sol, sag = st.columns(2)
    katman = []
    if not p.empty:
        katman.append(alt.Chart(p).mark_circle(size=90).encode(
            x=alt.X("yogunluk:Q", title="Yoğunluk k (BAE/km/şerit)"), y=alt.Y("akim:Q", title="Akım q (BAE/sa/şerit)"),
            color=alt.Color("yon:N", scale=YON_RENK), shape=alt.Shape("guvenilir:N", title="Güvenilir"),
            tooltip=["yon", "baslangic_sn", "akim", "yogunluk", "hiz_qk", "hizmet_duzeyi"]))
    if gs:
        k = np.linspace(0, gs["sikisik_yogunluk"], 100)
        egri = pd.DataFrame({"yogunluk": k, "akim": gs["serbest_hiz"] * k * (1 - k / gs["sikisik_yogunluk"]),
                             "hiz": gs["serbest_hiz"] * (1 - k / gs["sikisik_yogunluk"])})
        katman.append(alt.Chart(egri).mark_line(color="gray", strokeDash=[4, 3]).encode(x="yogunluk:Q", y="akim:Q"))
    with sol:
        st.markdown("**Akım – yoğunluk (temel diyagram)**")
        if katman:
            st.altair_chart(alt.layer(*katman).properties(height=320), width="stretch")
    with sag:
        st.markdown("**Hız – yoğunluk**")
        if not p.empty:
            nokta = alt.Chart(p).mark_circle(size=90).encode(
                x=alt.X("yogunluk:Q", title="k"), y=alt.Y("hiz_qk:Q", title="v (km/sa)"),
                color=alt.Color("yon:N", scale=YON_RENK))
            katmanlar = [nokta]
            if gs:
                katmanlar.append(alt.Chart(egri).mark_line(color="gray", strokeDash=[4, 3]).encode(x="yogunluk:Q", y="hiz:Q"))
            st.altair_chart(alt.layer(*katmanlar).properties(height=320), width="stretch")
    if gs:
        c = st.columns(4)
        c[0].metric("Serbest akış hızı v_s", f"{gs['serbest_hiz']:.0f} km/sa")
        c[1].metric("Sıkışık yoğunluk k_t", f"{gs['sikisik_yogunluk']:.0f}")
        c[2].metric("Teorik kapasite", f"{gs['kapasite']:.0f}")
        c[3].metric("R²", f"{gs['r_kare']:.2f}", help=f"{gs['gozlem']} güvenilir pencere")
        if gs["r_kare"] < 0.6:
            st.warning("Uyum zayıf: video yalnızca serbest akış rejimini içeriyor. Güvenilir kalibrasyon için "
                       "zirve saatlerden (yoğunluğu yüksek) veri gerekir; bu bir veri sınırlılığıdır, model hatası değil.")
    else:
        st.info("Greenshields modeli kurulamadı (yeterli yoğunluk çeşitliliği yok).")
    esik_tablo = pd.DataFrame([{"Hizmet düzeyi": h, "Yoğunluk üst sınırı (BAE/km/şerit)": round(e, 1),
                                "Açıklama": HIZMET_DUZEYI_ACIKLAMA[h]} for h, e in HIZMET_DUZEYI_ESIKLERI]
                              + [{"Hizmet düzeyi": "F", "Yoğunluk üst sınırı (BAE/km/şerit)": None,
                                  "Açıklama": HIZMET_DUZEYI_ACIKLAMA["F"]}])
    st.dataframe(esik_tablo, hide_index=True, width="stretch")

# ================================================================== 5. KUŞBAKIŞI
with sekmeler[4]:
    if izler.empty:
        st.info("İz verisi yok.")
    else:
        st.markdown("Görüntü sabitleme + kaçış noktası kalibrasyonuyla yol düzlemine taşınmış araç izleri "
                    "(x: yanal konum, z: kameradan uzaklık, metre).")
        sol, sag = st.columns(2)
        ornek = izler.sample(min(len(izler), 20000), random_state=0)
        with sol:
            st.altair_chart(alt.Chart(ornek).mark_circle(size=6, opacity=0.5).encode(
                x=alt.X("x:Q", title="Yanal konum (m)"), y=alt.Y("z:Q", title="Uzaklık (m)"),
                color=alt.Color("hiz:Q", scale=alt.Scale(scheme="turbo"), title="km/sa"),
                tooltip=["iz_id", "hiz"],
            ).properties(height=520, title="Araç izleri (hıza göre)"), width="stretch")
        with sag:
            st.altair_chart(alt.Chart(izler).mark_rect().encode(
                x=alt.X("x:Q", bin=alt.Bin(step=1.0), title="Yanal konum (m)"),
                y=alt.Y("z:Q", bin=alt.Bin(step=2.5), title="Uzaklık (m)"),
                color=alt.Color("count():Q", scale=alt.Scale(scheme="inferno"), title="Gözlem"),
            ).properties(height=520, title="Yoğunluk ısı haritası"), width="stretch")

# ================================================================== 6. İNSAN İNCELEMESİ
with sekmeler[5]:
    st.markdown(
        "Sistem kendi ölçümlerini **güven/uyumluluk kontrolünden** geçirir: görüntü sabitleme başarısı, hızlı kamera "
        "hareketi, düşük örneklem, makul dışı hız, iki bağımsız hız tahmininin tutarsızlığı ve yön tutarsızlığı. "
        "Kontrolü geçemeyen pencereler ve davranış olayları burada bir inceleyicinin onayına sunulur."
    )
    inceleme_yolu = secili_kayit / "inceleme.csv"
    supheli_p = pencereler[~pencereler.guvenilir.astype(bool)].copy() if not pencereler.empty else pd.DataFrame()
    st.markdown(f"##### İncelenecek pencereler ({len(supheli_p)})")
    if supheli_p.empty:
        st.success("Tüm pencereler otomatik güven kontrolünden geçti.")
    else:
        onceki = pd.read_csv(inceleme_yolu, encoding="utf-8-sig") if inceleme_yolu.exists() else pd.DataFrame()
        supheli_p["karar"] = "Bekliyor"
        if not onceki.empty:
            eski = onceki.set_index(["yon", "baslangic_sn"])["karar"]
            supheli_p["karar"] = [eski.get((y, b), "Bekliyor") for y, b in zip(supheli_p.yon, supheli_p.baslangic_sn)]
        duzenlenen = st.data_editor(
            supheli_p[["yon", "baslangic_sn", "bitis_sn", "arac", "akim", "hiz_qk", "hiz_olculen", "uyarilar", "karar"]],
            column_config={"karar": st.column_config.SelectboxColumn("Karar", options=["Bekliyor", "Onaylandı", "Reddedildi"])},
            disabled=["yon", "baslangic_sn", "bitis_sn", "arac", "akim", "hiz_qk", "hiz_olculen", "uyarilar"],
            hide_index=True, width="stretch",
        )
        if st.button("Kararları kaydet"):
            duzenlenen.assign(tarih=datetime.now().isoformat(timespec="seconds")).to_csv(
                inceleme_yolu, index=False, encoding="utf-8-sig")
            st.success("Kaydedildi. Reddedilen pencereler raporlarda kullanılmaz.")
    st.markdown(f"##### Davranış olayları ({len(anomaliler)})")
    if anomaliler.empty:
        st.info("Şerit değiştirme / ters yön / duran araç olayı yok.")
    else:
        st.dataframe(anomaliler, hide_index=True, width="stretch")
    supheli_g = gecisler[gecisler.supheli.astype(bool)] if not gecisler.empty else gecisler
    if not supheli_g.empty:
        st.markdown(f"##### Şüpheli geçişler ({len(supheli_g)})")
        st.dataframe(supheli_g, hide_index=True, width="stretch")

# ================================================================== 7. DOĞRULAMA
with sekmeler[6]:
    gercek_yol = DEGERLENDIRME / "gercek_sayim.csv"
    st.markdown(
        "Pilot test: video 10 saniyelik bölümlere ayrılır, her bölümde sayım çizgisini geçen araçlar bir insan "
        "tarafından `araclar/elle_sayim.py` aracıyla sayılır ve sistemin sayımıyla karşılaştırılır."
    )
    if not gercek_yol.exists():
        st.warning("Henüz elle sayım yok. Terminalde `python araclar/elle_sayim.py` çalıştırın.")
    else:
        gercek = pd.read_csv(gercek_yol, encoding="utf-8-sig")
        satirlar = []
        for _, r in gercek.iterrows():
            ara = gecisler[(gecisler.zaman_sn >= r.baslangic_sn) & (gecisler.zaman_sn < r.bitis_sn)]
            for yon in ("gelen", "giden"):
                satirlar.append({"bolum": int(r.bolum), "yon": yon, "insan": int(r[yon]),
                                 "sistem": int((ara.yon == yon).sum())})
        k = pd.DataFrame(satirlar)
        k["fark"] = k.sistem - k.insan
        olc = hata_olculeri(k.insan, k.sistem)
        c = st.columns(4)
        c[0].metric("Toplam doğruluk", f"%{olc['toplam_dogruluk']:.1f}")
        c[1].metric("Bölüm doğruluğu", f"%{olc['segment_dogrulugu']:.1f}")
        c[2].metric("MAE", f"{olc['mae']:.2f} araç")
        c[3].metric("MAPE", f"%{olc['mape']:.1f}")
        st.altair_chart(alt.Chart(k).mark_circle(size=90).encode(
            x=alt.X("insan:Q", title="İnsan sayımı"), y=alt.Y("sistem:Q", title="Sistem sayımı"),
            color=alt.Color("yon:N", scale=YON_RENK), tooltip=list(k.columns),
        ) + alt.Chart(pd.DataFrame({"a": [0, k[["insan", "sistem"]].max().max()]})).mark_line(
            color="gray", strokeDash=[4, 3]).encode(x="a:Q", y="a:Q"), width="stretch")
        st.dataframe(k, hide_index=True, width="stretch")

# ================================================================== 8. KALİBRASYON
with sekmeler[7]:
    kal = ozet.get("kalibrasyon", {})
    sol, sag = st.columns([3, 2])
    with sol:
        resim = secili_kayit / "kalibrasyon.jpg"
        if resim.exists():
            st.image(str(resim), caption="Yeşil: şerit çizgileri · Mor: mesafe çizgileri · Kırmızı nokta: kaçış noktası")
    with sag:
        st.markdown(
            "Düz yol ve yuvarlanması sıfır kamera varsayımıyla görüntü noktası $(x, y)$ yol düzlemine "
            "şöyle taşınır:\n\n"
            "$$Z = \\dfrac{K}{y - y_u}, \\qquad X = L\\,\\dfrac{x - x_k}{y - y_u}$$\n\n"
            "- $(x_k, y_u)$: kaçış noktası — araç izlerinin ve şerit çizgilerinin ortak kesişimi\n"
            "- $L$: şerit genişliği 3,65 m'den (bulunan şerit çizgilerinin eşit aralığı)\n"
            "- $K$: kesikli çizgi periyodundan; standart (ABD 12,19 m, İngiltere 9 m, Avrupa 12 m, …) "
            "sarı kenar çizgisi ve serbest akış hızıyla otomatik seçilir\n"
            "- Trafik yönü (sağdan / soldan akan), taraf başına şerit sayısı ve sayım çizgisi de "
            "videodan bulunur; videoya özel ayar girilmez.\n\n"
            "Kamera eğildiğinde her kare referans kareye iki aşamada hizalanır (ORB + RANSAC kaba, Lucas–Kanade "
            "alt piksel ince hizalama); bu yüzden kalibrasyon tüm video boyunca geçerli kalır."
        )
        if kal:
            guven = {"yuksek": "yüksek", "orta": "orta", "dusuk": "düşük"}.get(kal.get("guven"), "—")
            st.metric("Kalibrasyon güveni", guven)
            for n in kal.get("notlar") or []:
                st.markdown(f"- {n}")
            st.json(kal, expanded=False)


# ================================================================== 9. ARAÇ ARAMA
def _hex(renk: str) -> str:
    b, g, r = RENK_BGR[renk]
    return f"#{r:02x}{g:02x}{b:02x}"


with sekmeler[8]:
    if "renk" not in gecisler.columns:
        st.info("Bu analizde renk bilgisi yok; analizi yeniden çalıştırın.")
    else:
        st.markdown(
            "Her aracın rengi, görüldüğü tüm uygun karelerde **asfalta göre ışığı düzeltilmiş gövde bölgesinden** "
            "oylanır. Oylar yetersiz veya dağınıksa sistem tahmin yerine **belirsiz** der. Görüntülerde plaka "
            "bölgesi pikselleştirilmiştir."
        )
        renk_sirasi = list(RENKLER) + ["belirsiz"]
        dagilim = gecisler.groupby(["renk", "yon"]).size().reset_index(name="adet")
        dagilim["ad"] = dagilim.renk.map(RENK_ADI)
        mevcut = [r for r in renk_sirasi if r in set(dagilim.renk)]
        st.altair_chart(alt.Chart(dagilim).mark_bar(stroke="#9ca3af", strokeWidth=1).encode(
            x=alt.X("adet:Q", title="Araç"),
            y=alt.Y("ad:N", title=None, sort=[RENK_ADI[r] for r in mevcut]),
            color=alt.Color("renk:N", scale=alt.Scale(domain=mevcut, range=[_hex(r) for r in mevcut]), legend=None),
            yOffset="yon:N",
            tooltip=["ad", "yon", "adet"],
        ).properties(height=34 * len(mevcut) + 20, title="Renk dağılımı (her renkte üst çubuk gelen, alt çubuk giden)"),
            width="stretch")

        st.markdown("##### Araç ara")
        f = st.columns(4)
        renk_sec = f[0].multiselect("Renk", mevcut, format_func=lambda r: RENK_ADI[r])
        sinif_sec = f[1].multiselect("Sınıf", sorted(gecisler.sinif.unique()))
        yon_sec = f[2].multiselect("Yön", ["gelen", "giden"], format_func=lambda y: YON_ADI[y].split(" (")[0])
        hiz_var = gecisler.hiz.dropna()
        hiz_sec = f[3].slider("Hız (km/sa)", 0, int(max(hiz_var.max(), 1)) + 1, (0, int(max(hiz_var.max(), 1)) + 1)) \
            if len(hiz_var) else None
        sonuc = gecisler.copy()
        if renk_sec:
            sonuc = sonuc[sonuc.renk.isin(renk_sec)]
        if sinif_sec:
            sonuc = sonuc[sonuc.sinif.isin(sinif_sec)]
        if yon_sec:
            sonuc = sonuc[sonuc.yon.isin(yon_sec)]
        if hiz_sec and hiz_sec != (0, int(hiz_var.max()) + 1):
            sonuc = sonuc[sonuc.hiz.between(*hiz_sec)]
        st.caption(f"{len(sonuc)} araç bulundu.")
        tablo = sonuc[["zaman_sn", "iz_id", "yon", "serit", "sinif", "renk", "renk_payi", "hiz"]].rename(columns={
            "zaman_sn": "zaman (sn)", "renk_payi": "renk oy payı", "hiz": "hız (km/sa)"})
        st.dataframe(tablo, hide_index=True, width="stretch", height=240)

        resimler = [(r, secili_kayit / "araclar" / f"{int(r.iz_id)}.jpg") for r in sonuc.itertuples()]
        resimler = [(r, y) for r, y in resimler if y.exists()][:24]
        if resimler:
            st.markdown("##### Görüntüler")
            sutunlar = st.columns(6)
            for i, (r, yol) in enumerate(resimler):
                hiz = "—" if pd.isna(r.hiz) else f"{r.hiz:.0f} km/sa"
                sutunlar[i % 6].image(str(yol), caption=f"{r.zaman_sn:.1f} sn · {RENK_ADI[r.renk]} · {r.sinif} · {hiz}",
                                      width="stretch")
