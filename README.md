# AKIŞ — Akıllı Kamera ile İzleme ve Şerit Analizi

**Yapay zekâ destekli, video tabanlı otoyol trafik akışı, hız ve sürüş güvenliği analiz sistemi.**

Sıradan bir kamera videosundan (elde tutulan, titreyen bir kamera bile olsa) ek donanım ve elle ölçüm
gerektirmeden trafik mühendisliği büyüklüklerini ve güvenlik göstergelerini çıkarır; ölçümlerinin
güvenilirliğini kendisi denetler, şüpheli olanları insan onayına sunar.

```
Video → Görüntü sabitleme → YOLOv8 + ByteTrack → Genel otomatik kalibrasyon (piksel → metre)
      → Sayım · hız · şerit · takip aralığı · anomali → q = k·v, Greenshields, HCM hizmet düzeyi
      → Güven/uyumluluk kontrolü → İnsan incelemesi → Panel ve rapor
```

![Kalibrasyon](belgeler/gorseller/kalibrasyon.jpg)

## Ne ölçer?

| Gösterge | Yöntem |
|---|---|
| Yön ve sınıf bazında araç sayımı | İz başına tek sayım, metrik sanal çizgi (uzaklığı videodan seçilir) |
| Akım q (BAE/sa/şerit) | Binek araç eşdeğeri (HCM: ağır taşıt = 2,0) |
| Yoğunluk k (BAE/km/şerit) | Araçların güvenilir görüldüğü bölgenin zaman ortalamalı doluluğu |
| Ortalama hız — iki bağımsız yol | (a) $v = q/k$ (Edie) · (b) araç izinden EKK regresyonu |
| Hizmet düzeyi A–F | HCM temel otoyol kesimi yoğunluk eşikleri |
| v85, hız sınırı aşımı | Araç bazında hız dağılımı |
| Takip aralığı, 2 saniye kuralı | Aynı şeritte ardışık geçişler |
| Şerit kullanımı, şerit değiştirme | Kalibre edilmiş yanal konum + kararlılık filtresi |
| Ters yön, duran araç | Taraf–hareket tutarlılığı, hız eşiği |
| Greenshields modeli | Hız–yoğunluk doğrusal EKK, teorik kapasite |

## Öne çıkanlar

- **Her videoda ayarsız çalışır (genel model):** Videoya özel hiçbir değer girilmez. Kaçış noktası araç
  izlerinin ve şerit çizgilerinin ortak kesişiminden, trafik yönü (sağdan / soldan akan) araçların hareketinden,
  taraf başına şerit sayısı ve yanal ölçek şerit çizgilerinden, boyuna ölçek kesikli çizgi periyodundan bulunur.
  Kesikli çizgi standardı (ABD 12,19 m, İngiltere 9 m, Avrupa 12 m, Fransa 13 m, Almanya 18 m) sarı kenar
  çizgisi ve serbest akış hızıyla seçilir; sayım çizgisi ve ölçüm bölgesi araçların güvenilir görüldüğü
  uzaklıklara konur. Küçük araçlı (yüksek / uzak) videolarda YOLO çözünürlüğü otomatik büyütülür.
  Kalibrasyon kendi güvenini (yüksek / orta / düşük) ve dayanaklarını raporlar.
  Beş farklı ülke ve çekim tipinden test videosu `videolar/` klasöründedir (`python genelleme_testi.py`).
- **Kamera hareketine dayanıklı:** Her kare referans kareye iki aşamada hizalanır: ORB + RANSAC kaba hizalama,
  ardından Lucas–Kanade optik akışla alt piksel inceltme. Medyan 207 px'lik kamera kaymasında ölçüm çizgileri
  yerinde kalır; çizgi titremesi 0,8 px (yalnız ORB ile 9,2 px).
- **Kendini doğrular:** İki bağımsız hız tahmini, Poisson geliş modeli ve sabitleme başarısı her pencerede denetlenir;
  geçemeyenler panelde insan onayına düşer.
- **Doğruluğu ölçülen renk tanıma:** Asfalt renksiz referans alınarak her karede ışık düzeltilir, yalnızca gövde
  bölgesine bakılır ve renk aracın tüm uygun karelerinin oylamasıyla belirlenir; emin değilse "belirsiz" der.
  Panelde araçlar renk, sınıf, yön ve hıza göre aranabilir.
- **Halüsinasyonsuz yorum:** Otomatik metinler kural tabanlıdır, her cümle ölçülen bir sayıya dayanır.
- **KVKK:** Plaka/yüz tanıma yok; işaretli videoda ve araç görüntülerinde plaka bölgesi bulanıklaştırılır.

## Kurulum

**Windows'ta en kolay yol:** proje klasöründeki `BASLAT.bat` dosyasına çift tıklayın. Gerekli kütüphaneler ilk açılışta kurulur (5–10 dakika), ardından panel tarayıcıda açılır (`http://localhost:8501`).

Elle kurulum:

```bash
pip install -r requirements.txt
```

Python 3.10+ ile test edilmiştir (geliştirme: Python 3.14, Windows 11, yalnızca CPU).

## Kullanım

```bash
streamlit run panel.py                 # arayüz: analiz, grafikler, insan incelemesi, doğrulama
python analiz.py                       # komut satırı: veri/trafik.mp4 → ciktilar/trafik/
python analiz.py --sure 20 --video-yok # hızlı deneme
python analiz.py videolar/ingiltere_otoyol_b.mp4   # başka bir video: kalibrasyon otomatik
python genelleme_testi.py              # tüm test videoları + model karşılaştırması → belgeler/GENELLEME_RAPORU.md
python degerlendir.py                  # test raporu → belgeler/TEST_RAPORU.md
python hizlandir.py                    # OpenVINO dışa aktarma ve hız kıyası
python -m pytest testler               # birim testleri
python belgeler/md_to_docx.py belgeler/PROJE_RAPORU.md   # belgeyi Word'e çevirir
python belgeler/md_to_pdf.py belgeler/PROJE_RAPORU.md    # belgeyi PDF'e çevirir (Edge gerekir)
```

İsteğe bağlı doğrulama araçları (insanla kör karşılaştırma için): `python elle_sayim.py` (kör sayım, g / d tuşları) ve `python renk_etiketle.py` (kör renk etiketleme, 1–9 tuşları). Sonuçları varsa `degerlendir.py` bunları rapora otomatik ekler.

## Çıktılar (`ciktilar/<video>/`)

| Dosya | İçerik |
|---|---|
| `ozet.json` | Yön bazında tüm göstergeler, Greenshields, güven özetleri, kalibrasyon |
| `gecisler.csv` | Her araç: zaman, yön, şerit, sınıf, renk (oy payıyla), hız, takip aralığı, şüphe bayrağı |
| `araclar/<iz>.jpg` | Her aracın en net görüntüsü (plaka gizli): araç arama ve renk etiketleme için |
| `pencereler.csv` | 15 sn'lik pencereler: q, k, iki hız, LOS, v/c, uyarılar |
| `anomaliler.csv` | Şerit değiştirme, ters yön, duran araç olayları |
| `izler.csv` | Yol düzleminde araç izleri (kuşbakışı/ısı haritası) |
| `kareler.csv` | Kare bazında bölge doluluğu, sabitleme kalitesi |
| `isaretli_video.mp4` | Kutular, hızlar, şeritler, renk kareleri, kuşbakışı harita, plaka bulanıklaştırma |
| `kalibrasyon.jpg` | Kalibrasyonun görsel doğrulaması |

## Proje yapısı

```
akis/
  analizci.py     uçtan uca video işleme hattı
  kamera.py       görüntü sabitleme (ORB + RANSAC kaba, Lucas–Kanade alt piksel ince hizalama)
  kalibrasyon.py  yol düzlemi modeli, arka plan modeli, kesikli çizgi periyodu
  genel_kalibrasyon.py  her videoda ayarsız kalibrasyon: kaçış noktası, trafik yönü, şerit, ölçek, ölçüm aralığı
  sayim.py        iz yönetimi: geçiş, hız, şerit, şerit değiştirme, ters yön, duran araç
  renk.py         araç rengi: asfalt referanslı ışık düzeltmesi, gövde bölgesi, iz boyunca oylama
  trafik_modeli.py q-k-v bağıntıları, HCM LOS, Greenshields EKK, hata ölçüleri
  ozet.py         pencere özetleri ve güven/uyumluluk kontrolü
  rapor.py        kural tabanlı Türkçe yorum
panel.py          Streamlit arayüzü
analiz.py         komut satırı
elle_sayim.py     kör insan sayımı aracı (pilot test)
renk_etiketle.py  kör renk etiketleme aracı (renk doğruluğu)
degerlendir.py    test/doğrulama raporu üretici
genelleme_testi.py  test videolarında genelleme ve model karşılaştırması
videolar/         genelleme testi videoları (Pexels, kaynaklar videolar/README.md)
hizlandir.py      OpenVINO dışa aktarma + kıyas
testler/          pytest birim testleri
belgeler/         proje raporu, proje önerisi, test ve genelleme raporları (md, docx, pdf)
```

## Sınırlılıklar

Düz ve düz zeminli yol, yola bakan ve yuvarlanması sıfıra yakın kamera varsayılır; virajlı yollarda
kalibrasyon geçersizdir. Şerit genişliği 3,65 m kabul edilir. Kesikli çizgi standardı videodan seçilir; seçim
hatalıysa (ör. sıkışık trafikte hız ipucu zayıftır) mesafe ve hızlar orantılı olarak kayar; kalibrasyon bu
durumu güven düzeyiyle bildirir. Gerektiğinde `--kesikli-periyot` ile periyot verilebilir ya da
`<video>.kalibrasyon.json` elle düzenlenebilir. Sonuçlar yapay zekâ tahminidir; resmî ölçüm veya hukuki delil değildir.

## Lisans ve atıflar

Proje, AGPL-3.0 lisanslı Ultralytics kütüphanesini kullandığı için AGPL-3.0 ile dağıtılmalıdır. YOLOv8 — Ultralytics. ByteTrack — Zhang vd., 2022. Trafik akış eşikleri — Highway Capacity
Manual (HCM), 7. baskı.

## İletişim

[![LinkedIn](https://img.shields.io/badge/LinkedIn-0A66C2?style=flat&logo=linkedin&logoColor=white)](https://www.linkedin.com/in/adem-u%C3%A7ar-39501731a/)
[![Instagram](https://img.shields.io/badge/Instagram-E4405F?style=flat&logo=instagram&logoColor=white)](https://www.instagram.com/ademucarr_/)
