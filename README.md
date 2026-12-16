# AKIŞ: Akıllı Kamera ile İzleme ve Şerit Analizi

Yapay zekâ destekli, video tabanlı otoyol trafik akışı, hız ve sürüş güvenliği analiz sistemi.

Sıradan bir kamera videosundan (titreyen, elde tutulan bir kamera bile olsa) ek donanım ve elle ölçüm
gerektirmeden araç sayısını, hızları, şerit kullanımını, trafik yoğunluğunu ve hizmet düzeyini çıkarır.
Ölçümlerinin güvenilirliğini kendisi denetler; şüpheli olanları insan onayına sunar.

![Kalibrasyon](belgeler/gorseller/kalibrasyon.jpg)

*Sembolik Hesaplama dersi projesi · Adem Uçar · Aralık 2026*

---

## 1. Hızlı başlangıç (Windows)

1. **Python 3.10 veya üstünü** kurun ([python.org](https://www.python.org/downloads/)). Kurulumda
   *"Add python.exe to PATH"* kutusunu işaretleyin.
2. Proje klasöründeki **`BASLAT.bat`** dosyasına çift tıklayın.
   İlk açılışta gerekli kütüphaneler kurulur (internet gerekir, 5–10 dakika). Sonraki açılışlar birkaç saniye sürer.
3. AKIŞ penceresi açılır; tarayıcı ya da internet bağlantısı gerekmez.
   - **Video seç…** ile analiz edilecek videoyu seçin (varsayılan `trafik.mp4` ana videodur).
   - **Analizi başlat** ile analiz başlar (bir videonun en fazla ilk 60 saniyesi analiz edilir); işaretli kareler pencerede görünür, ilerleme alttaki çubukta izlenir.
     *Süre* kutusundan ilk 60, 30 ya da 15 saniye seçilebilir.
   - Bitince sağda özet çıkar (yön bazında araç sayısı, hız, yoğunluk, şeritlere göre araç sayısı, renkler).
     **İşaretli videoyu aç** ve **Sonuç klasörünü aç** düğmeleri çıktılara götürür; özet `sonuc_ozeti.txt` olarak da kaydedilir.
   - **Kayıtlı sonucu göster** daha önce yapılmış analizi beklemeden açar.

Elle kurulum isteyenler için:

```bash
pip install -r requirements.txt
python uygulama.py
```

## 2. Ayrıntılı panel (isteğe bağlı)

Grafikler, insan incelemesi ve araç arama gibi ayrıntılı ekranlar isteyenler için `PANEL.bat` ayrıca bir panel açar.
Bu panel de bilgisayarın kendisinde çalışır; yalnızca görüntüsü tarayıcı penceresinde gösterilir (`http://localhost:8501`).
Sol kenar çubuğunda iki bölüm vardır:

| Bölüm | Ne yapar |
|---|---|
| **1 · Yeni analiz** | Listeden bir video seçin (`trafik.mp4` ana videodur) ya da kendi videonuzu yükleyin, **Analizi başlat**'a basın. Hiçbir ayar girmek gerekmez; kalibrasyon videodan otomatik bulunur. *Analiz ayarları* içinden hız sınırı, süre (ör. yalnızca ilk 20 saniye, en fazla 60) gibi seçenekler değiştirilebilir. Bir videonun en fazla ilk 60 saniyesi analiz edilir. Yalnızca işlemciyle 60 saniyelik ana video yaklaşık 5 dakikada analiz edildi; dizüstü bilgisayar sessiz/pil tasarrufu güç modundaysa süre birkaç katına çıkar. |
| **2 · Kayıtlı analizler** | Daha önce yapılmış analizlerin sonuçlarını beklemeden açar. Ana video ve beş test videosunun sonuçları hazırdır. |

Sonuç ekranındaki sekmeler:

| Sekme | İçerik |
|---|---|
| Özet | Yön bazında araç sayısı, akım, yoğunluk, hız, hizmet düzeyi; işaretli video; otomatik yorum |
| Zaman serisi | 15 saniyelik pencerelerde akım, yoğunluk ve hızın değişimi |
| Hız ve güvenlik | Hız dağılımı, hız sınırı aşımı, 2 saniye kuralı, şerit değiştirme |
| Akım modeli | Hız–yoğunluk ilişkisi, Greenshields modeli |
| Kuşbakışı | Araç izlerinin yol düzleminde üstten görünümü |
| İnsan incelemesi | Güven kontrolünden geçemeyen ölçümler; kabul / ret kararı verilir |
| Doğrulama | İki bağımsız hız tahmininin karşılaştırması, Poisson testi |
| Kalibrasyon | Kaçış noktası, şeritler, ölçek ve kalibrasyonun güven düzeyi |
| Araç arama | Araçları renk, sınıf, yön ve hıza göre arama; her aracın görüntüsü |

## 3. Klasör yapısı

```
AKIŞ/
├── BASLAT.bat          Çift tıkla: kurulumu denetler, AKIŞ uygulamasını açar
├── uygulama.py         Masaüstü uygulaması (tarayıcısız)
├── PANEL.bat           İsteğe bağlı ayrıntılı panel (Streamlit)
├── panel.py            Streamlit arayüzü
├── analiz.py           Komut satırından analiz
├── requirements.txt    Gerekli Python kütüphaneleri
│
├── akis/               Sistemin çekirdeği (Python paketi)
│   ├── analizci.py         uçtan uca video işleme hattı
│   ├── kamera.py           görüntü sabitleme (ORB + RANSAC, Lucas–Kanade)
│   ├── genel_kalibrasyon.py her videoda ayarsız kalibrasyon: kaçış noktası, trafik yönü, şerit, ölçek
│   ├── kalibrasyon.py      yol düzlemi modeli, arka plan modeli, kesikli çizgi periyodu
│   ├── sayim.py            araç izleri: geçiş, hız, şerit, şerit değiştirme, ters yön, duran araç
│   ├── renk.py             araç rengi: videoya göre eşik, renk kayması düzeltmesi, iz boyunca oylama
│   ├── trafik_modeli.py    q = k·v, HCM hizmet düzeyi, Greenshields, hata ölçüleri
│   ├── ozet.py             pencere özetleri ve güven kontrolü
│   ├── rapor.py            kural tabanlı Türkçe yorum
│   ├── ayarlar.py          varsayılan değerler ve klasör yolları
│   └── yol.py              Türkçe karakterli dosya yolları için yardımcı
│
├── veri/               Ana test videosu (trafik.mp4) ve kalibrasyonu
├── videolar/           Genelleme testi için beş ayrı video (kaynaklar: videolar/README.md)
├── modeller/           YOLOv8n ağırlıkları ve hızlandırılmış OpenVINO sürümü
├── ciktilar/           Her videonun analiz sonuçları (ciktilar/<video adı>/)
├── degerlendirme/      Test ve genelleme ölçümlerinin ham sonuçları (json)
├── testler/            Birim testleri (pytest, 77 test)
│
├── belgeler/           Teslim belgeleri
│   ├── PROJE_RAPORU        proje raporu (md, docx, pdf)
│   ├── PROJE_ONERISI       proje öneri formu (md, docx, pdf)
│   ├── TEST_RAPORU         otomatik test raporu
│   ├── GENELLEME_RAPORU    beş videoda genelleme ve model karşılaştırması
│   └── gorseller/          belgelerdeki şekiller
│
└── araclar/            Değerlendirme ve belge üretme betikleri (aşağıda)
```

## 4. Komut satırı

```bash
python analiz.py                                    # ana video: veri/trafik.mp4 → ciktilar/trafik/
python analiz.py --sure 20 --video-yok              # hızlı deneme: ilk 20 saniye, işaretli video yazmadan
python analiz.py videolar/ingiltere_otoyol_b.mp4    # başka bir video; kalibrasyon otomatik
python analiz.py --help                             # tüm seçenekler
python -m pytest testler                            # birim testleri
```

### Araçlar (`araclar/`)

Sistemi kullanmak için bunlara gerek yoktur; ölçümleri ve belgeleri yeniden üretmek içindir.

| Komut | Ne yapar |
|---|---|
| `python araclar/degerlendir.py` | Birim testleri, tutarlılık ve tekrarlanabilirlik ölçümü → `belgeler/TEST_RAPORU.md` |
| `python araclar/genelleme_testi.py` | Beş test videosunda ayarsız çalışma ve model karşılaştırması → `belgeler/GENELLEME_RAPORU.md` |
| `python araclar/hizlandir.py` | Modeli OpenVINO biçimine çevirir, hız kıyası yapar |
| `python araclar/gorsel_uret.py` | Belgelerdeki grafikleri analiz sonuçlarından yeniden çizer |
| `python araclar/md_to_docx.py belgeler/PROJE_RAPORU.md` | Belgeyi Word'e çevirir |
| `python araclar/md_to_pdf.py belgeler/PROJE_RAPORU.md` | Belgeyi PDF'e çevirir (Microsoft Edge gerekir) |
| `python araclar/teslim_paketi.py` | Teslim paketini `teslim/` klasörüne üretir (rapor, demo video, prototip zip) |
| `python araclar/elle_sayim.py` | İsteğe bağlı: insanla kör sayım (g / d tuşları) |
| `python araclar/renk_etiketle.py` | İsteğe bağlı: insanla kör renk etiketleme (1–9 tuşları) |

## 5. Ne ölçer, nasıl ölçer?

```
Video → Görüntü sabitleme → YOLOv8 + ByteTrack → Otomatik kalibrasyon (piksel → metre)
      → Sayım · hız · şerit · takip aralığı · anomali → q = k·v, Greenshields, HCM hizmet düzeyi
      → Güven kontrolü → İnsan incelemesi → Panel ve rapor
```

| Gösterge | Yöntem |
|---|---|
| Yön ve sınıf bazında araç sayımı | İz başına tek sayım, metrik sanal çizgi |
| Akım q (BAE/sa/şerit) | Binek araç eşdeğeri (HCM: ağır taşıt = 2,0) |
| Yoğunluk k (BAE/km/şerit) | Ölçüm bölgesinin zaman ortalamalı doluluğu |
| Ortalama hız, iki bağımsız yol | (a) v = q / k (Edie), (b) araç izinden en küçük kareler eğimi |
| Hizmet düzeyi A–F | HCM temel otoyol kesimi yoğunluk eşikleri |
| v85, hız sınırı aşımı | Araç bazında hız dağılımı |
| Takip aralığı, 2 saniye kuralı | Aynı şeritte ardışık geçişler |
| Şerit kullanımı, şerit değiştirme | Kalibre edilmiş yanal konum ve kararlılık filtresi |
| Ters yön, duran araç | Taraf–hareket tutarlılığı, hız eşiği |
| Araç rengi | Asfalt referanslı ışık düzeltmesi, iz boyunca oylama; emin değilse "belirsiz" |

Öne çıkan özellikler:

- **Her videoda ayarsız çalışır.** Videoya özel değer girilmez. Kaçış noktası araç izlerinin ve şerit
  çizgilerinin kesişiminden, trafik yönü araçların hareketinden, şerit sayısı ve ölçek yol çizgilerinden bulunur.
  Kesikli çizgi standardı (ABD, İngiltere, Avrupa, Fransa, Almanya) videodan seçilir. Kalibrasyon kendi güvenini
  (yüksek / orta / düşük) bildirir. Beş farklı ülke ve çekim tipindeki videoda denenmiştir.
- **Kamera hareketine dayanıklı.** Her kare iki aşamada hizalanır; 175 piksellik kamera kaymasında ölçüm
  çizgilerinin titremesi 0,8 pikselde kalır.
- **Kendini denetler.** İki bağımsız hız tahmini, Poisson geliş modeli ve sabitleme başarısı her 15 saniyede
  denetlenir; geçemeyen ölçümler insan onayına düşer.
- **Uydurma yorum yok.** Otomatik metinler kural tabanlıdır; her cümle ölçülen bir sayıya dayanır.
- **KVKK.** Plaka ve yüz tanıma yoktur; işaretli videoda ve araç görüntülerinde plaka bölgesi bulanıklaştırılır.

Ölçülen sonuçlar ve başarı ölçütleri için: [belgeler/PROJE_RAPORU.pdf](belgeler/PROJE_RAPORU.pdf). Sunum: [belgeler/AKIS_Sunum.pptx](belgeler/AKIS_Sunum.pptx).

## 6. Analiz çıktıları (`ciktilar/<video adı>/`)

| Dosya | İçerik |
|---|---|
| `ozet.json` | Yön bazında tüm göstergeler, Greenshields, güven özetleri, kalibrasyon |
| `gecisler.csv` | Her araç: zaman, yön, şerit, sınıf, renk, hız, takip aralığı, şüphe işareti |
| `pencereler.csv` | 15 saniyelik pencereler: akım, yoğunluk, iki hız, hizmet düzeyi, uyarılar |
| `anomaliler.csv` | Şerit değiştirme, ters yön, duran araç olayları |
| `izler.csv` | Yol düzleminde araç izleri (kuşbakışı görünüm için) |
| `kareler.csv` | Kare bazında doluluk ve sabitleme kalitesi |
| `araclar/<iz>.jpg` | Her aracın en net görüntüsü (plaka gizli) |
| `isaretli_video.mp4` | Kutular, hızlar, şeritler ve kuşbakışı harita işlenmiş video |
| `kalibrasyon.jpg` | Kalibrasyonun görsel kontrolü |

## 7. Sınırlılıklar

Yola bakan, görüntüsü yana yatık olmayan bir kamera ve düz ya da sabit yarıçaplı virajlı bir yol varsayılır;
virajda şeritler otomatik olarak eğri çizilir. Yönü değişen ya da keskin virajlarda kalibrasyon güvenilmezdir.
Şerit genişliği 3,65 m kabul edilir. Kesikli çizgi standardı yanlış seçilirse mesafe ve hızlar orantılı olarak
kayar; sistem bu durumu güven düzeyiyle bildirir. Gerekirse `--kesikli-periyot` ile periyot verilebilir.
Sonuçlar yapay zekâ tahminidir; resmî ölçüm veya hukuki delil değildir.

## 8. Lisans ve atıflar

Proje, AGPL-3.0 lisanslı Ultralytics kütüphanesini kullandığı için AGPL-3.0 ile dağıtılmalıdır.
YOLOv8: Ultralytics. ByteTrack: Zhang vd., 2022. Hizmet düzeyi eşikleri: Highway Capacity Manual (HCM), 7. baskı.
Test videoları: Pexels lisansı (ayrıntı `videolar/README.md`).

## İletişim

[![LinkedIn](https://img.shields.io/badge/LinkedIn-0A66C2?style=flat&logo=linkedin&logoColor=white)](https://www.linkedin.com/in/adem-u%C3%A7ar-39501731a/)
[![Instagram](https://img.shields.io/badge/Instagram-E4405F?style=flat&logo=instagram&logoColor=white)](https://www.instagram.com/ademucarr_/)
