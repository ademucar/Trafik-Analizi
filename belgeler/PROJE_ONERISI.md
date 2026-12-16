# AKIŞ: Ders Projesi Öneri Formu

| Alan | Bilgi |
|---|---|
| Proje adı | Yapay Zekâ Destekli Video Tabanlı Otoyol Trafik Akışı, Hız ve Sürüş Güvenliği Analiz Sistemi |
| Kısa ad (akronim) | **AKIŞ**: **A**kıllı **K**amera ile **İ**zleme ve **Ş**erit Analizi |
| Ders / öğretim üyesi | Sembolik Hesaplama / Doç. Dr. Ahmet Faruk ASLAN |
| Hazırlayan | Adem Uçar |
| Öğrenci no | 821620241069 |
| Teslim tarihi | 19 Aralık 2026 |
| Kod deposu | https://github.com/ademucar/Trafik-Analizi |

# BÖLÜM 1. PROJE ÖNERİ ÇERÇEVESİ

## 1. Proje İsmi ve Kısa Adı

**Yapay Zekâ Destekli Video Tabanlı Otoyol Trafik Akışı, Hız ve Sürüş Güvenliği Analiz Sistemi (AKIŞ)**

AKIŞ, bir yol kamerasının videosunu alır ve trafik mühendislerinin kullandığı büyüklükleri (akım, yoğunluk, hız, hizmet düzeyi) ve sürüş güvenliği göstergelerini (hız sınırı aşımı, takip mesafesi, şerit değiştirme, ters yön, duran araç) otomatik olarak üretir. Her aracın rengini de tanır; böylece araçlar renk, sınıf, yön ve hıza göre aranabilir. Tek cümleyle: *“Kameradan trafik mühendisliği raporuna, ek donanım ve elle ölçüm olmadan.”*

## 2. Proje Ekibi ve Görev Dağılımı

Proje **bireysel** olarak yürütülmektedir. Şablondaki teknik rollerin tamamı tek kişi tarafından üstlenilmiş, her rol ayrı bir iş paketine ve kod modülüne karşılık gelecek şekilde ayrıştırılmıştır.

| Rol | Sorumlu | Sorumluluk (tek cümle) | İlgili modül |
|---|---|---|---|
| Veri toplama ve ön işleme | Adem Uçar | Video verisinin temini, kare örnekleme, arka plan modeli ve görüntü sabitleme. | `kamera.py`, `kalibrasyon.py` |
| Bilgisayarlı görü / ML akışı | Adem Uçar | YOLOv8 tespit ve ByteTrack takip hattının kurulması, OpenVINO hızlandırma. | `analizci.py`, `araclar/hizlandir.py` |
| Matematiksel model | Adem Uçar | Kaçış noktası kalibrasyonu, q–k–v bağıntıları, Greenshields EKK, HCM hizmet düzeyi. | `trafik_modeli.py`, `sayim.py`, `ozet.py` |
| Arayüz / backend | Adem Uçar | Masaüstü uygulaması, Streamlit paneli, komut satırı aracı ve çıktı dosya biçimleri. | `uygulama.py`, `panel.py`, `analiz.py` |
| Test ve doğrulama | Adem Uçar | Birim testleri, hiç görülmemiş videolarda genelleme testi, model karşılaştırması ve otomatik test raporu. | `testler/`, `araclar/genelleme_testi.py`, `araclar/degerlendir.py` |

## 3. Proje Konusu ve Teknik Odak

**Anahtar kavramlar:** Bilgisayarlı Görü (nesne tespiti ve çoklu nesne takibi) · Projektif Geometri (homografi, kaçış noktası) · Trafik Akış Teorisi (matematiksel modelleme ve en küçük kareler).

Şablonda beklenen bileşenlerden **üçü birden** projede yer almaktadır:

| Şablondaki bileşen | AKIŞ'taki karşılığı |
|---|---|
| Makine Öğrenmesi | YOLOv8n derin öğrenme modeli ile araç tespiti ve sınıflandırma (otomobil, kamyon, otobüs, motosiklet); ByteTrack ile kareler arası kimlik takibi |
| Görüntü İşleme | İki aşamalı görüntü sabitleme (ORB + RANSAC kaba homografi, Lucas–Kanade optik akışla alt piksel inceltme); medyan arka plan modeli; morfolojik (black-hat) filtreyle şerit çizgisi tespiti; HSV renk uzayında sarı çizgi segmentasyonu; asfalta göre beyaz dengesi düzeltmesi ve iz boyunca oylamayla araç rengi tanıma |
| Matematiksel Modelleme / Optimizasyon | Kaçış noktasına dayalı piksel→metre dönüşümü; kesikli çizgi periyodundan ölçek kestirimi; trafik akışının temel bağıntısı $q = k \cdot v$; Greenshields modelinin EKK ile kalibrasyonu; HCM hizmet düzeyi; Poisson geliş modeli |

## 4. Proje Fikri Nereden Geldi? (Problem ve İhtiyaç)

Daha önce geliştirdiğim basit bir trafik videosu analiz programı her karedeki araçları sayıp “en yoğun şeridi” gösteriyordu. Bu program üzerinde çalışırken üç temel eksik fark ettim:

1. **Aynı araç defalarca sayılıyordu.** Kare başına kutu saymak, bir yolda gerçekte kaç aracın geçtiğini (akım) söylemiyordu.
2. **Fiziksel birim yoktu.** Piksel cinsinden ölçümle hız, yoğunluk veya takip mesafesi hesaplanamıyordu; trafik mühendisliğinin kullandığı hiçbir büyüklük üretilemiyordu.
3. **Kamera hareket edince her şey bozuluyordu.** Elde çekilmiş videoda kamera 200 pikselden fazla kayıyor, sabit çizilen şerit bölgeleri yanlış yerde kalıyordu.

Gerçek hayatta da trafik verisi toplamak pahalı ve sınırlıdır. Kalıcı sayım istasyonları ve yola gömülü döngü dedektörleri yalnızca belirli noktalarda bulunur, kurulumları yol kesmeyi ve bakım gerektirir. Elle sayım ise insan gücü ister ve hataya açıktır. Navigasyon uygulamaları trafiği renk koduyla gösterir, ancak şerit bazında sayım, araç sınıfı, takip mesafesi veya hizmet düzeyi gibi mühendislik verilerini vermez ve verileri kapalıdır. Hazır yapay zekâ demoları ise genellikle “ekrandaki kutuları sayar”: kalibrasyonsuz, kamera hareketine duyarlı ve ölçümlerinin doğru olup olmadığını denetlemeyen sistemlerdir.

**Boşluk:** Sıradan bir kamerayla, kurulum gerektirmeden, **metrik**, **kendi kendini kalibre eden** ve **güvenilirliğini kendisi denetleyen** bir trafik ölçüm aracı.

## 5. Projenin Amacı, Hedef Kitlesi ve Kapsam Sınırı

**Amaç:** Tek bir yol videosundan, elle nokta işaretleme veya ek donanım olmadan; yön, şerit, araç sınıfı ve araç rengi bazında sayım, akım, yoğunluk, iki bağımsız yoldan ortalama hız, hizmet düzeyi ve sürüş güvenliği göstergelerini üreten; ölçümlerinin güvenilirliğini otomatik denetleyip şüpheli olanları insan onayına sunan çalışan bir prototip geliştirmek.

**Hedef kitle:**

- Belediyelerin ulaşım ve trafik birimleri (geçici sayım noktaları, yol çalışması öncesi/sonrası kıyas)
- Trafik ve ulaştırma mühendisliği öğrencileri ve araştırmacılar (ders uygulaması, saha verisi)
- Karayolu ve otoyol işletmecileri (hizmet düzeyi izleme, güvenlik analizi)
- Trafik güvenliği eğitimi veren kurumlar (takip mesafesi ve hız davranışının görselleştirilmesi)

**Kapsam içi:** Gündüz, kuru hava, kameranın yol doğrultusuna baktığı otoyol/bölünmüş yol videoları; çevrimdışı (kaydedilmiş video) analiz; CPU üzerinde çalışma; Türkçe arayüz ve rapor.

**Kapsam dışı:** Plaka okuma, yüz veya kişi tanıma; ceza/delil amaçlı hız ölçümü; kavşak sinyal kontrolü; gece, yağmur ve sis koşulları; canlı yayın akışında gerçek zamanlı çalışma (gelecek çalışma); keskin ya da yönü değişen virajlar.

## 6. Özgün Değer ve Çalışma Mantığı (Sistem Akışı)

**Sistem akışı:**

> **Video** → **Görüntü sabitleme** (ORB + RANSAC, Lucas–Kanade) → **YOLOv8 tespit + ByteTrack takip** → **Genel otomatik kalibrasyon** (piksel → metre) → **Sayım · hız · şerit · takip aralığı · anomali** → **Trafik akış modeli** ($q = k \cdot v$, Greenshields, HCM) → **Güven/uyumluluk kontrolü** → **İnsan incelemesi** → **Panel ve rapor**

**AKIŞ'ı hazır bir sohbet botundan veya standart bir “nesne sayma” demosundan ayıran yönler:**

1. **Her videoda ayarsız çalışan, kendi kendini kalibre eden geometri (genel model).** Kullanıcıdan nokta işaretlemesi ya da videoya özel ayar istenmez. Kaçış noktası, araç izlerinin (RANSAC) ve şerit çizgisi parçalarının ortak kesişiminden; trafik yönü (sağdan veya soldan akan) araçların hareket yönünden; taraf başına şerit sayısı ve yanal ölçek (3,65 m şerit) şerit çizgilerinin eşit aralığından; boyuna ölçek kesikli çizgilerin tekrar periyodundan bulunur. Kesikli çizgi standardı ülkeden ülkeye değiştiği için (ABD 12,19 m, İngiltere 9 m, Avrupa 12 m, Fransa 13 m, Almanya 18 m) sarı kenar çizgisi ve serbest akış hızı ipucuyla otomatik seçilir. Yol virajlıysa şerit çizgileri uzağa doğru izlenip ortak bir viraj eğrisi uydurulur ve şeritler eğri çizilir. Sayım çizgisi ve ölçüm bölgesi araçların güvenilir görüldüğü uzaklıklara konur; küçük araçlı videolarda YOLO çözünürlüğü otomatik büyütülür. Kalibrasyon kendi güvenini (yüksek / orta / düşük) ve dayanaklarını raporlar. Sistem, geliştirmede hiç kullanılmamış beş farklı ülke ve çekim tipinden videoyla sınanmıştır. Periyot kestiriminde harmonik belirsizliği (K, 2K, 3K…) için özel bir arama yöntemi geliştirilmiştir. Araçlar, 31 hizalanmış karenin medyanı alınarak görüntüden silinir ve kalibrasyon araçsız yol görüntüsü üzerinde yapılır.
2. **Kamera hareketine dayanıklılık.** Her kare referans kareye homografiyle hizalanır. Ölçüm çizgileri ve bölgeleri metre cinsinden tanımlandığı için kamera eğilse bile yol üzerinde aynı yerde kalır.
3. **Kendini doğrulayan ölçüm (matematiksel skorlama + yapay zekâ hibrit yapısı).** Ortalama hız iki bağımsız yoldan hesaplanır: makroskopik $v = q/k$ bağıntısı ve araç izlerinden regresyon. Bu iki tahmin birbirini tutmadığında, görüntü sabitleme başarısı düştüğünde, örneklem azaldığında veya hız fiziksel olarak makul aralığın dışına çıktığında ilgili pencere otomatik olarak “güvenilmez” işaretlenir.
4. **İnsan onaylı doğrulama mekanizması.** Güven kontrolünden geçemeyen pencereler ve davranış olayları panelde bir inceleyicinin onayına sunulur. “Onaylandı / Reddedildi” kararları kaydedilir ve reddedilen ölçümler raporlara alınmaz.
5. **Halüsinasyonsuz açıklama.** Panelin ürettiği Türkçe yorumlar bir dil modeli tarafından serbestçe yazılmaz, kural tabanlı olarak üretilir. Her cümle doğrudan ölçülen bir sayıya dayanır ve “otomatik yorum” olarak etiketlenir.
6. **Doğruluğu ölçülen renk tanıma.** Tek karelik renk tahmini gölge, cam ve yansıma yüzünden güvenilmezdir. AKIŞ, kalibrasyonla bilinen asfalt yüzeyini renksiz referans alarak her karede ışığı (beyaz dengesini) düzeltir, yalnızca camlar ve tekerlekler dışındaki gövde bölgesine bakar ve rengi aracın görüldüğü tüm uygun karelerin ağırlıklı oylamasıyla belirler. Oylar yetersiz veya dağınıksa tahmin yerine “belirsiz” der. Doğruluk, sistemin tahminini görmeyen bir insanın etiketleriyle ölçülür.
7. **Gizlilik.** Sistem plaka veya yüz tanımaz ve kimlik saklamaz. Paylaşılan işaretli videoda ve araç arama görüntülerinde yakın araçların plaka bölgesi bulanıklaştırılır.

## 7. Proje İçin Neler Gerekli? (Veri, Araçlar ve Etik Sınırlar)

**Yazılım ve modeller (tamamı ücretsiz / açık kaynak):**

| Bileşen | Seçim | Gerekçe |
|---|---|---|
| Programlama dili | Python 3.10+ | Bilgisayarlı görü ve bilimsel hesaplama ekosistemi |
| Tespit modeli | YOLOv8n (COCO ön eğitimli, Ultralytics) | CPU'da gerçek zamana yakın hız, 4 araç sınıfı |
| Takip | ByteTrack | Düşük güvenli tespitleri de kullanarak kimlik sürekliliği |
| Görüntü işleme | OpenCV | ORB, RANSAC, homografi, Lucas–Kanade optik akış, morfoloji |
| Hızlandırma | OpenVINO | Intel CPU'da ek donanım olmadan hızlanma |
| Hesaplama / veri | NumPy, pandas | EKK, istatistik, CSV/JSON çıktılar |
| Arayüz | Streamlit + Altair | Hızlı, etkileşimli web paneli |
| Video çıktısı | imageio-ffmpeg (H.264) | Tarayıcıda oynatılabilen işaretli video |
| Test | pytest | Birim testleri ve sentetik doğrulama |
| Sürüm kontrolü | Git / GitHub | Kod deposu ve dokümantasyon |

Veritabanı yerine her analiz için düz dosya (CSV + JSON) kullanılmıştır. Bu sayede sonuçlar Excel, Python veya başka bir araçla doğrudan açılabilir ve tekrarlanabilir.

**Veri kaynakları:**

- **Test videosu:** 60 saniye, 1920×1080, 29,97 kare/sn; iki yönlü, yön başına 4 şeritli otoyol; köprü üzerinden elde tutulan kamera.
- **Model eğitim verisi:** COCO veri seti üzerinde ön eğitimli ağırlıklar (yeniden eğitim yapılmamıştır).
- **Genelleme verisi:** Geliştirmede kullanılmamış beş otoyol videosu (İngiltere, Avrupa, ABD; Pexels, ücretsiz lisans; kaynaklar `videolar/README.md`).
- **Mühendislik referansları:** Highway Capacity Manual (HCM) hizmet düzeyi eşikleri ve ağır taşıt eşdeğerleri; ABD (MUTCD), İngiltere (Traffic Signs Manual) ve Avrupa ülkelerinin şerit genişliği ve kesikli çizgi ölçüleri.

**Etik, KVKK ve sorumlu yapay zekâ:**

- Sistem **kişisel veri işlemez**: plaka okuma, yüz tanıma veya kişi takibi yoktur. İz numaraları yalnızca video içinde geçerli olan anonim sayılardır.
- Paylaşılan işaretli videoda yakın araçların **plaka bölgesi bulanıklaştırılır**.
- Tüm sayısal çıktılar panelde ve raporlarda **“yapay zekâ tahmini”** olarak etiketlenir; ölçüm belirsizliği (kalibrasyon tekrarlanabilirliği) raporlanır.
- Sistem **resmî ölçüm veya hukuki delil değildir**: hız değerleri ceza amaçlı kullanılamaz, bu durum arayüzde açıkça belirtilir.
- Güven kontrolünden geçemeyen ölçümler otomatik olarak kullanılmaz; **insan onayına** sunulur.

## 8. Yapılacak Faaliyetler (Temel İş Paketleri)

**İP-1 Hazırlık ve Veri**

- Benzer çalışmaların incelenmesi: kutu sayan basit demolar, döngü dedektörleri, kalibrasyon gerektiren ticari video sayım sistemleri.
- Test videosunun incelenmesi: yön başına 4 şerit, kameranın referansa göre medyan 175 piksel kayma ve eğilme hareketi, serbest akış koşulları.
- Sistem mimarisinin çizilmesi ve modüllere ayrılması (Bölüm 6'daki akış).
- **Çıktı:** öneri formu, mimari, işlenmeye hazır video ve otomatik kalibrasyon dosyası.

**İP-2 Çekirdek Model / Algoritma**

- Görüntü sabitleme: ORB + RANSAC ile kaba, Lucas–Kanade optik akışla alt piksel hassasiyette ince hizalama (ölçüm her karede doğrudan referansa yapılır, hata birikmez).
- Arka plan modeli ve kaçış noktası kalibrasyonu; kesikli çizgi periyodundan ölçek kestirimi.
- YOLOv8 + ByteTrack entegrasyonu; iz yönetimi; metrik sanal çizgide tek sayım.
- Araç bazında hız (EKK regresyonu), şerit ataması, şerit değiştirme (kararlılık filtresi), ters yön ve duran araç kuralları.
- Araç rengi: asfalt referanslı beyaz dengesi, gövde bölgesi seçimi, örtüşme kontrolü ve iz boyunca ağırlıklı oylama.
- Pencere bazlı q, k, v, HCM hizmet düzeyi, v/c; Greenshields EKK; güven/uyumluluk kontrolü.
- **Çıktı:** komut satırından çalışan çekirdek model (v1.0) ve birim testleri.

**İP-3 Arayüz ve Entegrasyon**

- Streamlit paneli: video seçme/yükleme, ayarlar, canlı önizleme, 9 sekmeli sonuç ekranı (özet, zaman serisi, hız ve güvenlik, akım modeli, kuşbakışı, insan incelemesi, doğrulama, kalibrasyon, araç arama).
- Araç arama: renk, sınıf, yön ve hıza göre süzme; her aracın plakası gizlenmiş en net görüntüsü.
- Kuşbakışı harita ve plaka bulanıklaştırmalı işaretli video; kural tabanlı Türkçe yorum.
- OpenVINO ile hızlandırılmış model seçeneği.
- **Çıktı:** uçtan uca kullanılabilir prototip uygulama.

**İP-4 Pilot Test ve Değerlendirme**

- Genelleme testi (farklı ülke ve çekim tipinden beş videoda ayarsız çalışma); araç tespit doğruluğu (YOLOv8 n/s/m, referans YOLOv8x); iki bağımsız hız tahmininin uyumu; takip aralıklarının Poisson modeliyle uyumu; kalibrasyonun ayrık kare kümeleriyle tekrarlanabilirliği; işlem hızı.
- Hata analizi ve iyileştirme; otomatik test raporu (`araclar/degerlendir.py`).
- **Çıktı:** test bulguları ve iyileştirilmiş sürüm.

## 9. Proje Takvimi ve Risk Planı (B Planı)

Toplam süre **8 hafta** olarak planlanmıştır.

| Dönem | İş paketi / aşama | Temel faaliyetler | Somut çıktı (kontrol noktası) |
|---|---|---|---|
| 1. hafta | İP-1: Fikir, kapsam, veri | Problem tanımı, benzer çalışmalar, video analizi, mimari | Öneri formu, mimari şema |
| 2. hafta | İP-1: Veri hazırlığı | Görüntü sabitleme, arka plan modeli, otomatik kalibrasyon | Kalibrasyon dosyası ve doğrulama görseli |
| 3–4. hafta | İP-2: Çekirdek model | Tespit + takip, metrik sayım, hız, şerit, anomali kuralları | Komut satırında çalışan çekirdek (v1.0) |
| 5. hafta | İP-2: Trafik modeli | q-k-v, HCM LOS, Greenshields, güven kontrolü, birim testleri | Pencere özetleri, test paketi |
| 6. hafta | İP-3: Arayüz ve entegrasyon | Streamlit paneli, kuşbakışı, işaretli video, OpenVINO | Kullanılabilir prototip uygulama |
| 7. hafta | İP-4: Pilot test | Beş yeni videoda genelleme testi, model karşılaştırması, tutarlılık ve tekrarlanabilirlik testleri | Test bulguları, hata analizi |
| 8. hafta | Kapanış | İyileştirmeler, test raporu, GitHub dokümantasyonu, sunum | Nihai prototip, kod deposu, sunum |

**Risk planı:**

| # | Risk | Olasılık / etki | B planı |
|---|---|---|---|
| R1 | **Kamera hareketi kalibrasyonu ve ölçüm çizgilerini bozar** (videoda gözlendi: medyan 175 px kayma) | Yüksek / kritik | Her karenin iki aşamalı homografiyle (ORB + RANSAC kaba, Lucas–Kanade ince) referansa hizalanması (uygulandı; çizgi titremesi 9,2 px'ten 0,8 px'e indi). Hizalama başarısız olursa son geçerli homografi kullanılır ve pencere insan incelemesine düşer. |
| R2 | **Otomatik kalibrasyonun yanlış ölçek bulması** (araçlar çizgileri örter, harmonik belirsizlik, ülkeye göre farklı çizgi standardı) | Orta / kritik | Araçsız medyan arka plan üzerinde kalibrasyon, harmonik dirençli periyot araması ve çizgi standardının sarı kenar / serbest akış hızıyla seçimi (uygulandı); kalibrasyon güven düzeyini raporlar. Sıkışık trafikte hız ipucu zayıf olduğundan güven düşük işaretlenir. B planı: `kalibrasyon.json` dosyasının bilinen iki mesafe ile elle düzeltilmesi. Ölçek hatası, iki bağımsız hız tahmininin uyumsuzluğundan otomatik fark edilir. |
| R3 | CPU'da işlem hızının düşük kalması | Orta / orta | OpenVINO dışa aktarımı (model çıkarımında 1,51× hızlanma ölçüldü), kare atlama seçeneği, iki aşamalı sabitleme (ORB yalnızca gerektiğinde çalışır, kare başına ~5 ms). |
| R4 | Örtüşen araçlarda kimlik değişimi ve çift sayım | Orta / orta | İz başına tek sayım, çizgide titreşim koruması; şüpheli geçişlerin işaretlenmesi; B planı: BoT-SORT takipçisine geçiş. |
| R5 | Videonun yalnızca serbest akış içermesi (model kalibrasyonu için dar yoğunluk aralığı) | Yüksek / düşük | Greenshields uyumunun R² ile raporlanması ve sınırlılık olarak belirtilmesi; gelecekte zirve saat videoları. |

## 10. Beklenen Çıktılar ve Gelecek Potansiyeli

**Teslim edilecek somut çıktılar:**

| Çıktı | Açıklama |
|---|---|
| Çalışan prototip | `BASLAT.bat` ile tarayıcısız masaüstü uygulaması; `python analiz.py` ile komut satırı; isteğe bağlı `PANEL.bat` ile ayrıntılı panel |
| Kod deposu | Modüler Python paketi (`akis/`), birim testleri, README, kurulum dosyası |
| Test ve doğruluk raporu | `belgeler/TEST_RAPORU.md`, `araclar/degerlendir.py` ile otomatik üretilir |
| Analiz çıktıları | CSV/JSON veri dosyaları, işaretli video, kalibrasyon görseli |
| Sunum | Sınıf içi demo sunumu |

**Başarı ölçütleri:**

| Ölçüt | Hedef | Nasıl ölçülür |
|---|---|---|
| Araç tespit doğruluğu | F1 ≥ 0,75 | Her saniyeden bir karede referans modelle (YOLOv8x, 1280 piksel) kıyas |
| Genelleme | Hiç görülmemiş 5 videoda ayarsız çalışma, trafik yönünün doğru bulunması | `araclar/genelleme_testi.py` |
| Renk kararı | Araçların ≥ %90'ında renge karar verilmesi | Oy payı ve dağınıklık eşikleri |
| İki bağımsız hız tahmininin uyumu | Ortalama fark ≤ %15 | Güvenilir pencerelerde $\lvert v_{q/k} - v_{ölçülen} \rvert / v_{ölçülen}$ |
| Görüntü sabitleme başarısı | ≥ %95 kare | Hizalama iç nokta eşiği |
| Kalibrasyon tekrarlanabilirliği | Ölçek parametrelerinde göreli std ≤ %5 | 4 ayrık kare kümesinden bağımsız kalibrasyon |
| Birim testleri | %100 başarılı | pytest |
| İşlem hızı | ≥ 10 kare/sn (yalnızca CPU) | Uçtan uca ölçüm |

**Gelecek potansiyeli:** AKIŞ, düşük maliyetli kameralarla geniş ölçekli trafik verisi toplamaya olanak verdiği için **TÜBİTAK 2209-A Üniversite Öğrencileri Araştırma Projeleri** programına taşınmaya uygundur. Bu aşamada Türkiye'deki yol işaretleme standartlarına uyarlama, gece/yağmur koşulları için Türkiye yollarından toplanacak verilerle modelin ince ayarı ve belediye kameralarıyla pilot çalışma hedeflenebilir. Takip mesafesi ve hız davranışı görselleştirmeleri trafik güvenliği eğitimi materyali olarak kullanılabilir; sistem **TEKNOFEST Ulaşımda Yapay Zekâ** gibi yarışmalara da aday olabilir. Teknik olarak bir sonraki adımlar canlı yayın (RTSP) desteği, kavşak videoları için Webster sinyal süresi optimizasyonu ve çok kameralı kesit analizidir.

---

# Teslim Öncesi Hızlı Öz-Kontrol Listesi

| # | Soru | AKIŞ'taki karşılığı |
|---|---|---|
| 1 | **Gerçekçilik:** 8–10 haftada ücretsiz/açık kaynaklarla çözülebilir mi? | Evet. Tüm bileşenler açık kaynak, ek donanım yok, yalnızca CPU; prototip çalışır durumda. |
| 2 | **Analitik / AI katkısı:** CRUD ötesinde model var mı? | Derin öğrenme ile tespit ve takip, projektif geometri ile kalibrasyon, trafik akış teorisi, EKK model uydurma ve istatistiksel tutarlılık testleri. |
| 3 | **İnsan kontrolü ve etik:** Yapay zekâ yanılınca ne oluyor? | Altı ayrı güven kontrolü (sabitleme, kamera hareketi, örneklem, makul hız, iki hız tahmininin tutarlılığı, yön tutarlılığı), insan onay ekranı, kural tabanlı açıklama, plaka bulanıklaştırma ve kişisel veri işlenmemesi. |
| 4 | **Ölçülebilirlik:** Somut başarı ölçütü var mı? | 7 ölçülebilir hedef (Bölüm 10); test raporu tek komutla yeniden üretilebilir. |
| 5 | **Sürdürülebilirlik:** Yarışma veya projeye taşınabilir mi? | TÜBİTAK 2209-A ve TEKNOFEST Ulaşımda Yapay Zekâ için uygun; modüler, test edilmiş ve belgelenmiş kod tabanı. |

---

# EK. Ön Sonuçlar (Prototip Çıktısı)

Aşağıdaki sonuçlar prototipin 60 saniyelik test videosu (1798 kare, 1920×1080) üzerindeki tam çalıştırmasından alınmıştır. Sistem bir videonun en fazla ilk 60 saniyesini analiz eder. Tüm sayılar `python analiz.py` ve `python araclar/degerlendir.py` komutlarıyla yeniden üretilebilir; ayrıntılar `belgeler/TEST_RAPORU.md` dosyasındadır.

**Otomatik kalibrasyon.** Kalibrasyon, 31 hizalanmış karenin medyanından elde edilen araçsız yol görüntüsünde kullanıcı müdahalesi olmadan yapılmıştır. Video dört ayrık parçaya bölünüp her parça bağımsız kalibre edildiğinde parametrelerin göreli standart sapması en çok %0,7'dir. Geliştirme sırasında bir parçada kesikli çizgi periyodunun iki katı okunduğu (harmonik hatası) görülmüş; periyot skoru, bölünmüş çizgilerin ürettiği sahte ölçümlerden etkilenmeyecek biçimde yeniden tasarlanmış ve bu durum için birim testi eklenmiştir.

![Otomatik kalibrasyon: kaçış noktası, şerit sınırları ve metre çizgileri](gorseller/kalibrasyon.jpg)

**Genelleme testi.** Sistem, geliştirmede hiç kullanılmamış beş videoda (İngiltere, Avrupa ve ABD; köprüden, elde ve dronla çekim; serbest ve sıkışık akış) videoya özel hiçbir ayar yapılmadan çalıştırılmıştır. Trafik yönü, İngiltere'deki soldan akan trafik dahil, her videoda doğru bulunmuştur. Virajlı Avrupa otoyolunda viraj otomatik bulunmuş ve şeritler eğri yerleştirilmiştir. Köprüden sabit çekimlerde ortanca hızlar 96–109 km/sa çıkmıştır; İngiltere videosunda kamyonlar dış şeritte yaklaşık 90 km/sa ile ölçülmüştür, bu değer o ülkedeki kamyon hız sınırlayıcısıyla uyumludur. Görüntü sabitleme beş videonun hepsinde %100 başarılıdır. Dron videosunda (ilerleyen kamera) şeritler boyalı çizgilerde kalır ve ortanca hız 51 km/sa ölçülür; ölçek kesikli çizgilerin elle ölçümüyle %5 içinde uyuşur. Ancak sayım çizgisi kamerayla ilerlediği için akım kameraya göredir; sıkışık trafikte (dur-kalk akış) de hız ipucu çalışmaz. Bu iki videoda hiçbir pencere güven kontrolünden geçmez ve sistem sonuçları kendisi güvenilmez olarak işaretler. Model karşılaştırmasında (referans YOLOv8x) ortalama F1 YOLOv8n için 0,79, YOLOv8s için 0,86, YOLOv8m için 0,87'dir. Ayrıntılar `belgeler/GENELLEME_RAPORU.md` dosyasındadır.

**Görüntü sabitleme.** Karelerin tamamı (%100) referans kareye başarıyla hizalanmıştır. Kamera merkezinin referansa göre medyan kayması 175 pikseldir; buna rağmen metre cinsinden tanımlanan sayım çizgileri yol üzerinde aynı yerde kalmaktadır. İki aşamalı hizalama (ORB + Lucas–Kanade) ile çizgilerin kareden kareye titremesi 9,2 pikselden 0,8 piksele inmiştir.

![İşaretli video karesi (14. sn): hız ve şerit etiketleri, sayım çizgileri, kuşbakışı harita](gorseller/isaretli_kare_14s.jpg)

**Trafik sonuçları.**

| Gösterge | Gelen yön | Giden yön |
|---|---|---|
| Araç sayısı | 60 | 74 |
| Akım (BAE/sa/şerit) | 915 | 1185 |
| Yoğunluk (BAE/km/şerit) | 8,5 | 10,9 |
| Hizmet düzeyi (HCM) | B | B |
| Ortalama hız / v85 (km/sa) | 105 / 115 | 99 / 109 |
| 113 km/sa sınırını aşan | %22 | %7 |
| 2 saniyeden kısa takip | %32 | %40 |

Ayrıca 4 şerit değiştirme tespit edilmiş, ters yön ve duran araç olayı görülmemiştir.

![Araç izlerinin yol düzlemindeki görünümü; sekiz düz şerit kolonu kalibrasyonun doğruluğunu gösterir](gorseller/kusbakisi_izler.png)

**Araç rengi.** 134 aracın 133'ünde renge karar verilmiş, 1 araç oyları yetersiz veya dağınık olduğu için “belirsiz” bırakılmıştır. Dağılım: siyah %61, gri/gümüş %19, beyaz %13, kırmızı %8. Asfalt çok açık ve araçların çoğu gölgede kalan yanlarından görüldüğü için koyu gri ve lacivert araçların bir kısmının siyaha kaydığı gözlenmiştir. İnsan etiketleriyle renk doğruluğu ölçümü bu dönemin kapsamı dışında bırakılmıştır; bunun için hazırlanan kör etiketleme aracı (`araclar/renk_etiketle.py`) gelecek çalışmada kullanılabilir.

![Renk tanıma örnekleri: her renkten oy payı en yüksek dört otomobil (plaka bölgeleri gizli)](gorseller/renk_ornekleri.png)

**Kendi kendini denetleyen ölçüm.** İki bağımsız hız tahmini (v = q/k ve araç izlerinden regresyon) 8 pencerede ortalama %6,8 farkla uyuşmaktadır (hedef ≤ %15; en büyük fark %11,1). Pencerelerin hepsi güven kontrolünden geçmiştir. Ölçülen 2 saniyeden kısa takip oranları (%32 / %40), Poisson geliş modelinin beklentisine (%39 / %46) yakındır.

![İki bağımsız hız tahmininin karşılaştırması](gorseller/hiz_tutarliligi.png)

**Başarı ölçütlerinin durumu.**

| Ölçüt | Hedef | Sonuç | Durum |
|---|---|---|---|
| Araç tespit doğruluğu (F1) | ≥ 0,75 | 0,79 (YOLOv8n); 0,87 (YOLOv8m) | Karşılandı |
| Genelleme (5 yeni video) | ayarsız çalışma, doğru yön | 5 / 5 çalıştı, yön 5 / 5 doğru; 2 videoda sonuçlar güvenilmez işaretlendi | Karşılandı |
| Renk kararı | ≥ %90 | %99 (133 / 134) | Karşılandı |
| İki hız tahmininin uyumu | ≤ %15 | %6,8 | Karşılandı |
| Görüntü sabitleme başarısı | ≥ %95 | %100 | Karşılandı |
| Kalibrasyon tekrarlanabilirliği | ≤ %5 | en çok %0,7 | Karşılandı |
| Birim testleri | %100 | 77 / 77 | Karşılandı |
| İşlem hızı (CPU) | ≥ 10 kare/sn | 640 pikselde ≈10 kare/sn; otomatik seçilen 1280 pikselde 6,7 kare/sn | Kısmen |

OpenVINO ile dışa aktarılan model, yalnız çıkarım aşamasında PyTorch'a göre 1,51 kat hızlıdır (43,1 / 28,6 kare/sn) ve karelerin %97'sinde aynı sayıda araç tespit eder.
