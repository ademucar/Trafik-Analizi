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

AKIŞ, bir yol kamerasının videosunu alır ve trafik mühendislerinin kullandığı büyüklükleri (akım, yoğunluk, hız, hizmet düzeyi) ve sürüş güvenliği göstergelerini (hız sınırı aşımı, takip mesafesi, şerit değiştirme, ters yön, duran araç) otomatik olarak üretir. Ayrıca her aracın rengini tanır. Sistem ek donanım ya da elle ölçüm gerektirmez.

## 2. Proje Ekibi ve Görev Dağılımı

Proje **bireysel** olarak yürütülmektedir. Şablondaki teknik rollerin hepsi tek kişi tarafından üstlenilmiştir; her rol bir iş paketine ve kod modülüne karşılık gelir.

| Rol | Sorumlu | Sorumluluk (tek cümle) | İlgili modül |
|---|---|---|---|
| Veri toplama ve ön işleme | Adem Uçar | Video verisinin temini, kare örnekleme, arka plan modeli ve görüntü sabitleme. | `kamera.py`, `kalibrasyon.py` |
| Bilgisayarlı görü / ML akışı | Adem Uçar | YOLOv8 tespit ve ByteTrack takip hattının kurulması, OpenVINO ile hızlandırma denemesi. | `analizci.py`, `araclar/hizlandir.py` |
| Matematiksel model | Adem Uçar | Kaçış noktası kalibrasyonu, q–k–v bağıntıları, Greenshields EKK, HCM hizmet düzeyi. | `trafik_modeli.py`, `sayim.py`, `ozet.py` |
| Arayüz / backend | Adem Uçar | Masaüstü uygulaması, komut satırı aracı ve çıktı dosya biçimleri. | `uygulama.py`, `analiz.py` |
| Test ve doğrulama | Adem Uçar | Birim testleri, hiç görülmemiş videolarda genelleme testi, model karşılaştırması ve otomatik test raporu. | `testler/`, `araclar/genelleme_testi.py`, `araclar/degerlendir.py` |

## 3. Proje Konusu ve Teknik Odak

**Anahtar kavramlar:** Bilgisayarlı Görü (nesne tespiti ve çoklu nesne takibi) · Projektif Geometri (homografi, kaçış noktası) · Trafik Akış Teorisi (matematiksel modelleme ve en küçük kareler).

Şablonda sayılan üç bileşenin üçü de projede yer almaktadır:

| Şablondaki bileşen | AKIŞ'taki karşılığı |
|---|---|
| Makine Öğrenmesi | YOLOv8n derin öğrenme modeli ile araç tespiti ve sınıflandırma (otomobil, kamyon, otobüs, motosiklet); ByteTrack ile kareler arası kimlik takibi |
| Görüntü İşleme | İki aşamalı görüntü sabitleme (ORB + RANSAC kaba homografi, Lucas–Kanade optik akışla alt piksel inceltme); ortanca (medyan) arka plan modeli; morfolojik (black-hat) filtreyle şerit çizgisi tespiti; HSV renk uzayında sarı çizgi segmentasyonu; asfalta göre beyaz dengesi düzeltmesi ve iz boyunca oylamayla araç rengi tanıma |
| Matematiksel Modelleme / Optimizasyon | Kaçış noktasına dayalı piksel→metre dönüşümü; kesikli çizgi periyodundan ölçek kestirimi; trafik akışının temel bağıntısı $q = k \cdot v$; Greenshields modelinin EKK ile kalibrasyonu; HCM hizmet düzeyi; Poisson geliş modeli |

## 4. Proje Fikri Nereden Geldi? (Problem ve İhtiyaç)

Daha önce hazırladığım basit bir trafik videosu analiz programı her karedeki araçları sayıp en yoğun şeridi gösteriyordu. Bu programda üç temel eksik vardı:

1. **Aynı araç defalarca sayılıyordu.** Kare başına kutu saymak, yoldan gerçekte kaç aracın geçtiğini (akım) vermiyordu.
2. **Fiziksel birim yoktu.** Ölçümler piksel cinsinden olduğu için hız, yoğunluk ve takip mesafesi hesaplanamıyordu.
3. **Kamera hareketi ölçümü bozuyordu.** Elde çekilmiş videoda kamera 200 pikselden fazla kayıyor ve sabit çizilen şerit bölgeleri yolun dışına çıkıyordu.

Uygulamada da trafik verisi toplamak pahalı ve sınırlıdır. Sayım istasyonları ve yola gömülü döngü dedektörleri yalnızca belirli noktalarda bulunur; kurulumları yol kesmeyi ve bakım gerektirir. Elle sayım çok emek ister ve hıza dair bilgi vermez. Navigasyon uygulamaları trafiği renklerle gösterir, ancak şerit bazında sayım, araç sınıfı, takip mesafesi veya hizmet düzeyi bilgisi vermez. Hazır nesne tespiti örnekleri ise çoğunlukla ekrandaki kutuları sayar; kalibrasyon yapmaz, kamera hareketinden etkilenir ve ölçümlerini denetlemez.

Bu çalışmada ele alınan eksik, sıradan bir kamera videosundan kurulum gerektirmeden metre cinsinden ölçüm yapan, kendini kalibre eden ve sonuçlarının güvenilirliğini kendisi denetleyen bir trafik ölçüm aracıdır.

## 5. Projenin Amacı, Hedef Kitlesi ve Kapsam Sınırı

**Amaç:** Tek bir yol videosundan, elle nokta işaretleme veya ek donanım olmadan yön ve şerit bazında sayım, akım, yoğunluk, ortalama hız, hizmet düzeyi, sürüş güvenliği göstergeleri ve araç rengi üreten; ölçümlerinin güvenilirliğini kendisi denetleyip şüpheli olanları kullanıcı onayına sunan çalışan bir prototip geliştirmektir.

**Hedef kitle:**

- Belediyelerin ulaşım ve trafik birimleri (geçici sayım noktaları, yol çalışması öncesi/sonrası kıyas)
- Trafik ve ulaştırma mühendisliği öğrencileri ve araştırmacılar (ders uygulaması, saha verisi)
- Karayolu ve otoyol işletmecileri (hizmet düzeyi izleme, güvenlik analizi)
- Trafik güvenliği eğitimi veren kurumlar (takip mesafesi ve hız davranışının görselleştirilmesi)

**Kapsam içi:** Gündüz ve kuru havada, kameranın yol doğrultusuna baktığı otoyol ve bölünmüş yol videoları; kaydedilmiş videonun en fazla ilk 60 saniyesinin analizi; yalnızca CPU ile çalışma; Türkçe arayüz ve rapor.

**Kapsam dışı:** Plaka okuma, yüz veya kişi tanıma; ceza/delil amaçlı hız ölçümü; kavşak sinyal kontrolü; gece, yağmur ve sis koşulları; canlı yayın akışında gerçek zamanlı çalışma (gelecek çalışma); keskin ya da yönü değişen virajlar.

## 6. Özgün Değer ve Çalışma Mantığı (Sistem Akışı)

**Sistem akışı:**

> **Video** → **Görüntü sabitleme** (ORB + RANSAC, Lucas–Kanade) → **YOLOv8 tespit + ByteTrack takip** → **Genel otomatik kalibrasyon** (piksel → metre) → **Sayım · hız · şerit · takip aralığı · anomali** → **Trafik akış modeli** ($q = k \cdot v$, Greenshields, HCM) → **Güven/uyumluluk kontrolü** → **İnsan incelemesi** → **Masaüstü uygulaması ve rapor**

**Projenin özgün yönleri:**

1. **Her videoda ayarsız çalışan kalibrasyon.** Kullanıcıdan nokta işaretlemesi ya da videoya özel ayar istenmez. Kaçış noktası araç izlerinden ve şerit çizgilerinden, trafik yönü araçların hareketinden, şerit sayısı ve yanal ölçek (3,65 m şerit) çizgilerin eşit aralığından, boyuna ölçek ise kesikli çizgilerin tekrar periyodundan bulunur. Kesikli çizgi ölçüleri ülkeden ülkeye değiştiği için (ABD 12,19 m, İngiltere 9 m, Avrupa 12 m, Fransa 13 m, Almanya 18 m) standart, sarı kenar çizgisine ve araçların serbest akış hızına bakılarak seçilir. Yol virajlıysa şeritler eğri olarak yerleştirilir. Kalibrasyon araçsız yol görüntüsü üzerinde yapılır ve kendi güven düzeyini (yüksek, orta, düşük) raporlar. Yöntem, geliştirmede kullanılmamış altı videoda denenmiştir.
2. **Kamera hareketine dayanıklılık.** Her kare ilk kareye homografiyle hizalanır. Ölçüm çizgileri metre cinsinden tanımlandığı için kamera oynasa da yol üzerinde aynı yerde kalır.
3. **Ölçümlerin kendi içinde denetlenmesi.** Ortalama hız iki bağımsız yoldan hesaplanır: $v = q/k$ bağıntısı ve araç izlerinden regresyon. İki tahmin uyuşmadığında, görüntü sabitleme başarısız olduğunda, araç sayısı az kaldığında veya hız makul aralığın dışına çıktığında ilgili 15 saniyelik pencere güvenilmez olarak işaretlenir.
4. **Kullanıcı onayı.** Güven kontrolünden geçemeyen pencereler uygulamada kullanıcıya gösterilir. Kullanıcının onay ve ret kararları `inceleme.csv` dosyasına kaydedilir.
5. **Kural tabanlı yorum.** Uygulamadaki Türkçe yorumlar bir dil modeliyle yazılmaz; ölçülen sayılardan sabit kurallarla üretilir ve “otomatik yorum” başlığıyla gösterilir.
6. **Işığa uyum sağlayan renk tanıma.** Tek bir karedeki renk gölge, cam ve yansıma nedeniyle yanıltıcı olabilir. AKIŞ asfaltı renksiz kabul ederek her karede ışık dengesini düzeltir, yalnızca aracın gövde bölgesine bakar ve rengi aracın görüldüğü bütün uygun karelerdeki oylamayla belirler. Oylar yetersiz veya dağınıksa sonuç “belirsiz” olarak bırakılır.
7. **Gizlilik.** Sistem plaka veya yüz tanımaz ve kimlik saklamaz. Paylaşılan işaretli videoda ve kaydedilen araç görüntülerinde yakın araçların plaka bölgesi bulanıklaştırılır.

## 7. Proje İçin Neler Gerekli? (Veri, Araçlar ve Etik Sınırlar)

**Yazılım ve modeller (tamamı ücretsiz / açık kaynak):**

| Bileşen | Seçim | Gerekçe |
|---|---|---|
| Programlama dili | Python 3.10+ | Bilgisayarlı görü ve bilimsel hesaplama ekosistemi |
| Tespit modeli | YOLOv8n (COCO ön eğitimli, Ultralytics) | CPU'da gerçek zamana yakın hız, 4 araç sınıfı |
| Takip | ByteTrack | Düşük güvenli tespitleri de kullanarak kimlik sürekliliği |
| Görüntü işleme | OpenCV | ORB, RANSAC, homografi, Lucas–Kanade optik akış, morfoloji |
| Hızlandırma (isteğe bağlı) | OpenVINO | Intel CPU'da ek donanım olmadan hızlanma |
| Hesaplama / veri | NumPy, pandas | EKK, istatistik, CSV/JSON çıktılar |
| Arayüz | Tkinter (Python ile gelir) | Tarayıcı gerektirmeyen masaüstü penceresi |
| Video çıktısı | imageio-ffmpeg (H.264) | Her oynatıcıda açılan işaretli video |
| Test | pytest | Birim testleri ve sentetik doğrulama |
| Sürüm kontrolü | Git / GitHub | Kod deposu ve dokümantasyon |

Veritabanı yerine her analiz için düz dosya (CSV + JSON) kullanılmıştır. Bu sayede sonuçlar Excel, Python veya başka bir araçla doğrudan açılabilir ve tekrarlanabilir.

**Veri kaynakları:**

- **Test videosu:** 60 saniye, 1920×1080, 29,97 kare/sn; iki yönlü, yön başına 4 şeritli otoyol; köprü üzerinden elde tutulan kamera.
- **Model eğitim verisi:** COCO veri seti üzerinde ön eğitimli ağırlıklar (yeniden eğitim yapılmamıştır).
- **Genelleme verisi:** Geliştirmede kullanılmamış altı otoyol videosu (İngiltere, Avrupa, Almanya, ABD; Pexels, ücretsiz lisans; kaynaklar `videolar/README.md`).
- **Mühendislik referansları:** Highway Capacity Manual (HCM) hizmet düzeyi eşikleri ve ağır taşıt eşdeğerleri; ABD (MUTCD), İngiltere (Traffic Signs Manual) ve Avrupa ülkelerinin şerit genişliği ve kesikli çizgi ölçüleri.

**Etik, KVKK ve sorumlu yapay zekâ:**

- Sistem **kişisel veri işlemez**: plaka okuma, yüz tanıma veya kişi takibi yoktur. İz numaraları yalnızca video içinde geçerli olan anonim sayılardır.
- Paylaşılan işaretli videoda yakın araçların **plaka bölgesi bulanıklaştırılır**.
- Uygulamanın sonuç ekranında sonuçların **yapay zekâ tahmini** olduğu ve **resmî ölçüm veya hukuki delil yerine kullanılamayacağı** belirtilir; hız değerleri ceza amaçlı kullanılamaz.
- Ölçüm belirsizliği (kalibrasyon tekrarlanabilirliği ve iki hız tahmininin farkı) raporlanır.
- Güven kontrolünden geçemeyen ölçümler kullanıcı onayına sunulur.

## 8. Yapılacak Faaliyetler (Temel İş Paketleri)

**İP-1 Hazırlık ve Veri**

- Benzer çalışmaların incelenmesi: kutu sayan basit örnek programlar, döngü dedektörleri, kalibrasyon gerektiren ticari video sayım sistemleri.
- Test videosunun incelenmesi: yön başına 4 şerit, kameranın referansa göre ortanca 175 piksel kayması, serbest akış koşulları.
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

- Masaüstü uygulaması: video seçme, süre seçimi, canlı önizleme; yön bazında sonuçlar, şeritlere göre araç sayıları, renk dağılımı, kullanıcı incelemesi ve otomatik yorum.
- Kuşbakışı harita ve plaka bulanıklaştırmalı işaretli video; kural tabanlı Türkçe yorum.
- OpenVINO ile model çıkarımını hızlandırma denemesi.
- **Çıktı:** uçtan uca kullanılabilir prototip uygulama.

**İP-4 Pilot Test ve Değerlendirme**

- Genelleme testi (farklı ülke ve çekim tipinden altı videoda ayarsız çalışma); araç tespit doğruluğu (YOLOv8 n/s/m, referans YOLOv8x); iki bağımsız hız tahmininin uyumu; takip aralıklarının Poisson modeliyle uyumu; kalibrasyonun ayrık kare kümeleriyle tekrarlanabilirliği; işlem hızı.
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
| 6. hafta | İP-3: Arayüz ve entegrasyon | Masaüstü uygulaması, kuşbakışı, işaretli video, OpenVINO | Kullanılabilir prototip uygulama |
| 7. hafta | İP-4: Pilot test | Altı yeni videoda genelleme testi, model karşılaştırması, tutarlılık ve tekrarlanabilirlik testleri | Test bulguları, hata analizi |
| 8. hafta | Kapanış | İyileştirmeler, test raporu, GitHub dokümantasyonu, sunum | Nihai prototip, kod deposu, sunum |

**Risk planı:**

| # | Risk | Olasılık / etki | B planı |
|---|---|---|---|
| R1 | **Kamera hareketi kalibrasyonu ve ölçüm çizgilerini bozar** (videoda gözlendi: ortanca 175 px kayma) | Yüksek / kritik | Her karenin iki aşamalı homografiyle (ORB + RANSAC kaba, Lucas–Kanade ince) referansa hizalanması (uygulandı; çizgi titremesi 9,2 px'ten 0,8 px'e indi). Hizalama başarısız olursa son geçerli homografi kullanılır ve pencere kullanıcı incelemesine düşer. |
| R2 | **Otomatik kalibrasyonun yanlış ölçek bulması** (araçlar çizgileri örter, harmonik belirsizlik, ülkeye göre farklı çizgi standardı) | Orta / kritik | Araçsız ortanca arka plan üzerinde kalibrasyon, harmonik dirençli periyot araması ve çizgi standardının sarı kenar / serbest akış hızıyla seçimi (uygulandı); kalibrasyon güven düzeyini raporlar. Sıkışık trafikte hız ipucu zayıf olduğundan güven düşük işaretlenir. B planı: `kalibrasyon.json` dosyasının bilinen iki mesafe ile elle düzeltilmesi. Ölçek hatası, iki bağımsız hız tahmininin uyumsuzluğundan otomatik fark edilir. |
| R3 | CPU'da işlem hızının düşük kalması | Orta / orta | OpenVINO ile model çıkarımında 1,51 kat hızlanma ölçüldü; yüksek kare hızlı videolarda kare atlanır; analiz en fazla 60 saniyeyle sınırlıdır. |
| R4 | Örtüşen araçlarda kimlik değişimi ve çift sayım | Orta / orta | İz başına tek sayım, çizgide titreşim koruması; şüpheli geçişlerin işaretlenmesi; B planı: BoT-SORT takipçisine geçiş. |
| R5 | Videonun yalnızca serbest akış içermesi (model kalibrasyonu için dar yoğunluk aralığı) | Yüksek / düşük | Greenshields uyumunun R² ile raporlanması ve sınırlılık olarak belirtilmesi; gelecekte zirve saat videoları. |

## 10. Beklenen Çıktılar ve Gelecek Potansiyeli

**Teslim edilecek somut çıktılar:**

| Çıktı | Açıklama |
|---|---|
| Çalışan prototip | `BASLAT.bat` ile tarayıcısız masaüstü uygulaması; `python analiz.py` ile komut satırı |
| Kod deposu | Modüler Python paketi (`akis/`), birim testleri, README, kurulum dosyası |
| Test ve doğruluk raporu | `belgeler/TEST_RAPORU.md`, `araclar/degerlendir.py` ile otomatik üretilir |
| Analiz çıktıları | CSV/JSON veri dosyaları, işaretli video, kalibrasyon görseli |
| Sunum | PowerPoint sunumu ve uygulama gösterimi |

**Başarı ölçütleri:**

| Ölçüt | Hedef | Nasıl ölçülür |
|---|---|---|
| Araç tespit doğruluğu | F1 ≥ 0,75 | Her saniyeden bir karede referans modelle (YOLOv8x, 1280 piksel) kıyas |
| Genelleme | Hiç görülmemiş videolarda ayarsız çalışma, trafik yönünün doğru bulunması | `araclar/genelleme_testi.py` |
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
| 3 | **İnsan kontrolü ve etik:** Yapay zekâ yanılınca ne oluyor? | Altı ayrı güven kontrolü (sabitleme, kamera hareketi, örneklem, makul hız, iki hız tahmininin tutarlılığı, yön tutarlılığı), uygulamada kullanıcı onayı, kural tabanlı yorum, plaka bulanıklaştırma; kişisel veri işlenmez. |
| 4 | **Ölçülebilirlik:** Somut başarı ölçütü var mı? | 7 ölçülebilir hedef (Bölüm 10); test raporu tek komutla yeniden üretilebilir. |
| 5 | **Sürdürülebilirlik:** Yarışma veya projeye taşınabilir mi? | TÜBİTAK 2209-A ve TEKNOFEST Ulaşımda Yapay Zekâ için uygun; modüler, test edilmiş ve belgelenmiş kod tabanı. |

---

# EK. Ön Sonuçlar (Prototip Çıktısı)

Aşağıdaki sonuçlar prototipin 60 saniyelik test videosu (1798 kare, 1920×1080) üzerindeki tam çalıştırmasından alınmıştır. Sistem bir videonun en fazla ilk 60 saniyesini analiz eder. Tüm sayılar `python analiz.py` ve `python araclar/degerlendir.py` komutlarıyla yeniden üretilebilir; ayrıntılar `belgeler/TEST_RAPORU.md` dosyasındadır.

**Otomatik kalibrasyon.** Kalibrasyon, hizalanmış 31 karenin ortancasından elde edilen araçsız yol görüntüsünde kullanıcı müdahalesi olmadan yapılmıştır. Video dört ayrık parçaya bölünüp her parça bağımsız kalibre edildiğinde parametrelerin göreli standart sapması en çok %0,7'dir. Geliştirme sırasında bir parçada kesikli çizgi periyodunun iki katı bulunmuş; periyot puanlaması bu hatayı önleyecek biçimde düzeltilmiş ve bu durum için birim testi eklenmiştir.

![Otomatik kalibrasyon: kaçış noktası, şerit sınırları ve metre çizgileri](gorseller/kalibrasyon.jpg)

**Genelleme testi.** Sistem, geliştirmede hiç kullanılmamış altı videoda (İngiltere, Avrupa, Almanya ve ABD; köprüden, elde ve üstgeçitten çekim; serbest ve sıkışık akış) videoya özel hiçbir ayar yapılmadan çalıştırılmıştır. Trafik yönü, İngiltere'deki soldan akan trafik dahil, her videoda doğru bulunmuştur. Virajlı Avrupa otoyolunda viraj otomatik bulunmuş ve şeritler eğri yerleştirilmiştir. Köprüden sabit çekimlerde ortanca hızlar 96–109 km/sa çıkmıştır; İngiltere videosunda kamyonlar dış şeritte yaklaşık 90 km/sa ile ölçülmüştür, bu değer o ülkedeki kamyon hız sınırlayıcısıyla uyumludur. Almanya videosunda sistem Alman otoyollarının 18 m'lik kesikli çizgi ölçüsünü kendisi seçmiş, ortanca hız 129 km/sa ölçülmüştür. Görüntü sabitleme videoların hepsinde karelerin en az %97'sinde başarılıdır. Kameranın yola üstgeçitten dik baktığı ABD videosunda şeritler doğru çizilmiş, ancak yeterli kesikli çizgi görünmediği için ölçek bulunamamış ve hızlar hatalı çıkmıştır; sıkışık trafikte (dur-kalk akış) de hız ipucu çalışmaz. Bu iki videoda hiçbir pencere güven kontrolünden geçmez ve sistem sonuçları kendisi güvenilmez olarak işaretler. Model karşılaştırmasında (referans YOLOv8x) ortalama F1 YOLOv8n için 0,81, YOLOv8s için 0,85, YOLOv8m için 0,86'dır. Ayrıntılar `belgeler/GENELLEME_RAPORU.md` dosyasındadır.

**Görüntü sabitleme.** Karelerin tamamı (%100) referans kareye başarıyla hizalanmıştır. Kamera merkezinin referansa göre ortanca kayması 175 pikseldir; buna rağmen metre cinsinden tanımlanan sayım çizgileri yol üzerinde aynı yerde kalmaktadır. İki aşamalı hizalama (ORB + Lucas–Kanade) ile çizgilerin kareden kareye titremesi 9,2 pikselden 0,8 piksele inmiştir.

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

**Araç rengi.** 134 aracın 133'ünde renge karar verilmiş, 1 araç oyları yetersiz veya dağınık olduğu için “belirsiz” bırakılmıştır. Dağılım: siyah %61, gri/gümüş %19, beyaz %13, kırmızı %8. Asfalt çok açık ve araçların çoğu gölgede kalan yanlarından görüldüğü için koyu gri ve lacivert araçların bir kısmı siyah olarak sınıflanmıştır. Renk doğruluğunun insan etiketleriyle ölçülmesi bu dönemin kapsamı dışında bırakılmıştır.

![Renk tanıma örnekleri: her renkten oy payı en yüksek dört otomobil (plaka bölgeleri gizli)](gorseller/renk_ornekleri.png)

**Ölçümlerin iç tutarlılığı.** İki bağımsız hız tahmini (v = q/k ve araç izlerinden regresyon) 8 pencerede ortalama %6,8 farkla uyuşmaktadır (hedef ≤ %15; en büyük fark %11,1). Pencerelerin hepsi güven kontrolünden geçmiştir. Ölçülen 2 saniyeden kısa takip oranları (%32 / %40), Poisson geliş modelinin beklentisine (%39 / %46) yakındır.

![İki bağımsız hız tahmininin karşılaştırması](gorseller/hiz_tutarliligi.png)

**Başarı ölçütlerinin durumu.**

| Ölçüt | Hedef | Sonuç | Durum |
|---|---|---|---|
| Araç tespit doğruluğu (F1) | ≥ 0,75 | 0,81 (YOLOv8n); 0,86 (YOLOv8m) | Karşılandı |
| Genelleme (6 yeni video) | ayarsız çalışma, doğru yön | 6 / 6 çalıştı, yön 6 / 6 doğru; 2 videoda sonuçlar güvenilmez işaretlendi | Karşılandı |
| Renk kararı | ≥ %90 | %99 (133 / 134) | Karşılandı |
| İki hız tahmininin uyumu | ≤ %15 | %6,8 | Karşılandı |
| Görüntü sabitleme başarısı | ≥ %95 | %100 | Karşılandı |
| Kalibrasyon tekrarlanabilirliği | ≤ %5 | en çok %0,7 | Karşılandı |
| Birim testleri | %100 | 76 / 76 | Karşılandı |
| İşlem hızı (CPU) | ≥ 10 kare/sn | 640 pikselde ≈10 kare/sn; otomatik seçilen 1280 pikselde 6,7 kare/sn | Kısmen |

OpenVINO ile dışa aktarılan model, yalnız çıkarım aşamasında PyTorch'a göre 1,51 kat hızlıdır (43,1 / 28,6 kare/sn) ve karelerin %97'sinde aynı sayıda araç tespit eder.
