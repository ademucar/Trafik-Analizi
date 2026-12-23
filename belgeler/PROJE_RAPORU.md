# AKIŞ: Akıllı Kamera ile İzleme ve Şerit Analizi

Yapay zekâ destekli, video tabanlı otoyol trafik akışı, hız ve sürüş güvenliği analiz sistemi

![](gorseller/isaretli_kare_45s.jpg)

**PROJE RAPORU**

| | |
|---|---|
| Ders | Sembolik Hesaplama |
| Öğretim üyesi | Doç. Dr. Ahmet Faruk ASLAN |
| Hazırlayan | Adem Uçar |
| Öğrenci no | 821620241069 |
| Teslim tarihi | 19 Aralık 2026 |

---

# 1. Proje İsmi ve Kısa Adı

Projenin adı Yapay Zekâ Destekli Video Tabanlı Otoyol Trafik Akışı, Hız ve Sürüş Güvenliği Analiz Sistemi'dir. Kısa adı olan **AKIŞ**, “**A**kıllı **K**amera ile **İ**zleme ve **Ş**erit Analizi” ifadesinden gelir. Sistem bir yol videosundaki araçları sayar; hızlarını, şeritlerini, takip mesafelerini ve renklerini bulur, yolun trafik durumunu değerlendirir.

# 2. Proje Ekibi ve Görev Dağılımı

Proje bireyseldir; bütün görevler Adem Uçar tarafından yürütülmüştür.

| Görev | Sorumluluk |
|---|---|
| Veri toplama ve ön işleme | Videoların bulunması, görüntünün sabitlenmesi ve araçsız yol görüntüsünün çıkarılması |
| Yapay zekâ ve matematiksel model | Araç tespiti ve takibi, otomatik kalibrasyon, hız ve trafik akış hesapları |
| Arayüz geliştirme | Masaüstü uygulaması, komut satırı aracı ve işaretli çıktı videosu |
| Test ve doğrulama | Birim testleri, yeni videolarla deneme ve model karşılaştırması |

# 3. Proje Konusu ve Teknik Odak

Proje üç alana dayanır: bilgisayarlı görü, projektif geometri ve trafik akış teorisi. Şablonda istenen bileşenlerden üçü projede yer alır:

- Makine öğrenmesi: Araçlar YOLOv8n modeliyle bulunur, ByteTrack ile kareler boyunca izlenir.
- Görüntü işleme: Kareler ORB, RANSAC ve Lucas–Kanade yöntemleriyle hizalanır; şerit çizgileri ve araç renkleri görüntüden çıkarılır.
- Matematiksel modelleme: Piksel ile metre arasındaki ilişki, hızlar ve trafik akış büyüklükleri geometri, en küçük kareler ve $q = k \cdot v$ bağıntısıyla hesaplanır.

# 4. Proje Fikri Nereden Geldi? (Problem ve İhtiyaç)

Bir yolun durumu akım (q, araç/saat), yoğunluk (k, araç/km) ve ortalama hız (v) ile ifade edilir. Bu değerler çoğunlukla sayım istasyonları ve yola gömülü dedektörlerle ölçülür. Bu cihazlar pahalıdır ve yalnızca belirli noktalarda bulunur. Elle sayım uzun sürer ve hız ölçümüne imkân vermez. Navigasyon uygulamaları trafiği renklerle gösterir, ancak şerit bazında sayım ya da takip mesafesi vermez.

Proje fikri, daha önce hazırladığım basit bir programın eksiklerinden doğdu. Program her karedeki araç kutularını saydığı için aynı aracı defalarca sayıyordu. Ölçümler piksel cinsinden olduğundan hız ve yoğunluk hesaplanamıyordu. Kamera oynadığında da elle çizilen şerit bölgeleri yolun dışına kayıyordu.

# 5. Projenin Amacı, Hedef Kitlesi ve Kapsam Sınırı

**Amaç.** Tek bir kamera videosundan, kullanıcıdan nokta işaretlemesi veya ayar istemeden, metre cinsinden trafik ölçümleri üretmek ve bu ölçümlerin güvenilir olup olmadığını denetlemektir.

**Hedef kitle.** Belediyelerin ulaşım birimleri, yol işletmecileri, ulaştırma mühendisliği öğrencileri ve araştırmacılar ile trafik güvenliği eğitimi veren kurumlardır.

**Kapsam.** Gündüz ve kuru havada, sabit ya da elde tutulan kamerayla çekilmiş otoyol ve bölünmüş yol videoları analiz edilir. Bir videonun en fazla ilk 60 saniyesi işlenir.

**Kapsam dışı.** Plaka ve yüz tanıma, ceza amaçlı hız ölçümü, kavşaklar, keskin virajlar, gece ve yağmur görüntüleri ile sürekli ilerleyen (dron) kameralar kapsam dışındadır.

# 6. Özgün Değer ve Çalışma Mantığı (Sistem Akışı)

> Video → Sabitleme → Tespit, takip → Kalibrasyon → Ölçüm → Akış modeli → Güven kontrolü → Kullanıcı ekranı

Projenin özgün yönleri, kalibrasyonun her videoda ayarsız yapılması, ölçümlerin iki ayrı hız hesabıyla denetlenmesi ve şüpheli sonuçların kullanıcı onayına sunulmasıdır.

**Görüntü sabitleme.** Her kare ilk kareye önce ORB ve RANSAC ile kaba, sonra Lucas–Kanade optik akışıyla ince olarak hizalanır. Araçlar hizalama sırasında maskelenir. Ana videoda kamera ortanca 175 piksel kaymasına rağmen sayım çizgilerinin titremesi 9,2 pikselden 0,8 piksele inmiştir.

**Otomatik kalibrasyon.** Hizalanmış 31 karenin ortancası alınarak araçlar görüntüden silinir. Görüntüdeki bir $(x, y)$ noktasının yol üzerindeki yeri şu bağıntıyla bulunur:

$$Z = \dfrac{K}{y - y_u}, \qquad X = L\,\dfrac{x - x_k}{y - y_u}$$

Burada $Z$ kameradan uzaklık, $X$ yanal konum, $(x_k, y_u)$ ise yolun ufukta birleştiği kaçış noktasıdır. Bu nokta araç izlerinden ve şerit çizgilerinden bulunur. $L$, şerit genişliği 3,65 m kabul edilerek; $K$, kesikli çizgilerin tekrar aralığından hesaplanır. Bu aralık ülkeye göre değişir (ABD 12,19 m, İngiltere 9 m, Avrupa 12 m, Fransa 13 m, Almanya 18 m). Sistem uygun standardı sarı kenar çizgisine ve araçların serbest akış hızına bakarak seçer. Son adımda her şerit sınırı boyalı çizgi boyunca izlenir; virajlı yolda sınırlar eğri olarak çizilir.

**Ölçümler.** Her araç sayım çizgisini geçtiğinde bir kez sayılır. Hız, aracın yoldaki konumunun zamana göre doğrusal regresyonundan bulunur. Şerit, takip aralığı, şerit değiştirme, ters yön ve duran araç da aynı izlerden çıkarılır. Araç rengi asfaltın parlaklığına göre değerlendirilir ve aracın göründüğü karelerde oylanır; oylar dağınıksa sonuç “belirsiz” bırakılır.

**Trafik akış modeli ve güven kontrolü.** Her 15 saniyelik pencerede akım, yoğunluk, hizmet düzeyi (HCM, A–F) ve Greenshields modeli hesaplanır. Ortalama hız hem $v = q/k$ bağıntısından hem araç izlerinden bulunur. Pencere; sabitleme başarısı, kamera hareketi, araç sayısı, makul hız aralığı, iki hızın uyumu ve araç yönü açısından denetlenir. Kontrolden geçemeyen pencereler kullanıcıya gösterilir.

![Otomatik kalibrasyon sonucu](gorseller/kalibrasyon.jpg) ![İşaretli video karesi](gorseller/isaretli_kare_14s.jpg)

# 7. Proje İçin Neler Gerekli? (Veri, Araçlar ve Etik Sınırlar)

**Yazılım ve modeller.** Python, YOLOv8n, ByteTrack, OpenCV, NumPy, pandas ve Tkinter kullanılmıştır. Hepsi ücretsizdir ve sistem ekran kartı olmadan çalışır. Kod Git ile yönetilir. Veritabanı yerine CSV ve JSON dosyaları kullanılır.

**Veri kaynağı.** Ana test videosu 60 saniyelik, 1920×1080 çözünürlüklü, yön başına dört şeritli bir otoyol görüntüsüdür. Yeni videolarla deneme için Pexels sitesinden ücretsiz lisanslı altı video alınmıştır. YOLOv8n, COCO veri kümesiyle eğitilmiş hazır ağırlıklarla kullanılmış, yeniden eğitilmemiştir.

**Etik ve KVKK.** Sistem plaka veya yüz tanımaz, kimlik bilgisi saklamaz. İşaretli videoda yakın araçların plaka bölgesi bulanıklaştırılır. Uygulamada sonuçların yapay zekâ tahmini olduğu, resmî ölçüm veya hukuki delil yerine kullanılamayacağı belirtilir.

# 8. Yapılacak Faaliyetler (Temel İş Paketleri)

- **İP-1 Hazırlık ve Veri:** Problem tanımlanmış, benzer yöntemler incelenmiş, videolar toplanmış ve sistemin yapısı çizilmiştir.
- **İP-2 Çekirdek Model:** Görüntü sabitleme, araç tespiti ve takibi, otomatik kalibrasyon, hız ve renk ölçümü ile trafik akış modeli kodlanmıştır.
- **İP-3 Arayüz ve Entegrasyon:** Bütün adımlar tek bir masaüstü uygulamasında birleştirilmiştir. Kullanıcı video seçer, analizi canlı izler, sonuçları ve incelenecek pencereleri aynı ekranda görür (Şekil 3).
- **İP-4 Pilot Test ve Değerlendirme:** Sistem 17 durumda denenmiştir: ana video, altı yeni video, farklı biçim ve çözünürlükte altı video (4K, 640×360, dikey, `.mov`, `.avi`, 8 saniyelik) ve dört geçersiz girdi. Geçerli videoların hepsi işlenmiş, geçersiz girdilerde anlaşılır bir hata mesajı verilmiştir.

![Masaüstü uygulamasının sonuç ekranı](gorseller/uygulama.png)

# 9. Proje Takvimi ve Risk Planı (B Planı)

Proje 8 hafta olarak planlanmıştır; haftalık ayrıntı Bölüm 11'deki tabloda verilmiştir. Projeyi durdurabilecek en önemli iki teknik risk ve bunlara karşı hazırlanan B planları şöyledir:

| Risk | Alınan önlem | B planı |
|---|---|---|
| Kamera hareketinin ölçüm çizgilerini kaydırması | Her kare iki aşamada ilk kareye hizalanır. | Hizalama başarısız olursa son geçerli dönüşüm kullanılır ve pencere kullanıcı incelemesine düşer. |
| Otomatik kalibrasyonun yanlış ölçek bulması | Çizgi standardı videodan seçilir, iki hız hesabı karşılaştırılır. | Güven düşük bildirilir; kesikli çizgi aralığı veya kalibrasyon dosyası elle verilebilir. |

# 10. Beklenen Çıktılar ve Gelecek Potansiyeli

**Çıktılar.** Çalışan masaüstü uygulaması, kaynak kod deposu, işaretli demo videosu, test raporu ve sunum hazırlanmıştır. Kod deposunun adresi Ek A'da verilmiştir.

**Ana video sonuçları.** 60 saniyede 134 araç sayılmıştır. 133 aracın rengine karar verilmiştir (siyah %61, gri/gümüş %19, beyaz %13, kırmızı %8). Dört şerit değiştirme bulunmuş, ters yön veya duran araç görülmemiştir.

| Gösterge | Gelen yön | Giden yön |
|---|---|---|
| Araç sayısı | 60 | 74 |
| Akım (BAE/sa/şerit) | 915 | 1185 |
| Yoğunluk (BAE/km/şerit) | 8,5 | 10,9 |
| Hizmet düzeyi (HCM) | B | B |
| Ortalama hız / 85. yüzdelik hız (km/sa) | 105 / 115 | 99 / 109 |
| 2 saniyeden kısa takip | %32 | %40 |

BAE, binek araç eşdeğeridir; ağır taşıtlar 2,0 binek araç sayılır. Şekil 4'te sekiz şeridin düz sütunlar halinde çıkması kalibrasyonu destekler. Şekil 5'te iki ayrı hız hesabı ortalama %6,8 farkla uyuşmaktadır.

![Araç izlerinin yol düzlemindeki görünümü](gorseller/kusbakisi_izler.png) ![İki ayrı hız hesabının karşılaştırması](gorseller/hiz_tutarliligi.png)

**Yeni videolar.** Geliştirmede kullanılmayan altı video hiçbir ayar yapılmadan analiz edilmiştir.

| Video | Trafik yönü | Güven | Gelen / giden | Ortanca hız (km/sa) |
|---|---|---|---|---|
| İngiltere, köprüden | soldan | orta | 25 / 10 | 104 |
| Avrupa, virajlı yol | sağdan | orta | 9 / 11 | 96 |
| Avrupa, elde çekim | sağdan | orta | 21 / 0 | 109 |
| Almanya, köprüden yandan | sağdan | orta | 22 / 23 | 129 |
| İngiltere, sıkışık trafik | soldan | orta | 50 / 38 | 6 (dur-kalk) |
| ABD, üstgeçitten dik açı | sağdan | düşük | 14 / 0 | 15 (hatalı) |

Trafik yönü altı videoda da doğru bulunmuştur. Son iki videoda hız güvenilir biçimde ölçülememiştir: sıkışık trafikte çizgi standardı hızdan seçilememiş, dik açılı videoda ise yeterli kesikli çizgi görünmemiştir. Sistem bu iki videoda bütün pencereleri güvenilmez olarak işaretlemiştir.

![Altı yeni videonun otomatik kalibrasyonu](gorseller/genelleme_kalibrasyon.jpg)

**Başarı ölçütleri.** Yedi ölçütün altısı karşılanmış, işlem hızı kısmen karşılanmıştır.

| Ölçüt | Hedef | Sonuç | Durum |
|---|---|---|---|
| Araç tespiti (F1, YOLOv8x'e göre) | ≥ 0,75 | 0,81 | Karşılandı |
| Yeni videolarda ayarsız çalışma | doğru yön | 6 / 6 | Karşılandı |
| İki hız hesabının farkı | ≤ %15 | %6,8 | Karşılandı |
| Görüntü sabitleme başarısı | ≥ %95 | %100 | Karşılandı |
| Kalibrasyonun tekrarlanabilirliği | ≤ %5 | en çok %0,7 | Karşılandı |
| Birim testleri | %100 | 76 / 76 | Karşılandı |
| İşlem hızı (CPU) | ≥ 10 kare/sn | 640 pikselde ≈10, 1280 pikselde 6,7 | Kısmen |

**Sınırlılıklar.** Sonuçlar insan sayımıyla karşılaştırılmamıştır. F1 değeri insan etiketine değil, daha büyük bir modele göre hesaplanmıştır. Gölgedeki koyu gri, bordo ve lacivert araçlar siyah olarak sınıflanabilir. Yokuşlu ve yönü değişen virajlı yollarda ölçüm güvenilir değildir.

**Gelecek potansiyeli.** Proje, düşük maliyetli trafik verisi toplama konusuyla TÜBİTAK 2209-A programına başvurmaya uygundur. Bunun için ilk adımlar Türkiye yollarından video toplamak, sonuçları insan sayımıyla karşılaştırmak ve gece ile yağmur koşullarını eklemektir. Canlı yayın desteği eklenirse sistem belediye kameralarıyla da denenebilir.

# 11. Proje Takvimi ve İş Paketi Tablosu

| Dönem | İş paketi | Temel faaliyetler | Somut çıktı |
|---|---|---|---|
| 1–2. hafta | İP-1: Fikir, kapsam ve veri | Problem tanımı, benzer yöntemler, video seçimi, sabitleme ve kalibrasyon denemeleri | Öneri formu, kalibrasyon dosyası |
| 3–5. hafta | İP-2: Matematiksel model ve yapay zekâ | Tespit, takip, sayım, hız, şerit, trafik akış modeli, güven kontrolü | Komut satırında çalışan çekirdek model |
| 6. hafta | İP-3: Arayüz ve entegrasyon | Masaüstü uygulaması, işaretli video | Kullanılabilir prototip |
| 7. hafta | İP-4: Pilot test ve iyileştirme | Yeni videolarla deneme, model karşılaştırması, hata analizi | Test bulguları, iyileştirilmiş sürüm |
| 8. hafta | Kapanış ve sunum | Rapor, kod belgeleri ve sunumun hazırlanması | Nihai prototip, kod deposu, sunum |

# 12. Teslim Öncesi Öz-Kontrol Listesi

| Soru | Projedeki karşılığı |
|---|---|
| Gerçekçilik | Bütün araçlar ve videolar ücretsizdir, ek donanım gerekmez. Prototip çalışır durumdadır. |
| Analitik ve yapay zekâ katkısı | Derin öğrenmeyle araç tespiti, projektif geometriyle kalibrasyon, regresyon ve trafik akış modeli vardır. |
| İnsan kontrolü ve etik | Altı güven kontrolü ve kullanıcı onayı bulunur. Kimlik bilgisi işlenmez, plakalar bulanıklaştırılır. |
| Ölçülebilirlik | Yedi başarı ölçütü tanımlanmış ve ölçülmüştür (Bölüm 10). |
| Sürdürülebilirlik | Kod modüler ve testlidir; proje TÜBİTAK 2209-A başvurusuna taşınabilir. |

---

# Kaynaklar

1. Jocher, G., Chaurasia, A., Qiu, J. *Ultralytics YOLOv8*, 2023. https://github.com/ultralytics/ultralytics
2. Zhang, Y. vd. *ByteTrack: Multi-Object Tracking by Associating Every Detection Box*, ECCV 2022.
3. Transportation Research Board. *Highway Capacity Manual*, 7. baskı, 2022.
4. Greenshields, B. D. *A Study of Traffic Capacity*, Highway Research Board Proceedings, 1935.
5. Edie, L. C. *Discussion of Traffic Stream Measurements and Definitions*, 1963.
6. Rublee, E. vd. *ORB: An Efficient Alternative to SIFT or SURF*, ICCV 2011.
7. Lucas, B. D., Kanade, T. *An Iterative Image Registration Technique with an Application to Stereo Vision*, 1981.
8. Fischler, M. A., Bolles, R. C. *Random Sample Consensus*, Communications of the ACM, 1981.
9. Federal Highway Administration. *Manual on Uniform Traffic Control Devices (MUTCD)*.

# Ek A. Kurulum ve Çalıştırma

Windows'ta proje klasöründeki `BASLAT.bat` dosyasına çift tıklamak gerekli kütüphaneleri kurar ve masaüstü uygulamasını açar. Bilgisayarda Python kurulu olmalıdır. İnternet yalnızca ilk kurulumda gerekir. Komut satırından kullanım:

```
pip install -r requirements.txt
python uygulama.py            # masaüstü uygulaması
python analiz.py video.mp4    # seçilen videonun analizi
python -m pytest testler      # birim testleri
```

Kaynak kod, test videoları ve belgeler: https://github.com/ademucar/Trafik-Analizi
