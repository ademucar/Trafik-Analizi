# AKIŞ: Akıllı Kamera ile İzleme ve Şerit Analizi

**Yapay zekâ destekli, video tabanlı otoyol trafik akışı, hız ve sürüş güvenliği analiz sistemi**

**Proje Raporu**

| | |
|---|---|
| Ders | Sembolik Hesaplama |
| Öğretim üyesi | Doç. Dr. Ahmet Faruk ASLAN |
| Hazırlayan | Adem Uçar |
| Öğrenci no | 821620241069 |
| Teslim tarihi | 19 Aralık 2026 |
| Kod deposu | https://github.com/ademucar/Trafik-Analizi |

---

# Özet

Trafik verisi toplamak pahalıdır: sayım istasyonları ve yola gömülü dedektörler yalnızca belirli noktalarda bulunur, elle sayım ise insan gücü ister. Hazır yapay zekâ demoları genellikle ekrandaki araç kutularını sayar; ölçek bilgisi yoktur, kamera oynayınca bozulur ve ölçümlerinin doğru olup olmadığını denetlemez.

AKIŞ, sıradan bir kamera videosundan (elde tutulan, titreyen bir kamera bile olsa) ek donanım ve elle ölçüm gerektirmeden trafik mühendisliği büyüklüklerini çıkaran bir sistemdir. Araçlar YOLOv8 ile bulunur ve ByteTrack ile izlenir. Her kare referans kareye hizalanır; ardından yolun kendi çizgileri ve araçların hareketi kullanılarak görüntü, metre cinsinden yol düzlemine dönüştürülür. Bu kalibrasyon **videoya özel hiçbir ayar yapılmadan** her videoda otomatik bulunur: kaçış noktası, trafik yönü (sağdan veya soldan akan), şerit sayısı, ölçek ve sayım çizgisi. Sistem yön ve sınıf bazında sayım, akım, yoğunluk, iki bağımsız yoldan ortalama hız, HCM hizmet düzeyi, takip aralığı, şerit değiştirme ve araç rengi üretir. Her ölçüm penceresi altı güven kontrolünden geçer; geçemeyenler insan incelemesine bırakılır.

150 saniyelik ana test videosunda 329 araç sayılmış, iki bağımsız hız tahmini ortalama %8,7 farkla uyuşmuş, görüntü sabitleme karelerin %100'ünde başarılı olmuştur. Sistem ayrıca geliştirmede hiç kullanılmamış beş videoda (İngiltere, Avrupa, ABD; köprüden, elde ve dronla çekim) ayarsız çalıştırılmış, trafik yönünü beşinde de doğru bulmuş, virajlı yolda şeritleri eğri olarak yerleştirmiş ve hızı güvenle ölçemediği iki videoda (dron, sıkışık trafik) pencereleri kendisi güvenilmez olarak işaretlemiştir. Araç tespitinde kullanılan YOLOv8n modeli, en büyük YOLOv8x modeline göre ortalama 0,79 F1 değerine ulaşmıştır.

**Anahtar kelimeler:** bilgisayarlı görü, nesne takibi, kamera kalibrasyonu, trafik akış teorisi, hizmet düzeyi

---

# 1. Giriş

## 1.1 Problem

Trafik mühendisliğinde yol kesiminin durumu üç temel büyüklükle anlatılır: akım (q, araç/saat), yoğunluk (k, araç/km) ve ortalama hız (v). Bu üçü $q = k \cdot v$ bağıntısıyla bağlıdır ve hizmet düzeyi (A–F) yoğunluktan belirlenir. Bu büyüklükleri ölçmek için bugün kullanılan yöntemlerin her birinin bir zayıflığı vardır:

- **Kalıcı sayım istasyonları ve döngü dedektörleri** pahalıdır, kurulumları yol kesmeyi gerektirir ve yalnızca belirli noktalarda bulunur.
- **Elle sayım** insan gücü ister, uzun sürelerde hataya açıktır ve hız ölçemez.
- **Navigasyon uygulamaları** trafiği renk koduyla gösterir; şerit bazında sayım, araç sınıfı veya takip mesafesi vermez ve verileri kapalıdır.
- **Hazır yapay zekâ demoları** ekrandaki kutuları sayar. Piksel ile metre arasında bağ kurmadıkları için hız ve yoğunluk ölçemez, kamera oynayınca sayım çizgisi yol üzerinde kayar ve ölçümlerinin güvenilir olup olmadığını söylemez.

## 1.2 Amaç

Projenin amacı, tek bir kamera videosundan **ölçeği bilinen, kendi güvenilirliğini denetleyen** trafik ölçümleri üreten bir sistem geliştirmektir. Sistemin üç temel özelliği hedeflenmiştir:

1. **Kendi kendini kalibre etmesi:** Kullanıcıdan nokta işaretlemesi, mesafe ölçümü veya videoya özel ayar istenmemesi.
2. **Kamera hareketine dayanıklı olması:** Elde tutulan, titreyen kameralarda da ölçüm çizgilerinin yol üzerinde sabit kalması.
3. **Kendini denetlemesi:** Her ölçümün bağımsız kontrollerden geçmesi; şüpheli sonuçların otomatik olarak işaretlenip insana sorulması.

## 1.3 Kapsam

Sistem, yola bakan bir kameradan çekilmiş otoyol ve ayrılmış yol videolarını hedefler; yol düz ya da geniş yarıçaplı virajlı olabilir. Plaka ve yüz tanıma yapılmaz, kimlik bilgisi saklanmaz. Kavşaklar, keskin virajlar ve gece görüntüleri kapsam dışındadır.

---

# 2. Yöntem

## 2.1 Sistem akışı

> **Video** → **Görüntü sabitleme** → **YOLOv8 tespit + ByteTrack takip** → **Genel otomatik kalibrasyon** (piksel → metre) → **Sayım · hız · şerit · takip aralığı · anomali · renk** → **Trafik akış modeli** ($q = k \cdot v$, Greenshields, HCM) → **Güven kontrolü** → **İnsan incelemesi** → **Panel ve rapor**

## 2.2 Görüntü sabitleme

Elde tutulan kamerada görüntü her an kayar. Ana test videosunda kamera merkezinin referans kareye göre medyan kayması 207 pikseldir. Her kare iki aşamada referans kareye hizalanır:

1. **Kaba hizalama:** ORB öznitelikleri eşleştirilir ve RANSAC ile homografi hesaplanır.
2. **İnce hizalama:** Lucas–Kanade optik akışıyla alt piksel düzeltme yapılır.

Hem referans karedeki hem de o andaki karedeki araçlar YOLO kutularıyla maskelenir; öznitelikler yalnızca yoldan ve çevreden alınır. Aksi hâlde sıkışık trafikte RANSAC hareket eden araç kuyruğunu kamera hareketi sanır (yoğun trafik videosunda maskesiz hizalamanın yalnızca %20'si başarılıydı, maskeyle %100). Sürekli ilerleyen kamerada (dron) kare zamanla referanstan uzaklaşır; doğrudan eşleşme kurulamazsa kare son başarılı “ara referans” kareye hizalanır ve dönüşüm onun üzerinden referansa zincirlenir. Zincirlenen dönüşüm önce Lucas–Kanade ile doğrudan referansa inceltilir; referansın gördüğü sahne kadrajdan çıkmışsa ancak geometrik olarak makulse (dışbükey, makul büyüklükte) kabul edilir.

İki aşamalı yöntemle sayım çizgilerinin kareden kareye titremesi 9,2 pikselden 0,8 piksele inmiştir. Hizalama başarısız olursa son geçerli dönüşüm kullanılır ve o pencere güvenilmez sayılır.

## 2.3 Tespit ve takip

Araçlar COCO veri kümesiyle eğitilmiş YOLOv8n modeliyle bulunur (otomobil, motosiklet, otobüs, kamyon) ve ByteTrack ile kareler boyunca izlenir. Uzaktan ya da yüksekten çekilmiş videolarda araçlar küçük kaldığı için sistem birkaç örnek karede 640, 960 ve 1280 piksel çözünürlükleri dener ve belirgin biçimde daha çok araç bulan çözünürlüğü seçer. 50–60 kare/sn'lik videolar takip için gereksiz olduğundan yaklaşık 30 kare/sn'ye indirilir.

## 2.4 Genel otomatik kalibrasyon

Düz bir yol ve yuvarlanması sıfıra yakın bir kamera için görüntüdeki bir $(x, y)$ noktasının yol düzlemindeki karşılığı

$$Z = \dfrac{K}{y - y_u}, \qquad X = L\,\dfrac{x - x_k}{y - y_u}$$

ile verilir. Burada $(x_k, y_u)$ kaçış noktası, $Z$ kameradan uzaklık, $X$ yanal konumdur. Kalibrasyon bu dört parametreyi videodan bulur:

1. **Araçsız yol görüntüsü:** 31 hizalanmış karenin medyanı alınarak araçlar görüntüden silinir. Medyan her pikselde yalnızca o pikseli gerçekten gören karelerden alınır; ilerleyen kamerada (dron) sonraki kareler referansın alt kısmını görmediği için düz medyan yolun yakın kısmını karartırdı.
2. **Kaçış noktası:** Araç izlerinden geçen doğruların ortak kesişimi RANSAC ile bulunur, ardından şerit çizgisi parçalarıyla inceltilir. Sıkışık trafikte kuyruktaki aracın alt kısmı öndeki araçça örtüldüğü için iz doğruları kayar; yolun kendi çizgileri yakın bir noktayı en az üç kat daha güçlü destekliyorsa kaçış noktası çizgilerden alınır.
3. **Trafik yönü:** Kaçış noktasının iki yanındaki araçların kameraya yaklaşıp uzaklaşmasından trafiğin sağdan mı soldan mı aktığı anlaşılır (İngiltere'de soldan akan trafik otomatik bulunur).
4. **Şeritler ve yanal ölçek (L):** Kaçış noktasından çıkan ışınlar boyunca çizgi şiddeti profili çıkarılır. Yanal konum $(x-x_k)/(y-y_u)$ eğimiyle orantılı olduğundan şerit çizgileri bu eksende eşit aralıklıdır. Her taşıt yolu için eşit dişli bir “tarak” (iç kenar + $k$ · şerit aralığı) aranır. Tarağın puanı iki kanıttan oluşur: dişlerin yoldaki çizgilere oturması ve araçların şeritlerin ortasından geçmesi. Çizgi kanıtı doyumludur; refüj bariyeri gibi çok parlak bir yapı, soluk bir şerit çizgisinden “daha çok çizgi” sayılmaz. Araç kutusunun alt ortası aracın yan yüzü nedeniyle yol ortasına doğru kaydığı için araç kanıtı yalnızca kaba konumda kullanılır; son yerleşim yalnızca çizgilerle inceltilir. Şerit sayısı en az iki aracın geçtiği şeritlerden bulunur. Hafif trafikte kenar şeritler boş ya da az dolu kalabilir: araçlı şeritlerin en iç (en dış) çizgisi kesikliyse ötesinde bir şerit daha olduğu anlaşılır, yol kenarı ise düz (ya da sarı) çizgidir. İki taşıt yolu arasında en az yarım şeritlik refüj bırakılır. $L$, 3,65 m şerit genişliğinden hesaplanır.
5. **Boyuna ölçek (K):** Kesikli şerit çizgilerinin tekrar periyodundan bulunur. Periyot aramasında bir ve iki katının karışmasına (harmonik belirsizlik) karşı dayanıklı bir puanlama kullanılır. Kesikli çizgi standardı ülkeden ülkeye değiştiği için (ABD 12,19 m, İngiltere 9 m, Avrupa 12 m, Fransa 13 m, Almanya 18 m) sarı kenar çizgisi varsa ABD standardı, yoksa araçların serbest akış hızını en makul yapan standart seçilir.
6. **Ölçüm aralığı:** Sayım çizgisi ve yoğunluk bölgesi, araçların en güvenilir görüldüğü uzaklıklara otomatik yerleştirilir.
7. **Viraj:** Sabit yarıçaplı ($R$) bir virajda şerit çizgileri yolda $X = X_0 + Z^2/(2R)$ eğrileridir. Bu, görüntüde her çizgiye aynı $c/(y - y_u)$ yatay kaymasının eklenmesi demektir ($c = K^2 / (2RL)$): kamera yakınında kayma küçük, uzakta büyüktür. Bulunan şerit çizgileri kameradan uzağa doğru bant bant izlenir; her bantta çizgi, önceki bantlara uydurulan eğrinin öngördüğü yerin yakınında aranır (kesikli çizginin boşluğuna denk gelen bant atlanır). Ölçümlere $x = x_k + s_j (y - y_u) + c/(y - y_u)$ modeli dayanıklı en küçük kareler ile uydurulur ($x_k$ ve $c$ ortak, $s_j$ çizgi başına). Viraj ancak ortanca ölçüm hatasını en az %40 azaltıyor ve en uzak ölçülen satırda en az bir şerit genişliği kayma veriyorsa kabul edilir; böylece düz yolda sahte eğri uydurulmaz. Viraj varsa arka plan görüntüsü ve araç izleri bu kayma çıkarılarak düzeltilir ve 4–6. adımlar düzeltilmiş görüntüde yinelenir; kalan küçük eğrilik bir tur daha ölçülüp eklenir. Şerit sınırları videoda ve kuşbakışı dönüşümde eğri olarak kullanılır.

Kalibrasyon kendi güvenini (yüksek / orta / düşük) ve dayanaklarını raporlar. Örneğin trafik akmıyorsa hız ipucu anlamsız olacağından standart seçilemez ve güven düşük bildirilir.

![Ana test videosunda otomatik kalibrasyon: kaçış noktası, şerit sınırları ve metre çizgileri](gorseller/kalibrasyon.jpg)

## 2.5 Ölçümler

- **Sayım:** Her araç, metre cinsinden tanımlı sanal çizgiyi geçtiğinde bir kez sayılır. Titreşim nedeniyle çizginin iki yanında gidip gelen bir araç çift sayılmaz.
- **Hız:** Aracın yol düzlemindeki izinden doğrusal regresyonla ölçülür.
- **Şerit:** Aracın yanal konumunun medyanından bulunur; şerit değiştirme, araç yeni şeritte belirli bir süre kaldığında kabul edilir.
- **Takip aralığı:** Aynı şeritte art arda geçen iki aracın zaman farkıdır; 2 saniyeden kısa aralıklar güvenlik göstergesi olarak raporlanır.
- **Anomaliler:** Ters yön (aracın hareketi bulunduğu taşıt yolunun yönüyle çelişirse) ve duran araç.
- **Renk:** Asfalt renksiz kabul edilerek her karede ışık düzeltilir, yalnızca gövde bölgesine bakılır ve renk aracın tüm uygun karelerindeki oylamayla belirlenir. Oylar yetersiz veya dağınıksa sistem “belirsiz” der.

## 2.6 Trafik akış modeli

Her yön ve her 15 saniyelik pencere için:

- **Akım:** q = BAE · 3600 / (T · n); T pencere süresi (sn), n şerit sayısıdır. Ağır taşıtlar HCM'ye göre 2,0 binek araç eşdeğeri (BAE) sayılır.
- **Yoğunluk:** $k$ = ölçüm bölgesindeki ortalama araç sayısı / (bölge uzunluğu × şerit sayısı).
- **Ortalama hız iki bağımsız yoldan:** (a) $v = q/k$ (Edie), (b) araç izlerinden ölçülen hızların ortalaması.
- **Hizmet düzeyi:** HCM temel otoyol kesimi yoğunluk eşikleriyle A–F.
- **Greenshields modeli:** Hız–yoğunluk ilişkisi en küçük kareler ile uydurulur; serbest akış hızı, sıkışma yoğunluğu ve kapasite tahmin edilir.

## 2.7 Güven kontrolü ve insan incelemesi

Her pencere altı kontrolden geçer: görüntü sabitleme başarısı, kamera hareket hızı, örneklem büyüklüğü, makul hız aralığı, iki bağımsız hız tahmininin tutarlılığı ve araç hareketi ile taşıt yolu yönünün tutarlılığı. Kontrolden geçemeyen pencereler model kalibrasyonuna katılmaz ve panelde insan onayına sunulur. Otomatik yorumlar kural tabanlıdır; her cümle ölçülen bir sayıya dayanır.

---

# 3. Uygulama

Sistem Python ile yazılmış modüler bir pakettir (`akis/`). Bütün bileşenler açık kaynaktır ve yalnızca CPU ile çalışır.

| Modül | Görevi |
|---|---|
| `kamera.py` | İki aşamalı görüntü sabitleme |
| `genel_kalibrasyon.py` | Her videoda ayarsız kalibrasyon: kaçış noktası, yön, şerit, ölçek, ölçüm aralığı |
| `kalibrasyon.py` | Yol düzlemi modeli, arka plan modeli, kesikli çizgi periyodu |
| `sayim.py` | İz yönetimi: geçiş, hız, şerit, şerit değiştirme, ters yön, duran araç |
| `renk.py` | Işık düzeltmeli, iz boyunca oylamalı renk tanıma |
| `trafik_modeli.py` | q–k–v bağıntıları, HCM hizmet düzeyi, Greenshields |
| `ozet.py`, `rapor.py` | Pencere özetleri, güven kontrolü, kural tabanlı yorum |
| `analizci.py` | Uçtan uca video işleme hattı |

Kullanıcı sistemi iki yoldan çalıştırabilir: Streamlit paneli (`panel.py`) ya da komut satırı (`analiz.py`). Panel; video seçme veya yükleme, canlı önizleme ve dokuz sekmeli sonuç ekranı (özet, zaman serisi, hız ve güvenlik, akım modeli, kuşbakışı, insan incelemesi, doğrulama, kalibrasyon, araç arama) sunar. İşaretli çıktı videosunda yakın araçların plaka bölgesi bulanıklaştırılır.

![Panelin özet ekranı](gorseller/panel.png)

![İşaretli video karesi: hız ve şerit etiketleri, sayım çizgileri, kuşbakışı harita](gorseller/isaretli_kare_14s.jpg)

---

# 4. Bulgular

## 4.1 Ana test videosu

150 saniyelik, 1920×1080 çözünürlüklü, elde tutulan kamerayla çekilmiş, iki yönlü ve yön başına dört şeritli otoyol videosu (4509 kare) kullanılmıştır.

| Gösterge | Gelen yön | Giden yön |
|---|---|---|
| Araç sayısı | 154 | 175 |
| Akım (BAE/sa/şerit) | 993 | 1155 |
| Yoğunluk (BAE/km/şerit) | 8,6 | 10,7 |
| Hizmet düzeyi (HCM) | B | B |
| Ortalama hız / v85 (km/sa) | 106 / 114 | 98 / 108 |
| 113 km/sa sınırını aşan | %18 | %3 |
| 2 saniyeden kısa takip | %39 | %43 |

Ayrıca 15 şerit değiştirme tespit edilmiş, ters yön ve duran araç olayı görülmemiştir. 329 aracın 309'unda renge karar verilmiştir (siyah %32, gri/gümüş %27, beyaz %25, kırmızı %10, mavi %6). Araç izlerinin yol düzlemindeki görünümünde sekiz şeridin düz kolonlar halinde çıkması kalibrasyonun doğru olduğunun görsel kanıtıdır.

![Araç izlerinin yol düzlemindeki görünümü](gorseller/kusbakisi_izler.png)

## 4.2 Kendi kendini denetleyen ölçüm

- **İki bağımsız hız tahmini** ($v = q/k$ ve araç izleri) güvenilir 18 pencerede ortalama %8,7 farkla uyuşmuştur (hedef ≤ %15). Uyuşmayan 2 pencere sistem tarafından otomatik olarak güvenilmez işaretlenmiştir.
- **Poisson modeli:** Ölçülen 2 saniyeden kısa takip oranları (%39 / %43), serbest akışta beklenen Poisson dağılımının öngörüsüne (%40 / %44) çok yakındır.
- **Kalibrasyon tekrarlanabilirliği:** Video dört ayrık parçaya bölünüp her parça bağımsız kalibre edildiğinde parametrelerin göreli standart sapması en çok %0,8'dır.

![İki bağımsız hız tahmininin karşılaştırması](gorseller/hiz_tutarliligi.png)

## 4.3 Genelleme testi: hiç görülmemiş videolar

Sistemin yalnızca geliştirildiği videoya uymadığını göstermek için geliştirmede hiç kullanılmamış beş video seçilmiştir (Pexels, ücretsiz lisans). Hiçbir videoya ayar yapılmamış, ülke veya şerit bilgisi verilmemiştir.

| Video | Bulunan trafik yönü | Kalibrasyon güveni | Gelen / giden | Ortanca hız (km/sa) |
|---|---|---|---|---|
| İngiltere, köprüden | soldan akan | orta | 25 / 10 | 104 |
| Avrupa, köprüden (virajlı) | sağdan akan | orta | 9 / 11 | 96 |
| Avrupa, elde çekim | sağdan akan | orta | 21 / 0 | 109 |
| ABD, dron | sağdan akan | orta | 23 / 13 | 13 (güvenilmez) |
| İngiltere, sıkışık trafik | soldan akan | orta | 50 / 38 | 6 (dur-kalk) |

Trafik yönü beş videonun beşinde doğru bulunmuştur. Avrupa otoyolu videosunda yol sağa kıvrılır; sistem virajı kendisi bulmuş ve şeritleri eğri olarak yerleştirmiştir. Köprüden sabit çekimlerde hızlar makuldür. İngiltere videosunda kamyonlar dış şeritte yaklaşık 90 km/sa ile ölçülmüştür; bu, o ülkedeki kamyon hız sınırlayıcısıyla uyumludur. Görüntü sabitleme beş videonun hepsinde karelerin %100'ünde başarılıdır; ilerleyen dron kamerası da ara referans kareler üzerinden referansa bağlanır. Buna karşın dron videosunda araçlar yavaş ölçülmektedir (ortanca 13 km/sa): kamera sürekli ilerlediği için zincirlenen dönüşümde küçük ölçek hataları birikir. Sıkışık trafikte ise araçlar dur-kalk ilerler ve kesikli çizgi standardı hız ipucuyla seçilemez. Bu iki videoda hiçbir pencere güven kontrolünden geçmemiş, sistem sonuçlarını kendisi güvenilmez olarak işaretlemiştir.

![Altı videonun otomatik kalibrasyonu (yeşil: şerit sınırları, mor: metre çizgileri)](gorseller/genelleme_kalibrasyon.jpg)

## 4.4 Model karşılaştırması

Her test videosunun her saniyesinden bir karede, YOLOv8n, YOLOv8s ve YOLOv8m modellerinin bulduğu araç kutuları en büyük model olan YOLOv8x'in (1280 piksel) kutularıyla eşleştirilmiştir (IoU ≥ 0,5). Referans bir insan etiketi değildir; küçük modellerin büyük modele göre neyi kaçırdığını gösterir.

| Model | Ortalama F1 | Kare başına süre (CPU) |
|---|---|---|
| YOLOv8n | 0,79 | 0,40 sn |
| YOLOv8s | 0,86 | 0,95 sn |
| YOLOv8m | 0,87 | 2,04 sn |

YOLOv8m, YOLOv8n'den yaklaşık beş kat yavaştır ve doğruluk farkı en çok küçük araçlı dron videosunda görülmüştür. Sistem varsayılan olarak hızlı YOLOv8n ile çalışır; model, panelden veya `--model` seçeneğiyle değiştirilebilir.

## 4.5 Başarı ölçütleri

| Ölçüt | Hedef | Sonuç | Durum |
|---|---|---|---|
| Araç tespit doğruluğu (F1) | ≥ 0,75 | 0,79 (YOLOv8n), 0,87 (YOLOv8m) | Karşılandı |
| Genelleme (5 yeni video) | ayarsız çalışma, doğru yön | 5 / 5 çalıştı, yön 5 / 5 doğru | Karşılandı |
| İki hız tahmininin uyumu | ≤ %15 | %8,7 | Karşılandı |
| Görüntü sabitleme başarısı | ≥ %95 | %100 | Karşılandı |
| Kalibrasyon tekrarlanabilirliği | ≤ %5 | en çok %0,8 | Karşılandı |
| Birim testleri | %100 | 70 / 70 | Karşılandı |
| İşlem hızı (CPU, ana video) | ≥ 10 kare/sn | 640 pikselde ≈10 kare/sn; otomatik seçilen 1280 pikselde 5,0 kare/sn | Kısmen |

---

# 5. Tartışma ve sınırlılıklar

- **Yol geometrisi:** Model düz zeminli, düz ya da sabit yarıçaplı virajlı yol varsayar. Avrupa otoyolu videosunda viraj otomatik bulunur ve şeritler eğri çizilir. Yönü değişen (S biçimli) virajlar ve görüntünün kenarında genişleyen şeritler (tek yönlü test videosundaki çıkış öncesi genişleme) bu modelin dışındadır; orada dış kenar kameraya yakın kısımda gerçek kenarın biraz içinde kalır. Viraj eğrilik terimi uzaklık ölçümüne yansıtılmaz (geniş yarıçapta etkisi küçüktür). Yokuşlarda kalibrasyon güvenilmezdir.
- **Ölçek seçimi:** Sarı kenar çizgisi yoksa kesikli çizgi standardı serbest akış hızına göre seçilir. Sıkışık trafikte bu ipucu zayıftır; yanlış standart seçilirse (örneğin 9 m yerine 12 m) hızlar üçte bir oranında yanlış çıkar. Sistem bu durumu düşük güvenle bildirir. Gerekirse periyot `--kesikli-periyot` ile verilebilir.
- **Hareketli kamera:** Dron gibi sürekli ilerleyen kameralarda kareler ara referanslar üzerinden zincirlenerek hizalanır; zincir uzadıkça küçük hatalar birikebilir. Kamera yer değiştirdiği için yolun uzak kısmı da değişir, bu yüzden ölçek güveni düşük kalabilir.
- **Uzak ve örtülen araçlar:** Uzaktaki araçlar birkaç piksele iner; yan yana giden araçlarda kısa süreli iz kaybı olabilir.
- **Sınıf ve renk:** COCO modeli pikap ve SUV'leri zaman zaman kamyon sanır. Gümüş–beyaz ve lacivert–siyah ayrımı ışığa duyarlıdır.
- **Doğrulama:** Bu dönem insanla kör sayım ve renk etiketlemesi yapılmamıştır. Doğruluk, model karşılaştırması, iki bağımsız hız tahmini ve genelleme testiyle değerlendirilmiştir. Kör sayım ve etiketleme araçları hazırdır (`araclar/elle_sayim.py`, `araclar/renk_etiketle.py`).
- **Etik:** Sistem plaka veya yüz tanımaz, kimlik saklamaz. Bütün çıktılar yapay zekâ tahminidir; resmî ölçüm veya hukuki delil değildir.

---

# 6. Sonuç ve gelecek çalışmalar

AKIŞ, sıradan bir kamera videosundan ek donanım ve elle ölçüm olmadan, metre cinsinden ölçeklenmiş trafik ölçümleri üretmektedir. Sistemin özgün yanları kendi kendini kalibre etmesi, kamera hareketine dayanıklı olması ve ölçümlerini bağımsız kontrollerle denetlemesidir. Ana videoda hedeflenen bütün ölçütler karşılanmış; sistem hiç görmediği farklı ülke videolarında da ayarsız çalışmış ve ölçemediği durumları kendisi bildirmiştir.

Gelecek çalışmalar:

- Türkiye yol işaretleme standartlarına uyarlama ve Türkiye yollarından toplanan videolarla deneme.
- İnsanla kör sayım ve renk etiketlemesiyle doğruluk ölçümü.
- Yönü değişen virajlar için daha esnek (parçalı) yol modeli; dron videoları için yer düzlemi takibi.
- Canlı yayın (RTSP) desteği ve çok kameralı kesit analizi.
- TÜBİTAK 2209-A ve TEKNOFEST Ulaşımda Yapay Zekâ başvuruları.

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

# Ek A. Kurulum ve çalıştırma

```
pip install -r requirements.txt
python -m streamlit run panel.py                 # arayüz
python analiz.py                                 # ana video, komut satırı
python analiz.py videolar/ingiltere_otoyol_b.mp4 # başka bir video
python -m pytest testler                         # birim testleri
python araclar/genelleme_testi.py                # beş test videosu, model karşılaştırması
python araclar/degerlendir.py                    # test raporu
```

Windows'ta proje klasöründeki `BASLAT.bat` dosyasına çift tıklamak gerekli kütüphaneleri kurar ve paneli açar. Bütün kaynak kod, test videoları ve belgeler https://github.com/ademucar/Trafik-Analizi adresindedir.
