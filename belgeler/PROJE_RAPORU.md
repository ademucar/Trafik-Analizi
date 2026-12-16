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

Trafik verisi genellikle sayım istasyonları, yola gömülü dedektörler ya da elle sayım ile toplanır. Bu yöntemler ya pahalıdır ya da çok emek ister. Bu projede sıradan bir kamera videosundan trafik ölçümleri çıkaran AKIŞ adlı bir sistem geliştirilmiştir.

Araçlar YOLOv8 ile bulunmuş ve ByteTrack ile takip edilmiştir. Kamera elde tutulduğu için her kare ilk kareye hizalanmıştır. Piksel ile metre arasındaki ilişki, yoldaki şerit çizgileri ve araçların hareketi kullanılarak her videoda otomatik olarak bulunmuştur; kullanıcıdan nokta işaretlemesi ya da videoya özel bir ayar istenmemiştir. Sistem yön ve şerit bazında sayım, akım, yoğunluk, hız, hizmet düzeyi, takip aralığı, şerit değiştirme ve araç rengi bilgisi üretir. Her 15 saniyelik ölçüm penceresi altı kontrolden geçirilir; geçemeyen pencereler kullanıcının onayına bırakılır.

60 saniyelik ana test videosunda 134 araç sayılmıştır. Ortalama hız iki farklı yoldan hesaplanmış, iki sonuç arasındaki fark ortalama %6,8 çıkmıştır. Görüntü sabitleme bütün karelerde başarılı olmuştur. Sistem, geliştirme sırasında kullanılmayan beş videoda (İngiltere, Avrupa ve ABD'den; köprüden, elde ve dronla çekilmiş) hiçbir ayar değiştirilmeden denenmiştir. Trafik yönü beş videoda da doğru bulunmuş, virajlı yolda şeritler eğri olarak çizilmiştir. Dron videosunda ve sıkışık trafik videosunda akım güvenilir biçimde ölçülemediği için sistem bu pencereleri güvenilmez olarak işaretlemiştir. Kullanılan YOLOv8n modeli, en büyük YOLOv8x modeline göre 0,79 F1 değeri almıştır.

**Anahtar kelimeler:** bilgisayarlı görü, nesne takibi, kamera kalibrasyonu, trafik akış teorisi, hizmet düzeyi

---

# 1. Giriş

## 1.1 Problem

Trafik mühendisliğinde bir yol kesiminin durumu akım (q, araç/saat), yoğunluk (k, araç/km) ve ortalama hız (v) ile ifade edilir. Bu üç büyüklük arasında $q = k \cdot v$ bağıntısı vardır ve hizmet düzeyi (A–F) yoğunluğa göre belirlenir.

Bu büyüklükler bugün çoğunlukla sayım istasyonları ve döngü dedektörleriyle ölçülür. Bu cihazların kurulumu pahalıdır ve yalnızca belirli noktalarda bulunurlar. Elle sayım uzun sürer ve hız ölçümüne imkân vermez. Navigasyon uygulamaları trafiği renklerle gösterir, ancak şerit bazında sayım ya da takip mesafesi gibi bilgiler vermez.

Bu projeden önce hazırlanan basit bir programda her karedeki araç kutuları sayılıyordu. Bu yaklaşımda aynı araç her karede yeniden sayılır, ölçümler piksel cinsinden olduğu için hız ve yoğunluk hesaplanamaz, kamera oynadığında da elle çizilen bölgeler yolun dışına kayar. AKIŞ bu sorunları gidermek için geliştirilmiştir.

## 1.2 Amaç

Projenin amacı, tek bir kamera videosundan metre cinsinden trafik ölçümleri üreten ve bu ölçümlerin güvenilir olup olmadığını kendisi kontrol eden bir sistem geliştirmektir. Bunun için üç hedef belirlenmiştir. Birincisi, kalibrasyonun kullanıcıdan nokta işaretlemesi veya videoya özel ayar istemeden yapılmasıdır. İkincisi, elde tutulan ve titreyen kameralarda da ölçüm çizgilerinin yol üzerinde sabit kalmasıdır. Üçüncüsü, her ölçümün bağımsız kontrollerden geçirilmesi ve şüpheli sonuçların kullanıcıya sorulmasıdır.

## 1.3 Kapsam

Sistem, yola bakan bir kameradan çekilmiş otoyol ve ayrılmış yol videolarını hedefler; yol düz ya da geniş yarıçaplı virajlı olabilir. Plaka ve yüz tanıma yapılmaz, kimlik bilgisi saklanmaz. Kavşaklar, keskin virajlar ve gece görüntüleri kapsam dışındadır.

---

# 2. Yöntem

## 2.1 Sistem akışı

Sistem sırasıyla şu adımlardan oluşur: görüntü sabitleme, YOLOv8 ile araç tespiti ve ByteTrack ile takip, otomatik kalibrasyon (pikselden metreye dönüşüm), ölçümler (sayım, hız, şerit, takip aralığı, anomali ve renk), trafik akış modeli ($q = k \cdot v$, Greenshields, HCM), güven kontrolü, kullanıcı incelemesi ve son olarak panel ve rapor.

## 2.2 Görüntü sabitleme

Elde tutulan kamerada görüntü her an kayar. Ana test videosunda kamera merkezinin referans kareye göre medyan kayması 175 pikseldir. Her kare iki aşamada referans kareye hizalanır:

1. Kaba hizalama: ORB öznitelikleri eşleştirilir ve RANSAC ile homografi hesaplanır.
2. İnce hizalama: Lucas–Kanade optik akışıyla alt piksel düzeltme yapılır.

Hem referans karedeki hem de o andaki karedeki araçlar YOLO kutularıyla maskelenir. Kamera yalnızca döndüğünde iki kare arasındaki ilişki bütün sahne için bir homografidir; bu durumda uzaktaki sabit yapılar en kararlı öznitelikleri verir ve bütün sahne kullanılır. Kamera yer değiştirdiğinde (ilerleyen dron) homografi yalnızca tek bir düzlem için geçerlidir ve köprü, tepe, ağaç gibi yüksek nesneler yola göre farklı kayar (paralaks). Sistem bu durumu analiz başlamadan, referans kareyi beş saniye sonraki kareyle karşılaştırarak anlar: görüntü 1,3 katından fazla büyümüş ya da küçülmüşse kamera ilerliyordur ve öznitelikler ilk kareden itibaren yalnızca araç kutularının dışbükey zarfı içinden, yani yol yüzeyinden alınır (aynı denetim analiz sırasında da sürer). Bu kararın analiz başlamadan verilmesinin nedeni şudur: kalibrasyonun araçsız arka planı ilk saniyelerden kurulur; paralaksla bulanıklaşan arka planda kesikli çizgiler bölünmüş görünür ve dron videosunda boyuna ölçek iki katı bulunuyordu. Yol yüzeyiyle sınırlanmadan önce dron videosunda çizgiler birkaç saniye içinde şeritlerden kopuyordu. Yol kısıtı sabit kamerada ise zarardır: ana videoda kareden kareye ortalama kayma 0,8 pikselden 3,6 piksele çıkmıştır; bu yüzden yalnızca ilerleyen kamerada devreye girer. Araçlar maskelenmezse sıkışık trafikte RANSAC hareket eden araç kuyruğunu kamera hareketi sanır (yoğun trafik videosunda maskesiz hizalamanın yalnızca %20'si başarılıydı, maskeyle %100). Sürekli ilerleyen kamerada (dron) kare zamanla referanstan uzaklaşır; doğrudan eşleşme kurulamazsa kare son başarılı “ara referans” kareye hizalanır ve dönüşüm onun üzerinden referansa zincirlenir. Zincirlenen dönüşüm önce Lucas–Kanade ile doğrudan referansa inceltilir; referansın gördüğü sahne kadrajdan çıkmışsa ancak geometrik olarak makulse (dışbükey, makul büyüklükte) ve bir önceki dönüşümün devamıysa (kamera bir karede sıçramaz) kabul edilir. Referansla doğrudan eşleşme zayıfsa (az iç nokta, rastlantısal olabilir) zincir yeğlenir.

İlerleyen kamerada ilk karede tanımlanan sayım çizgisi ve ölçüm bölgesi birkaç saniye sonra kameranın altında, görüntünün dışında kalır. Bu yüzden ilerleyen kamerada ölçüm bölgesi yere değil görüntü satırlarına bağlanır: ilk karede bölge hangi satırlardaysa, her karede o satırların gördüğü yer ölçülür ve bölge kamerayla birlikte ilerler. Yerinde duran ama dönen kamerada (ana video) bölge yere bağlı kalır; aksi halde kameranın referanstan 200 piksel kadar dönmesi sayım çizgisini yol üzerinde 35 m kaydırır ve sayımı bozar. Uzaklıklar ilk karenin yol koordinatlarında kaldığı için hızlar yine yere göre ölçülür. Geçişin yönü de çizgiyi kesiş yönünden değil aracın yerdeki hareketinden alınır, çünkü kameradan yavaş giden araç ilerleyen çizgiyi geriye doğru keser.

İki aşamalı yöntemle sayım çizgilerinin kareden kareye titremesi 9,2 pikselden 0,8 piksele inmiştir. Hizalama başarısız olursa son geçerli dönüşüm kullanılır ve o pencere güvenilmez sayılır.

## 2.3 Tespit ve takip

Araçlar COCO veri kümesiyle eğitilmiş YOLOv8n modeliyle bulunur (otomobil, motosiklet, otobüs, kamyon) ve ByteTrack ile kareler boyunca izlenir. Uzaktan ya da yüksekten çekilmiş videolarda araçlar küçük kaldığı için sistem birkaç örnek karede 640, 960 ve 1280 piksel çözünürlükleri dener ve belirgin biçimde daha çok araç bulan çözünürlüğü seçer. 50–60 kare/sn'lik videolar takip için gereksiz olduğundan yaklaşık 30 kare/sn'ye indirilir.

## 2.4 Genel otomatik kalibrasyon

Düz bir yol ve yuvarlanması sıfıra yakın bir kamera için görüntüdeki bir $(x, y)$ noktasının yol düzlemindeki karşılığı

$$Z = \dfrac{K}{y - y_u}, \qquad X = L\,\dfrac{x - x_k}{y - y_u}$$

ile verilir. Burada $(x_k, y_u)$ kaçış noktası, $Z$ kameradan uzaklık, $X$ yanal konumdur. Kalibrasyon bu dört parametreyi videodan bulur:

1. Araçsız yol görüntüsü: 31 hizalanmış karenin medyanı alınarak araçlar görüntüden silinir. Medyan her pikselde yalnızca o pikseli gerçekten gören karelerden alınır; ilerleyen kamerada (dron) sonraki kareler referansın alt kısmını görmediği için düz medyan yolun yakın kısmını karartırdı.
2. Kaçış noktası: Araç izlerinden geçen doğruların ortak kesişimi RANSAC ile bulunur, ardından şerit çizgisi parçalarıyla inceltilir. Sıkışık trafikte kuyruktaki aracın alt kısmı öndeki araçça örtüldüğü için iz doğruları kayar; yolun kendi çizgileri yakın bir noktayı en az üç kat daha güçlü destekliyorsa kaçış noktası çizgilerden alınır.
3. Trafik yönü: Kaçış noktasının iki yanındaki araçların kameraya yaklaşıp uzaklaşmasından trafiğin sağdan mı soldan mı aktığı anlaşılır (İngiltere'de soldan akan trafik otomatik bulunur).
4. Şeritler ve yanal ölçek (L): Kaçış noktasından çıkan ışınlar boyunca çizgi şiddeti profili çıkarılır. Yanal konum $(x-x_k)/(y-y_u)$ eğimiyle orantılı olduğundan şerit çizgileri bu eksende eşit aralıklıdır. Her taşıt yolu için eşit dişli bir “tarak” (iç kenar + $k$ · şerit aralığı) aranır. Tarağın puanı iki kanıttan oluşur: dişlerin yoldaki çizgilere oturması ve araçların şeritlerin ortasından geçmesi. Çizgi kanıtı doyumludur; refüj bariyeri gibi çok parlak bir yapı, soluk bir şerit çizgisinden “daha çok çizgi” sayılmaz. Araç kutusunun alt ortası aracın yan yüzü nedeniyle yol ortasına doğru kaydığı için araç kanıtı yalnızca kaba konumda kullanılır; son yerleşim yalnızca çizgilerle inceltilir. Şerit sayısı en az iki aracın geçtiği şeritlerden bulunur. Hafif trafikte kenar şeritler boş ya da az dolu kalabilir: araçlı şeritlerin en iç (en dış) çizgisi kesikliyse ötesinde bir şerit daha olduğu anlaşılır, yol kenarı ise düz (ya da sarı) çizgidir. İki taşıt yolu arasında en az yarım şeritlik refüj bırakılır. $L$, 3,65 m şerit genişliğinden hesaplanır.
5. Boyuna ölçek (K): Kesikli şerit çizgilerinin tekrar periyodundan bulunur. Periyot aramasında bir ve iki katının karışmasına (harmonik belirsizlik) karşı dayanıklı bir puanlama kullanılır. Kesikli çizgi standardı ülkeden ülkeye değiştiği için (ABD 12,19 m, İngiltere 9 m, Avrupa 12 m, Fransa 13 m, Almanya 18 m) sarı kenar çizgisi varsa ABD standardı, yoksa araçların serbest akış hızını en makul yapan standart seçilir.
   Periyot yalnızca fiziksel olarak mümkün aralıkta aranır. İğne deliği kamerada odak uzaklığı $f$ (piksel) ve aşağı bakış açısı $\theta$ ise yanal ölçek $H/\cos\theta$, boyuna ölçek $K = fH/\cos^2\theta$ ve $\tan\theta = (h/2 - y_u)/f$ olur; buradan $K = L\sqrt{f^2 + (h/2 - y_u)^2}$ bulunur. Yatay görüş açısı 19°–110° arasında tutulunca $K$ sınırlanır. Periyot uyumu yine de alışılmadık bir açı (25°–100° dışı) veriyorsa, ardışık çizgi çiftlerinin en sık verdiği periyot (piksel uzaklığıyla ağırlıklı yoğunluk tepesi) denenir. Dron videosunda uzaktaki sıkışık ve kıvrılan çizgiler periyot uyumunu yaklaşık on kat küçük bir ölçeğe kilitliyordu (hızlar 3–20 km/sa çıkıyordu); bu denetimle ölçek 66° görüş açısına karşılık gelen değere oturmuştur. Altı videodan beşinin kalibrasyonu zaten 29°–74° arasında bir açı vermektedir.
6. Ölçüm aralığı: Sayım çizgisi ve yoğunluk bölgesi, araçların en güvenilir görüldüğü uzaklıklara otomatik yerleştirilir.
7. Viraj: Sabit yarıçaplı ($R$) bir virajda şerit çizgileri yolda $X = X_0 + Z^2/(2R)$ eğrileridir. Bu, görüntüde her çizgiye aynı $c/(y - y_u)$ yatay kaymasının eklenmesi demektir ($c = K^2 / (2RL)$): kamera yakınında kayma küçük, uzakta büyüktür. Bulunan şerit çizgileri kameradan uzağa doğru bant bant izlenir; her bantta çizgi, önceki bantlara uydurulan eğrinin öngördüğü yerin yakınında aranır (kesikli çizginin boşluğuna denk gelen bant atlanır). Ölçümlere $x = x_k + s_j (y - y_u) + c/(y - y_u)$ modeli dayanıklı en küçük kareler ile uydurulur ($x_k$ ve $c$ ortak, $s_j$ çizgi başına). Viraj ancak ortanca ölçüm hatasını en az %40 azaltıyor ve en uzak ölçülen satırda en az bir şerit genişliği kayma veriyorsa kabul edilir; böylece düz yolda sahte eğri uydurulmaz. Viraj varsa arka plan görüntüsü ve araç izleri bu kayma çıkarılarak düzeltilir ve 4–6. adımlar düzeltilmiş görüntüde yinelenir; kalan küçük eğrilik bir tur daha ölçülüp eklenir. Şerit sınırları videoda ve kuşbakışı dönüşümde eğri olarak kullanılır.
8. Çizgiye oturtma: Eşit aralıklı tarak gerçek yolda her sınırı tam tutturamaz: şeritler eşit genişlikte değildir, şerit birleşir, yol kenarı genişler. Her şerit sınırı, tarağın öngördüğü yerden başlanarak araçsız arka plan görüntüsünde boyalı çizgi boyunca bant bant ayrı ayrı izlenir ve sapmasına dayanıklı (Huber ağırlıklı) bir eğri uydurulur. İzlenen çizgi ancak modele bir yerde değiyorsa (bariyer ve bordür modele paralel uzanır), model çizgisinden belirgin biçimde daha çok boya üstünden geçiyorsa ve komşu sınırı kesmiyorsa kabul edilir; yoksa modelin çizgisi kalır. Şerit ataması, aracın o uzaklıktaki gerçek sınırlarına göre yapılır.

Kalibrasyon kendi güvenini (yüksek / orta / düşük) ve dayanaklarını raporlar. Örneğin trafik akmıyorsa hız ipucu anlamsız olacağından standart seçilemez ve güven düşük bildirilir.

![Ana test videosunda otomatik kalibrasyon: kaçış noktası, şerit sınırları ve metre çizgileri](gorseller/kalibrasyon.jpg)

## 2.5 Ölçümler

- Sayım: Her araç, metre cinsinden tanımlı sanal çizgiyi geçtiğinde bir kez sayılır. Titreşim nedeniyle çizginin iki yanında gidip gelen bir araç çift sayılmaz.
- Hız: Aracın yol düzlemindeki izinden doğrusal regresyonla ölçülür.
- Şerit: Aracın yanal konumunun medyanından bulunur; şerit değiştirme, araç yeni şeritte belirli bir süre kaldığında kabul edilir.
- Takip aralığı: Aynı şeritte art arda geçen iki aracın zaman farkıdır; 2 saniyeden kısa aralıklar güvenlik göstergesi olarak raporlanır.
- Anomaliler: Ters yön (aracın hareketi bulunduğu taşıt yolunun yönüyle çelişirse) ve duran araç.
- Renk: Asfalt renksiz kabul edilerek her karede ışık düzeltilir ve yalnızca gövde bölgesine bakılır. Eşikler videoya göre değil, göreli kurulur. Beyaz, gri ve siyah kararı gövde parlaklığının (CIE Lab L) aynı karedeki asfalt parlaklığına oranıyla verilir. Yüksek açıdan çekimde tavan ve camlar gökyüzünü yansıtır; asfalt nötr görünürken bütün araçlar mavimsi görünür. Araçların çoğu renksiz olduğundan, videodaki araçların ortanca tonu (Lab a, b) o videonun kayması sayılıp çıkarılır. Renk aracın tüm uygun karelerindeki oylamayla belirlenir; kesin karar video sonunda, kayma bütün araçlardan bilindiğinde verilir. Gümüşte gökyüzü yansıması mavimsi görünebildiğinden açık gövdede mavi için daha sıkı bir eşik kullanılır; koyu gövdedeki mavi pikseller yansıma olamayacağından lacivert araçlar siyaha düşmez. Oylar yetersiz veya dağınıksa sistem “belirsiz” der. Renk, işaretli videoda hız ve şeridin yanında küçük bir renk karesiyle de gösterilir. Eşikler, beş videodan 114 araç görüntüsünün geliştirici tarafından gözle etiketlenmesiyle ayarlanmıştır (eski mutlak eşiklerle 62, yeni yöntemle 82 araç gözle aynı); bu sayı ayar verisinin kendisi olduğu için bir doğruluk ölçümü değildir.

## 2.6 Trafik akış modeli

Her yön ve her 15 saniyelik pencere için:

- Akım: q = BAE · 3600 / (T · n); T pencere süresi (sn), n şerit sayısıdır. Ağır taşıtlar HCM'ye göre 2,0 binek araç eşdeğeri (BAE) sayılır.
- Yoğunluk: $k$ = ölçüm bölgesindeki ortalama araç sayısı / (bölge uzunluğu × şerit sayısı).
- Ortalama hız iki bağımsız yoldan: (a) $v = q/k$ (Edie), (b) araç izlerinden ölçülen hızların ortalaması.
- Hizmet düzeyi: HCM temel otoyol kesimi yoğunluk eşikleriyle A–F.
- Greenshields modeli: Hız–yoğunluk ilişkisi en küçük kareler ile uydurulur; serbest akış hızı, sıkışma yoğunluğu ve kapasite tahmin edilir.

## 2.7 Güven kontrolü ve insan incelemesi

Her pencere altı kontrolden geçer: görüntü sabitleme başarısı, kamera hareket hızı, örneklem büyüklüğü, makul hız aralığı, iki bağımsız hız tahmininin tutarlılığı ve araç hareketi ile taşıt yolu yönünün tutarlılığı. Kontrolden geçemeyen pencereler model kalibrasyonuna katılmaz ve panelde insan onayına sunulur. Otomatik yorumlar kural tabanlıdır; her cümle ölçülen bir sayıya dayanır.

---

# 3. Uygulama

Sistem Python ile yazılmış modüler bir pakettir (`akis/`). Bütün bileşenler açık kaynaktır ve yalnızca CPU ile çalışır.

| Modül | Görevi |
|---|---|
| `kamera.py` | İki aşamalı görüntü sabitleme; ilerleyen kamerada yol düzlemiyle sınırlama |
| `genel_kalibrasyon.py` | Her videoda ayarsız kalibrasyon: kaçış noktası, yön, şerit, ölçek, ölçüm aralığı |
| `kalibrasyon.py` | Yol düzlemi modeli, arka plan modeli, kesikli çizgi periyodu |
| `sayim.py` | İz yönetimi: geçiş, hız, şerit, şerit değiştirme, ters yön, duran araç |
| `renk.py` | Videonun ışığına ve renk kaymasına göre ayarlanan, iz boyunca oylamalı renk tanıma |
| `trafik_modeli.py` | q–k–v bağıntıları, HCM hizmet düzeyi, Greenshields |
| `ozet.py`, `rapor.py` | Pencere özetleri, güven kontrolü, kural tabanlı yorum |
| `analizci.py` | Uçtan uca video işleme hattı |

Kullanıcı sistemi üç yoldan çalıştırabilir. Asıl yol masaüstü uygulamasıdır (`uygulama.py`): tarayıcı gerektirmez, video seçilir, analiz sırasında işaretli kareler pencerede görünür ve bitince yön bazında özet, şeritlere göre araç sayıları ve renkler gösterilir. Ayrıca komut satırı aracı (`analiz.py`) ve ayrıntılı ekranlar için Streamlit paneli (`panel.py`) vardır. Panel de aynı bilgisayarda çalışır, yalnızca görüntüsü tarayıcıda gösterilir. Panel; video seçme veya yükleme, canlı önizleme ve dokuz sekmeli sonuç ekranı (özet, zaman serisi, hız ve güvenlik, akım modeli, kuşbakışı, insan incelemesi, doğrulama, kalibrasyon, araç arama) sunar. İşaretli çıktı videosunda yakın araçların plaka bölgesi bulanıklaştırılır.

![Masaüstü uygulamasının sonuç ekranı: işaretli video karesi, yön bazında sonuçlar ve şeritlere göre araç sayıları](gorseller/uygulama.png)

![İşaretli video karesi: hız, şerit ve renk etiketleri, sayım çizgileri, kuşbakışı harita](gorseller/isaretli_kare_14s.jpg)

---

# 4. Bulgular

## 4.1 Ana test videosu

60 saniyelik, 1920×1080 çözünürlüklü, elde tutulan kamerayla çekilmiş, iki yönlü ve yön başına dört şeritli otoyol videosu (1798 kare) kullanılmıştır. Sistem bir videonun en fazla ilk 60 saniyesini analiz eder; ana test videosu da bu süreye göre hazırlanmıştır.

| Gösterge | Gelen yön | Giden yön |
|---|---|---|
| Araç sayısı | 60 | 74 |
| Akım (BAE/sa/şerit) | 915 | 1185 |
| Yoğunluk (BAE/km/şerit) | 8,5 | 10,9 |
| Hizmet düzeyi (HCM) | B | B |
| Ortalama hız / v85 (km/sa) | 105 / 115 | 99 / 109 |
| 113 km/sa sınırını aşan | %22 | %7 |
| 2 saniyeden kısa takip | %32 | %40 |

Ayrıca 4 şerit değiştirme tespit edilmiş, ters yön ve duran araç olayı görülmemiştir. 134 aracın 133'ünde renge karar verilmiştir (siyah %61, gri/gümüş %19, beyaz %13, kırmızı %8). Ana videoda asfalt çok açık ve araçların çoğu gölgeli yanlarından görüldüğü için koyu gri araçların bir kısmı siyaha kayar (bkz. Sınırlamalar). Araç izlerinin yol düzlemindeki görünümünde sekiz şeridin düz kolonlar halinde çıkması kalibrasyonun doğru olduğunu göstermektedir.

![Araç izlerinin yol düzlemindeki görünümü](gorseller/kusbakisi_izler.png)

## 4.2 Kendi kendini denetleyen ölçüm

- İki bağımsız hız tahmini ($v = q/k$ ve araç izleri) 8 pencerede ortalama %6,8 farkla uyuşmuştur (hedef ≤ %15); en büyük fark %11,1'dir. Pencerelerin hepsi güven kontrolünden geçmiştir.
- Poisson modeli: Ölçülen 2 saniyeden kısa takip oranları (%32 / %40), serbest akışta beklenen Poisson dağılımının öngörüsüne (%39 / %46) yakındır.
- Kalibrasyon tekrarlanabilirliği: Video dört ayrık parçaya bölünüp her parça bağımsız kalibre edildiğinde parametrelerin göreli standart sapması en çok %0,7'dir.

![İki bağımsız hız tahmininin karşılaştırması](gorseller/hiz_tutarliligi.png)

## 4.3 Genelleme testi: hiç görülmemiş videolar

Sistemin yalnızca geliştirildiği videoya uymadığını göstermek için geliştirmede hiç kullanılmamış beş video seçilmiştir (Pexels, ücretsiz lisans). Hiçbir videoya ayar yapılmamış, ülke veya şerit bilgisi verilmemiştir.

| Video | Bulunan trafik yönü | Kalibrasyon güveni | Gelen / giden | Ortanca hız (km/sa) |
|---|---|---|---|---|
| İngiltere, köprüden | soldan akan | orta | 25 / 10 | 104 |
| Avrupa, köprüden (virajlı) | sağdan akan | orta | 9 / 11 | 96 |
| Avrupa, elde çekim | sağdan akan | orta | 21 / 0 | 109 |
| ABD, dron | sağdan akan | yüksek | 22 / 5 | 51 |
| İngiltere, sıkışık trafik | soldan akan | orta | 50 / 38 | 6 (dur-kalk) |

Trafik yönü beş videonun beşinde doğru bulunmuştur. Avrupa otoyolu videosunda yol sağa kıvrılır; sistem virajı kendisi bulmuş ve şeritleri eğri olarak yerleştirmiştir. Köprüden sabit çekimlerde hızlar makuldür. İngiltere videosunda kamyonlar dış şeritte yaklaşık 90 km/sa ile ölçülmüştür; bu, o ülkedeki kamyon hız sınırlayıcısıyla uyumludur. Görüntü sabitleme beş videonun hepsinde karelerin %100'ünde başarılıdır; ilerleyen dron kamerası yol yüzeyinden ve ara referans kareler üzerinden referansa bağlanır. Dron videosunda şerit çizgileri kamera ilerlerken de boyalı çizgilerin üzerinde kalır; sistem sarı iç kenar çizgisinden ABD standardını seçmiş, ölçek arka plandaki kesikli çizgilerin elle ölçümüyle %5 içinde uyuşmuştur (ortanca hız 51 km/sa). Hareket eden kamerada sayım çizgisi de ilerlediği için ölçülen akım yola değil kameraya göredir; bu yüzden iki bağımsız hız tahmini tutmaz ve sistem dron pencerelerini güvenilmez işaretler (hız, şerit ve renk ölçümleri bundan etkilenmez). Sıkışık trafikte ise araçlar dur-kalk ilerler ve kesikli çizgi standardı hız ipucuyla seçilemez; bu videoda da hiçbir pencere güven kontrolünden geçmemiştir.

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
| İki hız tahmininin uyumu | ≤ %15 | %6,8 | Karşılandı |
| Görüntü sabitleme başarısı | ≥ %95 | %100 | Karşılandı |
| Kalibrasyon tekrarlanabilirliği | ≤ %5 | en çok %0,7 | Karşılandı |
| Birim testleri | %100 | 77 / 77 | Karşılandı |
| İşlem hızı (CPU, ana video) | ≥ 10 kare/sn | 640 pikselde ≈10 kare/sn; otomatik seçilen 1280 pikselde 6,7 kare/sn | Kısmen |

---

# 5. Tartışma ve sınırlılıklar

- Yol geometrisi: Model düz zeminli, düz ya da sabit yarıçaplı virajlı yol varsayar. Avrupa otoyolu videosunda viraj otomatik bulunur ve şeritler eğri çizilir. Yönü değişen (S biçimli) virajlar ve görüntünün kenarında genişleyen şeritler (tek yönlü test videosundaki çıkış öncesi genişleme) bu modelin dışındadır; orada dış kenar kameraya yakın kısımda gerçek kenarın biraz içinde kalır. Viraj eğrilik terimi uzaklık ölçümüne yansıtılmaz (geniş yarıçapta etkisi küçüktür). Yokuşlarda kalibrasyon güvenilmezdir.
- Ölçek seçimi: Sarı kenar çizgisi yoksa kesikli çizgi standardı serbest akış hızına göre seçilir. Sıkışık trafikte bu ipucu zayıftır; yanlış standart seçilirse (örneğin 9 m yerine 12 m) hızlar üçte bir oranında yanlış çıkar. Sistem bu durumu düşük güvenle bildirir. Gerekirse periyot `--kesikli-periyot` ile verilebilir.
- Hareketli kamera: Dron gibi sürekli ilerleyen kameralarda kareler ara referanslar üzerinden zincirlenerek hizalanır; zincir uzadıkça küçük hatalar birikebilir. Ölçüm bölgesi kamerayla ilerlediği için sayım “bölgeyi geçen araç” anlamındadır; akım (araç/sa) sabit bir kesitteki akımla birebir aynı değildir. Bölgeye köprü gibi yolun üstünden geçen bir yapı girerse köprüdeki araçlar da ölçülebilir.
- Ayrık şeritler: Diğer şeritlerden boş bir tampon bölgeyle ayrılmış paylaşım (HOV) şeridi eşit aralıklı şerit modelinde temsil edilemez; dron videosunda bu şerit sayılmaz.
- Uzak ve örtülen araçlar: Uzaktaki araçlar birkaç piksele iner; yan yana giden araçlarda kısa süreli iz kaybı olabilir.
- Sınıf ve renk: COCO modeli pikap ve SUV'leri zaman zaman kamyon sanır. Gümüş–beyaz ve koyu gri–siyah ayrımı ışığa duyarlıdır; kalan renk hatalarının çoğu bu iki sınırdadır. Asfaltın çok açık olduğu videolarda (ana video) gölgedeki koyu gri araçlar siyaha kayar; bu sınır geliştiricinin kendi etiketlerinde de tutarsızdır.
- Doğrulama: Bu dönem insanla kör sayım ve renk etiketlemesi yapılmamıştır. Doğruluk, model karşılaştırması, iki bağımsız hız tahmini ve genelleme testiyle değerlendirilmiştir. Kör sayım ve etiketleme araçları hazırdır (`araclar/elle_sayim.py`, `araclar/renk_etiketle.py`).
- Etik: Sistem plaka veya yüz tanımaz, kimlik saklamaz. Bütün çıktılar yapay zekâ tahminidir; resmî ölçüm veya hukuki delil değildir.

---

# 6. Sonuç ve gelecek çalışmalar

AKIŞ, sıradan bir kamera videosundan ek donanım ve elle ölçüm olmadan metre cinsinden trafik ölçümleri üretmektedir. Kalibrasyonun her videoda otomatik yapılması, kamera hareketine karşı görüntü sabitleme ve ölçümlerin iki ayrı hız tahminiyle kontrol edilmesi projenin özgün kısımlarıdır. Ana videoda işlem hızı dışındaki ölçütler karşılanmış, işlem hızı kısmen karşılanmıştır. Sistem farklı ülkelerden videolarda da ayar yapılmadan çalışmış ve güvenle ölçemediği durumları işaretlemiştir. Bununla birlikte sonuçlar insanla yapılmış bir sayımla karşılaştırılmamıştır; bu, gelecek çalışmaların ilk adımıdır.

Gelecek çalışmalar:

- Türkiye yol işaretleme standartlarına uyarlama ve Türkiye yollarından toplanan videolarla deneme.
- İnsanla kör sayım ve renk etiketlemesiyle doğruluk ölçümü.
- Yönü değişen virajlar için daha esnek (parçalı) yol modeli; ilerleyen kamerada sabit bir noktaya bağlı akım ölçümü.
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
python uygulama.py                               # masaüstü uygulaması
python -m streamlit run panel.py                 # ayrıntılı panel (isteğe bağlı)
python analiz.py                                 # ana video, komut satırı
python analiz.py videolar/ingiltere_otoyol_b.mp4 # başka bir video
python -m pytest testler                         # birim testleri
python araclar/genelleme_testi.py                # beş test videosu, model karşılaştırması
python araclar/degerlendir.py                    # test raporu
```

Windows'ta proje klasöründeki `BASLAT.bat` dosyasına çift tıklamak gerekli kütüphaneleri kurar ve masaüstü uygulamasını açar; tarayıcı ya da internet bağlantısı gerekmez (internet yalnızca ilk kurulumda kütüphaneler için gerekir). `PANEL.bat` isteğe bağlı ayrıntılı paneli açar. Bütün kaynak kod, test videoları ve belgeler https://github.com/ademucar/Trafik-Analizi adresindedir.
