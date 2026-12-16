# AKIŞ – Pilot Test ve Doğrulama Raporu

*Otomatik üretildi: 15.12.2026 · `python araclar/degerlendir.py` · Analiz: `trafik`*

## 1. Test düzeni

- **Veri:** `trafik.mp4` – 150 saniye, 1920×1080, 29,97 kare/sn; iki yönlü, yön başına {'gelen': 4, 'giden': 4} şeritli otoyol; elde tutulan (titreşen ve eğilen) kamera.
- **Sistem:** YOLOv8n (COCO) + ByteTrack, iki aşamalı görüntü sabitleme (ORB + RANSAC, Lucas–Kanade), kaçış noktası kalibrasyonu, iz bazlı renk oylaması.
- **Sayım çizgisi:** kameradan 68 m; yoğunluk bölgesi 39–107 m; özet penceresi 15 sn.
- **Donanım:** yalnızca CPU; işlem hızı 6.6 kare/sn.

## 2. Birim testleri

- Sonuç: **BAŞARILI** – `77 passed in 22.45s`
- Kapsam: trafik akışı formülleri, HCM hizmet düzeyi eşikleri, Greenshields EKK uydurması, çizgi geçiş sayımı (titreşimde çift sayım olmaması), ters yön, şerit değiştirme kararlılığı, duran araç, takip aralığı, kalibrasyon dönüşümlerinin tersinirliği ve **bilinen parametrelerle çizilmiş sentetik yolda otomatik kalibrasyonun parametreleri geri bulması**.

## 3. Sayım doğruluğu (insan sayımıyla kıyas)

Bu dönem insan sayımı yapılmamıştır. Sayımın dayandığı araç tespitinin doğruluğu Bölüm 11'deki model karşılaştırmasıyla, sistemin farklı videolardaki davranışı genelleme testiyle değerlendirilmiştir. İnsan sayımı için kör sayım aracı hazırdır (`python araclar/elle_sayim.py`); sayım yapılırsa bu bölüm otomatik dolar.

## 4. Renk tanıma doğruluğu (kör insan etiketleriyle kıyas)

Renk, aracın görüldüğü tüm uygun karelerde asfalta göre ışığı düzeltilmiş gövde bölgesinden oylanır; oylar yetersiz veya dağınıksa sistem 'belirsiz' der.

Bu dönem insan etiketiyle renk doğruluğu ölçülmemiştir. Sistem 329 araçtan 308 tanesinde (%94) renge karar vermiş, kalanını 'belirsiz' bırakmıştır. Kör etiketleme aracı hazırdır (`python araclar/renk_etiketle.py`); etiketleme yapılırsa bu bölüm otomatik dolar.

## 5. İç tutarlılık: iki bağımsız hız tahmini

Ortalama hız iki farklı yoldan hesaplanır: (a) makroskopik bağıntı $v = q/k$ (sayım çizgisi + bölge doluluğu), (b) her aracın izinden doğrusal regresyonla ölçülen hız. İkisi farklı ölçümlere dayandığı için uyumları kalibrasyonun ve takibin doğruluğuna dair bağımsız bir kanıttır.

- Güvenilir pencere sayısı: 18
- Ortalama fark: **%8.7** (hedef ≤ %15: karşılandı); en büyük fark %26.6
- Korelasyon: 0.646

## 6. Teorik tutarlılık: takip aralıkları ve Poisson modeli

Serbest akışta bir şeride araç gelişleri yaklaşık Poisson sürecidir; bu durumda takip aralığının eşikten küçük olma olasılığı $P(h<t)=1-e^{-\lambda t}$'dir. Ölçülen oranın bu beklentiye yakınlığı şerit ataması ve zaman damgalarının tutarlılığını gösterir.

| Yön | Ölçülen P(h < 2 sn) | Poisson beklentisi | Ölçüm |
|---|---|---|---|
| Gelen yön (kameraya yaklaşan) | %39 | %40 | 150 |
| Giden yön (kameradan uzaklaşan) | %43 | %44 | 171 |

## 7. Kalibrasyon tekrarlanabilirliği

Video 4 ayrık kare kümesine bölündü; her kümeden ayrı arka plan üretilip bağımsız olarak kalibre edildi. Göreli standart sapma, hız ölçümündeki kalibrasyon kaynaklı belirsizliğin üst sınırını verir (hız K ile doğru orantılıdır).

| Parametre | Ortalama | Göreli std |
|---|---|---|
| K | 8845.0 | %0.45 |
| L_sol | 7.24 | %0.79 |
| L_sag | 7.44 | %0.11 |
| x_k | 979.01 | %0.01 |
| y_u | 335.16 | %0.03 |

## 8. Güven kontrolü ve davranış olayları

- Görüntü sabitleme başarısı: %100.0
- Güven kontrolünden geçen pencere: %90
- Şüpheli (yön/taraf tutarsız) geçiş: 0
- Şerit değiştirme: 15 · ters yön: 0 · duran araç: 0

İnsan incelemesine düşen pencereler:

| yon | baslangic_sn | bitis_sn | uyarilar |
|---|---|---|---|
| giden | 60.0 | 75.0 | İki hız tahmini tutarsız (q/k 132 – ölçülen 98 km/sa) |
| giden | 135.0 | 150.0 | İki hız tahmini tutarsız (q/k 125 – ölçülen 95 km/sa) |

## 9. Trafik sonuçları (özet)

| Yön | Araç | Akım (BAE/sa/şerit) | Yoğunluk (BAE/km/şerit) | Ort. hız | v85 | LOS | 2 sn kuralı ihlali |
|---|---|---|---|---|---|---|---|
| Gelen yön (kameraya yaklaşan) | 154 | 993 | 8.6 | 105.9 km/sa | 113.9 | B | %39 |
| Giden yön (kameradan uzaklaşan) | 175 | 1154 | 10.7 | 97.8 km/sa | 107.7 | B | %43 |

## 10. Performans

- Uçtan uca işlem hızı (PyTorch, CPU): 6.6 kare/sn
- Yalnız model çıkarımı: PyTorch 28.6 → OpenVINO 43.1 kare/sn (**1.51×**); iki modelin tespit sayısı karelerin %97'inde birebir aynı.

## 11. Genelleme testi (hiç görülmemiş videolar)

Sistem, geliştirmede kullanılmamış beş videoda (İngiltere, Avrupa, ABD; köprü, elde ve dron çekimi; serbest ve sıkışık akış) **videoya özel hiçbir ayar yapılmadan** çalıştırıldı. Ayrıntılar: `belgeler/GENELLEME_RAPORU.md`.

| Video | Trafik yönü (bulunan) | Kalibrasyon güveni | Gelen / giden | Ortanca hız | Sabitleme |
|---|---|---|---|---|---|
| abd_otoyol_drone | sağdan akan | yüksek | 22 / 5 | 51.2 km/sa | %100 |
| avrupa_otoyol | sağdan akan | orta | 9 / 11 | 95.9 km/sa | %100 |
| avrupa_otoyol_tek_yon | sağdan akan | orta | 21 / 0 | 108.5 km/sa | %100 |
| ingiltere_otoyol_b | soldan akan | orta | 25 / 10 | 104.1 km/sa | %100 |
| ingiltere_yogun_trafik | soldan akan | orta | 50 / 38 | 5.7 km/sa | %100 |

**Model karşılaştırması** (her saniyeden bir kare; referans YOLOv8x 1280 piksel, IoU ≥ 0,5; referans insan etiketi değildir): ortalama F1 yolov8n 0.79, yolov8s 0.86, yolov8m 0.87.

**Değerlendirme.** Trafik yönü (İngiltere'de soldan akan trafik dahil) tüm videolarda doğru bulundu. Virajlı Avrupa otoyolunda viraj bulundu ve şeritler eğri yerleştirildi. Köprüden sabit çekimlerde kalibrasyon ve hızlar makuldür (ortanca 95–110 km/sa; İngiltere videosunda kamyonlar dış şeritte ~90 km/sa, bu ülkenin kamyon hız sınırlayıcısıyla uyumlu). Sabitleme bütün videolarda başarılıdır. Dron videosunda şeritler kamera ilerlerken de boyalı çizgilerde kalır, ölçek kesikli çizgilerin elle ölçümüyle %5 içinde uyuşur (ortanca hız ~51 km/sa); ancak sayım çizgisi kamerayla ilerlediği için akım kameraya göredir ve pencereler güvenilmez işaretlenir. Sıkışık trafikte (dur-kalk) hiçbir pencere güven kontrolünden geçmez ve sistem bunları insan incelemesine bırakır. Yani sistem her videoda çalışır, güvenle ölçemediği durumu da kendisi söyler.

## 12. Hata analizi ve sınırlılıklar

- **Uzak araçlar:** ~75 m ötesinde araçlar 20 pikselden küçük kalır; hız/şerit yalnızca 12–75 m aralığında ölçülür.
- **Örtüşme:** Yan yana giden araçlarda kısa süreli iz kaybı ve kimlik değişimi olabilir; çizgi geçişi iz başına bir kez sayıldığından kimlik değişimi çizgi üzerinde olursa çift sayım riski vardır.
- **Sınıf karışıklığı:** COCO modeli pikap/SUV'leri zaman zaman 'kamyon' sanır; çoğunluk oylaması bunu azaltır, ancak BAE hesabında küçük bir fazlalık yaratabilir.
- **Kalibrasyon varsayımları:** Düz ve düz zeminli yol, yola bakan ve yuvarlanması sıfıra yakın kamera varsayılır. Kesikli çizgi standardı videodan seçilir; sarı kenar çizgisi yoksa seçim serbest akış hızına dayanır, bu yüzden sıkışık trafikte ölçek ±%35 kayabilir (kalibrasyon bunu düşük güvenle bildirir).
- **Hareketli kamera:** Dron gibi sürekli ilerleyen ya da telefoto ve araçlarla dolu görüntülerde sabitleme başarısı düşer; ilgili pencereler güven kontrolünden geçmez.
- **Renk sınırları:** Gümüş–beyaz, lacivert–siyah ve koyu gri–siyah ayrımı ışığa çok duyarlıdır (insan etiketleyiciler arasında da karışır). Gümüş boyada gökyüzü yansıması mavimsi görünebilir; bu yüzden mavi için daha sıkı eşik kullanılır. Giden yönde araçlar arkadan ve gölgede kalan yanlarından görüldüğü için koyu gri ve lacivert araçlar siyaha kayabilir (bu videoda giden yönün siyah oranı gelen yönün iki katıdır). Uzak/küçük araçlar renk oyu vermez.
- **Veri kapsamı:** Video yalnızca serbest akış rejimini içerir; Greenshields modelinin kalibrasyonu için zirve saat verisi gerekir.
