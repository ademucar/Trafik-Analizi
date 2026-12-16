# AKIŞ: Genelleme Testi Raporu

*Oluşturulma: 16.12.2026. Komut: `python araclar/genelleme_testi.py`.*

Sistem, geliştirilirken hiç kullanılmamış videolarda **videoya özel hiçbir ayar yapılmadan** çalıştırıldı. Kalibrasyon (kaçış noktası, trafik yönü, şerit sayısı, ölçek, sayım çizgisi) her videonun kendisinden bulundu.

## 1. Videolar ve otomatik kalibrasyon

| Video | Çözünürlük | Süre | Trafik yönü | Şerit (sol / sağ) | Kesikli çizgi | Kalibrasyon güveni |
|---|---|---|---|---|---|---|
| avrupa_otoyol | 1280×720 | 35 sn | sağdan akan | 2 / 2 | 13 m | orta |
| avrupa_otoyol_tek_yon | 1280×720 | 31 sn | sağdan akan | 3 / 0 | 9 m | orta |
| ingiltere_otoyol_b | 1280×720 | 39 sn | soldan akan (İngiltere tipi) | 2 / 2 | 9 m | orta |
| ingiltere_yogun_trafik | 1280×720 | 60 sn | soldan akan (İngiltere tipi) | 2 / 2 | 12 m | orta |
| almanya_otoyol | 1280×720 | 30 sn | sağdan akan | 3 / 2 | 18 m | orta |
| abd_ustgecit | 1280×720 | 15 sn | sağdan akan | 2 / 0 | bulunamadı | düşük |

## 2. Analiz sonuçları (YOLOv8n, varsayılan ayarlar)

| Video | Gelen | Giden | Ortanca hız (km/sa) | Güvenilir pencere | Sabitleme | Görüntü boyutu | İşlem hızı |
|---|---|---|---|---|---|---|---|
| avrupa_otoyol | 9 | 11 | 95,9 | %50 | %100 | 1280 | 6,9 kare/sn |
| avrupa_otoyol_tek_yon | 21 | 0 | 108,5 | %50 | %100 | 640 | 14,1 kare/sn |
| ingiltere_otoyol_b | 25 | 10 | 104,1 | %33 | %100 | 1280 | 8,2 kare/sn |
| ingiltere_yogun_trafik | 50 | 38 | 5,7 | %0 | %100 | 960 | 8,3 kare/sn |
| almanya_otoyol | 22 | 23 | 128,6 | %75 | %100 | 1280 | 7,4 kare/sn |
| abd_ustgecit | 14 | 0 | 14,9 | %0 | %97 | 640 | 7,7 kare/sn |

## 3. Model karşılaştırması (referans: YOLOv8x, 1280 piksel)

Her videonun her saniyesinden bir karede, küçük modellerin bulduğu araç kutuları referans modelin kutularıyla eşleştirildi (IoU ≥ 0,5). Referans insan etiketi değildir.

| Video | yolov8n F1 | yolov8s F1 | yolov8m F1 | yolov8n ms/kare | yolov8s ms/kare | yolov8m ms/kare |
|---|---|---|---|---|---|---|
| avrupa_otoyol | 0,85 | 0,92 | 0,91 | 475 | 1193 | 2515 |
| avrupa_otoyol_tek_yon | 0,73 | 0,85 | 0,89 | 214 | 408 | 851 |
| ingiltere_otoyol_b | 0,80 | 0,85 | 0,84 | 535 | 1229 | 2632 |
| ingiltere_yogun_trafik | 0,83 | 0,88 | 0,90 | 263 | 691 | 1549 |
| almanya_otoyol | 0,78 | 0,82 | 0,85 | 102 | 232 | 550 |
| abd_ustgecit | 0,88 | 0,80 | 0,79 | 36 | 74 | 174 |
| **Ortalama** | **0,81** | **0,85** | **0,86** | 271 | 638 | 1378 |

## 4. Kalibrasyon notları

**avrupa_otoyol**
- Kaçış noktası 9 araç izi ve 124 şerit çizgisi parçasından bulundu.
- Yol virajlı (sağa kıvrılıyor, yarıçap ≈ 3994 m); şerit çizgileri uzağa doğru izlenip ortak eğriye oturtuldu (ölçüm hatası 3,4 → 1,9 px). Şeritler eğri olarak kullanılır.
- Boyuna ölçek kesikli şerit çizgilerinden (periyot 13 m, Fransa (3 m + 10 m); ölçüm saçılımı %9,0).
- Kalibrasyon bölümündeki ortanca araç hızı 94 km/sa.
- 3 şerit sınırı yoldaki boyalı çizgiye ayrıca oturtuldu (şerit genişlikleri eşit değil, birleşen şerit ya da genişleyen kenar var); şeritler bu çizgilere göre atanır.

**avrupa_otoyol_tek_yon**
- Kaçış noktası 14 araç izi ve 178 şerit çizgisi parçasından bulundu.
- Boyuna ölçek kesikli şerit çizgilerinden (periyot 9 m, İngiltere otoyol (2 m + 7 m); ölçüm saçılımı %7,8).
- Kalibrasyon bölümündeki ortanca araç hızı 107 km/sa.
- 1 şerit sınırı yoldaki boyalı çizgiye ayrıca oturtuldu (şerit genişlikleri eşit değil, birleşen şerit ya da genişleyen kenar var); şeritler bu çizgilere göre atanır.

**ingiltere_otoyol_b**
- Kaçış noktası 26 araç izi ve 186 şerit çizgisi parçasından bulundu.
- Boyuna ölçek kesikli şerit çizgilerinden (periyot 9 m, İngiltere otoyol (2 m + 7 m); ölçüm saçılımı %3,5).
- Kalibrasyon bölümündeki ortanca araç hızı 101 km/sa.
- 2 şerit sınırı yoldaki boyalı çizgiye ayrıca oturtuldu (şerit genişlikleri eşit değil, birleşen şerit ya da genişleyen kenar var); şeritler bu çizgilere göre atanır.

**ingiltere_yogun_trafik**
- Kaçış noktası yolun 129 çizgi parçasından bulundu; araç izlerinin gösterdiği nokta çizgilerce desteklenmiyor (sıkışık trafikte kutu tabanı örtülür).
- Trafik serbest akışta görünmüyor ya da iz az; kesikli çizgi standardı hızdan seçilemedi, en yaygın standart (12 m) kullanıldı. Mesafe ve hızlar ±%35 kayabilir; gerekirse --kesikli-periyot ile verin.
- Boyuna ölçek kesikli şerit çizgilerinden (periyot 12 m, Avrupa yaygın (3 m + 9 m / 4,5 m + 7,5 m); ölçüm saçılımı %6,6).
- Kalibrasyon bölümündeki ortanca araç hızı 6 km/sa.
- 2 şerit sınırı yoldaki boyalı çizgiye ayrıca oturtuldu (şerit genişlikleri eşit değil, birleşen şerit ya da genişleyen kenar var); şeritler bu çizgilere göre atanır.

**almanya_otoyol**
- Kaçış noktası 26 araç izi ve 313 şerit çizgisi parçasından bulundu.
- Boyuna ölçek kesikli şerit çizgilerinden (periyot 18 m, Almanya otoban (6 m + 12 m); ölçüm saçılımı %4,4).
- Kalibrasyon bölümündeki ortanca araç hızı 108 km/sa.
- 2 şerit sınırı yoldaki boyalı çizgiye ayrıca oturtuldu (şerit genişlikleri eşit değil, birleşen şerit ya da genişleyen kenar var); şeritler bu çizgilere göre atanır.

**abd_ustgecit**
- Yeterli araç izi yok (3); kaçış noktası 57 çizgi parçasından bulundu.
- Kesikli çizgi bulunamadı; boyuna ölçek 60° görüş açısı varsayımıyla kestirildi (hızlar yalnızca kaba göstergedir).
- Kalibrasyon bölümündeki ortanca araç hızı 15 km/sa.
- 2 şerit sınırı yoldaki boyalı çizgiye ayrıca oturtuldu (şerit genişlikleri eşit değil, birleşen şerit ya da genişleyen kenar var); şeritler bu çizgilere göre atanır.

