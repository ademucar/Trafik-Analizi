# AKIŞ: Genelleme Testi Raporu

*Oluşturulma: 12.12.2026. Komut: `python araclar/genelleme_testi.py`.*

Sistem, geliştirilirken hiç kullanılmamış videolarda **videoya özel hiçbir ayar yapılmadan** çalıştırıldı. Kalibrasyon (kaçış noktası, trafik yönü, şerit sayısı, ölçek, sayım çizgisi) her videonun kendisinden bulundu.

## 1. Videolar ve otomatik kalibrasyon

| Video | Çözünürlük | Süre | Trafik yönü | Şerit (sol / sağ) | Kesikli çizgi | Kalibrasyon güveni |
|---|---|---|---|---|---|---|
| abd_otoyol_drone | 1280×720 | 12 sn | sağdan akan | 4 / 6 | 12 m | düşük |
| avrupa_otoyol | 1280×720 | 35 sn | sağdan akan | 2 / 2 | 18 m | orta |
| avrupa_otoyol_tek_yon | 1280×720 | 31 sn | sağdan akan | 3 / 0 | 9 m | düşük |
| ingiltere_otoyol_b | 1280×720 | 39 sn | soldan akan (İngiltere tipi) | 2 / 2 | 9 m | orta |
| ingiltere_yogun_trafik | 1280×720 | 60 sn | soldan akan (İngiltere tipi) | 2 / 0 | 12 m | düşük |

## 2. Analiz sonuçları (YOLOv8n, varsayılan ayarlar)

| Video | Gelen | Giden | Ortanca hız (km/sa) | Güvenilir pencere | Sabitleme | Görüntü boyutu | İşlem hızı |
|---|---|---|---|---|---|---|---|
| abd_otoyol_drone | 15 | 2 | 20.2 | %0 | %36 | 1280 | 1.5 kare/sn |
| avrupa_otoyol | 7 | 7 | 115.2 | %75 | %100 | 1280 | 1.6 kare/sn |
| avrupa_otoyol_tek_yon | 14 | 0 | 105.0 | %50 | %100 | 640 | 10.0 kare/sn |
| ingiltere_otoyol_b | 25 | 11 | 103.4 | %50 | %100 | 1280 | 1.6 kare/sn |
| ingiltere_yogun_trafik | 14 | 6 | 10.4 | %0 | %3 | 960 | 3.6 kare/sn |

## 3. Model karşılaştırması (referans: YOLOv8x, 1280 piksel)

Her videonun her saniyesinden bir karede, küçük modellerin bulduğu araç kutuları referans modelin kutularıyla eşleştirildi (IoU ≥ 0,5). Referans insan etiketi değildir.

| Video | yolov8n F1 | yolov8s F1 | yolov8m F1 | yolov8n ms/kare | yolov8s ms/kare | yolov8m ms/kare |
|---|---|---|---|---|---|---|
| abd_otoyol_drone | 0.73 | 0.78 | 0.81 | 534 | 1226 | 2626 |
| avrupa_otoyol | 0.85 | 0.92 | 0.91 | 475 | 1193 | 2515 |
| avrupa_otoyol_tek_yon | 0.73 | 0.85 | 0.89 | 214 | 408 | 851 |
| ingiltere_otoyol_b | 0.80 | 0.85 | 0.84 | 535 | 1229 | 2632 |
| ingiltere_yogun_trafik | 0.83 | 0.88 | 0.90 | 263 | 691 | 1549 |
| **Ortalama** | **0.79** | **0.86** | **0.87** | 404 | 950 | 2035 |

## 4. Kalibrasyon notları

**abd_otoyol_drone**
- Kaçış noktası 26 araç izi ve 112 şerit çizgisi parçasından bulundu.
- sag taşıt yolunda şerit çizgisi bulunamadı; şerit genişliği araç boyutundan tahmin edildi.
- Trafik serbest akışta görünmüyor ya da iz az; kesikli çizgi standardı hızdan seçilemedi, en yaygın standart (12 m) kullanıldı. Mesafe ve hızlar ±%35 kayabilir; gerekirse --kesikli-periyot ile verin.
- Boyuna ölçek kesikli şerit çizgilerinden (periyot 12 m, Avrupa yaygın (3 m + 9 m / 4,5 m + 7,5 m); ölçüm saçılımı %6.3).
- Kalibrasyon bölümündeki ortanca araç hızı 22 km/sa.

**avrupa_otoyol**
- Kaçış noktası 9 araç izi ve 111 şerit çizgisi parçasından bulundu.
- Boyuna ölçek kesikli şerit çizgilerinden (periyot 18 m, Almanya otoban (6 m + 12 m); ölçüm saçılımı %6.4).
- Kalibrasyon bölümündeki ortanca araç hızı 115 km/sa.

**avrupa_otoyol_tek_yon**
- Kaçış noktası 14 araç izi ve 162 şerit çizgisi parçasından bulundu.
- sol taşıt yolunda şerit çizgisi bulunamadı; şerit genişliği araç boyutundan tahmin edildi.
- Boyuna ölçek kesikli şerit çizgilerinden (periyot 9 m, İngiltere otoyol (2 m + 7 m); ölçüm saçılımı %8.5).
- Kalibrasyon bölümündeki ortanca araç hızı 105 km/sa.

**ingiltere_otoyol_b**
- Kaçış noktası 33 araç izi ve 206 şerit çizgisi parçasından bulundu.
- Boyuna ölçek kesikli şerit çizgilerinden (periyot 9 m, İngiltere otoyol (2 m + 7 m); ölçüm saçılımı %3.5).
- Kalibrasyon bölümündeki ortanca araç hızı 103 km/sa.

**ingiltere_yogun_trafik**
- Yeterli araç izi yok (3); kaçış noktası 83 çizgi parçasından bulundu.
- Trafik serbest akışta görünmüyor ya da iz az; kesikli çizgi standardı hızdan seçilemedi, en yaygın standart (12 m) kullanıldı. Mesafe ve hızlar ±%35 kayabilir; gerekirse --kesikli-periyot ile verin.
- Boyuna ölçek kesikli şerit çizgilerinden (periyot 12 m, Avrupa yaygın (3 m + 9 m / 4,5 m + 7,5 m); ölçüm saçılımı %7.0).
- Kalibrasyon bölümündeki ortanca araç hızı 25 km/sa.

