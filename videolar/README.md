# Test videoları

Bu klasördeki videolar sistemin **genelleme testi** içindir: hiçbiri geliştirme
sırasında ayar yapmak için kullanılmadı ve hiçbirine videoya özel değer
(ülke, şerit sayısı, ölçek, sayım çizgisi) verilmez. Kalibrasyon her videonun
kendisinden otomatik bulunur.

| Dosya | Yer / tür | Neden seçildi | Kaynak |
|---|---|---|---|
| `ingiltere_otoyol_b.mp4` | İngiltere, köprüden otoyol, sabit kamera | Soldan akan trafik (yön tespiti testi), İngiltere tipi kesikli çizgi | https://www.pexels.com/video/40810095/ |
| `avrupa_otoyol.mp4` | Avrupa, köprüden otoyol, sabit kamera | Farklı çizgi standardı, az araç | https://www.pexels.com/video/7390245/ |
| `avrupa_otoyol_tek_yon.mp4` | Avrupa, köprüden tek taşıt yolu, elde çekim | Tek yön görünür, hafif kamera titremesi | https://www.pexels.com/video/27936887/ |
| `ingiltere_yogun_trafik.mp4` | İngiltere, yoğun / duran trafik, uzak çekim | Sıkışık akış, araçların sürekli göründüğü arka plan | https://www.pexels.com/video/2103099/ |
| `almanya_otoyol.mp4` | Almanya, köprüden yandan çekim, iki yönlü otoyol | Alman kesikli çizgi ölçüsü (18 m), eğik bakış açısı | https://www.pexels.com/video/33037313/ |
| `abd_ustgecit.mp4` | ABD, üstgeçitten yola dik bakan yakın çekim | Az kesikli çizgi, dik açı; sistemin ölçeği bulamadığı zor durum | https://www.pexels.com/video/6571483/ |

Videolar Pexels'ten 1280×720 olarak indirildi. Pexels lisansı ücretsiz
kullanıma ve değiştirmeye izin verir, atıf zorunlu değildir
(https://www.pexels.com/license/).

## Nasıl test edilir

```
python araclar/genelleme_testi.py            # tüm videolar + model karşılaştırması (yalnız CPU ile ~1,5 saat)
python araclar/genelleme_testi.py --hizli    # yalnızca analiz (~40 dk)
python analiz.py videolar/ingiltere_otoyol_b.mp4   # tek video
```

Masaüstü uygulamasında (`BASLAT.bat`) "Video seç..." ile bu videolar da açılabilir.

İlk çalıştırmada her video için `<video>.kalibrasyon.json` üretilir. Bu dosya
silinirse kalibrasyon bir sonraki çalıştırmada baştan bulunur
(`python araclar/genelleme_testi.py --yeniden-kalibre`). Sonuçlar
`belgeler/GENELLEME_RAPORU.md` ve `degerlendirme/genelleme/sonuclar.json`
dosyalarına yazılır.
