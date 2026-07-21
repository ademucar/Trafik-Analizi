# 🚦 Trafikte Şerit ve Renk Tespiti

**YOLOv8** (yapay zeka nesne tespiti) ve **OpenCV** kullanarak trafik videolarını analiz eden bir bilgisayarlı görü (computer vision) projesi. Videodaki araçları tespit eder, şeritlere göre yoğunluğu sayar ve her aracın rengini tahmin eder.

---

## ✨ Özellikler

- 🚗 **Araç tespiti** — YOLOv8 ile araba, motosiklet, otobüs ve kamyon algılama
- 🛣️ **Şerit yoğunluğu** — her şeritteki araç sayısını canlı sayar ve **en yoğun şeridi** belirler
- 🎨 **Renk tahmini** — HSV renk analiziyle her aracın baskın rengini bulur (kırmızı, turuncu, sarı, yeşil, mavi, mor, siyah, gri, beyaz)
- 📐 **Esnek şerit tanımı** — kendi şerit koordinatlarını girebilir veya ekranı otomatik olarak 4 dikey şeride böldürebilirsin
- 🖼️ **Canlı görselleştirme** — araç kutuları, renk etiketleri ve yarı saydam şerit katmanları ile anlık gösterim

---

## 💻 Kullanılan Teknolojiler

![Python](https://img.shields.io/badge/Python-3776AB?style=flat&logo=python&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?style=flat&logo=opencv&logoColor=white)
![YOLOv8](https://img.shields.io/badge/YOLOv8-00FFFF?style=flat&logo=yolo&logoColor=black)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=flat&logo=numpy&logoColor=white)

- **Python**
- **Ultralytics YOLOv8** — araç tespiti
- **OpenCV** — video işleme ve çizim
- **NumPy** — dizi işlemleri

---

## 🚀 Kurulum ve Çalıştırma

1. Gerekli kütüphaneleri yükle:
   ```bash
   pip install ultralytics opencv-python numpy
   ```
2. Analiz etmek istediğin trafik videosunu `trafik.mp4` adıyla `.py` dosyasıyla aynı klasöre koy
3. Projeyi çalıştır:
   ```bash
   python trafik_analiz.py
   ```
4. Çıkmak için **q** tuşuna bas

> **Notlar:**
> - YOLOv8 modeli (`yolov8n.pt`) ilk çalıştırmada otomatik olarak indirilir.
> - Kendi şeritlerini tanımlamak istersen koddaki `SERITLER` listesine köşe koordinatlarını girebilirsin; boş bırakırsan ekran otomatik 4 şeride bölünür.

---

## ⚙️ Ayarlanabilir Parametreler

Kodun başındaki ayarlardan bunları değiştirebilirsin:
- `VIDEO_ADI` — analiz edilecek video dosyasının adı
- `ARAC_SINIFLARI` — hangi araç türlerinin sayılacağı
- `EKRAN_GENISLIK` — gösterim penceresinin boyutu

---

## 📫 İletişim

[![LinkedIn](https://img.shields.io/badge/LinkedIn-0A66C2?style=flat&logo=linkedin&logoColor=white)](https://www.linkedin.com/in/adem-u%C3%A7ar-39501731a/)
[![Instagram](https://img.shields.io/badge/Instagram-E4405F?style=flat&logo=instagram&logoColor=white)](https://www.instagram.com/ademucarr_/)
