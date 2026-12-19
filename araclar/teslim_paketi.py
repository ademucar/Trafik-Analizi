"""Hocaya gönderilecek teslim paketini teslim/ klasörüne üretir.

Kullanım:  python araclar/teslim_paketi.py

Üretilenler: proje raporu (pdf), sunum, işaretli demo videosu, prototip zip dosyası
(git ile izlenen dosyalar; altı genelleme videosu boyut nedeniyle hariç) ve OKUBENI.txt.
"""
import shutil
import subprocess
import zipfile
from pathlib import Path

PROJE = Path(__file__).resolve().parents[1]
T = PROJE / "teslim"
T.mkdir(exist_ok=True)   # klasör silinmez; açık bir dosya varsa diğerleri yarım kalmasın diye dosyalar tek tek yazılır


def kopyala(kaynak: Path, hedef: Path) -> None:
    try:
        shutil.copy(kaynak, hedef)
    except PermissionError:
        raise SystemExit(f"{hedef.name} başka bir programda açık. Dosyayı kapatıp komutu yeniden çalıştırın.")

dosyalar = subprocess.run(["git", "ls-files", "-co", "--exclude-standard", "-z"], cwd=PROJE,
                          capture_output=True, check=True).stdout.decode("utf-8").split("\0")
dosyalar = [d for d in dosyalar if d and not d.startswith("teslim/")]
haric = lambda d: (d.startswith("videolar/") and d.endswith(".mp4")) or d.endswith("isaretli_video.mp4")

with zipfile.ZipFile(T / "AKIS_prototip.zip", "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
    for d in sorted(dosyalar):
        if haric(d) or not (PROJE / d).is_file():
            continue
        z.write(PROJE / d, f"AKIS/{d}")
    z.writestr("AKIS/videolar/VIDEOLAR_NEREDE.txt",
               "Alti genelleme testi videosu (91 MB) paketi kucuk tutmak icin buraya konmadi.\r\n"
               "GitHub deposundan indirilebilir: https://github.com/ademucar/Trafik-Analizi/tree/main/videolar\r\n"
               "Indirilen .mp4 dosyalari bu klasore konursa uygulamada ve araclar/genelleme_testi.py ile kullanilir.\r\n")

kopyala(PROJE / "ciktilar/trafik/isaretli_video.mp4", T / "AKIS_demo_video.mp4")
kopyala(PROJE / "belgeler/AKIS_Sunum.pptx", T / "AKIS_Sunum.pptx")

not_metni = """AKIŞ: Akıllı Kamera ile İzleme ve Şerit Analizi
Prototip teslim paketi

İÇİNDEKİLER
  AKIS_Proje_Raporu.pdf          Proje raporu
  AKIS_Sunum.pptx                Proje sunumu (PowerPoint)
  AKIS_demo_video.mp4            Sistemin 60 saniyelik test videosu üzerindeki çıktısı
                                 (hız ve şerit etiketleri, sayım çizgileri, kuşbakışı harita)
  AKIS_prototip.zip              Çalışan prototip: kaynak kod, model, ana test videosu,
                                 birim testleri, belgeler ve kayıtlı analiz sonuçları

ÇALIŞTIRMA (Windows)
  1. Python 3.10 veya üstü kurulu olmalı (python.org, kurulumda "Add python.exe to PATH" işaretli).
  2. AKIS_prototip.zip dosyasını bir klasöre çıkarın.
  3. AKIS klasöründeki BASLAT.bat dosyasına çift tıklayın.
     İlk açılışta gerekli kütüphaneler kurulur (internet gerekir, 5-10 dakika).
  4. AKIŞ penceresi açılır (tarayıcı ve internet gerekmez).
     "Video seç..." ile video seçilir (varsayılan: ana video trafik.mp4), "Analizi başlat" ile
     analiz edilir. Bitince özet pencerede görünür; "İşaretli videoyu aç" ve "Sonuç klasörünü aç"
     düğmeleri çıktılara götürür. "Kayıtlı sonucu göster" hazır sonucu beklemeden açar.
     Bir videonun en fazla ilk 60 saniyesi analiz edilir; 60 saniyelik ana video yalnızca
     işlemciyle yaklaşık 5 dakikada biter.
     Başka bir otoyol videosu da seçilebilir (MP4, AVI, MOV veya MKV; en az 5 saniye).
     Kalibrasyon her videoda otomatik yapılır, ayar girmek gerekmez.

KOMUT SATIRI (isteğe bağlı)
  python analiz.py                     ana videoyu analiz eder
  python analiz.py <video.mp4>         başka bir videoyu ayarsız analiz eder
  python -m pytest testler             birim testleri
  python araclar/genelleme_testi.py    altı test videosunda genelleme testi

Altı genelleme testi videosu ve kodun tamamı GitHub'dadır:
  https://github.com/ademucar/Trafik-Analizi
"""
(T / "OKUBENI.txt").write_bytes(not_metni.replace("\n", "\r\n").encode("utf-8-sig"))

kopyala(PROJE / "belgeler/PROJE_RAPORU.pdf", T / "AKIS_Proje_Raporu.pdf")
for f in sorted(T.iterdir()):
    print(f"{f.name:28s} {f.stat().st_size / 1e6:7.1f} MB")
