@echo off
chcp 65001 >nul
title AKIS - Panel (tarayici)
cd /d "%~dp0"

echo ============================================
echo   AKIS - Akilli Kamera ile Izleme ve Serit Analizi
echo ============================================
echo.

set PY=python
where python >nul 2>nul || set PY=py
%PY% --version >nul 2>nul
if errorlevel 1 (
    echo Python bulunamadi. https://www.python.org/downloads/ adresinden Python 3.10 veya ustunu kurun
    echo ve kurulumda "Add python.exe to PATH" kutusunu isaretleyin.
    pause
    exit /b 1
)

%PY% -c "import ultralytics, streamlit, cv2, scipy, lap, altair, imageio_ffmpeg, yaml, matplotlib" >nul 2>nul
if errorlevel 1 (
    echo [1/2] Gerekli kutuphaneler kuruluyor. Ilk calistirmada 5-10 dakika surebilir...
    %PY% -m pip install --disable-pip-version-check --no-cache-dir -r requirements.txt
    if errorlevel 1 (
        echo Kutuphaneler kurulamadi. Internet baglantisini kontrol edip tekrar deneyin.
        pause
        exit /b 1
    )
) else (
    echo [1/2] Kutuphaneler hazir.
)

echo [2/2] Panel aciliyor: tarayicida http://localhost:8501
echo Kapatmak icin bu pencereyi kapatin.
rem Streamlit ilk acilista e-posta sorar ve cevap bekler; headless modda sormaz.
rem Tarayiciyi panel hazir olunca arka planda acan kucuk bir dongu:
start "" /b powershell -NoProfile -Command "for($i=0;$i -lt 90;$i++){try{Invoke-WebRequest -UseBasicParsing http://localhost:8501/_stcore/health -TimeoutSec 1 | Out-Null; Start-Process 'http://localhost:8501'; break}catch{Start-Sleep 1}}"
%PY% -m streamlit run panel.py --server.headless true --browser.gatherUsageStats false
pause
