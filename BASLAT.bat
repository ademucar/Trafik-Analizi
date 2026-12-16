@echo off
chcp 65001 >nul
title AKIS - Trafik Analizi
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

%PY% -c "import tkinter" >nul 2>nul
if errorlevel 1 (
    echo Python'da tkinter yok. Python'u python.org'dan "tcl/tk and IDLE" secenegiyle yeniden kurun.
    pause
    exit /b 1
)

echo [2/2] Uygulama aciliyor...
set PYW=pythonw
if "%PY%"=="py" set PYW=pyw
where %PYW% >nul 2>nul || set PYW=%PY%
start "" %PYW% uygulama.py
