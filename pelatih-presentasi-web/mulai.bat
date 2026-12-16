@echo off
setlocal
title Pelatih Presentasi
cd /d "%~dp0"
rem Di luar folder ini supaya alamatnya pendek; Windows gagal memuat Whisper dari alamat yang terlalu panjang.
set "MESIN=%USERPROFILE%\.pelatih-presentasi"
if exist "%MESIN%\siap-v2.txt" goto jalan

echo Menyiapkan Whisper dan Zipformer. Ini cukup sekali dan butuh internet...
set "PY=python"
where python >nul 2>nul
if errorlevel 1 set "PY=py"
%PY% -m venv "%MESIN%"
if errorlevel 1 goto gagal
"%MESIN%\Scripts\python.exe" -m pip install --disable-pip-version-check -r requirements.txt
if errorlevel 1 goto gagal
echo ok> "%MESIN%\siap-v2.txt"

:jalan
"%MESIN%\Scripts\python.exe" serve.py --buka
pause
exit /b

:gagal
echo.
echo Pemasangan gagal. Pastikan Python 3.10 sampai 3.13 terpasang dan internet jalan, lalu coba lagi.
pause
