@echo off
setlocal
title Pelatih Presentasi
cd /d "%~dp0"

set "VENV_PY=.venv\Scripts\python.exe"
if exist "%VENV_PY%" goto check_py_ver

echo Menyiapkan lingkungan Python 3.11 (.venv)...
where py >nul 2>nul
if not errorlevel 1 (
    py -3.11 -c "import sys; raise SystemExit(0 if sys.version_info[:2] == (3, 11) else 1)" >nul 2>nul
    if not errorlevel 1 (
        py -3.11 -m venv .venv
        if errorlevel 1 goto gagal_venv
        goto check_py_ver
    )
)
where python >nul 2>nul
if errorlevel 1 goto no_python
python -c "import sys; raise SystemExit(0 if sys.version_info[:2] == (3, 11) else 1)" >nul 2>nul
if errorlevel 1 goto no_python
python -m venv .venv
if errorlevel 1 goto gagal_venv

:check_py_ver
"%VENV_PY%" -c "import sys; raise SystemExit(0 if sys.version_info[:2] == (3, 11) else 1)" >nul 2>nul
if errorlevel 1 goto wrong_venv_py

:check_deps
"%VENV_PY%" -c "import fastapi, uvicorn, faster_whisper, moonshine_voice, sherpa_onnx, silero_vad, df" >nul 2>nul
if not errorlevel 1 goto jalan

echo Memasang paket dependensi dari requirements.txt (butuh internet, cukup sekali)...
"%VENV_PY%" -m pip install --disable-pip-version-check -r requirements.txt
if errorlevel 1 goto gagal_pip

:jalan
echo Menjalankan Pelatih Presentasi di http://127.0.0.1:8000 ...
start "" /b "%VENV_PY%" -c "import time, urllib.request, webbrowser; u = 'http://127.0.0.1:8000'; s = u + '/api/status'; exec('for _ in range(240):\n try:\n  urllib.request.urlopen(s, timeout=1).close()\n  webbrowser.open(u)\n  break\n except Exception:\n  time.sleep(0.5)')"
"%VENV_PY%" -m uvicorn app:app --app-dir backend --host 127.0.0.1 --port 8000
if errorlevel 1 goto gagal_run
pause
exit /b 0

:no_python
echo.
echo Python 3.11 tidak ditemukan. Pasang Python 3.11 (disertai py launcher) lalu coba lagi.
pause
exit /b 1

:wrong_venv_py
echo.
echo Folder .venv sudah ada tetapi bukan Python 3.11. Hapus folder .venv lalu jalankan mulai.bat lagi.
pause
exit /b 1

:gagal_venv
echo.
echo Gagal membuat .venv. Pastikan Python 3.11 sudah terpasang dan dapat diakses lewat "py -3.11".
pause
exit /b 1

:gagal_pip
echo.
echo Pemasangan dependensi gagal. Periksa koneksi internet dan Python 3.11, lalu coba lagi.
pause
exit /b 1

:gagal_run
echo.
echo Server Pelatih Presentasi berhenti dengan error. Periksa log di atas.
pause
exit /b 1
