@echo off
cd /d "%~dp0"
echo Menjalankan Aplikasi Web Klasifikasi Diabetes (BPNN)...
start "" http://localhost:8501
".venv\Scripts\python.exe" web_app.py
pause
