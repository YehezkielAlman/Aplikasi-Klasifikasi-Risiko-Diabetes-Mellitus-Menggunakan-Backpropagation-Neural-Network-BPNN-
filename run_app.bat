@echo off
cd /d "%~dp0"
echo Menjalankan Aplikasi Klasifikasi Diabetes (BPNN)...
".venv\Scripts\streamlit.exe" run app.py
pause
