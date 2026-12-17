@echo off
rem Starts the LogPulse prototype. Double-click this file, then keep the window open.
cd /d "%~dp0"
start "" /min cmd /c "ping -n 9 127.0.0.1 >nul & start http://localhost:8501"
".venv\Scripts\python.exe" -m streamlit run app\dashboard.py --server.port 8501 --server.headless true --server.address localhost
pause
