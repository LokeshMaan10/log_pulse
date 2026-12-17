@echo off
rem Starts the LogPulse ops console. Double-click this file, then keep the window open.
cd /d "%~dp0"
start "" /min cmd /c "ping -n 9 127.0.0.1 >nul & start http://localhost:8502"
".venv\Scripts\python.exe" -m streamlit run app\console.py --server.port 8502 --server.headless true --server.address localhost
pause
