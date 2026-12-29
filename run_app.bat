@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Setting up for the first run...
  py -3.12 -m venv .venv || goto :failed
)
".venv\Scripts\python.exe" -m pip install -q --disable-pip-version-check -r requirements.txt || goto :failed
echo Open http://127.0.0.1:5000/ in your browser. Press Ctrl+C to stop.
".venv\Scripts\python.exe" app.py
pause
exit /b 0

:failed
echo Setup failed. Install Python 3.12 and check your internet connection.
pause
exit /b 1
