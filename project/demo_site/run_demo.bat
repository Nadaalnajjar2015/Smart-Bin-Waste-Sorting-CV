@echo off
rem Starts the waste-sorting demo website and opens it in the browser. Keep this window open while presenting.
rem It uses port 8000, or the next free port if another program already uses 8000 (the address is printed below).
cd /d "%~dp0"
where python >nul 2>nul || (echo Python was not found on PATH. & pause & exit /b 1)
python server.py --open
pause
