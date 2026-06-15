@echo off
title CineMatch AI Starter
echo ===================================================
echo               CineMatch AI Starter
echo ===================================================
echo.

echo [1/3] Launching Flask Backend Server...
start "CineMatch Backend" cmd /k ".venv\Scripts\python.exe backend\app.py"

echo [2/3] Launching Frontend Web Server...
start "CineMatch Frontend" cmd /k ".venv\Scripts\python.exe -m http.server 8000"

echo.
echo Waiting for servers to initialize...
timeout /t 3 /nobreak >nul

echo [3/3] Opening CineMatch in browser...
start http://localhost:8000

echo.
echo All processes started! Feel free to close this window.
echo.
pause
