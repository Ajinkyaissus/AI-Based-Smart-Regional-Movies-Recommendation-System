@echo off
title CineMatch AI Starter
cd /d "%~dp0"
echo ===================================================
echo               CineMatch AI Starter
echo ===================================================
echo.

echo [1/2] Launching CineMatch Server...
start "CineMatch Server" cmd /k ".venv\Scripts\python.exe backend\app.py"

echo [2/2] Launching Frontend Web Server...
start "CineMatch Frontend" cmd /k ".venv\Scripts\python.exe -m http.server 8000"

echo.
echo Waiting for servers to initialize...
timeout /t 3 /nobreak >nul

echo Opening CineMatch in browser...
start http://localhost:8000

echo.
echo Servers running! You can access CineMatch at:
echo   - Frontend: http://localhost:8000
echo   - Direct UI / API: http://localhost:5005 (or 5000)
echo.
pause

