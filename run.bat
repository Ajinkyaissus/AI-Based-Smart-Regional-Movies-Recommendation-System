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

REM Create virtual environment if it doesn't exist
if not exist ".venv" (
    echo [1/4] Creating virtual environment...
    python -m venv .venv
    if errorlevel 1 (
        echo ERROR: Failed to create virtual environment
        pause
        exit /b 1
    )
)

REM Activate virtual environment
echo [2/4] Activating virtual environment and installing dependencies...
call .venv\Scripts\activate.bat

REM Install requirements
pip install -q -r requirements.txt
if errorlevel 1 (
    echo ERROR: Failed to install dependencies
    pause
    exit /b 1
)

REM Start backend in a new window
echo [3/4] Launching Flask Backend Server on http://localhost:5000...
start "CineMatch Backend" cmd /k "python app.py"

REM Give backend time to start
timeout /t 3 /nobreak >nul

echo Opening CineMatch in browser...
start http://localhost:8000

echo.
echo Servers running! You can access CineMatch at:
echo   - Frontend: http://localhost:8000
echo   - Direct UI / API: http://localhost:5005 (or 5000)
echo.
pause

