@echo off
title CineMatch AI Starter
echo ===================================================
echo               CineMatch AI Starter
echo ===================================================
echo.

REM Check if Python is installed
python --version >nul 2>&1
if errorlevel 1 (
    echo ERROR: Python is not installed or not in PATH
    echo Please install Python 3.7+ from https://www.python.org
    pause
    exit /b 1
)

REM Navigate to backend directory
cd backend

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

REM Navigate back to root and start frontend
cd ..
echo [4/4] Launching Frontend Web Server on http://localhost:8000...
start "CineMatch Frontend" cmd /k "python -m http.server 8000 --directory frontend"

REM Give servers time to initialize
timeout /t 2 /nobreak >nul

echo.
echo ===================================================
echo          Opening CineMatch in browser...
echo ===================================================
echo.
start http://localhost:8000

echo.
echo All processes started!
echo - Backend: http://localhost:5000
echo - Frontend: http://localhost:8000
echo.
echo Close this window when done. The server windows will remain open.
echo.
pause
