@echo off
setlocal
echo ===================================================
echo           CineMatch MLOps & DevOps CLI
echo ===================================================
echo.

if "%1"=="" (
    echo Usage: run_pipeline.bat [lint^|test^|validate-data^|train^|evaluate^|full-cycle]
    echo.
    echo Defaulting to: full-cycle
    python run_pipeline.py full-cycle
) else (
    python run_pipeline.py %*
)
pause
