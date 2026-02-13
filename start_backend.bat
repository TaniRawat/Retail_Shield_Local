@echo off
REM Start Retail Shield AI Backend Server

echo.
echo ╔══════════════════════════════════════════════════════════╗
echo ║  Starting Retail Shield AI Backend Server (FastAPI)      ║
echo ╚══════════════════════════════════════════════════════════╝
echo.

REM Check if virtual environment exists
if not exist "venv\Scripts\activate.bat" (
    echo ✗ Virtual environment not found!
    echo Please create it first with: python -m venv venv
    pause
    exit /b 1
)

REM Activate virtual environment
call venv\Scripts\activate.bat

REM Run backend
echo ✓ Starting backend server...
echo.
cd /d "%~dp0"
python backend\backend.py

pause
