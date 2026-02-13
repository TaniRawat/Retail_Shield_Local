@echo off
REM Start Retail Shield AI Frontend Server

echo.
echo ╔══════════════════════════════════════════════════════════╗
echo ║     Starting Retail Shield AI Frontend (Local Server)     ║
echo ╚══════════════════════════════════════════════════════════╝
echo.

REM Check if Python is installed
python --version >nul 2>&1
if %errorlevel% neq 0 (
    echo ✗ Python not found! Please install Python 3.8+
    pause
    exit /b 1
)

REM Start simple HTTP server
echo ✓ Starting local web server for frontend...
echo.
echo   Frontend URL: http://localhost:8001
echo   API URL (backend): http://localhost:8000
echo.
echo Press Ctrl+C to stop the server
echo.

cd /d "%~dp0\frontend"
python -m http.server 8001

pause
