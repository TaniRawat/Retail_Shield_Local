@echo off
REM Retail Shield AI - Quick Launch Script for Windows

echo.
echo ╔═══════════════════════════════════════════════════════╗
echo ║       🛡️  RETAIL SHIELD AI - LAUNCHER 🛡️            ║
echo ╚═══════════════════════════════════════════════════════╝
echo.

REM Check if venv exists
if not exist "venv\" (
    echo ✗ Error: Virtual environment not found at ./venv/
    echo Please run setup first: python -m venv venv
    pause
    exit /b 1
)

echo ✓ Activating virtual environment...
call venv\Scripts\activate.bat

echo ✓ Checking GPU...
python check_torch.py
echo.

echo ✓ Starting Retail Shield AI...
echo.
echo   Access the app at: http://127.0.0.1:7860
echo   Press Ctrl+C to stop the server
echo.

python app.py

pause
