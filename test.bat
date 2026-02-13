@echo off
REM Retail Shield AI - Test Suite

echo.
echo ╔═══════════════════════════════════════════════════════╗
echo ║       🛡️  RETAIL SHIELD AI - TEST SUITE 🛡️          ║
echo ╚═══════════════════════════════════════════════════════╝
echo.

REM Check if venv exists
if not exist "venv\" (
    echo ✗ Error: Virtual environment not found at ./venv/
    pause
    exit /b 1
)

echo ✓ Activating virtual environment...
call venv\Scripts\activate.bat
echo.

echo Running test_setup.py...
echo ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
python test_setup.py
echo ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
echo.

echo ✓ All tests completed!
echo If all checks show ✓, you're ready to run: python app.py
echo.

pause
