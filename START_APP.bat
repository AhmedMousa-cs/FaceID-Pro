@echo off
title FaceID Pro - Launcher
color 0A

echo.
echo  ============================================
echo    FaceID Pro - DEBI Hackathon 2026
echo  ============================================
echo.

if not exist ".venv\Scripts\activate.bat" (
    echo  ERROR: .venv was not found.
    echo.
    echo  Create it first:
    echo    python -m venv .venv
    echo    .venv\Scripts\activate
    echo    pip install -r requirements.txt
    echo.
    pause
    exit /b 1
)

echo [1/2] Activating virtual environment...
call .venv\Scripts\activate.bat
if errorlevel 1 (
    echo  ERROR: Could not activate .venv.
    pause
    exit /b 1
)
echo  Done!

echo.
echo [2/2] Launching FaceID Pro in your browser...
echo  (Press CTRL+C in this window to stop the app)
echo.
python -m streamlit run app.py --server.port 8501

pause
