@echo off
title FaceID Pro - Register a Face
color 0B

echo.
echo  ============================================
echo    Register a New Face
echo  ============================================
echo.

if not exist ".venv\Scripts\activate.bat" (
    echo  ERROR: .venv was not found.
    echo  Create it and install requirements first (see README.md).
    echo.
    pause
    exit /b 1
)

call .venv\Scripts\activate.bat

echo  Enter the path to the person's photo.
echo  (Supported: .jpg  .jpeg  .png  .webp)
echo.

set /p PERSON_NAME="Enter the person's name (e.g. Ahmed): "
set /p IMAGE_FILE="Enter the image path (e.g. photo.jpg): "

echo.
echo  Registering "%PERSON_NAME%" from "%IMAGE_FILE%"...
echo.

python database_manager.py register --name "%PERSON_NAME%" --image "%IMAGE_FILE%"

echo.
echo  Done! Run START_APP.bat to launch the app.
echo.
pause
