@echo off
setlocal
cd /d "%~dp0"

set "PYTHONDONTWRITEBYTECODE=1"

where python >nul 2>&1
if errorlevel 1 (
    echo Python was not found. Install Python 3 and add it to PATH.
    pause
    exit /b 1
)

python -c "import cv2, numpy, PIL, pynput, pydirectinput" >nul 2>&1
if errorlevel 1 (
    echo Installing required packages...
    python -m pip install -r requirements.txt
    if errorlevel 1 (
        echo Failed to install dependencies.
        pause
        exit /b 1
    )
)

echo Starting FakeDrawAI...
python main.py
if errorlevel 1 (
    echo FakeDrawAI exited with an error.
    pause
    exit /b 1
)

endlocal
