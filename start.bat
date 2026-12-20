@echo off
setlocal
cd /d "%~dp0"

set "PYTHONDONTWRITEBYTECODE=1"
set "VENV_DIR=%~dp0.venv"
set "VENV_PY=%VENV_DIR%\Scripts\python.exe"

where python >nul 2>&1
if errorlevel 1 (
    echo Python was not found. Install Python 3 and add it to PATH.
    pause
    exit /b 1
)

if not exist "%VENV_PY%" (
    echo Creating virtual environment in .venv ...
    python -m venv "%VENV_DIR%"
    if errorlevel 1 (
        echo Failed to create .venv.
        pause
        exit /b 1
    )
)

if not exist "%VENV_PY%" (
    echo Virtual environment Python was not found.
    pause
    exit /b 1
)

"%VENV_PY%" -c "import cv2, numpy, PIL, pynput, pydirectinput" >nul 2>&1
if errorlevel 1 (
    echo Installing required packages into .venv ...
    "%VENV_PY%" -m pip install --upgrade pip
    "%VENV_PY%" -m pip install -r requirements.txt
    if errorlevel 1 (
        echo Failed to install dependencies.
        pause
        exit /b 1
    )
)

if not exist "models\face_detection_yunet_2026may.onnx" (
    echo Face detection model is missing. Downloading...
    "%VENV_PY%" -c "from pathlib import Path; import urllib.request; Path('models').mkdir(exist_ok=True); urllib.request.urlretrieve('https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2026may.onnx', 'models/face_detection_yunet_2026may.onnx')"
    if errorlevel 1 (
        echo Failed to download the face detection model. Face enhance will use contrast boost only.
    )
)

if not exist "models\informative_drawings_anime_fp32.onnx" (
    echo Anime line model is missing. Downloading...
    "%VENV_PY%" -c "from pathlib import Path; import urllib.request; Path('models').mkdir(exist_ok=True); urllib.request.urlretrieve('https://huggingface.co/hironow/informative-drawings-anime-ONNX/resolve/main/onnx/anime_fp32.onnx', 'models/informative_drawings_anime_fp32.onnx')"
    if errorlevel 1 (
        echo Failed to download the anime line model. Falling back to edge detection.
    )
)

if not exist "models\informative_drawings_contour_fp32.onnx" (
    echo Contour line model is missing. Downloading...
    "%VENV_PY%" -c "from pathlib import Path; import urllib.request; Path('models').mkdir(exist_ok=True); urllib.request.urlretrieve('https://huggingface.co/ipsilondev/informative-drawings-onnx/resolve/main/contour_fp32.onnx', 'models/informative_drawings_contour_fp32.onnx')"
    if errorlevel 1 (
        echo Failed to download the contour line model. Falling back to edge detection.
    )
)

if not exist "models\anime_face_detect_v1.4_n.onnx" (
    echo Anime face detection model is missing. Downloading...
    "%VENV_PY%" -c "from pathlib import Path; import urllib.request; Path('models').mkdir(exist_ok=True); urllib.request.urlretrieve('https://huggingface.co/deepghs/anime_face_detection/resolve/main/face_detect_v1.4_n/model.onnx', 'models/anime_face_detect_v1.4_n.onnx')"
    if errorlevel 1 (
        echo Failed to download the anime face model. Anime mode will use line extraction only.
    )
)

echo Starting FakeDrawAI from .venv ...
"%VENV_PY%" main.py
if errorlevel 1 (
    echo FakeDrawAI exited with an error.
    pause
    exit /b 1
)

endlocal
