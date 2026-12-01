@echo off
setlocal
cd /d "%~dp0"

echo ==================================================
echo  Women's Clothing ML ^& NLP Studio - Local Launcher
echo ==================================================

if not exist ".venv\Scripts\python.exe" (
    echo [1/3] Creating virtual environment (.venv)...
    python -m venv .venv
    if errorlevel 1 (
        echo ERROR: Python was not found on PATH. Install Python 3.10+ and retry.
        pause
        exit /b 1
    )
) else (
    echo [1/3] Using existing virtual environment (.venv)...
)

echo [2/3] Installing / verifying dependencies from requirements.txt...
".venv\Scripts\python.exe" -m pip install --upgrade pip --quiet
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 (
    echo ERROR: Failed to install dependencies from requirements.txt.
    pause
    exit /b 1
)

if not exist "models" mkdir "models"

echo [3/3] Starting Streamlit server on http://localhost:8501 ...
".venv\Scripts\python.exe" -m streamlit run app.py --server.port 8501 --server.headless false
endlocal
